// SPDX-License-Identifier: Apache-2.0

//! Thin OS Platform Abstraction Layer (PAL) for Artesian.
//!
//! All `#[cfg(target_os = ...)]` platform dispatch lives in this crate so
//! higher layers (`aquifer`, `artesian-mcp`, `artesian-cli`) remain clean and
//! portable with zero unsafe code.

#![forbid(unsafe_code)]

use std::{
    env,
    fs::{self, File, OpenOptions},
    io,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use serde::{Deserialize, Serialize};

pub mod linux;
pub mod macos;
pub mod windows;

#[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
mod fallback;

pub const LAUNCH_AGENT_LABEL: &str = "io.aquiferlabs.artesian.upkeep";
pub const SYSTEMD_UNIT_NAME: &str = "artesian-upkeep";
pub const WINDOWS_TASK_NAME: &str = "ArtesianUpkeep";
pub const DEFAULT_SCHEDULE_TIME: &str = "03:30";
pub const DEFAULT_MIN_FREE_RAM_MB: u64 = 7_500;
pub const DEFAULT_LOCK_POLL: Duration = Duration::from_millis(25);
pub const DEFAULT_MAX_SOCKET_PATH_LEN: usize = 104;

/// Static platform defaults and XDG-compliant state path resolution.
pub struct PlatformDefaults;

impl PlatformDefaults {
    pub const fn launch_agent_label() -> &'static str {
        LAUNCH_AGENT_LABEL
    }

    pub const fn default_schedule_time() -> &'static str {
        DEFAULT_SCHEDULE_TIME
    }

    pub const fn default_min_free_ram_mb() -> u64 {
        DEFAULT_MIN_FREE_RAM_MB
    }

    /// Preferred persistent state directory:
    /// `$ARTESIAN_STATE_DIR` -> `$XDG_STATE_HOME/artesian` -> `~/.local/state/artesian`.
    /// On Windows, falls back to `%LOCALAPPDATA%\artesian\state`.
    pub fn state_dir() -> Option<PathBuf> {
        if let Some(dir) = non_empty_env("ARTESIAN_STATE_DIR") {
            return Some(PathBuf::from(dir));
        }
        if let Some(dir) = non_empty_env("XDG_STATE_HOME") {
            return Some(PathBuf::from(dir).join("artesian"));
        }
        if let Some(home) = home_dir() {
            #[cfg(target_os = "windows")]
            {
                if let Some(local) = non_empty_env("LOCALAPPDATA") {
                    return Some(PathBuf::from(local).join("artesian").join("state"));
                }
            }
            return Some(home.join(".local").join("state").join("artesian"));
        }
        None
    }

    /// Legacy v0.8 state directory (`~/.cache/artesian`) checked for backward-compatible reads.
    pub fn legacy_state_dir() -> Option<PathBuf> {
        home_dir().map(|h| h.join(".cache").join("artesian"))
    }

    /// Resolve a state file path for writing (always uses the unified `state_dir()`).
    pub fn state_file_for_write(name: &str) -> Option<PathBuf> {
        Self::state_dir().map(|dir| dir.join(name))
    }

    /// Resolve a state file path for reading, falling back to `~/.cache/artesian/<name>`
    /// when the file does not yet exist in the unified XDG state directory.
    pub fn state_file_for_read(name: &str) -> Option<PathBuf> {
        let primary = Self::state_dir().map(|dir| dir.join(name));
        if let Some(ref p) = primary
            && p.exists()
        {
            return primary;
        }
        if let Some(legacy) = Self::legacy_state_dir().map(|dir| dir.join(name))
            && legacy.exists()
        {
            return Some(legacy);
        }
        primary
    }

    /// Default log directory under the unified state directory.
    pub fn log_dir() -> Option<PathBuf> {
        Self::state_dir().map(|d| d.join("logs"))
    }

    /// Canonical ordered config discovery search paths (excluding explicit `--config` and `$ARTESIAN_CONFIG`
    /// which always win when present).
    pub fn config_search_paths(cwd: Option<&Path>) -> Vec<PathBuf> {
        let xdg_flatpak = non_empty_env("FLATPAK_XDG_CONFIG_HOME").map(PathBuf::from);
        let xdg = non_empty_env("XDG_CONFIG_HOME").map(PathBuf::from);
        let appdata = non_empty_env("APPDATA").map(PathBuf::from);
        let home = home_dir();
        Self::config_search_paths_with(
            cwd,
            xdg_flatpak.as_deref(),
            xdg.as_deref(),
            appdata.as_deref(),
            home.as_deref(),
        )
    }

    /// Pure cross-platform config search path builder (used directly by unit tests).
    pub fn config_search_paths_with(
        cwd: Option<&Path>,
        flatpak_xdg_config_home: Option<&Path>,
        xdg_config_home: Option<&Path>,
        appdata: Option<&Path>,
        home: Option<&Path>,
    ) -> Vec<PathBuf> {
        let mut paths = Vec::new();
        if let Some(start) = cwd {
            for ancestor in start.ancestors() {
                paths.push(ancestor.join("artesian.toml"));
            }
        }
        if let Some(base) = flatpak_xdg_config_home.or(xdg_config_home) {
            paths.push(base.join("artesian").join("artesian.toml"));
        }
        #[cfg(target_os = "windows")]
        {
            if let Some(base) = appdata {
                paths.push(base.join("artesian").join("artesian.toml"));
            }
            if let Some(h) = home {
                paths.push(h.join(".config").join("artesian").join("artesian.toml"));
            }
        }
        #[cfg(target_os = "macos")]
        {
            let _ = appdata;
            if let Some(h) = home {
                paths.push(h.join(".config").join("artesian").join("artesian.toml"));
                paths.push(
                    h.join("Library")
                        .join("Application Support")
                        .join("artesian")
                        .join("artesian.toml"),
                );
            }
        }
        #[cfg(target_os = "linux")]
        {
            let _ = appdata;
            if let Some(h) = home {
                paths.push(h.join(".config").join("artesian").join("artesian.toml"));
            }
            paths.push(PathBuf::from("/etc/artesian/artesian.toml"));
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
        {
            let _ = appdata;
            if let Some(h) = home {
                paths.push(h.join(".config").join("artesian").join("artesian.toml"));
            }
        }
        paths
    }
}

/// Configuration for installing an OS-native scheduled upkeep job.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchedulerSpec {
    pub program: PathBuf,
    pub args: Vec<String>,
    /// Daily wall-clock time in `HH:MM` (24-hour local time).
    pub schedule_time: String,
    pub label: String,
    pub log_dir: PathBuf,
    pub memory_high_mb: u64,
}

impl SchedulerSpec {
    /// Parse `HH:MM` into validated `(hour, minute)` bounds (`0..=23`, `0..=59`).
    pub fn parse_schedule_time(time: &str) -> io::Result<(u8, u8)> {
        let (h, m) = time.trim().split_once(':').ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("schedule_time must be HH:MM, got {time:?}"),
            )
        })?;
        let hour: u8 = h
            .trim()
            .parse()
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid schedule hour"))?;
        let minute: u8 = m
            .trim()
            .parse()
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid schedule minute"))?;
        if hour > 23 || minute > 59 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("schedule_time out of range: {hour:02}:{minute:02}"),
            ));
        }
        Ok((hour, minute))
    }
}

/// Machine-readable scheduler status returned by `artesian upkeep schedule status --json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchedulerStatus {
    pub installed: bool,
    pub active: bool,
    pub platform: &'static str,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schedule_time: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_run: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// Hardware/OS telemetry snapshot used to gate optional local LLM dreaming.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TelemetrySnapshot {
    pub free_ram_mb: Option<u64>,
    pub total_ram_mb: Option<u64>,
    pub thermal_throttled: bool,
    pub on_battery: Option<bool>,
    pub memory_pressure_psi: Option<f32>,
}

impl TelemetrySnapshot {
    /// Fail-closed gate for local LLM execution (Mode 1/3).
    /// Returns `Err(reason)` when RAM is below `min_free_ram_mb`, thermal throttling is active,
    /// or Linux memory PSI exceeds a safe ceiling.
    pub fn can_run_local_llm(&self, min_free_ram_mb: u64) -> Result<(), &'static str> {
        if self.thermal_throttled {
            return Err("thermal throttling active");
        }
        if let Some(psi) = self.memory_pressure_psi
            && psi >= 25.0
        {
            return Err("memory pressure PSI elevated");
        }
        if let Some(free) = self.free_ram_mb
            && free < min_free_ram_mb
        {
            return Err("free RAM below min_free_ram_mb threshold");
        }
        Ok(())
    }
}

/// Hardware acceleration capability summary.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AccelCapabilities {
    pub neon: bool,
    pub mlx: bool,
    pub metal: bool,
    pub avx2: bool,
    pub cuda: bool,
}

/// OS-native background scheduler (launchd / systemd --user / Task Scheduler).
pub trait PlatformScheduler {
    fn install(&self, spec: &SchedulerSpec) -> io::Result<SchedulerStatus>;
    fn status(&self) -> io::Result<SchedulerStatus>;
    fn uninstall(&self) -> io::Result<SchedulerStatus>;
}

/// OS-aware secret file loading (mode checks on Unix, redaction helpers).
pub trait PlatformSecrets {
    fn read_secret_file(&self, path: &Path) -> io::Result<String>;
    fn env_or_file(&self, env_var: &str, file_path: Option<&Path>) -> io::Result<Option<String>> {
        if let Some(val) = non_empty_env(env_var) {
            return Ok(Some(val.to_string_lossy().into_owned()));
        }
        match file_path {
            Some(path) => Ok(Some(self.read_secret_file(path)?)),
            None => Ok(None),
        }
    }
}

/// Cross-process advisory file locking and durable fsync semantics.
pub trait PlatformLock {
    /// Non-blocking exclusive advisory lock on `path`. Returns `Ok(None)` when contended.
    fn try_lock(&self, path: &Path) -> io::Result<Option<File>>;

    /// Blocking exclusive lock with bounded polling timeout.
    fn lock_with_timeout(&self, path: &Path, timeout: Duration) -> io::Result<Option<File>> {
        let start = Instant::now();
        loop {
            if let Some(file) = self.try_lock(path)? {
                return Ok(Some(file));
            }
            if start.elapsed() >= timeout {
                return Ok(None);
            }
            std::thread::sleep(DEFAULT_LOCK_POLL);
        }
    }

    /// Durable flush (`F_FULLFSYNC` via `std::fs::File::sync_all` on macOS).
    fn sync_durable(&self, file: &File) -> io::Result<()> {
        file.sync_all()
    }
}

/// Free RAM, thermal, battery, and memory pressure probes.
pub trait PlatformTelemetry {
    fn snapshot(&self) -> TelemetrySnapshot;

    fn can_run_local_llm(&self, min_free_ram_mb: u64) -> Result<(), &'static str> {
        self.snapshot().can_run_local_llm(min_free_ram_mb)
    }
}

/// Hardware acceleration detection.
pub trait PlatformAccel {
    fn detect(&self) -> AccelCapabilities;
}

/// IPC socket path conventions and length bounds.
pub trait PlatformIpc {
    fn max_socket_path_len(&self) -> usize {
        DEFAULT_MAX_SOCKET_PATH_LEN
    }

    fn socket_path(&self, name: &str) -> PathBuf {
        let base = PlatformDefaults::state_dir()
            .unwrap_or_else(env::temp_dir)
            .join("ipc");
        base.join(format!("{name}.sock"))
    }
}

/// Unified platform engine trait bundle (David Braben PAL pattern).
pub trait PlatformEngine:
    PlatformScheduler
    + PlatformSecrets
    + PlatformLock
    + PlatformTelemetry
    + PlatformAccel
    + PlatformIpc
    + Send
    + Sync
{
    fn name(&self) -> &'static str;
}

/// Zero-sized native platform implementation selected at compile time.
#[derive(Debug, Clone, Copy, Default)]
pub struct NativePlatform;

impl NativePlatform {
    pub const fn new() -> Self {
        Self
    }
}

/// Convenience helper: open or create a lock file and acquire a non-blocking exclusive OS lock.
pub fn std_try_lock_exclusive(path: &Path) -> io::Result<Option<File>> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)?;
    match file.try_lock() {
        Ok(()) => Ok(Some(file)),
        Err(std::fs::TryLockError::WouldBlock) => Ok(None),
        Err(std::fs::TryLockError::Error(err)) => Err(err),
    }
}

/// Read a secret file with trimmed contents; rejects world/group-readable files on Unix.
pub fn read_secret_file_strict(path: &Path) -> io::Result<String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let meta = fs::metadata(path)?;
        let mode = meta.permissions().mode() & 0o777;
        if mode & 0o077 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "secret file {} has insecure mode {mode:03o}; expected 0600 or stricter",
                    path.display()
                ),
            ));
        }
    }
    let raw = fs::read_to_string(path)?;
    let trimmed = raw.trim().to_string();
    if trimmed.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("secret file {} is empty", path.display()),
        ));
    }
    Ok(trimmed)
}

pub(crate) fn non_empty_env(name: &str) -> Option<std::ffi::OsString> {
    env::var_os(name).filter(|v| !v.is_empty())
}

/// Canonical cross-platform home directory resolution:
/// `ARTESIAN_HOME` -> `HOME` -> `USERPROFILE`, skipping empty values.
pub fn home_dir() -> Option<PathBuf> {
    non_empty_env("ARTESIAN_HOME")
        .or_else(|| non_empty_env("HOME"))
        .or_else(|| non_empty_env("USERPROFILE"))
        .map(PathBuf::from)
}

/// Environment variables forwarded into OS-native scheduler manifests (launchd / systemd).
pub fn scheduler_env_vars() -> Vec<(String, String)> {
    const KEYS: &[&str] = &[
        "HOME",
        "ARTESIAN_CONFIG",
        "ARTESIAN_HOME",
        "XDG_CONFIG_HOME",
        "XDG_STATE_HOME",
    ];
    let mut vars = Vec::new();
    for key in KEYS {
        if let Some(val) = non_empty_env(key) {
            vars.push(((*key).to_string(), val.to_string_lossy().into_owned()));
        }
    }
    vars
}

/// Quote a single systemd `ExecStart=` argument when it contains whitespace or quotes.
pub fn quote_systemd_arg(arg: &str) -> String {
    if !arg.is_empty()
        && !arg
            .chars()
            .any(|c| c.is_whitespace() || matches!(c, '"' | '\'' | '\\'))
    {
        return arg.to_string();
    }
    let escaped = arg.replace('\\', "\\\\").replace('"', "\\\"");
    format!("\"{escaped}\"")
}

/// Quote a Windows command argument when it contains whitespace or quotes.
pub fn quote_windows_arg(arg: &str) -> String {
    if !arg.is_empty() && !arg.chars().any(|c| c.is_whitespace() || c == '"') {
        return arg.to_string();
    }
    let escaped = arg.replace('"', "\\\"");
    format!("\"{escaped}\"")
}

pub(crate) fn xml_escape(raw: &str) -> String {
    raw.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

impl PlatformScheduler for NativePlatform {
    fn install(&self, spec: &SchedulerSpec) -> io::Result<SchedulerStatus> {
        #[cfg(target_os = "macos")]
        {
            macos::scheduler_install(spec)
        }
        #[cfg(target_os = "linux")]
        {
            linux::scheduler_install(spec)
        }
        #[cfg(target_os = "windows")]
        {
            windows::scheduler_install(spec)
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
        {
            fallback::scheduler_install(spec)
        }
    }

    fn status(&self) -> io::Result<SchedulerStatus> {
        #[cfg(target_os = "macos")]
        {
            macos::scheduler_status()
        }
        #[cfg(target_os = "linux")]
        {
            linux::scheduler_status()
        }
        #[cfg(target_os = "windows")]
        {
            windows::scheduler_status()
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
        {
            fallback::scheduler_status()
        }
    }

    fn uninstall(&self) -> io::Result<SchedulerStatus> {
        #[cfg(target_os = "macos")]
        {
            macos::scheduler_uninstall()
        }
        #[cfg(target_os = "linux")]
        {
            linux::scheduler_uninstall()
        }
        #[cfg(target_os = "windows")]
        {
            windows::scheduler_uninstall()
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
        {
            fallback::scheduler_uninstall()
        }
    }
}

impl PlatformSecrets for NativePlatform {
    fn read_secret_file(&self, path: &Path) -> io::Result<String> {
        read_secret_file_strict(path)
    }
}

impl PlatformLock for NativePlatform {
    fn try_lock(&self, path: &Path) -> io::Result<Option<File>> {
        #[cfg(target_os = "windows")]
        {
            windows::try_lock_with_retry(path)
        }
        #[cfg(not(target_os = "windows"))]
        {
            std_try_lock_exclusive(path)
        }
    }
}

impl PlatformTelemetry for NativePlatform {
    fn snapshot(&self) -> TelemetrySnapshot {
        #[cfg(target_os = "macos")]
        {
            macos::telemetry_snapshot()
        }
        #[cfg(target_os = "linux")]
        {
            linux::telemetry_snapshot()
        }
        #[cfg(target_os = "windows")]
        {
            windows::telemetry_snapshot()
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
        {
            fallback::telemetry_snapshot()
        }
    }
}

impl PlatformAccel for NativePlatform {
    fn detect(&self) -> AccelCapabilities {
        #[cfg(target_os = "macos")]
        {
            macos::detect_accel()
        }
        #[cfg(target_os = "linux")]
        {
            linux::detect_accel()
        }
        #[cfg(target_os = "windows")]
        {
            windows::detect_accel()
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
        {
            AccelCapabilities::default()
        }
    }
}

impl PlatformIpc for NativePlatform {}

impl PlatformEngine for NativePlatform {
    fn name(&self) -> &'static str {
        #[cfg(target_os = "macos")]
        {
            "macos"
        }
        #[cfg(target_os = "linux")]
        {
            "linux"
        }
        #[cfg(target_os = "windows")]
        {
            "windows"
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
        {
            "fallback"
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_spec() -> SchedulerSpec {
        SchedulerSpec {
            program: PathBuf::from("/opt/homebrew/bin/artesian"),
            args: vec!["upkeep".into(), "--force".into()],
            schedule_time: "03:30".into(),
            label: LAUNCH_AGENT_LABEL.into(),
            log_dir: PathBuf::from("/tmp/artesian-logs"),
            memory_high_mb: 1024,
        }
    }

    #[test]
    fn renders_all_three_os_scheduler_manifests() {
        let mut spec = sample_spec();
        spec.args = vec![
            "upkeep".into(),
            "--config".into(),
            "/Users/demo/My Config/artesian.toml".into(),
        ];

        let plist = macos::render_launchd_plist_with_env(
            &spec,
            &[
                ("HOME".into(), "/Users/demo".into()),
                (
                    "ARTESIAN_CONFIG".into(),
                    "/Users/demo/My Config/artesian.toml".into(),
                ),
            ],
        )
        .expect("plist");
        assert!(plist.contains("io.aquiferlabs.artesian.upkeep"));
        assert!(plist.contains("<key>StartCalendarInterval</key>"));
        assert!(plist.contains("<integer>3</integer>"));
        assert!(plist.contains("<integer>30</integer>"));
        assert!(plist.contains("<string>Background</string>"));
        assert!(plist.contains("<key>LowPriorityIO</key>\n  <true/>"));
        assert!(plist.contains("<key>EnvironmentVariables</key>"));
        assert!(plist.contains("<key>ARTESIAN_CONFIG</key>"));

        let service = linux::render_systemd_service_with_env(
            &spec,
            &[(
                "ARTESIAN_CONFIG".into(),
                "/home/demo/My Config/artesian.toml".into(),
            )],
        );
        assert!(service.contains("Nice=15"));
        assert!(service.contains("IOSchedulingClass=idle"));
        assert!(service.contains("MemoryHigh=1024M"));
        assert!(service.contains("\"/Users/demo/My Config/artesian.toml\""));
        assert!(
            service.contains("Environment=\"ARTESIAN_CONFIG=/home/demo/My Config/artesian.toml\"")
        );

        let timer = linux::render_systemd_timer(&spec).expect("timer");
        assert!(timer.contains("Persistent=true"));
        assert!(timer.contains("OnCalendar=*-*-* 03:30:00"));

        let xml = windows::render_windows_task_xml(&spec).expect("xml");
        assert!(xml.contains("encoding=\"UTF-8\""));
        assert!(!xml.contains("encoding=\"UTF-16\""));
        assert!(xml.contains("<StartWhenAvailable>true</StartWhenAvailable>"));
        assert!(xml.contains("<Priority>7</Priority>"));
        assert!(xml.contains("&quot;/Users/demo/My Config/artesian.toml&quot;"));
    }

    #[test]
    fn config_search_paths_follow_canonical_order() {
        let paths = PlatformDefaults::config_search_paths_with(
            Some(Path::new("/tmp/ws/sub")),
            None,
            Some(Path::new("/tmp/xdg")),
            Some(Path::new("/tmp/appdata")),
            Some(Path::new("/tmp/home")),
        );
        assert_eq!(paths[0], PathBuf::from("/tmp/ws/sub/artesian.toml"));
        assert!(paths.contains(&PathBuf::from("/tmp/ws/artesian.toml")));
        assert!(paths.contains(&PathBuf::from("/tmp/xdg/artesian/artesian.toml")));
    }

    #[test]
    fn telemetry_gate_blocks_low_ram_thermal_and_psi() {
        let ok = TelemetrySnapshot {
            free_ram_mb: Some(9_000),
            total_ram_mb: Some(32_000),
            thermal_throttled: false,
            on_battery: Some(false),
            memory_pressure_psi: Some(5.0),
        };
        assert!(ok.can_run_local_llm(7_500).is_ok());

        let low_ram = TelemetrySnapshot {
            free_ram_mb: Some(4_000),
            ..ok.clone()
        };
        assert!(low_ram.can_run_local_llm(7_500).is_err());

        let hot = TelemetrySnapshot {
            thermal_throttled: true,
            ..ok.clone()
        };
        assert!(hot.can_run_local_llm(7_500).is_err());

        let psi = TelemetrySnapshot {
            memory_pressure_psi: Some(40.0),
            ..ok
        };
        assert!(psi.can_run_local_llm(7_500).is_err());
    }

    #[test]
    fn lock_is_exclusive_and_releases_on_drop() {
        let path =
            std::env::temp_dir().join(format!("artesian-pal-lock-{}.lock", std::process::id()));
        let pal = NativePlatform::new();
        let first = pal.try_lock(&path).expect("first lock").expect("acquired");
        let second = pal.try_lock(&path).expect("second lock");
        assert!(second.is_none());
        drop(first);
        let third = pal.try_lock(&path).expect("third lock");
        assert!(third.is_some());
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn parses_valid_and_rejects_invalid_schedule_times() {
        assert_eq!(
            SchedulerSpec::parse_schedule_time("03:30").unwrap(),
            (3, 30)
        );
        assert_eq!(
            SchedulerSpec::parse_schedule_time("23:59").unwrap(),
            (23, 59)
        );
        assert!(SchedulerSpec::parse_schedule_time("24:00").is_err());
        assert!(SchedulerSpec::parse_schedule_time("12:60").is_err());
        assert!(SchedulerSpec::parse_schedule_time("bad").is_err());
    }
}
