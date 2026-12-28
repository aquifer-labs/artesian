// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::BTreeMap,
    env, fs, io,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::Duration,
};

use anyhow::Result;

#[cfg(any(target_os = "linux", target_os = "macos"))]
mod processes;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod reconcile;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod releases;

#[cfg(any(target_os = "linux", target_os = "macos"))]
use processes::{ProcessImage, Termination};
#[cfg(any(target_os = "linux", target_os = "macos"))]
use releases::{BrewInstall, Provenance, Release, ReleaseCatalog, RuntimeRelease};

const HOMEBREW_FORMULA: &str = "aquifer-labs/tap/artesian";
const RESTART_GRACE: Duration = Duration::from_secs(2);

#[cfg(any(target_os = "linux", target_os = "macos"))]
pub(crate) fn update(restart_stale: bool, report_only: bool, skip_brew: bool) -> Result<()> {
    println!("artesian update");

    let home = crate::home_dir().ok();
    let cache = env::var_os("XDG_CACHE_HOME")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .or_else(|| env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache")));
    let brew = BrewInstall::detect();
    let before = (!report_only && !skip_brew && brew.is_some())
        .then(|| ReleaseCatalog::read(brew.as_ref(), None));
    // Darwin may lose the name returned by proc_pidpath when Homebrew unlinks the old
    // executable. Keep its process-scoped main image from before the package operation.
    let previous = if cfg!(target_os = "macos") && !report_only && !skip_brew && brew.is_some() {
        discover_update_mcp_processes()
            .unwrap_or_default()
            .into_iter()
            .filter_map(|process| processes::observe(process.pid, None).ok())
            .map(|image| (image.pid, image))
            .collect()
    } else {
        BTreeMap::new()
    };

    let (brew, upgrade) = if report_only {
        println!(
            "Report only: inspecting packages, shadows, plugins, duplicates, and running MCP processes.\n"
        );
        (brew, None)
    } else if skip_brew {
        (brew, Some(BrewUpdateOutcome::UpgradeSucceeded))
    } else {
        let outcome = run_brew_update();
        print!("{}", render_brew_update_outcome(&outcome));
        (BrewInstall::detect(), Some(outcome))
    };

    // After Homebrew upgrades to a newer release, hand off reconciliation to the new binary so
    // embedded plugin files and deduplication always match the newly installed version.
    if !report_only
        && !skip_brew
        && matches!(upgrade, Some(BrewUpdateOutcome::UpgradeSucceeded))
        && let Some(brew_install) = brew.as_ref()
    {
        let new_bin = brew_install.prefix.join("bin/artesian");
        let self_ver = Release::parse(env!("CARGO_PKG_VERSION"));
        if let VersionProbe::Found(ref line) = probe_binary_version(&new_bin)
            && let Some(ver_str) = line.split_whitespace().last()
            && let (Some(new_ver), Some(cur_ver)) = (Release::parse(ver_str), self_ver)
            && new_ver > cur_ver
        {
            if restart_stale {
                let mut pre_catalog = ReleaseCatalog::read(brew.as_ref(), cache.as_deref());
                if let Some(before) = before {
                    pre_catalog.remember(before);
                }
                pre_catalog.recognize_self();
                if pre_catalog.active_homebrew.is_some()
                    && let Ok(running) = discover_update_mcp_processes()
                {
                    let statuses = classify_running_mcp_processes(running, &pre_catalog, &previous);
                    let targets: Vec<_> =
                        statuses.iter().filter_map(|s| s.restart.as_ref()).collect();
                    if !targets.is_empty() {
                        print!("{}", render_termination_outcome(targets.into_iter()));
                    }
                }
            }
            println!(
                "Handing off post-upgrade reconciliation to {} ({new_ver})...",
                new_bin.display()
            );
            let mut cmd = Command::new(&new_bin);
            cmd.args(["update", "--skip-brew"]);
            if !restart_stale {
                cmd.arg("--no-restart-stale");
            }
            let status = cmd.status()?;
            if !status.success() {
                anyhow::bail!("post-upgrade `artesian update --skip-brew` failed ({status})");
            }
            return Ok(());
        }
    }

    let mut catalog = ReleaseCatalog::read(brew.as_ref(), cache.as_deref());
    if let Some(before) = before {
        catalog.remember(before);
    }
    catalog.recognize_self();

    if let (Some(home_dir), Some(brew_install)) = (home.as_deref(), brew.as_ref()) {
        let canonical = brew_install.prefix.join("bin/artesian");
        let shadow_lines =
            reconcile::reconcile_shadowed_binaries(home_dir, &canonical, report_only);
        if !shadow_lines.is_empty() {
            println!("Binary unification:");
            for line in shadow_lines {
                println!("{line}");
            }
            println!();
        }
    }

    if let Some(home_dir) = home.as_deref() {
        let plugin_lines = reconcile::update_harness_plugins(home_dir, report_only);
        if !plugin_lines.is_empty() {
            println!("Plugins:");
            for line in plugin_lines {
                println!("{line}");
            }
            println!();
        }
        let dedup_lines = reconcile::deduplicate_mcp_registrations(home_dir, report_only);
        if !dedup_lines.is_empty() {
            println!("MCP deduplication:");
            for line in dedup_lines {
                println!("{line}");
            }
            println!();
        }
    }

    let report = collect_update_surface_report(home.as_deref(), &catalog, &previous);
    print!("{}", render_update_surface_report(&report));

    let targets: Vec<_> = report
        .running_mcp
        .processes
        .iter()
        .filter_map(|status| status.restart.as_ref())
        .collect();
    if !report_only && restart_stale && catalog.active_homebrew.is_some() {
        print!("{}", render_termination_outcome(targets.into_iter()));
        print!("{}", restart_stale_inference_workers());
        if let Some(home_dir) = home.as_deref() {
            let agent_lines = reconcile::restart_loaded_launch_agents(home_dir);
            if !agent_lines.is_empty() {
                println!("LaunchAgents:");
                for line in agent_lines {
                    println!("{line}");
                }
                println!();
            }
        }
    } else if !report_only && !restart_stale && !targets.is_empty() {
        println!(
            "Restart: skipped (--no-restart-stale); run `artesian update` to restart verified older stdio MCP servers."
        );
    }

    if let Some(cache_root) = cache.as_deref() {
        let prune_lines = reconcile::prune_stale_plugin_cache(cache_root, &catalog, report_only);
        if !prune_lines.is_empty() {
            println!("Plugin cache:");
            for line in prune_lines {
                println!("{line}");
            }
            println!();
        }
    }

    println!(
        "Doctor: run `artesian doctor --mcp` after MCP clients reconnect to verify config/backend health."
    );
    Ok(())
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub(crate) fn update(_restart_stale: bool, _report_only: bool, _skip_brew: bool) -> Result<()> {
    anyhow::bail!("update process verification is supported on macOS and Linux")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BrewUpgradePlan {
    SkipUnavailable,
    SkipUnmanaged,
    Upgrade,
}

fn brew_upgrade_plan(brew_available: bool, brew_managed: bool) -> BrewUpgradePlan {
    if !brew_available {
        BrewUpgradePlan::SkipUnavailable
    } else if !brew_managed {
        BrewUpgradePlan::SkipUnmanaged
    } else {
        BrewUpgradePlan::Upgrade
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum BrewUpdateOutcome {
    Unavailable,
    NotManaged { current_exe: Option<PathBuf> },
    UpgradeSucceeded,
    UpgradeNonZero,
    UpgradeFailed(String),
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn brew_bin_linked(brew: &BrewInstall) -> bool {
    let Some(brew_root) = brew.prefix.parent().and_then(Path::parent) else {
        return false;
    };
    let linked = brew_root.join("bin/artesian");
    let target = brew.prefix.join("bin/artesian");
    matches!(
        (fs::canonicalize(linked), fs::canonicalize(target)),
        (Ok(a), Ok(b)) if a == b
    )
}

fn run_brew_update() -> BrewUpdateOutcome {
    let brew_available = command_success("brew", ["--version"]);
    let brew_managed = brew_available && command_success("brew", ["list", HOMEBREW_FORMULA]);

    match brew_upgrade_plan(brew_available, brew_managed) {
        BrewUpgradePlan::SkipUnavailable => BrewUpdateOutcome::Unavailable,
        BrewUpgradePlan::SkipUnmanaged => BrewUpdateOutcome::NotManaged {
            current_exe: env::current_exe().ok(),
        },
        BrewUpgradePlan::Upgrade => {
            println!("Homebrew: refreshing taps and upgrading {HOMEBREW_FORMULA}...");
            let _ = Command::new("brew").arg("update").status();
            match Command::new("brew")
                .args(["upgrade", HOMEBREW_FORMULA])
                .status()
            {
                Ok(status) if status.success() => {
                    #[cfg(any(target_os = "linux", target_os = "macos"))]
                    let needs_link = BrewInstall::detect()
                        .as_ref()
                        .is_none_or(|b| !brew_bin_linked(b));
                    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
                    let needs_link = true;
                    if needs_link {
                        let _ = Command::new("brew")
                            .args(["link", "--overwrite", "artesian"])
                            .status();
                    }
                    BrewUpdateOutcome::UpgradeSucceeded
                }
                Ok(_) => BrewUpdateOutcome::UpgradeNonZero,
                Err(error) => BrewUpdateOutcome::UpgradeFailed(error.to_string()),
            }
        }
    }
}

fn command_success<const N: usize>(program: &str, args: [&str; N]) -> bool {
    Command::new(program)
        .args(args)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

fn render_brew_update_outcome(outcome: &BrewUpdateOutcome) -> String {
    match outcome {
        BrewUpdateOutcome::Unavailable => {
            "Homebrew: not found; skipped the brew upgrade and will still inspect installed surfaces.\n  install with `brew install aquifer-labs/tap/artesian`, or update with your source/homelab install method.\n\n".to_string()
        }
        BrewUpdateOutcome::NotManaged { current_exe } => {
            let exe = current_exe
                .as_ref()
                .map(|path| path.display().to_string())
                .unwrap_or_else(|| "<unknown>".to_string());
            format!(
                "Homebrew: present, but {HOMEBREW_FORMULA} is not installed; skipped brew upgrade.\n  current process binary: {exe}\n  install with `brew install {HOMEBREW_FORMULA}`, or update with your manual install method.\n\n"
            )
        }
        BrewUpdateOutcome::UpgradeSucceeded => {
            "Homebrew: upgrade completed.\n\n".to_string()
        }
        BrewUpdateOutcome::UpgradeNonZero => {
            "Homebrew: `brew upgrade` returned non-zero; continuing with surface detection.\n\n".to_string()
        }
        BrewUpdateOutcome::UpgradeFailed(error) => {
            format!("Homebrew: upgrade failed to start/run ({error}); continuing with surface detection.\n\n")
        }
    }
}

#[derive(Debug, Clone)]
struct UpdateSurfaceReport {
    binaries: Vec<InstalledBinary>,
    registrations: Vec<McpRegistrationReport>,
    zed_extension: ZedExtensionStatus,
    running_mcp: RunningMcpReport,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct InstalledBinary {
    name: String,
    path: Option<PathBuf>,
    resolved_path: Option<PathBuf>,
    version: VersionProbe,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum VersionProbe {
    NotInstalled,
    Found(String),
    Failed(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum McpRegistrationState {
    Registered,
    NativePlugin,
    Missing,
}

impl McpRegistrationState {
    fn label(self) -> &'static str {
        match self {
            Self::Registered => "registered",
            Self::NativePlugin => "native plugin",
            Self::Missing => "missing",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct McpRegistrationReport {
    surface: String,
    state: McpRegistrationState,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ZedExtensionStatus {
    Present(Vec<PathBuf>),
    Absent { searched: Vec<PathBuf> },
    Unknown(String),
}

#[derive(Debug, Clone)]
struct RunningMcpReport {
    processes: Vec<McpProcessStatus>,
    discovery_error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RunningMcpProcess {
    pub(crate) pid: u32,
    pgid: Option<i32>,
    exe: Option<PathBuf>,
    pub(crate) command: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum McpBinaryState {
    Current,
    Stale,
    Newer,
    Unknown,
}

impl McpBinaryState {
    fn label(self) -> &'static str {
        match self {
            Self::Current => "current",
            Self::Stale => "STALE",
            Self::Newer => "newer",
            Self::Unknown => "unknown",
        }
    }
}

#[derive(Debug, Clone)]
struct McpProcessStatus {
    process: RunningMcpProcess,
    binary_state: McpBinaryState,
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    runtime: Option<RuntimeRelease>,
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    restart: Option<ProcessImage>,
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn collect_update_surface_report(
    home: Option<&Path>,
    catalog: &ReleaseCatalog,
    previous: &BTreeMap<u32, ProcessImage>,
) -> UpdateSurfaceReport {
    let binaries = ["artesian", "artesian-mcp"]
        .into_iter()
        .map(|name| detect_installed_binary(name, catalog))
        .collect();
    let native = home
        .map(crate::mcp_doctor::detect_native_plugins)
        .unwrap_or_default();
    let registrations = crate::mcp_registration_status()
        .into_iter()
        .map(|(surface, registered)| {
            let state = if registered {
                McpRegistrationState::Registered
            } else if (surface == "Claude Code (user ~/.claude.json)" && native.claude.is_some())
                || (surface == "Codex" && native.codex.is_some())
                || (surface == crate::mcp_doctor::ANTIGRAVITY_LABEL && native.agy.is_some())
            {
                McpRegistrationState::NativePlugin
            } else {
                McpRegistrationState::Missing
            };
            McpRegistrationReport {
                surface: surface.to_string(),
                state,
            }
        })
        .collect();
    let zed_extension = detect_zed_extension();
    let running_mcp = match discover_update_mcp_processes() {
        Ok(processes) => RunningMcpReport {
            processes: classify_running_mcp_processes(processes, catalog, previous),
            discovery_error: None,
        },
        Err(error) => RunningMcpReport {
            processes: Vec::new(),
            discovery_error: Some(error.to_string()),
        },
    };

    UpdateSurfaceReport {
        binaries,
        registrations,
        zed_extension,
        running_mcp,
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn detect_installed_binary(name: &str, catalog: &ReleaseCatalog) -> InstalledBinary {
    let path = resolve_on_path(name);
    let resolved_path = path.as_deref().and_then(|path| fs::canonicalize(path).ok());
    let version = match path.as_deref() {
        None => VersionProbe::NotInstalled,
        Some(path) => catalog.installed_version(path).map_or_else(
            || VersionProbe::Failed("no trusted installed release metadata".to_string()),
            |release| VersionProbe::Found(format!("{name} {release}")),
        ),
    };
    InstalledBinary {
        name: name.to_string(),
        path,
        resolved_path,
        version,
    }
}

pub(crate) fn resolve_on_path(command: &str) -> Option<PathBuf> {
    let path = Path::new(command);
    if path.components().count() > 1 {
        return path.is_file().then(|| path.to_path_buf());
    }
    env::var_os("PATH").and_then(|paths| {
        env::split_paths(&paths)
            .map(|directory| directory.join(command))
            .find(|candidate| candidate.is_file())
    })
}

pub(crate) fn probe_binary_version(path: &Path) -> VersionProbe {
    match Command::new(path)
        .arg("--version")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
    {
        Ok(output) if output.status.success() => {
            let text = String::from_utf8_lossy(&output.stdout);
            let first_line = text.lines().next().unwrap_or_default().trim();
            if first_line.is_empty() {
                VersionProbe::Failed("version output was empty".to_string())
            } else {
                VersionProbe::Found(first_line.to_string())
            }
        }
        Ok(output) => {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let stdout = String::from_utf8_lossy(&output.stdout);
            let message = stderr
                .lines()
                .chain(stdout.lines())
                .map(str::trim)
                .find(|line| !line.is_empty())
                .unwrap_or("version command failed");
            VersionProbe::Failed(short_message(message))
        }
        Err(error) => VersionProbe::Failed(error.to_string()),
    }
}

fn short_message(message: &str) -> String {
    const MAX: usize = 160;
    let trimmed = message.trim();
    let mut chars = trimmed.chars();
    let shortened = chars.by_ref().take(MAX).collect::<String>();
    if chars.next().is_none() {
        trimmed.to_string()
    } else {
        format!("{shortened}...")
    }
}

fn detect_zed_extension() -> ZedExtensionStatus {
    match crate::home_dir() {
        Ok(home) => detect_zed_extension_under_home(&home),
        Err(error) => ZedExtensionStatus::Unknown(error.to_string()),
    }
}

fn detect_zed_extension_under_home(home: &Path) -> ZedExtensionStatus {
    let searched = zed_extension_roots(home);
    let mut matches = Vec::new();
    for root in &searched {
        matches.extend(find_artesian_dirs(root, 2));
    }
    matches.sort();
    matches.dedup();
    if matches.is_empty() {
        ZedExtensionStatus::Absent { searched }
    } else {
        ZedExtensionStatus::Present(matches)
    }
}

fn zed_extension_roots(home: &Path) -> Vec<PathBuf> {
    let mut roots = vec![
        home.join("Library")
            .join("Application Support")
            .join("Zed")
            .join("extensions"),
        home.join(".local")
            .join("share")
            .join("zed")
            .join("extensions"),
        home.join(".config").join("zed").join("extensions"),
        home.join(".config").join("Zed").join("extensions"),
    ];
    roots.sort();
    roots.dedup();
    roots
}

fn find_artesian_dirs(root: &Path, depth: usize) -> Vec<PathBuf> {
    let Ok(read_dir) = fs::read_dir(root) else {
        return Vec::new();
    };
    let mut matches = Vec::new();
    for entry in read_dir.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let mentions_artesian = path
            .file_name()
            .and_then(|name| name.to_str())
            .map(|name| name.to_ascii_lowercase().contains("artesian"))
            .unwrap_or(false);
        if mentions_artesian {
            matches.push(path.clone());
        }
        if depth > 0 {
            matches.extend(find_artesian_dirs(&path, depth - 1));
        }
    }
    matches
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn classify_running_mcp_processes(
    processes: Vec<RunningMcpProcess>,
    catalog: &ReleaseCatalog,
    previous: &BTreeMap<u32, ProcessImage>,
) -> Vec<McpProcessStatus> {
    processes
        .into_iter()
        .map(|mut process| {
            let image = processes::observe(process.pid, previous.get(&process.pid)).ok();
            // Display the mapped image only. Never present argv as verified executable identity.
            process.exe = image.as_ref().map(|image| image.path.clone());
            let runtime = image
                .as_ref()
                .and_then(|image| catalog.running_version(image));
            let binary_state = match (runtime, catalog.reference) {
                (Some(runtime), Some(reference)) => match runtime.release.cmp(&reference) {
                    std::cmp::Ordering::Less => McpBinaryState::Stale,
                    std::cmp::Ordering::Equal => McpBinaryState::Current,
                    std::cmp::Ordering::Greater => McpBinaryState::Newer,
                },
                _ => McpBinaryState::Unknown,
            };
            // Terminate only old binaries from the installation that Homebrew updated. A
            // separately pinned plugin cache or an unmanaged copy may relaunch at the same version.
            let restart = image.filter(|image| {
                image.stdio_mcp
                    && binary_state == McpBinaryState::Stale
                    && catalog.active_homebrew.is_some()
                    && runtime.is_some_and(|runtime| {
                        matches!(
                            runtime.provenance,
                            Provenance::Homebrew | Provenance::PluginCache
                        )
                    })
            });
            McpProcessStatus {
                process,
                binary_state,
                runtime,
                restart,
            }
        })
        .collect()
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn render_termination_outcome<'a>(targets: impl Iterator<Item = &'a ProcessImage>) -> String {
    use std::fmt::Write as _;

    let mut targets = targets.peekable();
    if targets.peek().is_none() {
        return "Restart: no verified older Homebrew stdio MCP processes eligible for termination.\n".to_string();
    }
    let mut output = String::from("Restart:\n");
    for target in targets {
        let pid = target.pid;
        let _ = match processes::terminate(target, RESTART_GRACE) {
            Ok(Termination::Exited) => writeln!(
                output,
                "  pid={pid} exited after SIGTERM; reconnect the client if needed"
            ),
            Ok(Termination::ExitUnconfirmed) => {
                writeln!(output, "  pid={pid} received SIGTERM; exit unconfirmed")
            }
            Err(error) => writeln!(
                output,
                "  pid={pid} skipped or could not be signaled: {error}"
            ),
        };
    }
    output
}

#[cfg(target_os = "linux")]
fn discover_update_mcp_processes() -> io::Result<Vec<RunningMcpProcess>> {
    discover_running_mcp_processes(false)
}

#[cfg(target_os = "macos")]
fn discover_update_mcp_processes() -> io::Result<Vec<RunningMcpProcess>> {
    // Darwin's -c strips the directory from argv[0] without rendering the arguments.
    // This is a candidate list. The executable and invocation are checked per process.
    let output = Command::new("/bin/ps")
        .args(["-c", "-axo", "pid=,pgid=,command="])
        .env("LC_ALL", "C")
        .output()?;
    if !output.status.success() {
        return Err(io::Error::other("ps failed"));
    }
    Ok(parse_ps_mcp_processes(
        &String::from_utf8_lossy(&output.stdout),
        false,
    ))
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn restart_stale_inference_workers() -> String {
    use std::fmt::Write as _;

    let current_exe = env::current_exe()
        .ok()
        .and_then(|p| fs::canonicalize(p).ok());
    let current_pid = std::process::id();
    let Ok(workers) = discover_running_mcp_processes(true) else {
        return String::new();
    };
    let mut output = String::new();
    for worker in workers {
        if worker.pid == current_pid || !worker.command.contains(aquifer::INFERENCE_WORKER_ARG) {
            continue;
        }
        let Ok(image) = processes::observe(worker.pid, None) else {
            continue;
        };
        let worker_exe = fs::canonicalize(&image.path).unwrap_or_else(|_| image.path.clone());
        let is_stale = current_exe
            .as_ref()
            .is_some_and(|installed| &worker_exe != installed);
        if !is_stale {
            continue;
        }
        let outcome = terminate_worker_pid(worker.pid, RESTART_GRACE);
        let _ = writeln!(
            output,
            "Inference worker restart: pid={} path={} -> {outcome}",
            worker.pid,
            worker_exe.display()
        );
    }
    output
}

#[cfg(unix)]
fn terminate_worker_pid(pid: u32, grace: Duration) -> &'static str {
    let Ok(raw_pid) = i32::try_from(pid) else {
        return "invalid pid";
    };
    let target = nix::unistd::Pid::from_raw(raw_pid);
    if nix::sys::signal::kill(target, nix::sys::signal::Signal::SIGTERM).is_err() {
        return "SIGTERM failed";
    }
    let deadline = std::time::Instant::now() + grace;
    while std::time::Instant::now() < deadline {
        if nix::sys::signal::kill(target, None) == Err(nix::errno::Errno::ESRCH) {
            return "exited after SIGTERM";
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    "SIGTERM sent; exit unconfirmed"
}

#[cfg(target_os = "linux")]
pub(crate) fn discover_running_mcp_processes(
    include_workers: bool,
) -> io::Result<Vec<RunningMcpProcess>> {
    let read_dir = match fs::read_dir("/proc") {
        Ok(read_dir) => read_dir,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error),
    };
    let mut processes = Vec::new();
    for entry in read_dir {
        let entry = entry?;
        let Some(pid) = entry
            .file_name()
            .to_str()
            .and_then(|name| name.parse::<u32>().ok())
        else {
            continue;
        };
        let root = entry.path();
        let comm = fs::read_to_string(root.join("comm")).unwrap_or_default();
        let argv = read_proc_cmdline(&root.join("cmdline"));
        if !is_artesian_mcp_process(&comm, &argv, include_workers) {
            continue;
        }
        let command = if argv.is_empty() {
            comm.trim().to_string()
        } else {
            argv.join(" ")
        };
        processes.push(RunningMcpProcess {
            pid,
            pgid: read_linux_pgid(&root.join("stat")).ok(),
            exe: fs::read_link(root.join("exe")).ok(),
            command,
        });
    }
    processes.sort_by_key(|process| process.pid);
    Ok(processes)
}

#[cfg(target_os = "linux")]
fn read_proc_cmdline(path: &Path) -> Vec<String> {
    fs::read(path)
        .unwrap_or_default()
        .split(|byte| *byte == 0)
        .filter(|part| !part.is_empty())
        .map(|part| String::from_utf8_lossy(part).into_owned())
        .collect()
}

#[cfg(target_os = "linux")]
fn read_linux_pgid(path: &Path) -> io::Result<i32> {
    let stat = fs::read_to_string(path)?;
    let after_comm = stat
        .rsplit_once(") ")
        .map(|(_, rest)| rest)
        .ok_or_else(|| io::Error::other("malformed /proc stat"))?;
    after_comm
        .split_whitespace()
        .nth(2)
        .ok_or_else(|| io::Error::other("missing process group in /proc stat"))?
        .parse::<i32>()
        .map_err(io::Error::other)
}

#[cfg(all(unix, not(target_os = "linux")))]
pub(crate) fn discover_running_mcp_processes(
    include_workers: bool,
) -> io::Result<Vec<RunningMcpProcess>> {
    let output = Command::new("ps")
        .args(["-axo", "pid=,pgid=,comm=,args="])
        .output()?;
    if !output.status.success() {
        return Err(io::Error::other("ps failed"));
    }
    let text = String::from_utf8_lossy(&output.stdout);
    Ok(parse_ps_mcp_processes(&text, include_workers))
}

#[cfg(not(unix))]
pub(crate) fn discover_running_mcp_processes(
    _include_workers: bool,
) -> io::Result<Vec<RunningMcpProcess>> {
    Ok(Vec::new())
}

#[cfg(all(unix, not(target_os = "linux")))]
fn parse_ps_mcp_processes(text: &str, include_workers: bool) -> Vec<RunningMcpProcess> {
    let mut processes = Vec::new();
    for line in text.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let mut fields = line.split_whitespace();
        let Some(pid) = fields.next().and_then(|field| field.parse::<u32>().ok()) else {
            continue;
        };
        let pgid = fields.next().and_then(|field| field.parse::<i32>().ok());
        let comm = fields.next().unwrap_or_default();
        let args = fields.collect::<Vec<_>>().join(" ");
        let argv = args
            .split_whitespace()
            .map(str::to_string)
            .collect::<Vec<_>>();
        if !is_artesian_mcp_process(comm, &argv, include_workers) {
            continue;
        }
        let argv0 = argv.first().map(String::as_str).unwrap_or(comm);
        let exe = if comm.contains('/') {
            Some(PathBuf::from(comm))
        } else if argv0.contains('/') {
            Some(PathBuf::from(argv0))
        } else {
            None
        };
        processes.push(RunningMcpProcess {
            pid,
            pgid,
            exe,
            command: if args.is_empty() {
                comm.to_string()
            } else {
                args.to_string()
            },
        });
    }
    processes.sort_by_key(|process| process.pid);
    processes
}

#[cfg(unix)]
fn is_artesian_mcp_process(comm: &str, argv: &[String], include_workers: bool) -> bool {
    if let [executable, flag] = argv
        && flag == aquifer::INFERENCE_WORKER_ARG
    {
        return include_workers
            && matches!(path_basename(executable), Some("artesian" | "artesian-mcp"));
    }
    path_basename(comm) == Some("artesian-mcp")
        || argv
            .first()
            .and_then(|arg| path_basename(arg))
            .is_some_and(|name| name == "artesian-mcp")
}

#[cfg(unix)]
fn path_basename(path: &str) -> Option<&str> {
    Path::new(path.trim())
        .file_name()
        .and_then(|name| name.to_str())
}

fn render_update_surface_report(report: &UpdateSurfaceReport) -> String {
    let mut output = String::new();
    output.push_str("Installed binaries:\n");
    for binary in &report.binaries {
        match &binary.path {
            Some(path) => {
                output.push_str(&format!("  {}: {}\n", binary.name, path.display()));
                if let Some(resolved) = &binary.resolved_path {
                    output.push_str(&format!("    resolved: {}\n", resolved.display()));
                }
                match &binary.version {
                    VersionProbe::Found(version) => {
                        output.push_str(&format!("    version: {version}\n"));
                    }
                    VersionProbe::Failed(error) => {
                        output.push_str(&format!("    version: unavailable ({error})\n"));
                    }
                    VersionProbe::NotInstalled => {}
                }
            }
            None => {
                output.push_str(&format!("  {}: not found on PATH\n", binary.name));
            }
        }
    }

    output.push_str("\nMCP registrations:\n");
    for registration in &report.registrations {
        output.push_str(&format!(
            "  {}: {}\n",
            registration.surface,
            registration.state.label()
        ));
    }

    output.push_str("\nZed extension:\n");
    match &report.zed_extension {
        ZedExtensionStatus::Present(paths) => {
            for path in paths {
                output.push_str(&format!("  artesian-zed detected: {}\n", path.display()));
            }
        }
        ZedExtensionStatus::Absent { searched } => {
            output.push_str("  artesian-zed not detected");
            if !searched.is_empty() {
                output.push_str(" (searched ");
                output.push_str(
                    &searched
                        .iter()
                        .map(|path| path.display().to_string())
                        .collect::<Vec<_>>()
                        .join(", "),
                );
                output.push(')');
            }
            output.push('\n');
        }
        ZedExtensionStatus::Unknown(error) => {
            output.push_str(&format!("  unable to inspect Zed extensions: {error}\n"));
        }
    }

    output.push_str("\nRunning artesian-mcp processes:\n");
    if let Some(error) = &report.running_mcp.discovery_error {
        output.push_str(&format!("  unable to inspect running processes: {error}\n"));
    } else if report.running_mcp.processes.is_empty() {
        output.push_str("  none detected\n");
    } else {
        for process in &report.running_mcp.processes {
            let exe = process
                .process
                .exe
                .as_ref()
                .map(|path| path.display().to_string())
                .unwrap_or_else(|| "<unknown>".to_string());
            let pgid = process
                .process
                .pgid
                .map(|pgid| pgid.to_string())
                .unwrap_or_else(|| "<unknown>".to_string());
            output.push_str(&format!(
                "  pid={} pgid={} exe={} state={}\n",
                process.process.pid,
                pgid,
                exe,
                process.binary_state.label()
            ));
            #[cfg(any(target_os = "linux", target_os = "macos"))]
            if let Some(runtime) = process.runtime {
                output.push_str(&format!("    running version: {}\n", runtime.release));
            }
            if process.binary_state == McpBinaryState::Unknown {
                output.push_str("    could not verify the running executable's release\n");
            }
            #[cfg(any(target_os = "linux", target_os = "macos"))]
            if process.binary_state == McpBinaryState::Stale && process.restart.is_none() {
                output.push_str(
                    "    automatic termination unavailable for this running image or invocation\n",
                );
            }
        }
    }

    let stale_count = report
        .running_mcp
        .processes
        .iter()
        .filter(|process| process.binary_state == McpBinaryState::Stale)
        .count();
    let unknown_count = report
        .running_mcp
        .processes
        .iter()
        .filter(|process| process.binary_state == McpBinaryState::Unknown)
        .count();
    if stale_count > 0 {
        output.push_str(&format!(
            "\nWARNING: {stale_count} running artesian-mcp process(es) are still on an old binary. Agents keep using those old MCP servers until they are restarted.\n"
        ));
    }
    if unknown_count > 0 {
        output.push_str(&format!(
            "Note: {unknown_count} running artesian-mcp process(es) have an unverified release; inspect or reconnect those clients manually if needed.\n"
        ));
    }
    output.push('\n');
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn inference_workers_are_diagnostic_only() {
        let args = vec![
            "/opt/bin/artesian".into(),
            aquifer::INFERENCE_WORKER_ARG.into(),
        ];
        assert!(is_artesian_mcp_process("artesian", &args, true));
        assert!(!is_artesian_mcp_process("artesian", &args, false));
        assert!(!is_artesian_mcp_process(
            "other",
            &["other".into(), args[1].clone()],
            true
        ));
    }

    #[test]
    fn report_marks_installed_surfaces_and_stale_processes() {
        let current = PathBuf::from("/opt/homebrew/Cellar/artesian/0.5.0/bin/artesian");
        let processes = [
            (
                100,
                100,
                Some(PathBuf::from(
                    "/opt/homebrew/Cellar/artesian/0.4.0/bin/artesian",
                )),
                McpBinaryState::Stale,
            ),
            (101, 101, Some(current.clone()), McpBinaryState::Current),
            (102, 200, None, McpBinaryState::Unknown),
        ]
        .into_iter()
        .map(|(pid, pgid, exe, binary_state)| McpProcessStatus {
            process: RunningMcpProcess {
                pid,
                pgid: Some(pgid),
                exe,
                command: "artesian-mcp".to_string(),
            },
            binary_state,
            #[cfg(any(target_os = "linux", target_os = "macos"))]
            runtime: None,
            #[cfg(any(target_os = "linux", target_os = "macos"))]
            restart: None,
        })
        .collect();
        let report = UpdateSurfaceReport {
            binaries: vec![
                InstalledBinary {
                    name: "artesian".to_string(),
                    path: Some(PathBuf::from("/opt/homebrew/bin/artesian")),
                    resolved_path: Some(current.clone()),
                    version: VersionProbe::Found("artesian 0.5.0".to_string()),
                },
                InstalledBinary {
                    name: "artesian-mcp".to_string(),
                    path: Some(PathBuf::from("/opt/homebrew/bin/artesian-mcp")),
                    resolved_path: Some(current),
                    version: VersionProbe::Found("artesian-mcp 0.5.0".to_string()),
                },
            ],
            registrations: vec![
                McpRegistrationReport {
                    surface: "Claude Code (user ~/.claude.json)".to_string(),
                    state: McpRegistrationState::Registered,
                },
                McpRegistrationReport {
                    surface: "Codex".to_string(),
                    state: McpRegistrationState::NativePlugin,
                },
                McpRegistrationReport {
                    surface: "Zed".to_string(),
                    state: McpRegistrationState::Missing,
                },
            ],
            zed_extension: ZedExtensionStatus::Present(vec![PathBuf::from(
                "/Users/example/.config/zed/extensions/dev/artesian-zed",
            )]),
            running_mcp: RunningMcpReport {
                processes,
                discovery_error: None,
            },
        };

        let text = render_update_surface_report(&report);

        assert!(text.contains("artesian: /opt/homebrew/bin/artesian"));
        assert!(text.contains("version: artesian 0.5.0"));
        assert!(text.contains("Claude Code (user ~/.claude.json): registered"));
        assert!(text.contains("Codex: native plugin"));
        assert!(text.contains("Zed: missing"));
        assert!(text.contains("artesian-zed detected"));
        assert!(text.contains("pid=100 pgid=100"));
        assert!(text.contains("state=STALE"));
        assert!(text.contains("pid=101 pgid=101"));
        assert!(text.contains("state=current"));
        assert!(text.contains("pid=102 pgid=200"));
        assert!(text.contains("state=unknown"));
        assert!(text.contains("WARNING: 1 running artesian-mcp process"));
    }

    #[test]
    fn brew_absence_skips_upgrade_but_has_reportable_guidance() {
        assert_eq!(
            brew_upgrade_plan(false, false),
            BrewUpgradePlan::SkipUnavailable
        );

        let text = render_brew_update_outcome(&BrewUpdateOutcome::Unavailable);

        assert!(text.contains("Homebrew: not found"));
        assert!(text.contains("skipped the brew upgrade"));
        assert!(text.contains("inspect installed surfaces"));
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn brew_bin_linked_detects_linked_and_unlinked_prefixes() {
        use std::os::unix::fs::symlink;

        let dir = artesian_test_support::TempDir::new("update-brew-linked");
        let root = dir.path();
        let cellar_bin = root.join("Cellar/artesian/0.6.2/bin");
        let opt_prefix = root.join("opt/artesian");
        let brew_bin = root.join("bin");
        fs::create_dir_all(&cellar_bin).unwrap();
        fs::create_dir_all(opt_prefix.parent().unwrap()).unwrap();
        fs::create_dir_all(&brew_bin).unwrap();
        fs::write(cellar_bin.join("artesian"), "").unwrap();
        symlink(cellar_bin.parent().unwrap(), &opt_prefix).unwrap();

        let brew = BrewInstall {
            cellar: root.join("Cellar/artesian"),
            prefix: opt_prefix,
        };
        assert!(!brew_bin_linked(&brew));

        symlink(cellar_bin.join("artesian"), brew_bin.join("artesian")).unwrap();
        assert!(brew_bin_linked(&brew));
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
#[path = "update/tests.rs"]
mod identity_tests;
