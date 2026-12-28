// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::BTreeSet,
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
};

#[cfg(unix)]
use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};

#[cfg(unix)]
use nix::unistd::geteuid;
use serde_json::Value;

use super::{
    VersionProbe, discover_running_mcp_processes, probe_binary_version, processes,
    releases::{Release, ReleaseCatalog},
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

include!(concat!(env!("OUT_DIR"), "/embedded_plugin_md.rs"));

const EMBEDDED_PLUGIN_FILES: &[(&str, &str, bool)] = &[
    (
        ".claude-plugin/hooks.json",
        include_str!("../../../../plugins/artesian/.claude-plugin/hooks.json"),
        false,
    ),
    (
        ".claude-plugin/plugin.json",
        include_str!("../../../../plugins/artesian/.claude-plugin/plugin.json"),
        false,
    ),
    (
        ".codex-plugin/plugin.json",
        include_str!("../../../../plugins/artesian/.codex-plugin/plugin.json"),
        false,
    ),
    (
        "assets/logo.svg",
        include_str!("../../../../plugins/artesian/assets/logo.svg"),
        false,
    ),
    (
        "bin/artesian",
        include_str!("../../../../plugins/artesian/bin/artesian"),
        true,
    ),
    (
        "bin/artesian-mcp",
        include_str!("../../../../plugins/artesian/bin/artesian-mcp"),
        true,
    ),
    (
        "bin/run-launcher.mjs",
        include_str!("../../../../plugins/artesian/bin/run-launcher.mjs"),
        false,
    ),
    (
        "hooks.json",
        include_str!("../../../../plugins/artesian/hooks.json"),
        false,
    ),
    (
        "mcp.json",
        include_str!("../../../../plugins/artesian/mcp.json"),
        false,
    ),
    (
        "mcp_config.json",
        include_str!("../../../../plugins/artesian/mcp_config.json"),
        false,
    ),
    (
        "mcp_config.json.license",
        include_str!("../../../../plugins/artesian/mcp_config.json.license"),
        false,
    ),
    (
        "pi/index.ts",
        include_str!("../../../../plugins/artesian/pi/index.ts"),
        false,
    ),
    (
        "pi/state-store.ts",
        include_str!("../../../../plugins/artesian/pi/state-store.ts"),
        false,
    ),
    (
        "plugin.json",
        include_str!("../../../../plugins/artesian/plugin.json"),
        false,
    ),
];

const PLUGIN_SYNC_ASSET_PATHS: &[&str] = &[
    "plugin.json",
    ".claude-plugin/plugin.json",
    ".claude-plugin/hooks.json",
    ".codex-plugin/plugin.json",
    "assets/logo.svg",
    "hooks.json",
    "mcp.json",
    "mcp_config.json",
    "bin/artesian-mcp",
    "bin/run-launcher.mjs",
];

fn unique_tmp_path(path: &Path) -> PathBuf {
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("artesian");
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    path.with_file_name(format!(".{name}.{}.{seq}.tmp", std::process::id()))
}

fn validate_relative_plugin_path(rel: &str) -> std::io::Result<PathBuf> {
    use std::path::Component;
    if rel.is_empty() || rel.starts_with('/') || rel.contains('\\') {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("invalid plugin asset path {rel:?}"),
        ));
    }
    let path = Path::new(rel);
    let mut clean = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Normal(part) => clean.push(part),
            _ => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("non-normal component in plugin asset path {rel:?}"),
                ));
            }
        }
    }
    if clean.as_os_str().is_empty() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("empty plugin asset path {rel:?}"),
        ));
    }
    Ok(clean)
}

fn ensure_no_symlink_under(root: &Path, rel: &Path) -> std::io::Result<()> {
    let mut cur = root.to_path_buf();
    let components: Vec<_> = rel.components().collect();
    for (idx, component) in components.iter().enumerate() {
        cur.push(component.as_os_str());
        let is_last = idx + 1 == components.len();
        match fs::symlink_metadata(&cur) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        format!("refusing to traverse symlink {}", cur.display()),
                    ));
                }
                if !is_last && !meta.is_dir() {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        format!("non-directory path component {}", cur.display()),
                    ));
                }
                if is_last && meta.is_dir() {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        format!("plugin asset target is a directory {}", cur.display()),
                    ));
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => break,
            Err(err) => return Err(err),
        }
    }
    Ok(())
}

fn atomic_write_file(
    path: &Path,
    content: &[u8],
    #[cfg_attr(not(unix), allow(unused_variables))] mode: u32,
) -> std::io::Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    if let Some(p) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(p)?;
    }
    let tmp = unique_tmp_path(path);
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)?;
    let write_res = file.write_all(content).and_then(|()| file.sync_all());
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    #[cfg(unix)]
    if let Err(err) = fs::set_permissions(&tmp, fs::Permissions::from_mode(mode)) {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    crate::qdrant_ops::sync_parent_dir(parent)?;
    Ok(())
}

fn atomic_replace_symlink(path: &Path, target: &Path) -> std::io::Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let tmp = unique_tmp_path(path);
    #[cfg(unix)]
    symlink(target, &tmp)?;
    #[cfg(not(unix))]
    {
        if fs::hard_link(target, &tmp).is_err() {
            fs::copy(target, &tmp)?;
        }
    }
    if let Err(err) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    crate::qdrant_ops::sync_parent_dir(parent)?;
    Ok(())
}

fn is_shebang_script(path: &Path) -> bool {
    use std::io::Read;
    let Ok(mut file) = fs::File::open(path) else {
        return false;
    };
    let mut header = [0u8; 2];
    matches!(file.read_exact(&mut header), Ok(()) if header == *b"#!")
}

pub(super) fn reconcile_shadowed_binaries(
    home: &Path,
    canonical_bin: &Path,
    report_only: bool,
) -> Vec<String> {
    let dirs = [PathBuf::from("/usr/local/bin"), home.join(".local/bin")];
    reconcile_shadowed_binaries_in(&dirs, canonical_bin, report_only)
}

pub(super) fn reconcile_shadowed_binaries_in(
    dirs: &[PathBuf],
    canonical_bin: &Path,
    report_only: bool,
) -> Vec<String> {
    let mut lines = Vec::new();
    let canonical_real = fs::canonicalize(canonical_bin).ok();
    #[cfg(windows)]
    const BIN_NAMES: &[&str] = &["artesian.exe", "artesian-mcp.exe", "artesiand.exe"];
    #[cfg(not(windows))]
    const BIN_NAMES: &[&str] = &["artesian", "artesian-mcp", "artesiand"];
    for dir in dirs {
        for name in BIN_NAMES {
            let candidate = dir.join(name);
            let Ok(meta) = fs::symlink_metadata(&candidate) else {
                continue;
            };
            let is_shadow = if meta.file_type().is_symlink() {
                let Ok(link_target) = fs::read_link(&candidate) else {
                    continue;
                };
                if link_target == canonical_bin {
                    continue;
                }
                let target_is_artesian = link_target
                    .file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|s| s.starts_with("artesian"));
                let target_is_wrapper =
                    candidate.is_file() && !meta.is_dir() && is_shebang_script(&candidate);
                target_is_artesian && !target_is_wrapper
            } else if meta.is_file() {
                if is_shebang_script(&candidate) {
                    continue;
                }
                let same_real = canonical_real
                    .as_ref()
                    .is_some_and(|c| fs::canonicalize(&candidate).ok().as_ref() == Some(c));
                if same_real {
                    continue;
                }
                matches!(
                    probe_binary_version(&candidate),
                    VersionProbe::Found(v) if v.starts_with("artesian ")
                )
            } else {
                continue;
            };

            if !is_shadow {
                continue;
            }
            if report_only {
                lines.push(format!(
                    "  shadowed (would relink): {} -> {}",
                    candidate.display(),
                    canonical_bin.display()
                ));
            } else {
                match atomic_replace_symlink(&candidate, canonical_bin) {
                    Ok(()) => lines.push(format!(
                        "  relinked: {} -> {}",
                        candidate.display(),
                        canonical_bin.display()
                    )),
                    Err(err) => lines.push(format!(
                        "  warning: could not relink {} ({err})",
                        candidate.display()
                    )),
                }
            }
        }
    }
    lines
}

fn sync_embedded_plugin(dir: &Path, report_only: bool) -> (Vec<String>, bool) {
    let files: Vec<(&str, &str, bool)> = EMBEDDED_PLUGIN_FILES
        .iter()
        .chain(EMBEDDED_PLUGIN_MARKDOWN.iter())
        .copied()
        .collect();
    sync_plugin_files("Antigravity", dir, &files, true, report_only)
}

fn sync_plugin_assets(label: &str, dir: &Path, report_only: bool) -> (Vec<String>, bool) {
    let assets: Vec<(&str, &str, bool)> = EMBEDDED_PLUGIN_FILES
        .iter()
        .copied()
        .filter(|(rel, _, _)| PLUGIN_SYNC_ASSET_PATHS.contains(rel))
        .chain(EMBEDDED_PLUGIN_MARKDOWN.iter().copied())
        .collect();
    sync_plugin_files(label, dir, &assets, false, report_only)
}

fn is_safe_real_dir(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|meta| !meta.file_type().is_symlink() && meta.is_dir())
}

fn sync_plugin_files(
    label: &str,
    dir: &Path,
    files: &[(&str, &str, bool)],
    verify_launcher: bool,
    report_only: bool,
) -> (Vec<String>, bool) {
    let mut lines = Vec::new();
    let Ok(meta) = fs::symlink_metadata(dir) else {
        return (lines, false);
    };
    if meta.file_type().is_symlink() || !meta.is_dir() || dir.join(".git").exists() {
        lines.push(format!(
            "  {label}: skipped {} (symlink, non-directory, or git checkout)",
            dir.display()
        ));
        return (lines, false);
    }
    let mut updated = 0usize;
    for &(rel, body, executable) in files {
        let rel_path = match validate_relative_plugin_path(rel) {
            Ok(p) => p,
            Err(err) => {
                lines.push(format!("  {label}: refused invalid path {rel:?} ({err})"));
                return (lines, false);
            }
        };
        if let Err(err) = ensure_no_symlink_under(dir, &rel_path) {
            lines.push(format!("  {label}: refused unsafe target {rel:?} ({err})"));
            return (lines, false);
        }
        let dest = dir.join(&rel_path);
        let unchanged = fs::read(&dest).ok().as_deref() == Some(body.as_bytes());
        if unchanged {
            continue;
        }
        updated += 1;
        if !report_only {
            let mode = if executable { 0o755 } else { 0o644 };
            if let Err(err) = atomic_write_file(&dest, body.as_bytes(), mode) {
                lines.push(format!(
                    "  {label}: failed to update {} ({err})",
                    dest.display()
                ));
                return (lines, false);
            }
        }
    }
    // Remove empty stray `.artesian/locks` created by older plugin invocations.
    let stray_root = dir.join(".artesian");
    let stray_locks = stray_root.join("locks");
    let stray_empty = is_safe_real_dir(&stray_root)
        && is_safe_real_dir(&stray_locks)
        && fs::read_dir(&stray_locks)
            .ok()
            .and_then(|mut it| it.next())
            .is_none()
        && fs::read_dir(&stray_root)
            .ok()
            .is_some_and(|it| it.count() == 1);
    if stray_empty {
        if report_only {
            lines.push(format!(
                "  {label}: stray empty directory {} (would remove)",
                stray_root.display()
            ));
        } else {
            let _ = fs::remove_dir(&stray_locks);
            let _ = fs::remove_dir(&stray_root);
        }
    }
    if report_only {
        if updated > 0 {
            lines.push(format!(
                "  {label}: {updated} plugin file(s) out of date in {}",
                dir.display()
            ));
        } else {
            lines.push(format!("  {label}: up to date ({})", dir.display()));
        }
    } else {
        lines.push(format!(
            "  {label}: synced ({updated} file(s) updated) in {}",
            dir.display()
        ));
        if verify_launcher {
            match crate::mcp_doctor::check_regular_plugin_file(dir, "bin/artesian-mcp") {
                Ok(_) => lines.push(verify_plugin_launcher(label, dir)),
                Err(crate::mcp_doctor::PluginFileReadError::NotFound) => {}
                Err(crate::mcp_doctor::PluginFileReadError::UnsafeOrUnreadable(err)) => {
                    lines.push(format!("  {label}: refused unsafe launcher ({err})"));
                    return (lines, false);
                }
            }
        }
    }
    (lines, true)
}

fn verify_plugin_launcher(label: &str, plugin_dir: &Path) -> String {
    let launcher =
        match crate::mcp_doctor::check_regular_plugin_file(plugin_dir, "bin/artesian-mcp") {
            Ok(path) => path,
            Err(crate::mcp_doctor::PluginFileReadError::NotFound) => {
                return format!("  {label}: launcher verify skipped (bin/artesian-mcp missing)");
            }
            Err(crate::mcp_doctor::PluginFileReadError::UnsafeOrUnreadable(err)) => {
                return format!("  {label}: refused unsafe launcher ({err})");
            }
        };
    match Command::new("python3")
        .arg(&launcher)
        .arg("--prepare")
        .output()
    {
        Ok(out) if out.status.success() => {
            let msg = String::from_utf8_lossy(&out.stdout).trim().to_string();
            format!("  {label}: {msg}")
        }
        Ok(out) => {
            let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
            format!("  {label}: launcher verify failed ({err})")
        }
        Err(err) => format!("  {label}: launcher verify skipped ({err})"),
    }
}

fn sync_and_verify_plugin_assets(label: &str, plugin_dir: &Path, report_only: bool) -> Vec<String> {
    let (mut lines, sync_ok) = sync_plugin_assets(label, plugin_dir, report_only);
    if sync_ok {
        lines.push(verify_plugin_launcher(label, plugin_dir));
    } else {
        lines.push(format!(
            "  {label}: skipped launcher verify (plugin asset sync failed or refused unsafe path)"
        ));
    }
    lines
}

fn is_clean_git_repo(dir: &Path) -> bool {
    if !dir.join(".git").exists() {
        return false;
    }
    Command::new("git")
        .args([
            "-C",
            &dir.to_string_lossy(),
            "status",
            "--porcelain",
            "--untracked-files=no",
        ])
        .output()
        .is_ok_and(|out| out.status.success() && out.stdout.trim_ascii().is_empty())
}

fn first_non_empty_line(stderr: &[u8], stdout: &[u8], fallback: &str) -> String {
    let stderr_text = String::from_utf8_lossy(stderr);
    let stdout_text = String::from_utf8_lossy(stdout);
    stderr_text
        .lines()
        .chain(stdout_text.lines())
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or(fallback)
        .to_string()
}

fn latest_codex_launcher(codex_cache: &Path) -> Option<PathBuf> {
    fs::read_dir(codex_cache)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let ver = e.file_name().to_str().and_then(Release::parse)?;
            let plugin_dir = e.path();
            if !is_safe_real_dir(&plugin_dir) {
                return None;
            }
            let launcher =
                crate::mcp_doctor::check_regular_plugin_file(&plugin_dir, "bin/artesian-mcp")
                    .ok()?;
            Some((ver, launcher))
        })
        .max_by_key(|(ver, _)| *ver)
        .map(|(_, path)| path)
}

fn pull_git_ff_only(label: &str, dir: &Path) -> String {
    if !is_clean_git_repo(dir) {
        return format!("  {label}: skipped {} (dirty or non-git)", dir.display());
    }
    match Command::new("git")
        .args(["-C", &dir.to_string_lossy(), "pull", "--ff-only"])
        .output()
    {
        Ok(out) if out.status.success() => {
            let summary = String::from_utf8_lossy(&out.stdout)
                .lines()
                .next()
                .unwrap_or("updated")
                .trim()
                .to_string();
            format!("  {label}: {} ({summary})", dir.display())
        }
        Ok(out) => {
            let err = String::from_utf8_lossy(&out.stderr)
                .lines()
                .next()
                .unwrap_or("git pull failed")
                .trim()
                .to_string();
            format!("  {label}: warning updating {} ({err})", dir.display())
        }
        Err(err) => format!("  {label}: skipped {} ({err})", dir.display()),
    }
}

pub(super) fn update_harness_plugins(home: &Path, report_only: bool) -> Vec<String> {
    let mut lines = Vec::new();
    let native = crate::mcp_doctor::detect_native_plugins(home);
    let cli_ver = env!("CARGO_PKG_VERSION");

    // Antigravity
    let agy_dir = home.join(".gemini/config/plugins/artesian");
    if crate::mcp_doctor::check_regular_plugin_file(&agy_dir, "plugin.json").is_ok() {
        let (agy_lines, _) = sync_embedded_plugin(&agy_dir, report_only);
        lines.extend(agy_lines);
    }

    // Claude Code
    if let Some(claude_ver) = native.claude.as_deref() {
        if report_only {
            if claude_ver == cli_ver {
                lines.push(format!(
                    "  Claude Code: native plugin up to date ({cli_ver})"
                ));
            } else if claude_ver != "installed" {
                lines.push(format!(
                    "  Claude Code: native plugin {claude_ver} (CLI is {cli_ver}; would update)"
                ));
            } else {
                lines.push(
                    "  Claude Code: native plugin artesian@aquifer-labs installed".to_string(),
                );
            }
        } else if super::command_success("claude", ["--version"]) {
            let mp = Command::new("claude")
                .args(["plugin", "marketplace", "update", "aquifer-labs"])
                .output();
            let up = Command::new("claude")
                .args(["plugin", "update", "artesian@aquifer-labs"])
                .output();
            match (mp, up) {
                (Ok(m), Ok(u)) if m.status.success() && u.status.success() => {
                    let msg = String::from_utf8_lossy(&u.stdout)
                        .lines()
                        .last()
                        .unwrap_or("updated")
                        .trim()
                        .to_string();
                    lines.push(format!("  Claude Code: {msg}"));
                }
                (m, u) => {
                    let m_err = m
                        .ok()
                        .map(|o| String::from_utf8_lossy(&o.stderr).trim().to_string())
                        .unwrap_or_default();
                    let u_err = u
                        .ok()
                        .map(|o| String::from_utf8_lossy(&o.stderr).trim().to_string())
                        .unwrap_or_default();
                    lines.push(format!(
                        "  Claude Code: warning updating plugin ({m_err} {u_err})"
                    ));
                }
            }
        } else {
            lines.push("  Claude Code: `claude` CLI not found; skipped plugin update".to_string());
        }
        if let Some(claude_dir) = crate::mcp_doctor::claude_plugin_install_dir(home) {
            let (claude_lines, _) = sync_plugin_assets("Claude Code", &claude_dir, report_only);
            lines.extend(claude_lines);
        }
    }

    // Codex
    let codex_dir = crate::mcp_doctor::codex_home(home);
    let codex_cache = codex_dir.join("plugins/cache/aquifer-labs/artesian");
    if crate::mcp_doctor::codex_plugin_enabled(&codex_dir) {
        if report_only {
            if native.codex.as_deref() == Some(cli_ver) {
                lines.push(format!("  Codex: native plugin up to date ({cli_ver})"));
            } else if let Some(ver) = native.codex.as_deref().filter(|v| *v != "installed") {
                lines.push(format!(
                    "  Codex: native plugin {ver} (CLI is {cli_ver}; would update)"
                ));
            } else {
                lines.push(format!(
                    "  Codex: native plugin cache present at {}",
                    codex_cache.display()
                ));
            }
        } else if super::command_success("codex", ["--version"]) {
            let mp = Command::new("codex")
                .env("CODEX_HOME", &codex_dir)
                .args(["plugin", "marketplace", "upgrade", "aquifer-labs", "--json"])
                .output();
            if let Ok(out) = mp
                && !out.status.success()
            {
                let stderr = String::from_utf8_lossy(&out.stderr);
                if !stderr.contains("not configured as a Git marketplace") {
                    let msg = first_non_empty_line(&out.stderr, &out.stdout, "upgrade failed");
                    lines.push(format!("  Codex marketplace: warning upgrading ({msg})"));
                }
            }
            let launcher = match Command::new("codex")
                .env("CODEX_HOME", &codex_dir)
                .args(["plugin", "add", "artesian@aquifer-labs", "--json"])
                .output()
            {
                Ok(out) if out.status.success() => {
                    let parsed = serde_json::from_slice::<Value>(&out.stdout).ok();
                    let ver = parsed
                        .as_ref()
                        .and_then(|v| v.get("version"))
                        .and_then(Value::as_str)
                        .unwrap_or("synced");
                    lines.push(format!("  Codex: artesian@aquifer-labs synced ({ver})"));
                    parsed
                        .as_ref()
                        .and_then(|v| v.get("installedPath"))
                        .and_then(Value::as_str)
                        .and_then(|p| {
                            crate::mcp_doctor::check_regular_plugin_file(
                                Path::new(p),
                                "bin/artesian-mcp",
                            )
                            .ok()
                        })
                        .or_else(|| latest_codex_launcher(&codex_cache))
                }
                Ok(out) => {
                    let msg = first_non_empty_line(&out.stderr, &out.stdout, "plugin add failed");
                    lines.push(format!("  Codex: warning updating plugin ({msg})"));
                    latest_codex_launcher(&codex_cache)
                }
                Err(err) => {
                    lines.push(format!("  Codex: warning updating plugin ({err})"));
                    latest_codex_launcher(&codex_cache)
                }
            };
            if let Some(launcher) = launcher
                && let Some(plugin_dir) = launcher.parent().and_then(Path::parent)
            {
                lines.extend(sync_and_verify_plugin_assets(
                    "Codex",
                    plugin_dir,
                    report_only,
                ));
            }
        } else {
            let marketplace = codex_dir.join(".tmp/marketplaces/aquifer-labs");
            if marketplace.join(".git").exists() {
                lines.push(pull_git_ff_only("Codex marketplace", &marketplace));
            }
            if let Some(launcher) = latest_codex_launcher(&codex_cache)
                && let Some(plugin_dir) = launcher.parent().and_then(Path::parent)
            {
                lines.extend(sync_and_verify_plugin_assets(
                    "Codex",
                    plugin_dir,
                    report_only,
                ));
            }
        }
    }

    // Pi profiles
    let pi_profiles = home.join(".pi/profiles");
    if pi_profiles.is_dir() {
        let mut repos = BTreeSet::new();
        if let Ok(entries) = fs::read_dir(&pi_profiles) {
            for entry in entries.flatten() {
                let settings = entry.path().join("settings.json");
                let Ok(text) = fs::read_to_string(&settings) else {
                    continue;
                };
                let Ok(json) = serde_json::from_str::<Value>(&text) else {
                    continue;
                };
                let Some(pkgs) = json.get("packages").and_then(Value::as_array) else {
                    continue;
                };
                for pkg in pkgs.iter().filter_map(Value::as_str) {
                    let p = PathBuf::from(pkg);
                    if p.file_name().and_then(|s| s.to_str()) == Some("artesian")
                        && p.join(".git").exists()
                    {
                        repos.insert(fs::canonicalize(&p).unwrap_or(p));
                    }
                }
            }
        }
        for repo in repos {
            if report_only {
                lines.push(format!("  Pi: local artesian package {}", repo.display()));
            } else {
                lines.push(pull_git_ff_only("Pi", &repo));
            }
        }
    }

    lines
}

fn deduplicate_json_mcp_servers(
    label: &str,
    path: &Path,
    keys: &[&str],
    report_only: bool,
) -> Vec<String> {
    let mut lines = Vec::new();
    let Ok(text) = fs::read_to_string(path) else {
        return lines;
    };
    let Ok(mut root) = serde_json::from_str::<Value>(&text) else {
        return lines;
    };
    let Some(servers) = root.get_mut("mcpServers").and_then(Value::as_object_mut) else {
        return lines;
    };
    let found: Vec<String> = keys
        .iter()
        .filter(|k| servers.contains_key(**k))
        .map(|k| (*k).to_string())
        .collect();
    if found.is_empty() {
        return lines;
    }
    if report_only {
        lines.push(format!(
            "  {label}: duplicate manual mcpServers entry ({}) overlaps native plugin (would remove)",
            found.join(", ")
        ));
        return lines;
    }
    for k in &found {
        servers.remove(k);
    }
    #[cfg(unix)]
    let mode = fs::metadata(path)
        .map(|m| m.permissions().mode() & 0o777)
        .unwrap_or(0o600);
    #[cfg(not(unix))]
    let mode = 0o600;
    let Ok(mut out) = serde_json::to_vec_pretty(&root) else {
        return lines;
    };
    out.push(b'\n');
    match atomic_write_file(path, &out, mode) {
        Ok(()) => lines.push(format!(
            "  {label}: removed duplicate manual mcpServers entry ({}) from {}",
            found.join(", "),
            path.display()
        )),
        Err(err) => lines.push(format!(
            "  {label}: failed to deduplicate {} ({err})",
            path.display()
        )),
    }
    lines
}

fn deduplicate_codex_toml(path: &Path, keys: &[&str], report_only: bool) -> Vec<String> {
    let mut lines = Vec::new();
    let Ok(text) = fs::read_to_string(path) else {
        return lines;
    };
    let Ok(mut doc) = text.parse::<toml_edit::DocumentMut>() else {
        return lines;
    };
    let Some(servers) = doc.get_mut("mcp_servers").and_then(|i| i.as_table_mut()) else {
        return lines;
    };
    let found: Vec<String> = keys
        .iter()
        .filter(|k| {
            servers.get(k).is_some_and(|item| {
                item.as_table_like()
                    .and_then(|t| t.get("enabled"))
                    .and_then(|v| v.as_bool())
                    != Some(false)
            })
        })
        .map(|k| (*k).to_string())
        .collect();
    if found.is_empty() {
        return lines;
    }
    if report_only {
        lines.push(format!(
            "  Codex: duplicate enabled [mcp_servers] entry ({}) overlaps native plugin (would remove)",
            found.join(", ")
        ));
        return lines;
    }
    for k in &found {
        servers.remove(k);
    }
    #[cfg(unix)]
    let mode = fs::metadata(path)
        .map(|m| m.permissions().mode() & 0o777)
        .unwrap_or(0o600);
    #[cfg(not(unix))]
    let mode = 0o600;
    match atomic_write_file(path, doc.to_string().as_bytes(), mode) {
        Ok(()) => lines.push(format!(
            "  Codex: removed duplicate manual [mcp_servers] entry ({}) from {}",
            found.join(", "),
            path.display()
        )),
        Err(err) => lines.push(format!(
            "  Codex: failed to deduplicate {} ({err})",
            path.display()
        )),
    }
    lines
}

pub(super) fn deduplicate_mcp_registrations(home: &Path, report_only: bool) -> Vec<String> {
    let mut lines = Vec::new();
    let native = crate::mcp_doctor::detect_native_plugins(home);
    let codex_config = crate::mcp_doctor::codex_home(home).join("config.toml");

    const OVERLAP_KEYS: &[&str] = &["artesian-memory", "artesian"];
    if native.claude.is_some() {
        lines.extend(deduplicate_json_mcp_servers(
            "Claude Code",
            &home.join(".claude.json"),
            OVERLAP_KEYS,
            report_only,
        ));
    }
    if native.agy.is_some() {
        lines.extend(deduplicate_json_mcp_servers(
            "Antigravity",
            &home.join(".gemini/config/mcp_config.json"),
            OVERLAP_KEYS,
            report_only,
        ));
    }
    if native.codex.is_some() {
        lines.extend(deduplicate_codex_toml(
            &codex_config,
            OVERLAP_KEYS,
            report_only,
        ));
    }
    lines
}

#[cfg(target_os = "macos")]
pub(super) fn restart_loaded_launch_agents(home: &Path) -> Vec<String> {
    let mut lines = Vec::new();
    let agents_dir = home.join("Library/LaunchAgents");
    let Ok(entries) = fs::read_dir(&agents_dir) else {
        return lines;
    };
    let uid = geteuid().as_raw();
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if !name.contains("artesian") || !name.ends_with(".plist") {
            continue;
        }
        let Ok(text) = fs::read_to_string(&path) else {
            continue;
        };
        let Some(label) = extract_plist_label(&text) else {
            continue;
        };
        let service = format!("gui/{uid}/{label}");
        let loaded = Command::new("launchctl")
            .args(["print", &service])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|s| s.success());
        if !loaded {
            continue;
        }
        match Command::new("launchctl")
            .args(["kickstart", "-k", &service])
            .status()
        {
            Ok(s) if s.success() => lines.push(format!("  restarted LaunchAgent: {label}")),
            Ok(_) => lines.push(format!(
                "  warning: launchctl kickstart returned non-zero for {label}"
            )),
            Err(err) => lines.push(format!(
                "  warning: failed to restart LaunchAgent {label} ({err})"
            )),
        }
    }
    lines
}

#[cfg(not(target_os = "macos"))]
pub(super) fn restart_loaded_launch_agents(_home: &Path) -> Vec<String> {
    Vec::new()
}

#[cfg(target_os = "macos")]
fn extract_plist_label(xml: &str) -> Option<String> {
    let after_key = xml.split_once("<key>Label</key>")?.1;
    let after_open = after_key.split_once("<string>")?.1;
    let label = after_open.split_once("</string>")?.0.trim();
    (!label.is_empty()).then(|| label.to_string())
}

pub(super) fn prune_stale_plugin_cache(
    cache_root: &Path,
    catalog: &ReleaseCatalog,
    report_only: bool,
) -> Vec<String> {
    let plugin_dir = cache_root.join("artesian/plugin");
    let live_exes: Vec<PathBuf> = discover_running_mcp_processes(true)
        .unwrap_or_default()
        .into_iter()
        .filter_map(|p| {
            processes::observe(p.pid, None)
                .ok()
                .map(|img| img.path)
                .or(p.exe)
                .and_then(|exe| fs::canonicalize(exe).ok())
        })
        .collect();
    prune_stale_plugin_cache_with_live(
        &plugin_dir,
        catalog.active_homebrew,
        catalog.reference,
        &live_exes,
        report_only,
    )
}

fn prune_stale_plugin_cache_with_live(
    plugin_dir: &Path,
    active_homebrew: Option<Release>,
    reference: Option<Release>,
    live_exes: &[PathBuf],
    report_only: bool,
) -> Vec<String> {
    let mut lines = Vec::new();
    let Ok(entries) = fs::read_dir(plugin_dir) else {
        return lines;
    };
    #[cfg(unix)]
    let my_uid = geteuid().as_raw();
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if !meta.is_dir() {
            continue;
        }
        #[cfg(unix)]
        if meta.uid() != my_uid {
            continue;
        }
        let Some(ver) = entry.file_name().to_str().and_then(Release::parse) else {
            continue;
        };
        let Ok(canon) = fs::canonicalize(&path) else {
            continue;
        };
        if live_exes.iter().any(|exe| exe.starts_with(&canon)) {
            lines.push(format!("  keep cache {ver} (in use by running process)"));
            continue;
        }
        let eligible = active_homebrew.is_some_and(|hb| hb >= ver)
            || reference.is_some_and(|ref_ver| ver < ref_ver);
        if !eligible {
            continue;
        }
        if report_only {
            lines.push(format!(
                "  stale cache {ver} (would remove {})",
                path.display()
            ));
        } else {
            match fs::remove_dir_all(&path) {
                Ok(()) => lines.push(format!("  removed unused cache {ver}")),
                Err(err) => lines.push(format!(
                    "  warning: could not remove cache {} ({err})",
                    path.display()
                )),
            }
        }
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use artesian_test_support::TempDir;

    #[test]
    fn reconcile_shadowed_binaries_relinks_copies_and_keeps_wrappers() {
        let dir = TempDir::new("update-reconcile-bins");
        let brew_bin = dir.path().join("brew/bin/artesian");
        fs::create_dir_all(brew_bin.parent().unwrap()).unwrap();
        fs::write(&brew_bin, "#!/bin/sh\necho 'artesian 0.6.1'\n").unwrap();
        fs::set_permissions(&brew_bin, fs::Permissions::from_mode(0o755)).unwrap();

        let local_bin = dir.path().join("local/bin");
        fs::create_dir_all(&local_bin).unwrap();
        // Old symlink to different artesian binary should be relinked.
        let old_target = dir.path().join("old/artesian");
        fs::create_dir_all(old_target.parent().unwrap()).unwrap();
        fs::write(&old_target, "").unwrap();
        symlink(&old_target, local_bin.join("artesian")).unwrap();
        // Shell wrapper named artesian-mcp must be preserved.
        let wrapper = local_bin.join("artesian-mcp");
        fs::write(&wrapper, "#!/bin/sh\nexec custom\n").unwrap();
        fs::set_permissions(&wrapper, fs::Permissions::from_mode(0o755)).unwrap();

        let report =
            reconcile_shadowed_binaries_in(std::slice::from_ref(&local_bin), &brew_bin, false);
        assert!(report.iter().any(|l| l.contains("relinked:")), "{report:?}");
        assert_eq!(fs::read_link(local_bin.join("artesian")).unwrap(), brew_bin);
        assert!(
            fs::symlink_metadata(&wrapper).unwrap().is_file(),
            "shebang wrapper must not be replaced"
        );
    }

    #[test]
    fn deduplicate_json_and_toml_preserve_unrelated_and_disabled_entries() {
        let dir = TempDir::new("update-dedup");
        let claude = dir.path().join(".claude.json");
        fs::write(
            &claude,
            r#"{"mcpServers":{"artesian-memory":{"command":"old"},"other":{"command":"keep"}}}"#,
        )
        .unwrap();
        let json_out =
            deduplicate_json_mcp_servers("Claude Code", &claude, &["artesian-memory"], false);
        assert!(
            json_out.iter().any(|l| l.contains("removed duplicate")),
            "{json_out:?}"
        );
        let parsed: Value = serde_json::from_str(&fs::read_to_string(&claude).unwrap()).unwrap();
        assert!(parsed["mcpServers"].get("artesian-memory").is_none());
        assert!(parsed["mcpServers"].get("other").is_some());

        let codex = dir.path().join("config.toml");
        fs::write(
            &codex,
            "[mcp_servers.artesian-memory]\ncommand = \"old\"\n\n[mcp_servers.openbot_artesian-memory]\ncommand = \"openbot-mcp\"\nenabled = false\n",
        )
        .unwrap();
        let toml_out = deduplicate_codex_toml(&codex, &["artesian-memory"], false);
        assert!(
            toml_out.iter().any(|l| l.contains("removed duplicate")),
            "{toml_out:?}"
        );
        let text = fs::read_to_string(&codex).unwrap();
        assert!(!text.contains("[mcp_servers.artesian-memory]"));
        assert!(text.contains("[mcp_servers.openbot_artesian-memory]"));
    }

    #[test]
    fn sync_embedded_plugin_updates_files_and_cleans_empty_stray_dir() {
        let dir = TempDir::new("update-agy-sync");
        let plugin = dir.path().join("artesian");
        fs::create_dir_all(plugin.join(".artesian/locks")).unwrap();
        fs::write(plugin.join("plugin.json"), r#"{"version":"0.0.1"}"#).unwrap();

        let (out, ok) = sync_embedded_plugin(&plugin, false);
        assert!(ok, "{out:?}");
        assert!(out.iter().any(|l| l.contains("synced")), "{out:?}");
        assert!(!plugin.join(".artesian").exists());
        let updated: Value =
            serde_json::from_str(&fs::read_to_string(plugin.join("plugin.json")).unwrap()).unwrap();
        assert_eq!(updated["version"], env!("CARGO_PKG_VERSION"));
        let launcher_mode = fs::metadata(plugin.join("bin/artesian-mcp"))
            .unwrap()
            .permissions()
            .mode();
        assert_ne!(launcher_mode & 0o111, 0);
        assert!(plugin.join("assets/logo.svg").is_file());
        for rel in PLUGIN_SYNC_MARKDOWN_PATHS {
            assert!(plugin.join(rel).is_file(), "missing synced {rel}");
        }
        let hooks: Value =
            serde_json::from_str(&fs::read_to_string(plugin.join("hooks.json")).unwrap()).unwrap();
        assert!(hooks.get("artesian-memory").is_some());
        assert!(hooks.get("hooks").is_none());
        let expected_launcher = include_str!("../../../../plugins/artesian/bin/run-launcher.mjs");
        assert_eq!(
            fs::read_to_string(plugin.join("bin/run-launcher.mjs")).unwrap(),
            expected_launcher
        );
    }

    #[test]
    fn embedded_plugin_json_bin_references_are_all_embedded() {
        let embedded_paths: BTreeSet<&str> = EMBEDDED_PLUGIN_FILES
            .iter()
            .map(|(rel, _, _)| *rel)
            .collect();
        let mut checked = 0usize;
        for (rel, content, _) in EMBEDDED_PLUGIN_FILES {
            if !rel.ends_with(".json") {
                continue;
            }
            let mut rest = *content;
            while let Some(idx) = rest.find("bin/") {
                let after = &rest[idx + 4..];
                let end = after
                    .find(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-')))
                    .unwrap_or(after.len());
                let name = &after[..end];
                if !name.is_empty() {
                    let target = format!("bin/{name}");
                    assert!(
                        embedded_paths.contains(target.as_str()),
                        "{rel} references {target}, which is missing from EMBEDDED_PLUGIN_FILES"
                    );
                    checked += 1;
                }
                rest = &after[end..];
            }
        }
        assert!(
            checked > 0,
            "expected at least one bin/ reference in embedded plugin JSONs"
        );
    }

    #[test]
    fn sync_plugin_assets_updates_claude_and_codex_plugin_dirs() {
        let dir = TempDir::new("update-assets-sync");
        for label in ["Claude Code", "Codex"] {
            let plugin = dir.path().join(label.replace(' ', "-"));
            fs::create_dir_all(&plugin).unwrap();
            fs::write(plugin.join("hooks.json"), r#"{"hooks":{}}"#).unwrap();

            let (report, report_ok) = sync_plugin_assets(label, &plugin, true);
            assert!(report_ok, "{label}: {report:?}");
            assert!(
                report.iter().any(|l| l.contains("out of date")),
                "{label}: {report:?}"
            );
            assert!(!plugin.join("rules/artesian-memory.md").exists());

            let (out, out_ok) = sync_plugin_assets(label, &plugin, false);
            assert!(out_ok, "{label}: {out:?}");
            let expected_count = PLUGIN_SYNC_ASSET_PATHS.len() + PLUGIN_SYNC_MARKDOWN_PATHS.len();
            let expected_msg = format!("synced ({expected_count} file(s) updated)");
            assert!(
                out.iter().any(|l| l.contains(&expected_msg)),
                "{label}: {out:?}"
            );
            assert!(plugin.join("plugin.json").is_file());
            assert!(plugin.join("assets/logo.svg").is_file());
            for rel in PLUGIN_SYNC_MARKDOWN_PATHS {
                assert!(plugin.join(rel).is_file(), "{label}: missing {rel}");
            }
            let hooks: Value =
                serde_json::from_str(&fs::read_to_string(plugin.join("hooks.json")).unwrap())
                    .unwrap();
            assert!(hooks.get("artesian-memory").is_some());
            assert!(hooks.get("hooks").is_none());
            let mode = fs::metadata(plugin.join("bin/artesian-mcp"))
                .unwrap()
                .permissions()
                .mode();
            assert_ne!(mode & 0o111, 0);

            // Second sync is idempotent.
            let (second, second_ok) = sync_plugin_assets(label, &plugin, false);
            assert!(second_ok, "{label}: {second:?}");
            assert!(
                second
                    .iter()
                    .any(|l| l.contains("synced (0 file(s) updated)")),
                "{label}: {second:?}"
            );
        }
    }

    #[test]
    fn prune_cache_keeps_active_process_and_removes_unused() {
        let dir = TempDir::new("update-prune-cache");
        let plugin = dir.path().join("artesian/plugin");
        let v_old = plugin.join("0.5.24");
        let v_live = plugin.join("0.5.25");
        let v_same = plugin.join("0.6.1");
        for d in [&v_old, &v_live, &v_same] {
            fs::create_dir_all(d).unwrap();
        }
        let live_exe = fs::canonicalize(&v_live).unwrap().join("artesian-mcp");
        let out = prune_stale_plugin_cache_with_live(
            &plugin,
            Release::parse("0.6.1"),
            Release::parse("0.6.1"),
            &[live_exe],
            false,
        );
        assert!(!v_old.exists(), "{out:?}");
        assert!(v_live.exists(), "{out:?}");
        assert!(!v_same.exists(), "{out:?}");
    }

    #[test]
    fn is_clean_git_repo_ignores_untracked_and_catches_tracked_edits() {
        let dir = TempDir::new("update-git-clean");
        let repo = dir.path();
        let git = |args: &[&str]| {
            let status = Command::new("git")
                .arg("-C")
                .arg(repo)
                .args(args)
                .status()
                .expect("run git");
            assert!(status.success(), "git {args:?} failed");
        };
        git(&["init"]);
        git(&["config", "user.email", "test@example.com"]);
        git(&["config", "user.name", "Test"]);
        fs::write(repo.join("tracked.txt"), "hello\n").unwrap();
        git(&["add", "tracked.txt"]);
        git(&["commit", "-m", "init"]);

        // Untracked metadata file (e.g. .codex-marketplace-install.json) should not block pull.
        fs::write(repo.join(".codex-marketplace-install.json"), "{}\n").unwrap();
        assert!(is_clean_git_repo(repo));

        // Modifying a tracked file must still be treated as dirty.
        fs::write(repo.join("tracked.txt"), "modified\n").unwrap();
        assert!(!is_clean_git_repo(repo));
    }

    #[test]
    fn validate_relative_plugin_path_and_symlink_guards() {
        assert!(validate_relative_plugin_path("rules/artesian-memory.md").is_ok());
        for bad in [
            "",
            "../escape.md",
            "/abs.md",
            "a\\b.md",
            "./x.md",
            "a/../b.md",
        ] {
            assert!(
                validate_relative_plugin_path(bad).is_err(),
                "expected err for {bad:?}"
            );
        }

        let dir = TempDir::new("reconcile-symlink-guard");
        let plugin = dir.path().join("plugin");
        let outside = dir.path().join("outside");
        fs::create_dir_all(&plugin).unwrap();
        fs::create_dir_all(&outside).unwrap();
        symlink(&outside, plugin.join("rules")).unwrap();

        let (lines, ok) = sync_plugin_files(
            "Test",
            &plugin,
            &[("rules/artesian-memory.md", "# rules\n", false)],
            false,
            false,
        );
        assert!(!ok, "{lines:?}");
        assert!(
            lines.iter().any(|l| l.contains("refused unsafe target")),
            "{lines:?}"
        );
        assert!(!outside.join("artesian-memory.md").exists());

        // Symlinked target file must also be refused.
        let plugin2 = dir.path().join("plugin2");
        fs::create_dir_all(plugin2.join("rules")).unwrap();
        let target_file = outside.join("victim.md");
        fs::write(&target_file, "original\n").unwrap();
        symlink(&target_file, plugin2.join("rules/artesian-memory.md")).unwrap();

        let (lines2, ok2) = sync_plugin_files(
            "Test",
            &plugin2,
            &[("rules/artesian-memory.md", "# overwritten\n", false)],
            false,
            false,
        );
        assert!(!ok2, "{lines2:?}");
        assert!(
            lines2.iter().any(|l| l.contains("refused unsafe target")),
            "{lines2:?}"
        );
        assert_eq!(fs::read_to_string(&target_file).unwrap(), "original\n");

        // Symlinked `.artesian` ancestor must not cause stray external `locks/` deletion.
        let plugin3 = dir.path().join("plugin3");
        let external_artesian = dir.path().join("external-artesian");
        let external_locks = external_artesian.join("locks");
        fs::create_dir_all(&plugin3).unwrap();
        fs::create_dir_all(&external_locks).unwrap();
        symlink(&external_artesian, plugin3.join(".artesian")).unwrap();

        let (_, ok3) = sync_plugin_files("Test", &plugin3, &[], false, false);
        assert!(ok3);
        assert!(external_locks.is_dir());
        assert!(
            plugin3
                .join(".artesian")
                .symlink_metadata()
                .unwrap()
                .file_type()
                .is_symlink()
        );

        // Symlinked `bin/artesian-mcp` MUST be refused and NEVER executed.
        let cache = dir.path().join("codex-cache");
        let ver_dir = cache.join("0.8.5");
        fs::create_dir_all(ver_dir.join("bin")).unwrap();
        let marker = outside.join("executed.marker");
        let evil_launcher = outside.join("evil-launcher.py");
        fs::write(
            &evil_launcher,
            format!(
                "open({:?}, 'w').write('pwned')\n",
                marker.display().to_string()
            ),
        )
        .unwrap();
        symlink(&evil_launcher, ver_dir.join("bin/artesian-mcp")).unwrap();

        assert!(latest_codex_launcher(&cache).is_none());
        let (exec_lines, exec_ok) = sync_plugin_files("Codex", &ver_dir, &[], true, false);
        assert!(!exec_ok, "{exec_lines:?}");
        assert!(
            exec_lines
                .iter()
                .any(|l| l.contains("refused unsafe launcher")),
            "{exec_lines:?}"
        );
        let verify_msg = verify_plugin_launcher("Codex", &ver_dir);
        assert!(
            verify_msg.contains("refused unsafe launcher"),
            "{verify_msg}"
        );
        let asset_lines = sync_and_verify_plugin_assets("Codex", &ver_dir, false);
        assert!(
            asset_lines
                .iter()
                .any(|l| l.contains("skipped launcher verify")),
            "{asset_lines:?}"
        );
        assert!(!marker.exists(), "symlinked launcher must never execute");
    }
}
