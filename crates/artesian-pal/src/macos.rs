// SPDX-License-Identifier: Apache-2.0

//! macOS platform adapters: launchd plist, vm_stat/sysctl telemetry, Apple Silicon accel.

use std::{
    fs, io,
    path::{Path, PathBuf},
    process::Command,
};

use crate::{
    AccelCapabilities, LAUNCH_AGENT_LABEL, SchedulerSpec, SchedulerStatus, TelemetrySnapshot,
    home_dir, xml_escape,
};

pub fn launch_agent_path() -> io::Result<PathBuf> {
    let home =
        home_dir().ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "HOME is not set"))?;
    Ok(home
        .join("Library")
        .join("LaunchAgents")
        .join(format!("{LAUNCH_AGENT_LABEL}.plist")))
}

/// Render a deterministic `launchd` property list for background upkeep.
pub fn render_launchd_plist(spec: &SchedulerSpec) -> io::Result<String> {
    render_launchd_plist_with_env(spec, &crate::scheduler_env_vars())
}

/// Render a `launchd` plist with explicit environment variables forwarded.
pub fn render_launchd_plist_with_env(
    spec: &SchedulerSpec,
    env_vars: &[(String, String)],
) -> io::Result<String> {
    let (hour, minute) = SchedulerSpec::parse_schedule_time(&spec.schedule_time)?;
    let mut program_args = String::new();
    program_args.push_str(&format!(
        "    <string>{}</string>\n",
        xml_escape(&spec.program.display().to_string())
    ));
    for arg in &spec.args {
        program_args.push_str(&format!("    <string>{}</string>\n", xml_escape(arg)));
    }
    let env_block = if env_vars.is_empty() {
        String::new()
    } else {
        let mut block = String::from("  <key>EnvironmentVariables</key>\n  <dict>\n");
        for (k, v) in env_vars {
            block.push_str(&format!(
                "    <key>{}</key>\n    <string>{}</string>\n",
                xml_escape(k),
                xml_escape(v)
            ));
        }
        block.push_str("  </dict>\n");
        block
    };
    let stdout_log = xml_escape(&spec.log_dir.join("upkeep.stdout.log").display().to_string());
    let stderr_log = xml_escape(&spec.log_dir.join("upkeep.stderr.log").display().to_string());
    let label = xml_escape(&spec.label);
    Ok(format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>{label}</string>
  <key>ProgramArguments</key>
  <array>
{program_args}  </array>
{env_block}  <key>StartCalendarInterval</key>
  <dict>
    <key>Hour</key>
    <integer>{hour}</integer>
    <key>Minute</key>
    <integer>{minute}</integer>
  </dict>
  <key>ProcessType</key>
  <string>Background</string>
  <key>LowPriorityIO</key>
  <true/>
  <key>StandardOutPath</key>
  <string>{stdout_log}</string>
  <key>StandardErrorPath</key>
  <string>{stderr_log}</string>
</dict>
</plist>
"#
    ))
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn scheduler_install(spec: &SchedulerSpec) -> io::Result<SchedulerStatus> {
    let path = launch_agent_path()?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir_all(&spec.log_dir)?;
    let plist = render_launchd_plist(spec)?;
    fs::write(&path, plist)?;

    let _ = Command::new("launchctl")
        .args(["unload", "-w"])
        .arg(&path)
        .output();
    let output = Command::new("launchctl")
        .args(["load", "-w"])
        .arg(&path)
        .output()?;
    let active = output.status.success();
    let detail = if active {
        Some("loaded via launchctl".into())
    } else {
        Some(String::from_utf8_lossy(&output.stderr).trim().to_string())
    };
    Ok(SchedulerStatus {
        installed: true,
        active,
        platform: "macos",
        unit_path: Some(path),
        schedule_time: Some(spec.schedule_time.clone()),
        last_run: None,
        detail,
    })
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn scheduler_status() -> io::Result<SchedulerStatus> {
    let path = launch_agent_path()?;
    let installed = path.exists();
    let schedule_time = if installed {
        fs::read_to_string(&path)
            .ok()
            .and_then(|t| parse_plist_time(&t))
    } else {
        None
    };
    let active = installed
        && Command::new("launchctl")
            .args(["list", LAUNCH_AGENT_LABEL])
            .output()
            .is_ok_and(|o| o.status.success());
    Ok(SchedulerStatus {
        installed,
        active,
        platform: "macos",
        unit_path: installed.then_some(path),
        schedule_time,
        last_run: None,
        detail: None,
    })
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn scheduler_uninstall() -> io::Result<SchedulerStatus> {
    let path = launch_agent_path()?;
    let existed = path.exists();
    if existed {
        let _ = Command::new("launchctl")
            .args(["unload", "-w"])
            .arg(&path)
            .output();
        fs::remove_file(&path)?;
    }
    Ok(SchedulerStatus {
        installed: false,
        active: false,
        platform: "macos",
        unit_path: Some(PathBuf::from(Path::new(&path))),
        schedule_time: None,
        last_run: None,
        detail: Some(if existed {
            "removed launchd plist".into()
        } else {
            "not installed".into()
        }),
    })
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn parse_plist_time(text: &str) -> Option<String> {
    let hour = extract_plist_int(text, "Hour")?;
    let minute = extract_plist_int(text, "Minute")?;
    Some(format!("{hour:02}:{minute:02}"))
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn extract_plist_int(text: &str, key: &str) -> Option<u8> {
    let marker = format!("<key>{key}</key>");
    let after = text.split_once(&marker)?.1;
    let start = after.split_once("<integer>")?.1;
    let num = start.split_once("</integer>")?.0;
    num.trim().parse().ok()
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn telemetry_snapshot() -> TelemetrySnapshot {
    let total_ram_mb = Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()
        .and_then(|o| o.status.success().then_some(o.stdout))
        .and_then(|s| String::from_utf8(s).ok())
        .and_then(|s| s.trim().parse::<u64>().ok())
        .map(|bytes| bytes / (1024 * 1024));

    let free_ram_mb = Command::new("vm_stat")
        .output()
        .ok()
        .and_then(|o| o.status.success().then_some(o.stdout))
        .and_then(|s| String::from_utf8(s).ok())
        .and_then(|text| parse_vm_stat_free_mb(&text));

    let on_battery = Command::new("pmset")
        .args(["-g", "batt"])
        .output()
        .ok()
        .and_then(|o| o.status.success().then_some(o.stdout))
        .and_then(|s| String::from_utf8(s).ok())
        .map(|text| text.contains("Battery Power"));

    TelemetrySnapshot {
        free_ram_mb,
        total_ram_mb,
        thermal_throttled: false,
        on_battery,
        memory_pressure_psi: None,
    }
}

/// Parse reclaimable memory (`free + inactive + speculative`) from macOS `vm_stat`.
pub fn parse_vm_stat_free_mb(text: &str) -> Option<u64> {
    let page_size = text
        .lines()
        .next()
        .and_then(|line| line.split("page size of ").nth(1))
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|n| n.parse::<u64>().ok())
        .unwrap_or(16_384);

    let mut pages = 0u64;
    for line in text.lines() {
        let relevant = line.starts_with("Pages free:")
            || line.starts_with("Pages inactive:")
            || line.starts_with("Pages speculative:")
            || line.starts_with("Pages purgeable:");
        if !relevant {
            continue;
        }
        if let Some(val) = line.split(':').nth(1) {
            let trimmed = val.trim().trim_end_matches('.');
            if let Ok(n) = trimmed.parse::<u64>() {
                pages = pages.saturating_add(n);
            }
        }
    }
    Some((pages.saturating_mul(page_size)) / (1024 * 1024))
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn detect_accel() -> AccelCapabilities {
    let is_arm64 = cfg!(target_arch = "aarch64");
    AccelCapabilities {
        neon: is_arm64,
        mlx: is_arm64,
        metal: is_arm64,
        avx2: false,
        cuda: false,
    }
}
