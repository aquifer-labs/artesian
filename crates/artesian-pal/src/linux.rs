// SPDX-License-Identifier: Apache-2.0

//! Linux platform adapters: systemd --user timer/service, /proc/meminfo & PSI probes.

use std::{fs, io, path::PathBuf, process::Command};

use crate::{
    AccelCapabilities, SYSTEMD_UNIT_NAME, SchedulerSpec, SchedulerStatus, TelemetrySnapshot,
    home_dir, non_empty_env,
};

pub fn systemd_user_dir() -> io::Result<PathBuf> {
    if let Some(cfg) = non_empty_env("XDG_CONFIG_HOME") {
        return Ok(PathBuf::from(cfg).join("systemd").join("user"));
    }
    let home =
        home_dir().ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "HOME is not set"))?;
    Ok(home.join(".config").join("systemd").join("user"))
}

pub fn render_systemd_service(spec: &SchedulerSpec) -> String {
    render_systemd_service_with_env(spec, &crate::scheduler_env_vars())
}

pub fn render_systemd_service_with_env(
    spec: &SchedulerSpec,
    env_vars: &[(String, String)],
) -> String {
    let mut exec = crate::quote_systemd_arg(&spec.program.display().to_string());
    for arg in &spec.args {
        exec.push(' ');
        exec.push_str(&crate::quote_systemd_arg(arg));
    }
    let mut env_lines = String::new();
    for (k, v) in env_vars {
        if k == "HOME" {
            continue;
        }
        let pair = format!("{k}={v}");
        env_lines.push_str(&format!(
            "Environment={}\n",
            crate::quote_systemd_arg(&pair)
        ));
    }
    let mem_high = spec.memory_high_mb.max(256);
    format!(
        "[Unit]\nDescription=Artesian autonomous memory upkeep\n\n\
[Service]\nType=oneshot\n{env_lines}ExecStart={exec}\nNice=15\nIOSchedulingClass=idle\nMemoryHigh={mem_high}M\n"
    )
}

pub fn render_systemd_timer(spec: &SchedulerSpec) -> io::Result<String> {
    let (hour, minute) = SchedulerSpec::parse_schedule_time(&spec.schedule_time)?;
    Ok(format!(
        "[Unit]\nDescription=Daily Artesian autonomous memory upkeep\n\n\
[Timer]\nOnCalendar=*-*-* {hour:02}:{minute:02}:00\nPersistent=true\n\n\
[Install]\nWantedBy=timers.target\n"
    ))
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn scheduler_install(spec: &SchedulerSpec) -> io::Result<SchedulerStatus> {
    let dir = systemd_user_dir()?;
    fs::create_dir_all(&dir)?;
    let service_path = dir.join(format!("{SYSTEMD_UNIT_NAME}.service"));
    let timer_path = dir.join(format!("{SYSTEMD_UNIT_NAME}.timer"));
    fs::write(&service_path, render_systemd_service(spec))?;
    fs::write(&timer_path, render_systemd_timer(spec)?)?;

    let _ = Command::new("systemctl")
        .args(["--user", "daemon-reload"])
        .output();
    let enable = Command::new("systemctl")
        .args([
            "--user",
            "enable",
            "--now",
            &format!("{SYSTEMD_UNIT_NAME}.timer"),
        ])
        .output()?;
    let active = enable.status.success();
    let detail = if active {
        Some("enabled via systemctl --user".into())
    } else {
        Some(String::from_utf8_lossy(&enable.stderr).trim().to_string())
    };
    Ok(SchedulerStatus {
        installed: true,
        active,
        platform: "linux",
        unit_path: Some(timer_path),
        schedule_time: Some(spec.schedule_time.clone()),
        last_run: None,
        detail,
    })
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn scheduler_status() -> io::Result<SchedulerStatus> {
    let dir = systemd_user_dir()?;
    let timer_path = dir.join(format!("{SYSTEMD_UNIT_NAME}.timer"));
    let installed = timer_path.exists();
    let active = installed
        && Command::new("systemctl")
            .args([
                "--user",
                "is-active",
                "--quiet",
                &format!("{SYSTEMD_UNIT_NAME}.timer"),
            ])
            .status()
            .is_ok_and(|s| s.success());
    let schedule_time = if installed {
        fs::read_to_string(&timer_path).ok().and_then(|t| {
            t.lines().find_map(|line| {
                let cal = line.strip_prefix("OnCalendar=*-*-* ")?;
                let hm = cal.get(..5)?;
                Some(hm.to_string())
            })
        })
    } else {
        None
    };
    Ok(SchedulerStatus {
        installed,
        active,
        platform: "linux",
        unit_path: installed.then_some(timer_path),
        schedule_time,
        last_run: None,
        detail: None,
    })
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn scheduler_uninstall() -> io::Result<SchedulerStatus> {
    let dir = systemd_user_dir()?;
    let service_path = dir.join(format!("{SYSTEMD_UNIT_NAME}.service"));
    let timer_path = dir.join(format!("{SYSTEMD_UNIT_NAME}.timer"));
    let existed = timer_path.exists() || service_path.exists();
    let _ = Command::new("systemctl")
        .args([
            "--user",
            "disable",
            "--now",
            &format!("{SYSTEMD_UNIT_NAME}.timer"),
        ])
        .output();
    let _ = fs::remove_file(&timer_path);
    let _ = fs::remove_file(&service_path);
    let _ = Command::new("systemctl")
        .args(["--user", "daemon-reload"])
        .output();
    Ok(SchedulerStatus {
        installed: false,
        active: false,
        platform: "linux",
        unit_path: Some(timer_path),
        schedule_time: None,
        last_run: None,
        detail: Some(if existed {
            "removed systemd user unit and timer".into()
        } else {
            "not installed".into()
        }),
    })
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn telemetry_snapshot() -> TelemetrySnapshot {
    let meminfo = fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let total_ram_mb = parse_meminfo_mb(&meminfo, "MemTotal:");
    let free_ram_mb = parse_meminfo_mb(&meminfo, "MemAvailable:");
    let psi = fs::read_to_string("/proc/pressure/memory")
        .ok()
        .and_then(|s| parse_psi_some_avg10(&s));
    TelemetrySnapshot {
        free_ram_mb,
        total_ram_mb,
        thermal_throttled: false,
        on_battery: None,
        memory_pressure_psi: psi,
    }
}

pub fn parse_meminfo_mb(text: &str, key: &str) -> Option<u64> {
    let line = text.lines().find(|l| l.starts_with(key))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb / 1024)
}

pub fn parse_psi_some_avg10(text: &str) -> Option<f32> {
    let line = text.lines().find(|l| l.starts_with("some "))?;
    let token = line.split_whitespace().find(|t| t.starts_with("avg10="))?;
    token.strip_prefix("avg10=")?.parse().ok()
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn detect_accel() -> AccelCapabilities {
    let cpuinfo = fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    AccelCapabilities {
        neon: cfg!(target_arch = "aarch64"),
        mlx: false,
        metal: false,
        avx2: cpuinfo.contains("avx2"),
        cuda: std::path::Path::new("/dev/nvidia0").exists(),
    }
}
