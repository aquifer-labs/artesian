// SPDX-License-Identifier: Apache-2.0

//! Windows platform adapters: Task Scheduler XML, LockFileEx retry, memory/power stubs.

use std::{
    fs::{self, File},
    io,
    path::Path,
    process::Command,
    time::Duration,
};

use crate::{
    AccelCapabilities, SchedulerSpec, SchedulerStatus, TelemetrySnapshot, WINDOWS_TASK_NAME,
    xml_escape,
};

/// Render Windows Task Scheduler XML (`StartWhenAvailable=true`, `Priority=7`).
pub fn render_windows_task_xml(spec: &SchedulerSpec) -> io::Result<String> {
    let (hour, minute) = SchedulerSpec::parse_schedule_time(&spec.schedule_time)?;
    let cmd = xml_escape(&crate::quote_windows_arg(
        &spec.program.display().to_string(),
    ));
    let args = xml_escape(
        &spec
            .args
            .iter()
            .map(|a| crate::quote_windows_arg(a))
            .collect::<Vec<_>>()
            .join(" "),
    );
    Ok(format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <Triggers>
    <CalendarTrigger>
      <StartBoundary>2026-01-01T{hour:02}:{minute:02}:00</StartBoundary>
      <Enabled>true</Enabled>
      <ScheduleByDay>
        <DaysInterval>1</DaysInterval>
      </ScheduleByDay>
    </CalendarTrigger>
  </Triggers>
  <Settings>
    <StartWhenAvailable>true</StartWhenAvailable>
    <Priority>7</Priority>
    <DisallowStartIfOnBatteries>true</DisallowStartIfOnBatteries>
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>{cmd}</Command>
      <Arguments>{args}</Arguments>
    </Exec>
  </Actions>
</Task>
"#
    ))
}

#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
pub(crate) fn scheduler_install(spec: &SchedulerSpec) -> io::Result<SchedulerStatus> {
    fs::create_dir_all(&spec.log_dir)?;
    let xml_path = spec.log_dir.join(format!("{WINDOWS_TASK_NAME}.xml"));
    fs::write(&xml_path, render_windows_task_xml(spec)?)?;
    let output = Command::new("schtasks")
        .args(["/Create", "/TN", WINDOWS_TASK_NAME, "/XML"])
        .arg(&xml_path)
        .arg("/F")
        .output()?;
    let active = output.status.success();
    let detail = if active {
        Some("registered via schtasks".into())
    } else {
        Some(String::from_utf8_lossy(&output.stderr).trim().to_string())
    };
    Ok(SchedulerStatus {
        installed: active,
        active,
        platform: "windows",
        unit_path: Some(xml_path),
        schedule_time: Some(spec.schedule_time.clone()),
        last_run: None,
        detail,
    })
}

#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
pub(crate) fn scheduler_status() -> io::Result<SchedulerStatus> {
    let output = Command::new("schtasks")
        .args(["/Query", "/TN", WINDOWS_TASK_NAME])
        .output()?;
    let installed = output.status.success();
    Ok(SchedulerStatus {
        installed,
        active: installed,
        platform: "windows",
        unit_path: None,
        schedule_time: None,
        last_run: None,
        detail: (!installed).then(|| "task not found".into()),
    })
}

#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
pub(crate) fn scheduler_uninstall() -> io::Result<SchedulerStatus> {
    let output = Command::new("schtasks")
        .args(["/Delete", "/TN", WINDOWS_TASK_NAME, "/F"])
        .output()?;
    Ok(SchedulerStatus {
        installed: false,
        active: false,
        platform: "windows",
        unit_path: None,
        schedule_time: None,
        last_run: None,
        detail: Some(String::from_utf8_lossy(&output.stdout).trim().to_string()),
    })
}

#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
pub(crate) fn try_lock_with_retry(path: &Path) -> io::Result<Option<File>> {
    // Windows antivirus/indexer handles briefly return sharing violations (os error 32/33).
    for attempt in 0..4 {
        match crate::std_try_lock_exclusive(path) {
            Ok(res) => return Ok(res),
            Err(err) if matches!(err.raw_os_error(), Some(32 | 33)) && attempt < 3 => {
                std::thread::sleep(Duration::from_millis(15 * (attempt + 1)));
            }
            Err(err) => return Err(err),
        }
    }
    Ok(None)
}

#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
pub(crate) fn telemetry_snapshot() -> TelemetrySnapshot {
    // Safe fallback without unsafe FFI; PowerShell CIM can be queried only when explicitly needed.
    TelemetrySnapshot {
        free_ram_mb: None,
        total_ram_mb: None,
        thermal_throttled: false,
        on_battery: None,
        memory_pressure_psi: None,
    }
}

#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
pub(crate) fn detect_accel() -> AccelCapabilities {
    AccelCapabilities {
        neon: cfg!(target_arch = "aarch64"),
        mlx: false,
        metal: false,
        avx2: cfg!(target_arch = "x86_64"),
        cuda: false,
    }
}
