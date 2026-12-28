// SPDX-License-Identifier: Apache-2.0

//! Fallback platform adapter for unsupported OS targets.

use std::io;

use crate::{SchedulerSpec, SchedulerStatus, TelemetrySnapshot};

pub(crate) fn scheduler_install(_spec: &SchedulerSpec) -> io::Result<SchedulerStatus> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "OS scheduler is not supported on this platform",
    ))
}

pub(crate) fn scheduler_status() -> io::Result<SchedulerStatus> {
    Ok(SchedulerStatus {
        installed: false,
        active: false,
        platform: "fallback",
        unit_path: None,
        schedule_time: None,
        last_run: None,
        detail: Some("unsupported platform".into()),
    })
}

pub(crate) fn scheduler_uninstall() -> io::Result<SchedulerStatus> {
    Ok(SchedulerStatus {
        installed: false,
        active: false,
        platform: "fallback",
        unit_path: None,
        schedule_time: None,
        last_run: None,
        detail: Some("unsupported platform".into()),
    })
}

pub(crate) fn telemetry_snapshot() -> TelemetrySnapshot {
    TelemetrySnapshot {
        free_ram_mb: None,
        total_ram_mb: None,
        thermal_throttled: false,
        on_battery: None,
        memory_pressure_psi: None,
    }
}
