// SPDX-License-Identifier: Apache-2.0

//! Opt-in autonomous memory upkeep pipeline: dream -> consolidate -> stale/session TTL prune.

#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    fs,
    io::Write,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use chrono::{DateTime, Utc};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    ConsolidationOptions, DreamOptions, EvictionPolicy, MemoryBackend, MemoryError, MemoryQuery,
    MemoryResult, MemoryState, SESSION_RECORD_TAG, SessionLaneLock, consolidation_pass, dream,
    evict, is_session_record, write_dream_bundle,
};

pub const UPKEEP_STATE_FILE: &str = "upkeep-state.json";
static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum UpkeepEvictMode {
    /// Report candidates without mutating any record (safe default).
    #[default]
    DryRun,
    /// Soft-archive stale records (`state = Archived`).
    Archive,
    /// Mark stale records as quarantined (`tags += ["quarantined"]`, `state = Archived`).
    Quarantine,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpkeepPolicy {
    pub enabled: bool,
    pub interval_secs: u64,
    pub cooldown_secs: u64,
    pub idle_secs: u64,
    pub collections: Vec<String>,
    pub projects: Vec<String>,
    pub run_dream: bool,
    pub run_consolidate: bool,
    pub run_evict: bool,
    pub evict_mode: UpkeepEvictMode,
    pub session_ttl_days: u64,
}

impl Default for UpkeepPolicy {
    fn default() -> Self {
        Self {
            enabled: false,
            interval_secs: 21_600,
            cooldown_secs: 3_600,
            idle_secs: 300,
            collections: Vec::new(),
            projects: Vec::new(),
            run_dream: true,
            run_consolidate: true,
            run_evict: true,
            evict_mode: UpkeepEvictMode::DryRun,
            session_ttl_days: 14,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct UpkeepReport {
    pub dream_entries: usize,
    pub consolidated_count: usize,
    pub evicted_candidates: usize,
    pub session_expired_candidates: usize,
    pub evict_mode: UpkeepEvictMode,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct UpkeepState {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_run_at: Option<DateTime<Utc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_success_at: Option<DateTime<Utc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub collection: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_report: Option<UpkeepReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum UpkeepSkipReason {
    Cooldown,
    Interval,
    Locked,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpkeepOutcome {
    pub ran: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skipped: Option<UpkeepSkipReason>,
    pub state: UpkeepState,
}

#[derive(Debug, Clone, Default)]
pub struct UpkeepRunOptions {
    pub collection: String,
    pub project: Option<String>,
    pub headwater_root: Option<PathBuf>,
    pub dry_run: bool,
    pub force: bool,
    pub lock_root: Option<PathBuf>,
}

/// Default persisted state path (`$ARTESIAN_STATE_DIR` -> `$XDG_STATE_HOME/artesian` -> `~/.cache/artesian`).
/// Never writes state into the current working directory.
pub fn default_upkeep_state_path() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("ARTESIAN_STATE_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
    {
        return Some(dir.join(UPKEEP_STATE_FILE));
    }
    if let Some(dir) = std::env::var_os("XDG_STATE_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
    {
        return Some(dir.join("artesian").join(UPKEEP_STATE_FILE));
    }
    std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(|home| {
            PathBuf::from(home)
                .join(".cache")
                .join("artesian")
                .join(UPKEEP_STATE_FILE)
        })
}

pub fn load_upkeep_state(path: &Path) -> UpkeepState {
    fs::read_to_string(path)
        .ok()
        .and_then(|text| serde_json::from_str(&text).ok())
        .unwrap_or_default()
}

pub fn upkeep_state_path_for(base_path: &Path, collection: &str, project: Option<&str>) -> PathBuf {
    let raw = format!("{}\0{}", collection.trim(), project.unwrap_or("").trim());
    let mut hasher = Sha256::new();
    hasher.update(raw.as_bytes());
    let digest = hasher.finalize();
    let short_hash = format!(
        "{:02x}{:02x}{:02x}{:02x}",
        digest[0], digest[1], digest[2], digest[3]
    );
    let slug: String = collection
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .take(32)
        .collect();
    let slug = slug.trim_matches('-');
    let label = if slug.is_empty() { "default" } else { slug };
    let stem = base_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("upkeep-state");
    let file_name = format!("{stem}-{label}-{short_hash}.json");
    match base_path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(file_name),
        _ => PathBuf::from(file_name),
    }
}

pub fn save_upkeep_state(path: &Path, state: &UpkeepState) -> MemoryResult<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let data = serde_json::to_vec_pretty(state)?;
    let nanos = Utc::now().timestamp_nanos_opt().unwrap_or_default();
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(UPKEEP_STATE_FILE);
    let tmp = path.with_file_name(format!(
        ".{file_name}.{}.{}.{}.tmp",
        std::process::id(),
        nanos,
        seq
    ));
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)?;
    let write_res = file.write_all(&data).and_then(|()| file.sync_all());
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(err.into());
    }
    if let Err(err) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(err.into());
    }
    Ok(())
}

/// Run one bounded, single-flight upkeep cycle.
pub async fn run_upkeep<B: MemoryBackend + ?Sized>(
    backend: &B,
    policy: &UpkeepPolicy,
    state_path: &Path,
    options: UpkeepRunOptions,
) -> MemoryResult<UpkeepOutcome> {
    let effective_mode = if options.dry_run {
        UpkeepEvictMode::DryRun
    } else {
        policy.evict_mode
    };
    if !options.dry_run && effective_mode == UpkeepEvictMode::Quarantine {
        return Err(MemoryError::InvalidFile(
            "upkeep evict_mode 'quarantine' is not supported by the backend yet; use 'dry-run' or 'archive'".into(),
        ));
    }

    let lock = match options.lock_root.as_deref() {
        Some(root) => SessionLaneLock::for_root(root),
        None => SessionLaneLock::default_rooted(),
    };
    let lane = format!(
        "upkeep__{}__{}",
        options.collection,
        options.project.as_deref().unwrap_or("all")
    );
    let _guard = match lock.try_acquire_lane(&lane) {
        Ok(Some(guard)) => guard,
        Ok(None) => {
            return Ok(UpkeepOutcome {
                ran: false,
                skipped: Some(UpkeepSkipReason::Locked),
                state: load_upkeep_state(state_path),
            });
        }
        Err(error) => return Err(error),
    };

    let now = Utc::now();
    let mut state = load_upkeep_state(state_path);
    if !options.force {
        if let Some(last) = state.last_run_at
            && (now - last).num_seconds() < policy.cooldown_secs as i64
        {
            return Ok(UpkeepOutcome {
                ran: false,
                skipped: Some(UpkeepSkipReason::Cooldown),
                state,
            });
        }
        if let Some(last_ok) = state.last_success_at
            && policy.interval_secs > 0
            && (now - last_ok).num_seconds() < policy.interval_secs as i64
        {
            return Ok(UpkeepOutcome {
                ran: false,
                skipped: Some(UpkeepSkipReason::Interval),
                state,
            });
        }
    }

    state.last_run_at = Some(now);
    state.collection = Some(options.collection.clone());
    let mut report = UpkeepReport {
        evict_mode: effective_mode,
        ..UpkeepReport::default()
    };

    let result: MemoryResult<()> = async {
        let mut query = MemoryQuery::new("");
        query.project = options.project.clone();
        query.track_access = Some(false);
        let records: Vec<_> = backend
            .scan_scoped_records(query, 256)
            .await?
            .into_iter()
            .filter(|r| match options.project.as_deref() {
                Some(project) => r.project.as_deref() == Some(project),
                None => true,
            })
            .collect();

        // 1. Dream pass (writes to a versioned upkeep directory, never overwriting live headwater files).
        if policy.run_dream {
            if let Some(root) = options.headwater_root.as_deref() {
                let dream_opts = DreamOptions::default();
                match dream(&records, &dream_opts, None) {
                    Ok(dream_res) => {
                        report.dream_entries = dream_res.entries.len();
                        if !options.dry_run && effective_mode != UpkeepEvictMode::DryRun {
                            let upkeep_dir = root.join("upkeep");
                            fs::create_dir_all(&upkeep_dir)?;
                            let stamp = format!(
                                "{}-{}-{}",
                                now.format("%Y%m%dT%H%M%SZ"),
                                std::process::id(),
                                TMP_COUNTER.fetch_add(1, Ordering::Relaxed)
                            );
                            let stage_dir = upkeep_dir.join(format!(".{stamp}.tmp"));
                            let final_dir = upkeep_dir.join(stamp);
                            fs::create_dir_all(&stage_dir)?;
                            if let Err(err) = write_dream_bundle(
                                &dream_res,
                                &dream_opts,
                                &stage_dir,
                                &options.collection,
                            ) {
                                let _ = fs::remove_dir_all(&stage_dir);
                                return Err(MemoryError::Backend(format!(
                                    "failed to write dream bundle: {err}"
                                )));
                            }
                            fs::rename(&stage_dir, &final_dir)?;
                        }
                    }
                    Err(err) => {
                        report.notes.push(format!("dream skipped: {err}"));
                    }
                }
            } else {
                report
                    .notes
                    .push("dream skipped: no local headwater root configured".into());
            }
        }

        // 2. Consolidation pass (non-destructive reporting).
        if policy.run_consolidate {
            let cons_opts = ConsolidationOptions::default();
            let cons = consolidation_pass(&records, &cons_opts);
            report.consolidated_count = cons.dedup_removed;
        }

        // 3. Stale & artesian-session TTL upkeep (never hard-deletes; always preserves invariants and fresh versions).
        if policy.run_evict {
            let eviction_policy = EvictionPolicy {
                ttl_days: Some(policy.session_ttl_days as f32),
                hard: false,
                ..EvictionPolicy::default()
            };
            let evict_report = evict(&records, &eviction_policy);
            report.evicted_candidates = evict_report.archived;

            let mut session_query = MemoryQuery::new("");
            session_query.project = options.project.clone();
            session_query.tags = vec![SESSION_RECORD_TAG.into()];
            session_query.track_access = Some(false);
            let session_records: Vec<_> = backend
                .scan_scoped_records(session_query, 256)
                .await?
                .into_iter()
                .filter(|r| match options.project.as_deref() {
                    Some(project) => r.project.as_deref() == Some(project),
                    None => true,
                })
                .collect();

            let ttl_cutoff = now - chrono::Duration::days(policy.session_ttl_days as i64);
            let mut by_node: BTreeMap<String, Vec<&_>> = BTreeMap::new();
            for record in &session_records {
                if record.state == MemoryState::Active {
                    by_node
                        .entry(record.node_id.clone())
                        .or_default()
                        .push(record);
                }
            }
            for (node_id, versions) in by_node {
                let all_eligible = versions.iter().all(|record| {
                    is_session_record(record)
                        && record.tags.iter().any(|t| t == SESSION_RECORD_TAG)
                        && !record.tags.iter().any(|t| t == "invariant")
                        && record.last_access.unwrap_or(record.created_at) < ttl_cutoff
                });
                if !all_eligible {
                    continue;
                }
                report.session_expired_candidates += 1;
                if effective_mode != UpkeepEvictMode::DryRun {
                    match backend.retract(&node_id).await {
                        Ok(Some(_)) => {}
                        Ok(None) => {
                            return Err(MemoryError::Backend(format!(
                                "upkeep retract returned no record for active expired session {node_id:?}"
                            )));
                        }
                        Err(err) => return Err(err),
                    }
                }
            }
        }
        Ok(())
    }
    .await;

    match result {
        Ok(()) => {
            state.last_success_at = Some(now);
            state.last_report = Some(report);
            state.last_error = None;
            save_upkeep_state(state_path, &state)?;
            Ok(UpkeepOutcome {
                ran: true,
                skipped: None,
                state,
            })
        }
        Err(error) => {
            state.last_error = Some(error.to_string());
            let _ = save_upkeep_state(state_path, &state);
            Err(MemoryError::Backend(format!("upkeep failed: {error}")))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FilesBackend, StoreMemory};

    #[tokio::test]
    async fn upkeep_respects_cooldown_force_and_preserves_invariants() {
        let dir = std::env::temp_dir().join(format!(
            "artesian-upkeep-test-{}-{}",
            std::process::id(),
            Utc::now().timestamp_nanos_opt().unwrap_or_default()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let backend = FilesBackend::new(&dir);
        let state_path = dir.join("state").join(UPKEEP_STATE_FILE);
        let lock_root = dir.join("locks");

        let old = Utc::now() - chrono::Duration::days(30);
        let mut stale_session = StoreMemory::atom("old transient session checkpoint");
        stale_session.node_id = Some("sess-old".into());
        stale_session.tags = vec![SESSION_RECORD_TAG.into()];
        stale_session.created_at = Some(old);
        backend.store(stale_session).await.expect("store session");

        let mut invariant_session = StoreMemory::atom("pinned invariant note");
        invariant_session.node_id = Some("sess-inv".into());
        invariant_session.tags = vec![SESSION_RECORD_TAG.into(), "invariant".into()];
        invariant_session.created_at = Some(old);
        backend
            .store(invariant_session)
            .await
            .expect("store invariant");

        let policy = UpkeepPolicy {
            enabled: true,
            cooldown_secs: 3600,
            run_dream: false,
            run_consolidate: false,
            run_evict: true,
            evict_mode: UpkeepEvictMode::DryRun,
            session_ttl_days: 14,
            ..UpkeepPolicy::default()
        };

        let first = run_upkeep(
            &backend,
            &policy,
            &state_path,
            UpkeepRunOptions {
                collection: "test".into(),
                dry_run: true,
                force: false,
                lock_root: Some(lock_root.clone()),
                ..UpkeepRunOptions::default()
            },
        )
        .await
        .expect("first upkeep");
        assert!(first.ran);
        assert_eq!(
            first
                .state
                .last_report
                .as_ref()
                .expect("report")
                .session_expired_candidates,
            1
        );
        // Dry-run must leave the session active.
        assert_eq!(
            backend
                .get_node("sess-old")
                .await
                .expect("get")
                .expect("some")
                .state,
            MemoryState::Active
        );

        // Second run inside cooldown skips.
        let second = run_upkeep(
            &backend,
            &policy,
            &state_path,
            UpkeepRunOptions {
                collection: "test".into(),
                dry_run: true,
                force: false,
                lock_root: Some(lock_root.clone()),
                ..UpkeepRunOptions::default()
            },
        )
        .await
        .expect("second upkeep");
        assert!(!second.ran);
        assert_eq!(second.skipped, Some(UpkeepSkipReason::Cooldown));

        // Force with Archive retracts stale session and preserves invariant.
        let archive_policy = UpkeepPolicy {
            evict_mode: UpkeepEvictMode::Archive,
            ..policy
        };
        let third = run_upkeep(
            &backend,
            &archive_policy,
            &state_path,
            UpkeepRunOptions {
                collection: "test".into(),
                dry_run: false,
                force: true,
                lock_root: Some(lock_root),
                ..UpkeepRunOptions::default()
            },
        )
        .await
        .expect("third upkeep");
        assert!(third.ran);
        assert_eq!(
            backend
                .get_node("sess-old")
                .await
                .expect("get")
                .expect("some")
                .state,
            MemoryState::Retracted
        );
        assert_eq!(
            backend
                .get_node("sess-inv")
                .await
                .expect("get")
                .expect("some")
                .state,
            MemoryState::Active
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn upkeep_keys_state_per_collection_and_rejects_quarantine() {
        let base = PathBuf::from("/tmp/artesian-upkeep/upkeep-state.json");
        let a = upkeep_state_path_for(&base, "alpha", Some("proj-1"));
        let b = upkeep_state_path_for(&base, "beta", Some("proj-1"));
        let c = upkeep_state_path_for(&base, "alpha", Some("proj-2"));
        assert_ne!(a, b);
        assert_ne!(a, c);

        let dir = std::env::temp_dir().join(format!(
            "artesian-upkeep-quarantine-{}-{}",
            std::process::id(),
            Utc::now().timestamp_nanos_opt().unwrap_or_default()
        ));
        fs::create_dir_all(&dir).expect("mkdir");
        let backend = FilesBackend::new(&dir);
        let policy = UpkeepPolicy {
            enabled: true,
            evict_mode: UpkeepEvictMode::Quarantine,
            ..UpkeepPolicy::default()
        };
        let err = run_upkeep(
            &backend,
            &policy,
            &dir.join(UPKEEP_STATE_FILE),
            UpkeepRunOptions {
                collection: "qtest".into(),
                dry_run: false,
                force: true,
                lock_root: Some(dir.join("locks")),
                ..UpkeepRunOptions::default()
            },
        )
        .await
        .expect_err("quarantine must be rejected when unsupported");
        assert!(err.to_string().contains("quarantine"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn upkeep_never_mutates_access_count_or_last_access() {
        let dir = std::env::temp_dir().join(format!(
            "artesian-upkeep-no-track-{}-{}",
            std::process::id(),
            Utc::now().timestamp_nanos_opt().unwrap_or_default()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let backend = FilesBackend::new(&dir).with_track_access(true);
        let mut mem = StoreMemory::atom("stable architectural fact for maintenance test");
        mem.node_id = Some("node:maint".into());
        mem.project = Some("proj-maint".into());
        let stored = backend.store(mem).await.expect("store");
        assert_eq!(stored.access_count, 0);
        assert_eq!(stored.last_access, None);

        let policy = UpkeepPolicy {
            enabled: true,
            run_dream: true,
            run_consolidate: true,
            run_evict: true,
            evict_mode: UpkeepEvictMode::DryRun,
            ..UpkeepPolicy::default()
        };
        let outcome = run_upkeep(
            &backend,
            &policy,
            &dir.join(UPKEEP_STATE_FILE),
            UpkeepRunOptions {
                collection: "maint".into(),
                project: Some("proj-maint".into()),
                headwater_root: Some(dir.clone()),
                dry_run: true,
                force: true,
                lock_root: Some(dir.join("locks")),
            },
        )
        .await
        .expect("upkeep");
        assert!(outcome.ran);

        // Allow any stray spawned tasks to settle, then verify zero mutation.
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        let after = backend
            .get_node("node:maint")
            .await
            .expect("get")
            .expect("exists");
        assert_eq!(
            after.access_count, 0,
            "maintenance must not bump access_count"
        );
        assert_eq!(
            after.last_access, None,
            "maintenance must not set last_access"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
