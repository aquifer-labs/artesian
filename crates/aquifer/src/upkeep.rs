// SPDX-License-Identifier: Apache-2.0

//! Opt-in autonomous memory upkeep pipeline:
//! cursor-paginated dream -> consolidate -> hygiene -> non-destructive TTL prune.
//!
//! Uses Plane D CAS lease (`artesian-control-v1:upkeep-lease`) on Qdrant Server backends
//! and `artesian_pal::PlatformLock` on local backends. Zero `#[cfg(target_os)]` here.

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, HashSet},
    fs,
    io::Write,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use artesian_pal::{NativePlatform, PlatformDefaults, PlatformLock};
use chrono::{DateTime, Utc};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    ConsolidationOptions, DreamOptions, EvictionPolicy, MemoryBackend, MemoryError, MemoryQuery,
    MemoryRecord, MemoryResult, MemoryState, SESSION_RECORD_TAG, consolidation_pass,
    control::{ControlKey, ControlKind, ControlOwner, ControlRequest},
    dream,
    dream_provider::{DreamMode, DreamProviderConfig, run_configured_dream},
    evict,
    governor::UpkeepGovernor,
    is_session_record, write_dream_bundle,
};

pub const UPKEEP_STATE_FILE: &str = "upkeep-state.json";
pub const UPKEEP_BATCH_SIZE: usize = 500;
pub const UPKEEP_LEASE_KEY: &str = "upkeep-lease";
pub const UPKEEP_LEASE_TTL_SECS: i64 = 900;
static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum UpkeepEvictMode {
    /// Report candidates without mutating any record (safe default).
    #[default]
    DryRun,
    /// Soft-archive stale records (`state = Archived` / `Retracted`, never hard delete).
    Archive,
    /// Mark stale records as quarantined (`tags += ["quarantined"]`, `state = Archived`).
    Quarantine,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum UpkeepRole {
    Leader,
    #[default]
    Auto,
    Client,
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
    #[serde(default)]
    pub role: UpkeepRole,
    #[serde(default)]
    pub dream_mode: DreamMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub llm_endpoint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub llm_model: Option<String>,
    #[serde(default = "default_min_free_ram_mb")]
    pub min_free_ram_mb: u64,
    #[serde(default = "default_schedule_time")]
    pub schedule_time: String,
}

fn default_min_free_ram_mb() -> u64 {
    PlatformDefaults::default_min_free_ram_mb()
}

fn default_schedule_time() -> String {
    PlatformDefaults::default_schedule_time().to_string()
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
            role: UpkeepRole::Auto,
            dream_mode: DreamMode::Deterministic,
            llm_endpoint: None,
            llm_model: None,
            min_free_ram_mb: default_min_free_ram_mb(),
            schedule_time: default_schedule_time(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct UpkeepReport {
    pub dream_entries: usize,
    pub consolidated_count: usize,
    pub evicted_candidates: usize,
    pub session_expired_candidates: usize,
    #[serde(default)]
    pub raw_json_dump_candidates: usize,
    #[serde(default)]
    pub dup_superseded_candidates: usize,
    #[serde(default)]
    pub hygiene_missing_title: usize,
    #[serde(default)]
    pub hygiene_missing_lang: usize,
    #[serde(default)]
    pub hygiene_missing_task_keys: usize,
    #[serde(default)]
    pub t3_promotion_candidates: usize,
    #[serde(default)]
    pub records_scanned: usize,
    #[serde(default)]
    pub pages_processed: usize,
    #[serde(default)]
    pub skill_candidates: usize,
    #[serde(default)]
    pub lease_mode: String,
    #[serde(default)]
    pub dream_mode_used: DreamMode,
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
    #[serde(default)]
    pub cursor_watermark: usize,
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
    ClientRole,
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

/// Default persisted state path under unified XDG state dir
/// (`$ARTESIAN_STATE_DIR` -> `$XDG_STATE_HOME/artesian` -> `~/.local/state/artesian`).
pub fn default_upkeep_state_path() -> Option<PathBuf> {
    PlatformDefaults::state_file_for_write(UPKEEP_STATE_FILE)
}

/// Load upkeep state, falling back to legacy `~/.cache/artesian` when reading an unmigrated file.
pub fn load_upkeep_state(path: &Path) -> UpkeepState {
    if let Ok(text) = fs::read_to_string(path)
        && let Ok(state) = serde_json::from_str(&text)
    {
        return state;
    }
    if let Some(file_name) = path.file_name().and_then(|s| s.to_str())
        && let Some(legacy) = PlatformDefaults::legacy_state_dir().map(|d| d.join(file_name))
        && let Ok(text) = fs::read_to_string(legacy)
        && let Ok(state) = serde_json::from_str(&text)
    {
        return state;
    }
    UpkeepState::default()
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
    let pal = NativePlatform::new();
    let write_res = file.write_all(&data).and_then(|()| pal.sync_durable(&file));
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

fn current_owner_host() -> String {
    std::env::var("HOSTNAME")
        .or_else(|_| std::env::var("COMPUTERNAME"))
        .unwrap_or_else(|_| format!("pid-{}", std::process::id()))
}

/// Attempt Plane D CAS lease acquisition on backends exposing a durable `ControlJournal`.
/// Returns `Ok(None)` when the backend has no `ControlJournal` (use `PlatformLock` instead),
/// `Ok(Some(None))` when another active lease holds it, or `Ok(Some(Some(generation)))` when acquired.
async fn try_acquire_plane_d_lease<B: MemoryBackend + ?Sized>(
    backend: &B,
    collection: &str,
    project: Option<&str>,
    now: DateTime<Utc>,
) -> MemoryResult<Option<Option<(ControlKey, crate::control::GenerationId)>>> {
    let Some(journal) = backend.control_journal_for_write().await? else {
        return Ok(None);
    };
    let key = ControlKey {
        kind: ControlKind::UpkeepLease,
        owner: ControlOwner {
            project: project.map(str::to_string),
            ..ControlOwner::default()
        },
        logical_key: format!("{UPKEEP_LEASE_KEY}:{collection}"),
    };
    let current = journal.head(&key).await?;
    if let Some(ref generation) = current
        && let Some(until) = generation.request.visible_until
        && until > now
    {
        return Ok(Some(None));
    }
    let owner = current_owner_host();
    let expires = now + chrono::Duration::seconds(UPKEEP_LEASE_TTL_SECS);
    let mut hasher = Sha256::new();
    hasher.update(
        format!(
            "{owner}:{}:{collection}",
            now.timestamp_nanos_opt().unwrap_or(0)
        )
        .as_bytes(),
    );
    let digest = hasher.finalize();
    let req_id: String = digest.iter().take(8).map(|b| format!("{b:02x}")).collect();
    let request = ControlRequest {
        expected: current.map(|g| g.id),
        request_id: format!("upkeep-{req_id}"),
        fingerprint: format!("sha256:{req_id}"),
        value_ref: format!("owner_host={owner}"),
        recorded_at: Some(now),
        visible_until: Some(expires),
    };
    match journal.commit(&key, request).await? {
        crate::control::ControlOutcome::Committed(generation)
        | crate::control::ControlOutcome::Replayed(generation) => {
            Ok(Some(Some((key, generation.id))))
        }
        crate::control::ControlOutcome::Conflict { .. } => Ok(Some(None)),
    }
}

/// Best-effort release of a Plane D CAS lease once an upkeep cycle exits.
/// If this host crashes before release, the lease expires naturally after `UPKEEP_LEASE_TTL_SECS`.
async fn release_plane_d_lease<B: MemoryBackend + ?Sized>(
    backend: &B,
    lease: Option<(ControlKey, crate::control::GenerationId)>,
) {
    let Some((key, expected)) = lease else {
        return;
    };
    let Ok(Some(journal)) = backend.control_journal_for_write().await else {
        return;
    };
    let now = Utc::now();
    let mut hasher = Sha256::new();
    hasher.update(
        format!(
            "release:{}:{}",
            expected.as_str(),
            now.timestamp_nanos_opt().unwrap_or(0)
        )
        .as_bytes(),
    );
    let digest = hasher.finalize();
    let req_id: String = digest.iter().take(8).map(|b| format!("{b:02x}")).collect();
    let request = ControlRequest {
        expected: Some(expected),
        request_id: format!("upkeep-rel-{req_id}"),
        fingerprint: format!("sha256:{req_id}"),
        value_ref: "released".to_string(),
        recorded_at: Some(now),
        visible_until: Some(now),
    };
    let _ = journal.commit(&key, request).await;
}

fn looks_like_raw_json_dump(record: &MemoryRecord) -> bool {
    let trimmed = record.content.trim();
    trimmed.len() >= 120
        && ((trimmed.starts_with('{') && trimmed.ends_with('}'))
            || (trimmed.starts_with('[') && trimmed.ends_with(']')))
        && serde_json::from_str::<serde_json::Value>(trimmed).is_ok()
}

fn is_t3_promotion_candidate(record: &MemoryRecord) -> bool {
    record.state == MemoryState::Active
        && !is_session_record(record)
        && !record
            .tags
            .iter()
            .any(|t| t == "T3_canonical" || t == "raw")
        && record.useful_count >= 2
        && record.access_count >= 3
        && record.content.trim().len() >= 32
}

/// Run one bounded, single-flight upkeep cycle with cursor pagination (`500`/batch).
pub async fn run_upkeep<B: MemoryBackend + ?Sized>(
    backend: &B,
    policy: &UpkeepPolicy,
    state_path: &Path,
    options: UpkeepRunOptions,
) -> MemoryResult<UpkeepOutcome> {
    if policy.role == UpkeepRole::Client && !options.force {
        return Ok(UpkeepOutcome {
            ran: false,
            skipped: Some(UpkeepSkipReason::ClientRole),
            state: load_upkeep_state(state_path),
        });
    }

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

    let now = Utc::now();
    // 1. Prefer Plane D CAS lease when the backend provides a durable ControlJournal (Qdrant Server).
    let (lease_mode, plane_d_lease, _local_lock_guard) = match try_acquire_plane_d_lease(
        backend,
        &options.collection,
        options.project.as_deref(),
        now,
    )
    .await
    {
        Ok(Some(Some(lease))) => ("plane-d-cas".to_string(), Some(lease), None),
        Ok(Some(None)) => {
            return Ok(UpkeepOutcome {
                ran: false,
                skipped: Some(UpkeepSkipReason::Locked),
                state: load_upkeep_state(state_path),
            });
        }
        Ok(None) | Err(_) => {
            let pal = NativePlatform::new();
            let lock_base = options
                .lock_root
                .clone()
                .or_else(PlatformDefaults::state_dir)
                .unwrap_or_else(std::env::temp_dir);
            let lock_name = format!(
                "upkeep__{}__{}.lock",
                sanitize_lock_part(&options.collection),
                sanitize_lock_part(options.project.as_deref().unwrap_or("all"))
            );
            let lock_path = lock_base.join("locks").join(lock_name);
            let Some(guard) = pal.try_lock(&lock_path)? else {
                return Ok(UpkeepOutcome {
                    ran: false,
                    skipped: Some(UpkeepSkipReason::Locked),
                    state: load_upkeep_state(state_path),
                });
            };
            ("platform-lock".to_string(), None, Some(guard))
        }
    };

    let mut state = load_upkeep_state(state_path);
    if !options.force {
        if let Some(last) = state.last_run_at
            && (now - last).num_seconds() < policy.cooldown_secs as i64
        {
            release_plane_d_lease(backend, plane_d_lease).await;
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
            release_plane_d_lease(backend, plane_d_lease).await;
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
        lease_mode,
        dream_mode_used: policy.dream_mode,
        ..UpkeepReport::default()
    };

    let result: MemoryResult<()> = async {
        let mut query = MemoryQuery::new("");
        query.project = options.project.clone();
        query.all_projects = options.project.is_none();
        query.track_access = Some(false);
        let mut all_records: Vec<_> = backend
            .scan_scoped_records(query, UPKEEP_BATCH_SIZE)
            .await?
            .into_iter()
            .filter(|r| match options.project.as_deref() {
                Some(project) => r.project.as_deref() == Some(project),
                None => true,
            })
            .collect();
        all_records.sort_by(|a, b| a.node_id.cmp(&b.node_id));

        // Cursor-paginated sweep starting at persisted watermark, bounded by UpkeepGovernor.
        let total = all_records.len();
        let start = if state.cursor_watermark >= total {
            0
        } else {
            state.cursor_watermark
        };
        let mut governor = UpkeepGovernor::default();
        let mut records = Vec::new();
        let mut cursor = start;
        while cursor < total {
            let end = (cursor + UPKEEP_BATCH_SIZE).min(total);
            let page = &all_records[cursor..end];
            let approx_tokens: usize = page.iter().map(|r| r.content.len() / 4 + 1).sum();
            if let Err(err) = governor.try_consume_batch(page.len(), approx_tokens) {
                report.notes.push(err);
                break;
            }
            records.extend_from_slice(page);
            report.pages_processed += 1;
            cursor = end;
        }
        report.records_scanned = records.len();
        state.cursor_watermark = if cursor >= total { 0 } else { cursor };

        // Hygiene, duplicate, raw JSON dump, and T3 promotion audits across scanned pages.
        let mut seen_content = HashSet::new();
        for rec in &records {
            if rec.state != MemoryState::Active {
                continue;
            }
            if !rec.metadata.contains_key("title") {
                report.hygiene_missing_title += 1;
            }
            if !rec.metadata.contains_key("lang") {
                report.hygiene_missing_lang += 1;
            }
            if !rec.metadata.contains_key("task_keys") && !rec.metadata.contains_key("task_id") {
                report.hygiene_missing_task_keys += 1;
            }
            if is_t3_promotion_candidate(rec) {
                report.t3_promotion_candidates += 1;
            }
            let norm: String = rec.content.trim().to_ascii_lowercase();
            if norm.len() >= 24 && !seen_content.insert(norm) {
                report.dup_superseded_candidates += 1;
            }
            if looks_like_raw_json_dump(rec) && !rec.tags.iter().any(|t| t == "invariant") {
                report.raw_json_dump_candidates += 1;
                if effective_mode != UpkeepEvictMode::DryRun {
                    let _ = backend.retract(&rec.node_id).await?;
                }
            }
        }

        // 1. Dream pass (DreamProvider Modes 0/1/2/3 + versioned upkeep bundle with DREAMS.md & qualify.jsonl).
        if policy.run_dream {
            let dream_cfg = DreamProviderConfig {
                mode: policy.dream_mode,
                llm_endpoint: policy.llm_endpoint.clone(),
                llm_model: policy.llm_model.clone(),
                api_key_file: None,
                min_free_ram_mb: policy.min_free_ram_mb,
                now,
            };
            let provider_out = run_configured_dream(&records, &dream_cfg)?;
            report.dream_mode_used = provider_out.mode_used;
            report.skill_candidates = provider_out.skill_candidates.len();
            if let Some(reason) = provider_out.fallback_reason {
                report.notes.push(reason);
            }

            if let Some(root) = options.headwater_root.as_deref() {
                if !options.dry_run && effective_mode != UpkeepEvictMode::DryRun {
                    let dream_opts = DreamOptions {
                        diary: true,
                        ..DreamOptions::default()
                    };
                    match dream(&records, &dream_opts, None) {
                        Ok(dream_res) => {
                            report.dream_entries = dream_res.entries.len();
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
                            let _ = fs::write(
                                stage_dir.join("DREAMS.md"),
                                &provider_out.dreams_markdown,
                            );
                            fs::rename(&stage_dir, &final_dir)?;
                        }
                        Err(err) => {
                            report.notes.push(format!("dream skipped: {err}"));
                        }
                    }
                } else {
                    report.dream_entries = provider_out.claims.len();
                }
            } else {
                report.dream_entries = provider_out.claims.len();
                report
                    .notes
                    .push("dream bundle skipped: no local headwater root configured".into());
            }
        }

        // 2. Consolidation pass (non-destructive reporting).
        if policy.run_consolidate {
            let cons_opts = ConsolidationOptions::default();
            let cons = consolidation_pass(&records, &cons_opts);
            report.consolidated_count = cons.dedup_removed;
        }

        // 3. Stale & artesian-session TTL upkeep (never hard-deletes; always preserves invariants).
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
            session_query.all_projects = options.project.is_none();
            session_query.tags = vec![SESSION_RECORD_TAG.into()];
            session_query.track_access = Some(false);
            let session_records: Vec<_> = backend
                .scan_scoped_records(session_query, UPKEEP_BATCH_SIZE)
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

    release_plane_d_lease(backend, plane_d_lease).await;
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

fn sanitize_lock_part(raw: &str) -> String {
    let out: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(64)
        .collect();
    if out.is_empty() {
        "default".into()
    } else {
        out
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
        assert_eq!(
            backend
                .get_node("sess-old")
                .await
                .expect("get")
                .expect("some")
                .state,
            MemoryState::Active
        );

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
    async fn upkeep_without_project_scans_across_all_projects() {
        let dir = std::env::temp_dir().join(format!(
            "artesian-upkeep-all-proj-{}-{}",
            std::process::id(),
            Utc::now().timestamp_nanos_opt().unwrap_or_default()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let backend = FilesBackend::new(&dir);
        for (id, proj) in [
            ("n-alpha", "proj-alpha"),
            ("n-beta", "proj-beta"),
            ("n-shared", "shared"),
        ] {
            let mut mem = StoreMemory::atom(format!("durable record for {proj} project"));
            mem.node_id = Some(id.into());
            mem.project = Some(proj.into());
            backend.store(mem).await.expect("store");
        }
        let policy = UpkeepPolicy {
            enabled: true,
            run_dream: true,
            run_consolidate: false,
            run_evict: false,
            ..UpkeepPolicy::default()
        };
        let out = run_upkeep(
            &backend,
            &policy,
            &dir.join(UPKEEP_STATE_FILE),
            UpkeepRunOptions {
                collection: "multi".into(),
                project: None,
                dry_run: true,
                force: true,
                lock_root: Some(dir.join("locks")),
                ..UpkeepRunOptions::default()
            },
        )
        .await
        .expect("upkeep");
        let report = out.state.last_report.expect("report");
        assert_eq!(
            report.records_scanned, 3,
            "upkeep with project=None must scan all projects, not only 'shared'"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn upkeep_cursor_sweeps_beyond_256_records() {
        let dir = std::env::temp_dir().join(format!(
            "artesian-upkeep-cursor-{}-{}",
            std::process::id(),
            Utc::now().timestamp_nanos_opt().unwrap_or_default()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let backend = FilesBackend::new(&dir);
        for i in 0..550 {
            let mut mem = StoreMemory::atom(format!("durable architecture record number {i}"));
            mem.node_id = Some(format!("node-{i:04}"));
            backend.store(mem).await.expect("store");
        }
        let policy = UpkeepPolicy {
            enabled: true,
            run_dream: true,
            run_consolidate: true,
            run_evict: false,
            ..UpkeepPolicy::default()
        };
        let out = run_upkeep(
            &backend,
            &policy,
            &dir.join(UPKEEP_STATE_FILE),
            UpkeepRunOptions {
                collection: "cursor".into(),
                dry_run: true,
                force: true,
                lock_root: Some(dir.join("locks")),
                ..UpkeepRunOptions::default()
            },
        )
        .await
        .expect("cursor upkeep");
        let report = out.state.last_report.expect("report");
        assert_eq!(report.records_scanned, 550);
        assert_eq!(report.pages_processed, 2);
        assert_eq!(out.state.cursor_watermark, 0);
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
