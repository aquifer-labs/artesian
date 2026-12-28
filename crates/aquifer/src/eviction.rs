// SPDX-License-Identifier: Apache-2.0

//! Memory eviction: soft-archive and hard-delete with auditable forgetting log.
//!
//! Eviction is **non-destructive by default**: records matching the policy are soft-archived
//! (`state = Archived`) rather than deleted. A subsequent `--hard` pass permanently removes
//! records that are already `Archived`. Every decision is appended to an eviction log
//! (`~/.artesian/eviction.jsonl`) so forgetting is auditable.
//!
//! ## Policies (applied in combination; any matching record is evicted)
//! - `--ttl-days N`: archive low-utility records whose `last_access` (or `created_at` if never
//!   accessed) is older than N days; high downstream-use records are protected from age-only TTL.
//! - `--lru`: archive records with the lowest utility-weighted retrieval_strength (computed with
//!   the default [`DecayConfig`]).
//! - `--min-score S`: archive records whose stored search score (from prior find) is below S.
//!   Since `MemoryRecord` has no stored score, this is applied to the decay-adjusted composite.
//! - `--max-keep N`: after other policies, if more than N Active records remain, archive the
//!   lowest-strength ones until only N remain.
//!
//! The caller passes all currently-loaded active records; the function returns the decisions
//! without mutating storage — the caller writes back.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::{
    MemoryRecord, MemoryState,
    decay::{DecayConfig, retrieval_strength},
};

/// One line of the eviction audit log (`~/.artesian/eviction.jsonl`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvictionLogEntry {
    pub ts: DateTime<Utc>,
    pub record_id: String,
    pub node_id: String,
    pub action: EvictionAction,
    pub reason: String,
    /// Retrieval strength at eviction time (diagnostic).
    pub retrieval_strength: f32,
}

impl EvictionLogEntry {
    pub(crate) fn new(
        ts: DateTime<Utc>,
        record: &MemoryRecord,
        action: EvictionAction,
        reason: String,
        retrieval_strength: f32,
    ) -> Self {
        Self {
            ts,
            record_id: record.id.to_string(),
            node_id: record.node_id.clone(),
            action,
            reason,
            retrieval_strength,
        }
    }

    pub(crate) fn delete_now(record_id: String, node_id: String, reason: String) -> Self {
        Self {
            ts: Utc::now(),
            record_id,
            node_id,
            action: EvictionAction::Delete,
            reason,
            retrieval_strength: 0.0,
        }
    }
}

/// The action taken on a record during an eviction pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EvictionAction {
    /// Record moved to `Archived` state (soft-delete).
    Archive,
    /// Record permanently deleted (only applies to already-Archived records with `--hard`).
    Delete,
}

/// Policy options for a single eviction pass.
#[derive(Debug, Clone, Default)]
pub struct EvictionPolicy {
    /// Archive records whose last-access (or created_at) is older than this many days.
    pub ttl_days: Option<f32>,
    /// Archive records with the lowest retrieval strength (LRU-style).
    pub lru: bool,
    /// Archive records whose decay-adjusted strength is below this threshold.
    pub min_strength: Option<f32>,
    /// After all other policies, archive lowest-strength records until at most this many remain.
    pub max_keep: Option<usize>,
    /// When `true`, permanently delete records that are already `Archived` (hard delete).
    /// Does not archive additional records — only cleans up prior soft-archives.
    pub hard: bool,
    /// Decay configuration for strength computation. Defaults to [`DecayConfig::default()`].
    pub decay_config: DecayConfig,
}

/// Result of an eviction pass.
#[derive(Debug, Clone, Default)]
pub struct EvictionReport {
    pub archived: usize,
    pub deleted: usize,
    pub log_entries: Vec<EvictionLogEntry>,
}

/// Run one eviction pass over `records`, returning the decisions without mutating storage.
///
/// - Active records matching any soft-archive policy → `Archive`.
/// - Already-Archived records when `policy.hard` → `Delete`.
/// - Returns the full set of log entries and counts.
pub fn evict(records: &[MemoryRecord], policy: &EvictionPolicy) -> EvictionReport {
    let now = Utc::now();
    let mut log_entries: Vec<EvictionLogEntry> = Vec::new();
    let mut archived_ids: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();

    // Phase 1: hard-delete already-archived records if requested.
    // Protected system/control/compat/revision-head/pending-op/staged/immutable records
    // are NEVER eligible for hard deletion.
    if policy.hard {
        for record in records {
            if record.state == MemoryState::Archived && !is_protected_system_record(record) {
                let strength = retrieval_strength(record, &policy.decay_config, now);
                log_entries.push(EvictionLogEntry::new(
                    now,
                    record,
                    EvictionAction::Delete,
                    "hard delete of already-archived record".to_string(),
                    strength,
                ));
            }
        }
    }

    // Phase 2: soft-archive Active records matching any policy.
    // Inline control/compat records, revision heads, pending ops, and immutable records
    // are NEVER eligible for expiry or eviction.
    let active_records: Vec<&MemoryRecord> = records
        .iter()
        .filter(|r| r.state == MemoryState::Active && !is_protected_system_record(r))
        .collect();

    // Compute strength for all active records once.
    let mut scored: Vec<(&MemoryRecord, f32)> = active_records
        .iter()
        .map(|r| (*r, retrieval_strength(r, &policy.decay_config, now)))
        .collect();

    // Hard `expires_at` policy (§6.1): enforced independently of `useful_count`,
    // while never touching protected system/control/compat/revision-head/pending-op records.
    for (record, strength) in &scored {
        if let Some(expires_at) = parsed_expires_at(record)
            && now >= expires_at
            && archived_ids.insert(record.id.to_string())
        {
            log_entries.push(EvictionLogEntry::new(
                now,
                record,
                EvictionAction::Archive,
                format!("expires_at: hard expired at {}", expires_at.to_rfc3339()),
                *strength,
            ));
        }
    }

    // TTL policy
    if let Some(ttl_days) = policy.ttl_days {
        for (record, strength) in &scored {
            let age_days = age_in_days(record, now);
            if age_days > ttl_days
                && !utility_protected(record, *strength)
                && archived_ids.insert(record.id.to_string())
            {
                log_entries.push(EvictionLogEntry::new(
                    now,
                    record,
                    EvictionAction::Archive,
                    format!("TTL: age {age_days:.1}d > ttl {ttl_days}d"),
                    *strength,
                ));
            }
        }
    }

    // Min-strength policy
    if let Some(min_strength) = policy.min_strength {
        for (record, strength) in &scored {
            if *strength < min_strength && archived_ids.insert(record.id.to_string()) {
                log_entries.push(EvictionLogEntry::new(
                    now,
                    record,
                    EvictionAction::Archive,
                    format!("min-strength: strength {strength:.3} < threshold {min_strength:.3}"),
                    *strength,
                ));
            }
        }
    }

    // LRU / max-keep: sort by strength ascending so the weakest are evicted first.
    if policy.lru || policy.max_keep.is_some() {
        scored.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    }

    // LRU: archive the bottom half (up to 50%) by default when enabled without max_keep.
    // Callers may override via max_keep. If both are set, max_keep wins.
    if policy.lru && policy.max_keep.is_none() {
        let evict_count = (scored.len() / 2).max(1).min(scored.len());
        for (record, strength) in scored.iter().take(evict_count) {
            if archived_ids.insert(record.id.to_string()) {
                log_entries.push(EvictionLogEntry::new(
                    now,
                    record,
                    EvictionAction::Archive,
                    format!("LRU: lowest retrieval strength {strength:.3}"),
                    *strength,
                ));
            }
        }
    }

    // Max-keep: if remaining Active records (not yet marked for archive) exceed the cap,
    // archive the weakest until at most max_keep remain.
    if let Some(max_keep) = policy.max_keep {
        let remaining_active = scored
            .iter()
            .filter(|(r, _)| !archived_ids.contains(r.id.as_str()))
            .count();
        if remaining_active > max_keep {
            let to_evict = remaining_active - max_keep;
            let mut evicted = 0usize;
            for (record, strength) in scored.iter() {
                if evicted >= to_evict {
                    break;
                }
                if archived_ids.contains(record.id.as_str()) {
                    continue;
                }
                archived_ids.insert(record.id.to_string());
                log_entries.push(EvictionLogEntry::new(
                    now,
                    record,
                    EvictionAction::Archive,
                    format!(
                        "max-keep: {remaining_active} active > {max_keep} cap, strength={strength:.3}"
                    ),
                    *strength,
                ));
                evicted += 1;
            }
        }
    }

    let archived = log_entries
        .iter()
        .filter(|e| e.action == EvictionAction::Archive)
        .count();
    let deleted = log_entries
        .iter()
        .filter(|e| e.action == EvictionAction::Delete)
        .count();

    EvictionReport {
        archived,
        deleted,
        log_entries,
    }
}

/// Age of a record in days: time since `last_access` if set, else time since `created_at`.
fn age_in_days(record: &MemoryRecord, now: DateTime<Utc>) -> f32 {
    let ref_time = record.last_access.unwrap_or(record.created_at);
    now.signed_duration_since(ref_time).num_seconds().max(0) as f32 / 86_400.0
}

fn utility_protected(record: &MemoryRecord, strength: f32) -> bool {
    record.useful_count > 0 && strength >= 1.0
}

/// Returns `true` for inline `control`, `compat`, revision heads, pending ops, and `immutable`
/// records that must NEVER be expired or evicted.
pub fn is_protected_system_record(record: &MemoryRecord) -> bool {
    if record.id.as_str() == crate::COMPAT_POINT_ID || record.node_id == crate::COMPAT_POINT_ID {
        return true;
    }
    if let Some(kind) = record.metadata.get("entity_kind") {
        let lower = kind.trim().to_ascii_lowercase();
        if matches!(lower.as_str(), "control" | "compat" | "pending_op") {
            return true;
        }
    }
    if record
        .metadata
        .get("kind")
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("compat"))
    {
        return true;
    }
    if crate::revision::is_staged(record)
        || record.metadata.contains_key("artesian.revision.head")
        || record.metadata.contains_key("pending_op")
        || record
            .metadata
            .get("artesian.revision.phase")
            .is_some_and(|v| v.trim().eq_ignore_ascii_case("staged"))
        || record
            .metadata
            .get("phase")
            .is_some_and(|v| v.trim().eq_ignore_ascii_case("staged"))
    {
        return true;
    }
    if record.tags.iter().any(|t| {
        matches!(
            t.as_str(),
            "revision-head" | "pending-op" | "control" | "compat"
        )
    }) {
        return true;
    }
    if record
        .metadata
        .get("immutable")
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("true"))
    {
        return true;
    }
    crate::v2_ext::V2Ext::from_metadata(&record.metadata)
        .ok()
        .flatten()
        .and_then(|ext| ext.immutable)
        .unwrap_or(false)
}

fn parsed_expires_at(record: &MemoryRecord) -> Option<DateTime<Utc>> {
    let raw = record
        .metadata
        .get(crate::v2_ext::EXPIRES_AT_METADATA_KEY)?;
    DateTime::parse_from_rfc3339(raw.trim())
        .ok()
        .map(|dt| dt.with_timezone(&Utc))
}

/// Resolve the default eviction audit log path.
///
/// Precedence:
/// 1. `ARTESIAN_EVICTION_LOG` (when set to an absolute file path)
/// 2. `ARTESIAN_STATE_DIR` (when set to an absolute directory; appends `eviction.jsonl`)
/// 3. `XDG_STATE_HOME` (when set to an absolute directory; appends `artesian/eviction.jsonl`)
/// 4. `~/.artesian/eviction.jsonl`
pub fn resolve_eviction_log_path() -> std::path::PathBuf {
    if let Some(path) = std::env::var_os("ARTESIAN_EVICTION_LOG")
        .map(std::path::PathBuf::from)
        .filter(|path| path.is_absolute())
    {
        return path;
    }
    if let Some(dir) = std::env::var_os("ARTESIAN_STATE_DIR")
        .map(std::path::PathBuf::from)
        .filter(|root| root.is_absolute())
    {
        return dir.join("eviction.jsonl");
    }
    let dir = std::env::var_os("XDG_STATE_HOME")
        .map(std::path::PathBuf::from)
        .filter(|root| root.is_absolute())
        .map(|root| root.join("artesian"))
        .unwrap_or_else(|| {
            std::env::home_dir()
                .unwrap_or_else(|| ".".into())
                .join(".artesian")
        });
    dir.join("eviction.jsonl")
}

/// Append eviction log entries to an explicit file path, creating parent directories if needed.
pub fn append_eviction_log_to(
    log_path: &std::path::Path,
    entries: &[EvictionLogEntry],
) -> std::io::Result<()> {
    if entries.is_empty() {
        return Ok(());
    }
    if let Some(parent) = log_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)?;
    }
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_path)?;
    for entry in entries {
        let line =
            serde_json::to_string(entry).map_err(|e| std::io::Error::other(e.to_string()))?;
        writeln!(file, "{line}")?;
    }
    Ok(())
}

pub(crate) fn append_eviction_log_for(
    explicit_path: Option<&std::path::Path>,
    entries: &[EvictionLogEntry],
) -> std::io::Result<()> {
    match explicit_path {
        Some(path) => append_eviction_log_to(path, entries),
        None => append_eviction_log(entries),
    }
}

/// Append eviction log entries to the resolved audit log path
/// (`ARTESIAN_EVICTION_LOG`, `$ARTESIAN_STATE_DIR/eviction.jsonl`,
/// `$XDG_STATE_HOME/artesian/eviction.jsonl`, or `~/.artesian/eviction.jsonl`),
/// creating parent directories if needed.
///
/// On failure, the function returns the error rather than silently swallowing it,
/// so the caller can decide whether to treat it as fatal.
pub fn append_eviction_log(entries: &[EvictionLogEntry]) -> std::io::Result<()> {
    if entries.is_empty() {
        return Ok(());
    }
    let log_path = resolve_eviction_log_path();
    append_eviction_log_to(&log_path, entries)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use chrono::{Duration, Utc};

    use super::*;
    use crate::{MemoryId, MemoryTier};

    fn make_record(id: &str, last_access_days_ago: Option<f32>, count: u32) -> MemoryRecord {
        let mut r = MemoryRecord::new(
            MemoryId::new(id),
            format!("node:{id}"),
            format!("content for {id}"),
            Vec::new(),
            BTreeMap::new(),
            MemoryTier::L1Atom,
        );
        r.access_count = count;
        r.last_access = last_access_days_ago
            .map(|days| Utc::now() - Duration::seconds((days * 86_400.0) as i64));
        r
    }

    fn make_useful_record(
        id: &str,
        last_access_days_ago: Option<f32>,
        useful: u32,
    ) -> MemoryRecord {
        let mut record = make_record(id, last_access_days_ago, 0);
        record.useful_count = useful;
        record
    }

    fn make_archived(id: &str) -> MemoryRecord {
        let mut r = make_record(id, Some(200.0), 0);
        r.state = MemoryState::Archived;
        r
    }

    #[test]
    fn ttl_archives_old_records() {
        let old = make_record("old", Some(100.0), 0);
        let fresh = make_record("fresh", Some(1.0), 5);
        let policy = EvictionPolicy {
            ttl_days: Some(30.0),
            ..EvictionPolicy::default()
        };
        let report = evict(&[old, fresh], &policy);
        assert_eq!(report.archived, 1);
        assert!(report.log_entries.iter().any(|e| e.record_id == "old"));
        assert!(!report.log_entries.iter().any(|e| e.record_id == "fresh"));
    }

    #[test]
    fn lru_archives_weakest() {
        let weak = make_record("weak", Some(120.0), 0);
        let strong = make_record("strong", Some(1.0), 20);
        let policy = EvictionPolicy {
            lru: true,
            ..EvictionPolicy::default()
        };
        let report = evict(&[weak.clone(), strong], &policy);
        // LRU should archive at least the weakest record
        assert!(report.archived >= 1);
        assert!(report.log_entries.iter().any(|e| e.record_id == "weak"));
    }

    #[test]
    fn hard_deletes_archived_records() {
        let archived = make_archived("old-archived");
        let active = make_record("active", Some(1.0), 5);
        let policy = EvictionPolicy {
            hard: true,
            ..EvictionPolicy::default()
        };
        let report = evict(&[archived, active], &policy);
        assert_eq!(report.deleted, 1);
        assert_eq!(report.archived, 0); // hard does not re-archive
        assert!(
            report
                .log_entries
                .iter()
                .any(|e| e.record_id == "old-archived" && e.action == EvictionAction::Delete)
        );
    }

    #[test]
    fn max_keep_archives_excess() {
        let records: Vec<MemoryRecord> = (0..5)
            .map(|i| make_record(&format!("r{i}"), Some((i as f32 + 1.0) * 20.0), 0))
            .collect();
        let policy = EvictionPolicy {
            max_keep: Some(2),
            ..EvictionPolicy::default()
        };
        let report = evict(&records, &policy);
        assert_eq!(report.archived, 3, "should archive 3 to keep only 2");
    }

    #[test]
    fn utility_weighted_eviction_keeps_old_useful_record() {
        // Under §6.2 bounded soft-decay, utility multiplies recency `r` (so ancient unused
        // records still decay toward 0.3), while recently-active useful records beat equally
        // aged non-useful records.
        let mut old_useful = make_useful_record("old-useful", Some(5.0), 10);
        old_useful.access_count = 5;
        let fresh_unused = make_record("fresh-unused", Some(5.0), 5);
        let policy = EvictionPolicy {
            max_keep: Some(1),
            ..EvictionPolicy::default()
        };

        let report = evict(&[old_useful, fresh_unused], &policy);

        assert_eq!(report.archived, 1);
        assert!(
            report
                .log_entries
                .iter()
                .any(|entry| entry.record_id == "fresh-unused")
        );
        assert!(
            !report
                .log_entries
                .iter()
                .any(|entry| entry.record_id == "old-useful")
        );
    }

    #[test]
    fn ttl_does_not_prune_old_useful_record_by_age_alone() {
        let old_useful = make_useful_record("old-useful", Some(180.0), 10);
        let old_unused = make_record("old-unused", Some(180.0), 0);
        let policy = EvictionPolicy {
            ttl_days: Some(30.0),
            ..EvictionPolicy::default()
        };

        let report = evict(&[old_useful, old_unused], &policy);

        assert_eq!(report.archived, 1);
        assert!(
            report
                .log_entries
                .iter()
                .any(|entry| entry.record_id == "old-unused")
        );
        assert!(
            !report
                .log_entries
                .iter()
                .any(|entry| entry.record_id == "old-useful")
        );
    }

    #[test]
    fn archived_records_excluded_from_soft_archive() {
        // Already-archived records should not be double-counted by TTL.
        let archived = make_archived("old-already");
        let policy = EvictionPolicy {
            ttl_days: Some(1.0), // very short TTL
            ..EvictionPolicy::default()
        };
        let report = evict(&[archived], &policy);
        // The already-archived record is not an Active record → not touched by TTL.
        assert_eq!(report.archived, 0);
    }

    #[test]
    fn hard_expires_at_expires_despite_high_useful_count_but_never_expires_system_records() {
        let past = (Utc::now() - Duration::days(2)).to_rfc3339();
        let mut useful_expired = make_useful_record("useful-expired", Some(0.0), 10_000);
        useful_expired.access_count = 50;
        useful_expired
            .metadata
            .insert(crate::v2_ext::EXPIRES_AT_METADATA_KEY.into(), past.clone());

        let mut control = make_record("ctrl", Some(365.0), 0);
        control
            .metadata
            .insert("entity_kind".into(), "control".into());
        control
            .metadata
            .insert(crate::v2_ext::EXPIRES_AT_METADATA_KEY.into(), past.clone());

        let mut compat = make_record(crate::COMPAT_POINT_ID, Some(365.0), 0);
        compat
            .metadata
            .insert(crate::v2_ext::EXPIRES_AT_METADATA_KEY.into(), past.clone());

        let mut rev_head = make_record("rev-head", Some(365.0), 0);
        rev_head
            .metadata
            .insert("artesian.revision.head".into(), "true".into());
        rev_head
            .metadata
            .insert(crate::v2_ext::EXPIRES_AT_METADATA_KEY.into(), past.clone());

        let mut pending = make_record("pending", Some(365.0), 0);
        pending
            .metadata
            .insert("pending_op".into(), "op-123".into());
        pending
            .metadata
            .insert(crate::v2_ext::EXPIRES_AT_METADATA_KEY.into(), past);

        let report = evict(
            &[useful_expired, control, compat, rev_head, pending],
            &EvictionPolicy::default(),
        );
        assert_eq!(report.archived, 1);
        assert_eq!(report.log_entries[0].record_id, "useful-expired");
        assert!(report.log_entries[0].reason.starts_with("expires_at:"));
    }

    #[test]
    fn hard_delete_skips_protected_system_and_staged_records() {
        let mut ordinary = make_archived("ordinary-archived");

        let mut compat = make_archived(crate::COMPAT_POINT_ID);
        compat.node_id = crate::COMPAT_POINT_ID.into();

        let mut staged = make_archived("staged-rev");
        staged.metadata.insert(
            crate::revision::PHASE.into(),
            crate::revision::STAGED.into(),
        );

        let mut control = make_archived("ctrl-archived");
        control
            .metadata
            .insert("entity_kind".into(), "control".into());

        let mut immutable = make_archived("immutable-archived");
        immutable.metadata.insert("immutable".into(), "true".into());

        let mut rev_head = make_archived("rev-head-archived");
        rev_head
            .metadata
            .insert("artesian.revision.head".into(), "true".into());

        ordinary.state = MemoryState::Archived;
        let report = evict(
            &[ordinary, compat, staged, control, immutable, rev_head],
            &EvictionPolicy {
                hard: true,
                ..EvictionPolicy::default()
            },
        );
        assert_eq!(report.deleted, 1);
        assert_eq!(report.log_entries.len(), 1);
        assert_eq!(report.log_entries[0].record_id, "ordinary-archived");
        assert_eq!(report.log_entries[0].action, EvictionAction::Delete);
    }

    #[test]
    fn append_eviction_log_to_isolates_from_home_log() {
        let home_log = std::env::home_dir().map(|home| home.join(".artesian/eviction.jsonl"));
        let before_len = home_log
            .as_ref()
            .and_then(|path| std::fs::metadata(path).ok())
            .map(|meta| meta.len());

        let dir = artesian_test_support::TempDir::new("eviction-log-isolation");
        let isolated = dir.path().join("nested/eviction.jsonl");
        let entry = EvictionLogEntry::delete_now(
            "isolated-rec".to_string(),
            "node:isolated".to_string(),
            "unit test isolation".to_string(),
        );
        append_eviction_log_to(&isolated, &[entry]).expect("write isolated eviction log");

        let written = std::fs::read_to_string(&isolated).expect("read isolated eviction log");
        assert!(written.contains("isolated-rec"));
        assert!(written.contains("unit test isolation"));

        let after_len = home_log
            .as_ref()
            .and_then(|path| std::fs::metadata(path).ok())
            .map(|meta| meta.len());
        assert_eq!(
            after_len, before_len,
            "isolated eviction log write must never touch ~/.artesian/eviction.jsonl"
        );
    }
}
