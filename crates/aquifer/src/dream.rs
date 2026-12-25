// SPDX-License-Identifier: Apache-2.0

//! Dreams engine — OCF bundle-to-bundle memory consolidation.
//!
//! A **dream** is a read-only, bundle-to-bundle operation: it reads the committed state (a
//! collection of [`MemoryRecord`]s plus access signals), runs promotion ranking and optional LLM
//! consolidation, and writes a *new* OCF bundle to `--out`. The source collection is **never
//! mutated** — input records are immutable. Every promote / merge / drop / supersede / decay
//! decision is logged as a line in `qualify.jsonl`.
//!
//! ## Promotion ranking
//!
//! Records are ranked by a weighted combination of:
//! - **frequency** (`access_count`) — how often the record has been retrieved.
//! - **recency of access** (`last_access`) — more recently accessed records score higher.
//! - **recency of creation** (`created_at`) — newer records preferred over stale ones.
//! - **consolidation** — records surviving a dedup pass score a bonus.
//! - **conceptual richness** — length-normalised as a proxy for information density.
//!
//! Records scoring above a configurable threshold are admitted to the output bundle with
//! decision `"admit"`. Those below are logged as `"reject"`. Records superseded by a merged
//! claim carry `"supersede"`. The no-LLM path emits `"admit"`/`"reject"` only (no merging).
//!
//! ## No-LLM fallback
//!
//! When no LLM consolidation callback is provided, the engine skips the merge pass and
//! prints a one-line note. It still produces a valid, complete OCF bundle — the qualify log
//! records `"admit"` / `"reject"` decisions based on the deterministic scoring alone.
//!
//! ## Usage
//!
//! ```no_run
//! # use aquifer::dream::{dream, DreamOptions};
//! # use aquifer::MemoryRecord;
//! # let records: Vec<MemoryRecord> = vec![];
//! let result = dream(&records, &DreamOptions::default(), None)
//!     .expect("dream should succeed");
//! println!("dream: {} admitted, {} rejected",
//!     result.admitted, result.rejected);
//! ```

use std::path::Path;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::{
    MemoryRecord, MemoryTier,
    consolidation::{ConsolidationOptions, consolidation_pass},
};

// ── OCF on-disk constants ────────────────────────────────────────────────────

const OCF_VERSION: &str = "0.2";
const MANIFEST_FILE: &str = "manifest.json";
const SCHEMA_FILE: &str = "schema.json";
const SNAPSHOT_FILE: &str = "snapshot.json";
const QUALIFY_FILE: &str = "qualify.jsonl";
const DIARY_FILE: &str = "DREAMS.md";

/// The slot name used for all promoted records in the output snapshot.
const DREAM_SLOT: &str = "dream";

// ── public types ─────────────────────────────────────────────────────────────

/// A qualify-log decision value — the `decision` field in each `qualify.jsonl` line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DreamDecision {
    /// Record promoted into the output bundle.
    Admit,
    /// Record excluded (score below threshold or superseded by a merged claim).
    Reject,
    /// Record promoted after being merged with one or more exact verified duplicates.
    Merge,
    /// Record dropped because it was absorbed into a merged claim.
    Supersede,
    /// Record dropped due to staleness (low access + old creation date).
    Decay,
    /// Record skipped because it is `immutable` or marked `exclude_from_dream`.
    Skip,
    /// Promotion blocked by unresolved `contradicts`, privacy/secret lint, qualify, or approval gate.
    Blocked,
}

/// Visible contradiction finding emitted during a dream pass (§6.1).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DreamContradiction {
    pub node_id: String,
    pub counterpart: String,
    pub age_days: f64,
    pub overdue: bool,
}

/// One line of `qualify.jsonl` written by the dreams engine.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DreamQualifyRecord {
    pub ts: DateTime<Utc>,
    /// The `node_id` of the source record (or merged claim ID).
    pub unit_ref: String,
    /// The promote/reject decision.
    pub decision: DreamDecision,
    /// Composite score used to make the decision.
    pub score: f32,
    /// Human-readable rationale.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// One entry in the output snapshot.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DreamSnapshotEntry {
    pub id: String,
    #[serde(flatten)]
    pub provenance: crate::EntryProvenance,
    pub slot: String,
    pub content: String,
    pub tokens: usize,
    pub score: f32,
    pub committed_at: DateTime<Utc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit_ref: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_access: Option<DateTime<Utc>>,
    #[serde(default)]
    pub access_count: u32,
}

/// Result of a dream run.
#[derive(Debug, Clone)]
pub struct DreamResult {
    /// Number of records admitted into the output bundle.
    pub admitted: usize,
    /// Number of records rejected (score below threshold or superseded).
    pub rejected: usize,
    /// Whether the LLM consolidation pass ran (vs deterministic-only fallback).
    pub llm_ran: bool,
    /// All qualify-log entries (decisions).
    pub qualify: Vec<DreamQualifyRecord>,
    /// The admitted snapshot entries.
    pub entries: Vec<DreamSnapshotEntry>,
    /// Unresolved `contradicts` findings that block promotion (>7d marked `overdue = true`).
    pub contradictions: Vec<DreamContradiction>,
    /// Overdue unresolved contradictions (>7d) surfaced loudly.
    pub overdue_contradictions: Vec<DreamContradiction>,
}

/// §6.1 promotion threshold for T1 -> T2.
pub const DREAM_T1_TO_T2_THRESHOLD: f64 = 0.55;
/// §6.1 promotion threshold for T2 -> T3.
pub const DREAM_T2_TO_T3_THRESHOLD: f64 = 0.75;
/// Overdue unresolved contradiction threshold in days.
pub const CONTRADICTION_OVERDUE_DAYS: f64 = 7.0;

/// Options for the dreams engine.
#[derive(Debug, Clone)]
pub struct DreamOptions {
    /// Optional maximum output size.
    pub budget_tokens: Option<usize>,
    /// Optional default namespace and corresponding recall boundary.
    pub default_namespace: Option<String>,
    /// Jaccard similarity threshold (unused when `exact_only` is true).
    pub similarity_threshold: f32,
    /// Legacy admission threshold floor (effective T1->T2 gate is `>= 0.55`, T2->T3 is `>= 0.75`).
    pub admit_threshold: f32,
    /// Weight for `access_count` in the composite score (0.0 = disabled).
    pub weight_access_count: f32,
    /// Weight for `last_access` recency in the composite score.
    pub weight_recency: f32,
    /// Weight for creation-date freshness.
    pub weight_freshness: f32,
    /// Bonus applied to records that survive consolidation dedup.
    pub weight_consolidation: f32,
    /// Weight for content length (information richness proxy, log-scaled).
    pub weight_richness: f32,
    /// Write a human-readable narrative (`DREAMS.md`) alongside the OCF files.
    pub diary: bool,
    /// Name to use for the dream collection source in qualify records.
    pub source_label: String,
    /// Optional human approver (`human:<id>`) authorizing T2->T3 promotion.
    pub approved_by: Option<String>,
}

impl Default for DreamOptions {
    fn default() -> Self {
        Self {
            budget_tokens: None,
            default_namespace: None,
            similarity_threshold: 0.6,
            admit_threshold: DREAM_T1_TO_T2_THRESHOLD as f32,
            weight_access_count: 0.25,
            weight_recency: 0.20,
            weight_freshness: 0.0,
            weight_consolidation: 0.0,
            weight_richness: 0.10,
            diary: false,
            source_label: "artesian-dream".to_string(),
            approved_by: None,
        }
    }
}

// ── OCF on-disk structs (private, minimal) ───────────────────────────────────

#[derive(Serialize)]
struct OcfManifest<'a> {
    ocf_version: &'a str,
    created: DateTime<Utc>,
    unit_source: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    default_namespace: Option<&'a str>,
    unit_refs: Vec<&'a str>,
}

#[derive(Serialize)]
struct OcfSlot<'a> {
    name: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    description: Option<&'a str>,
}

#[derive(Serialize)]
struct OcfSchema<'a> {
    ocf_version: &'a str,
    slots: Vec<OcfSlot<'a>>,
    budget_tokens: usize,
    eviction: &'a str,
}

#[derive(Serialize)]
struct OcfSnapshot<'a> {
    budget_tokens: usize,
    token_count: usize,
    saturation: f32,
    entries: &'a [DreamSnapshotEntry],
}

// ── §6.1 dream admission scorer & gates ──────────────────────────────────────

/// Single §6.1 Dream admission score in `[0.0, 1.0]`:
/// `S_dream = 0.25*min(1, ln(1+access)/ln(11)) + 0.20*r + 0.20*min(1, useful/3)`
/// `+ 0.15*trust_bonus + 0.10*link_score + 0.10*richness`.
pub fn dream_admission_score(record: &MemoryRecord, link_count: usize, now: DateTime<Utc>) -> f64 {
    let access_term = 0.25 * (((1.0 + record.access_count as f64).ln()) / 11.0_f64.ln()).min(1.0);
    let r = if crate::decay::is_decay_exempt(record) {
        1.0
    } else if let Some(last) = record.last_access {
        let dt = crate::decay::clamped_days_since(Some(last), now);
        let half_life =
            crate::decay::half_life_days_for(record, &crate::decay::DecayConfig::default());
        2.0_f64.powf(-dt / half_life)
    } else {
        0.0
    };
    let recency_term = 0.20 * r;
    let useful_term = 0.20 * (record.useful_count as f64 / 3.0).min(1.0);
    let trust_bonus = if has_human_approval(record, None) {
        1.0
    } else if matches!(
        record
            .metadata
            .get(crate::v2_ext::TRUST_TIER_METADATA_KEY)
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref(),
        Some("verified") | Some("human-reviewed") | Some("t2") | Some("t3")
    ) {
        0.5
    } else {
        0.0
    };
    let trust_term = 0.15 * trust_bonus;
    let link_term = 0.10 * (link_count as f64 / 3.0).min(1.0);
    let richness_term = 0.10 * (record.content.chars().count() as f64 / 1_000.0).min(1.0);
    (access_term + recency_term + useful_term + trust_term + link_term + richness_term)
        .clamp(0.0, 1.0)
}

fn is_skip_record(record: &MemoryRecord) -> bool {
    if record
        .metadata
        .get("immutable")
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("true"))
        || record
            .metadata
            .get("exclude_from_dream")
            .is_some_and(|v| v.trim().eq_ignore_ascii_case("true"))
    {
        return true;
    }
    crate::v2_ext::V2Ext::from_metadata(&record.metadata)
        .ok()
        .flatten()
        .is_some_and(|ext| ext.immutable == Some(true) || ext.exclude_from_dream == Some(true))
}

fn is_human_identity(value: &str) -> bool {
    let trimmed = value.trim();
    trimmed
        .strip_prefix("human:")
        .is_some_and(|id| !id.trim().is_empty())
}

fn has_human_approval(record: &MemoryRecord, opts_approver: Option<&str>) -> bool {
    if opts_approver.is_some_and(is_human_identity) {
        return true;
    }
    for key in ["approved_by", "verified_by", "reviewed_by"] {
        if record
            .metadata
            .get(key)
            .is_some_and(|v| is_human_identity(v))
        {
            return true;
        }
    }
    false
}

fn privacy_secret_lint_error(content: &str) -> Option<&'static str> {
    let lower = content.to_ascii_lowercase();
    if lower.contains("-----begin ") && lower.contains("private key-----") {
        return Some("privacy/secret lint failed: private key block");
    }
    if lower.contains("authorization: bearer ") || lower.contains("authorization: basic ") {
        return Some("privacy/secret lint failed: authorization header");
    }
    for prefix in [
        "sk-",
        "ghp_",
        "gho_",
        "ghs_",
        "github_pat_",
        "akia",
        "xoxb-",
        "xoxp-",
        "aiza",
    ] {
        if let Some(pos) = lower.find(prefix) {
            let tail = &content[pos + prefix.len()..];
            let token_len = tail
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
                .count();
            if token_len >= 12 {
                return Some("privacy/secret lint failed: credential token pattern");
            }
        }
    }
    None
}

fn qualify_lint_error(record: &MemoryRecord) -> Option<&'static str> {
    if record.content.trim().is_empty() {
        return Some("qualify gate failed: empty content");
    }
    if let Some(conf) = record.confidence
        && !(0.0..=1.0).contains(&conf)
    {
        return Some("qualify gate failed: confidence out of bounds");
    }
    if crate::v2_ext::V2Ext::from_metadata(&record.metadata).is_err() {
        return Some("qualify gate failed: invalid artesian.v2.ext");
    }
    if record
        .metadata
        .get("qualify_status")
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "fail" | "rejected"))
    {
        return Some("qualify gate failed: qualify_status rejected");
    }
    None
}

fn okf_lint_error(record: &MemoryRecord) -> Option<&'static str> {
    if let Some(okf_type) = record.metadata.get(crate::v2_ext::OKF_TYPE_METADATA_KEY)
        && okf_type.trim().is_empty()
    {
        return Some("OKF lint failed: blank okf_type");
    }
    if let Some(stale) = record
        .metadata
        .get(crate::v2_ext::STALE_AFTER_METADATA_KEY)
        && DateTime::parse_from_rfc3339(stale.trim()).is_err()
        && chrono::NaiveDate::parse_from_str(stale.trim(), "%Y-%m-%d").is_err()
    {
        return Some("OKF lint failed: invalid stale_after");
    }
    if crate::v2_ext::V2Ext::from_metadata(&record.metadata).is_err() {
        return Some("OKF lint failed: invalid artesian.v2.ext");
    }
    None
}

fn collect_contradictions(
    records: &[MemoryRecord],
    now: DateTime<Utc>,
) -> (
    std::collections::HashMap<String, Vec<DreamContradiction>>,
    Vec<DreamContradiction>,
    Vec<DreamContradiction>,
) {
    let by_node: std::collections::HashMap<&str, &MemoryRecord> =
        records.iter().map(|r| (r.node_id.as_str(), r)).collect();
    let mut per_node: std::collections::HashMap<String, Vec<DreamContradiction>> =
        std::collections::HashMap::new();
    let mut all = Vec::new();
    let mut overdue = Vec::new();
    let mut seen_pairs = std::collections::BTreeSet::new();

    for record in records {
        if record.state != crate::MemoryState::Active {
            continue;
        }
        for rel in &record.relations {
            if !rel.predicate.trim().eq_ignore_ascii_case("contradicts") {
                continue;
            }
            let target_node = crate::graph::direct_target_candidates(&rel.object)
                .into_iter()
                .find(|cand| by_node.contains_key(cand.as_str()))
                .unwrap_or_else(|| rel.object.trim().to_string());
            let target_active = by_node
                .get(target_node.as_str())
                .is_none_or(|t| t.state == crate::MemoryState::Active);
            if !target_active {
                continue;
            }
            let edge_time = by_node
                .get(target_node.as_str())
                .map_or(record.created_at, |t| record.created_at.min(t.created_at));
            let age_days = crate::decay::clamped_days_since(Some(edge_time), now);
            let is_overdue = age_days > CONTRADICTION_OVERDUE_DAYS;

            let key = if record.node_id <= target_node {
                (record.node_id.clone(), target_node.clone())
            } else {
                (target_node.clone(), record.node_id.clone())
            };
            if seen_pairs.insert(key) {
                let fwd = DreamContradiction {
                    node_id: record.node_id.clone(),
                    counterpart: target_node.clone(),
                    age_days,
                    overdue: is_overdue,
                };
                if is_overdue {
                    overdue.push(fwd.clone());
                }
                all.push(fwd.clone());
                per_node
                    .entry(record.node_id.clone())
                    .or_default()
                    .push(fwd);
                per_node
                    .entry(target_node.clone())
                    .or_default()
                    .push(DreamContradiction {
                        node_id: target_node,
                        counterpart: record.node_id.clone(),
                        age_days,
                        overdue: is_overdue,
                    });
            }
        }
    }
    (per_node, all, overdue)
}

fn link_counts(records: &[MemoryRecord]) -> std::collections::HashMap<String, usize> {
    let known: std::collections::HashSet<&str> =
        records.iter().map(|r| r.node_id.as_str()).collect();
    let mut counts: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for record in records {
        *counts.entry(record.node_id.clone()).or_default() += record.relations.len();
        for rel in &record.relations {
            if let Some(target) = crate::graph::direct_target_candidates(&rel.object)
                .into_iter()
                .find(|cand| known.contains(cand.as_str()))
            {
                *counts.entry(target).or_default() += 1;
            }
        }
    }
    counts
}

// ── dream entry-point ────────────────────────────────────────────────────────

/// Optional LLM merge callback: receives consolidated content, returns rewritten content.
pub type LlmMergeFn = dyn Fn(&str) -> Option<String>;

/// Run a proposal-first dream pass over `records`.
///
/// Enforces ALL §6.1 gates:
/// - Skips `immutable` / `exclude_from_dream` records.
/// - Exact verified duplicates only (`exact_only: true`).
/// - Unresolved `contradicts` block promotion (`>7d` surfaced loudly in `overdue_contradictions`).
/// - T1->T2 requires `S_dream >= 0.55` + clean privacy/secret lint + `qualify` pass + zero contradictions.
/// - T2->T3 requires `human:<id>` approval + `S_dream >= 0.75` + OKF lint + zero contradictions.
pub fn dream(
    records: &[MemoryRecord],
    opts: &DreamOptions,
    llm_merge: Option<&LlmMergeFn>,
) -> Result<DreamResult, DreamError> {
    if records.is_empty() {
        return Ok(DreamResult {
            admitted: 0,
            rejected: 0,
            llm_ran: false,
            qualify: Vec::new(),
            entries: Vec::new(),
            contradictions: Vec::new(),
            overdue_contradictions: Vec::new(),
        });
    }

    let scoped_records;
    let records = if let Some(namespace) = &opts.default_namespace {
        let scope = crate::ResolvedScope::for_project(namespace)?;
        scoped_records = records
            .iter()
            .filter(|record| {
                crate::EntryProvenance::from_record(record).visible_in(
                    None,
                    namespace,
                    scope.as_ref().map_or("", |scope| scope.owner.as_str()),
                )
            })
            .cloned()
            .collect::<Vec<_>>();
        &scoped_records
    } else {
        records
    };
    let now = Utc::now();
    let llm_ran;

    let (contradictions_by_node, contradictions, overdue_contradictions) =
        collect_contradictions(records, now);
    for c in &overdue_contradictions {
        eprintln!(
            "WARNING: OVERDUE_CONTRADICTION (>7d): {} <-> {} ({:.1}d old) — blocking promotion",
            c.node_id, c.counterpart, c.age_days
        );
    }

    // Step 1: exact verified duplicate consolidation only (never naive token/numeric subset matching).
    let consolidation = consolidation_pass(
        records,
        &ConsolidationOptions {
            similarity_threshold: opts.similarity_threshold,
            exact_only: true,
            source_label: opts.source_label.clone(),
            ..Default::default()
        },
    );

    let mut sources = std::collections::HashMap::new();
    for claim in &consolidation.claims {
        for id in &claim.source_ids {
            sources.insert(id.as_str(), claim.canonical_id.as_str());
        }
    }

    // Aggregate contradiction blockers across ALL duplicate/claim sources onto their
    // canonical replacement BEFORE dedup drops absorbed sources.
    let mut node_by_id: std::collections::HashMap<&str, &str> = std::collections::HashMap::new();
    for record in records {
        node_by_id.insert(record.id.as_str(), record.node_id.as_str());
    }
    let mut aggregated_contradictions = contradictions_by_node;
    for (source_id, canonical_id) in &sources {
        if source_id == canonical_id {
            continue;
        }
        let (Some(&source_node), Some(&canonical_node)) =
            (node_by_id.get(source_id), node_by_id.get(canonical_id))
        else {
            continue;
        };
        if let Some(source_contras) = aggregated_contradictions.get(source_node).cloned() {
            let entry = aggregated_contradictions
                .entry(canonical_node.to_string())
                .or_default();
            for contra in source_contras {
                if !entry.iter().any(|existing| {
                    existing.counterpart == contra.counterpart && existing.node_id == contra.node_id
                }) {
                    entry.push(contra);
                }
            }
        }
    }

    let links = link_counts(records);

    // Step 2: score each record using the single §6.1 S_dream formula.
    let mut skipped: Vec<&MemoryRecord> = Vec::new();
    let mut scored: Vec<(&MemoryRecord, f32)> = Vec::new();
    for record in records {
        if is_skip_record(record) {
            skipped.push(record);
            continue;
        }
        if !sources.contains_key(record.id.as_str()) {
            continue;
        }
        let link_count = links.get(&record.node_id).copied().unwrap_or(0);
        let score = dream_admission_score(record, link_count, now) as f32;
        scored.push((record, score));
    }
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    // Step 3: optional LLM merge pass on admitted claims.
    let mut merged_contents: std::collections::HashMap<String, String> =
        std::collections::HashMap::new();
    if let Some(merge_fn) = llm_merge {
        llm_ran = true;
        for claim in &consolidation.claims {
            if let Some(rewritten) = merge_fn(&claim.content) {
                merged_contents.insert(claim.canonical_id.clone(), rewritten);
            }
        }
    } else {
        eprintln!(
            "note: artesian dream — no LLM configured; skipping LLM synthesis pass. \
             Deterministic promotion only."
        );
        llm_ran = false;
    }

    // Step 4: build qualify log + snapshot entries enforcing ALL §6.1 gates.
    let mut qualify: Vec<DreamQualifyRecord> = Vec::new();
    let mut entries: Vec<DreamSnapshotEntry> = Vec::new();
    let mut admitted = 0usize;
    let mut rejected = 0usize;

    for record in skipped {
        qualify.push(DreamQualifyRecord {
            ts: now,
            unit_ref: record.node_id.clone(),
            decision: DreamDecision::Skip,
            score: 0.0,
            reason: Some("skipped: immutable or exclude_from_dream".to_string()),
        });
        rejected += 1;
    }

    for (record, score) in &scored {
        let unit_ref = record.node_id.clone();
        let ts = now;

        // Unresolved contradicts (including blockers aggregated from duplicate sources)
        // block promotion loudly (>7d flagged overdue) BEFORE dedup can drop a source.
        if let Some(contras) = aggregated_contradictions.get(&record.node_id) {
            let overdue_any = contras.iter().any(|c| c.overdue);
            let label = if overdue_any {
                "OVERDUE_CONTRADICTION (>7d)"
            } else {
                "unresolved contradiction"
            };
            let peers = contras
                .iter()
                .map(|c| c.counterpart.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            qualify.push(DreamQualifyRecord {
                ts,
                unit_ref,
                decision: DreamDecision::Blocked,
                score: *score,
                reason: Some(format!("{label} blocks promotion (counterparts: {peers})")),
            });
            rejected += 1;
            continue;
        }

        if sources[record.id.as_str()] != record.id.as_str() {
            qualify.push(DreamQualifyRecord {
                ts,
                unit_ref,
                decision: DreamDecision::Supersede,
                score: *score,
                reason: Some("absorbed into an exact verified duplicate claim".to_string()),
            });
            rejected += 1;
            continue;
        }

        // Privacy/secret lint gate (fail closed).
        if let Some(reason) = privacy_secret_lint_error(&record.content) {
            qualify.push(DreamQualifyRecord {
                ts,
                unit_ref,
                decision: DreamDecision::Blocked,
                score: *score,
                reason: Some(reason.to_string()),
            });
            rejected += 1;
            continue;
        }

        // Qualify gate.
        if let Some(reason) = qualify_lint_error(record) {
            qualify.push(DreamQualifyRecord {
                ts,
                unit_ref,
                decision: DreamDecision::Blocked,
                score: *score,
                reason: Some(reason.to_string()),
            });
            rejected += 1;
            continue;
        }

        let is_t2_to_t3 = record.tier == MemoryTier::L2Scenario
            || record
                .metadata
                .get(crate::v2_ext::TRUST_TIER_METADATA_KEY)
                .is_some_and(|v| v.trim().eq_ignore_ascii_case("t2"));

        if is_t2_to_t3 {
            if !has_human_approval(record, opts.approved_by.as_deref()) {
                qualify.push(DreamQualifyRecord {
                    ts,
                    unit_ref,
                    decision: DreamDecision::Blocked,
                    score: *score,
                    reason: Some("T2->T3 promotion requires human:<id> approval".to_string()),
                });
                rejected += 1;
                continue;
            }
            if let Some(reason) = okf_lint_error(record) {
                qualify.push(DreamQualifyRecord {
                    ts,
                    unit_ref,
                    decision: DreamDecision::Blocked,
                    score: *score,
                    reason: Some(reason.to_string()),
                });
                rejected += 1;
                continue;
            }
            if (*score as f64) < DREAM_T2_TO_T3_THRESHOLD {
                qualify.push(DreamQualifyRecord {
                    ts,
                    unit_ref,
                    decision: DreamDecision::Reject,
                    score: *score,
                    reason: Some(format!(
                        "T2->T3 score {:.3} below required threshold {:.2}",
                        score, DREAM_T2_TO_T3_THRESHOLD
                    )),
                });
                rejected += 1;
                continue;
            }
        } else {
            // T1->T2 gate: S_dream >= 0.55.
            if (*score as f64) < DREAM_T1_TO_T2_THRESHOLD {
                let decision = if record.tier == MemoryTier::L0Raw {
                    DreamDecision::Decay
                } else {
                    DreamDecision::Reject
                };
                qualify.push(DreamQualifyRecord {
                    ts,
                    unit_ref,
                    decision,
                    score: *score,
                    reason: Some(format!(
                        "T1->T2 score {:.3} below required threshold {:.2}",
                        score, DREAM_T1_TO_T2_THRESHOLD
                    )),
                });
                rejected += 1;
                continue;
            }
        }

        let content = merged_contents
            .get(record.id.as_str())
            .cloned()
            .unwrap_or_else(|| record.content.clone());
        let tokens = content.len() / 4 + 1;
        let decision = if merged_contents.contains_key(record.id.as_str()) {
            DreamDecision::Merge
        } else {
            DreamDecision::Admit
        };
        qualify.push(DreamQualifyRecord {
            ts,
            unit_ref: unit_ref.clone(),
            decision,
            score: *score,
            reason: None,
        });
        entries.push(DreamSnapshotEntry {
            id: record.id.to_string(),
            provenance: crate::EntryProvenance::from_record(record),
            slot: DREAM_SLOT.to_string(),
            content,
            tokens,
            score: *score,
            committed_at: now,
            unit_ref: Some(unit_ref),
            last_access: record.last_access,
            access_count: record.access_count,
        });
        admitted += 1;
    }

    Ok(DreamResult {
        admitted,
        rejected,
        llm_ran,
        qualify,
        entries,
        contradictions,
        overdue_contradictions,
    })
}

/// Write a dream result to an OCF bundle directory.
///
/// The directory is created if it does not exist. The source collection is identified by
/// `collection_name` (informational only — no mutation of source records).
///
/// If `diary = true` (per `opts`), also writes `DREAMS.md` — a human-readable narrative
/// summarising the dream. The diary does NOT feed promotion decisions.
pub fn write_dream_bundle(
    result: &DreamResult,
    opts: &DreamOptions,
    out_dir: &Path,
    collection_name: &str,
) -> Result<(), DreamError> {
    let token_count = result
        .entries
        .iter()
        .try_fold(0usize, |total, entry| total.checked_add(entry.tokens))
        .ok_or(DreamError::Budget)?;
    let budget_tokens = opts.budget_tokens.unwrap_or(token_count);
    if token_count > budget_tokens {
        return Err(DreamError::Budget);
    }
    if let Some(namespace) = &opts.default_namespace {
        let scope = crate::ResolvedScope::for_project(namespace)?;
        if result.entries.iter().any(|entry| {
            !entry.provenance.visible_in(
                Some(namespace),
                namespace,
                scope.as_ref().map_or("", |scope| scope.owner.as_str()),
            )
        }) {
            return Err(crate::MemoryError::InvalidFile(
                "dream snapshot crosses its default namespace".into(),
            )
            .into());
        }
    }
    let saturation = if budget_tokens == 0 {
        0.0
    } else {
        token_count as f32 / budget_tokens as f32
    };
    std::fs::create_dir_all(out_dir)?;

    // manifest.json
    let manifest = OcfManifest {
        ocf_version: OCF_VERSION,
        created: Utc::now(),
        unit_source: collection_name,
        default_namespace: opts.default_namespace.as_deref(),
        unit_refs: result
            .entries
            .iter()
            .filter_map(|entry| entry.unit_ref.as_deref())
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect(),
    };
    std::fs::write(
        out_dir.join(MANIFEST_FILE),
        serde_json::to_string_pretty(&manifest)?,
    )?;

    // schema.json
    let schema = OcfSchema {
        ocf_version: OCF_VERSION,
        slots: vec![OcfSlot {
            name: DREAM_SLOT,
            description: Some("promoted memory record from dream pass"),
        }],
        budget_tokens: budget_tokens.max(1),
        eviction: "score-lru",
    };
    std::fs::write(
        out_dir.join(SCHEMA_FILE),
        serde_json::to_string_pretty(&schema)?,
    )?;

    // snapshot.json
    let snapshot = OcfSnapshot {
        budget_tokens: budget_tokens.max(1),
        token_count,
        saturation,
        entries: &result.entries,
    };
    std::fs::write(
        out_dir.join(SNAPSHOT_FILE),
        serde_json::to_string_pretty(&snapshot)?,
    )?;

    // qualify.jsonl
    let mut jsonl = String::new();
    for record in &result.qualify {
        jsonl.push_str(&serde_json::to_string(record)?);
        jsonl.push('\n');
    }
    std::fs::write(out_dir.join(QUALIFY_FILE), jsonl)?;

    // DREAMS.md — optional human-readable diary.
    if opts.diary {
        let diary = render_diary(result, collection_name);
        std::fs::write(out_dir.join(DIARY_FILE), diary)?;
    }

    Ok(())
}

/// Render a human-readable narrative of the dream (for `--diary`).
/// The diary is informational only — it plays no role in promotion decisions.
pub fn render_diary(result: &DreamResult, collection_name: &str) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# Dream Report — {}",
        Utc::now().format("%Y-%m-%d %H:%M UTC")
    );
    let _ = writeln!(out);
    let _ = writeln!(out, "**Source collection:** `{collection_name}`");
    let _ = writeln!(
        out,
        "**LLM synthesis:** {}",
        if result.llm_ran {
            "yes"
        } else {
            "no (deterministic only)"
        }
    );
    let _ = writeln!(
        out,
        "**Admitted:** {} · **Rejected:** {}",
        result.admitted, result.rejected
    );
    let _ = writeln!(out);
    let _ = writeln!(out, "## Promoted entries");
    for entry in &result.entries {
        let snippet = entry
            .content
            .chars()
            .take(120)
            .collect::<String>()
            .replace('\n', " ");
        let ellipsis = if entry.content.len() > 120 { "…" } else { "" };
        let _ = writeln!(
            out,
            "- **{}** (score {:.2}, {} accesses): {snippet}{}",
            entry.id, entry.score, entry.access_count, ellipsis,
        );
    }
    if result.admitted == 0 {
        let _ = writeln!(out, "*(no entries promoted)*");
    }
    let _ = writeln!(out);
    let _ = writeln!(out, "## Decision log ({} entries)", result.qualify.len());
    let mut counts: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    for q in &result.qualify {
        *counts
            .entry(format!("{:?}", q.decision).to_lowercase())
            .or_default() += 1;
    }
    for (decision, count) in &counts {
        let _ = writeln!(out, "- `{decision}`: {count}");
    }
    out
}

/// Errors from the dreams engine.
#[derive(Debug, thiserror::Error)]
pub enum DreamError {
    #[error("dream snapshot exceeds its token budget")]
    Budget,
    #[error(transparent)]
    Scope(#[from] crate::MemoryError),
    #[error("I/O error writing bundle: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON serialisation error: {0}")]
    Json(#[from] serde_json::Error),
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use chrono::Utc;

    use super::*;
    use crate::{MemoryId, MemoryRecord, MemoryTier};

    fn make_record(id: &str, content: &str) -> MemoryRecord {
        MemoryRecord::new(
            MemoryId::new(id),
            format!("node:{id}"),
            content,
            vec!["test".to_string()],
            BTreeMap::new(),
            MemoryTier::L1Atom,
        )
    }

    fn make_accessed_record(id: &str, content: &str, count: u32) -> MemoryRecord {
        let mut r = make_record(id, content);
        r.access_count = count;
        r.last_access = Some(Utc::now());
        r
    }

    /// A dream over an empty slice must succeed and produce an empty result.
    #[test]
    fn dream_supersedes_the_old_storage_id_in_either_input_order() {
        let mut old = make_accessed_record(
            "old",
            "A reviewed procedure preserves customer records.",
            20,
        );
        old.useful_count = 3;
        let mut new = make_accessed_record("new", &old.content, 20);
        new.useful_count = 3;
        old.created_at = new.created_at - chrono::Duration::days(1);
        let options = DreamOptions::default();
        for records in [[old.clone(), new.clone()], [new.clone(), old.clone()]] {
            let result = dream(&records, &options, None).unwrap();
            assert_eq!(result.entries.len(), 1);
            assert_eq!(result.entries[0].id, "new");
            let removed = result
                .qualify
                .iter()
                .find(|entry| matches!(entry.decision, DreamDecision::Supersede))
                .unwrap();
            assert_eq!(removed.unit_ref, "node:old");
        }
    }

    #[test]
    fn dream_empty_input_returns_empty_result() {
        let result = dream(&[], &DreamOptions::default(), None).unwrap();
        assert_eq!(result.admitted, 0);
        assert_eq!(result.rejected, 0);
        assert!(result.qualify.is_empty());
    }

    /// Frequently accessed + useful records meeting §6.1 threshold (>= 0.55) are admitted.
    #[test]
    fn dream_high_access_record_is_admitted() {
        let mut record = make_accessed_record("popular", &"The team chose Rust ".repeat(30), 30);
        record.useful_count = 3;
        let opts = DreamOptions::default();
        let result = dream(&[record], &opts, None).unwrap();
        assert_eq!(result.admitted, 1);
        assert_eq!(result.rejected, 0);
        assert!(!result.llm_ran);
    }

    /// Overdue unresolved `contradicts` (>7d) MUST stay loudly visible and block both T1->T2 and T2->T3.
    #[test]
    fn overdue_contradiction_blocks_t1_and_t2_promotion() {
        let old = Utc::now() - chrono::Duration::days(10);
        let mut t1 = make_accessed_record("t1", &"Strong fact ".repeat(50), 30);
        t1.useful_count = 5;
        t1.created_at = old;
        t1.relations = vec![crate::Relation::new(
            "node:t1",
            "contradicts",
            "node:t2",
            "node:t1",
        )];
        let mut t2 = make_accessed_record("t2", &"Strong fact two ".repeat(50), 30);
        t2.tier = MemoryTier::L2Scenario;
        t2.useful_count = 5;
        t2.created_at = old;
        t2.metadata
            .insert("approved_by".into(), "human:alice".into());

        let result = dream(&[t1, t2], &DreamOptions::default(), None).unwrap();
        assert_eq!(result.admitted, 0, "contradictions must block promotion");
        assert!(!result.overdue_contradictions.is_empty());
        assert!(result.qualify.iter().all(|q| {
            q.decision == DreamDecision::Blocked
                && q.reason
                    .as_deref()
                    .is_some_and(|r| r.contains("OVERDUE_CONTRADICTION"))
        }));
    }

    /// T2->T3 requires `human:<id>` approval + S_dream >= 0.75 + OKF lint + zero contradictions.
    #[test]
    fn t2_to_t3_requires_human_approval_and_high_score() {
        let mut t2 = make_accessed_record("t2-cand", &"Architecture decision ".repeat(40), 20);
        t2.tier = MemoryTier::L2Scenario;
        t2.useful_count = 5;

        // Missing human:<id> approval => blocked.
        let blocked = dream(&[t2.clone()], &DreamOptions::default(), None).unwrap();
        assert_eq!(blocked.admitted, 0);
        assert_eq!(blocked.qualify[0].decision, DreamDecision::Blocked);

        // With human:<id> approval + strong score => admitted.
        t2.metadata
            .insert("approved_by".into(), "human:alice".into());
        let ok = dream(&[t2], &DreamOptions::default(), None).unwrap();
        assert_eq!(ok.admitted, 1);
        assert!(ok.entries[0].score as f64 >= DREAM_T2_TO_T3_THRESHOLD);
    }

    /// Immutable and exclude_from_dream records are skipped.
    #[test]
    fn immutable_and_exclude_from_dream_are_skipped() {
        let mut imm = make_accessed_record("imm", "kept forever", 50);
        imm.metadata.insert("immutable".into(), "true".into());
        let mut excl = make_accessed_record("excl", "never dream me", 50);
        excl.metadata
            .insert("exclude_from_dream".into(), "true".into());
        let result = dream(&[imm, excl], &DreamOptions::default(), None).unwrap();
        assert_eq!(result.admitted, 0);
        assert!(
            result
                .qualify
                .iter()
                .all(|q| q.decision == DreamDecision::Skip)
        );
    }

    /// Exact duplicate merges; swapped numeric assignments `A=5 B=9` / `A=9 B=5` MUST NOT merge.
    #[test]
    fn dream_supersedes_exact_duplicates_only_not_numeric_swaps() {
        let records = vec![
            make_accessed_record("swap-a", "A=5 B=9", 5),
            make_accessed_record("swap-b", "A=9 B=5", 5),
            make_accessed_record("exact-a", "the team chose Rust", 5),
            make_accessed_record("exact-b", "the team chose Rust", 3),
        ];
        let result = dream(&records, &DreamOptions::default(), None).unwrap();
        let superseded: Vec<_> = result
            .qualify
            .iter()
            .filter(|q| q.decision == DreamDecision::Supersede)
            .map(|q| q.unit_ref.as_str())
            .collect();
        assert_eq!(superseded.len(), 1, "only exact duplicate may supersede");
        assert!(
            superseded[0] == "node:exact-a" || superseded[0] == "node:exact-b",
            "numeric swaps must never merge: {superseded:?}"
        );
    }

    /// Records with no access signals score low and may be rejected.
    #[test]
    fn dream_zero_access_record_may_be_rejected() {
        let record = make_record("cold", "Python is a language");
        let opts = DreamOptions {
            admit_threshold: 0.5,  // high threshold so zero-access records fail
            weight_freshness: 0.0, // disable freshness so only access signals matter
            weight_richness: 0.0,
            weight_consolidation: 0.0,
            ..Default::default()
        };
        let result = dream(&[record], &opts, None).unwrap();
        // Zero access count + no last_access → access_score = 0, recency_score = 0
        // → score = 0.0 < 0.5 → rejected.
        assert_eq!(result.rejected, 1);
        assert_eq!(result.admitted, 0);
    }

    /// Source records are never mutated by a dream run.
    #[test]
    fn dream_does_not_mutate_source_records() {
        let original = make_accessed_record("r1", "Rust was chosen", 5);
        let original_access_count = original.access_count;
        let original_content = original.content.clone();
        let _ = dream(
            std::slice::from_ref(&original),
            &DreamOptions::default(),
            None,
        )
        .unwrap();
        // The record passed in is unchanged (we verify the value we still hold).
        assert_eq!(original.access_count, original_access_count);
        assert_eq!(original.content, original_content);
    }

    /// A dream must produce qualify lines covering every input record.
    #[test]
    fn dream_qualify_covers_all_records() {
        let records: Vec<MemoryRecord> = (0..5)
            .map(|i| make_accessed_record(&format!("r{i}"), &format!("fact {i}"), i as u32 * 3))
            .collect();
        let opts = DreamOptions {
            admit_threshold: 0.1,
            ..Default::default()
        };
        let result = dream(&records, &opts, None).unwrap();
        assert_eq!(
            result.qualify.len(),
            records.len(),
            "qualify log must cover every source record"
        );
        assert_eq!(result.admitted + result.rejected, records.len());
    }

    /// The no-LLM fallback must produce a bundle (not fail) and set llm_ran = false.
    #[test]
    fn dream_no_llm_fallback_succeeds() {
        let records = vec![
            make_accessed_record("a", "the team chose Rust", 10),
            make_accessed_record("b", "Python scripting layer", 2),
        ];
        let result = dream(&records, &DreamOptions::default(), None).unwrap();
        assert!(!result.llm_ran);
        // Should still produce some output.
        assert_eq!(result.admitted + result.rejected, 2);
    }

    /// `write_dream_bundle` must create all four OCF files.
    #[test]
    fn dream_bundle_writes_four_ocf_files() {
        use artesian_test_support::TempDir;
        let dir = TempDir::new("dream-bundle");
        let records = vec![make_accessed_record(
            "rec1",
            "chose Rust for performance",
            8,
        )];
        let opts = DreamOptions {
            admit_threshold: 0.1,
            diary: true,
            ..Default::default()
        };
        let result = dream(&records, &opts, None).unwrap();
        write_dream_bundle(&result, &opts, dir.path(), "test-collection").unwrap();

        assert!(dir.join("manifest.json").exists(), "manifest.json missing");
        assert!(dir.join("schema.json").exists(), "schema.json missing");
        assert!(dir.join("snapshot.json").exists(), "snapshot.json missing");
        assert!(dir.join("qualify.jsonl").exists(), "qualify.jsonl missing");
        assert!(
            dir.join("DREAMS.md").exists(),
            "DREAMS.md missing (--diary)"
        );

        // qualify.jsonl must be non-empty and contain the `decision` field.
        let qualify_text = std::fs::read_to_string(dir.join("qualify.jsonl")).unwrap();
        assert!(
            qualify_text.contains("\"decision\""),
            "qualify.jsonl must contain 'decision' field"
        );
    }

    /// The `--diary` flag must write a DREAMS.md that does NOT contain raw qualify-line JSON.
    /// Its content is purely human-readable narrative.
    #[test]
    fn diary_is_human_readable_not_json() {
        let records = vec![make_accessed_record(
            "x",
            "The Rust compiler guarantees safety",
            5,
        )];
        let opts = DreamOptions {
            diary: true,
            admit_threshold: 0.1,
            ..Default::default()
        };
        let result = dream(&records, &opts, None).unwrap();
        let diary = render_diary(&result, "my-collection");
        assert!(diary.contains("Dream Report"), "diary should have a title");
        assert!(
            !diary.contains("{\"ts\""),
            "diary must not contain raw JSON qualify lines"
        );
    }

    /// Near-duplicate non-exact records must NOT be superseded by default in dream.
    #[test]
    fn dream_supersedes_near_duplicates() {
        let records = vec![
            make_accessed_record("dup-a", "the team chose Rust for the core crate", 5),
            make_accessed_record("dup-b", "the team chose Rust for the core crates", 3),
        ];
        let result = dream(&records, &DreamOptions::default(), None).unwrap();
        let has_supersede = result
            .qualify
            .iter()
            .any(|q| q.decision == DreamDecision::Supersede);
        assert!(
            !has_supersede,
            "non-exact paraphrase must not auto-supersede under §6.1"
        );
    }

    #[test]
    fn duplicate_source_overdue_contradiction_blocks_canonical_promotion() {
        let mut canonical = make_accessed_record("canon", "the exact shared decision", 12);
        canonical.useful_count = 5;

        let mut duplicate = make_accessed_record("dup-contradicted", "the exact shared decision", 1);
        duplicate.created_at = Utc::now() - chrono::Duration::days(10);
        duplicate.relations.push(crate::Relation::new(
            duplicate.node_id.clone(),
            "contradicts",
            "node:counter",
            duplicate.node_id.clone(),
        ));

        let mut counter = make_accessed_record("counter", "opposing claim", 2);
        counter.created_at = Utc::now() - chrono::Duration::days(10);

        let result = dream(
            &[canonical, duplicate, counter],
            &DreamOptions::default(),
            None,
        )
        .unwrap();

        let canon_entry = result
            .qualify
            .iter()
            .find(|q| q.unit_ref == "node:canon")
            .expect("canonical record must appear in qualify log");
        assert_eq!(
            canon_entry.decision,
            DreamDecision::Blocked,
            "canonical duplicate must be blocked when any absorbed source has an overdue contradiction"
        );
        assert!(
            canon_entry
                .reason
                .as_deref()
                .is_some_and(|r| r.contains("OVERDUE_CONTRADICTION")),
            "expected OVERDUE_CONTRADICTION reason, got {:?}",
            canon_entry.reason
        );
        assert_eq!(
            result.entries.len(),
            0,
            "blocked canonical duplicate must not be emitted into snapshot entries"
        );
    }
}
