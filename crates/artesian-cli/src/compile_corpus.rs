// SPDX-License-Identifier: Apache-2.0

//! Native Google OKF v0.3 corpus compiler (`artesian memory compile-corpus`).
//!
//! Three strictly idempotent, non-destructive, tenant-isolated phases:
//! 1. Reversible junk archival & exact same-scope deduplication.
//! 2. Deterministic OKF v0.3 classification, clean L0 titles, bitemporal extraction & `entity_refs[]`.
//! 3. Same-scope Knowledge Graph linking (`part_of`, `supersedes`, `extends`, `complements`)
//!    enforcing the Two-Layer Graph gate and `MAX_RELATIONS_PER_RECORD = 64`.
//!
//! Post-apply `--dry-run` reports zero pending updates.

use std::{
    collections::{BTreeMap, BTreeSet, HashSet},
    path::PathBuf,
    time::Duration,
};

use anyhow::{Context, Result, bail, ensure};
use aquifer::{
    MAX_RELATIONS_PER_RECORD, RecordKind, Relation,
    constants::{
        ARCHIVE_REASON_KEY, COMMUNITY_REPORT_ENTITY_KIND, COMPILED_MARKER_KEY,
        COMPILED_V2_MARKER_KEY, CONSOLIDATED_INTO_KEY, CONSOLIDATION_ATOMIC_MAX_CHARS,
        CONSOLIDATION_MAX_NEAR_DUP_ABSORBS, CONSOLIDATION_NEAR_DUP_MAX_CHARS,
        ENTITY_KIND_EVIDENCE_CHUNK, ENTITY_KIND_WORK_ITEM, KEY_CHILD_COMMUNITY_IDS,
        KEY_COMMUNITY_ID, KEY_COMMUNITY_LEVEL, KEY_ENTITY_KIND, KEY_MEMBER_COUNT,
        KEY_MEMBER_NODE_IDS, KEY_PARENT_COMMUNITY_ID, KEY_TOP_ENTITIES, LIFECYCLE_COLD_ARCHIVE,
        NEAR_DUP_COSINE_THRESHOLD, STATE_ACTIVE, STATE_ARCHIVED, VECTOR_DENSE, VECTOR_LEXICAL,
    },
    enrichment::{
        LinkCandidate, auto_link_candidates, dedup_key, derive_clean_title,
        extract_clean_entity_refs, extract_event_start, format_node_endpoint, infer_memory_class,
        infer_okf_type, infer_record_kind, is_dirty_title, parse_chunk_parent,
    },
    graphrag::{GraphNodeInput, build_communities, sparse_encode_lexical},
    inspect_memory_hygiene,
    v2_ext::{
        EVENT_START_METADATA_KEY, LIFECYCLE_STATE_METADATA_KEY, OKF_TYPE_METADATA_KEY,
        STATE_KEY_METADATA_KEY, TRUST_TIER_METADATA_KEY, V2_EXT_METADATA_KEY, V2_EXT_VERSION,
        V2Ext,
    },
    validate_two_layer_relation,
};
use clap::Args as ClapArgs;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::qdrant_ops::{
    COMPAT_KIND, COMPAT_KIND_V1, CONTROL_KIND, CheckpointState, apply_auth, is_compat_point,
    is_control_point, load_checkpoint, non_empty_str, save_checkpoint, scroll_cursor_key,
    scroll_points_page,
};

#[derive(Debug, ClapArgs)]
pub(super) struct Args {
    /// Base URL for Qdrant HTTP API.
    #[arg(long, default_value = "http://127.0.0.1:6333")]
    pub(super) qdrant_url: String,

    /// Environment variable holding the Qdrant API key (value is never logged).
    #[arg(long)]
    pub(super) api_key_env: Option<String>,

    /// Collection name to compile. Repeat for multiple collections.
    #[arg(long = "collection", required = true)]
    pub(super) collections: Vec<String>,

    /// Preview planned changes without mutating Qdrant (default when --apply is omitted).
    #[arg(long, conflicts_with = "apply")]
    pub(super) dry_run: bool,

    /// Apply idempotent payload patches to Qdrant.
    #[arg(long, conflicts_with = "dry_run")]
    pub(super) apply: bool,

    /// Optional JSON file storing resumable per-collection scroll offsets.
    #[arg(long)]
    pub(super) checkpoint_file: Option<PathBuf>,

    /// Emit a machine-readable JSON report.
    #[arg(long)]
    pub(super) json: bool,

    /// Scroll batch size.
    #[arg(long, default_value_t = 256)]
    pub(super) batch_size: usize,

    /// Minimum cosine similarity for peer `complements` edges.
    #[arg(long, default_value_t = 0.80)]
    pub(super) min_link_score: f32,

    /// Maximum curated peer links attached per node during Phase 3.
    #[arg(long, default_value_t = 3)]
    pub(super) max_links_per_node: usize,

    /// Skip Phase 3 graph linking (run only archival/dedup and OKF v0.3 enrichment).
    #[arg(long)]
    pub(super) skip_linking: bool,

    /// Run lossless multi-chunk consolidation, same-scope near-duplicate merging, and relation remapping.
    #[arg(long)]
    pub(super) consolidate: bool,

    /// Minimum cosine similarity for same-scope near-duplicate merging (used with --consolidate).
    #[arg(long, default_value_t = NEAR_DUP_COSINE_THRESHOLD)]
    pub(super) near_dup_threshold: f32,

    /// Run native Rust GraphRAG Leiden community detection and upsert deterministic CommunityReport points.
    #[arg(long)]
    pub(super) build_communities: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InvalidV2ExtEntry {
    pub id: String,
    pub node_id: Option<String>,
    pub reason: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CollectionCompileReport {
    pub collection: String,
    pub mode: String,
    pub points_scanned: usize,
    pub skipped_control: usize,
    pub skipped_compat: usize,
    pub skipped_evidence_chunk: usize,
    pub skipped_quarantined: usize,
    pub skipped_immutable: usize,
    pub skipped_exclude_from_dream: usize,
    pub skipped_work_item: usize,
    pub skipped_inactive: usize,
    pub skipped_already_compiled: usize,
    pub skipped_invalid_v2_ext: Vec<InvalidV2ExtEntry>,
    pub junk_archived: usize,
    pub exact_dups_archived: usize,
    pub okf_memory_reclassified: usize,
    pub dirty_titles_cleaned: usize,
    pub chunks_consolidated: usize,
    pub near_dups_consolidated: usize,
    pub relations_remapped: usize,
    pub enriched_points: usize,
    pub links_part_of_added: usize,
    pub links_supersedes_added: usize,
    pub links_extends_added: usize,
    pub links_complements_added: usize,
    pub communities_l0: usize,
    pub communities_l1: usize,
    pub community_assignments_updated: usize,
    pub community_reports_upserted: usize,
    pub pending_updates: usize,
    pub applied_updates: usize,
    pub resumed_from_offset: Option<Value>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorpusCompileReport {
    pub mode: String,
    pub qdrant_url: String,
    pub collections: Vec<CollectionCompileReport>,
}

#[derive(Debug, Clone)]
struct LoadedPoint {
    id: String,
    raw_id: Value,
    payload: Map<String, Value>,
    dense_vector: Option<Vec<f32>>,
    ext: V2Ext,
    metadata: Map<String, Value>,
    node_id: String,
    content: String,
    tags: Vec<String>,
    tenant_partition: Option<String>,
    project: Option<String>,
    entity_kind: Option<String>,
    state_key: Option<String>,
    event_start: Option<String>,
    created_at: Option<String>,
    access_count: u64,
    useful_count: u64,
    tier: Option<String>,
    evidence_ref: Option<String>,
    relations: Vec<Relation>,
    record_kind: Option<String>,
    okf_type: Option<String>,
    trust_tier: Option<String>,
    lifecycle_state: Option<String>,
    archived_reason: Option<String>,
    dirty_patch: Map<String, Value>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SkipKind {
    Control,
    Compat,
    EvidenceChunk,
    Quarantined,
    Immutable,
    ExcludeFromDream,
    WorkItem,
    Inactive,
    AlreadyCompiled,
}

fn meta_str(meta: &Map<String, Value>, key: &str) -> Option<String> {
    non_empty_str(meta.get(key)).map(str::to_string)
}

fn is_true_flag(val: Option<&Value>) -> bool {
    match val {
        Some(Value::Bool(b)) => *b,
        Some(Value::String(s)) => s.trim().eq_ignore_ascii_case("true"),
        _ => false,
    }
}

fn extract_dense_vector(raw: Option<&Value>) -> Option<Vec<f32>> {
    let val = raw?;
    let arr = if let Some(a) = val.as_array() {
        a
    } else {
        val.as_object()?.get("dense")?.as_array()?
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let f = item.as_f64()? as f32;
        if !f.is_finite() {
            return None;
        }
        out.push(f);
    }
    (!out.is_empty()).then_some(out)
}

fn parse_relations(payload: &Map<String, Value>) -> Vec<Relation> {
    let Some(arr) = payload.get("relations").and_then(Value::as_array) else {
        return Vec::new();
    };
    arr.iter()
        .filter_map(|v| serde_json::from_value::<Relation>(v.clone()).ok())
        .collect()
}

fn parse_tags(payload: &Map<String, Value>) -> Vec<String> {
    let Some(arr) = payload.get("tags").and_then(Value::as_array) else {
        return Vec::new();
    };
    arr.iter()
        .filter_map(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

fn classify_skip(
    id: &str,
    payload: &Map<String, Value>,
    meta: &Map<String, Value>,
    ext: Option<&V2Ext>,
) -> Option<SkipKind> {
    let kind = non_empty_str(payload.get("kind"));
    let entity_kind = non_empty_str(payload.get("entity_kind"))
        .or_else(|| non_empty_str(meta.get("entity_kind")));
    let node_id = non_empty_str(payload.get("node_id"));

    if is_compat_point(id, kind, entity_kind, node_id) {
        return Some(SkipKind::Compat);
    }
    if is_control_point(id, kind, entity_kind, node_id) {
        return Some(SkipKind::Control);
    }
    let entity_kind = entity_kind.unwrap_or("");
    let node_id = node_id.unwrap_or("");
    if entity_kind == ENTITY_KIND_EVIDENCE_CHUNK {
        return Some(SkipKind::EvidenceChunk);
    }
    if is_true_flag(payload.get("quarantined")) || is_true_flag(meta.get("quarantined")) {
        return Some(SkipKind::Quarantined);
    }
    if entity_kind == ENTITY_KIND_WORK_ITEM || node_id.starts_with("work_item:") {
        return Some(SkipKind::WorkItem);
    }
    if is_true_flag(payload.get("immutable"))
        || is_true_flag(meta.get("immutable"))
        || ext.is_some_and(|e| e.immutable == Some(true))
    {
        return Some(SkipKind::Immutable);
    }
    if is_true_flag(payload.get("exclude_from_dream"))
        || is_true_flag(meta.get("exclude_from_dream"))
        || ext.is_some_and(|e| e.exclude_from_dream == Some(true))
    {
        return Some(SkipKind::ExcludeFromDream);
    }
    let state = non_empty_str(payload.get("state")).unwrap_or("active");
    let lifecycle = non_empty_str(payload.get("lifecycle_state"))
        .or_else(|| non_empty_str(meta.get(LIFECYCLE_STATE_METADATA_KEY)))
        .unwrap_or("");
    if state != "active" || matches!(lifecycle, "archived" | "retracted" | "superseded") {
        return Some(SkipKind::Inactive);
    }
    if payload.is_empty() || !payload.get("content").is_some_and(Value::is_string) {
        return Some(SkipKind::Control);
    }
    if meta.get(COMPILED_MARKER_KEY).and_then(Value::as_str) == Some("1") {
        return Some(SkipKind::AlreadyCompiled);
    }
    None
}

fn strict_parse_v2_ext(meta: &Map<String, Value>) -> Result<V2Ext, String> {
    let Some(raw) = meta.get(V2_EXT_METADATA_KEY) else {
        return Ok(V2Ext::default());
    };
    let Some(raw_str) = raw.as_str() else {
        return Err(format!("{V2_EXT_METADATA_KEY} must be a JSON string"));
    };
    let ext: V2Ext = serde_json::from_str(raw_str)
        .map_err(|e| format!("failed to parse {V2_EXT_METADATA_KEY}: {e}"))?;
    if ext.v != V2_EXT_VERSION {
        return Err(format!(
            "unsupported {V2_EXT_METADATA_KEY} version {}; expected {V2_EXT_VERSION}",
            ext.v
        ));
    }
    Ok(ext)
}

fn infer_trust_tier(payload: &Map<String, Value>, meta: &Map<String, Value>) -> &'static str {
    let verified = payload.get("verified").or_else(|| meta.get("verified"));
    if let Some(arr) = verified.and_then(Value::as_array) {
        let mut saw_machine = false;
        for entry in arr {
            if let Some(by) = non_empty_str(entry.get("by")) {
                if let Some(person) = by.strip_prefix("human:") {
                    if !person.trim().is_empty() {
                        return "human-reviewed";
                    }
                } else {
                    saw_machine = true;
                }
            }
        }
        if saw_machine {
            return "machine-confirmed";
        }
    } else if let Some(raw) = verified.and_then(Value::as_str)
        && let Ok(parsed) = serde_json::from_str::<Vec<Value>>(raw)
    {
        let mut saw_machine = false;
        for entry in parsed {
            if let Some(by) = non_empty_str(entry.get("by")) {
                if let Some(person) = by.strip_prefix("human:") {
                    if !person.trim().is_empty() {
                        return "human-reviewed";
                    }
                } else {
                    saw_machine = true;
                }
            }
        }
        if saw_machine {
            return "machine-confirmed";
        }
    }
    "unverified"
}

fn derive_active_lifecycle_tier(point: &LoadedPoint) -> &'static str {
    if point.tier.as_deref() == Some("l3-project") {
        "canonical_t3"
    } else if point.tier.as_deref() == Some("l2-scenario")
        || point.access_count >= 2
        || point.useful_count >= 1
    {
        "active_t2"
    } else {
        "active_t1"
    }
}

fn apply_archive_patch(point: &mut LoadedPoint, reason: String, stamp_v2: bool) {
    apply_archive_patch_with_target(point, reason, None, stamp_v2);
}

fn apply_archive_patch_with_target(
    point: &mut LoadedPoint,
    reason: String,
    consolidated_into: Option<&str>,
    stamp_v2: bool,
) {
    point.archived_reason = Some(reason.clone());
    point.metadata.insert(
        LIFECYCLE_STATE_METADATA_KEY.to_string(),
        Value::String(LIFECYCLE_COLD_ARCHIVE.to_string()),
    );
    point
        .metadata
        .insert(ARCHIVE_REASON_KEY.to_string(), Value::String(reason));
    if let Some(target) = consolidated_into {
        point.metadata.insert(
            CONSOLIDATED_INTO_KEY.to_string(),
            Value::String(target.to_string()),
        );
        point.dirty_patch.insert(
            CONSOLIDATED_INTO_KEY.to_string(),
            Value::String(target.to_string()),
        );
    }
    point.metadata.insert(
        COMPILED_MARKER_KEY.to_string(),
        Value::String("1".to_string()),
    );
    if stamp_v2 {
        point.metadata.insert(
            COMPILED_V2_MARKER_KEY.to_string(),
            Value::String("1".to_string()),
        );
    }
    point.dirty_patch.insert(
        "state".to_string(),
        Value::String(STATE_ARCHIVED.to_string()),
    );
    point.dirty_patch.insert(
        "lifecycle_state".to_string(),
        Value::String(LIFECYCLE_COLD_ARCHIVE.to_string()),
    );
    point.dirty_patch.insert(
        "metadata".to_string(),
        Value::Object(point.metadata.clone()),
    );
}

fn set_patch_if_changed(point: &mut LoadedPoint, key: &str, value: Value) {
    if point.payload.get(key) != Some(&value) {
        point.dirty_patch.insert(key.to_string(), value);
    }
}

fn is_generic_okf_type(val: Option<&str>) -> bool {
    match val {
        None => true,
        Some(s) => {
            let t = s.trim();
            t.is_empty() || t.eq_ignore_ascii_case("memory")
        }
    }
}

fn normalize_unit(v: &[f32]) -> Option<Vec<f32>> {
    let norm = v
        .iter()
        .map(|x| (*x as f64) * (*x as f64))
        .sum::<f64>()
        .sqrt();
    if !norm.is_finite() || norm <= 1e-12 {
        return None;
    }
    Some(v.iter().map(|x| (*x as f64 / norm) as f32).collect())
}

fn cosine_unit(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn simhash_band(vec: &[f32], seed: u64) -> u16 {
    let mut sig = 0u16;
    for bit in 0..16u64 {
        let mut h = seed.wrapping_add(bit.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let mut acc = 0.0f32;
        for (i, &x) in vec.iter().enumerate() {
            h = h
                .wrapping_add((i as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9))
                .rotate_left(13);
            h = (h ^ (h >> 30)).wrapping_mul(0x94d0_49bb_1331_11eb);
            let sign = if (h & 1) == 0 { 1.0 } else { -1.0 };
            acc += sign * x;
        }
        if acc >= 0.0 {
            sig |= 1 << bit;
        }
    }
    sig
}

fn merge_unique_lines(base: &str, addition: &str) -> String {
    let mut seen: BTreeSet<String> = base
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(|l| {
            l.split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .to_lowercase()
        })
        .collect();
    let mut out = base.trim_end().to_string();
    for raw in addition.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let key = line
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_lowercase();
        if seen.insert(key) {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(raw.trim_end());
        }
    }
    out
}

fn merge_strings_unique(dst: &mut Vec<String>, src: &[String]) -> bool {
    let mut seen: BTreeSet<String> = dst.iter().cloned().collect();
    let before = dst.len();
    for s in src {
        let t = s.trim();
        if !t.is_empty() && seen.insert(t.to_string()) {
            dst.push(t.to_string());
        }
    }
    dst.len() > before
}

fn merge_relations_unique(dst: &mut Vec<Relation>, src: &[Relation]) -> bool {
    let mut seen: BTreeSet<(String, String, String)> = dst
        .iter()
        .map(|r| (r.subject.clone(), r.predicate.clone(), r.object.clone()))
        .collect();
    let before = dst.len();
    for rel in src {
        if dst.len() >= MAX_RELATIONS_PER_RECORD {
            break;
        }
        let key = (
            rel.subject.clone(),
            rel.predicate.clone(),
            rel.object.clone(),
        );
        if seen.insert(key) {
            dst.push(rel.clone());
        }
    }
    dst.len() > before
}

fn insert_node_id_variants(set: &mut BTreeSet<String>, node_id: &str) {
    let trimmed = node_id.trim();
    if trimmed.is_empty() {
        return;
    }
    set.insert(trimmed.to_string());
    if let Some(bare) = trimmed.strip_prefix("node:")
        && !bare.is_empty()
    {
        set.insert(bare.to_string());
    }
}

fn insert_node_remap(
    remap: &mut BTreeMap<(String, String, String), String>,
    tenant: &str,
    project: &str,
    absorbed_node_id: &str,
    winner_node_id: &str,
) {
    let absorbed = absorbed_node_id.trim();
    let winner = winner_node_id.trim();
    if absorbed.is_empty() || winner.is_empty() || absorbed == winner {
        return;
    }
    remap.insert(
        (
            tenant.to_string(),
            project.to_string(),
            absorbed.to_string(),
        ),
        winner.to_string(),
    );
    if let Some(bare) = absorbed.strip_prefix("node:")
        && !bare.is_empty()
        && bare != winner
    {
        remap.insert(
            (tenant.to_string(), project.to_string(), bare.to_string()),
            winner.to_string(),
        );
    }
}

fn resolve_remap<'a>(
    remap: &'a BTreeMap<(String, String, String), String>,
    tenant: &str,
    project: &str,
    node_id: &'a str,
) -> &'a str {
    let mut cur = node_id;
    for _ in 0..16 {
        let key = (tenant.to_string(), project.to_string(), cur.to_string());
        if let Some(next) = remap.get(&key) {
            if next == cur {
                break;
            }
            cur = next.as_str();
        } else {
            break;
        }
    }
    cur
}

fn remap_endpoint(
    raw: &str,
    remap: &BTreeMap<(String, String, String), String>,
    tenant: &str,
    project: &str,
) -> (String, bool) {
    let trimmed = raw.trim();
    let resolved_exact = resolve_remap(remap, tenant, project, trimmed);
    if resolved_exact != trimmed {
        if trimmed.starts_with("node:") {
            return (format_node_endpoint(resolved_exact), true);
        }
        return (resolved_exact.to_string(), true);
    }
    if let Some(bare) = trimmed.strip_prefix("node:") {
        let resolved_bare = resolve_remap(remap, tenant, project, bare);
        if resolved_bare != bare {
            return (format_node_endpoint(resolved_bare), true);
        }
    }
    (trimmed.to_string(), false)
}

fn remap_and_prune_relations(
    loaded: &mut [LoadedPoint],
    node_remap: &BTreeMap<(String, String, String), String>,
    archived_node_ids: &BTreeSet<String>,
    report: &mut CollectionCompileReport,
) {
    if node_remap.is_empty() && archived_node_ids.is_empty() {
        return;
    }
    for p in loaded.iter_mut() {
        if p.archived_reason.is_some() || p.relations.is_empty() {
            continue;
        }
        let tenant = p.tenant_partition.as_deref().unwrap_or("");
        let project = p.project.as_deref().unwrap_or("");
        let mut changed = false;
        let mut seen: BTreeSet<(String, String, String)> = BTreeSet::new();
        let mut updated_rels = Vec::with_capacity(p.relations.len());
        for rel in &p.relations {
            let (new_subj, sc) = remap_endpoint(&rel.subject, node_remap, tenant, project);
            let (new_obj, oc) = remap_endpoint(&rel.object, node_remap, tenant, project);
            if sc || oc {
                changed = true;
                report.relations_remapped += 1;
            }
            let bare_s = new_subj.strip_prefix("node:").unwrap_or(&new_subj);
            let bare_o = new_obj.strip_prefix("node:").unwrap_or(&new_obj);
            if bare_s == bare_o {
                changed = true;
                continue;
            }
            if let Some(obj_bare) = new_obj.strip_prefix("node:")
                && (archived_node_ids.contains(&new_obj) || archived_node_ids.contains(obj_bare))
            {
                changed = true;
                report.relations_remapped += 1;
                continue;
            }
            let key = (new_subj.clone(), rel.predicate.clone(), new_obj.clone());
            if !seen.insert(key) {
                changed = true;
                continue;
            }
            let mut next = rel.clone();
            next.subject = new_subj;
            next.object = new_obj;
            updated_rels.push(next);
        }
        if changed {
            updated_rels.truncate(MAX_RELATIONS_PER_RECORD);
            p.relations = updated_rels;
            if let Ok(v) = serde_json::to_value(&p.relations) {
                set_patch_if_changed(p, "relations", v);
            }
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct VectorSchema {
    named_dense: bool,
    has_lexical_sparse: bool,
}

async fn fetch_vector_schema(
    client: &Client,
    base_url: &str,
    api_key: Option<&str>,
    collection: &str,
) -> VectorSchema {
    let url = format!("{base_url}/collections/{collection}");
    let Ok(resp) = apply_auth(client.get(&url), api_key).send().await else {
        return VectorSchema {
            named_dense: true,
            has_lexical_sparse: false,
        };
    };
    if !resp.status().is_success() {
        return VectorSchema {
            named_dense: true,
            has_lexical_sparse: false,
        };
    }
    let Ok(data) = resp.json::<Value>().await else {
        return VectorSchema {
            named_dense: true,
            has_lexical_sparse: false,
        };
    };
    let params = &data["result"]["config"]["params"];
    let vectors = &params["vectors"];
    let named_dense = vectors
        .as_object()
        .is_some_and(|m| m.contains_key(VECTOR_DENSE));
    let has_lexical_sparse = params["sparse_vectors"]
        .as_object()
        .is_some_and(|m| m.contains_key(VECTOR_LEXICAL));
    VectorSchema {
        named_dense: if vectors.is_null() { true } else { named_dense },
        has_lexical_sparse,
    }
}

fn consolidate_chunks_and_near_dups(
    loaded: &mut [LoadedPoint],
    near_dup_threshold: f32,
    stamp_v2: bool,
    node_remap: &mut BTreeMap<(String, String, String), String>,
    report: &mut CollectionCompileReport,
) {
    // 1. Lossless multi-chunk consolidation (`<base>#chunk-1..N` in same scope).
    let mut chunk_groups: BTreeMap<(String, String, String), Vec<(usize, usize)>> = BTreeMap::new();
    for (idx, p) in loaded.iter().enumerate() {
        if p.archived_reason.is_some() {
            continue;
        }
        if let Some((base, chunk_idx)) = parse_chunk_parent(&p.node_id) {
            chunk_groups
                .entry((
                    p.tenant_partition.clone().unwrap_or_default(),
                    p.project.clone().unwrap_or_default(),
                    base,
                ))
                .or_default()
                .push((chunk_idx, idx));
        }
    }

    for ((tenant, project, _base), mut entries) in chunk_groups {
        if entries.len() < 2 {
            continue;
        }
        entries.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| loaded[a.1].id.cmp(&loaded[b.1].id))
        });

        let mut seg_winner = entries[0].1;
        for &(_, cur_idx) in &entries[1..] {
            let candidate_merged =
                merge_unique_lines(&loaded[seg_winner].content, &loaded[cur_idx].content);
            if candidate_merged.chars().count() <= CONSOLIDATION_ATOMIC_MAX_CHARS {
                // Absorb cur_idx into seg_winner losslessly.
                let winner_node_id = loaded[seg_winner].node_id.clone();
                let absorbed_node_id = loaded[cur_idx].node_id.clone();
                let absorbed_tags = loaded[cur_idx].tags.clone();
                let absorbed_refs = loaded[cur_idx].ext.entity_refs.clone();
                let absorbed_rels = loaded[cur_idx].relations.clone();
                let absorbed_ev = loaded[cur_idx].evidence_ref.clone();
                let absorbed_access = loaded[cur_idx].access_count;
                let absorbed_useful = loaded[cur_idx].useful_count;

                let winner = &mut loaded[seg_winner];
                let content_changed = candidate_merged != winner.content;
                winner.content = candidate_merged;
                winner.access_count = winner.access_count.saturating_add(absorbed_access);
                winner.useful_count = winner.useful_count.saturating_add(absorbed_useful);
                let tags_changed = merge_strings_unique(&mut winner.tags, &absorbed_tags);
                let refs_changed = {
                    let before = winner.ext.entity_refs.len();
                    winner.ext.add_entity_refs(absorbed_refs);
                    winner.ext.entity_refs.len() > before
                };
                let rels_changed = merge_relations_unique(&mut winner.relations, &absorbed_rels);
                let mut ev_changed = false;
                if winner.evidence_ref.is_none() && absorbed_ev.is_some() {
                    winner.evidence_ref = absorbed_ev;
                    ev_changed = true;
                }
                if content_changed {
                    let v = Value::String(winner.content.clone());
                    set_patch_if_changed(winner, "content", v);
                }
                if tags_changed {
                    let v = json!(winner.tags);
                    set_patch_if_changed(winner, "tags", v);
                }
                if refs_changed {
                    let v = json!(winner.ext.entity_refs);
                    set_patch_if_changed(winner, "entity_refs", v);
                    winner.ext.v = V2_EXT_VERSION;
                    if let Ok(ser) = serde_json::to_string(&winner.ext) {
                        winner
                            .metadata
                            .insert(V2_EXT_METADATA_KEY.into(), Value::String(ser));
                    }
                    let meta_val = Value::Object(winner.metadata.clone());
                    set_patch_if_changed(winner, "metadata", meta_val);
                }
                if rels_changed && let Ok(v) = serde_json::to_value(&winner.relations) {
                    set_patch_if_changed(winner, "relations", v);
                }
                if ev_changed && let Some(ref ev) = winner.evidence_ref {
                    let v = Value::String(ev.clone());
                    set_patch_if_changed(winner, "evidence_ref", v);
                }
                let access_v = json!(winner.access_count);
                set_patch_if_changed(winner, "access_count", access_v);
                let useful_v = json!(winner.useful_count);
                set_patch_if_changed(winner, "useful_count", useful_v);

                apply_archive_patch_with_target(
                    &mut loaded[cur_idx],
                    "consolidated_chunk".to_string(),
                    Some(&winner_node_id),
                    stamp_v2,
                );
                insert_node_remap(
                    node_remap,
                    &tenant,
                    &project,
                    &absorbed_node_id,
                    &winner_node_id,
                );
                report.chunks_consolidated += 1;
            } else {
                // Start a new minimal atomic segment.
                seg_winner = cur_idx;
            }
        }
    }

    // 2. Same-scope near-duplicate consolidation (`cosine >= threshold`, same tenant, project, okf_type).
    let mut nd_groups: BTreeMap<(String, String, String), Vec<usize>> = BTreeMap::new();
    for (idx, p) in loaded.iter().enumerate() {
        if p.archived_reason.is_some() || p.dense_vector.is_none() {
            continue;
        }
        let okf = p
            .okf_type
            .as_deref()
            .unwrap_or("Reference")
            .trim()
            .to_lowercase();
        nd_groups
            .entry((
                p.tenant_partition.clone().unwrap_or_default(),
                p.project.clone().unwrap_or_default(),
                okf,
            ))
            .or_default()
            .push(idx);
    }

    for ((tenant, project, _okf), indices) in nd_groups {
        if indices.len() < 2 {
            continue;
        }
        let units: Vec<Option<Vec<f32>>> = indices
            .iter()
            .map(|&i| loaded[i].dense_vector.as_deref().and_then(normalize_unit))
            .collect();

        // Collect candidate index pairs within this bucket (exact for <= 2000, SimHash LSH otherwise).
        let mut candidate_pairs: Vec<(usize, usize)> = Vec::new();
        if indices.len() <= 2_000 {
            for a in 0..indices.len() {
                if units[a].is_none() {
                    continue;
                }
                for (b, unit_b) in units
                    .iter()
                    .enumerate()
                    .skip(a + 1)
                    .take(indices.len() - a - 1)
                {
                    if unit_b.is_some() {
                        candidate_pairs.push((a, b));
                    }
                }
            }
        } else {
            let mut seen_pairs: BTreeSet<(usize, usize)> = BTreeSet::new();
            for seed in [
                0x1111_2222_3333_4444u64,
                0x5555_6666_7777_8888,
                0x9999_aaaa_bbbb_cccc,
                0xdead_beef_cafe_babe,
            ] {
                let mut buckets: BTreeMap<u16, Vec<usize>> = BTreeMap::new();
                for (pos, u) in units.iter().enumerate() {
                    if let Some(vec) = u {
                        buckets
                            .entry(simhash_band(vec, seed))
                            .or_default()
                            .push(pos);
                    }
                }
                for members in buckets.values() {
                    if members.len() > 256 {
                        continue;
                    }
                    for i in 0..members.len() {
                        for j in (i + 1)..members.len() {
                            let pair = (members[i].min(members[j]), members[i].max(members[j]));
                            if seen_pairs.insert(pair) {
                                candidate_pairs.push(pair);
                            }
                        }
                    }
                }
            }
        }

        // Union-find merge candidates above cosine threshold, picking deterministic best winner.
        let mut absorbed_into: BTreeMap<usize, usize> = BTreeMap::new();
        let mut winner_absorbs: BTreeMap<usize, usize> = BTreeMap::new();
        for (a_pos, b_pos) in candidate_pairs {
            let (Some(va), Some(vb)) = (&units[a_pos], &units[b_pos]) else {
                continue;
            };
            if cosine_unit(va, vb) < near_dup_threshold {
                continue;
            }
            let ia = indices[a_pos];
            let ib = indices[b_pos];
            if absorbed_into.contains_key(&ia) || absorbed_into.contains_key(&ib) {
                continue;
            }
            if loaded[ia].archived_reason.is_some() || loaded[ib].archived_reason.is_some() {
                continue;
            }
            // Do not merge different chunks of the same doc here (handled losslessly above).
            if let (Some((ba, _)), Some((bb, _))) = (
                parse_chunk_parent(&loaded[ia].node_id),
                parse_chunk_parent(&loaded[ib].node_id),
            ) && ba == bb
            {
                continue;
            }
            fn rank(p: &LoadedPoint) -> (usize, u64, usize, &str) {
                (
                    p.relations.len(),
                    p.access_count,
                    p.content.len(),
                    p.created_at.as_deref().unwrap_or(""),
                )
            }
            let (win_idx, lose_idx) = if rank(&loaded[ia]) > rank(&loaded[ib])
                || (rank(&loaded[ia]) == rank(&loaded[ib]) && loaded[ia].id <= loaded[ib].id)
            {
                (ia, ib)
            } else {
                (ib, ia)
            };
            if winner_absorbs.contains_key(&lose_idx) {
                continue;
            }
            if winner_absorbs.get(&win_idx).copied().unwrap_or(0)
                >= CONSOLIDATION_MAX_NEAR_DUP_ABSORBS
            {
                continue;
            }
            let merged_content =
                merge_unique_lines(&loaded[win_idx].content, &loaded[lose_idx].content);
            if merged_content != loaded[win_idx].content
                && merged_content.chars().count() > CONSOLIDATION_NEAR_DUP_MAX_CHARS
            {
                continue;
            }
            absorbed_into.insert(lose_idx, win_idx);
            *winner_absorbs.entry(win_idx).or_insert(0) += 1;

            let winner_id = loaded[win_idx].id.clone();
            let winner_node_id = loaded[win_idx].node_id.clone();
            let lose_node_id = loaded[lose_idx].node_id.clone();
            let lose_tags = loaded[lose_idx].tags.clone();
            let lose_refs = loaded[lose_idx].ext.entity_refs.clone();
            let lose_rels = loaded[lose_idx].relations.clone();
            let lose_ev = loaded[lose_idx].evidence_ref.clone();
            let lose_access = loaded[lose_idx].access_count;
            let lose_useful = loaded[lose_idx].useful_count;

            let winner = &mut loaded[win_idx];
            if merged_content != winner.content {
                winner.content = merged_content;
                let v = Value::String(winner.content.clone());
                set_patch_if_changed(winner, "content", v);
            }
            winner.access_count = winner.access_count.saturating_add(lose_access);
            winner.useful_count = winner.useful_count.saturating_add(lose_useful);
            let access_v = json!(winner.access_count);
            set_patch_if_changed(winner, "access_count", access_v);
            let useful_v = json!(winner.useful_count);
            set_patch_if_changed(winner, "useful_count", useful_v);
            if merge_strings_unique(&mut winner.tags, &lose_tags) {
                let v = json!(winner.tags);
                set_patch_if_changed(winner, "tags", v);
            }
            let before_refs = winner.ext.entity_refs.len();
            winner.ext.add_entity_refs(lose_refs);
            if winner.ext.entity_refs.len() > before_refs {
                let v = json!(winner.ext.entity_refs);
                set_patch_if_changed(winner, "entity_refs", v);
                winner.ext.v = V2_EXT_VERSION;
                if let Ok(ser) = serde_json::to_string(&winner.ext) {
                    winner
                        .metadata
                        .insert(V2_EXT_METADATA_KEY.into(), Value::String(ser));
                }
                let meta_val = Value::Object(winner.metadata.clone());
                set_patch_if_changed(winner, "metadata", meta_val);
            }
            if winner.evidence_ref.is_none() && lose_ev.is_some() {
                winner.evidence_ref = lose_ev;
                if let Some(ref ev) = winner.evidence_ref {
                    let v = Value::String(ev.clone());
                    set_patch_if_changed(winner, "evidence_ref", v);
                }
            }
            if merge_relations_unique(&mut winner.relations, &lose_rels)
                && let Ok(v) = serde_json::to_value(&winner.relations)
            {
                set_patch_if_changed(winner, "relations", v);
            }

            apply_archive_patch_with_target(
                &mut loaded[lose_idx],
                format!("near_dup_of:{winner_id}"),
                Some(&winner_node_id),
                stamp_v2,
            );
            insert_node_remap(
                node_remap,
                &tenant,
                &project,
                &lose_node_id,
                &winner_node_id,
            );
            report.near_dups_consolidated += 1;
        }
    }
}

pub(super) async fn run(args: Args) -> Result<()> {
    let apply = args.apply;
    let mode = if apply { "apply" } else { "dry-run" };
    let base_url = args.qdrant_url.trim_end_matches('/').to_string();
    let api_key = match args.api_key_env.as_deref() {
        Some(var) => {
            let val = std::env::var(var)
                .with_context(|| format!("environment variable {var} is not set"))?;
            Some(val)
        }
        None => None,
    };
    ensure!(args.batch_size > 0, "--batch-size must be greater than 0");
    ensure!(
        (0.0..=1.0).contains(&args.min_link_score),
        "--min-link-score must be within 0.0..=1.0"
    );

    let client = Client::builder()
        .timeout(Duration::from_secs(60))
        .build()
        .context("build HTTP client")?;
    let mut checkpoint = load_checkpoint(args.checkpoint_file.as_deref())?;
    let mut reports = Vec::with_capacity(args.collections.len());

    for collection in &args.collections {
        let report = compile_collection(
            &client,
            &base_url,
            api_key.as_deref(),
            collection,
            &args,
            apply,
            &mut checkpoint,
        )
        .await?;
        reports.push(report);
        if apply {
            save_checkpoint(args.checkpoint_file.as_deref(), &checkpoint)?;
        }
    }

    let run_report = CorpusCompileReport {
        mode: mode.to_string(),
        qdrant_url: base_url,
        collections: reports,
    };

    if args.json {
        println!("{}", serde_json::to_string_pretty(&run_report)?);
    } else {
        println!("# artesian memory compile-corpus ({mode})");
        for c in &run_report.collections {
            println!(
                "  {}: scanned={} pending={} applied={} junk_archived={} dups_archived={} okf_reclassified={} titles_cleaned={} chunks_merged={} near_dups_merged={} rels_remapped={} enriched={} links(part_of={}, supersedes={}, extends={}, complements={}) communities(L0={}, L1={}, assigned={}, reports={}) skipped(control={}, compat={}, evidence={}, quarantined={}, immutable={}, exclude_dream={}, work_item={}, inactive={}, compiled={}, invalid_v2_ext={})",
                c.collection,
                c.points_scanned,
                c.pending_updates,
                c.applied_updates,
                c.junk_archived,
                c.exact_dups_archived,
                c.okf_memory_reclassified,
                c.dirty_titles_cleaned,
                c.chunks_consolidated,
                c.near_dups_consolidated,
                c.relations_remapped,
                c.enriched_points,
                c.links_part_of_added,
                c.links_supersedes_added,
                c.links_extends_added,
                c.links_complements_added,
                c.communities_l0,
                c.communities_l1,
                c.community_assignments_updated,
                c.community_reports_upserted,
                c.skipped_control,
                c.skipped_compat,
                c.skipped_evidence_chunk,
                c.skipped_quarantined,
                c.skipped_immutable,
                c.skipped_exclude_from_dream,
                c.skipped_work_item,
                c.skipped_inactive,
                c.skipped_already_compiled,
                c.skipped_invalid_v2_ext.len(),
            );
        }
    }
    Ok(())
}

async fn compile_collection(
    client: &Client,
    base_url: &str,
    api_key: Option<&str>,
    collection: &str,
    args: &Args,
    apply: bool,
    checkpoint: &mut CheckpointState,
) -> Result<CollectionCompileReport> {
    let mut report = CollectionCompileReport {
        collection: collection.to_string(),
        mode: if apply { "apply" } else { "dry-run" }.to_string(),
        resumed_from_offset: checkpoint.offsets.get(collection).cloned(),
        ..Default::default()
    };

    // Whole-corpus compilation holds all points in memory for cross-collection dedup, linking,
    // and community detection. A mid-scan offset checkpoint without saved corpus items cannot be
    // resumed without silently compiling a partial corpus — fail closed instead.
    if let Some(mid_offset) = checkpoint.offsets.get(collection).filter(|v| !v.is_null()) {
        anyhow::bail!(
            "cannot safely resume compile-corpus for collection {collection:?} from mid-scan checkpoint offset {mid_offset}: saved corpus items are absent; remove or reset the checkpoint file to run a clean full scan"
        );
    }

    // Scroll collection points cleanly from the beginning.
    let scroll_url = format!("{base_url}/collections/{collection}/points/scroll");
    let mut offset: Option<Value> = None;
    let mut loaded: Vec<LoadedPoint> = Vec::new();
    let with_vector = !args.skip_linking || args.consolidate || args.build_communities;
    let want_v2 = args.consolidate || args.build_communities;
    let mut existing_community_reports: BTreeMap<String, Map<String, Value>> = BTreeMap::new();
    let mut skipped_active_node_ids: BTreeSet<String> = BTreeSet::new();
    let mut inactive_node_ids: BTreeSet<String> = BTreeSet::new();
    let mut seen_cursors: HashSet<String> = HashSet::new();

    loop {
        let (points, next_offset) = scroll_points_page(
            client,
            &scroll_url,
            api_key,
            args.batch_size,
            with_vector,
            offset.as_ref(),
        )
        .await?;
        if let Some(ref next) = next_offset
            && !seen_cursors.insert(scroll_cursor_key(next))
        {
            bail!("Qdrant scroll at {scroll_url} returned cyclic next_page_offset: {next}");
        }
        for pt in points {
            report.points_scanned += 1;
            let (id, raw_id) = match pt.get("id") {
                Some(raw @ Value::String(s)) if crate::qdrant_ops::is_valid_qdrant_uuid(s) => {
                    (s.clone(), raw.clone())
                }
                Some(raw @ Value::Number(n)) if n.is_u64() => (n.to_string(), raw.clone()),
                other => {
                    bail!(
                        "Qdrant scroll response at {scroll_url} contains invalid point id: {other:?}"
                    );
                }
            };
            let payload = pt
                .get("payload")
                .and_then(Value::as_object)
                .cloned()
                .with_context(|| {
                    format!(
                        "Qdrant scroll response at {scroll_url} missing object payload for point {id}"
                    )
                })?;
            let meta = payload
                .get("metadata")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();

            let pt_node_id = non_empty_str(payload.get("node_id")).unwrap_or(&id);
            let pt_state = non_empty_str(payload.get("state")).unwrap_or("active");
            let pt_lifecycle = non_empty_str(payload.get("lifecycle_state"))
                .or_else(|| non_empty_str(meta.get(LIFECYCLE_STATE_METADATA_KEY)))
                .unwrap_or("");
            let pt_is_inactive = pt_state != "active"
                || matches!(pt_lifecycle, "archived" | "retracted" | "superseded");

            // Track existing CommunityReport points so repeat --dry-run reports 0 pending upserts.
            if non_empty_str(payload.get(KEY_ENTITY_KIND)) == Some(COMMUNITY_REPORT_ENTITY_KIND) {
                insert_node_id_variants(&mut skipped_active_node_ids, pt_node_id);
                existing_community_reports.insert(id.clone(), payload);
                report.skipped_already_compiled += 1;
                continue;
            }

            // Pre-check structural skips before parsing v2_ext so control/compat never fail.
            if let Some(skip) = classify_skip(&id, &payload, &meta, None) {
                match skip {
                    SkipKind::Control => report.skipped_control += 1,
                    SkipKind::Compat => report.skipped_compat += 1,
                    SkipKind::EvidenceChunk => report.skipped_evidence_chunk += 1,
                    SkipKind::Quarantined => report.skipped_quarantined += 1,
                    SkipKind::Immutable => report.skipped_immutable += 1,
                    SkipKind::ExcludeFromDream => report.skipped_exclude_from_dream += 1,
                    SkipKind::WorkItem => report.skipped_work_item += 1,
                    SkipKind::Inactive => report.skipped_inactive += 1,
                    SkipKind::AlreadyCompiled => {
                        let cur_okf = non_empty_str(payload.get(OKF_TYPE_METADATA_KEY))
                            .or_else(|| non_empty_str(meta.get(OKF_TYPE_METADATA_KEY)));
                        let cur_title = non_empty_str(meta.get("heading"))
                            .or_else(|| non_empty_str(meta.get("title")));
                        let has_v2 =
                            meta.get(COMPILED_V2_MARKER_KEY).and_then(Value::as_str) == Some("1");
                        let needs_refresh = (want_v2 && !has_v2)
                            || is_generic_okf_type(cur_okf)
                            || cur_title.is_some_and(is_dirty_title);
                        if !needs_refresh {
                            insert_node_id_variants(&mut skipped_active_node_ids, pt_node_id);
                            report.skipped_already_compiled += 1;
                            continue;
                        }
                    }
                }
                if !matches!(skip, SkipKind::AlreadyCompiled) {
                    if pt_is_inactive {
                        insert_node_id_variants(&mut inactive_node_ids, pt_node_id);
                    } else {
                        insert_node_id_variants(&mut skipped_active_node_ids, pt_node_id);
                    }
                    continue;
                }
            }

            // Strictly validate existing artesian.v2.ext; NEVER overwrite malformed values.
            let ext = match strict_parse_v2_ext(&meta) {
                Ok(e) => e,
                Err(reason) => {
                    if pt_is_inactive {
                        insert_node_id_variants(&mut inactive_node_ids, pt_node_id);
                    } else {
                        insert_node_id_variants(&mut skipped_active_node_ids, pt_node_id);
                    }
                    report.skipped_invalid_v2_ext.push(InvalidV2ExtEntry {
                        id,
                        node_id: non_empty_str(payload.get("node_id")).map(str::to_string),
                        reason,
                    });
                    continue;
                }
            };

            // Re-check v2_ext-backed flags ONLY (`immutable`, `exclude_from_dream`).
            if ext.immutable == Some(true) {
                insert_node_id_variants(&mut skipped_active_node_ids, pt_node_id);
                report.skipped_immutable += 1;
                continue;
            }
            if ext.exclude_from_dream == Some(true) {
                insert_node_id_variants(&mut skipped_active_node_ids, pt_node_id);
                report.skipped_exclude_from_dream += 1;
                continue;
            }

            let dense_vector = extract_dense_vector(pt.get("vector"));
            let node_id = non_empty_str(payload.get("node_id"))
                .unwrap_or(&id)
                .to_string();
            let content = payload
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let tags = parse_tags(&payload);
            let tenant_partition =
                non_empty_str(payload.get("tenant_partition")).map(str::to_string);
            let project = non_empty_str(payload.get("project")).map(str::to_string);
            let entity_kind = non_empty_str(payload.get("entity_kind"))
                .or_else(|| non_empty_str(meta.get("entity_kind")))
                .map(str::to_string);
            let state_key = non_empty_str(payload.get(STATE_KEY_METADATA_KEY))
                .or_else(|| non_empty_str(meta.get(STATE_KEY_METADATA_KEY)))
                .map(str::to_string);
            let event_start = non_empty_str(payload.get(EVENT_START_METADATA_KEY))
                .or_else(|| non_empty_str(meta.get(EVENT_START_METADATA_KEY)))
                .map(str::to_string);
            let created_at = non_empty_str(payload.get("created_at")).map(str::to_string);
            let access_count = payload
                .get("access_count")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let useful_count = payload
                .get("useful_count")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let tier = non_empty_str(payload.get("tier")).map(str::to_string);
            let evidence_ref = non_empty_str(payload.get("evidence_ref")).map(str::to_string);
            let relations = parse_relations(&payload);
            let record_kind = non_empty_str(payload.get("record_kind")).map(str::to_string);
            let okf_type = non_empty_str(payload.get(OKF_TYPE_METADATA_KEY))
                .or_else(|| non_empty_str(meta.get(OKF_TYPE_METADATA_KEY)))
                .map(str::to_string);
            let trust_tier = non_empty_str(payload.get(TRUST_TIER_METADATA_KEY))
                .or_else(|| non_empty_str(meta.get(TRUST_TIER_METADATA_KEY)))
                .map(str::to_string);
            let lifecycle_state = non_empty_str(payload.get(LIFECYCLE_STATE_METADATA_KEY))
                .or_else(|| non_empty_str(meta.get(LIFECYCLE_STATE_METADATA_KEY)))
                .map(str::to_string);

            loaded.push(LoadedPoint {
                id,
                raw_id,
                payload,
                dense_vector,
                ext,
                metadata: meta,
                node_id,
                content,
                tags,
                tenant_partition,
                project,
                entity_kind,
                state_key,
                event_start,
                created_at,
                access_count,
                useful_count,
                tier,
                evidence_ref,
                relations,
                record_kind,
                okf_type,
                trust_tier,
                lifecycle_state,
                archived_reason: None,
                dirty_patch: Map::new(),
            });
        }

        match next_offset {
            Some(next) => {
                offset = Some(next);
            }
            None => {
                if apply {
                    checkpoint.offsets.remove(collection);
                }
                break;
            }
        }
    }

    // ── Phase 1: Reversible Junk Archival & Exact Same-Scope Dedup ───────────
    for point in &mut loaded {
        let is_verbatim_with_evidence = point.ext.infer_mode == Some(aquifer::InferMode::Verbatim)
            && point
                .evidence_ref
                .as_deref()
                .is_some_and(|e| !e.trim().is_empty());
        if is_verbatim_with_evidence {
            continue;
        }
        let findings = inspect_memory_hygiene(&point.content);
        if let Some(first) = findings.first() {
            apply_archive_patch(point, format!("hygiene:{}", first.kind.as_str()), want_v2);
            report.junk_archived += 1;
        }
    }

    let mut node_remap: BTreeMap<(String, String, String), String> = BTreeMap::new();

    // Exact normalized-content dedup within identical (collection, tenant_partition, project).
    let mut dup_groups: BTreeMap<(String, String, String, String), Vec<usize>> = BTreeMap::new();
    for (idx, point) in loaded.iter().enumerate() {
        if point.archived_reason.is_some() {
            continue;
        }
        let key = (
            collection.to_string(),
            point.tenant_partition.clone().unwrap_or_default(),
            point.project.clone().unwrap_or_default(),
            dedup_key(&point.content),
        );
        dup_groups.entry(key).or_default().push(idx);
    }
    for indices in dup_groups.values_mut() {
        if indices.len() <= 1 {
            continue;
        }
        indices.sort_by(|&a, &b| {
            let pa = &loaded[a];
            let pb = &loaded[b];
            pb.relations
                .len()
                .cmp(&pa.relations.len())
                .then_with(|| pb.access_count.cmp(&pa.access_count))
                .then_with(|| pb.created_at.cmp(&pa.created_at))
                .then_with(|| pa.id.cmp(&pb.id))
        });
        let winner_id = loaded[indices[0]].id.clone();
        let winner_node_id = loaded[indices[0]].node_id.clone();
        let winner_tenant = loaded[indices[0]]
            .tenant_partition
            .clone()
            .unwrap_or_default();
        let winner_project = loaded[indices[0]].project.clone().unwrap_or_default();
        for &dup_idx in &indices[1..] {
            let dup_node_id = loaded[dup_idx].node_id.clone();
            apply_archive_patch_with_target(
                &mut loaded[dup_idx],
                format!("exact_dup_of:{winner_id}"),
                Some(&winner_node_id),
                want_v2,
            );
            insert_node_remap(
                &mut node_remap,
                &winner_tenant,
                &winner_project,
                &dup_node_id,
                &winner_node_id,
            );
            report.exact_dups_archived += 1;
        }
    }

    // ── Phase 2: OKF v0.3 Classification, Titles & Bitemporal Extraction ─────
    for point in &mut loaded {
        if point.archived_reason.is_some() {
            continue;
        }
        let mut ext_changed = false;
        let mut memory_class_changed = false;
        let mut entity_refs_changed = false;

        // Clean L0 title (`heading` in metadata when absent OR dirty).
        let existing_title =
            meta_str(&point.metadata, "heading").or_else(|| meta_str(&point.metadata, "title"));
        let effective_title = match existing_title {
            Some(ref t) if !is_dirty_title(t) => Some(t.clone()),
            _ => {
                let derived = derive_clean_title(&point.content);
                if let Some(ref t) = derived {
                    if existing_title.is_some() {
                        report.dirty_titles_cleaned += 1;
                    }
                    point
                        .metadata
                        .insert("heading".to_string(), Value::String(t.clone()));
                }
                derived
            }
        };

        // okf_type (re-classify generic "memory" into semantic OKF v0.3 types; mirror top-level)
        let effective_okf_type = if is_generic_okf_type(point.okf_type.as_deref()) {
            let was_generic = point
                .okf_type
                .as_deref()
                .is_some_and(|s| s.trim().eq_ignore_ascii_case("memory"));
            let inferred =
                infer_okf_type(&point.content, effective_title.as_deref(), &point.tags).to_string();
            if was_generic {
                report.okf_memory_reclassified += 1;
            }
            point.okf_type = Some(inferred.clone());
            point.metadata.insert(
                OKF_TYPE_METADATA_KEY.to_string(),
                Value::String(inferred.clone()),
            );
            set_patch_if_changed(
                point,
                OKF_TYPE_METADATA_KEY,
                Value::String(inferred.clone()),
            );
            inferred
        } else {
            let existing = point.okf_type.clone().unwrap();
            set_patch_if_changed(
                point,
                OKF_TYPE_METADATA_KEY,
                Value::String(existing.clone()),
            );
            if non_empty_str(point.metadata.get(OKF_TYPE_METADATA_KEY)).is_none() {
                point.metadata.insert(
                    OKF_TYPE_METADATA_KEY.to_string(),
                    Value::String(existing.clone()),
                );
            }
            existing
        };

        // record_kind (never sets `record` without non-empty evidence_ref)
        let effective_record_kind = match point.record_kind.as_deref() {
            Some("record") => RecordKind::Record,
            Some("history") => RecordKind::History,
            Some("state") => RecordKind::State,
            _ => {
                let inferred = infer_record_kind(
                    &point.content,
                    &effective_okf_type,
                    point.evidence_ref.as_deref(),
                );
                let as_str = inferred.as_str().to_string();
                point.record_kind = Some(as_str.clone());
                point
                    .dirty_patch
                    .insert("record_kind".to_string(), Value::String(as_str));
                inferred
            }
        };

        // memory_class in v2_ext
        if point
            .ext
            .memory_class
            .as_deref()
            .is_none_or(|s| s.trim().is_empty())
        {
            let mc = infer_memory_class(&effective_okf_type, effective_record_kind, &point.content);
            point.ext.memory_class = Some(mc.to_string());
            memory_class_changed = true;
            ext_changed = true;
        }

        // trust_tier (always mirror to indexed top-level payload if absent)
        match point.trust_tier.clone() {
            Some(existing) => {
                if non_empty_str(point.payload.get(TRUST_TIER_METADATA_KEY)).is_none() {
                    point.dirty_patch.insert(
                        TRUST_TIER_METADATA_KEY.to_string(),
                        Value::String(existing.clone()),
                    );
                }
                if non_empty_str(point.metadata.get(TRUST_TIER_METADATA_KEY)).is_none() {
                    point
                        .metadata
                        .insert(TRUST_TIER_METADATA_KEY.to_string(), Value::String(existing));
                }
            }
            None => {
                let tt = infer_trust_tier(&point.payload, &point.metadata).to_string();
                point.trust_tier = Some(tt.clone());
                point.metadata.insert(
                    TRUST_TIER_METADATA_KEY.to_string(),
                    Value::String(tt.clone()),
                );
                point
                    .dirty_patch
                    .insert(TRUST_TIER_METADATA_KEY.to_string(), Value::String(tt));
            }
        }

        // lifecycle_state (always mirror to indexed top-level payload if absent)
        match point.lifecycle_state.clone() {
            Some(existing) => {
                if non_empty_str(point.payload.get(LIFECYCLE_STATE_METADATA_KEY)).is_none() {
                    point.dirty_patch.insert(
                        LIFECYCLE_STATE_METADATA_KEY.to_string(),
                        Value::String(existing.clone()),
                    );
                }
                if non_empty_str(point.metadata.get(LIFECYCLE_STATE_METADATA_KEY)).is_none() {
                    point.metadata.insert(
                        LIFECYCLE_STATE_METADATA_KEY.to_string(),
                        Value::String(existing),
                    );
                }
            }
            None => {
                let ls = derive_active_lifecycle_tier(point).to_string();
                point.lifecycle_state = Some(ls.clone());
                point.metadata.insert(
                    LIFECYCLE_STATE_METADATA_KEY.to_string(),
                    Value::String(ls.clone()),
                );
                point
                    .dirty_patch
                    .insert(LIFECYCLE_STATE_METADATA_KEY.to_string(), Value::String(ls));
            }
        }

        // event_start from explicit ISO dates (always mirror to indexed top-level payload if absent)
        match point.event_start.clone() {
            Some(existing) => {
                if non_empty_str(point.payload.get(EVENT_START_METADATA_KEY)).is_none() {
                    point.dirty_patch.insert(
                        EVENT_START_METADATA_KEY.to_string(),
                        Value::String(existing.clone()),
                    );
                }
                if non_empty_str(point.metadata.get(EVENT_START_METADATA_KEY)).is_none() {
                    point.metadata.insert(
                        EVENT_START_METADATA_KEY.to_string(),
                        Value::String(existing),
                    );
                }
            }
            None => {
                if let Some(ts) = extract_event_start(&point.content, effective_title.as_deref()) {
                    point.event_start = Some(ts.clone());
                    point.metadata.insert(
                        EVENT_START_METADATA_KEY.to_string(),
                        Value::String(ts.clone()),
                    );
                    point
                        .dirty_patch
                        .insert(EVENT_START_METADATA_KEY.to_string(), Value::String(ts));
                }
            }
        }

        // entity_refs merged losslessly
        let before_refs = point.ext.entity_refs.len();
        let extracted_refs = extract_clean_entity_refs(&point.content, &point.tags);
        if !extracted_refs.is_empty() {
            point.ext.add_entity_refs(extracted_refs);
            if point.ext.entity_refs.len() > before_refs {
                entity_refs_changed = true;
                ext_changed = true;
            }
        }
        if !point.ext.entity_refs.is_empty() {
            let existing_top: BTreeSet<String> = point
                .payload
                .get("entity_refs")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default();
            let desired_top: BTreeSet<String> = point.ext.entity_refs.iter().cloned().collect();
            if existing_top != desired_top {
                point.dirty_patch.insert(
                    "entity_refs".to_string(),
                    Value::Array(
                        point
                            .ext
                            .entity_refs
                            .iter()
                            .map(|s| Value::String(s.clone()))
                            .collect(),
                    ),
                );
            }
        }

        if ext_changed {
            let mut raw_ext: Map<String, Value> = match point.metadata.get(V2_EXT_METADATA_KEY) {
                Some(Value::String(raw)) => match serde_json::from_str::<Value>(raw) {
                    Ok(Value::Object(map)) => map,
                    _ => {
                        anyhow::bail!("existing {V2_EXT_METADATA_KEY} must be a valid JSON object")
                    }
                },
                None => Map::new(),
                Some(_) => anyhow::bail!("{V2_EXT_METADATA_KEY} must be a JSON string"),
            };
            raw_ext.insert("v".to_string(), Value::from(V2_EXT_VERSION));
            if memory_class_changed && let Some(mc) = point.ext.memory_class.clone() {
                raw_ext.insert("memory_class".to_string(), Value::String(mc));
            }
            if entity_refs_changed {
                raw_ext.insert(
                    "entity_refs".to_string(),
                    serde_json::to_value(&point.ext.entity_refs)
                        .context("serialize compiled artesian.v2.ext entity_refs")?,
                );
            }
            let serialized = serde_json::to_string(&Value::Object(raw_ext))
                .context("serialize compiled artesian.v2.ext")?;
            point
                .metadata
                .insert(V2_EXT_METADATA_KEY.to_string(), Value::String(serialized));
        }

        point.metadata.insert(
            COMPILED_MARKER_KEY.to_string(),
            Value::String("1".to_string()),
        );
        if want_v2 {
            point.metadata.insert(
                COMPILED_V2_MARKER_KEY.to_string(),
                Value::String("1".to_string()),
            );
        }
        let meta_changed =
            point.payload.get("metadata").and_then(Value::as_object) != Some(&point.metadata);
        if meta_changed {
            point.dirty_patch.insert(
                "metadata".to_string(),
                Value::Object(point.metadata.clone()),
            );
        }
        if !point.dirty_patch.is_empty() {
            report.enriched_points += 1;
        }
    }

    // ── Phase 2.5: Lossless Multi-Chunk & Near-Duplicate Consolidation ───────
    if args.consolidate {
        consolidate_chunks_and_near_dups(
            &mut loaded,
            args.near_dup_threshold,
            want_v2,
            &mut node_remap,
            &mut report,
        );
    }

    // Remap absorbed node references and prune dangling edges pointing to archived targets.
    let mut surviving_active_node_ids = skipped_active_node_ids;
    let mut archived_node_ids = inactive_node_ids;
    for p in &loaded {
        if p.archived_reason.is_some() {
            insert_node_id_variants(&mut archived_node_ids, &p.node_id);
        } else {
            insert_node_id_variants(&mut surviving_active_node_ids, &p.node_id);
        }
    }
    for active_id in &surviving_active_node_ids {
        archived_node_ids.remove(active_id);
    }
    remap_and_prune_relations(&mut loaded, &node_remap, &archived_node_ids, &mut report);

    // ── Phase 3: Same-Scope Knowledge Graph Linking ──────────────────────────
    if !args.skip_linking {
        // Track archived IDs so vector query hits pointing at newly-archived nodes are ignored.
        let archived_ids: BTreeSet<String> = loaded
            .iter()
            .filter(|p| p.archived_reason.is_some())
            .map(|p| p.id.clone())
            .collect();

        // Build same-scope node index for chunk `part_of` linking.
        let mut node_index: BTreeMap<(Option<String>, Option<String>, String), String> =
            BTreeMap::new();
        for p in &loaded {
            if p.archived_reason.is_some() {
                continue;
            }
            node_index.insert(
                (
                    p.tenant_partition.clone(),
                    p.project.clone(),
                    p.node_id.clone(),
                ),
                p.node_id.clone(),
            );
        }

        // Step 3a: `#chunk-N` (N > 1) -> `part_of` -> same-scope `#chunk-1` or `<base>`.
        for p in &mut loaded {
            if p.archived_reason.is_some() {
                continue;
            }
            if let Some((base, idx)) = parse_chunk_parent(&p.node_id)
                && idx > 1
                && p.relations.len() < MAX_RELATIONS_PER_RECORD
            {
                let parent_opt = node_index
                    .get(&(
                        p.tenant_partition.clone(),
                        p.project.clone(),
                        format!("{base}#chunk-1"),
                    ))
                    .or_else(|| {
                        node_index.get(&(p.tenant_partition.clone(), p.project.clone(), base))
                    });
                if let Some(parent_node_id) = parent_opt {
                    let target = format_node_endpoint(parent_node_id);
                    let rel = Relation::new(
                        p.node_id.clone(),
                        "part_of",
                        target.clone(),
                        p.node_id.clone(),
                    );
                    let dup = p
                        .relations
                        .iter()
                        .any(|r| r.predicate == "part_of" && r.object == target);
                    if !dup
                        && validate_two_layer_relation(p.entity_kind.as_deref(), &p.node_id, &rel)
                            .is_ok()
                    {
                        p.relations.push(rel);
                        p.dirty_patch
                            .insert("relations".to_string(), serde_json::to_value(&p.relations)?);
                        report.links_part_of_added += 1;
                    }
                }
            }
        }

        // Step 3b: same-scope dated evolutions sharing normalized non-empty `state_key` -> `supersedes`.
        let mut sk_groups: BTreeMap<(Option<String>, Option<String>, String), Vec<usize>> =
            BTreeMap::new();
        for (idx, p) in loaded.iter().enumerate() {
            if p.archived_reason.is_some() {
                continue;
            }
            if let Some(ref sk) = p.state_key {
                let norm = sk.trim().to_lowercase();
                if !norm.is_empty() {
                    sk_groups
                        .entry((p.tenant_partition.clone(), p.project.clone(), norm))
                        .or_default()
                        .push(idx);
                }
            }
        }
        for indices in sk_groups.values_mut() {
            if indices.len() <= 1 {
                continue;
            }
            indices.sort_by(|&a, &b| {
                let pa = &loaded[a];
                let pb = &loaded[b];
                let ta = pa
                    .event_start
                    .as_deref()
                    .or(pa.created_at.as_deref())
                    .unwrap_or("");
                let tb = pb
                    .event_start
                    .as_deref()
                    .or(pb.created_at.as_deref())
                    .unwrap_or("");
                tb.cmp(ta).then_with(|| pa.id.cmp(&pb.id))
            });
            for pair in indices.windows(2) {
                let newer_idx = pair[0];
                let older_node_id = loaded[pair[1]].node_id.clone();
                let newer = &mut loaded[newer_idx];
                if newer.relations.len() >= MAX_RELATIONS_PER_RECORD {
                    continue;
                }
                let target = format_node_endpoint(&older_node_id);
                let dup = newer
                    .relations
                    .iter()
                    .any(|r| r.predicate == "supersedes" && r.object == target);
                if dup {
                    continue;
                }
                let rel = Relation::new(
                    newer.node_id.clone(),
                    "supersedes",
                    target,
                    newer.node_id.clone(),
                );
                if validate_two_layer_relation(newer.entity_kind.as_deref(), &newer.node_id, &rel)
                    .is_ok()
                {
                    newer.relations.push(rel);
                    newer.dirty_patch.insert(
                        "relations".to_string(),
                        serde_json::to_value(&newer.relations)?,
                    );
                    report.links_supersedes_added += 1;
                }
            }
        }

        // Step 3c: vector-similarity peer links (`extends` / `complements`).
        let query_url = format!("{base_url}/collections/{collection}/points/query");
        for p in &mut loaded {
            if p.archived_reason.is_some() {
                continue;
            }
            if let Some((_, chunk_idx)) = parse_chunk_parent(&p.node_id)
                && chunk_idx > 1
            {
                continue;
            }
            if p.relations.len() >= args.max_links_per_node
                || p.relations.len() >= MAX_RELATIONS_PER_RECORD
            {
                continue;
            }
            if p.tenant_partition.is_none() && p.project.is_none() {
                continue;
            }
            let Some(ref dense_vec) = p.dense_vector else {
                continue;
            };

            let mut must = vec![json!({ "key": "state", "match": { "value": "active" } })];
            if let Some(ref tp) = p.tenant_partition {
                must.push(json!({ "key": "tenant_partition", "match": { "value": tp } }));
            }
            if let Some(ref proj) = p.project {
                must.push(json!({ "key": "project", "match": { "value": proj } }));
            }
            let body = json!({
                "query": dense_vec,
                "using": "dense",
                "limit": args.max_links_per_node.saturating_add(8),
                "with_payload": [
                    "node_id", "tenant_partition", "project", "state",
                    "entity_kind", "entity_refs", "tags", "kind", "quarantined"
                ],
                "filter": {
                    "must": must,
                    "must_not": [
                        { "key": "entity_kind", "match": { "any": ["control", "compat", "evidence_chunk", "work_item"] } },
                        { "key": "kind", "match": { "any": [CONTROL_KIND, COMPAT_KIND, COMPAT_KIND_V1] } }
                    ]
                }
            });

            let resp = apply_auth(client.post(&query_url).json(&body), api_key)
                .send()
                .await
                .with_context(|| format!("POST {query_url} failed"))?;
            if !resp.status().is_success() {
                continue;
            }
            let data: Value = match resp.json().await {
                Ok(v) => v,
                Err(_) => continue,
            };
            let hit_points = data["result"]["points"]
                .as_array()
                .or_else(|| data["result"].as_array())
                .cloned()
                .unwrap_or_default();

            let mut candidates = Vec::new();
            for hit in hit_points {
                let hit_id = match hit.get("id") {
                    Some(Value::String(s)) => s.clone(),
                    Some(Value::Number(n)) => n.to_string(),
                    _ => continue,
                };
                if hit_id == p.id || archived_ids.contains(&hit_id) {
                    continue;
                }
                let score = hit.get("score").and_then(Value::as_f64).unwrap_or(0.0) as f32;
                let Some(hp) = hit.get("payload").and_then(Value::as_object) else {
                    continue;
                };
                if is_true_flag(hp.get("quarantined")) {
                    continue;
                }
                let cand_node_id = non_empty_str(hp.get("node_id"))
                    .unwrap_or(&hit_id)
                    .to_string();
                let cand_refs: Vec<String> = hp
                    .get("entity_refs")
                    .and_then(Value::as_array)
                    .map(|a| {
                        a.iter()
                            .filter_map(Value::as_str)
                            .map(str::to_string)
                            .collect()
                    })
                    .unwrap_or_default();
                candidates.push(LinkCandidate {
                    node_id: cand_node_id,
                    score,
                    tenant_partition: non_empty_str(hp.get("tenant_partition")).map(str::to_string),
                    project: non_empty_str(hp.get("project")).map(str::to_string),
                    entity_refs: cand_refs,
                    tags: parse_tags(hp),
                    entity_kind: non_empty_str(hp.get("entity_kind")).map(str::to_string),
                    state: non_empty_str(hp.get("state")).map(str::to_string),
                });
            }

            let budget = args.max_links_per_node.saturating_sub(p.relations.len());
            let new_edges = auto_link_candidates(
                &p.node_id,
                p.entity_kind.as_deref(),
                p.tenant_partition.as_deref(),
                p.project.as_deref(),
                &p.ext.entity_refs,
                &p.tags,
                &candidates,
                &p.relations,
                args.min_link_score,
                budget,
            );
            if !new_edges.is_empty() {
                for edge in new_edges {
                    match edge.predicate.as_str() {
                        "extends" => report.links_extends_added += 1,
                        "complements" => report.links_complements_added += 1,
                        "part_of" => report.links_part_of_added += 1,
                        "supersedes" => report.links_supersedes_added += 1,
                        _ => {}
                    }
                    p.relations.push(edge);
                }
                p.dirty_patch
                    .insert("relations".to_string(), serde_json::to_value(&p.relations)?);
            }
        }
    }

    // ── Phase 4: Native Rust GraphRAG Community Detection & Reports ──────────
    let mut report_upserts: Vec<Value> = Vec::new();
    let skip_community_rebuild =
        want_v2 && loaded.is_empty() && !existing_community_reports.is_empty();
    if args.build_communities && !skip_community_rebuild {
        let graph_inputs: Vec<GraphNodeInput> = loaded
            .iter()
            .filter(|p| p.archived_reason.is_none())
            .map(|p| GraphNodeInput {
                id: p.id.clone(),
                node_id: p.node_id.clone(),
                tenant_partition: p.tenant_partition.clone(),
                project: p.project.clone(),
                title: meta_str(&p.metadata, "heading").or_else(|| meta_str(&p.metadata, "title")),
                content: p.content.clone(),
                okf_type: p.okf_type.clone(),
                entity_refs: p.ext.entity_refs.clone(),
                tags: p.tags.clone(),
                relations: p.relations.clone(),
                dense_vector: p.dense_vector.clone(),
            })
            .collect();

        let comm_result = build_communities(&graph_inputs);
        report.communities_l0 = comm_result.l0_count;
        report.communities_l1 = comm_result.l1_count;

        let assign_by_id: BTreeMap<&str, &aquifer::graphrag::CommunityAssignment> = comm_result
            .assignments
            .iter()
            .map(|a| (a.point_id.as_str(), a))
            .collect();

        for p in &mut loaded {
            if p.archived_reason.is_some() {
                continue;
            }
            if let Some(assign) = assign_by_id.get(p.id.as_str()) {
                let mut changed = false;
                let cid_val = Value::String(assign.community_id.clone());
                if p.payload.get(KEY_COMMUNITY_ID) != Some(&cid_val) {
                    p.dirty_patch
                        .insert(KEY_COMMUNITY_ID.to_string(), cid_val.clone());
                    changed = true;
                }
                let lvl_val = json!(assign.community_level);
                if p.payload.get(KEY_COMMUNITY_LEVEL) != Some(&lvl_val) {
                    p.dirty_patch
                        .insert(KEY_COMMUNITY_LEVEL.to_string(), lvl_val.clone());
                    changed = true;
                }
                if p.metadata.get(KEY_COMMUNITY_ID) != Some(&cid_val)
                    || p.metadata.get(KEY_COMMUNITY_LEVEL)
                        != Some(&Value::String(assign.community_level.to_string()))
                {
                    p.metadata.insert(KEY_COMMUNITY_ID.to_string(), cid_val);
                    p.metadata.insert(
                        KEY_COMMUNITY_LEVEL.to_string(),
                        Value::String(assign.community_level.to_string()),
                    );
                    if let Some(ref macro_id) = assign.macro_community_id {
                        p.metadata.insert(
                            KEY_PARENT_COMMUNITY_ID.to_string(),
                            Value::String(macro_id.clone()),
                        );
                    }
                    p.dirty_patch
                        .insert("metadata".to_string(), Value::Object(p.metadata.clone()));
                    changed = true;
                }
                if changed {
                    report.community_assignments_updated += 1;
                }
            }
        }

        let schema = fetch_vector_schema(client, base_url, api_key, collection).await;
        for cr in comm_result.reports {
            let mut payload = Map::new();
            payload.insert("id".into(), Value::String(cr.report_id.clone()));
            payload.insert("node_id".into(), Value::String(cr.node_id.clone()));
            payload.insert(
                KEY_ENTITY_KIND.into(),
                Value::String(cr.entity_kind.clone()),
            );
            payload.insert(
                OKF_TYPE_METADATA_KEY.into(),
                Value::String(cr.okf_type.clone()),
            );
            payload.insert("state".into(), Value::String(STATE_ACTIVE.into()));
            payload.insert("tier".into(), Value::String("l3-project".into()));
            payload.insert(
                "created_at".into(),
                Value::String(chrono::Utc::now().to_rfc3339()),
            );
            payload.insert("content".into(), Value::String(cr.content.clone()));
            if let Some(ref tp) = cr.tenant_partition {
                payload.insert("tenant_partition".into(), Value::String(tp.clone()));
            }
            if let Some(ref proj) = cr.project {
                payload.insert("project".into(), Value::String(proj.clone()));
            }
            payload.insert(
                KEY_COMMUNITY_ID.into(),
                Value::String(cr.community_id.clone()),
            );
            payload.insert(KEY_COMMUNITY_LEVEL.into(), json!(cr.community_level));
            if let Some(ref pid) = cr.parent_community_id {
                payload.insert(KEY_PARENT_COMMUNITY_ID.into(), Value::String(pid.clone()));
            }
            if !cr.child_community_ids.is_empty() {
                payload.insert(
                    KEY_CHILD_COMMUNITY_IDS.into(),
                    json!(cr.child_community_ids),
                );
            }
            payload.insert(KEY_MEMBER_COUNT.into(), json!(cr.member_count));
            payload.insert(KEY_TOP_ENTITIES.into(), json!(cr.top_entities));
            payload.insert(KEY_MEMBER_NODE_IDS.into(), json!(cr.member_node_ids));
            payload.insert("tags".into(), json!(cr.top_entities));

            let mut md = Map::new();
            md.insert("heading".into(), Value::String(cr.title.clone()));
            md.insert(
                KEY_ENTITY_KIND.into(),
                Value::String(cr.entity_kind.clone()),
            );
            md.insert(
                OKF_TYPE_METADATA_KEY.into(),
                Value::String(cr.okf_type.clone()),
            );
            md.insert(
                KEY_COMMUNITY_ID.into(),
                Value::String(cr.community_id.clone()),
            );
            md.insert(
                KEY_COMMUNITY_LEVEL.into(),
                Value::String(cr.community_level.to_string()),
            );
            md.insert(
                KEY_TOP_ENTITIES.into(),
                Value::String(serde_json::to_string(&cr.top_entities).unwrap_or_default()),
            );
            md.insert(COMPILED_MARKER_KEY.into(), Value::String("1".into()));
            if want_v2 {
                md.insert(COMPILED_V2_MARKER_KEY.into(), Value::String("1".into()));
            }
            payload.insert("metadata".into(), Value::Object(md));

            // Idempotency check against existing CommunityReport payload.
            if let Some(existing) = existing_community_reports.get(&cr.report_id)
                && existing.get("content") == payload.get("content")
                && existing.get(KEY_COMMUNITY_ID) == payload.get(KEY_COMMUNITY_ID)
                && existing.get(KEY_MEMBER_COUNT) == payload.get(KEY_MEMBER_COUNT)
                && existing.get(KEY_TOP_ENTITIES) == payload.get(KEY_TOP_ENTITIES)
                && existing.get(KEY_MEMBER_NODE_IDS) == payload.get(KEY_MEMBER_NODE_IDS)
            {
                continue;
            }

            let Some(dense) = cr.dense_vector else {
                continue;
            };
            let vector_json = if schema.named_dense {
                let mut vmap = Map::new();
                vmap.insert(VECTOR_DENSE.into(), json!(dense));
                if schema.has_lexical_sparse {
                    let sparse = sparse_encode_lexical(&cr.content);
                    if !sparse.is_empty() {
                        let indices: Vec<u32> = sparse.iter().map(|(i, _)| *i).collect();
                        let values: Vec<f32> = sparse.iter().map(|(_, v)| *v).collect();
                        vmap.insert(
                            VECTOR_LEXICAL.into(),
                            json!({ "indices": indices, "values": values }),
                        );
                    }
                }
                Value::Object(vmap)
            } else {
                json!(dense)
            };

            report_upserts.push(json!({
                "id": cr.report_id,
                "vector": vector_json,
                "payload": payload,
            }));
        }
        report.community_reports_upserted = report_upserts.len();
    }

    // ── Apply or report payload patches (batched via /points/batch) ─────────
    let dirty: Vec<&LoadedPoint> = loaded
        .iter()
        .filter(|p| !p.dirty_patch.is_empty())
        .collect();
    report.pending_updates = dirty.len() + report_upserts.len();
    if apply && !dirty.is_empty() {
        let batch_url = format!("{base_url}/collections/{collection}/points/batch?wait=true");
        let chunk_size = args.batch_size.clamp(1, 256);
        for chunk in dirty.chunks(chunk_size) {
            let ops: Vec<Value> = chunk
                .iter()
                .map(|p| {
                    json!({
                        "set_payload": {
                            "points": [p.raw_id],
                            "payload": p.dirty_patch,
                        }
                    })
                })
                .collect();
            let body = json!({ "operations": ops });
            let resp = apply_auth(client.post(&batch_url).json(&body), api_key)
                .send()
                .await
                .with_context(|| format!("POST {batch_url} failed"))?;
            let status = resp.status();
            let data: Value = resp
                .json()
                .await
                .with_context(|| format!("parse batch payload update response for {collection}"))?;
            if !status.is_success() {
                bail!("Qdrant batch payload update for {collection} failed ({status}): {data}");
            }
            report.applied_updates += chunk.len();
        }
    }
    if apply && !report_upserts.is_empty() {
        let upsert_url = format!("{base_url}/collections/{collection}/points?wait=true");
        let chunk_size = args.batch_size.clamp(1, 128);
        for chunk in report_upserts.chunks(chunk_size) {
            let body = json!({ "points": chunk });
            let resp = apply_auth(client.put(&upsert_url).json(&body), api_key)
                .send()
                .await
                .with_context(|| format!("PUT {upsert_url} failed"))?;
            let status = resp.status();
            let data: Value = resp.json().await.with_context(|| {
                format!("parse community report upsert response for {collection}")
            })?;
            if !status.is_success() {
                bail!("Qdrant community report upsert for {collection} failed ({status}): {data}");
            }
            report.applied_updates += chunk.len();
        }
    }

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[derive(Clone, Default)]
    struct MockQdrant {
        points: Arc<Mutex<Vec<Value>>>,
    }

    impl MockQdrant {
        async fn spawn(initial: Vec<Value>) -> (String, Self) {
            let state = Self {
                points: Arc::new(Mutex::new(initial)),
            };
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let server_state = state.clone();
            tokio::spawn(async move {
                loop {
                    let Ok((mut socket, _)) = listener.accept().await else {
                        break;
                    };
                    let st = server_state.clone();
                    tokio::spawn(async move {
                        let mut buf = Vec::new();
                        let mut tmp = [0u8; 4096];
                        let header_end;
                        loop {
                            let n = socket.read(&mut tmp).await.unwrap_or(0);
                            if n == 0 {
                                return;
                            }
                            buf.extend_from_slice(&tmp[..n]);
                            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                                header_end = pos + 4;
                                break;
                            }
                        }
                        let headers = String::from_utf8_lossy(&buf[..header_end]).to_string();
                        let first_line = headers.lines().next().unwrap_or("");
                        let method = first_line.split_whitespace().next().unwrap_or("");
                        let path = first_line.split_whitespace().nth(1).unwrap_or("");
                        let content_len: usize = headers
                            .lines()
                            .find_map(|l| {
                                let (k, v) = l.split_once(':')?;
                                k.eq_ignore_ascii_case("content-length")
                                    .then(|| v.trim().parse::<usize>().ok())
                                    .flatten()
                            })
                            .unwrap_or(0);
                        while buf.len() < header_end + content_len {
                            let n = socket.read(&mut tmp).await.unwrap_or(0);
                            if n == 0 {
                                break;
                            }
                            buf.extend_from_slice(&tmp[..n]);
                        }
                        let body_bytes =
                            &buf[header_end..header_end + content_len.min(buf.len() - header_end)];
                        let req_json: Value =
                            serde_json::from_slice(body_bytes).unwrap_or(Value::Null);

                        let resp_body = if method == "GET" && path.starts_with("/collections/") {
                            json!({
                                "result": {
                                    "config": {
                                        "params": {
                                            "vectors": { "dense": { "size": 3, "distance": "Cosine" } },
                                            "sparse_vectors": { "lexical_v1": { "modifier": "idf" } }
                                        }
                                    }
                                }
                            })
                        } else if method == "PUT" && path.contains("/points") {
                            let upserts =
                                req_json["points"].as_array().cloned().unwrap_or_default();
                            let mut pts = st.points.lock().unwrap();
                            for u in upserts {
                                if let Some(pos) = pts.iter().position(|p| p["id"] == u["id"]) {
                                    pts[pos] = u;
                                } else {
                                    pts.push(u);
                                }
                            }
                            json!({ "result": { "status": "completed" } })
                        } else if path.contains("/points/scroll") {
                            let pts = st.points.lock().unwrap().clone();
                            json!({ "result": { "points": pts, "next_page_offset": null } })
                        } else if path.contains("/points/batch") {
                            let ops = req_json["operations"]
                                .as_array()
                                .cloned()
                                .unwrap_or_default();
                            let mut pts = st.points.lock().unwrap();
                            for op in ops {
                                if let Some(sp) = op.get("set_payload") {
                                    let ids = sp["points"].as_array().cloned().unwrap_or_default();
                                    let patch =
                                        sp["payload"].as_object().cloned().unwrap_or_default();
                                    for pt in pts.iter_mut() {
                                        if ids.iter().any(|i| i == &pt["id"])
                                            && let Some(pl) = pt["payload"].as_object_mut()
                                        {
                                            for (k, v) in &patch {
                                                pl.insert(k.clone(), v.clone());
                                            }
                                        }
                                    }
                                }
                            }
                            json!({ "result": [] })
                        } else if path.contains("/points/payload") {
                            let ids = req_json["points"].as_array().cloned().unwrap_or_default();
                            let patch =
                                req_json["payload"].as_object().cloned().unwrap_or_default();
                            let mut pts = st.points.lock().unwrap();
                            for pt in pts.iter_mut() {
                                if ids.iter().any(|i| i == &pt["id"])
                                    && let Some(pl) = pt["payload"].as_object_mut()
                                {
                                    for (k, v) in &patch {
                                        pl.insert(k.clone(), v.clone());
                                    }
                                }
                            }
                            json!({ "result": { "status": "completed" } })
                        } else if path.contains("/points/query") {
                            let qvec: Vec<f32> = req_json["query"]
                                .as_array()
                                .map(|a| {
                                    a.iter()
                                        .filter_map(|v| v.as_f64().map(|f| f as f32))
                                        .collect()
                                })
                                .unwrap_or_default();
                            let must = req_json["filter"]["must"]
                                .as_array()
                                .cloned()
                                .unwrap_or_default();
                            let pts = st.points.lock().unwrap();
                            let mut scored = Vec::new();
                            for pt in pts.iter() {
                                let pl = pt["payload"].as_object().unwrap();
                                // Honor filter must clauses
                                let mut ok = true;
                                for cond in &must {
                                    let k = cond["key"].as_str().unwrap_or("");
                                    let v = &cond["match"]["value"];
                                    if pl.get(k) != Some(v) {
                                        ok = false;
                                        break;
                                    }
                                }
                                if !ok {
                                    continue;
                                }
                                let pvec: Vec<f32> = pt["vector"]["dense"]
                                    .as_array()
                                    .map(|a| {
                                        a.iter()
                                            .filter_map(|v| v.as_f64().map(|f| f as f32))
                                            .collect()
                                    })
                                    .unwrap_or_default();
                                if pvec.len() != qvec.len() || pvec.is_empty() {
                                    continue;
                                }
                                let dot: f32 = qvec.iter().zip(&pvec).map(|(a, b)| a * b).sum();
                                let na: f32 = qvec.iter().map(|a| a * a).sum::<f32>().sqrt();
                                let nb: f32 = pvec.iter().map(|b| b * b).sum::<f32>().sqrt();
                                let score = if na > 0.0 && nb > 0.0 {
                                    dot / (na * nb)
                                } else {
                                    0.0
                                };
                                scored.push(json!({
                                    "id": pt["id"],
                                    "score": score,
                                    "payload": pt["payload"],
                                }));
                            }
                            scored.sort_by(|a, b| {
                                b["score"]
                                    .as_f64()
                                    .unwrap_or(0.0)
                                    .partial_cmp(&a["score"].as_f64().unwrap_or(0.0))
                                    .unwrap_or(std::cmp::Ordering::Equal)
                            });
                            json!({ "result": { "points": scored } })
                        } else {
                            json!({ "result": {} })
                        };

                        let body_str = resp_body.to_string();
                        let http = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body_str.len(),
                            body_str
                        );
                        let _ = socket.write_all(http.as_bytes()).await;
                    });
                }
            });
            let (format_url, state) = (format!("http://{addr}"), state);
            (format_url, state)
        }
    }

    fn test_uuid(label: &str) -> String {
        let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
        let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
        for &b in label.as_bytes() {
            h1 ^= b as u64;
            h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
            h2 = h2.wrapping_mul(0x0000_0100_0000_01b3);
            h2 ^= b as u64;
        }
        format!(
            "{:08x}-{:04x}-4{:03x}-8{:03x}-{:012x}",
            (h1 >> 32) as u32,
            ((h1 >> 16) & 0xffff) as u16,
            (h1 & 0x0fff) as u16,
            ((h2 >> 48) & 0x0fff) as u16,
            h2 & 0x0000_ffff_ffff_ffff,
        )
    }

    #[tokio::test]
    async fn compile_corpus_preserves_numeric_point_ids_and_rejects_null_payload() {
        // Numeric u64 ID must stay a JSON integer (not string) in /points/batch.
        let numeric_id = 42u64;
        let initial = vec![json!({
            "id": numeric_id,
            "vector": { "dense": [1.0, 0.0, 0.0] },
            "payload": {
                "node_id": "node:num-junk",
                "entity_kind": "memory",
                "tenant_partition": "alice:personal",
                "project": "ops",
                "state": "active",
                "content": "---"
            }
        })];
        let (url, mock) = MockQdrant::spawn(initial).await;
        let client = Client::new();
        let mut checkpoint = CheckpointState::default();
        let args = Args {
            qdrant_url: url.clone(),
            api_key_env: None,
            collections: vec!["ops".into()],
            dry_run: false,
            apply: true,
            checkpoint_file: None,
            json: false,
            batch_size: 256,
            min_link_score: 0.80,
            max_links_per_node: 3,
            skip_linking: true,
            consolidate: false,
            near_dup_threshold: NEAR_DUP_COSINE_THRESHOLD,
            build_communities: false,
        };
        let rep = compile_collection(&client, &url, None, "ops", &args, true, &mut checkpoint)
            .await
            .unwrap();
        assert_eq!(rep.applied_updates, 1);
        let pts = mock.points.lock().unwrap().clone();
        let pt = pts.iter().find(|p| p["id"] == json!(numeric_id)).unwrap();
        assert!(pt["id"].is_u64(), "numeric ID type must be preserved");
        assert_eq!(pt["payload"]["state"], "archived");

        // Null payload must fail before any patch is applied.
        let null_initial = vec![json!({
            "id": test_uuid("real-point"),
            "vector": { "dense": [1.0, 0.0, 0.0] },
            "payload": null
        })];
        let (null_url, _) = MockQdrant::spawn(null_initial).await;
        let null_err = compile_collection(
            &client,
            &null_url,
            None,
            "ops",
            &args,
            true,
            &mut checkpoint,
        )
        .await
        .unwrap_err();
        assert!(
            null_err.to_string().contains("missing object payload"),
            "{null_err}"
        );
    }

    #[tokio::test]
    async fn compile_corpus_archives_junk_preserves_short_facts_links_and_is_idempotent() {
        let initial = vec![
            // Junk process dump -> archived
            json!({
                "id": test_uuid("junk-ps"),
                "vector": { "dense": [0.0, 1.0, 0.0] },
                "payload": {
                    "node_id": "node:junk-ps",
                    "entity_kind": "memory",
                    "tenant_partition": "alice:personal",
                    "project": "bots",
                    "state": "active",
                    "content": "PID PPID USER %CPU %MEM CMD\n1 0 root 0.0 0.1 /sbin/init"
                }
            }),
            // Short genuine Russian fact -> preserved active!
            json!({
                "id": test_uuid("bot-fact-1"),
                "vector": { "dense": [1.0, 0.0, 0.0] },
                "payload": {
                    "node_id": "node:bot-fact-1",
                    "entity_kind": "memory",
                    "tenant_partition": "alice:personal",
                    "project": "bots",
                    "state": "active",
                    "access_count": 3,
                    "created_at": "2026-01-01T00:00:00Z",
                    "content": "У Люды есть собака."
                }
            }),
            // Exact duplicate of bot-fact-1 (older, 0 access) -> archived
            json!({
                "id": test_uuid("bot-fact-dup"),
                "vector": { "dense": [1.0, 0.0, 0.0] },
                "payload": {
                    "node_id": "node:bot-fact-dup",
                    "entity_kind": "memory",
                    "tenant_partition": "alice:personal",
                    "project": "bots",
                    "state": "active",
                    "created_at": "2025-01-01T00:00:00Z",
                    "content": "  у люды   есть собака. "
                }
            }),
            // Chunk 1 & Chunk 2 -> chunk-2 gets part_of -> chunk-1
            json!({
                "id": test_uuid("c1"),
                "vector": { "dense": [0.9, 0.1, 0.0] },
                "payload": {
                    "node_id": "doc:guide#chunk-1",
                    "entity_kind": "memory",
                    "tenant_partition": "alice:personal",
                    "project": "bots",
                    "state": "active",
                    "content": "# Qdrant Guide\nWe decided on 2026-02-10 to keep `Qdrant` backups."
                }
            }),
            json!({
                "id": test_uuid("c2"),
                "vector": { "dense": [0.89, 0.11, 0.0] },
                "payload": {
                    "node_id": "doc:guide#chunk-2",
                    "entity_kind": "memory",
                    "tenant_partition": "alice:personal",
                    "project": "bots",
                    "state": "active",
                    "content": "Snapshot verification runs nightly against `Qdrant`."
                }
            }),
            // Peer in DIFFERENT tenant -> must NEVER be linked!
            json!({
                "id": test_uuid("other-tenant"),
                "vector": { "dense": [1.0, 0.0, 0.0] },
                "payload": {
                    "node_id": "node:other-tenant",
                    "entity_kind": "memory",
                    "tenant_partition": "bob:personal",
                    "project": "bots",
                    "state": "active",
                    "content": "У Люды есть собака."
                }
            }),
            // Same state_key dated evolution -> newer supersedes older
            json!({
                "id": test_uuid("sk-old"),
                "vector": { "dense": [0.0, 0.0, 1.0] },
                "payload": {
                    "node_id": "node:sk-old",
                    "entity_kind": "memory",
                    "tenant_partition": "alice:personal",
                    "project": "ops",
                    "state": "active",
                    "state_key": "deploy.region",
                    "created_at": "2025-01-01T00:00:00Z",
                    "content": "Deploy region is eu-west-1."
                }
            }),
            json!({
                "id": test_uuid("sk-new"),
                "vector": { "dense": [0.0, 0.0, 1.0] },
                "payload": {
                    "node_id": "node:sk-new",
                    "entity_kind": "memory",
                    "tenant_partition": "alice:personal",
                    "project": "ops",
                    "state": "active",
                    "state_key": "deploy.region",
                    "created_at": "2026-01-01T00:00:00Z",
                    "content": "Deploy region is eu-central-1."
                }
            }),
            // Malformed v2_ext -> untouched & reported
            json!({
                "id": test_uuid("bad-ext"),
                "vector": { "dense": [0.5, 0.5, 0.0] },
                "payload": {
                    "node_id": "node:bad-ext",
                    "entity_kind": "memory",
                    "tenant_partition": "alice:personal",
                    "project": "bots",
                    "state": "active",
                    "content": "Valid text with broken v2 ext.",
                    "metadata": { "artesian.v2.ext": "{broken" }
                }
            }),
        ];

        let (url, mock) = MockQdrant::spawn(initial).await;
        let client = Client::new();
        let mut checkpoint = CheckpointState::default();
        let args = Args {
            qdrant_url: url.clone(),
            api_key_env: None,
            collections: vec!["personal".into()],
            dry_run: false,
            apply: true,
            checkpoint_file: None,
            json: false,
            batch_size: 256,
            min_link_score: 0.80,
            max_links_per_node: 3,
            skip_linking: false,
            consolidate: false,
            near_dup_threshold: NEAR_DUP_COSINE_THRESHOLD,
            build_communities: false,
        };

        let report = compile_collection(
            &client,
            &url,
            None,
            "personal",
            &args,
            true,
            &mut checkpoint,
        )
        .await
        .unwrap();
        assert_eq!(report.junk_archived, 1);
        assert_eq!(report.exact_dups_archived, 1);
        assert_eq!(report.skipped_invalid_v2_ext.len(), 1);
        assert_eq!(report.links_part_of_added, 1);
        assert_eq!(report.links_supersedes_added, 1);
        assert!(report.links_extends_added >= 1);

        let pts = mock.points.lock().unwrap().clone();
        let find = |id: &str| {
            let uuid = test_uuid(id);
            pts.iter().find(|p| p["id"] == uuid).unwrap().clone()
        };

        // Junk archived & bot fact preserved active.
        assert_eq!(find("junk-ps")["payload"]["state"], "archived");
        assert_eq!(
            find("junk-ps")["payload"]["lifecycle_state"],
            "cold_archive"
        );
        assert_eq!(find("bot-fact-1")["payload"]["state"], "active");
        assert_eq!(find("bot-fact-dup")["payload"]["state"], "archived");
        assert_eq!(find("other-tenant")["payload"]["state"], "active");

        // Chunk 2 linked part_of -> chunk 1.
        let c2_rels = find("c2")["payload"]["relations"]
            .as_array()
            .unwrap()
            .clone();
        assert!(
            c2_rels
                .iter()
                .any(|r| r["predicate"] == "part_of" && r["object"] == "node:doc:guide#chunk-1")
        );

        // c1 enriched with OKF type, event_start, trust_tier, title.
        let c1_pl = &find("c1")["payload"];
        assert_eq!(c1_pl["okf_type"], "Decision");
        assert_eq!(c1_pl["event_start"], "2026-02-10T00:00:00Z");
        assert_eq!(c1_pl["trust_tier"], "unverified");
        assert_eq!(c1_pl["metadata"]["heading"], "Qdrant Guide");

        // Zero cross-tenant links and zero double `node:node:` prefixes anywhere.
        for pt in &pts {
            if let Some(rels) = pt["payload"]["relations"].as_array() {
                for r in rels {
                    let obj = r["object"].as_str().unwrap_or("");
                    assert!(
                        !obj.starts_with("node:node:"),
                        "double node: prefix in {obj}"
                    );
                    if pt["payload"]["tenant_partition"] == "alice:personal" {
                        assert_ne!(obj, "node:other-tenant");
                    }
                }
            }
        }

        // sk-new supersedes sk-old without double prefix (`node:sk-old`, never `node:node:sk-old`).
        let sk_new_rels = find("sk-new")["payload"]["relations"]
            .as_array()
            .unwrap()
            .clone();
        assert!(
            sk_new_rels
                .iter()
                .any(|r| r["predicate"] == "supersedes" && r["object"] == "node:sk-old")
        );

        // Malformed v2_ext untouched.
        assert_eq!(
            find("bad-ext")["payload"]["metadata"]["artesian.v2.ext"],
            "{broken"
        );

        // Repeat dry-run MUST report 0 pending updates (100% idempotent)!
        let dry_report = compile_collection(
            &client,
            &url,
            None,
            "personal",
            &args,
            false,
            &mut checkpoint,
        )
        .await
        .unwrap();
        assert_eq!(
            dry_report.pending_updates, 0,
            "repeat dry-run must report 0 diffs"
        );
    }

    #[tokio::test]
    async fn compile_corpus_mirrors_existing_metadata_okf_type_to_top_level() {
        let initial = vec![
            json!({
                "id": test_uuid("meta-only"),
                "vector": { "dense": [1.0, 0.0, 0.0] },
                "payload": {
                    "node_id": "node:aaa111",
                    "entity_kind": "memory",
                    "tenant_partition": "alice:personal",
                    "project": "ops",
                    "state": "active",
                    "content": "Existing metadata okf_type record with enough detail.",
                    "metadata": {
                        "okf_type": "memory",
                        "trust_tier": "verified",
                        "lifecycle_state": "warm_state",
                        "event_start": "2026-04-01T00:00:00Z"
                    }
                }
            }),
            json!({
                "id": test_uuid("peer-node"),
                "vector": { "dense": [1.0, 0.0, 0.0] },
                "payload": {
                    "node_id": "node:bbb222",
                    "entity_kind": "memory",
                    "tenant_partition": "alice:personal",
                    "project": "ops",
                    "state": "active",
                    "content": "Companion peer record in identical scope and topic."
                }
            }),
        ];
        let (url, mock) = MockQdrant::spawn(initial).await;
        let client = Client::new();
        let mut checkpoint = CheckpointState::default();
        let args = Args {
            qdrant_url: url.clone(),
            api_key_env: None,
            collections: vec!["homelab".into()],
            dry_run: false,
            apply: true,
            checkpoint_file: None,
            json: false,
            batch_size: 256,
            min_link_score: 0.80,
            max_links_per_node: 3,
            skip_linking: false,
            consolidate: false,
            near_dup_threshold: NEAR_DUP_COSINE_THRESHOLD,
            build_communities: false,
        };
        let report =
            compile_collection(&client, &url, None, "homelab", &args, true, &mut checkpoint)
                .await
                .unwrap();
        assert_eq!(report.applied_updates, 2);
        let pts = mock.points.lock().unwrap().clone();
        let p0 = pts
            .iter()
            .find(|p| p["id"] == test_uuid("meta-only"))
            .unwrap();
        assert_eq!(p0["payload"]["okf_type"], "Reference");
        assert_eq!(p0["payload"]["trust_tier"], "verified");
        assert_eq!(p0["payload"]["lifecycle_state"], "warm_state");
        assert_eq!(p0["payload"]["event_start"], "2026-04-01T00:00:00Z");
        let rels = p0["payload"]["relations"].as_array().unwrap();
        assert!(rels.iter().any(|r| r["object"] == "node:bbb222"));
        assert!(
            rels.iter()
                .all(|r| !r["object"].as_str().unwrap_or("").starts_with("node:node:"))
        );

        let dry = compile_collection(
            &client,
            &url,
            None,
            "homelab",
            &args,
            false,
            &mut checkpoint,
        )
        .await
        .unwrap();
        assert_eq!(dry.pending_updates, 0);
    }

    #[tokio::test]
    async fn compile_corpus_consolidates_chunks_near_dups_remaps_edges_and_builds_communities() {
        let initial = vec![
            // Dirty title + generic okf_type: "memory" + multi-chunk doc
            json!({
                "id": test_uuid("ch1"),
                "vector": { "dense": [0.9, 0.1, 0.0] },
                "payload": {
                    "node_id": "doc:alpha#chunk-1",
                    "entity_kind": "memory",
                    "okf_type": "memory",
                    "tenant_partition": "alice:personal",
                    "project": "homelab",
                    "state": "active",
                    "tags": ["qdrant"],
                    "content": "We decided to keep Qdrant backups on T7 SSD.",
                    "metadata": { "heading": "[2026-12-12] Summary: ---" }
                }
            }),
            json!({
                "id": test_uuid("ch2"),
                "vector": { "dense": [0.89, 0.11, 0.0] },
                "payload": {
                    "node_id": "doc:alpha#chunk-2",
                    "entity_kind": "memory",
                    "okf_type": "memory",
                    "tenant_partition": "alice:personal",
                    "project": "homelab",
                    "state": "active",
                    "tags": ["backup"],
                    "content": "Nightly verification runs at 03:00 UTC.",
                    "relations": [{
                        "subject": "doc:alpha#chunk-2",
                        "predicate": "extends",
                        "object": "node:other-doc",
                        "source_node_id": "doc:alpha#chunk-2"
                    }]
                }
            }),
            // Point linking TO absorbed chunk-2 -> must be remapped to chunk-1!
            json!({
                "id": test_uuid("other-doc"),
                "vector": { "dense": [0.5, 0.5, 0.7] },
                "payload": {
                    "node_id": "other-doc",
                    "entity_kind": "memory",
                    "okf_type": "Decision",
                    "tenant_partition": "alice:personal",
                    "project": "homelab",
                    "state": "active",
                    "content": "Retention policy keeps 14 daily snapshots.",
                    "relations": [{
                        "subject": "other-doc",
                        "predicate": "complements",
                        "object": "node:doc:alpha#chunk-2",
                        "source_node_id": "other-doc"
                    }]
                }
            }),
            // Near-duplicate pair in same scope & okf_type (cosine >= 0.99)
            json!({
                "id": test_uuid("nd1"),
                "vector": { "dense": [0.0, 1.0, 0.0] },
                "payload": {
                    "node_id": "node:nd1",
                    "entity_kind": "memory",
                    "okf_type": "Invariant",
                    "tenant_partition": "alice:personal",
                    "project": "homelab",
                    "state": "active",
                    "access_count": 5,
                    "content": "Never print raw API keys in logs."
                }
            }),
            json!({
                "id": test_uuid("nd2"),
                "vector": { "dense": [0.01, 0.9999, 0.0] },
                "payload": {
                    "node_id": "node:nd2",
                    "entity_kind": "memory",
                    "okf_type": "Invariant",
                    "tenant_partition": "alice:personal",
                    "project": "homelab",
                    "state": "active",
                    "access_count": 0,
                    "content": "Never print raw API keys in logs.\nAlways use Keychain references."
                }
            }),
            // Same vector in DIFFERENT tenant -> MUST NEVER merge!
            json!({
                "id": test_uuid("bob-nd"),
                "vector": { "dense": [0.0, 1.0, 0.0] },
                "payload": {
                    "node_id": "node:bob-nd",
                    "entity_kind": "memory",
                    "okf_type": "Invariant",
                    "tenant_partition": "bob:personal",
                    "project": "homelab",
                    "state": "active",
                    "content": "Never print raw API keys in logs."
                }
            }),
            // New hygiene noise -> archived
            json!({
                "id": test_uuid("noise-prompt"),
                "vector": { "dense": [0.0, 0.0, 1.0] },
                "payload": {
                    "node_id": "node:noise-prompt",
                    "entity_kind": "memory",
                    "tenant_partition": "alice:personal",
                    "project": "homelab",
                    "state": "active",
                    "content": "Unmatched prompt history row: /status"
                }
            }),
            // Protected immutable record -> never touched!
            json!({
                "id": test_uuid("imm"),
                "vector": { "dense": [0.0, 1.0, 0.0] },
                "payload": {
                    "node_id": "node:imm",
                    "entity_kind": "memory",
                    "okf_type": "Invariant",
                    "immutable": true,
                    "tenant_partition": "alice:personal",
                    "project": "homelab",
                    "state": "active",
                    "content": "Unmatched prompt history row: /status"
                }
            }),
        ];

        let (url, mock) = MockQdrant::spawn(initial).await;
        let client = Client::new();
        let mut checkpoint = CheckpointState::default();
        let args = Args {
            qdrant_url: url.clone(),
            api_key_env: None,
            collections: vec!["homelab".into()],
            dry_run: false,
            apply: true,
            checkpoint_file: None,
            json: false,
            batch_size: 256,
            min_link_score: 0.80,
            max_links_per_node: 3,
            skip_linking: true,
            consolidate: true,
            near_dup_threshold: 0.92,
            build_communities: true,
        };

        let rep = compile_collection(&client, &url, None, "homelab", &args, true, &mut checkpoint)
            .await
            .unwrap();
        assert_eq!(rep.junk_archived, 1);
        assert_eq!(rep.chunks_consolidated, 1);
        assert_eq!(rep.near_dups_consolidated, 1);
        assert!(rep.relations_remapped >= 2);
        assert!(rep.okf_memory_reclassified >= 1);
        assert!(rep.dirty_titles_cleaned >= 1);
        assert!(rep.communities_l0 >= 1);
        assert!(rep.community_reports_upserted >= 1);

        let pts = mock.points.lock().unwrap().clone();
        let get = |id: &str| {
            let uuid = test_uuid(id);
            pts.iter().find(|p| p["id"] == uuid).unwrap().clone()
        };

        // Multi-chunk merged losslessly & absorbed archived with consolidated_into.
        assert_eq!(get("ch1")["payload"]["state"], "active");
        assert!(
            get("ch1")["payload"]["content"]
                .as_str()
                .unwrap()
                .contains("Nightly verification")
        );
        assert_eq!(get("ch1")["payload"]["okf_type"], "Decision");
        assert_eq!(get("ch2")["payload"]["state"], "archived");
        assert_eq!(
            get("ch2")["payload"][CONSOLIDATED_INTO_KEY],
            "doc:alpha#chunk-1"
        );

        // Incoming relation remapped off chunk-2 onto chunk-1.
        let other_rels = get("other-doc")["payload"]["relations"]
            .as_array()
            .unwrap()
            .clone();
        assert!(
            other_rels
                .iter()
                .any(|r| r["object"] == "node:doc:alpha#chunk-1")
        );
        assert!(
            !other_rels
                .iter()
                .any(|r| r["object"] == "node:doc:alpha#chunk-2")
        );

        // Near-dup merged same-scope, bob tenant untouched, immutable untouched.
        assert_eq!(get("nd1")["payload"]["state"], "active");
        assert!(
            get("nd1")["payload"]["content"]
                .as_str()
                .unwrap()
                .contains("Keychain references")
        );
        assert_eq!(get("nd2")["payload"]["state"], "archived");
        assert_eq!(get("nd2")["payload"][CONSOLIDATED_INTO_KEY], "node:nd1");
        assert_eq!(get("bob-nd")["payload"]["state"], "active");
        assert_eq!(get("imm")["payload"]["state"], "active");
        assert_eq!(get("noise-prompt")["payload"]["state"], "archived");

        // CommunityReport point upserted with named dense + lexical_v1 vectors.
        let report_pts: Vec<_> = pts
            .iter()
            .filter(|p| p["payload"]["entity_kind"] == COMMUNITY_REPORT_ENTITY_KIND)
            .collect();
        assert!(!report_pts.is_empty());
        assert_eq!(
            report_pts[0]["payload"]["okf_type"],
            aquifer::constants::COMMUNITY_REPORT_OKF_TYPE
        );
        assert_eq!(report_pts[0]["payload"]["tier"], "l3-project");
        assert!(
            report_pts[0]["payload"]["created_at"]
                .as_str()
                .is_some_and(|s| !s.is_empty())
        );
        assert!(report_pts[0]["vector"]["dense"].is_array());
        assert!(report_pts[0]["vector"]["lexical_v1"]["indices"].is_array());

        // Repeat --dry-run MUST report 0 pending updates!
        let dry = compile_collection(
            &client,
            &url,
            None,
            "homelab",
            &args,
            false,
            &mut checkpoint,
        )
        .await
        .unwrap();
        assert_eq!(
            dry.pending_updates, 0,
            "repeat dry-run must report 0 pending updates"
        );
    }

    #[tokio::test]
    async fn compile_corpus_reprocesses_v1_compiled_active_cold_archive_points() {
        let initial = vec![
            json!({
                "id": test_uuid("v1-active-cold"),
                "vector": { "dense": [0.9, 0.1, 0.0] },
                "payload": {
                    "node_id": "doc:legacy#chunk-1",
                    "entity_kind": "memory",
                    "okf_type": "memory",
                    "tenant_partition": "alice:personal",
                    "project": "ops",
                    "state": "active",
                    "lifecycle_state": "cold_archive",
                    "metadata": {
                        "artesian.compiled_v1": "1",
                        "heading": "Legacy Chunk",
                        "okf_type": "memory",
                        "lifecycle_state": "cold_archive"
                    },
                    "content": "Decision: keep backup verification enabled for Qdrant snapshots."
                }
            }),
            json!({
                "id": test_uuid("v1-active-cold-2"),
                "vector": { "dense": [0.9, 0.1, 0.0] },
                "payload": {
                    "node_id": "doc:legacy#chunk-2",
                    "entity_kind": "memory",
                    "okf_type": "memory",
                    "tenant_partition": "alice:personal",
                    "project": "ops",
                    "state": "active",
                    "lifecycle_state": "cold_archive",
                    "metadata": {
                        "artesian.compiled_v1": "1",
                        "heading": "Legacy Chunk 2",
                        "okf_type": "memory",
                        "lifecycle_state": "cold_archive"
                    },
                    "content": "Always check SHA-256 checksums after snapshot export."
                }
            }),
            json!({
                "id": test_uuid("v1-active-peer"),
                "vector": { "dense": [0.85, 0.15, 0.0] },
                "payload": {
                    "node_id": "doc:peer-qdrant",
                    "entity_kind": "memory",
                    "okf_type": "Reference",
                    "tenant_partition": "alice:personal",
                    "project": "ops",
                    "state": "active",
                    "lifecycle_state": "cold_archive",
                    "metadata": {
                        "artesian.compiled_v1": "1",
                        "heading": "Qdrant Snapshot Storage",
                        "okf_type": "Reference",
                        "lifecycle_state": "cold_archive"
                    },
                    "content": "Store verified Qdrant snapshot archives on /Volumes/t7_ssd with SHA-256 manifests."
                }
            }),
        ];

        let (url, mock) = MockQdrant::spawn(initial).await;
        let client = Client::new();
        let mut checkpoint = CheckpointState::default();
        let args = Args {
            qdrant_url: url.clone(),
            api_key_env: None,
            collections: vec!["homelab".into()],
            dry_run: false,
            apply: true,
            checkpoint_file: None,
            json: false,
            batch_size: 256,
            min_link_score: 0.80,
            max_links_per_node: 3,
            skip_linking: false,
            consolidate: true,
            near_dup_threshold: 0.92,
            build_communities: true,
        };

        let rep = compile_collection(&client, &url, None, "homelab", &args, true, &mut checkpoint)
            .await
            .unwrap();
        assert_eq!(
            rep.skipped_inactive, 0,
            "state=active + cold_archive must not be skipped"
        );
        assert_eq!(rep.chunks_consolidated, 1);
        assert!(rep.okf_memory_reclassified >= 1);
        assert!(rep.communities_l0 >= 1);
        assert!(rep.community_reports_upserted >= 1);

        let pts = mock.points.lock().unwrap().clone();
        let c1 = pts
            .iter()
            .find(|p| p["id"] == test_uuid("v1-active-cold"))
            .unwrap();
        assert_eq!(c1["payload"]["okf_type"], "Decision");
        assert!(
            c1["payload"]["content"]
                .as_str()
                .unwrap()
                .contains("SHA-256")
        );
        let c2 = pts
            .iter()
            .find(|p| p["id"] == test_uuid("v1-active-cold-2"))
            .unwrap();
        assert_eq!(c2["payload"]["state"], "archived");

        let dry = compile_collection(
            &client,
            &url,
            None,
            "homelab",
            &args,
            false,
            &mut checkpoint,
        )
        .await
        .unwrap();
        assert_eq!(
            dry.pending_updates, 0,
            "repeat dry-run must report 0 pending updates"
        );
        assert_eq!(
            dry.community_reports_upserted, 0,
            "repeat dry-run must not re-upsert reports"
        );
    }

    #[tokio::test]
    async fn compile_corpus_remaps_node_prefixed_absorbed_ids_and_prunes_archived_targets() {
        let initial = vec![
            // Winner near-dup whose node_id carries a `node:` prefix
            json!({
                "id": test_uuid("w1"),
                "vector": { "dense": [1.0, 0.0, 0.0] },
                "payload": {
                    "node_id": "node:winner-hash",
                    "entity_kind": "memory",
                    "okf_type": "Invariant",
                    "tenant_partition": "alice:personal",
                    "project": "ops",
                    "state": "active",
                    "access_count": 5,
                    "content": "Backup snapshots live on T7 SSD with checksum verification."
                }
            }),
            // Absorbed near-dup whose node_id carries a `node:` prefix
            json!({
                "id": test_uuid("l1"),
                "vector": { "dense": [0.999, 0.04, 0.0] },
                "payload": {
                    "node_id": "node:loser-hash",
                    "entity_kind": "memory",
                    "okf_type": "Invariant",
                    "tenant_partition": "alice:personal",
                    "project": "ops",
                    "state": "active",
                    "access_count": 0,
                    "content": "Backup snapshots live on T7 SSD with checksum verification.\nVerify SHA-256."
                }
            }),
            // Hygiene-archived junk node
            json!({
                "id": test_uuid("junk1"),
                "vector": { "dense": [0.0, 1.0, 0.0] },
                "payload": {
                    "node_id": "node:junk-hash",
                    "entity_kind": "memory",
                    "tenant_partition": "alice:personal",
                    "project": "ops",
                    "state": "active",
                    "content": "Unmatched prompt history row: /status"
                }
            }),
            // Active observer linking to BOTH `node:loser-hash` and `node:junk-hash`
            json!({
                "id": test_uuid("obs"),
                "vector": { "dense": [0.0, 0.0, 1.0] },
                "payload": {
                    "node_id": "node:observer",
                    "entity_kind": "memory",
                    "okf_type": "Reference",
                    "tenant_partition": "alice:personal",
                    "project": "ops",
                    "state": "active",
                    "content": "Index pointing to backup invariant and a stale junk node.",
                    "relations": [
                        {
                            "subject": "node:observer",
                            "predicate": "complements",
                            "object": "node:loser-hash",
                            "source_node_id": "node:observer"
                        },
                        {
                            "subject": "node:observer",
                            "predicate": "complements",
                            "object": "node:junk-hash",
                            "source_node_id": "node:observer"
                        }
                    ]
                }
            }),
        ];

        let (url, mock) = MockQdrant::spawn(initial).await;
        let client = Client::new();
        let mut checkpoint = CheckpointState::default();
        let args = Args {
            qdrant_url: url.clone(),
            api_key_env: None,
            collections: vec!["homelab".into()],
            dry_run: false,
            apply: true,
            checkpoint_file: None,
            json: false,
            batch_size: 256,
            min_link_score: 0.80,
            max_links_per_node: 3,
            skip_linking: true,
            consolidate: true,
            near_dup_threshold: NEAR_DUP_COSINE_THRESHOLD,
            build_communities: true,
        };

        let rep = compile_collection(&client, &url, None, "homelab", &args, true, &mut checkpoint)
            .await
            .unwrap();
        assert_eq!(rep.near_dups_consolidated, 1);
        assert_eq!(rep.junk_archived, 1);
        assert!(rep.relations_remapped >= 2);

        let pts = mock.points.lock().unwrap().clone();
        let obs = pts.iter().find(|p| p["id"] == test_uuid("obs")).unwrap();
        let rels = obs["payload"]["relations"].as_array().unwrap();
        assert_eq!(
            rels.len(),
            1,
            "junk edge must be pruned and loser edge remapped"
        );
        assert_eq!(rels[0]["object"], "node:winner-hash");

        let dry = compile_collection(
            &client,
            &url,
            None,
            "homelab",
            &args,
            false,
            &mut checkpoint,
        )
        .await
        .unwrap();
        assert_eq!(dry.pending_updates, 0);
        assert_eq!(dry.community_reports_upserted, 0);
    }

    #[tokio::test]
    async fn compile_corpus_caps_near_dup_size_and_group_absorbs() {
        // 1. Group cap: 7 identical-vector records with distinct lines -> max 4 absorbs (winner + 2 unmerged).
        let mut initial: Vec<Value> = (0..7)
            .map(|i| {
                json!({
                    "id": test_uuid(&format!("g{i}")),
                    "vector": { "dense": [1.0, 0.0, 0.0] },
                    "payload": {
                        "node_id": format!("node:g{i}"),
                        "entity_kind": "memory",
                        "okf_type": "Reference",
                        "tenant_partition": "alice:personal",
                        "project": "ops",
                        "state": "active",
                        "access_count": if i == 0 { 10 } else { 0 },
                        "content": format!("Operational note entry number {i} with distinct context.")
                    }
                })
            })
            .collect();

        // 2. Size cap: two near-dup records whose combined content exceeds 2,500 chars -> MUST NOT merge.
        let big_a = "A".repeat(1_400);
        let big_b = "B".repeat(1_400);
        initial.push(json!({
            "id": test_uuid("big-a"),
            "vector": { "dense": [0.0, 1.0, 0.0] },
            "payload": {
                "node_id": "node:big-a",
                "entity_kind": "memory",
                "okf_type": "Reference",
                "tenant_partition": "alice:personal",
                "project": "ops",
                "state": "active",
                "content": big_a
            }
        }));
        initial.push(json!({
            "id": test_uuid("big-b"),
            "vector": { "dense": [0.0, 0.999, 0.04] },
            "payload": {
                "node_id": "node:big-b",
                "entity_kind": "memory",
                "okf_type": "Reference",
                "tenant_partition": "alice:personal",
                "project": "ops",
                "state": "active",
                "content": big_b
            }
        }));

        let (url, mock) = MockQdrant::spawn(initial).await;
        let client = Client::new();
        let mut checkpoint = CheckpointState::default();
        let args = Args {
            qdrant_url: url.clone(),
            api_key_env: None,
            collections: vec!["homelab".into()],
            dry_run: false,
            apply: true,
            checkpoint_file: None,
            json: false,
            batch_size: 256,
            min_link_score: 0.80,
            max_links_per_node: 3,
            skip_linking: true,
            consolidate: true,
            near_dup_threshold: NEAR_DUP_COSINE_THRESHOLD,
            build_communities: false,
        };

        let _ = compile_collection(&client, &url, None, "homelab", &args, true, &mut checkpoint)
            .await
            .unwrap();
        let pts = mock.points.lock().unwrap().clone();
        let g0 = pts.iter().find(|p| p["id"] == test_uuid("g0")).unwrap();
        assert_eq!(g0["payload"]["state"], "active");
        let g0_absorbed = pts
            .iter()
            .filter(|p| {
                p["payload"]["state"] == "archived"
                    && p["payload"][CONSOLIDATED_INTO_KEY] == "node:g0"
            })
            .count();
        assert!(
            g0_absorbed <= CONSOLIDATION_MAX_NEAR_DUP_ABSORBS,
            "winner absorbed {g0_absorbed} > cap {CONSOLIDATION_MAX_NEAR_DUP_ABSORBS}"
        );
        let big_a_pt = pts.iter().find(|p| p["id"] == test_uuid("big-a")).unwrap();
        let big_b_pt = pts.iter().find(|p| p["id"] == test_uuid("big-b")).unwrap();
        assert_eq!(big_a_pt["payload"]["state"], "active");
        assert_eq!(big_b_pt["payload"]["state"], "active");
        assert!(
            big_a_pt["payload"]["content"]
                .as_str()
                .unwrap()
                .chars()
                .count()
                <= CONSOLIDATION_NEAR_DUP_MAX_CHARS
        );
    }

    #[tokio::test]
    async fn compile_corpus_default_threshold_does_not_merge_094_cosine_neighbors() {
        // cos([1,0,0], [0.94, 0.3412, 0]) = 0.94 < NEAR_DUP_COSINE_THRESHOLD (0.96)
        let initial = vec![
            json!({
                "id": test_uuid("n1"),
                "vector": { "dense": [1.0, 0.0, 0.0] },
                "payload": {
                    "node_id": "node:n1",
                    "entity_kind": "memory",
                    "okf_type": "Reference",
                    "tenant_partition": "alice:personal",
                    "project": "ops",
                    "state": "active",
                    "content": "OKDWH daily sync runbook for tenant principalwater."
                }
            }),
            json!({
                "id": test_uuid("n2"),
                "vector": { "dense": [0.94, 0.3412, 0.0] },
                "payload": {
                    "node_id": "node:n2",
                    "entity_kind": "memory",
                    "okf_type": "Reference",
                    "tenant_partition": "alice:personal",
                    "project": "ops",
                    "state": "active",
                    "content": "OKDWH weekly digest runbook for tenant happyfox."
                }
            }),
        ];

        let (url, _mock) = MockQdrant::spawn(initial).await;
        let client = Client::new();
        let mut checkpoint = CheckpointState::default();
        let args = Args {
            qdrant_url: url.clone(),
            api_key_env: None,
            collections: vec!["homelab".into()],
            dry_run: false,
            apply: true,
            checkpoint_file: None,
            json: false,
            batch_size: 256,
            min_link_score: 0.80,
            max_links_per_node: 3,
            skip_linking: true,
            consolidate: true,
            near_dup_threshold: NEAR_DUP_COSINE_THRESHOLD,
            build_communities: true,
        };

        let rep = compile_collection(&client, &url, None, "homelab", &args, true, &mut checkpoint)
            .await
            .unwrap();
        assert_eq!(rep.near_dups_consolidated, 0);
        let dry = compile_collection(
            &client,
            &url,
            None,
            "homelab",
            &args,
            false,
            &mut checkpoint,
        )
        .await
        .unwrap();
        assert_eq!(dry.pending_updates, 0);
        assert_eq!(dry.community_reports_upserted, 0);
    }

    #[tokio::test]
    async fn b06_skips_empty_payload_vector_only_point_on_apply() {
        let initial = vec![json!({
            "id": 42,
            "vector": { "dense": [1.0, 0.0, 0.0] },
            "payload": {}
        })];
        let (url, mock) = MockQdrant::spawn(initial).await;
        let client = Client::new();
        let mut checkpoint = CheckpointState::default();
        let args = Args {
            qdrant_url: url.clone(),
            api_key_env: None,
            collections: vec!["personal".into()],
            dry_run: false,
            apply: true,
            checkpoint_file: None,
            json: false,
            batch_size: 256,
            min_link_score: 0.80,
            max_links_per_node: 3,
            skip_linking: true,
            consolidate: false,
            near_dup_threshold: NEAR_DUP_COSINE_THRESHOLD,
            build_communities: false,
        };
        let rep = compile_collection(
            &client,
            &url,
            None,
            "personal",
            &args,
            true,
            &mut checkpoint,
        )
        .await
        .unwrap();
        assert_eq!(rep.junk_archived, 0);
        assert_eq!(rep.applied_updates, 0);
        assert_eq!(rep.skipped_control, 1);
        let pts = mock.points.lock().unwrap().clone();
        assert_eq!(pts[0]["id"], json!(42));
        assert_eq!(pts[0]["payload"], json!({}));
    }

    #[tokio::test]
    async fn m07_compile_corpus_preserves_unknown_v2_ext_top_level_and_nested_fields() {
        let initial = vec![json!({
            "id": test_uuid("m07-unknown"),
            "vector": { "dense": [1.0, 0.0, 0.0] },
            "payload": {
                "node_id": "node:m07-unknown",
                "entity_kind": "memory",
                "tenant_partition": "alice:personal",
                "project": "ops",
                "state": "active",
                "content": "Decision: keep forward-compatible extension metadata.",
                "metadata": {
                    "artesian.v2.ext": r#"{"v":2,"future":1,"work_item":{"provider":"github","primary_ref":"org/repo#1","future_nested":"keep"}}"#
                }
            }
        })];
        let (url, mock) = MockQdrant::spawn(initial).await;
        let client = Client::new();
        let mut checkpoint = CheckpointState::default();
        let args = Args {
            qdrant_url: url.clone(),
            api_key_env: None,
            collections: vec!["personal".into()],
            dry_run: false,
            apply: true,
            checkpoint_file: None,
            json: false,
            batch_size: 256,
            min_link_score: 0.80,
            max_links_per_node: 3,
            skip_linking: true,
            consolidate: false,
            near_dup_threshold: NEAR_DUP_COSINE_THRESHOLD,
            build_communities: false,
        };
        let rep = compile_collection(
            &client,
            &url,
            None,
            "personal",
            &args,
            true,
            &mut checkpoint,
        )
        .await
        .unwrap();
        assert_eq!(rep.applied_updates, 1);
        let pts = mock.points.lock().unwrap().clone();
        let raw_ext = pts[0]["payload"]["metadata"]["artesian.v2.ext"]
            .as_str()
            .unwrap();
        let parsed: Value = serde_json::from_str(raw_ext).unwrap();
        assert_eq!(parsed["future"], 1);
        assert_eq!(parsed["work_item"]["future_nested"], "keep");
        assert!(parsed.get("memory_class").is_some());
    }
}
