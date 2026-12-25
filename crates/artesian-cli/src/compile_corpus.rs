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
    collections::{BTreeMap, BTreeSet},
    fs,
    path::PathBuf,
    time::Duration,
};

use anyhow::{Context, Result, bail, ensure};
use aquifer::{
    MAX_RELATIONS_PER_RECORD, RecordKind, Relation,
    enrichment::{
        LinkCandidate, auto_link_candidates, dedup_key, derive_clean_title,
        extract_clean_entity_refs, extract_event_start, format_node_endpoint, infer_memory_class,
        infer_okf_type, infer_record_kind, parse_chunk_parent,
    },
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

pub const COMPILED_MARKER_KEY: &str = "artesian.compiled_v1";
pub const ARCHIVE_REASON_KEY: &str = "artesian.archive_reason";
pub const CONTROL_KIND: &str = "artesian.control.v1";
pub const CONTROL_ID_PREFIX: &str = "artesian-control-v1:";
pub const COMPAT_POINT_ID: &str = "__artesian_compat";
pub const COMPAT_KIND: &str = "artesian.compat";
pub const COMPAT_KIND_V1: &str = "artesian.compat.v1";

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
    pub enriched_points: usize,
    pub links_part_of_added: usize,
    pub links_supersedes_added: usize,
    pub links_extends_added: usize,
    pub links_complements_added: usize,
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

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct CheckpointState {
    offsets: BTreeMap<String, Value>,
}

#[derive(Debug, Clone)]
struct LoadedPoint {
    id: String,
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

fn non_empty_str(val: Option<&Value>) -> Option<&str> {
    val.and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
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
    } else if let Some(obj) = val.as_object() {
        obj.get("dense")?.as_array()?
    } else {
        return None;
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
    let kind = non_empty_str(payload.get("kind")).unwrap_or("");
    let entity_kind = non_empty_str(payload.get("entity_kind"))
        .or_else(|| non_empty_str(meta.get("entity_kind")))
        .unwrap_or("");
    let node_id = non_empty_str(payload.get("node_id")).unwrap_or("");

    if id == COMPAT_POINT_ID || kind == COMPAT_KIND || kind == COMPAT_KIND_V1 || entity_kind == "compat" {
        return Some(SkipKind::Compat);
    }
    if kind == CONTROL_KIND || id.starts_with(CONTROL_ID_PREFIX) || entity_kind == "control" {
        return Some(SkipKind::Control);
    }
    if entity_kind == "evidence_chunk" {
        return Some(SkipKind::EvidenceChunk);
    }
    if is_true_flag(payload.get("quarantined")) || is_true_flag(meta.get("quarantined")) {
        return Some(SkipKind::Quarantined);
    }
    if entity_kind == "work_item" || node_id.starts_with("work_item:") {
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
    if state != "active"
        || matches!(
            lifecycle,
            "archived" | "retracted" | "cold_archive" | "superseded"
        )
    {
        return Some(SkipKind::Inactive);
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
    let verified = payload
        .get("verified")
        .or_else(|| meta.get("verified"));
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
    } else if let Some(raw) = verified.and_then(Value::as_str) {
        if let Ok(parsed) = serde_json::from_str::<Vec<Value>>(raw) {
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

fn apply_archive_patch(point: &mut LoadedPoint, reason: String) {
    point.archived_reason = Some(reason.clone());
    point.metadata.insert(
        LIFECYCLE_STATE_METADATA_KEY.to_string(),
        Value::String("cold_archive".to_string()),
    );
    point
        .metadata
        .insert(ARCHIVE_REASON_KEY.to_string(), Value::String(reason));
    point
        .metadata
        .insert(COMPILED_MARKER_KEY.to_string(), Value::String("1".to_string()));
    point
        .dirty_patch
        .insert("state".to_string(), Value::String("archived".to_string()));
    point.dirty_patch.insert(
        "lifecycle_state".to_string(),
        Value::String("cold_archive".to_string()),
    );
    point.dirty_patch.insert(
        "metadata".to_string(),
        Value::Object(point.metadata.clone()),
    );
}

fn apply_auth(req: reqwest::RequestBuilder, api_key: Option<&str>) -> reqwest::RequestBuilder {
    match api_key {
        Some(key) if !key.is_empty() => req.header("api-key", key),
        _ => req,
    }
}

fn load_checkpoint(path: &Option<PathBuf>) -> Result<CheckpointState> {
    let Some(p) = path else {
        return Ok(CheckpointState::default());
    };
    if !p.exists() {
        return Ok(CheckpointState::default());
    }
    let raw = fs::read_to_string(p)
        .with_context(|| format!("failed to read checkpoint file {}", p.display()))?;
    serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse checkpoint file {}", p.display()))
}

fn save_checkpoint(path: &Option<PathBuf>, state: &CheckpointState) -> Result<()> {
    let Some(p) = path else {
        return Ok(());
    };
    if let Some(parent) = p.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let encoded = serde_json::to_string_pretty(state)?;
    fs::write(p, encoded)
        .with_context(|| format!("failed to write checkpoint file {}", p.display()))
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
    let mut checkpoint = load_checkpoint(&args.checkpoint_file)?;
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
        save_checkpoint(&args.checkpoint_file, &checkpoint)?;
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
                "  {}: scanned={} pending={} applied={} junk_archived={} dups_archived={} enriched={} links(part_of={}, supersedes={}, extends={}, complements={}) skipped(control={}, compat={}, evidence={}, quarantined={}, immutable={}, exclude_dream={}, work_item={}, inactive={}, compiled={}, invalid_v2_ext={})",
                c.collection,
                c.points_scanned,
                c.pending_updates,
                c.applied_updates,
                c.junk_archived,
                c.exact_dups_archived,
                c.enriched_points,
                c.links_part_of_added,
                c.links_supersedes_added,
                c.links_extends_added,
                c.links_complements_added,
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

    // Scroll collection points.
    let scroll_url = format!("{base_url}/collections/{collection}/points/scroll");
    let mut offset = checkpoint.offsets.get(collection).cloned();
    let mut loaded: Vec<LoadedPoint> = Vec::new();
    let with_vector = !args.skip_linking;

    loop {
        let mut body = json!({
            "limit": args.batch_size,
            "with_payload": true,
            "with_vector": with_vector,
        });
        if let Some(ref off) = offset {
            body["offset"] = off.clone();
        }
        let resp = apply_auth(client.post(&scroll_url).json(&body), api_key)
            .send()
            .await
            .with_context(|| format!("POST {scroll_url} failed"))?;
        let status = resp.status();
        let data: Value = resp
            .json()
            .await
            .with_context(|| format!("parse scroll response from {scroll_url}"))?;
        if !status.is_success() {
            bail!("Qdrant scroll {collection} failed ({status}): {data}");
        }
        let result = &data["result"];
        let points = result["points"].as_array().cloned().unwrap_or_default();
        for pt in points {
            report.points_scanned += 1;
            let id = match pt.get("id") {
                Some(Value::String(s)) => s.clone(),
                Some(Value::Number(n)) => n.to_string(),
                _ => continue,
            };
            let payload = pt
                .get("payload")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            let meta = payload
                .get("metadata")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();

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
                    SkipKind::AlreadyCompiled => report.skipped_already_compiled += 1,
                }
                continue;
            }

            // Strictly validate existing artesian.v2.ext; NEVER overwrite malformed values.
            let ext = match strict_parse_v2_ext(&meta) {
                Ok(e) => e,
                Err(reason) => {
                    report.skipped_invalid_v2_ext.push(InvalidV2ExtEntry {
                        id,
                        node_id: non_empty_str(payload.get("node_id")).map(str::to_string),
                        reason,
                    });
                    continue;
                }
            };

            // Re-check v2_ext-backed flags (`immutable`, `exclude_from_dream`).
            if let Some(skip) = classify_skip(&id, &payload, &meta, Some(&ext)) {
                match skip {
                    SkipKind::Immutable => report.skipped_immutable += 1,
                    SkipKind::ExcludeFromDream => report.skipped_exclude_from_dream += 1,
                    _ => report.skipped_inactive += 1,
                }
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

        match result.get("next_page_offset") {
            Some(next) if !next.is_null() => {
                offset = Some(next.clone());
                if apply {
                    checkpoint
                        .offsets
                        .insert(collection.to_string(), next.clone());
                }
            }
            _ => {
                checkpoint.offsets.remove(collection);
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
            apply_archive_patch(point, format!("hygiene:{}", first.kind.as_str()));
            report.junk_archived += 1;
        }
    }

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
        for &dup_idx in &indices[1..] {
            apply_archive_patch(&mut loaded[dup_idx], format!("exact_dup_of:{winner_id}"));
            report.exact_dups_archived += 1;
        }
    }

    // ── Phase 2: OKF v0.3 Classification, Titles & Bitemporal Extraction ─────
    for point in &mut loaded {
        if point.archived_reason.is_some() {
            continue;
        }
        let mut ext_changed = false;

        // Clean L0 title (`heading` in metadata when both `heading` and `title` are absent).
        let existing_title =
            meta_str(&point.metadata, "heading").or_else(|| meta_str(&point.metadata, "title"));
        let effective_title = match existing_title {
            Some(t) => Some(t),
            None => {
                let derived = derive_clean_title(&point.content);
                if let Some(ref t) = derived {
                    point
                        .metadata
                        .insert("heading".to_string(), Value::String(t.clone()));
                }
                derived
            }
        };

        // okf_type (always mirror to indexed top-level payload if absent)
        let effective_okf_type = match point.okf_type.clone() {
            Some(existing) => {
                if non_empty_str(point.payload.get(OKF_TYPE_METADATA_KEY)).is_none() {
                    point
                        .dirty_patch
                        .insert(OKF_TYPE_METADATA_KEY.to_string(), Value::String(existing.clone()));
                }
                if non_empty_str(point.metadata.get(OKF_TYPE_METADATA_KEY)).is_none() {
                    point.metadata.insert(
                        OKF_TYPE_METADATA_KEY.to_string(),
                        Value::String(existing.clone()),
                    );
                }
                existing
            }
            None => {
                let inferred =
                    infer_okf_type(&point.content, effective_title.as_deref(), &point.tags)
                        .to_string();
                point.okf_type = Some(inferred.clone());
                point.metadata.insert(
                    OKF_TYPE_METADATA_KEY.to_string(),
                    Value::String(inferred.clone()),
                );
                point
                    .dirty_patch
                    .insert(OKF_TYPE_METADATA_KEY.to_string(), Value::String(inferred.clone()));
                inferred
            }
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
            let mc =
                infer_memory_class(&effective_okf_type, effective_record_kind, &point.content);
            point.ext.memory_class = Some(mc.to_string());
            ext_changed = true;
        }

        // trust_tier (always mirror to indexed top-level payload if absent)
        match point.trust_tier.clone() {
            Some(existing) => {
                if non_empty_str(point.payload.get(TRUST_TIER_METADATA_KEY)).is_none() {
                    point
                        .dirty_patch
                        .insert(TRUST_TIER_METADATA_KEY.to_string(), Value::String(existing.clone()));
                }
                if non_empty_str(point.metadata.get(TRUST_TIER_METADATA_KEY)).is_none() {
                    point.metadata.insert(
                        TRUST_TIER_METADATA_KEY.to_string(),
                        Value::String(existing),
                    );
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
            point.ext.v = V2_EXT_VERSION;
            let serialized = serde_json::to_string(&point.ext)
                .context("serialize compiled artesian.v2.ext")?;
            point
                .metadata
                .insert(V2_EXT_METADATA_KEY.to_string(), Value::String(serialized));
        }

        point.metadata.insert(
            COMPILED_MARKER_KEY.to_string(),
            Value::String("1".to_string()),
        );
        point.dirty_patch.insert(
            "metadata".to_string(),
            Value::Object(point.metadata.clone()),
        );
        report.enriched_points += 1;
    }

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
                (p.tenant_partition.clone(), p.project.clone(), p.node_id.clone()),
                p.node_id.clone(),
            );
        }

        // Step 3a: `#chunk-N` (N > 1) -> `part_of` -> same-scope `#chunk-1` or `<base>`.
        for p in &mut loaded {
            if p.archived_reason.is_some() {
                continue;
            }
            if let Some((base, idx)) = parse_chunk_parent(&p.node_id) {
                if idx > 1 && p.relations.len() < MAX_RELATIONS_PER_RECORD {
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
                        let dup = p.relations.iter().any(|r| {
                            r.predicate == "part_of" && r.object == target
                        });
                        if !dup
                            && validate_two_layer_relation(
                                p.entity_kind.as_deref(),
                                &p.node_id,
                                &rel,
                            )
                            .is_ok()
                        {
                            p.relations.push(rel);
                            p.dirty_patch.insert(
                                "relations".to_string(),
                                serde_json::to_value(&p.relations)?,
                            );
                            report.links_part_of_added += 1;
                        }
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
                let ta = pa.event_start.as_deref().or(pa.created_at.as_deref()).unwrap_or("");
                let tb = pb.event_start.as_deref().or(pb.created_at.as_deref()).unwrap_or("");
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
                if validate_two_layer_relation(
                    newer.entity_kind.as_deref(),
                    &newer.node_id,
                    &rel,
                )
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
            if let Some((_, chunk_idx)) = parse_chunk_parent(&p.node_id) {
                if chunk_idx > 1 {
                    continue;
                }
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
                let hp = match hit.get("payload").and_then(Value::as_object) {
                    Some(m) => m,
                    None => continue,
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
                p.dirty_patch.insert(
                    "relations".to_string(),
                    serde_json::to_value(&p.relations)?,
                );
            }
        }
    }

    // ── Apply or report payload patches (batched via /points/batch) ─────────
    let dirty: Vec<&LoadedPoint> = loaded
        .iter()
        .filter(|p| !p.dirty_patch.is_empty())
        .collect();
    report.pending_updates = dirty.len();
    if apply && !dirty.is_empty() {
        let batch_url = format!("{base_url}/collections/{collection}/points/batch?wait=true");
        let chunk_size = args.batch_size.clamp(1, 256);
        for chunk in dirty.chunks(chunk_size) {
            let ops: Vec<Value> = chunk
                .iter()
                .map(|p| {
                    json!({
                        "set_payload": {
                            "points": [p.id],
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
                        let body_bytes = &buf[header_end..header_end + content_len.min(buf.len() - header_end)];
                        let req_json: Value =
                            serde_json::from_slice(body_bytes).unwrap_or(Value::Null);

                        let resp_body = if path.contains("/points/scroll") {
                            let pts = st.points.lock().unwrap().clone();
                            json!({ "result": { "points": pts, "next_page_offset": null } })
                        } else if path.contains("/points/batch") {
                            let ops = req_json["operations"].as_array().cloned().unwrap_or_default();
                            let mut pts = st.points.lock().unwrap();
                            for op in ops {
                                if let Some(sp) = op.get("set_payload") {
                                    let ids = sp["points"].as_array().cloned().unwrap_or_default();
                                    let patch = sp["payload"].as_object().cloned().unwrap_or_default();
                                    for pt in pts.iter_mut() {
                                        if ids.iter().any(|i| i == &pt["id"]) {
                                            if let Some(pl) = pt["payload"].as_object_mut() {
                                                for (k, v) in &patch {
                                                    pl.insert(k.clone(), v.clone());
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            json!({ "result": [] })
                        } else if path.contains("/points/payload") {
                            let ids = req_json["points"].as_array().cloned().unwrap_or_default();
                            let patch = req_json["payload"].as_object().cloned().unwrap_or_default();
                            let mut pts = st.points.lock().unwrap();
                            for pt in pts.iter_mut() {
                                if ids.iter().any(|i| i == &pt["id"]) {
                                    if let Some(pl) = pt["payload"].as_object_mut() {
                                        for (k, v) in &patch {
                                            pl.insert(k.clone(), v.clone());
                                        }
                                    }
                                }
                            }
                            json!({ "result": { "status": "completed" } })
                        } else if path.contains("/points/query") {
                            let qvec: Vec<f32> = req_json["query"]
                                .as_array()
                                .map(|a| a.iter().filter_map(|v| v.as_f64().map(|f| f as f32)).collect())
                                .unwrap_or_default();
                            let must = req_json["filter"]["must"].as_array().cloned().unwrap_or_default();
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
                                    .map(|a| a.iter().filter_map(|v| v.as_f64().map(|f| f as f32)).collect())
                                    .unwrap_or_default();
                                if pvec.len() != qvec.len() || pvec.is_empty() {
                                    continue;
                                }
                                let dot: f32 = qvec.iter().zip(&pvec).map(|(a, b)| a * b).sum();
                                let na: f32 = qvec.iter().map(|a| a * a).sum::<f32>().sqrt();
                                let nb: f32 = pvec.iter().map(|b| b * b).sum::<f32>().sqrt();
                                let score = if na > 0.0 && nb > 0.0 { dot / (na * nb) } else { 0.0 };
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
            (format!("http://{addr}"), state)
        }
    }

    #[tokio::test]
    async fn compile_corpus_archives_junk_preserves_short_facts_links_and_is_idempotent() {
        let initial = vec![
            // Junk process dump -> archived
            json!({
                "id": "junk-ps",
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
                "id": "bot-fact-1",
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
                "id": "bot-fact-dup",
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
                "id": "c1",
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
                "id": "c2",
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
                "id": "other-tenant",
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
                "id": "sk-old",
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
                "id": "sk-new",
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
                "id": "bad-ext",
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
        };

        let report = compile_collection(&client, &url, None, "personal", &args, true, &mut checkpoint)
            .await
            .unwrap();
        assert_eq!(report.junk_archived, 1);
        assert_eq!(report.exact_dups_archived, 1);
        assert_eq!(report.skipped_invalid_v2_ext.len(), 1);
        assert_eq!(report.links_part_of_added, 1);
        assert_eq!(report.links_supersedes_added, 1);
        assert!(report.links_extends_added >= 1);

        let pts = mock.points.lock().unwrap().clone();
        let find = |id: &str| pts.iter().find(|p| p["id"] == id).unwrap().clone();

        // Junk archived & bot fact preserved active.
        assert_eq!(find("junk-ps")["payload"]["state"], "archived");
        assert_eq!(find("junk-ps")["payload"]["lifecycle_state"], "cold_archive");
        assert_eq!(find("bot-fact-1")["payload"]["state"], "active");
        assert_eq!(find("bot-fact-dup")["payload"]["state"], "archived");
        assert_eq!(find("other-tenant")["payload"]["state"], "active");

        // Chunk 2 linked part_of -> chunk 1.
        let c2_rels = find("c2")["payload"]["relations"].as_array().unwrap().clone();
        assert!(c2_rels.iter().any(|r| r["predicate"] == "part_of" && r["object"] == "node:doc:guide#chunk-1"));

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
                    assert!(!obj.starts_with("node:node:"), "double node: prefix in {obj}");
                    if pt["payload"]["tenant_partition"] == "alice:personal" {
                        assert_ne!(obj, "node:other-tenant");
                    }
                }
            }
        }

        // sk-new supersedes sk-old without double prefix (`node:sk-old`, never `node:node:sk-old`).
        let sk_new_rels = find("sk-new")["payload"]["relations"].as_array().unwrap().clone();
        assert!(sk_new_rels.iter().any(|r| r["predicate"] == "supersedes" && r["object"] == "node:sk-old"));

        // Malformed v2_ext untouched.
        assert_eq!(find("bad-ext")["payload"]["metadata"]["artesian.v2.ext"], "{broken");

        // Repeat dry-run MUST report 0 pending updates (100% idempotent)!
        let dry_report = compile_collection(&client, &url, None, "personal", &args, false, &mut checkpoint)
            .await
            .unwrap();
        assert_eq!(dry_report.pending_updates, 0, "repeat dry-run must report 0 diffs");
    }

    #[tokio::test]
    async fn compile_corpus_mirrors_existing_metadata_okf_type_to_top_level() {
        let initial = vec![
            json!({
                "id": "meta-only",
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
                "id": "peer-node",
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
        };
        let report = compile_collection(&client, &url, None, "homelab", &args, true, &mut checkpoint)
            .await
            .unwrap();
        assert_eq!(report.applied_updates, 2);
        let pts = mock.points.lock().unwrap().clone();
        let p0 = pts.iter().find(|p| p["id"] == "meta-only").unwrap();
        assert_eq!(p0["payload"]["okf_type"], "memory");
        assert_eq!(p0["payload"]["trust_tier"], "verified");
        assert_eq!(p0["payload"]["lifecycle_state"], "warm_state");
        assert_eq!(p0["payload"]["event_start"], "2026-04-01T00:00:00Z");
        let rels = p0["payload"]["relations"].as_array().unwrap();
        assert!(rels.iter().any(|r| r["object"] == "node:bbb222"));
        assert!(rels.iter().all(|r| !r["object"].as_str().unwrap_or("").starts_with("node:node:")));

        let dry = compile_collection(&client, &url, None, "homelab", &args, false, &mut checkpoint)
            .await
            .unwrap();
        assert_eq!(dry.pending_updates, 0);
    }
}
