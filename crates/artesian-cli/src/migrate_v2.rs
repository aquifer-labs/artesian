// SPDX-License-Identifier: Apache-2.0

//! Resumable, idempotent Qdrant v2 schema migration command.
//!
//! Transformations are strictly non-destructive:
//! - Never auto-deletes bare filler or chunk points (audit-only counts).
//! - Never converts `revision_of` edges to `supersedes`.
//! - Never modifies inline `artesian.control.v1`, `__artesian_compat`, `quarantined`,
//!   or `evidence_chunk` points (zero TTL assigned).
//! - Never blanket-backfills ambiguous `tenant_partition` values (quarantines/reports them).
//! - Moves bare-literal `mentions` edges into `metadata["artesian.v2.ext"].entity_refs[]`
//!   (and projects top-level `entity_refs[]`), preserving `"mentions"` in
//!   `metadata["artesian.legacy_predicate"]`.
//! - Provisions missing payload indexes from `aquifer::REQUIRED_PAYLOAD_INDEXES` with
//!   verified field types (`datetime` for `created_at`/`event_start`/`stale_after`/`expires_at`,
//!   `keyword` with `is_tenant: true` for `tenant_partition`).

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::PathBuf,
    time::Duration,
};

use anyhow::{Context, Result, bail, ensure};
use aquifer::{
    REQUIRED_PAYLOAD_INDEXES,
    v2_ext::{V2_EXT_METADATA_KEY, V2Ext},
};
use clap::Args as ClapArgs;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

pub const LEGACY_PREDICATE_METADATA_KEY: &str = "artesian.legacy_predicate";
pub const CONTROL_KIND: &str = "artesian.control.v1";
pub const CONTROL_ID_PREFIX: &str = "artesian-control-v1:";
pub const COMPAT_POINT_ID: &str = "__artesian_compat";
pub const COMPAT_KIND: &str = "artesian.compat";
pub const COMPAT_KIND_V1: &str = "artesian.compat.v1";
pub const FILLER_MIN_CHARS: usize = 45;

#[derive(Debug, ClapArgs)]
pub(super) struct Args {
    /// Report planned changes without mutating Qdrant (default when --apply is omitted).
    #[arg(long, conflicts_with = "apply")]
    pub(super) dry_run: bool,

    /// Apply idempotent payload updates and create missing payload indexes.
    #[arg(long, conflicts_with = "dry_run")]
    pub(super) apply: bool,

    /// Base URL for Qdrant HTTP API.
    #[arg(long, default_value = "http://127.0.0.1:6333")]
    pub(super) qdrant_url: String,

    /// Collection name to inspect or migrate. Repeat for multiple collections.
    #[arg(long = "collection", required = true)]
    pub(super) collections: Vec<String>,

    /// Environment variable holding the Qdrant API key (value is never logged).
    #[arg(long)]
    pub(super) api_key_env: Option<String>,

    /// Scroll and payload-update batch size.
    #[arg(long, default_value_t = 256)]
    pub(super) batch_size: usize,

    /// Optional JSON file storing resumable per-collection scroll offsets.
    #[arg(long)]
    pub(super) checkpoint_file: Option<PathBuf>,

    /// Emit a machine-readable JSON report.
    #[arg(long)]
    pub(super) json: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AmbiguousTenantReport {
    pub id: String,
    pub node_id: Option<String>,
    pub project: Option<String>,
    pub scope: Option<String>,
    pub agent_id: Option<String>,
    pub reason: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InvalidV2ExtReport {
    pub id: String,
    pub node_id: Option<String>,
    pub reason: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexMismatch {
    pub field: String,
    pub expected: String,
    pub actual: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CollectionMigrationReport {
    pub collection: String,
    pub mode: String,
    pub points_scanned: usize,
    pub points_to_update: usize,
    pub points_updated: usize,
    pub skipped_control: usize,
    pub skipped_compat: usize,
    pub skipped_quarantined: usize,
    pub skipped_evidence_chunk: usize,
    pub skipped_invalid_v2_ext: Vec<InvalidV2ExtReport>,
    pub tenant_partition_repaired_boundary: usize,
    pub tenant_partition_repaired_canonical: usize,
    pub tenant_partition_ambiguous: Vec<AmbiguousTenantReport>,
    pub mentions_points: usize,
    pub mentions_edges_moved: usize,
    pub mentions_edges_kept_node_ref: usize,
    pub revision_of_edges_preserved: usize,
    pub bare_filler_candidates: usize,
    pub chunk_points: usize,
    pub missing_indexes: Vec<String>,
    pub created_indexes: Vec<String>,
    pub mismatched_indexes: Vec<IndexMismatch>,
    pub task_refs_index_note: String,
    pub resumed_from_offset: Option<Value>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MigrationRunReport {
    pub mode: String,
    pub qdrant_url: String,
    pub collections: Vec<CollectionMigrationReport>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct CheckpointState {
    offsets: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SkipReason {
    Control,
    Compat,
    Quarantined,
    EvidenceChunk,
    InvalidV2Ext,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PointTransformOutcome {
    pub skipped: Option<SkipReason>,
    pub invalid_v2_ext: Option<InvalidV2ExtReport>,
    pub patch: Map<String, Value>,
    pub tenant_repaired_boundary: bool,
    pub tenant_repaired_canonical: bool,
    pub ambiguous_tenant: Option<AmbiguousTenantReport>,
    pub mentions_edges_moved: usize,
    pub mentions_edges_kept_node_ref: usize,
    pub revision_of_edges_preserved: usize,
    pub is_bare_filler: bool,
    pub is_chunk: bool,
}

impl PointTransformOutcome {
    pub fn has_changes(&self) -> bool {
        !self.patch.is_empty()
    }
}

fn non_empty_str(val: Option<&Value>) -> Option<&str> {
    val.and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

pub fn qdrant_native_field(field: &str) -> &str {
    match field {
        "relations.subject" => "relations[].subject",
        "relations.object" => "relations[].object",
        other => other,
    }
}

pub fn expected_schema_type(field: &str) -> &'static str {
    match field {
        "created_at" | "updated_at" | "committed_at" | "event_start" | "stale_after"
        | "expires_at" => "datetime",
        "content" => "text",
        "tokens" | "token_count" => "integer",
        _ => "keyword",
    }
}

/// Derive the canonical `boundary_id` partition using `aquifer::ResolvedScope::parse`
/// (e.g. `personal/alice/work/acme` -> `alice:work:acme`, `personal/alice/work` -> `None`).
fn derive_partition_from_canonical_path(collection: &str, raw: &str) -> Option<String> {
    let scope = aquifer::ResolvedScope::parse(raw.trim()).ok()?;
    if scope.collection != collection {
        return None;
    }
    scope.boundary_id
}

fn resolve_canonical_partition(collection: &str, payload: &Map<String, Value>) -> Option<String> {
    let from_ns = non_empty_str(payload.get("namespace_path"))
        .and_then(|ns| derive_partition_from_canonical_path(collection, ns));
    let from_project = non_empty_str(payload.get("project"))
        .and_then(|p| derive_partition_from_canonical_path(collection, p));
    match (from_ns, from_project) {
        (Some(a), Some(b)) if a != b => None,
        (Some(a), _) | (None, Some(a)) => Some(a),
        (None, None) => None,
    }
}

fn parse_existing_v2_ext_strict(
    meta_map: Option<&Map<String, Value>>,
) -> std::result::Result<V2Ext, String> {
    let Some(val) = meta_map.and_then(|m| m.get(V2_EXT_METADATA_KEY)) else {
        return Ok(V2Ext::default());
    };
    let ext: V2Ext = match val {
        Value::String(raw) => serde_json::from_str::<V2Ext>(raw)
            .map_err(|e| format!("invalid {V2_EXT_METADATA_KEY} JSON string: {e}"))?,
        Value::Object(obj) => serde_json::from_value::<V2Ext>(Value::Object(obj.clone()))
            .map_err(|e| format!("invalid {V2_EXT_METADATA_KEY} object schema: {e}"))?,
        other => {
            let kind = match other {
                Value::Null => "null",
                Value::Bool(_) => "bool",
                Value::Number(_) => "number",
                Value::Array(_) => "array",
                Value::String(_) | Value::Object(_) => unreachable!(),
            };
            return Err(format!(
                "invalid {V2_EXT_METADATA_KEY} type: expected JSON string or object, got {kind}"
            ));
        }
    };
    if ext.v != aquifer::v2_ext::V2_EXT_VERSION {
        return Err(format!(
            "unsupported {V2_EXT_METADATA_KEY} version {}; expected {}",
            ext.v,
            aquifer::v2_ext::V2_EXT_VERSION
        ));
    }
    if let Some(ref wi) = ext.work_item {
        wi.validate(None)
            .map_err(|e| format!("invalid {V2_EXT_METADATA_KEY}.work_item: {e}"))?;
    }
    Ok(ext)
}

fn is_entity_node_ref(obj: &str) -> bool {
    let trimmed = obj.trim();
    trimmed.starts_with("node:")
        || trimmed.starts_with("work_item:")
        || trimmed.starts_with("task:")
}

pub fn classify_skip(point_id: &str, payload: &Map<String, Value>) -> Option<SkipReason> {
    let kind = non_empty_str(payload.get("kind"));
    let entity_kind = non_empty_str(payload.get("entity_kind"));
    let node_id = non_empty_str(payload.get("node_id"));
    let tenant_partition = non_empty_str(payload.get("tenant_partition"));

    if kind == Some(COMPAT_KIND)
        || kind == Some(COMPAT_KIND_V1)
        || node_id == Some(COMPAT_POINT_ID)
        || node_id.is_some_and(|n| n.starts_with(COMPAT_POINT_ID))
        || point_id.starts_with(COMPAT_POINT_ID)
    {
        return Some(SkipReason::Compat);
    }
    if kind == Some(CONTROL_KIND)
        || entity_kind == Some("control")
        || node_id.is_some_and(|n| n.starts_with(CONTROL_ID_PREFIX))
        || point_id.starts_with(CONTROL_ID_PREFIX)
    {
        return Some(SkipReason::Control);
    }
    if entity_kind == Some("quarantined") || tenant_partition == Some("__quarantine__") {
        return Some(SkipReason::Quarantined);
    }
    if entity_kind == Some("evidence_chunk") || kind == Some("evidence_chunk") {
        return Some(SkipReason::EvidenceChunk);
    }
    None
}

fn point_id_string(id: &Value) -> String {
    match id {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        other => other.to_string(),
    }
}

/// Pure, side-effect-free migration transform for a single Qdrant point.
///
/// Returns only changed top-level payload keys in `outcome.patch` so applying via
/// Qdrant `POST /collections/{col}/points/payload` leaves untouched fields and
/// vectors completely unchanged.
pub fn plan_point_transform(
    collection: &str,
    point_id: &str,
    payload: &Map<String, Value>,
) -> PointTransformOutcome {
    let mut outcome = PointTransformOutcome::default();

    if let Some(reason) = classify_skip(point_id, payload) {
        outcome.skipped = Some(reason);
        return outcome;
    }

    let meta_map = payload.get("metadata").and_then(Value::as_object);

    // Audit-only chunk detection (never deleted).
    outcome.is_chunk = meta_map
        .is_some_and(|m| m.contains_key("parent_node") || m.contains_key("chunk_index"))
        || payload.contains_key("chunk_index");

    // Audit-only bare filler detection (<45 trimmed chars, never deleted).
    let content_trimmed_len = payload
        .get("content")
        .and_then(Value::as_str)
        .map(|s| s.trim().chars().count())
        .unwrap_or(0);
    outcome.is_bare_filler = content_trimmed_len < FILLER_MIN_CHARS;

    let entity_kind = non_empty_str(payload.get("entity_kind"));

    // 0. Strictly parse existing `artesian.v2.ext` before planning ANY mutation.
    //    Never default invalid JSON/schema to empty; quarantine/skip untouched and report.
    let existing_v2_ext = match parse_existing_v2_ext_strict(meta_map) {
        Ok(ext) => ext,
        Err(reason) => {
            outcome.skipped = Some(SkipReason::InvalidV2Ext);
            outcome.invalid_v2_ext = Some(InvalidV2ExtReport {
                id: point_id.to_string(),
                node_id: non_empty_str(payload.get("node_id")).map(str::to_string),
                reason,
            });
            return outcome;
        }
    };

    // 1. Schema-aware `tenant_partition` repair (never blanket-backfill ambiguous points).
    let has_tenant_partition = non_empty_str(payload.get("tenant_partition")).is_some();
    if !has_tenant_partition {
        if entity_kind == Some("memory") {
            if let Some(boundary) = non_empty_str(payload.get("boundary_id")) {
                outcome.patch.insert(
                    "tenant_partition".to_string(),
                    Value::String(boundary.to_string()),
                );
                outcome.tenant_repaired_boundary = true;
            } else if let Some(tp) = resolve_canonical_partition(collection, payload) {
                outcome
                    .patch
                    .insert("tenant_partition".to_string(), Value::String(tp));
                outcome.tenant_repaired_canonical = true;
            } else {
                outcome.ambiguous_tenant = Some(AmbiguousTenantReport {
                    id: point_id.to_string(),
                    node_id: non_empty_str(payload.get("node_id")).map(str::to_string),
                    project: non_empty_str(payload.get("project")).map(str::to_string),
                    scope: non_empty_str(payload.get("scope")).map(str::to_string),
                    agent_id: non_empty_str(payload.get("agent_id")).map(str::to_string),
                    reason: "missing boundary_id and canonical scoped namespace path".to_string(),
                });
            }
        } else {
            outcome.ambiguous_tenant = Some(AmbiguousTenantReport {
                id: point_id.to_string(),
                node_id: non_empty_str(payload.get("node_id")).map(str::to_string),
                project: non_empty_str(payload.get("project")).map(str::to_string),
                scope: non_empty_str(payload.get("scope")).map(str::to_string),
                agent_id: non_empty_str(payload.get("agent_id")).map(str::to_string),
                reason: format!(
                    "non-memory entity_kind ({}) missing tenant_partition",
                    entity_kind.unwrap_or("<absent>")
                ),
            });
        }
    }

    // 2. Move bare-literal `mentions` edges into `metadata["artesian.v2.ext"].entity_refs[]`
    //    while preserving `revision_of` and all other relations untouched.
    if let Some(relations) = payload.get("relations").and_then(Value::as_array) {
        let mut kept_relations: Vec<Value> = Vec::with_capacity(relations.len());
        let mut moved_refs: Vec<String> = Vec::new();
        let mut moved_count = 0usize;
        let mut kept_node_refs = 0usize;

        for rel in relations {
            if let Some(obj) = rel.as_object() {
                let pred = non_empty_str(obj.get("predicate")).unwrap_or("");
                if pred == "revision_of" {
                    outcome.revision_of_edges_preserved += 1;
                    kept_relations.push(rel.clone());
                    continue;
                }
                if pred == "mentions" {
                    let target = non_empty_str(obj.get("object")).unwrap_or("");
                    if !target.is_empty() && !is_entity_node_ref(target) {
                        moved_refs.push(target.to_string());
                        moved_count += 1;
                        continue;
                    }
                    kept_node_refs += 1;
                }
            }
            kept_relations.push(rel.clone());
        }
        outcome.mentions_edges_kept_node_ref = kept_node_refs;

        if moved_count > 0 {
            // Build and validate the FULL merged V2Ext losslessly BEFORE removing legacy
            // `mentions` edges from `outcome.patch["relations"]`.
            let mut expected_refs: BTreeSet<String> = existing_v2_ext
                .entity_refs
                .iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            for r in &moved_refs {
                let trimmed = r.trim();
                if !trimmed.is_empty() {
                    expected_refs.insert(trimmed.to_string());
                }
            }

            let mut ext = existing_v2_ext;
            ext.v = aquifer::v2_ext::V2_EXT_VERSION;
            ext.add_entity_refs(moved_refs);

            let actual_refs: BTreeSet<&str> = ext.entity_refs.iter().map(String::as_str).collect();
            let missing_count = expected_refs
                .iter()
                .filter(|r| !actual_refs.contains(r.as_str()))
                .count();
            if missing_count > 0 {
                // Refuse to remove `mentions` or mutate the point when V2Ext would drop/truncate refs.
                outcome.patch.clear();
                outcome.tenant_repaired_boundary = false;
                outcome.tenant_repaired_canonical = false;
                outcome.ambiguous_tenant = None;
                outcome.mentions_edges_moved = 0;
                outcome.skipped = Some(SkipReason::InvalidV2Ext);
                outcome.invalid_v2_ext = Some(InvalidV2ExtReport {
                    id: point_id.to_string(),
                    node_id: non_empty_str(payload.get("node_id")).map(str::to_string),
                    reason: format!(
                        "lossless {V2_EXT_METADATA_KEY} merge would drop or truncate {missing_count} of {} entity_refs; refusing to remove mentions",
                        expected_refs.len()
                    ),
                });
                return outcome;
            }

            let ext_json = match serde_json::to_string(&ext) {
                Ok(s) => s,
                Err(e) => {
                    outcome.patch.clear();
                    outcome.tenant_repaired_boundary = false;
                    outcome.tenant_repaired_canonical = false;
                    outcome.ambiguous_tenant = None;
                    outcome.skipped = Some(SkipReason::InvalidV2Ext);
                    outcome.invalid_v2_ext = Some(InvalidV2ExtReport {
                        id: point_id.to_string(),
                        node_id: non_empty_str(payload.get("node_id")).map(str::to_string),
                        reason: format!("failed to serialize merged {V2_EXT_METADATA_KEY}: {e}"),
                    });
                    return outcome;
                }
            };
            // Round-trip validation before committing patch.
            let roundtrip: V2Ext = match serde_json::from_str(&ext_json) {
                Ok(v) if v == ext => v,
                Ok(_) => {
                    outcome.patch.clear();
                    outcome.tenant_repaired_boundary = false;
                    outcome.tenant_repaired_canonical = false;
                    outcome.ambiguous_tenant = None;
                    outcome.skipped = Some(SkipReason::InvalidV2Ext);
                    outcome.invalid_v2_ext = Some(InvalidV2ExtReport {
                        id: point_id.to_string(),
                        node_id: non_empty_str(payload.get("node_id")).map(str::to_string),
                        reason: format!(
                            "merged {V2_EXT_METADATA_KEY} failed round-trip equality check"
                        ),
                    });
                    return outcome;
                }
                Err(e) => {
                    outcome.patch.clear();
                    outcome.tenant_repaired_boundary = false;
                    outcome.tenant_repaired_canonical = false;
                    outcome.ambiguous_tenant = None;
                    outcome.skipped = Some(SkipReason::InvalidV2Ext);
                    outcome.invalid_v2_ext = Some(InvalidV2ExtReport {
                        id: point_id.to_string(),
                        node_id: non_empty_str(payload.get("node_id")).map(str::to_string),
                        reason: format!(
                            "merged {V2_EXT_METADATA_KEY} failed round-trip parse: {e}"
                        ),
                    });
                    return outcome;
                }
            };
            let _ = roundtrip;

            // Rebuild full metadata map so existing metadata keys are preserved intact.
            let mut new_meta: Map<String, Value> = meta_map.cloned().unwrap_or_default();
            new_meta.insert(V2_EXT_METADATA_KEY.to_string(), Value::String(ext_json));

            // Preserve original predicate label without clobbering an existing value.
            new_meta
                .entry(LEGACY_PREDICATE_METADATA_KEY.to_string())
                .or_insert_with(|| Value::String("mentions".to_string()));

            // Project top-level `entity_refs[]` for Qdrant keyword index compatibility.
            let mut top_refs: BTreeSet<String> = payload
                .get("entity_refs")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect();
            for r in &ext.entity_refs {
                top_refs.insert(r.clone());
            }

            outcome.mentions_edges_moved = moved_count;
            outcome
                .patch
                .insert("relations".to_string(), Value::Array(kept_relations));
            outcome
                .patch
                .insert("metadata".to_string(), Value::Object(new_meta));
            outcome.patch.insert(
                "entity_refs".to_string(),
                Value::Array(top_refs.into_iter().map(Value::String).collect()),
            );
        }
    }

    outcome
}

fn resolve_api_key(explicit_env: Option<&str>, is_apply: bool) -> Result<Option<String>> {
    if let Some(var_name) = explicit_env {
        let val = std::env::var(var_name)
            .with_context(|| format!("required API key env var {var_name:?} is not set"))?;
        let trimmed = val.trim().to_string();
        ensure!(
            !trimmed.is_empty(),
            "required API key env var {var_name:?} is empty"
        );
        return Ok(Some(trimmed));
    }

    let candidates: &[&str] = if is_apply {
        &["QDRANT_API_KEY", "QDRANT__SERVICE__API_KEY"]
    } else {
        &[
            "QDRANT_API_KEY",
            "QDRANT__SERVICE__READ_ONLY_API_KEY",
            "QDRANT__SERVICE__API_KEY",
        ]
    };
    for name in candidates {
        if let Ok(val) = std::env::var(name) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Ok(Some(trimmed.to_string()));
            }
        }
    }
    Ok(None)
}

fn apply_auth(req: reqwest::RequestBuilder, api_key: Option<&str>) -> reqwest::RequestBuilder {
    if let Some(key) = api_key {
        req.header("api-key", key)
    } else {
        req
    }
}

fn load_checkpoint(path: Option<&PathBuf>) -> Result<CheckpointState> {
    let Some(path) = path else {
        return Ok(CheckpointState::default());
    };
    if !path.exists() {
        return Ok(CheckpointState::default());
    }
    let raw = fs::read_to_string(path)
        .with_context(|| format!("failed to read checkpoint file {}", path.display()))?;
    let state: CheckpointState = serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse checkpoint file {}", path.display()))?;
    Ok(state)
}

fn save_checkpoint(path: Option<&PathBuf>, state: &CheckpointState) -> Result<()> {
    let Some(path) = path else {
        return Ok(());
    };
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("tmp");
    let raw = serde_json::to_string_pretty(state)?;
    fs::write(&tmp, raw)?;
    fs::rename(&tmp, path)?;
    Ok(())
}

async fn get_collection_payload_schema(
    client: &Client,
    base_url: &str,
    collection: &str,
    api_key: Option<&str>,
) -> Result<Map<String, Value>> {
    let url = format!("{base_url}/collections/{collection}");
    let resp = apply_auth(client.get(&url), api_key)
        .send()
        .await
        .with_context(|| format!("GET {url} failed"))?;
    let status = resp.status();
    let body: Value = resp
        .json()
        .await
        .with_context(|| format!("invalid JSON from GET {url}"))?;
    if !status.is_success() {
        bail!("GET {url} returned HTTP {status}");
    }
    Ok(body
        .pointer("/result/payload_schema")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default())
}

async fn create_payload_index(
    client: &Client,
    base_url: &str,
    collection: &str,
    native_field: &str,
    api_key: Option<&str>,
) -> Result<()> {
    let url = format!("{base_url}/collections/{collection}/index?wait=true");
    let schema_type = expected_schema_type(native_field);
    let field_schema = if native_field == "tenant_partition" {
        json!({
            "type": "keyword",
            "is_tenant": true
        })
    } else {
        Value::String(schema_type.to_string())
    };
    let payload = json!({
        "field_name": native_field,
        "field_schema": field_schema,
    });
    let resp = apply_auth(client.put(&url).json(&payload), api_key)
        .send()
        .await
        .with_context(|| format!("PUT {url} for {native_field} failed"))?;
    let status = resp.status();
    if !status.is_success() {
        let err_text = resp.text().await.unwrap_or_default();
        if err_text.contains("already exists") {
            return Ok(());
        }
        bail!("PUT {url} for {native_field} returned HTTP {status}: {err_text}");
    }
    Ok(())
}

async fn set_point_payload(
    client: &Client,
    base_url: &str,
    collection: &str,
    point_id: &Value,
    patch: &Map<String, Value>,
    api_key: Option<&str>,
) -> Result<()> {
    let url = format!("{base_url}/collections/{collection}/points/payload?wait=true");
    let body = json!({
        "points": [point_id],
        "payload": patch,
    });
    let resp = apply_auth(client.post(&url).json(&body), api_key)
        .send()
        .await
        .with_context(|| format!("POST {url} failed"))?;
    let status = resp.status();
    if !status.is_success() {
        let err_text = resp.text().await.unwrap_or_default();
        bail!("POST {url} returned HTTP {status}: {err_text}");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn migrate_collection(
    client: &Client,
    base_url: &str,
    collection: &str,
    is_apply: bool,
    batch_size: usize,
    api_key: Option<&str>,
    checkpoint_path: Option<&PathBuf>,
    checkpoint: &mut CheckpointState,
) -> Result<CollectionMigrationReport> {
    let mode = if is_apply { "apply" } else { "dry-run" }.to_string();
    let mut report = CollectionMigrationReport {
        collection: collection.to_string(),
        mode,
        task_refs_index_note: "task_refs keyword index is provisioned dynamically from REQUIRED_PAYLOAD_INDEXES; existing points stay intact and remain reachable via scoped fallback scans".to_string(),
        ..Default::default()
    };

    // 1. Audit and (in --apply mode) provision missing REQUIRED_PAYLOAD_INDEXES.
    let schema = get_collection_payload_schema(client, base_url, collection, api_key).await?;
    for req_field in REQUIRED_PAYLOAD_INDEXES {
        let native = qdrant_native_field(req_field);
        let expected = expected_schema_type(native);
        match schema.get(native) {
            None => {
                report.missing_indexes.push(native.to_string());
                if is_apply {
                    create_payload_index(client, base_url, collection, native, api_key).await?;
                    report.created_indexes.push(native.to_string());
                }
            }
            Some(entry) => {
                let actual = entry
                    .get("data_type")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown");
                if actual != expected {
                    report.mismatched_indexes.push(IndexMismatch {
                        field: native.to_string(),
                        expected: expected.to_string(),
                        actual: actual.to_string(),
                    });
                }
            }
        }
    }

    if !report.mismatched_indexes.is_empty() {
        let details: Vec<String> = report
            .mismatched_indexes
            .iter()
            .map(|m| format!("{}: expected {} got {}", m.field, m.expected, m.actual))
            .collect();
        bail!(
            "collection {collection} has payload index type mismatches: {}",
            details.join(", ")
        );
    }

    // 2. Full paginated scroll (resumable via checkpoint file when applying).
    let mut offset: Option<Value> = if is_apply {
        checkpoint.offsets.get(collection).cloned()
    } else {
        None
    };
    report.resumed_from_offset = offset.clone();

    let scroll_url = format!("{base_url}/collections/{collection}/points/scroll");
    loop {
        let mut body = json!({
            "limit": batch_size,
            "with_payload": true,
            "with_vector": false,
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
            .with_context(|| format!("invalid JSON from POST {scroll_url}"))?;
        if !status.is_success() {
            bail!("POST {scroll_url} returned HTTP {status}");
        }

        let points = data
            .pointer("/result/points")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        if points.is_empty() {
            break;
        }

        for pt in &points {
            report.points_scanned += 1;
            let Some(raw_id) = pt.get("id") else {
                continue;
            };
            let id_str = point_id_string(raw_id);
            let empty_map = Map::new();
            let payload = pt
                .get("payload")
                .and_then(Value::as_object)
                .unwrap_or(&empty_map);

            let outcome = plan_point_transform(collection, &id_str, payload);
            match outcome.skipped {
                Some(SkipReason::Control) => {
                    report.skipped_control += 1;
                    continue;
                }
                Some(SkipReason::Compat) => {
                    report.skipped_compat += 1;
                    continue;
                }
                Some(SkipReason::Quarantined) => {
                    report.skipped_quarantined += 1;
                    continue;
                }
                Some(SkipReason::EvidenceChunk) => {
                    report.skipped_evidence_chunk += 1;
                    continue;
                }
                Some(SkipReason::InvalidV2Ext) => {
                    if let Some(inv) = outcome.invalid_v2_ext {
                        report.skipped_invalid_v2_ext.push(inv);
                    }
                    continue;
                }
                None => {}
            }

            if outcome.is_chunk {
                report.chunk_points += 1;
            }
            if outcome.is_bare_filler {
                report.bare_filler_candidates += 1;
            }
            if outcome.tenant_repaired_boundary {
                report.tenant_partition_repaired_boundary += 1;
            }
            if outcome.tenant_repaired_canonical {
                report.tenant_partition_repaired_canonical += 1;
            }
            if let Some(amb) = outcome.ambiguous_tenant.clone() {
                report.tenant_partition_ambiguous.push(amb);
            }
            if outcome.mentions_edges_moved > 0 {
                report.mentions_points += 1;
                report.mentions_edges_moved += outcome.mentions_edges_moved;
            }
            report.mentions_edges_kept_node_ref += outcome.mentions_edges_kept_node_ref;
            report.revision_of_edges_preserved += outcome.revision_of_edges_preserved;

            if outcome.has_changes() {
                report.points_to_update += 1;
                if is_apply {
                    set_point_payload(
                        client,
                        base_url,
                        collection,
                        raw_id,
                        &outcome.patch,
                        api_key,
                    )
                    .await?;
                    report.points_updated += 1;
                }
            }
        }

        let next_offset = data
            .pointer("/result/next_page_offset")
            .filter(|v| !v.is_null())
            .cloned();

        if is_apply {
            match next_offset {
                Some(ref off) => {
                    checkpoint
                        .offsets
                        .insert(collection.to_string(), off.clone());
                    save_checkpoint(checkpoint_path, checkpoint)?;
                }
                None => {
                    checkpoint.offsets.remove(collection);
                    save_checkpoint(checkpoint_path, checkpoint)?;
                }
            }
        }

        match next_offset {
            Some(off) => offset = Some(off),
            None => break,
        }
    }

    Ok(report)
}

pub(super) async fn run(args: Args) -> Result<()> {
    let is_apply = args.apply;
    let mode = if is_apply { "apply" } else { "dry-run" }.to_string();
    let base_url = args.qdrant_url.trim_end_matches('/').to_string();
    ensure!(args.batch_size > 0, "--batch-size must be >= 1");

    let api_key = resolve_api_key(args.api_key_env.as_deref(), is_apply)?;
    let client = Client::builder()
        .timeout(Duration::from_secs(60))
        .build()
        .context("failed to initialize HTTP client")?;

    let mut checkpoint = load_checkpoint(args.checkpoint_file.as_ref())?;
    let mut run_report = MigrationRunReport {
        mode: mode.clone(),
        qdrant_url: base_url.clone(),
        collections: Vec::new(),
    };

    for collection in &args.collections {
        let col_report = migrate_collection(
            &client,
            &base_url,
            collection,
            is_apply,
            args.batch_size,
            api_key.as_deref(),
            args.checkpoint_file.as_ref(),
            &mut checkpoint,
        )
        .await?;
        run_report.collections.push(col_report);
    }

    if args.json {
        println!("{}", serde_json::to_string_pretty(&run_report)?);
    } else {
        for c in &run_report.collections {
            println!(
                "migrate-v2 [{}] collection={} scanned={} pending={} updated={} skipped(ctrl={} compat={} quar={} evchunk={} invalid_v2_ext={}) tp(boundary={} canonical={} ambiguous={}) mentions(pts={} moved={} kept_ref={}) revision_of_kept={} audit(filler_lt45={} chunks={}) indexes(missing={} created={} mismatched={})",
                c.mode,
                c.collection,
                c.points_scanned,
                c.points_to_update,
                c.points_updated,
                c.skipped_control,
                c.skipped_compat,
                c.skipped_quarantined,
                c.skipped_evidence_chunk,
                c.skipped_invalid_v2_ext.len(),
                c.tenant_partition_repaired_boundary,
                c.tenant_partition_repaired_canonical,
                c.tenant_partition_ambiguous.len(),
                c.mentions_points,
                c.mentions_edges_moved,
                c.mentions_edges_kept_node_ref,
                c.revision_of_edges_preserved,
                c.bare_filler_candidates,
                c.chunk_points,
                c.missing_indexes.len(),
                c.created_indexes.len(),
                c.mismatched_indexes.len(),
            );
            if !c.task_refs_index_note.is_empty() {
                println!("  note: {}", c.task_refs_index_note);
            }
            if !c.skipped_invalid_v2_ext.is_empty() {
                println!(
                    "  skipped_invalid_v2_ext ({}): {}",
                    c.skipped_invalid_v2_ext.len(),
                    c.skipped_invalid_v2_ext
                        .iter()
                        .take(10)
                        .map(|inv| format!("{}({})", inv.id, inv.reason))
                        .collect::<Vec<_>>()
                        .join(", ")
                );
            }
            if !c.missing_indexes.is_empty() {
                println!("  missing_indexes: {}", c.missing_indexes.join(", "));
            }
            if !c.created_indexes.is_empty() {
                println!("  created_indexes: {}", c.created_indexes.join(", "));
            }
            if !c.tenant_partition_ambiguous.is_empty() {
                println!(
                    "  ambiguous_tenant_partition ({}): {}",
                    c.tenant_partition_ambiguous.len(),
                    c.tenant_partition_ambiguous
                        .iter()
                        .take(10)
                        .map(|a| format!(
                            "{}(project={},scope={})",
                            a.id,
                            a.project.as_deref().unwrap_or("-"),
                            a.scope.as_deref().unwrap_or("-")
                        ))
                        .collect::<Vec<_>>()
                        .join(", ")
                );
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map_from(v: Value) -> Map<String, Value> {
        v.as_object().expect("object").clone()
    }

    #[test]
    fn bare_filler_is_audited_and_never_auto_deleted_or_mutated() {
        let payload = map_from(json!({
            "entity_kind": "memory",
            "tenant_partition": "shared:personal",
            "content": "tiny note",
            "metadata": { "parent_node": "node:abc" }
        }));
        let out = plan_point_transform("homelab", "p1", &payload);
        assert!(out.skipped.is_none());
        assert!(out.is_bare_filler);
        assert!(out.is_chunk);
        assert!(
            !out.has_changes(),
            "filler must never be mutated or deleted"
        );
    }

    #[test]
    fn revision_of_is_preserved_untouched_and_never_converted_to_supersedes() {
        let payload = map_from(json!({
            "entity_kind": "memory",
            "tenant_partition": "shared:personal",
            "content": "This is a substantive record that exceeds forty-five characters easily.",
            "relations": [
                { "subject": "node:new", "predicate": "revision_of", "object": "node:old", "source": "node:new" },
                { "subject": "node:new", "predicate": "mentions", "object": "Qdrant", "source": "node:new" }
            ]
        }));
        let out = plan_point_transform("homelab", "p2", &payload);
        assert_eq!(out.revision_of_edges_preserved, 1);
        assert_eq!(out.mentions_edges_moved, 1);

        let kept = out.patch["relations"].as_array().unwrap();
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0]["predicate"], "revision_of");
        assert_eq!(kept[0]["object"], "node:old");
    }

    #[test]
    fn mentions_bare_literals_move_to_v2_ext_entity_refs_and_is_idempotent() {
        let payload = map_from(json!({
            "entity_kind": "memory",
            "tenant_partition": "shared:personal",
            "content": "Deployment checklist mentioning /etc/xray/config.json and OpenAI and node:keep.",
            "metadata": { "okf_type": "Runbook" },
            "relations": [
                { "subject": "node:a", "predicate": "mentions", "object": "OpenAI" },
                { "subject": "node:a", "predicate": "mentions", "object": "/etc/xray/config.json" },
                { "subject": "node:a", "predicate": "mentions", "object": "node:other123" },
                { "subject": "node:a", "predicate": "mentions", "object": "OpenAI" }
            ]
        }));

        let out1 = plan_point_transform("homelab", "p3", &payload);
        assert_eq!(out1.mentions_edges_moved, 3);
        assert_eq!(out1.mentions_edges_kept_node_ref, 1);
        assert_eq!(out1.patch["relations"].as_array().unwrap().len(), 1);
        assert_eq!(
            out1.patch["relations"][0]["object"].as_str(),
            Some("node:other123")
        );

        let new_meta = out1.patch["metadata"].as_object().unwrap();
        assert_eq!(new_meta["okf_type"], "Runbook");
        assert_eq!(new_meta[LEGACY_PREDICATE_METADATA_KEY], "mentions");

        let ext: V2Ext =
            serde_json::from_str(new_meta[V2_EXT_METADATA_KEY].as_str().unwrap()).unwrap();
        assert_eq!(ext.v, 2);
        assert_eq!(
            ext.entity_refs,
            vec!["/etc/xray/config.json".to_string(), "OpenAI".to_string()]
        );

        let top_refs: Vec<&str> = out1.patch["entity_refs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(top_refs, vec!["/etc/xray/config.json", "OpenAI"]);

        // Re-running on merged payload must produce zero pending diffs (idempotent).
        let mut applied = payload.clone();
        for (k, v) in out1.patch {
            applied.insert(k, v);
        }
        let out2 = plan_point_transform("homelab", "p3", &applied);
        assert!(!out2.has_changes(), "second run must be idempotent");
        assert_eq!(out2.mentions_edges_moved, 0);
        assert_eq!(out2.mentions_edges_kept_node_ref, 1);
    }

    #[test]
    fn control_compat_quarantined_and_evidence_chunk_are_skipped_untouched() {
        let control = map_from(json!({
            "kind": "artesian.control.v1",
            "entity_kind": "control",
            "node_id": "artesian-control-v1:abc",
            "relations": [{ "subject": "a", "predicate": "mentions", "object": "foo" }]
        }));
        assert_eq!(
            plan_point_transform("homelab", "c1", &control).skipped,
            Some(SkipReason::Control)
        );
        assert!(!plan_point_transform("homelab", "c1", &control).has_changes());

        let compat = map_from(json!({
            "kind": "artesian.compat",
            "node_id": "__artesian_compat"
        }));
        assert_eq!(
            plan_point_transform("homelab", "c2", &compat).skipped,
            Some(SkipReason::Compat)
        );
        assert!(!plan_point_transform("homelab", "c2", &compat).has_changes());

        let quarantined = map_from(json!({
            "entity_kind": "quarantined",
            "tenant_partition": "__quarantine__",
            "kind": "artesian.compat"
        }));
        assert_eq!(
            plan_point_transform("personal", "q1", &quarantined).skipped,
            Some(SkipReason::Compat)
        );

        let quarantined_only = map_from(json!({
            "entity_kind": "quarantined",
            "tenant_partition": "__quarantine__"
        }));
        assert_eq!(
            plan_point_transform("personal", "q2", &quarantined_only).skipped,
            Some(SkipReason::Quarantined)
        );

        let ev_chunk = map_from(json!({
            "entity_kind": "evidence_chunk",
            "content": "short",
            "relations": [{ "subject": "a", "predicate": "mentions", "object": "foo" }]
        }));
        assert_eq!(
            plan_point_transform("personal", "e1", &ev_chunk).skipped,
            Some(SkipReason::EvidenceChunk)
        );
    }

    #[test]
    fn tenant_partition_repair_is_schema_aware_and_quarantines_ambiguous() {
        let with_boundary = map_from(json!({
            "entity_kind": "memory",
            "boundary_id": "shared:personal",
            "content": "Record with explicit boundary_id and plenty of text to pass filler check."
        }));
        let out_b = plan_point_transform("homelab", "b1", &with_boundary);
        assert!(out_b.tenant_repaired_boundary);
        assert_eq!(out_b.patch["tenant_partition"], "shared:personal");

        let with_canonical = map_from(json!({
            "entity_kind": "memory",
            "project": "homelab/shared/personal/macray",
            "content": "Record with canonical project path and plenty of text to pass filler check."
        }));
        let out_c = plan_point_transform("homelab", "c1", &with_canonical);
        assert!(out_c.tenant_repaired_canonical);
        assert_eq!(out_c.patch["tenant_partition"], "shared:personal");

        let ambiguous = map_from(json!({
            "entity_kind": "memory",
            "project": "macray",
            "scope": "shared",
            "content": "Legacy short project name without boundary_id must not be blanket-backfilled."
        }));
        let out_a = plan_point_transform("homelab", "a1", &ambiguous);
        assert!(!out_a.has_changes(), "ambiguous point must not be mutated");
        assert!(out_a.ambiguous_tenant.is_some());

        // M1: org-scoped work namespaces must produce distinct org-qualified partitions.
        let acme = map_from(json!({
            "entity_kind": "memory",
            "project": "personal/alice/work/acme",
            "content": "Org-scoped memory belonging strictly to Acme workspace boundary."
        }));
        let out_acme = plan_point_transform("personal", "w1", &acme);
        assert!(out_acme.tenant_repaired_canonical);
        assert_eq!(out_acme.patch["tenant_partition"], "alice:work:acme");

        let globex = map_from(json!({
            "entity_kind": "memory",
            "project": "personal/alice/work/globex",
            "content": "Org-scoped memory belonging strictly to Globex workspace boundary."
        }));
        let out_globex = plan_point_transform("personal", "w2", &globex);
        assert!(out_globex.tenant_repaired_canonical);
        assert_eq!(out_globex.patch["tenant_partition"], "alice:work:globex");
        assert_ne!(
            out_acme.patch["tenant_partition"],
            out_globex.patch["tenant_partition"]
        );

        let acme_proj = map_from(json!({
            "entity_kind": "memory",
            "namespace_path": "personal/alice/work/acme/projA",
            "project": "projA",
            "content": "Five-segment org-scoped work namespace resolves to org boundary."
        }));
        let out_acme_proj = plan_point_transform("personal", "w3", &acme_proj);
        assert!(out_acme_proj.tenant_repaired_canonical);
        assert_eq!(out_acme_proj.patch["tenant_partition"], "alice:work:acme");

        // Bare work route lacking an org must be quarantined as ambiguous.
        let bare_work = map_from(json!({
            "entity_kind": "memory",
            "project": "personal/alice/work",
            "content": "Bare work route lacking organization boundary must be ambiguous."
        }));
        let out_bare = plan_point_transform("personal", "w4", &bare_work);
        assert!(!out_bare.has_changes());
        assert!(out_bare.ambiguous_tenant.is_some());

        // Disagreeing namespace_path and project boundaries must be quarantined as ambiguous.
        let conflict = map_from(json!({
            "entity_kind": "memory",
            "namespace_path": "personal/alice/work/acme/projA",
            "project": "personal/alice/work/globex/projB",
            "content": "Conflicting namespace_path and project org boundaries must not pick one silently."
        }));
        let out_conflict = plan_point_transform("personal", "w5", &conflict);
        assert!(!out_conflict.has_changes());
        assert!(out_conflict.ambiguous_tenant.is_some());
    }

    #[test]
    fn invalid_v2_ext_is_quarantined_untouched_and_reported() {
        let invalid_json = map_from(json!({
            "entity_kind": "memory",
            "tenant_partition": "alice:personal",
            "content": "Record with corrupted v2.ext JSON must never be wiped or stripped of mentions.",
            "metadata": { V2_EXT_METADATA_KEY: "{not valid json" },
            "relations": [
                { "subject": "node:a", "predicate": "mentions", "object": "Qdrant" }
            ]
        }));
        let out1 = plan_point_transform("personal", "bad1", &invalid_json);
        assert_eq!(out1.skipped, Some(SkipReason::InvalidV2Ext));
        assert!(
            !out1.has_changes(),
            "invalid v2.ext point must remain untouched"
        );
        assert!(out1.invalid_v2_ext.is_some());
        assert_eq!(out1.mentions_edges_moved, 0);

        let wrong_version = map_from(json!({
            "entity_kind": "memory",
            "tenant_partition": "alice:personal",
            "content": "Record with unsupported v2.ext version must never be overwritten.",
            "metadata": { V2_EXT_METADATA_KEY: "{\"v\":99,\"sources\":[\"keep\"]}" },
            "relations": [
                { "subject": "node:a", "predicate": "mentions", "object": "OpenAI" }
            ]
        }));
        let out2 = plan_point_transform("personal", "bad2", &wrong_version);
        assert_eq!(out2.skipped, Some(SkipReason::InvalidV2Ext));
        assert!(!out2.has_changes());
        assert!(
            out2.invalid_v2_ext
                .as_ref()
                .unwrap()
                .reason
                .contains("version 99")
        );

        let wrong_type = map_from(json!({
            "entity_kind": "memory",
            "tenant_partition": "alice:personal",
            "content": "Record with non-object v2.ext type must remain untouched.",
            "metadata": { V2_EXT_METADATA_KEY: [1, 2, 3] },
            "relations": [
                { "subject": "node:a", "predicate": "mentions", "object": "Rust" }
            ]
        }));
        let out3 = plan_point_transform("personal", "bad3", &wrong_type);
        assert_eq!(out3.skipped, Some(SkipReason::InvalidV2Ext));
        assert!(!out3.has_changes());
        assert!(out3.invalid_v2_ext.is_some());
    }

    #[test]
    fn over_64_mentions_migrate_losslessly_and_dry_run_after_apply_has_zero_diffs() {
        let relations: Vec<Value> = (0..75)
            .map(|i| {
                json!({
                    "subject": "node:many",
                    "predicate": "mentions",
                    "object": format!("EntityRef{i:03}")
                })
            })
            .collect();
        let payload = map_from(json!({
            "entity_kind": "memory",
            "tenant_partition": "alice:personal",
            "content": "Record with seventy-five bare-literal mentions edges that must migrate losslessly.",
            "relations": relations
        }));

        let out1 = plan_point_transform("personal", "many1", &payload);
        assert!(
            out1.skipped.is_none(),
            "unexpected skip: {:?}",
            out1.invalid_v2_ext
        );
        assert_eq!(out1.mentions_edges_moved, 75);
        assert!(out1.patch["relations"].as_array().unwrap().is_empty());

        let new_meta = out1.patch["metadata"].as_object().unwrap();
        let ext: V2Ext =
            serde_json::from_str(new_meta[V2_EXT_METADATA_KEY].as_str().unwrap()).unwrap();
        assert_eq!(ext.entity_refs.len(), 75);
        for i in 0..75 {
            let expected = format!("EntityRef{i:03}");
            assert!(
                ext.entity_refs.contains(&expected),
                "missing migrated ref {expected}"
            );
        }
        assert_eq!(out1.patch["entity_refs"].as_array().unwrap().len(), 75);

        // Simulated dry-run after apply reports zero diffs.
        let mut applied = payload.clone();
        for (k, v) in out1.patch {
            applied.insert(k, v);
        }
        let out2 = plan_point_transform("personal", "many1", &applied);
        assert!(out2.skipped.is_none());
        assert!(
            !out2.has_changes(),
            "dry-run after apply must report 0 diffs"
        );
    }

    #[test]
    fn required_index_types_match_qdrant_contract() {
        assert_eq!(expected_schema_type("event_start"), "datetime");
        assert_eq!(expected_schema_type("stale_after"), "datetime");
        assert_eq!(expected_schema_type("expires_at"), "datetime");
        assert_eq!(expected_schema_type("created_at"), "datetime");
        for kw in [
            "state",
            "record_kind",
            "tags",
            "okf_type",
            "trust_tier",
            "lifecycle_state",
            "state_key",
            "supersedes_id",
            "entity_refs",
            "task_refs",
        ] {
            assert!(REQUIRED_PAYLOAD_INDEXES.contains(&kw));
            assert_eq!(expected_schema_type(kw), "keyword");
        }
        assert_eq!(
            qdrant_native_field("relations.subject"),
            "relations[].subject"
        );
        assert_eq!(
            qdrant_native_field("relations.object"),
            "relations[].object"
        );
    }
}
