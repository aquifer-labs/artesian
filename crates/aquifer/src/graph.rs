// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeSet, HashMap, HashSet};

use futures_util::{FutureExt, future::BoxFuture};
use serde::{Deserialize, Serialize};

use crate::{
    MemoryBackend, MemoryError, MemoryRecord, MemoryResult, SearchHit, SearchSource,
    task_ref::{
        WORK_ITEM_PREFIX, WorkItemKey, is_work_item_or_task_target, validate_work_item_node_id,
    },
    v2_ext::V2Ext,
};

pub const DEFAULT_GRAPH_HOPS: usize = 1;
pub const MAX_GRAPH_HOPS: usize = 3;
pub const MAX_RELATIONS_PER_RECORD: usize = 64;
#[deprecated(note = "graph traversal now uses indexed entity queries without a 512-point scan cap")]
pub const GRAPH_SCAN_LIMIT: usize = 512;
pub const GRAPH_EXPANSION_LIMIT: usize = 64;
pub const NODE_LINK_PREFIX: &str = "node:";
pub const MAX_ENTITY_CHARS: usize = 128;
pub const MAX_PREDICATE_CHARS: usize = 64;

/// Curated 8-predicate memory relation vocabulary enforced on new graph links and hygiene gates.
/// Existing/legacy records with custom predicates remain preserved untouched on read.
pub const CURATED_PREDICATES: &[&str] = &[
    "supersedes",
    "contradicts",
    "corroborates",
    "extends",
    "complements",
    "derived_from",
    "evidenced_by",
    "part_of",
];

/// Layer 2 work-item predicates allowed exclusively on `entity_kind = "work_item"` nodes.
pub const WORK_ITEM_PREDICATES: &[&str] = &[
    "blocks",
    "parent_of",
    "relates_to",
    "duplicates",
    "implemented_by",
];

/// Return whether `predicate` is in the curated 8-predicate memory vocabulary.
pub fn is_curated_predicate(predicate: &str) -> bool {
    CURATED_PREDICATES.contains(&predicate.trim())
}

/// Return whether `predicate` is in the Layer 2 `work_item` predicate set.
pub fn is_work_item_predicate(predicate: &str) -> bool {
    WORK_ITEM_PREDICATES.contains(&predicate.trim())
}

/// Compute the read-time inverse label for a stored Layer 2 `work_item` predicate.
/// Inverses are never persisted separately to prevent split-brain drift.
pub fn inverse_work_item_predicate(predicate: &str) -> Option<&'static str> {
    match predicate.trim() {
        "blocks" => Some("blocked_by"),
        "parent_of" => Some("subtask_of"),
        "relates_to" => Some("relates_to"),
        "duplicates" => Some("duplicated_by"),
        "implemented_by" => Some("implements"),
        _ => None,
    }
}

/// Return whether `record` is a dedicated Layer 2 `work_item` node.
pub fn is_work_item_record(record: &MemoryRecord) -> bool {
    record
        .metadata
        .get("entity_kind")
        .is_some_and(|k| k.trim() == "work_item")
}

/// Reject predicates outside the curated 8-predicate memory vocabulary on new writes.
pub fn validate_curated_predicate(predicate: &str) -> MemoryResult<()> {
    let trimmed = predicate.trim();
    if is_curated_predicate(trimmed) {
        Ok(())
    } else {
        Err(MemoryError::InvalidFile(format!(
            "predicate {trimmed:?} is not in the curated 8-predicate vocabulary ({})",
            CURATED_PREDICATES.join(", ")
        )))
    }
}

/// Enforce the Two-Layer Graph write gate (§3 of `spec_task_spine.md`):
/// - `evidenced_by` strictly rejects logical `work_item:` or `task:` targets (external evidence only).
/// - Semantic memory nodes (`entity_kind != "work_item"`) reject Layer 2 predicates
///   (`blocks`, `parent_of`, `relates_to`, `duplicates`, `implemented_by`) and only bridge to
///   `work_item:<canonical task_ref>` via `part_of`.
/// - `work_item` nodes (`entity_kind == "work_item"`) allow Layer 2 predicates ONLY between
///   canonical `work_item:<task_ref>` endpoints, with `subject == asserting_node_id` (when provided)
///   and no self-loops.
pub fn validate_two_layer_relation(
    entity_kind: Option<&str>,
    asserting_node_id: &str,
    relation: &Relation,
) -> MemoryResult<()> {
    let predicate = relation.predicate.trim();
    let subject = relation.subject.trim();
    let object = relation.object.trim();
    let is_work_item = entity_kind.map(str::trim) == Some("work_item");

    // Global invariant: evidenced_by is strictly for validated external evidence refs.
    if predicate == "evidenced_by" && is_work_item_or_task_target(object) {
        return Err(MemoryError::InvalidFile(format!(
            "evidenced_by target {object:?} is forbidden: evidenced_by is reserved for validated external evidence references (doc:<id>, immutable commit/PR URL, SHA-256 digest), never logical work_item: or task: nodes"
        )));
    }

    if is_work_item {
        if !is_work_item_predicate(predicate) {
            return Err(MemoryError::InvalidFile(format!(
                "predicate {predicate:?} is not allowed on work_item nodes; expected one of {}",
                WORK_ITEM_PREDICATES.join(", ")
            )));
        }
        let subj_ref = validate_work_item_node_id(subject)?;
        let obj_ref = validate_work_item_node_id(object)?;
        let asserting = asserting_node_id.trim();
        if !asserting.is_empty() && subj_ref.node_id() != asserting {
            return Err(MemoryError::InvalidFile(format!(
                "Layer 2 relation subject {:?} must equal asserting work_item node_id {asserting:?}",
                subj_ref.node_id()
            )));
        }
        if subj_ref.canonical == obj_ref.canonical {
            return Err(MemoryError::InvalidFile(format!(
                "self-loop relation {predicate:?} on {} is forbidden",
                subj_ref.node_id()
            )));
        }
        return Ok(());
    }

    // Semantic memory node (Layer 1).
    if is_work_item_predicate(predicate) {
        return Err(MemoryError::InvalidFile(format!(
            "Layer 2 predicate {predicate:?} is forbidden on non-work_item nodes; use `part_of` targeting `work_item:<task_ref>` for containment or task_id/secondary_refs[] for ordinary association"
        )));
    }
    validate_curated_predicate(predicate)?;
    if predicate == "part_of" && object.starts_with(WORK_ITEM_PREFIX) {
        validate_work_item_node_id(object)?;
    } else if predicate == "part_of" && is_work_item_or_task_target(object) {
        return Err(MemoryError::InvalidFile(format!(
            "part_of target {object:?} must use canonical `work_item:<task_ref>` prefix"
        )));
    }
    Ok(())
}

/// Reason a record matched a scoped work-item lookup or fallback scan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FallbackMatchReason {
    PrimaryRef,
    SecondaryRef,
    ParentRef,
    PartOfRelation,
}

/// A single record returned by [`scan_work_item_refs_page`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FallbackMatch {
    pub record: MemoryRecord,
    pub key: WorkItemKey,
    pub reasons: Vec<FallbackMatchReason>,
}

/// Pagination request for [`scan_work_item_refs_page`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FallbackPageRequest {
    pub cursor: Option<String>,
    pub page_limit: usize,
}

/// Paginated result returned by [`scan_work_item_refs_page`] (§2.4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkItemFallbackPage {
    pub items: Vec<FallbackMatch>,
    pub next_cursor: Option<String>,
    pub incomplete: bool,
}

/// Complete scoped paginated fallback scan (§2.4) discovering:
/// - primary `task_id == target.canonical_task_ref`,
/// - `metadata["artesian.v2.ext"].work_item.secondary_refs[]` containing `target` (including `> 16` refs),
/// - `metadata["artesian.v2.ext"].work_item.parent_ref == target` (overflow beyond `MAX_RELATIONS_PER_RECORD = 64`),
/// - Layer 1 `part_of` relations targeting `work_item:<target>`.
///
/// Strictly scoped to `target.resolved_scope` (matching `record.project`) and excludes
/// control/compat/evidence points and retraction tombstones.
pub fn scan_work_item_refs_page(
    records: &[MemoryRecord],
    target: &WorkItemKey,
    request: FallbackPageRequest,
) -> WorkItemFallbackPage {
    let target_node = target.node_id();
    let mut matches: Vec<FallbackMatch> = Vec::new();
    for record in records {
        if is_control_compat_or_evidence(record) || is_retraction_tombstone(record) {
            continue;
        }
        let rec_scope = record.project.as_deref().unwrap_or("");
        if rec_scope != target.resolved_scope {
            continue;
        }

        let mut reasons = Vec::new();
        if record.task_id.as_deref() == Some(target.canonical_task_ref.as_str()) {
            reasons.push(FallbackMatchReason::PrimaryRef);
        }
        if let Ok(Some(ext)) = V2Ext::from_metadata(&record.metadata)
            && let Some(wi) = ext.work_item
        {
            if wi
                .secondary_refs
                .iter()
                .any(|r| r == &target.canonical_task_ref)
            {
                reasons.push(FallbackMatchReason::SecondaryRef);
            }
            if wi.parent_ref.as_deref() == Some(target.canonical_task_ref.as_str()) {
                reasons.push(FallbackMatchReason::ParentRef);
            }
        }
        if record
            .relations
            .iter()
            .any(|rel| rel.predicate == "part_of" && rel.object == target_node)
        {
            reasons.push(FallbackMatchReason::PartOfRelation);
        }

        if !reasons.is_empty() {
            matches.push(FallbackMatch {
                record: record.clone(),
                key: target.clone(),
                reasons,
            });
        }
    }

    matches.sort_by(|a, b| a.record.id.cmp(&b.record.id));
    let start = match request.cursor.as_deref() {
        Some(cursor) => matches
            .iter()
            .position(|m| m.record.id.as_str() > cursor)
            .unwrap_or(matches.len()),
        None => 0,
    };
    let remaining = &matches[start..];
    let limit = request.page_limit.max(1);
    let incomplete = remaining.len() > limit;
    let slice_len = remaining.len().min(limit);
    let items = remaining[..slice_len].to_vec();
    let next_cursor = if incomplete {
        items.last().map(|m| m.record.id.as_str().to_string())
    } else {
        None
    };

    WorkItemFallbackPage {
        items,
        next_cursor,
        incomplete,
    }
}

/// Forward or read-time inverse Layer 2 edge for a qualified [`WorkItemKey`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComputedWorkItemEdge {
    pub key: WorkItemKey,
    pub subject: String,
    pub predicate: String,
    pub object: String,
    pub inverse: bool,
}

/// Compute outgoing Layer 2 edges and read-time inverse edges (`blocked_by`, `subtask_of`,
/// `relates_to`, `duplicated_by`, `implements`) for `target`, strictly scoped to
/// `(target.collection, target.resolved_scope)` — including overflow `parent_ref` links.
pub fn work_item_edges_for_key(
    records: &[MemoryRecord],
    target: &WorkItemKey,
) -> Vec<ComputedWorkItemEdge> {
    let target_node = target.node_id();
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    let mut push_edge = |subject: String, predicate: String, object: String, inverse: bool| {
        if seen.insert((subject.clone(), predicate.clone(), object.clone(), inverse)) {
            out.push(ComputedWorkItemEdge {
                key: target.clone(),
                subject,
                predicate,
                object,
                inverse,
            });
        }
    };

    for record in records {
        if is_control_compat_or_evidence(record)
            || is_retraction_tombstone(record)
            || !is_work_item_record(record)
        {
            continue;
        }
        if record.project.as_deref().unwrap_or("") != target.resolved_scope {
            continue;
        }

        for rel in &record.relations {
            if !is_work_item_predicate(&rel.predicate) {
                continue;
            }
            if rel.subject == target_node {
                push_edge(
                    rel.subject.clone(),
                    rel.predicate.clone(),
                    rel.object.clone(),
                    false,
                );
            } else if rel.object == target_node
                && let Some(inv) = inverse_work_item_predicate(&rel.predicate)
            {
                push_edge(
                    target_node.clone(),
                    inv.to_string(),
                    rel.subject.clone(),
                    true,
                );
            }
        }

        // Overflow parent_ref mirror beyond MAX_RELATIONS_PER_RECORD = 64.
        if let Ok(Some(ext)) = V2Ext::from_metadata(&record.metadata)
            && let Some(wi) = ext.work_item
            && let Some(parent_ref) = wi.parent_ref
        {
            let child_node = format!("{WORK_ITEM_PREFIX}{}", wi.primary_ref);
            if parent_ref == target.canonical_task_ref {
                push_edge(target_node.clone(), "parent_of".into(), child_node, false);
            } else if child_node == target_node {
                let parent_node = format!("{WORK_ITEM_PREFIX}{parent_ref}");
                push_edge(target_node.clone(), "subtask_of".into(), parent_node, true);
            }
        }
    }

    out
}

fn is_control_compat_or_evidence(record: &MemoryRecord) -> bool {
    if record.id.as_str() == "__artesian_compat" || record.node_id == "__artesian_compat" {
        return true;
    }
    if record.metadata.get("kind").map(String::as_str) == Some("artesian.compat") {
        return true;
    }
    matches!(
        record.metadata.get("entity_kind").map(String::as_str),
        Some("control" | "evidence_chunk")
    )
}

/// Explicit entity-relation edge attached to the record that asserted it.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Relation {
    pub subject: String,
    pub predicate: String,
    pub object: String,
    pub source_node_id: String,
}

impl Relation {
    pub fn new(
        subject: impl Into<String>,
        predicate: impl Into<String>,
        object: impl Into<String>,
        source_node_id: impl Into<String>,
    ) -> Self {
        Self {
            subject: subject.into(),
            predicate: predicate.into(),
            object: object.into(),
            source_node_id: source_node_id.into(),
        }
    }
}

pub fn normalize_relations(
    relations: impl IntoIterator<Item = Relation>,
    source_node_id: &str,
) -> Vec<Relation> {
    let mut seen = BTreeSet::new();
    let mut normalized = Vec::new();
    for relation in relations {
        let Some(relation) = normalize_relation(relation, source_node_id) else {
            continue;
        };
        if seen.insert(relation.clone()) {
            normalized.push(relation);
        }
        if normalized.len() >= MAX_RELATIONS_PER_RECORD {
            break;
        }
    }
    normalized
}

/// Deprecated: noisy entity terms (`LAN`, `API`, `DNS`, `Bash`, `cmd`, tags) belong in
/// `metadata["artesian.v2.ext"].entity_refs[]` via [`crate::v2_ext::extract_entity_refs`],
/// never in `relations[]`. Always returns empty.
#[deprecated(note = "use crate::v2_ext::extract_entity_refs instead of relations[] mentions edges")]
pub fn extract_entity_relations(
    _content: &str,
    _tags: &[String],
    _source_node_id: &str,
) -> Vec<Relation> {
    Vec::new()
}

/// Return the referenced node identifier when a relation endpoint explicitly targets a record
/// using the `node:<id>` prefix.
pub fn direct_target_node_id(endpoint: &str) -> Option<&str> {
    let target = endpoint.trim().strip_prefix(NODE_LINK_PREFIX)?;
    (!target.is_empty()).then_some(target)
}

/// Canonicalize a relation endpoint ID without duplicating `node:` prefixes, preserving
/// `work_item:` endpoints, and rejecting empty endpoints (`""`, `"node:"`, `"work_item:"`).
pub fn try_node_link_endpoint(node_id: &str) -> Option<String> {
    let mut current = node_id.trim();
    while let Some(rest) = current.strip_prefix(NODE_LINK_PREFIX) {
        current = rest.trim_start();
    }
    if current.is_empty() {
        return None;
    }
    if let Some(work_item_id) = current.strip_prefix(crate::task_ref::WORK_ITEM_PREFIX) {
        if work_item_id.trim().is_empty() {
            return None;
        }
        return Some(current.to_string());
    }
    Some(format!("{NODE_LINK_PREFIX}{current}"))
}

/// Format a node identifier as a direct `node:<id>` relation endpoint without double-prefixing
/// `node:` or wrapping `work_item:` endpoints. Returns an empty string for empty inputs.
pub fn node_link_endpoint(node_id: &str) -> String {
    try_node_link_endpoint(node_id).unwrap_or_default()
}

/// Build and validate a direct two-layer link relation between two nodes.
pub(crate) fn build_validated_link_relation(
    parent_source_node_id: &str,
    raw_source_node_id: &str,
    entity_kind: Option<&str>,
    is_work_item_source: bool,
    target_node_id: &str,
    predicate: &str,
    asserting_node_id: &str,
) -> crate::MemoryResult<Relation> {
    let source_endpoint = if is_work_item_source {
        raw_source_node_id.to_string()
    } else {
        node_link_endpoint(parent_source_node_id)
    };
    let target_endpoint = if is_work_item_source
        || (predicate == "part_of" && target_node_id.starts_with(crate::task_ref::WORK_ITEM_PREFIX))
        || is_work_item_predicate(predicate)
    {
        target_node_id.to_string()
    } else {
        node_link_endpoint(target_node_id)
    };
    if source_endpoint.is_empty() || target_endpoint.is_empty() {
        return Err(crate::MemoryError::InvalidFile(
            "link endpoint cannot be empty".into(),
        ));
    }
    if source_endpoint.chars().count() > MAX_ENTITY_CHARS
        || target_endpoint.chars().count() > MAX_ENTITY_CHARS
        || predicate.chars().count() > MAX_PREDICATE_CHARS
    {
        return Err(crate::MemoryError::InvalidFile(
            "link endpoint or predicate exceeds maximum length".into(),
        ));
    }
    let relation = Relation::new(
        source_endpoint,
        predicate.to_string(),
        target_endpoint,
        asserting_node_id.to_string(),
    );
    validate_two_layer_relation(entity_kind, asserting_node_id, &relation)?;
    Ok(relation)
}

/// Return both candidate `node_id` lookups for a direct `node:<id>` relation endpoint:
/// the full `node:<id>` form (used by default auto-generated IDs) and the bare `<id>` form
/// (used when a caller assigned a custom node ID).
pub fn direct_target_candidates(endpoint: &str) -> Vec<String> {
    let Some(stripped) = direct_target_node_id(endpoint) else {
        return Vec::new();
    };
    let full = endpoint.trim().to_string();
    if full == stripped {
        vec![full]
    } else {
        vec![full, stripped.to_string()]
    }
}

fn direct_target_pair(endpoint: &str) -> Option<(&str, &str)> {
    let full = endpoint.trim();
    let stripped = direct_target_node_id(full)?;
    Some((full, stripped))
}

pub fn by_entity_node_ids(records: &[MemoryRecord], entity: &str) -> Vec<String> {
    let entity = entity.trim();
    if entity.is_empty() {
        return Vec::new();
    }

    let mut seen: HashSet<&str> = HashSet::new();
    let mut node_ids = Vec::new();
    for record in records {
        for relation in &record.relations {
            if relation_mentions_entity(relation, entity)
                && seen.insert(relation.source_node_id.as_str())
            {
                node_ids.push(relation.source_node_id.clone());
                if node_ids.len() >= GRAPH_EXPANSION_LIMIT {
                    return node_ids;
                }
            }
        }
    }
    node_ids
}

fn sort_and_dedup_lists(map: &mut HashMap<&str, Vec<&str>>) {
    for list in map.values_mut() {
        if list.len() > 1 {
            list.sort_unstable();
            list.dedup();
        }
    }
}

pub fn neighbor_node_ids(records: &[MemoryRecord], node_id: &str, hops: usize) -> Vec<String> {
    if node_id.trim().is_empty() || hops == 0 {
        return Vec::new();
    }

    let hops = hops.min(MAX_GRAPH_HOPS);
    let mut source_to_entities: HashMap<&str, Vec<&str>> = HashMap::new();
    let mut entity_to_sources: HashMap<&str, Vec<&str>> = HashMap::new();
    let mut direct_edges: HashMap<&str, Vec<&str>> = HashMap::new();
    let known_nodes: HashSet<&str> = records.iter().map(|r| r.node_id.as_str()).collect();
    for record in records {
        for relation in &record.relations {
            let src = relation.source_node_id.as_str();
            for entity in [relation.subject.trim(), relation.object.trim()] {
                if entity.is_empty() {
                    continue;
                }
                source_to_entities.entry(src).or_default().push(entity);
                entity_to_sources.entry(entity).or_default().push(src);
                if let Some((full, stripped)) = direct_target_pair(entity) {
                    if known_nodes.contains(full) && full != src {
                        direct_edges.entry(src).or_default().push(full);
                        direct_edges.entry(full).or_default().push(src);
                    }
                    if stripped != full && known_nodes.contains(stripped) && stripped != src {
                        direct_edges.entry(src).or_default().push(stripped);
                        direct_edges.entry(stripped).or_default().push(src);
                    }
                }
            }
        }
    }
    sort_and_dedup_lists(&mut source_to_entities);
    sort_and_dedup_lists(&mut entity_to_sources);
    sort_and_dedup_lists(&mut direct_edges);

    let mut visited: HashSet<&str> = HashSet::new();
    visited.insert(node_id);
    let mut frontier: Vec<&str> = vec![node_id];
    let mut output = Vec::new();
    for _ in 0..hops {
        let mut next: Vec<&str> = Vec::new();
        for source in frontier {
            if let Some(targets) = direct_edges.get(source) {
                for &candidate in targets {
                    if visited.insert(candidate) {
                        output.push(candidate.to_string());
                        next.push(candidate);
                        if output.len() >= GRAPH_EXPANSION_LIMIT {
                            return output;
                        }
                    }
                }
            }
            let Some(entities) = source_to_entities.get(source) else {
                continue;
            };
            for &entity in entities {
                let Some(candidates) = entity_to_sources.get(entity) else {
                    continue;
                };
                for &candidate in candidates {
                    if visited.insert(candidate) {
                        output.push(candidate.to_string());
                        next.push(candidate);
                        if output.len() >= GRAPH_EXPANSION_LIMIT {
                            return output;
                        }
                    }
                }
            }
        }
        if next.is_empty() {
            break;
        }
        frontier = next;
    }
    output
}

pub fn records_by_node_ids(records: &[MemoryRecord], node_ids: Vec<String>) -> Vec<MemoryRecord> {
    if node_ids.is_empty() || records.is_empty() {
        return Vec::new();
    }
    let mut matched: HashMap<&str, Option<usize>> = HashMap::with_capacity(node_ids.len());
    for id in &node_ids {
        matched.entry(id.as_str()).or_insert(None);
    }
    let mut remaining = matched.len();
    for (idx, record) in records.iter().enumerate() {
        if let Some(slot) = matched.get_mut(record.node_id.as_str())
            && slot.is_none()
        {
            *slot = Some(idx);
            remaining -= 1;
            if remaining == 0 {
                break;
            }
        }
        if record.id.as_str() != record.node_id.as_str()
            && let Some(slot) = matched.get_mut(record.id.as_str())
            && slot.is_none()
        {
            *slot = Some(idx);
            remaining -= 1;
            if remaining == 0 {
                break;
            }
        }
    }
    node_ids
        .iter()
        .filter_map(|node_id| {
            matched
                .get(node_id.as_str())
                .copied()
                .flatten()
                .map(|idx| records[idx].clone())
        })
        .collect()
}

pub fn is_retraction_tombstone(record: &MemoryRecord) -> bool {
    record.node_id.starts_with("retract:")
        || record.source.as_deref() == Some("artesian.retract")
        || record.metadata.contains_key("retracted_node_id")
        || is_retraction_tombstone_content(&record.content)
}

fn is_retraction_tombstone_content(content: &str) -> bool {
    let trimmed = content.trim_start();
    if trimmed.starts_with("retract:") {
        return true;
    }
    trimmed.strip_prefix("Memory node:").is_some_and(|rest| {
        rest.split_once(' ')
            .is_some_and(|(_, tail)| tail.starts_with("was retracted"))
    })
}

/// Qualified identity + revision generation key for graph traversal deduplication.
pub(crate) type GraphNodeKey = (
    Option<String>,
    Option<String>,
    Option<String>,
    Option<String>,
    Option<String>,
    Option<String>,
    String,
    String,
);

pub(crate) fn graph_node_key(record: &MemoryRecord) -> GraphNodeKey {
    (
        record.project.clone(),
        record.scope.map(|scope| scope.as_str().to_string()),
        record.agent_id.clone(),
        record.session_id.clone(),
        record.task_id.clone(),
        record.user_id.clone(),
        record.node_id.clone(),
        record
            .metadata
            .get(crate::revision::GROUP)
            .cloned()
            .unwrap_or_else(|| record.id.to_string()),
    )
}

pub fn expand_hits_with_neighbors<'a, B: MemoryBackend + ?Sized>(
    backend: &'a B,
    hits: Vec<SearchHit>,
    hops: usize,
) -> BoxFuture<'a, MemoryResult<Vec<SearchHit>>> {
    expand_matching_neighbors(backend, hits, hops, None, |record| {
        record.is_memory_entity() && !is_retraction_tombstone(record)
    })
}

/// Expand seeded search hits while retaining the recall query's project, owner and lifecycle filters.
/// By default, excludes `work_item` hops so large epics never flood unrelated semantic recalls.
pub fn expand_scoped_neighbors<'a, B: MemoryBackend + ?Sized>(
    backend: &'a B,
    hits: Vec<SearchHit>,
    hops: usize,
    query: &'a crate::MemoryQuery,
) -> BoxFuture<'a, MemoryResult<Vec<SearchHit>>> {
    expand_scoped_neighbors_with_options(backend, hits, hops, query, false)
}

/// Like [`expand_scoped_neighbors`], with explicit opt-in for traversing `work_item` nodes.
pub fn expand_scoped_neighbors_with_options<'a, B: MemoryBackend + ?Sized>(
    backend: &'a B,
    hits: Vec<SearchHit>,
    hops: usize,
    query: &'a crate::MemoryQuery,
    include_work_items: bool,
) -> BoxFuture<'a, MemoryResult<Vec<SearchHit>>> {
    let allow_history = query.include_history || !query.latest_only;
    let allow_retracted = allow_history || query.include_archived || query.include_retracted;
    expand_matching_neighbors(backend, hits, hops, Some(query), move |record| {
        let session_ok =
            crate::query_requests_session_records(query) || !crate::is_session_record(record);
        let tombstone_ok = allow_retracted || !is_retraction_tombstone(record);
        let entity_ok =
            record.is_memory_entity() || (include_work_items && is_work_item_record(record));
        query.record_matches_history(record)
            && session_ok
            && tombstone_ok
            && entity_ok
            && crate::files::matches_tenancy_with_work_items(record, query, include_work_items)
            && query.matches_tags(&record.tags)
            && query.matches_record_kind(record)
    })
}

fn expand_matching_neighbors<'a, B: MemoryBackend + ?Sized>(
    backend: &'a B,
    hits: Vec<SearchHit>,
    hops: usize,
    scope_query: Option<&'a crate::MemoryQuery>,
    eligible: impl Fn(&MemoryRecord) -> bool + Send + 'a,
) -> BoxFuture<'a, MemoryResult<Vec<SearchHit>>> {
    async move {
        let mut seen: BTreeSet<GraphNodeKey> =
            hits.iter().map(|hit| graph_node_key(&hit.record)).collect();
        let min_direct = hits
            .iter()
            .map(|hit| hit.score)
            .filter(|score| score.is_finite() && *score > 0.0)
            .fold(f32::INFINITY, f32::min);
        let min_direct = if min_direct.is_finite() {
            min_direct
        } else {
            1.0
        };
        let max_direct = hits
            .iter()
            .map(|hit| hit.score)
            .filter(|score| score.is_finite() && *score > 0.0)
            .fold(0.0_f32, f32::max);
        let seed_count = hits.len();
        let mut expanded = hits;
        let mut appended = 0usize;
        for i in 0..seed_count {
            let seed_score = expanded[i].score;
            let neighbors = match scope_query {
                Some(query) => {
                    backend
                        .neighbors_scoped(&expanded[i].record, hops, query)
                        .await?
                }
                None => {
                    backend
                        .neighbors_for_record(&expanded[i].record, hops)
                        .await?
                }
            };
            for mut record in neighbors {
                if eligible(&record) && seen.insert(graph_node_key(&record)) {
                    if scope_query.is_some_and(|query| !query.with_annotations) {
                        crate::v2_ext::strip_annotations_from_metadata(&mut record.metadata);
                    }
                    let seed_ratio =
                        if max_direct > 0.0 && seed_score.is_finite() && seed_score > 0.0 {
                            (seed_score / max_direct).clamp(0.0, 1.0)
                        } else {
                            0.5
                        };
                    // Bounded secondary rank strictly in (0.0, min_direct): below direct hits, above dropped.
                    let decay = 1.0 / (1.0 + appended as f32 * 0.05);
                    let score = (min_direct * 0.5) * (0.5 + 0.5 * seed_ratio) * decay;
                    expanded.push(SearchHit {
                        record,
                        score,
                        source: SearchSource::Keyword,
                        telemetry: Default::default(),
                    });
                    appended += 1;
                    if appended >= GRAPH_EXPANSION_LIMIT {
                        return Ok(expanded);
                    }
                }
            }
        }
        Ok(expanded)
    }
    .boxed()
}

fn normalize_relation(relation: Relation, source_node_id: &str) -> Option<Relation> {
    let subject = bounded_trim(relation.subject, MAX_ENTITY_CHARS);
    let predicate = bounded_trim(relation.predicate, MAX_PREDICATE_CHARS);
    let object = bounded_trim(relation.object, MAX_ENTITY_CHARS);
    let source_node_id = bounded_trim(source_node_id.to_string(), MAX_ENTITY_CHARS);
    if subject.is_empty() || predicate.is_empty() || object.is_empty() || source_node_id.is_empty()
    {
        return None;
    }
    Some(Relation {
        subject,
        predicate,
        object,
        source_node_id,
    })
}

fn bounded_trim(value: String, max_chars: usize) -> String {
    value.trim().chars().take(max_chars).collect()
}

fn relation_mentions_entity(relation: &Relation, entity: &str) -> bool {
    relation.subject == entity || relation.object == entity
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MemoryId, MemoryTier, StoreMemory};
    use std::collections::BTreeMap;

    struct StubBackend(Vec<MemoryRecord>);

    impl MemoryBackend for StubBackend {
        fn find(&self, _query: crate::MemoryQuery) -> BoxFuture<'_, MemoryResult<Vec<SearchHit>>> {
            async { Ok(Vec::new()) }.boxed()
        }
        fn store(&self, _memory: StoreMemory) -> BoxFuture<'_, MemoryResult<MemoryRecord>> {
            async { Err(crate::MemoryError::BackendUnavailable("stub".into())) }.boxed()
        }
        fn get_node(&self, _node_id: &str) -> BoxFuture<'_, MemoryResult<Option<MemoryRecord>>> {
            async { Ok(None) }.boxed()
        }
        fn neighbors_for_record(
            &self,
            _record: &MemoryRecord,
            _hops: usize,
        ) -> BoxFuture<'_, MemoryResult<Vec<MemoryRecord>>> {
            let records = self.0.clone();
            async move { Ok(records) }.boxed()
        }
        fn neighbors_scoped<'a>(
            &'a self,
            record: &'a MemoryRecord,
            hops: usize,
            _query: &'a crate::MemoryQuery,
        ) -> BoxFuture<'a, MemoryResult<Vec<MemoryRecord>>> {
            self.neighbors_for_record(record, hops)
        }
    }

    fn make_record(
        id: &str,
        node_id: &str,
        project: &str,
        generation: Option<&str>,
    ) -> MemoryRecord {
        let mut record = MemoryRecord::new(
            MemoryId::new(id),
            node_id,
            format!("body {id}"),
            vec![],
            BTreeMap::new(),
            MemoryTier::L1Atom,
        );
        record.project = Some(project.into());
        if let Some(generation) = generation {
            record
                .metadata
                .insert(crate::revision::GROUP.into(), generation.into());
        }
        record
    }

    #[tokio::test]
    async fn expand_scoped_neighbors_excludes_tombstones_assigns_secondary_score_and_dedups_by_qualified_gen()
     {
        let seed = make_record("seed-id", "node:seed", "proj-a", Some("g1"));
        let tombstone = make_record("tomb-id", "retract:node:old", "proj-a", Some("g1"));
        let neighbor_g1 = make_record("n-g1", "node:same", "proj-a", Some("g1"));
        let neighbor_g2 = make_record("n-g2", "node:same", "proj-a", Some("g2"));
        let neighbor_dup = make_record("n-g1-dup", "node:same", "proj-a", Some("g1"));
        let backend = StubBackend(vec![tombstone, neighbor_g1, neighbor_g2, neighbor_dup]);

        let query = crate::MemoryQuery::new("test").with_project("proj-a");
        let expanded =
            expand_scoped_neighbors(&backend, vec![SearchHit::keyword(seed, 0.8)], 1, &query)
                .await
                .unwrap();

        assert_eq!(expanded.len(), 3, "tombstone & dup excluded, g1 & g2 kept");
        assert_eq!(expanded[0].record.id.as_str(), "seed-id");
        assert_eq!(expanded[1].record.id.as_str(), "n-g1");
        assert_eq!(expanded[2].record.id.as_str(), "n-g2");
        assert!(expanded[1].score > 0.0 && expanded[1].score < expanded[0].score);
        assert!(expanded[2].score > 0.0 && expanded[2].score < expanded[1].score);
    }

    #[test]
    fn curated_predicates_entity_refs_and_cap_64() {
        assert_eq!(MAX_RELATIONS_PER_RECORD, 64);
        assert_eq!(CURATED_PREDICATES.len(), 8);
        for pred in [
            "supersedes",
            "contradicts",
            "corroborates",
            "extends",
            "complements",
            "derived_from",
            "evidenced_by",
            "part_of",
        ] {
            assert!(is_curated_predicate(pred), "{pred} must be curated");
            assert!(validate_curated_predicate(pred).is_ok());
        }
        for bad in ["mentions", "revision_of", "supersedes_context", "rel"] {
            assert!(!is_curated_predicate(bad));
            assert!(validate_curated_predicate(bad).is_err());
        }

        // Legacy custom predicates are preserved untouched on normalize_relations.
        let legacy = vec![Relation::new("n1", "legacy_custom", "target", "n1")];
        assert_eq!(normalize_relations(legacy.clone(), "n1"), legacy);

        // Noisy acronyms / tags never become mentions edges in relations[].
        #[allow(deprecated)]
        let extracted = extract_entity_relations(
            "Check LAN, API, DNS, Bash, and cmd settings.",
            &["infra".into(), "ops".into()],
            "node:1",
        );
        assert!(extracted.is_empty());

        let refs = crate::v2_ext::extract_entity_refs(
            "Check LAN, API, DNS, Bash, and cmd settings.",
            &["infra".into(), "ops".into()],
        );
        for expected in ["API", "DNS", "LAN", "infra", "ops"] {
            assert!(
                refs.contains(&expected.to_string()),
                "missing {expected} in {refs:?}"
            );
        }

        // Cap raised from 16 to 64.
        let many: Vec<Relation> = (0..80)
            .map(|i| Relation::new("node:src", "extends", format!("node:t{i}"), "node:src"))
            .collect();
        assert_eq!(normalize_relations(many, "node:src").len(), 64);

        // Both full and node:-stripped candidates are resolved.
        assert_eq!(
            direct_target_candidates("node:custom-c"),
            vec!["node:custom-c".to_string(), "custom-c".to_string()]
        );
    }

    #[tokio::test]
    async fn expand_scoped_neighbors_excludes_t4_and_superseded_by_default() {
        let dir = artesian_test_support::TempDir::new("graph-latest-only");
        let backend = crate::FilesBackend::new(dir.path()).with_track_access(false);

        let mut seed = crate::StoreMemory::atom("seed memory");
        seed.node_id = Some("node:seed".into());
        seed.project = Some("proj".into());
        seed.relations.push(Relation::new(
            "node:seed",
            "extends",
            "node:old-t4",
            "node:seed",
        ));
        seed.relations.push(Relation::new(
            "node:seed",
            "extends",
            "node:superseded",
            "node:seed",
        ));
        seed.relations.push(Relation::new(
            "node:seed",
            "extends",
            "node:current",
            "node:seed",
        ));
        let seed_rec = backend.store(seed).await.unwrap();

        let mut t4 = crate::StoreMemory::atom("low trust neighbor");
        t4.node_id = Some("node:old-t4".into());
        t4.project = Some("proj".into());
        t4.metadata
            .insert(crate::v2_ext::TRUST_TIER_METADATA_KEY.into(), "T4".into());
        backend.store(t4).await.unwrap();

        let mut superseded = crate::StoreMemory::atom("superseded neighbor");
        superseded.node_id = Some("node:superseded".into());
        superseded.project = Some("proj".into());
        superseded.metadata.insert(
            crate::v2_ext::LIFECYCLE_STATE_METADATA_KEY.into(),
            "superseded".into(),
        );
        backend.store(superseded).await.unwrap();

        let mut current = crate::StoreMemory::atom("current neighbor");
        current.node_id = Some("node:current".into());
        current.project = Some("proj".into());
        backend.store(current).await.unwrap();

        let query = crate::MemoryQuery::new("seed").with_project("proj");
        let expanded =
            expand_scoped_neighbors(&backend, vec![SearchHit::keyword(seed_rec, 1.0)], 1, &query)
                .await
                .unwrap();
        let nodes: Vec<&str> = expanded.iter().map(|h| h.record.node_id.as_str()).collect();
        assert!(nodes.contains(&"node:current"));
        assert!(!nodes.contains(&"node:old-t4"));
        assert!(!nodes.contains(&"node:superseded"));
    }
}
