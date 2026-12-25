// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, BTreeSet};

use futures_util::{FutureExt, future::BoxFuture};
use serde::{Deserialize, Serialize};

use crate::{
    MemoryBackend, MemoryRecord, MemoryResult, SearchHit, SearchSource, entity::extract_entities,
};

pub const DEFAULT_GRAPH_HOPS: usize = 1;
pub const MAX_GRAPH_HOPS: usize = 3;
pub const MAX_RELATIONS_PER_RECORD: usize = 16;
#[deprecated(note = "graph traversal now uses indexed entity queries without a 512-point scan cap")]
pub const GRAPH_SCAN_LIMIT: usize = 512;
pub const GRAPH_EXPANSION_LIMIT: usize = 64;
pub const NODE_LINK_PREFIX: &str = "node:";
pub const MAX_ENTITY_CHARS: usize = 128;
pub const MAX_PREDICATE_CHARS: usize = 64;
const EXTRACTED_RELATION_LIMIT: usize = 8;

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

pub fn extract_entity_relations(
    content: &str,
    tags: &[String],
    source_node_id: &str,
) -> Vec<Relation> {
    let mut entities = tags.to_vec();
    entities.extend(extract_entities(content));
    entities.sort();
    entities.dedup();
    normalize_relations(
        entities
            .into_iter()
            .take(EXTRACTED_RELATION_LIMIT)
            .map(|entity| Relation::new(source_node_id, "mentions", entity, source_node_id)),
        source_node_id,
    )
}

/// Return the referenced node identifier when a relation endpoint explicitly targets a record
/// using the `node:<id>` prefix.
pub fn direct_target_node_id(endpoint: &str) -> Option<&str> {
    let target = endpoint.trim().strip_prefix(NODE_LINK_PREFIX)?;
    (!target.is_empty()).then_some(target)
}

/// Format a node identifier as a direct `node:<id>` relation endpoint without double-prefixing
/// node IDs that already start with `node:`.
pub fn node_link_endpoint(node_id: &str) -> String {
    let trimmed = node_id.trim();
    if trimmed.starts_with(NODE_LINK_PREFIX) {
        trimmed.to_string()
    } else {
        format!("{NODE_LINK_PREFIX}{trimmed}")
    }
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

pub fn by_entity_node_ids(records: &[MemoryRecord], entity: &str) -> Vec<String> {
    let entity = entity.trim();
    if entity.is_empty() {
        return Vec::new();
    }

    let mut seen = BTreeSet::new();
    let mut node_ids = Vec::new();
    for record in records {
        for relation in &record.relations {
            if relation_mentions_entity(relation, entity)
                && seen.insert(relation.source_node_id.clone())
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

pub fn neighbor_node_ids(records: &[MemoryRecord], node_id: &str, hops: usize) -> Vec<String> {
    if node_id.trim().is_empty() || hops == 0 {
        return Vec::new();
    }

    let hops = hops.min(MAX_GRAPH_HOPS);
    let mut source_to_entities: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut entity_to_sources: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut direct_edges: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let known_nodes: BTreeSet<String> = records.iter().map(|r| r.node_id.clone()).collect();
    for record in records {
        for relation in &record.relations {
            for entity in relation_entities(relation) {
                push_unique(
                    source_to_entities
                        .entry(relation.source_node_id.clone())
                        .or_default(),
                    entity.clone(),
                );
                push_unique(
                    entity_to_sources.entry(entity.clone()).or_default(),
                    relation.source_node_id.clone(),
                );
                for target in direct_target_candidates(&entity) {
                    if known_nodes.contains(&target) && target != relation.source_node_id {
                        push_unique(
                            direct_edges
                                .entry(relation.source_node_id.clone())
                                .or_default(),
                            target.clone(),
                        );
                        push_unique(
                            direct_edges.entry(target).or_default(),
                            relation.source_node_id.clone(),
                        );
                    }
                }
            }
        }
    }

    let mut visited = BTreeSet::from([node_id.to_string()]);
    let mut frontier = vec![node_id.to_string()];
    let mut output = Vec::new();
    for _ in 0..hops {
        let mut next = Vec::new();
        for source in frontier {
            if let Some(targets) = direct_edges.get(&source) {
                for candidate in targets {
                    if visited.insert(candidate.clone()) {
                        output.push(candidate.clone());
                        next.push(candidate.clone());
                        if output.len() >= GRAPH_EXPANSION_LIMIT {
                            return output;
                        }
                    }
                }
            }
            let Some(entities) = source_to_entities.get(&source) else {
                continue;
            };
            for entity in entities {
                let Some(candidates) = entity_to_sources.get(entity) else {
                    continue;
                };
                for candidate in candidates {
                    if visited.insert(candidate.clone()) {
                        output.push(candidate.clone());
                        next.push(candidate.clone());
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
    node_ids
        .into_iter()
        .filter_map(|node_id| {
            records
                .iter()
                .find(|record| record.node_id == node_id || record.id.as_str() == node_id)
                .cloned()
        })
        .collect()
}

pub fn is_retraction_tombstone(record: &MemoryRecord) -> bool {
    record.node_id.starts_with("retract:")
        || record.source.as_deref() == Some("artesian.retract")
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
pub fn expand_scoped_neighbors<'a, B: MemoryBackend + ?Sized>(
    backend: &'a B,
    hits: Vec<SearchHit>,
    hops: usize,
    query: &'a crate::MemoryQuery,
) -> BoxFuture<'a, MemoryResult<Vec<SearchHit>>> {
    let allow_retracted = query.include_archived || query.include_retracted;
    expand_matching_neighbors(backend, hits, hops, Some(query), move |record| {
        let state_ok = match record.state {
            crate::MemoryState::Active => true,
            crate::MemoryState::Archived => query.include_archived,
            crate::MemoryState::Retracted => allow_retracted,
        };
        let session_ok =
            crate::query_requests_session_records(query) || !crate::is_session_record(record);
        let tombstone_ok = allow_retracted || !is_retraction_tombstone(record);
        state_ok
            && session_ok
            && tombstone_ok
            && record.is_memory_entity()
            && crate::files::matches_tenancy(record, query)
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
        let mut seen: BTreeSet<GraphNodeKey> = hits
            .iter()
            .map(|hit| graph_node_key(&hit.record))
            .collect();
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
            for record in neighbors {
                if eligible(&record) && seen.insert(graph_node_key(&record)) {
                    let seed_ratio = if max_direct > 0.0 && seed_score.is_finite() && seed_score > 0.0
                    {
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

fn relation_entities(relation: &Relation) -> [String; 2] {
    [relation.subject.clone(), relation.object.clone()]
}

fn push_unique(values: &mut Vec<String>, value: String) {
    if !values.contains(&value) {
        values.push(value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MemoryId, MemoryTier, StoreMemory};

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
    }

    fn make_record(id: &str, node_id: &str, project: &str, generation: Option<&str>) -> MemoryRecord {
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
    async fn expand_scoped_neighbors_excludes_tombstones_assigns_secondary_score_and_dedups_by_qualified_gen() {
        let seed = make_record("seed-id", "node:seed", "proj-a", Some("g1"));
        let tombstone = make_record("tomb-id", "retract:node:old", "proj-a", Some("g1"));
        let neighbor_g1 = make_record("n-g1", "node:same", "proj-a", Some("g1"));
        let neighbor_g2 = make_record("n-g2", "node:same", "proj-a", Some("g2"));
        let neighbor_dup = make_record("n-g1-dup", "node:same", "proj-a", Some("g1"));
        let backend = StubBackend(vec![tombstone, neighbor_g1, neighbor_g2, neighbor_dup]);

        let query = crate::MemoryQuery::new("test").with_project("proj-a");
        let expanded = expand_scoped_neighbors(
            &backend,
            vec![SearchHit::keyword(seed, 0.8)],
            1,
            &query,
        )
        .await
        .unwrap();

        assert_eq!(expanded.len(), 3, "tombstone & dup excluded, g1 & g2 kept");
        assert_eq!(expanded[0].record.id.as_str(), "seed-id");
        assert_eq!(expanded[1].record.id.as_str(), "n-g1");
        assert_eq!(expanded[2].record.id.as_str(), "n-g2");
        assert!(expanded[1].score > 0.0 && expanded[1].score < expanded[0].score);
        assert!(expanded[2].score > 0.0 && expanded[2].score < expanded[1].score);
    }
}
