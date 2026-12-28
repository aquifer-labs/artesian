// SPDX-License-Identifier: Apache-2.0

use std::{cmp::Reverse, collections::BTreeMap, sync::Arc};

use futures_util::{FutureExt, future::BoxFuture};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{MemoryResult, SHARED_PROJECT, SearchHit, goal::GoalEvidence};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Distance {
    Cosine,
    Dot,
    Euclidean,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum FilterValue {
    String(String),
    Number(f64),
    Bool(bool),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RangeFilter {
    pub field: String,
    pub gte: Option<f64>,
    pub gt: Option<f64>,
    pub lte: Option<f64>,
    pub lt: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "kebab-case")]
pub enum FilterCondition {
    Eq {
        field: String,
        value: FilterValue,
    },
    In {
        field: String,
        values: Vec<FilterValue>,
    },
    Range(RangeFilter),
    Exists {
        field: String,
    },
    /// Nested boolean group evaluated as a single condition (e.g. an OR group ANDed in `must`).
    Nested(Filter),
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Filter {
    pub must: Vec<FilterCondition>,
    pub should: Vec<FilterCondition>,
    pub must_not: Vec<FilterCondition>,
}

impl Filter {
    pub fn node_id(node_id: impl Into<String>) -> Self {
        let mut filter = Self::default();
        filter.must_eq("node_id", node_id);
        filter
    }

    pub fn must_eq(&mut self, field: impl Into<String>, value: impl Into<String>) {
        self.must.push(FilterCondition::Eq {
            field: field.into(),
            value: FilterValue::String(value.into()),
        });
    }

    pub fn project_union(project: &str) -> Self {
        let mut filter = Self::default();
        filter.add_project_union(project);
        filter
    }

    pub fn add_project_union(&mut self, project: &str) {
        if project.contains('/') {
            let Ok(scope) = crate::ResolvedScope::parse(project) else {
                self.must_eq("tenant_partition", "");
                return;
            };
            let Some(boundary) = &scope.boundary_id else {
                self.must_eq("tenant_partition", "");
                return;
            };
            let namespaces = scope
                .readable_namespaces()
                .map(|namespace| FilterValue::String(namespace.to_owned()))
                .collect();
            self.must.push(FilterCondition::In {
                field: "namespace_path".into(),
                values: namespaces,
            });
            self.must_eq("tenant_partition", boundary);
            self.must_eq("user_id", scope.owner);
            self.must.push(FilterCondition::In {
                field: "entity_kind".into(),
                values: ["memory", "okf_concept"]
                    .map(|kind| FilterValue::String(kind.into()))
                    .into(),
            });
            return;
        }
        let project = project.trim();
        let project = if project.is_empty() {
            SHARED_PROJECT
        } else {
            project
        };
        let mut union = Self::default();
        union.should.push(FilterCondition::Eq {
            field: "project".to_string(),
            value: FilterValue::String(project.to_string()),
        });
        if project != SHARED_PROJECT {
            union.should.push(FilterCondition::Eq {
                field: "project".to_string(),
                value: FilterValue::String(SHARED_PROJECT.to_string()),
            });
        }
        union.should.push(FilterCondition::Exists {
            field: "project".to_string(),
        });
        self.must.push(FilterCondition::Nested(union));
    }

    pub fn is_empty(&self) -> bool {
        self.must.is_empty() && self.should.is_empty() && self.must_not.is_empty()
    }
}

/// The `must` string-equality conditions of a filter, as `(field, value)` pairs.
///
/// Adapters push these into their native filter / SQL `WHERE` so equality lookups use an
/// index and return **all** matching rows (e.g. every sibling chunk of a parent), rather
/// than scanning the first N rows. `payload_matches_filter` still runs as the
/// full-correctness backstop for any conditions not pushed down. Shared so every vector
/// backend treats filter-only retrieval identically. Tag equality tests array membership.
#[cfg(any(test, feature = "sqlite-vec", feature = "pgvector"))]
pub(crate) fn must_string_eq(filter: &Filter) -> Vec<(&str, &str)> {
    filter
        .must
        .iter()
        .filter_map(|condition| match condition {
            FilterCondition::Eq {
                field,
                value: FilterValue::String(value),
            } if field != "tags" => Some((field.as_str(), value.as_str())),
            _ => None,
        })
        .collect()
}

#[cfg(any(feature = "sqlite-vec", feature = "pgvector"))]
pub(crate) fn has_node_selector(filter: &Filter) -> bool {
    filter.must.iter().any(|condition| {
        matches!(
            condition,
            FilterCondition::Eq { field, value: FilterValue::String(_) }
                if matches!(field.as_str(), "node_id" | "metadata.parent_node")
        )
    })
}

/// Each condition requires one of the returned strings, and all conditions must match.
/// Non-string tag filters are left for the generic payload matcher.
#[cfg(any(feature = "sqlite-vec", feature = "pgvector"))]
pub(crate) fn tag_groups(filter: &Filter) -> impl Iterator<Item = Vec<&str>> {
    filter.must.iter().filter_map(|condition| match condition {
        FilterCondition::Eq {
            field,
            value: FilterValue::String(tag),
        } if field == "tags" => Some(vec![tag.as_str()]),
        FilterCondition::In { field, values } if field == "tags" => values
            .iter()
            .map(|value| match value {
                FilterValue::String(tag) => Some(tag.as_str()),
                _ => None,
            })
            .collect(),
        _ => None,
    })
}

/// Whether a payload field is a safe dotted identifier (ASCII alphanumeric, `_`, `.`),
/// so it can be interpolated into an engine-specific path/index without injection risk.
pub(crate) fn is_safe_field_path(field: &str) -> bool {
    !field.is_empty()
        && field
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
}

/// Storage format for embedding vectors.
///
/// `Int8` stores each dimension as a signed 8-bit integer (symmetric scalar quantization to
/// the range `[−127, 127]`). This cuts the per-vector storage footprint by 4× vs `Float32`
/// with a modest, measurable recall cost — inspired by the LEANN computable-embedding approach
/// (arXiv: LEANN, SIGMOD 2024). The actual savings are honest: 4× per vector stored, not the
/// 97% LEANN claims (which comes from graph-based recomputation we do not implement here).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum VectorQuantization {
    /// Standard 32-bit float (4 bytes/dim). The default.
    #[default]
    Float32,
    /// Signed 8-bit integer (1 byte/dim). 4× storage reduction; slight recall cost.
    Int8,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorCollection {
    pub name: String,
    pub dimensions: usize,
    pub distance: Distance,
    /// Embedding quantization for this collection. Defaults to `Float32`.
    pub quantization: VectorQuantization,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PayloadIndex {
    pub field: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorPoint {
    pub id: String,
    pub vector: Vec<f32>,
    pub payload: Value,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorSearchSource {
    Keyword,
    Vector,
    Hybrid,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VectorSearch {
    pub vector: Option<Vec<f32>>,
    pub text: Option<String>,
    pub filter: Filter,
    pub limit: usize,
    pub source: VectorSearchSource,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorSearchHit {
    pub point: VectorPoint,
    pub score: f32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VectorStoreCapabilities {
    pub supports_server_side_hybrid: bool,
    pub supports_sparse: bool,
}

/// Engine-agnostic vector persistence contract.
///
/// `VectorStore` owns only collection/index management and normalized point search. Embedding,
/// memory tiering, payload schema, and RRF stay in `VectorMemoryBackend`, so engine adapters do
/// not leak backend-specific behavior into Artesian's memory model.
///
/// ```
/// # use futures_util::{future::BoxFuture, FutureExt};
/// # use aquifer::{
/// #     Distance, Filter, MemoryResult, PayloadIndex, VectorCollection, VectorPoint,
/// #     VectorSearch, VectorSearchHit, VectorStore, VectorStoreCapabilities,
/// # };
/// # struct NoopStore;
/// # impl VectorStore for NoopStore {
/// #     fn ensure_collection(&self, _: VectorCollection) -> BoxFuture<'_, MemoryResult<()>> {
/// #         async { Ok(()) }.boxed()
/// #     }
/// #     fn ensure_payload_index(&self, _: &str, _: PayloadIndex) -> BoxFuture<'_, MemoryResult<()>> {
/// #         async { Ok(()) }.boxed()
/// #     }
/// #     fn upsert(&self, _: &str, _: Vec<VectorPoint>) -> BoxFuture<'_, MemoryResult<()>> {
/// #         async { Ok(()) }.boxed()
/// #     }
/// #     fn search(&self, _: &str, _: VectorSearch) -> BoxFuture<'_, MemoryResult<Vec<VectorSearchHit>>> {
/// #         async { Ok(Vec::new()) }.boxed()
/// #     }
/// #     fn get(&self, _: &str, _: &str) -> BoxFuture<'_, MemoryResult<Option<VectorPoint>>> {
/// #         async { Ok(None) }.boxed()
/// #     }
/// #     fn capabilities(&self) -> VectorStoreCapabilities {
/// #         VectorStoreCapabilities::default()
/// #     }
/// # }
/// let store = NoopStore;
/// assert!(!store.capabilities().supports_server_side_hybrid);
/// ```
pub trait VectorStore: Send + Sync {
    /// Return the control transport for this exact collection, when supported.
    fn control_journal(&self, _collection: &str) -> Option<crate::control::ControlJournal> {
        None
    }

    /// Check for an existing data collection without initializing it.
    fn collection_present(&self, _collection: &str) -> BoxFuture<'_, MemoryResult<bool>> {
        async { Ok(true) }.boxed()
    }

    /// List collection names currently present in this store.
    fn list_collections(&self) -> BoxFuture<'_, MemoryResult<Vec<String>>> {
        async { Ok(Vec::new()) }.boxed()
    }

    /// Return the unnamed vector dimensionality configured for an existing collection, if known.
    fn collection_vector_size(
        &self,
        _collection: &str,
    ) -> BoxFuture<'_, MemoryResult<Option<usize>>> {
        async { Ok(None) }.boxed()
    }

    fn ensure_collection(&self, collection: VectorCollection) -> BoxFuture<'_, MemoryResult<()>>;

    fn ensure_payload_index(
        &self,
        collection: &str,
        index: PayloadIndex,
    ) -> BoxFuture<'_, MemoryResult<()>>;

    /// Ensure multiple payload indexes exist in one call.
    ///
    /// Backends that can inspect existing schema in a single RPC (e.g. Qdrant) override this to
    /// create only missing indexes instead of issuing one RPC per field.
    fn ensure_payload_indexes<'a>(
        &'a self,
        collection: &'a str,
        indexes: &'a [PayloadIndex],
    ) -> BoxFuture<'a, MemoryResult<()>> {
        async move {
            for index in indexes {
                self.ensure_payload_index(collection, index.clone()).await?;
            }
            Ok(())
        }
        .boxed()
    }

    fn upsert(&self, collection: &str, points: Vec<VectorPoint>)
    -> BoxFuture<'_, MemoryResult<()>>;

    /// Insert native revision rows without replacing an existing point.
    fn insert_revision_points(
        &self,
        _collection: &str,
        _points: Vec<VectorPoint>,
    ) -> BoxFuture<'_, MemoryResult<()>> {
        async {
            Err(crate::MemoryError::Backend(
                "revision insertion is unavailable".into(),
            ))
        }
        .boxed()
    }

    /// Update a point's lifecycle and revision metadata only while its previously
    /// observed lifecycle still matches. The caller verifies the observed result.
    fn compare_revision_state(
        &self,
        _collection: &str,
        _id: &str,
        _expected: crate::MemoryState,
        _staged: bool,
        _replacement: serde_json::Value,
    ) -> BoxFuture<'_, MemoryResult<()>> {
        async {
            Err(crate::MemoryError::Backend(
                "revision projection is unavailable".into(),
            ))
        }
        .boxed()
    }

    /// Increment utility on an exact point without replacing its lifecycle.
    fn record_revision_usefulness(
        &self,
        _collection: &str,
        _id: &str,
    ) -> BoxFuture<'_, MemoryResult<()>> {
        async {
            Err(crate::MemoryError::Backend(
                "revision utility tracking is unavailable".into(),
            ))
        }
        .boxed()
    }

    /// Upsert points without waiting for the index to finish building.
    ///
    /// The default implementation delegates to `upsert` (with wait), which is correct for all
    /// in-process backends (Files, SQLite-vec). Qdrant overrides this to use `wait=false`.
    fn upsert_no_wait(
        &self,
        collection: &str,
        points: Vec<VectorPoint>,
    ) -> BoxFuture<'_, MemoryResult<()>> {
        self.upsert(collection, points)
    }

    /// Persist access signals for returned hits. Backends with conditional payload updates can
    /// override this default to avoid replacing a point or its vector during a recall.
    fn record_access<'a>(
        &'a self,
        collection: &'a str,
        hits: &'a [SearchHit],
        at: chrono::DateTime<chrono::Utc>,
    ) -> BoxFuture<'a, MemoryResult<()>> {
        async move {
            let mut points = Vec::with_capacity(hits.len());
            for hit in hits {
                if let Ok(Some(mut point)) = self.get(collection, hit.record.id.as_str()).await
                    && let Some(fields) = point.payload.as_object_mut()
                {
                    let count = fields
                        .get("access_count")
                        .and_then(Value::as_u64)
                        .and_then(|n| u32::try_from(n).ok())
                        .unwrap_or(hit.record.access_count);
                    let previous = fields
                        .get("last_access")
                        .and_then(Value::as_str)
                        .and_then(|s| s.parse::<chrono::DateTime<chrono::Utc>>().ok());
                    fields.insert("access_count".into(), count.saturating_add(1).into());
                    fields.insert(
                        "last_access".into(),
                        serde_json::to_value(previous.map_or(at, |last| last.max(at)))?,
                    );
                    points.push(point);
                }
            }
            if !points.is_empty() {
                self.upsert_no_wait(collection, points).await?;
            }
            Ok(())
        }
        .boxed()
    }

    /// Compatibility no-op barrier retained for trait stability.
    /// Callers that need durability send each batch with `upsert(..., wait=true)`.
    fn flush_upsert(&self, _collection: &str) -> BoxFuture<'_, MemoryResult<()>> {
        async { Ok(()) }.boxed()
    }

    /// Delete specific point IDs from `collection`, returning the number of requested/deleted IDs.
    fn delete_points(
        &self,
        _collection: &str,
        _ids: &[String],
    ) -> BoxFuture<'_, MemoryResult<usize>> {
        async {
            Err(crate::MemoryError::Backend(
                "point deletion is unavailable".into(),
            ))
        }
        .boxed()
    }

    fn search(
        &self,
        collection: &str,
        search: VectorSearch,
    ) -> BoxFuture<'_, MemoryResult<Vec<VectorSearchHit>>>;

    fn get(
        &self,
        collection: &str,
        point_id: &str,
    ) -> BoxFuture<'_, MemoryResult<Option<VectorPoint>>>;

    /// Visit all payloads matching the filter without ranking or retrieving vectors.
    /// Visit synchronously without reentering the store, which may hold a read lock.
    /// Stores with bounded search pages must page through every match.
    fn visit_payloads<'a>(
        &'a self,
        collection: &str,
        filter: Filter,
        visit: &'a mut (dyn FnMut(VectorPoint) -> MemoryResult<()> + Send),
    ) -> BoxFuture<'a, MemoryResult<()>> {
        let hits = self.search(
            collection,
            VectorSearch {
                vector: None,
                text: None,
                filter,
                limit: usize::MAX,
                source: VectorSearchSource::Keyword,
            },
        );
        async move {
            for hit in hits.await? {
                visit(hit.point)?;
            }
            Ok(())
        }
        .boxed()
    }

    /// Return the best payloads with lexical goal evidence, in descending evidence order.
    ///
    /// Stores can push down the scope filter and stop when the bounded result is final.
    /// The default streams eligible payloads and keeps only the best matches in memory.
    fn search_goal_keywords<'a>(
        &'a self,
        collection: &'a str,
        filter: Filter,
        goal: &str,
        limit: usize,
    ) -> BoxFuture<'a, MemoryResult<Vec<VectorSearchHit>>> {
        let evidence = GoalEvidence::new(goal);
        async move {
            if evidence.is_empty() || limit == 0 {
                return Ok(Vec::new());
            }
            let mut top = BTreeMap::new();
            self.visit_payloads(collection, filter, &mut |point| {
                let Some(score) = point
                    .payload
                    .get("content")
                    .and_then(|content| evidence.score(content.as_str()?))
                else {
                    return Ok(());
                };
                let key = (Reverse(score), point.id.clone());
                if top.len() < limit || top.last_key_value().is_some_and(|(worst, _)| key < *worst)
                {
                    top.insert(key, point);
                    if top.len() > limit {
                        top.pop_last();
                    }
                }
                Ok(())
            })
            .await?;
            Ok(top
                .into_iter()
                .map(|((Reverse(score), _), point)| VectorSearchHit {
                    point,
                    score: score as f32,
                })
                .collect())
        }
        .boxed()
    }

    fn distinct_payload_values(
        &self,
        _collection: &str,
        _field: &str,
    ) -> BoxFuture<'_, MemoryResult<Vec<String>>> {
        async { Ok(Vec::new()) }.boxed()
    }

    fn capabilities(&self) -> VectorStoreCapabilities;

    /// Whether keyword ranking scans raw point payloads. The memory backend
    /// supplies lifecycle visibility before ranking and preserves a substring match
    /// against a dense-only hit at equal fused scores.
    fn uses_payload_keyword_scan(&self) -> bool {
        false
    }
}

impl<T: VectorStore + ?Sized> VectorStore for &T {
    fn control_journal(&self, collection: &str) -> Option<crate::control::ControlJournal> {
        (**self).control_journal(collection)
    }

    fn collection_present(&self, collection: &str) -> BoxFuture<'_, MemoryResult<bool>> {
        (**self).collection_present(collection)
    }

    fn list_collections(&self) -> BoxFuture<'_, MemoryResult<Vec<String>>> {
        (**self).list_collections()
    }

    fn collection_vector_size(
        &self,
        collection: &str,
    ) -> BoxFuture<'_, MemoryResult<Option<usize>>> {
        (**self).collection_vector_size(collection)
    }

    fn record_revision_usefulness(
        &self,
        collection: &str,
        id: &str,
    ) -> BoxFuture<'_, MemoryResult<()>> {
        (**self).record_revision_usefulness(collection, id)
    }

    fn insert_revision_points(
        &self,
        collection: &str,
        points: Vec<VectorPoint>,
    ) -> BoxFuture<'_, MemoryResult<()>> {
        (**self).insert_revision_points(collection, points)
    }

    fn compare_revision_state(
        &self,
        collection: &str,
        id: &str,
        expected: crate::MemoryState,
        staged: bool,
        replacement: serde_json::Value,
    ) -> BoxFuture<'_, MemoryResult<()>> {
        (**self).compare_revision_state(collection, id, expected, staged, replacement)
    }

    fn ensure_collection(&self, collection: VectorCollection) -> BoxFuture<'_, MemoryResult<()>> {
        (**self).ensure_collection(collection)
    }

    fn ensure_payload_index(
        &self,
        collection: &str,
        index: PayloadIndex,
    ) -> BoxFuture<'_, MemoryResult<()>> {
        (**self).ensure_payload_index(collection, index)
    }

    fn ensure_payload_indexes<'a>(
        &'a self,
        collection: &'a str,
        indexes: &'a [PayloadIndex],
    ) -> BoxFuture<'a, MemoryResult<()>> {
        (**self).ensure_payload_indexes(collection, indexes)
    }

    fn upsert(
        &self,
        collection: &str,
        points: Vec<VectorPoint>,
    ) -> BoxFuture<'_, MemoryResult<()>> {
        (**self).upsert(collection, points)
    }

    fn upsert_no_wait(
        &self,
        collection: &str,
        points: Vec<VectorPoint>,
    ) -> BoxFuture<'_, MemoryResult<()>> {
        (**self).upsert_no_wait(collection, points)
    }

    fn record_access<'a>(
        &'a self,
        collection: &'a str,
        hits: &'a [SearchHit],
        at: chrono::DateTime<chrono::Utc>,
    ) -> BoxFuture<'a, MemoryResult<()>> {
        (**self).record_access(collection, hits, at)
    }

    fn flush_upsert(&self, collection: &str) -> BoxFuture<'_, MemoryResult<()>> {
        (**self).flush_upsert(collection)
    }

    fn delete_points(
        &self,
        collection: &str,
        ids: &[String],
    ) -> BoxFuture<'_, MemoryResult<usize>> {
        (**self).delete_points(collection, ids)
    }

    fn search(
        &self,
        collection: &str,
        search: VectorSearch,
    ) -> BoxFuture<'_, MemoryResult<Vec<VectorSearchHit>>> {
        (**self).search(collection, search)
    }

    fn get(
        &self,
        collection: &str,
        point_id: &str,
    ) -> BoxFuture<'_, MemoryResult<Option<VectorPoint>>> {
        (**self).get(collection, point_id)
    }

    fn visit_payloads<'a>(
        &'a self,
        collection: &str,
        filter: Filter,
        visit: &'a mut (dyn FnMut(VectorPoint) -> MemoryResult<()> + Send),
    ) -> BoxFuture<'a, MemoryResult<()>> {
        (**self).visit_payloads(collection, filter, visit)
    }

    fn search_goal_keywords<'a>(
        &'a self,
        collection: &'a str,
        filter: Filter,
        goal: &str,
        limit: usize,
    ) -> BoxFuture<'a, MemoryResult<Vec<VectorSearchHit>>> {
        (**self).search_goal_keywords(collection, filter, goal, limit)
    }

    fn distinct_payload_values(
        &self,
        collection: &str,
        field: &str,
    ) -> BoxFuture<'_, MemoryResult<Vec<String>>> {
        (**self).distinct_payload_values(collection, field)
    }

    fn capabilities(&self) -> VectorStoreCapabilities {
        (**self).capabilities()
    }

    fn uses_payload_keyword_scan(&self) -> bool {
        (**self).uses_payload_keyword_scan()
    }
}

impl<T: VectorStore + ?Sized> VectorStore for Arc<T> {
    fn control_journal(&self, collection: &str) -> Option<crate::control::ControlJournal> {
        (**self).control_journal(collection)
    }

    fn collection_present(&self, collection: &str) -> BoxFuture<'_, MemoryResult<bool>> {
        (**self).collection_present(collection)
    }

    fn list_collections(&self) -> BoxFuture<'_, MemoryResult<Vec<String>>> {
        (**self).list_collections()
    }

    fn collection_vector_size(
        &self,
        collection: &str,
    ) -> BoxFuture<'_, MemoryResult<Option<usize>>> {
        (**self).collection_vector_size(collection)
    }

    fn record_revision_usefulness(
        &self,
        collection: &str,
        id: &str,
    ) -> BoxFuture<'_, MemoryResult<()>> {
        (**self).record_revision_usefulness(collection, id)
    }

    fn insert_revision_points(
        &self,
        collection: &str,
        points: Vec<VectorPoint>,
    ) -> BoxFuture<'_, MemoryResult<()>> {
        (**self).insert_revision_points(collection, points)
    }

    fn compare_revision_state(
        &self,
        collection: &str,
        id: &str,
        expected: crate::MemoryState,
        staged: bool,
        replacement: serde_json::Value,
    ) -> BoxFuture<'_, MemoryResult<()>> {
        (**self).compare_revision_state(collection, id, expected, staged, replacement)
    }

    fn ensure_collection(&self, collection: VectorCollection) -> BoxFuture<'_, MemoryResult<()>> {
        (**self).ensure_collection(collection)
    }

    fn ensure_payload_index(
        &self,
        collection: &str,
        index: PayloadIndex,
    ) -> BoxFuture<'_, MemoryResult<()>> {
        (**self).ensure_payload_index(collection, index)
    }

    fn ensure_payload_indexes<'a>(
        &'a self,
        collection: &'a str,
        indexes: &'a [PayloadIndex],
    ) -> BoxFuture<'a, MemoryResult<()>> {
        (**self).ensure_payload_indexes(collection, indexes)
    }

    fn upsert(
        &self,
        collection: &str,
        points: Vec<VectorPoint>,
    ) -> BoxFuture<'_, MemoryResult<()>> {
        (**self).upsert(collection, points)
    }

    fn upsert_no_wait(
        &self,
        collection: &str,
        points: Vec<VectorPoint>,
    ) -> BoxFuture<'_, MemoryResult<()>> {
        (**self).upsert_no_wait(collection, points)
    }

    fn record_access<'a>(
        &'a self,
        collection: &'a str,
        hits: &'a [SearchHit],
        at: chrono::DateTime<chrono::Utc>,
    ) -> BoxFuture<'a, MemoryResult<()>> {
        (**self).record_access(collection, hits, at)
    }

    fn flush_upsert(&self, collection: &str) -> BoxFuture<'_, MemoryResult<()>> {
        (**self).flush_upsert(collection)
    }

    fn delete_points(
        &self,
        collection: &str,
        ids: &[String],
    ) -> BoxFuture<'_, MemoryResult<usize>> {
        (**self).delete_points(collection, ids)
    }

    fn search(
        &self,
        collection: &str,
        search: VectorSearch,
    ) -> BoxFuture<'_, MemoryResult<Vec<VectorSearchHit>>> {
        (**self).search(collection, search)
    }

    fn get(
        &self,
        collection: &str,
        point_id: &str,
    ) -> BoxFuture<'_, MemoryResult<Option<VectorPoint>>> {
        (**self).get(collection, point_id)
    }

    fn visit_payloads<'a>(
        &'a self,
        collection: &str,
        filter: Filter,
        visit: &'a mut (dyn FnMut(VectorPoint) -> MemoryResult<()> + Send),
    ) -> BoxFuture<'a, MemoryResult<()>> {
        (**self).visit_payloads(collection, filter, visit)
    }

    fn search_goal_keywords<'a>(
        &'a self,
        collection: &'a str,
        filter: Filter,
        goal: &str,
        limit: usize,
    ) -> BoxFuture<'a, MemoryResult<Vec<VectorSearchHit>>> {
        (**self).search_goal_keywords(collection, filter, goal, limit)
    }

    fn distinct_payload_values(
        &self,
        collection: &str,
        field: &str,
    ) -> BoxFuture<'_, MemoryResult<Vec<String>>> {
        (**self).distinct_payload_values(collection, field)
    }

    fn capabilities(&self) -> VectorStoreCapabilities {
        (**self).capabilities()
    }

    fn uses_payload_keyword_scan(&self) -> bool {
        (**self).uses_payload_keyword_scan()
    }
}

pub(crate) fn payload_matches_filter(payload: &Value, filter: &Filter) -> bool {
    let must = filter
        .must
        .iter()
        .all(|condition| payload_matches_condition(payload, condition));
    let should = filter.should.is_empty()
        || filter
            .should
            .iter()
            .any(|condition| payload_matches_condition(payload, condition));
    let must_not = filter
        .must_not
        .iter()
        .all(|condition| !payload_matches_condition(payload, condition));
    must && should && must_not
}

fn payload_matches_condition(payload: &Value, condition: &FilterCondition) -> bool {
    match condition {
        FilterCondition::Eq { field, value } => field_values(payload, field)
            .into_iter()
            .any(|candidate| value_matches(candidate, value)),
        FilterCondition::In { field, values } => {
            field_values(payload, field).into_iter().any(|candidate| {
                values
                    .iter()
                    .any(|expected| value_matches(candidate, expected))
            })
        }
        FilterCondition::Range(range) => field_values(payload, &range.field)
            .into_iter()
            .filter_map(Value::as_f64)
            .any(|candidate| range_matches(candidate, range)),
        // `Exists` is the historical adapter name for Qdrant's `is_empty` condition in this
        // filter model. Treat it as the absent/null arm so the Rust backstop matches Qdrant.
        FilterCondition::Exists { field } => {
            let values = field_values(payload, field);
            values.is_empty() || values.into_iter().all(Value::is_null)
        }
        FilterCondition::Nested(nested) => payload_matches_filter(payload, nested),
    }
}

fn field_values<'a>(payload: &'a Value, field: &str) -> Vec<&'a Value> {
    let parts: Vec<&str> = field.split('.').collect();
    let mut out = Vec::new();
    collect_field_values(payload, &parts, &mut out);
    out
}

/// Traverse dotted paths across both nested objects and arrays of objects (mirroring Qdrant
/// payload path semantics for fields like `relations.subject` and `relations.object`).
fn collect_field_values<'a>(value: &'a Value, parts: &[&str], out: &mut Vec<&'a Value>) {
    let Some((&part, rest)) = parts.split_first() else {
        out.push(value);
        return;
    };
    if let Some(array) = value.as_array() {
        for item in array {
            collect_field_values(item, parts, out);
        }
        return;
    }
    if let Some(next) = value.get(part) {
        if rest.is_empty() {
            out.push(next);
        } else {
            collect_field_values(next, rest, out);
        }
    }
}

/// Match a payload value against an expected scalar. When the payload value is an array
/// (e.g. the `tags` field), this is "array contains expected" — mirroring Qdrant keyword-array
/// match semantics, so an `Eq`/`In` filter on `tags` behaves identically across backends.
fn value_matches(candidate: &Value, expected: &FilterValue) -> bool {
    if let Some(array) = candidate.as_array() {
        return array.iter().any(|item| filter_values_equal(item, expected));
    }
    filter_values_equal(candidate, expected)
}

fn filter_values_equal(candidate: &Value, expected: &FilterValue) -> bool {
    match expected {
        FilterValue::String(expected) => candidate.as_str() == Some(expected.as_str()),
        FilterValue::Number(expected) => candidate
            .as_f64()
            .is_some_and(|candidate| (candidate - expected).abs() <= f64::EPSILON),
        FilterValue::Bool(expected) => candidate.as_bool() == Some(*expected),
    }
}

fn range_matches(candidate: f64, range: &RangeFilter) -> bool {
    range.gte.is_none_or(|value| candidate >= value)
        && range.gt.is_none_or(|value| candidate > value)
        && range.lte.is_none_or(|value| candidate <= value)
        && range.lt.is_none_or(|value| candidate < value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn must_string_eq_extracts_only_string_equality_conditions() {
        let mut filter = Filter::default();
        filter.must_eq("node_id", "n1");
        filter.must_eq("metadata.parent_node", "node:p");
        filter.must.push(FilterCondition::Range(RangeFilter {
            field: "age".to_string(),
            gte: Some(1.0),
            gt: None,
            lte: None,
            lt: None,
        }));
        assert_eq!(
            must_string_eq(&filter),
            vec![("node_id", "n1"), ("metadata.parent_node", "node:p")]
        );
    }

    #[test]
    fn is_safe_field_path_accepts_only_dotted_identifiers() {
        assert!(is_safe_field_path("metadata.parent_node"));
        assert!(is_safe_field_path("node_id"));
        assert!(!is_safe_field_path(""));
        assert!(!is_safe_field_path("a b"));
        assert!(!is_safe_field_path("x'; DROP TABLE y;--"));
    }

    #[test]
    fn payload_matches_filter_traverses_arrays_of_objects() {
        let payload = serde_json::json!({
            "node_id": "node:a",
            "relations": [
                {"subject": "service:auth", "predicate": "uses", "object": "db:users"},
                {"subject": "node:a", "predicate": "relates_to", "object": "node:b"}
            ]
        });
        let mut eq_filter = Filter::default();
        eq_filter.should.push(FilterCondition::Eq {
            field: "relations.object".to_string(),
            value: FilterValue::String("node:b".to_string()),
        });
        assert!(payload_matches_filter(&payload, &eq_filter));

        let mut in_filter = Filter::default();
        in_filter.should.push(FilterCondition::In {
            field: "relations.subject".to_string(),
            values: vec![
                FilterValue::String("missing".to_string()),
                FilterValue::String("service:auth".to_string()),
            ],
        });
        assert!(payload_matches_filter(&payload, &in_filter));

        let mut miss_filter = Filter::default();
        miss_filter.must_eq("relations.object", "service:billing");
        assert!(!payload_matches_filter(&payload, &miss_filter));
    }
}
