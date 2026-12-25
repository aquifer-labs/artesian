// SPDX-License-Identifier: Apache-2.0

use std::{
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet, HashMap},
    fs, io,
    ops::ControlFlow,
    path::{Path, PathBuf},
    sync::{Arc, RwLock},
};

use futures_util::{FutureExt, future::BoxFuture};
use qdrant_edge::{self as edge, DEFAULT_VECTOR_NAME, EdgeShard, PointId};
use serde_json::{Value, json};

use crate::{
    Distance, Filter, FilterCondition, FilterValue, MemoryError, MemoryResult, MemoryState,
    PayloadIndex, SearchHit, VectorCollection, VectorMemoryBackend, VectorPoint,
    VectorQuantization, VectorSearch, VectorSearchHit, VectorSearchSource, VectorStore,
    VectorStoreCapabilities,
    identity::qdrant_point_id,
    revision::{PHASE, STAGED, state_name},
    vector::{is_safe_field_path, payload_matches_filter},
};

pub type QdrantEdgeBackend = VectorMemoryBackend<QdrantEdgeVectorStore>;

#[derive(Debug, Clone)]
pub struct QdrantEdgeVectorStoreConfig {
    pub root: PathBuf,
    pub wal_segment_capacity_bytes: usize,
    pub max_search_threads: usize,
}

impl QdrantEdgeVectorStoreConfig {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            wal_segment_capacity_bytes: 4 * 1024 * 1024,
            max_search_threads: 2,
        }
    }
}

/// One embedded shard per collection. Edge takes an exclusive WAL lock per open shard;
/// clone this store to share its shards within the process.
#[derive(Clone)]
pub struct QdrantEdgeVectorStore {
    config: QdrantEdgeVectorStoreConfig,
    shards: Arc<RwLock<HashMap<String, Arc<EdgeShard>>>>,
}

const PAGE_SIZE: usize = 256;

impl QdrantEdgeVectorStore {
    /// Construct a store without touching disk. Collections are opened on demand.
    pub fn new(config: QdrantEdgeVectorStoreConfig) -> Self {
        Self {
            config,
            shards: Arc::default(),
        }
    }

    fn shard_path(&self, name: &str) -> MemoryResult<PathBuf> {
        if name.trim().is_empty()
            || name == "."
            || name.contains("..")
            || name.contains(['/', '\\', ':', '\0'])
        {
            return Err(backend_error(format!(
                "invalid Qdrant Edge collection name: {name:?}"
            )));
        }
        Ok(self.config.root.join(name))
    }

    fn open_shard(
        &self,
        name: &str,
        create: Option<edge::EdgeConfig>,
    ) -> MemoryResult<Option<Arc<EdgeShard>>> {
        let path = self.shard_path(name)?;
        if let Some(shard) = self.shards.read().map_err(backend_error)?.get(name) {
            return Ok(Some(Arc::clone(shard)));
        }
        let mut shards = self.shards.write().map_err(backend_error)?;
        if let Some(shard) = shards.get(name) {
            return Ok(Some(Arc::clone(shard)));
        }
        let shard = if shard_present(&path)? {
            EdgeShard::load(&path, None)
        } else if let Some(config) = create {
            EdgeShard::new(&path, config)
        } else {
            return Ok(None);
        }
        .map_err(|error| backend_error(format!("open Qdrant Edge collection {name:?}: {error}")))?;
        let shard = Arc::new(shard);
        shards.insert(name.to_owned(), Arc::clone(&shard));
        Ok(Some(shard))
    }

    fn run<T: Send + 'static>(
        &self,
        work: impl FnOnce(Self) -> MemoryResult<T> + Send + 'static,
    ) -> BoxFuture<'static, MemoryResult<T>> {
        let store = self.clone();
        async move {
            tokio::task::spawn_blocking(move || work(store))
                .await
                .map_err(backend_error)?
        }
        .boxed()
    }

    fn with_shard<T: Send + 'static>(
        &self,
        collection: &str,
        work: impl FnOnce(&EdgeShard) -> MemoryResult<T> + Send + 'static,
    ) -> BoxFuture<'static, MemoryResult<T>> {
        let name = collection.to_owned();
        self.run(move |store| {
            let shard = store.open_shard(&name, None)?.ok_or_else(|| {
                backend_error(format!("Qdrant Edge collection {name:?} does not exist"))
            })?;
            work(&shard)
        })
    }

    fn write(
        &self,
        collection: &str,
        work: impl FnOnce(&EdgeShard) -> MemoryResult<()> + Send + 'static,
    ) -> BoxFuture<'static, MemoryResult<()>> {
        let shards = Arc::clone(&self.shards);
        self.with_shard(collection, move |shard| {
            // Serialize read-modify-write updates with other writers, not with searches.
            let _guard = shards.write().map_err(backend_error)?;
            work(shard)
        })
    }

    fn write_points(
        &self,
        collection: &str,
        points: Vec<VectorPoint>,
        mode: edge::UpdateMode,
    ) -> BoxFuture<'static, MemoryResult<()>> {
        if points.is_empty() {
            return async { Ok(()) }.boxed();
        }
        self.write(collection, move |shard| {
            let size = shard
                .config()
                .vectors
                .get(DEFAULT_VECTOR_NAME)
                .map(|p| p.size);
            let points = points
                .into_iter()
                .map(|point| {
                    if Some(point.vector.len()) != size
                        || point.vector.iter().any(|value| !value.is_finite())
                    {
                        return Err(backend_error(
                            "invalid dense vector for Qdrant Edge collection",
                        ));
                    }
                    let mut payload = object(point.payload)?;
                    payload
                        .0
                        .insert("id".into(), Value::String(point.id.clone()));
                    Ok(edge::PointStructPersisted {
                        id: point_id(&point.id),
                        vector: edge::VectorStructPersisted::Single(point.vector),
                        payload: Some(payload),
                    })
                })
                .collect::<MemoryResult<_>>()?;
            let points_op = edge::PointInsertOperations::PointsList(points);
            let operation = if mode == edge::UpdateMode::InsertOnly {
                edge::PointOperations::UpsertPointsConditional(edge::ConditionalInsertOperation {
                    points_op,
                    condition: edge::Filter::default(),
                    update_mode: Some(mode),
                })
            } else {
                edge::PointOperations::UpsertPoints(points_op)
            };
            update(shard, edge::UpdateOperation::PointOperation(operation))
        })
    }

    /// Read one page in storage-ID order. Pass the returned offset back unchanged;
    /// a page can contain fewer than `limit` matches when a filter needs a payload check.
    pub fn scroll(
        &self,
        collection: &str,
        filter: Filter,
        limit: usize,
        offset: Option<PointId>,
    ) -> BoxFuture<'_, MemoryResult<(Vec<VectorPoint>, Option<PointId>)>> {
        self.with_shard(collection, move |shard| {
            if limit == 0 {
                return Ok((Vec::new(), None));
            }
            page(
                shard,
                &filter,
                native_filter(&filter),
                limit.min(PAGE_SIZE),
                offset,
            )
        })
    }

    pub fn count(&self, collection: &str, filter: Filter) -> BoxFuture<'_, MemoryResult<usize>> {
        self.with_shard(collection, move |shard| {
            if filter.is_empty() {
                let mut request = edge::CountRequest::new();
                request.exact = true;
                return shard.count(request).map_err(backend_error);
            }
            let mut count = 0;
            scan(shard, &filter, |_| {
                count += 1;
                ControlFlow::Continue(())
            })?;
            Ok(count)
        })
    }

    pub fn delete(&self, collection: &str, ids: &[String]) -> BoxFuture<'_, MemoryResult<()>> {
        let ids = ids.iter().map(|id| point_id(id)).collect::<Vec<_>>();
        self.write(collection, move |shard| {
            if ids.is_empty() {
                return Ok(());
            }
            update(
                shard,
                edge::UpdateOperation::PointOperation(edge::PointOperations::DeletePoints { ids }),
            )
        })
    }
}

impl VectorStore for QdrantEdgeVectorStore {
    fn collection_present(&self, collection: &str) -> BoxFuture<'_, MemoryResult<bool>> {
        let path = self.shard_path(collection);
        self.run(move |_| shard_present(&path?))
    }

    fn list_collections(&self) -> BoxFuture<'_, MemoryResult<Vec<String>>> {
        self.run(|store| {
            let entries = match fs::read_dir(&store.config.root) {
                Ok(entries) => entries,
                Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
                Err(error) => return Err(error.into()),
            };
            let mut names = Vec::new();
            for entry in entries {
                let entry = entry?;
                if entry.file_type()?.is_dir()
                    && let Ok(name) = entry.file_name().into_string()
                    && store.shard_path(&name).is_ok()
                    && shard_present(&entry.path())?
                {
                    names.push(name);
                }
            }
            names.sort_unstable();
            Ok(names)
        })
    }

    fn collection_vector_size(
        &self,
        collection: &str,
    ) -> BoxFuture<'_, MemoryResult<Option<usize>>> {
        let name = collection.to_owned();
        self.run(move |store| {
            Ok(store.open_shard(&name, None)?.and_then(|shard| {
                shard
                    .config()
                    .vectors
                    .get(DEFAULT_VECTOR_NAME)
                    .map(|params| params.size)
            }))
        })
    }

    fn control_journal(&self, collection: &str) -> Option<crate::control::ControlJournal> {
        self.shard_path(collection)
            .ok()
            .map(crate::control::ControlJournal::files)
    }

    fn ensure_collection(&self, collection: VectorCollection) -> BoxFuture<'_, MemoryResult<()>> {
        self.run(move |store| {
            if collection.dimensions == 0 {
                return Err(backend_error(
                    "Qdrant Edge requires nonzero vector dimensions",
                ));
            }
            let distance = match collection.distance {
                Distance::Cosine => edge::Distance::Cosine,
                Distance::Dot => edge::Distance::Dot,
                Distance::Euclidean => edge::Distance::Euclid,
            };
            let vector = edge::EdgeVectorParamsBuilder::new(collection.dimensions, distance)
                .memory(edge::Memory::Cached)
                .build();
            let mut config = edge::EdgeConfigBuilder::new()
                .vector(DEFAULT_VECTOR_NAME, vector)
                .payload_memory(edge::Memory::Cached)
                .wal_options(edge::WalOptions {
                    segment_capacity: store.config.wal_segment_capacity_bytes,
                    ..Default::default()
                })
                .max_search_threads(store.config.max_search_threads);
            if collection.quantization == VectorQuantization::Int8 {
                #[allow(deprecated)] // Edge has no builder for the scalar quantization settings.
                let scalar = edge::ScalarQuantizationConfig {
                    r#type: edge::ScalarType::Int8,
                    quantile: Some(0.99),
                    always_ram: None,
                    memory: Some(edge::Memory::Pinned),
                };
                config = config.quantization_config(scalar.into());
            }
            store.open_shard(&collection.name, Some(config.build()))?;
            Ok(())
        })
    }

    fn ensure_payload_index(
        &self,
        collection: &str,
        index: PayloadIndex,
    ) -> BoxFuture<'_, MemoryResult<()>> {
        self.write(collection, move |shard| {
            let native_field = qdrant_payload_field(&index.field);
            let field_name: edge::JsonPath = native_field.parse().map_err(|()| {
                backend_error(format!("invalid Qdrant payload field: {:?}", index.field))
            })?;
            if shard
                .info()
                .map_err(backend_error)?
                .payload_schema
                .contains_key(&field_name)
            {
                return Ok(());
            }
            let field_schema = match index.field.as_str() {
                "content" => edge::PayloadSchemaType::Text,
                "created_at" | "updated_at" | "committed_at" => edge::PayloadSchemaType::Datetime,
                "tokens" | "token_count" => edge::PayloadSchemaType::Integer,
                _ => edge::PayloadSchemaType::Keyword,
            };
            update(
                shard,
                edge::UpdateOperation::FieldIndexOperation(
                    edge::FieldIndexOperations::CreateIndex(edge::CreateIndex {
                        field_name,
                        field_schema: Some(field_schema.into()),
                    }),
                ),
            )
        })
    }

    fn upsert(
        &self,
        collection: &str,
        points: Vec<VectorPoint>,
    ) -> BoxFuture<'_, MemoryResult<()>> {
        self.write_points(collection, points, edge::UpdateMode::Upsert)
    }

    fn delete_points(
        &self,
        collection: &str,
        ids: &[String],
    ) -> BoxFuture<'_, MemoryResult<usize>> {
        let compat_id = crate::COMPAT_POINT_ID;
        let filtered: Vec<String> = ids
            .iter()
            .filter(|id| {
                id.as_str() != compat_id && qdrant_point_id(id) != qdrant_point_id(compat_id)
            })
            .cloned()
            .collect();
        let count = filtered.len();
        let fut = self.delete(collection, &filtered);
        async move {
            fut.await?;
            Ok(count)
        }
        .boxed()
    }

    fn insert_revision_points(
        &self,
        collection: &str,
        points: Vec<VectorPoint>,
    ) -> BoxFuture<'_, MemoryResult<()>> {
        self.write_points(collection, points, edge::UpdateMode::InsertOnly)
    }

    fn compare_revision_state(
        &self,
        collection: &str,
        id: &str,
        expected: MemoryState,
        staged: bool,
        replacement: Value,
    ) -> BoxFuture<'_, MemoryResult<()>> {
        let id = point_id(id);
        self.write(collection, move |shard| {
            let Some(point) = retrieve(shard, id, false)? else {
                return Ok(());
            };
            let state = point.payload["state"].as_str().unwrap_or("active");
            let is_staged = point.payload["metadata"][PHASE].as_str() == Some(STAGED);
            if state == state_name(expected) && is_staged == staged {
                set_payload(shard, id, replacement)?;
                shard.flush().map_err(backend_error)?;
            }
            Ok(())
        })
    }

    fn record_revision_usefulness(
        &self,
        collection: &str,
        id: &str,
    ) -> BoxFuture<'_, MemoryResult<()>> {
        let id = point_id(id);
        self.write(collection, move |shard| {
            if let Some(point) = retrieve(shard, id, false)? {
                set_payload(
                    shard,
                    id,
                    json!({"useful_count": increment(&point.payload["useful_count"])}),
                )?;
                shard.flush().map_err(backend_error)?;
            }
            Ok(())
        })
    }

    fn record_access<'a>(
        &'a self,
        collection: &'a str,
        hits: &'a [SearchHit],
        at: chrono::DateTime<chrono::Utc>,
    ) -> BoxFuture<'a, MemoryResult<()>> {
        let ids: Vec<_> = hits
            .iter()
            .map(|hit| point_id(hit.record.id.as_str()))
            .collect();
        self.write(collection, move |shard| {
            for id in ids {
                if let Some(point) = retrieve(shard, id, false)? {
                    let last = point.payload["last_access"]
                        .as_str()
                        .and_then(|value| value.parse::<chrono::DateTime<chrono::Utc>>().ok());
                    set_payload(
                        shard,
                        id,
                        json!({
                            "access_count": increment(&point.payload["access_count"]),
                            "last_access": last.map_or(at, |last| last.max(at)),
                        }),
                    )?;
                }
            }
            shard.flush().map_err(backend_error)
        })
    }

    fn search(
        &self,
        collection: &str,
        search: VectorSearch,
    ) -> BoxFuture<'_, MemoryResult<Vec<VectorSearchHit>>> {
        self.with_shard(collection, move |shard| {
            if search.limit == 0 {
                return Ok(Vec::new());
            }
            let VectorSearch {
                source,
                vector,
                text,
                filter,
                limit,
            } = search;
            if source != VectorSearchSource::Keyword
                && let Some(vector) = vector
            {
                return dense_search(shard, vector, &filter, limit);
            }
            if source == VectorSearchSource::Vector {
                return Ok(Vec::new());
            }
            let text = text.unwrap_or_default().to_lowercase();
            keyword_search(shard, &filter, &text, limit)
        })
    }

    fn get(&self, collection: &str, id: &str) -> BoxFuture<'_, MemoryResult<Option<VectorPoint>>> {
        let id = point_id(id);
        self.with_shard(collection, move |shard| retrieve(shard, id, true))
    }

    fn visit_payloads<'a>(
        &'a self,
        collection: &str,
        filter: Filter,
        visit: &'a mut (dyn FnMut(VectorPoint) -> MemoryResult<()> + Send),
    ) -> BoxFuture<'a, MemoryResult<()>> {
        let collection = collection.to_owned();
        async move {
            let mut cursor = None;
            loop {
                let (points, next) = self
                    .scroll(&collection, filter.clone(), PAGE_SIZE, cursor)
                    .await?;
                for point in points {
                    visit(point)?;
                }
                if next.is_none() {
                    return Ok(());
                }
                cursor = next;
            }
        }
        .boxed()
    }

    fn distinct_payload_values(
        &self,
        collection: &str,
        field: &str,
    ) -> BoxFuture<'_, MemoryResult<Vec<String>>> {
        let field = field.to_owned();
        self.with_shard(collection, move |shard| {
            let mut values = BTreeSet::new();
            scan(shard, &Filter::default(), |point| {
                if let Some(value) = field
                    .split('.')
                    .try_fold(&point.payload, Value::get)
                    .and_then(Value::as_str)
                {
                    values.insert(value.to_owned());
                }
                ControlFlow::Continue(())
            })?;
            Ok(values.into_iter().collect())
        })
    }

    fn capabilities(&self) -> VectorStoreCapabilities {
        VectorStoreCapabilities::default()
    }

    fn uses_payload_keyword_scan(&self) -> bool {
        true
    }
}

fn shard_present(path: &Path) -> MemoryResult<bool> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.is_dir() => {
            for marker in ["edge_config.json", "segments"] {
                if path.join(marker).try_exists()? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Ok(_) => Err(backend_error(format!(
            "Qdrant Edge shard path is not a directory: {}",
            path.display()
        ))),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error.into()),
    }
}

fn backend_error(error: impl std::fmt::Display) -> MemoryError {
    MemoryError::Backend(error.to_string())
}

fn point_id(id: &str) -> PointId {
    qdrant_point_id(id)
        .parse()
        .expect("Qdrant ID is a formatted UUID")
}

fn object(value: Value) -> MemoryResult<edge::Payload> {
    match value {
        Value::Object(map) => Ok(edge::Payload(map)),
        _ => Err(backend_error("Qdrant Edge payload must be a JSON object")),
    }
}

fn point(
    id: PointId,
    payload: Option<edge::Payload>,
    vector: Option<edge::VectorStructInternal>,
) -> VectorPoint {
    let payload = Value::Object(payload.unwrap_or_default().0);
    let id = payload["id"]
        .as_str()
        .map_or_else(|| id.to_string(), str::to_owned);
    let vector = match vector {
        Some(edge::VectorStructInternal::Single(vector)) => vector,
        Some(edge::VectorStructInternal::Named(mut vectors)) => {
            match vectors.remove(DEFAULT_VECTOR_NAME) {
                Some(edge::VectorInternal::Dense(vector)) => vector,
                _ => Vec::new(),
            }
        }
        _ => Vec::new(),
    };
    VectorPoint {
        id,
        vector,
        payload,
    }
}

fn retrieve(
    shard: &EdgeShard,
    id: PointId,
    with_vector: bool,
) -> MemoryResult<Option<VectorPoint>> {
    let mut request = edge::RetrieveRequest::new(vec![id]);
    request.with_vector = Some(with_vector.into());
    Ok(shard
        .retrieve(request)
        .map_err(backend_error)?
        .pop()
        .map(|row| point(row.id, row.payload, row.vector)))
}

fn update(shard: &EdgeShard, operation: edge::UpdateOperation) -> MemoryResult<()> {
    shard.update(operation).map_err(backend_error)?;
    shard.flush().map_err(backend_error)
}

fn set_payload(shard: &EdgeShard, id: PointId, replacement: Value) -> MemoryResult<()> {
    shard
        .update(edge::UpdateOperation::PayloadOperation(
            edge::PayloadOps::SetPayload(edge::SetPayloadOp {
                payload: object(replacement)?,
                points: Some(vec![id]),
                filter: None,
                key: None,
            }),
        ))
        .map_err(backend_error)
}

fn increment(value: &Value) -> u32 {
    value
        .as_u64()
        .and_then(|count| u32::try_from(count).ok())
        .unwrap_or_default()
        .saturating_add(1)
}

fn native_filter(filter: &Filter) -> Option<edge::Filter> {
    if filter.is_empty() {
        return None;
    }
    // Push only a superset: incomplete disjunctions and unmapped exclusions stay in Rust.
    let must: Vec<_> = filter.must.iter().filter_map(native_condition).collect();
    let should = (!filter.should.is_empty())
        .then(|| {
            filter
                .should
                .iter()
                .map(native_condition)
                .collect::<Option<Vec<_>>>()
        })
        .flatten();
    let must_not: Vec<_> = filter
        .must_not
        .iter()
        .filter_map(native_condition)
        .collect();
    if must.is_empty() && should.is_none() && must_not.is_empty() {
        return None;
    }
    Some(edge::Filter {
        must: (!must.is_empty()).then_some(must),
        should,
        must_not: (!must_not.is_empty()).then_some(must_not),
        ..Default::default()
    })
}

fn qdrant_payload_field(field: &str) -> &str {
    match field {
        "relations.subject" => "relations[].subject",
        "relations.object" => "relations[].object",
        _ => field,
    }
}

fn native_condition(condition: &FilterCondition) -> Option<edge::Condition> {
    use edge::{Condition, FieldCondition};
    fn path(field: &str) -> Option<edge::JsonPath> {
        is_safe_field_path(field)
            .then(|| qdrant_payload_field(field).parse().ok())
            .flatten()
    }
    fn scalar(value: &FilterValue) -> Option<edge::Match> {
        match value {
            FilterValue::String(value) => Some(edge::ValueVariants::String(value.clone()).into()),
            FilterValue::Bool(value) => Some(edge::ValueVariants::Bool(*value).into()),
            FilterValue::Number(_) => None,
        }
    }
    Some(match condition {
        FilterCondition::Eq { field, value } => {
            Condition::Field(FieldCondition::new_match(path(field)?, scalar(value)?))
        }
        FilterCondition::In { field, values } if !values.is_empty() => {
            let key = path(field)?;
            let should = values
                .iter()
                .map(|value| {
                    Some(Condition::Field(FieldCondition::new_match(
                        key.clone(),
                        scalar(value)?,
                    )))
                })
                .collect::<Option<_>>()?;
            Condition::Filter(edge::Filter {
                should: Some(should),
                ..Default::default()
            })
        }
        FilterCondition::Range(range) => Condition::Field(FieldCondition::new_range(
            path(&range.field)?,
            edge::Range {
                gt: range.gt.map(Into::into),
                gte: range.gte.map(Into::into),
                lt: range.lt.map(Into::into),
                lte: range.lte.map(Into::into),
            },
        )),
        FilterCondition::Exists { field } => Condition::IsEmpty(path(field)?.into()),
        FilterCondition::Nested(nested) => Condition::Filter(native_filter(nested)?),
        FilterCondition::In { .. } => return None,
    })
}

fn page(
    shard: &EdgeShard,
    filter: &Filter,
    native: Option<edge::Filter>,
    limit: usize,
    offset: Option<PointId>,
) -> MemoryResult<(Vec<VectorPoint>, Option<PointId>)> {
    let (rows, next) = shard
        .scroll(edge::ScrollRequest {
            offset,
            limit: Some(limit),
            filter: native,
            ..Default::default()
        })
        .map_err(backend_error)?;
    if next.is_some_and(|next| rows.is_empty() || offset.is_some_and(|offset| next <= offset)) {
        return Err(backend_error(
            "Qdrant Edge returned a non-advancing scroll cursor",
        ));
    }
    let points = rows
        .into_iter()
        .map(|row| point(row.id, row.payload, row.vector))
        .filter(|point| payload_matches_filter(&point.payload, filter))
        .collect();
    Ok((points, next))
}

fn scan(
    shard: &EdgeShard,
    filter: &Filter,
    mut visit: impl FnMut(VectorPoint) -> ControlFlow<()>,
) -> MemoryResult<()> {
    let native = native_filter(filter);
    let mut offset = None;
    loop {
        let (points, next) = page(shard, filter, native.clone(), PAGE_SIZE, offset)?;
        for point in points {
            if visit(point).is_break() {
                return Ok(());
            }
        }
        if next.is_none() {
            return Ok(());
        }
        offset = next;
    }
}

fn dense_search(
    shard: &EdgeShard,
    vector: Vec<f32>,
    filter: &Filter,
    limit: usize,
) -> MemoryResult<Vec<VectorSearchHit>> {
    let native = native_filter(filter);
    let mut fetch = limit;
    loop {
        let mut request = edge::QueryRequestBuilder::new(fetch)
            .query(edge::ScoringQuery::Vector(vector.clone().into()))
            .with_payload(true.into())
            .build();
        request.filter = native.clone();
        let rows = shard.query(request).map_err(backend_error)?;
        let returned = rows.len();
        let mut hits = Vec::with_capacity(limit.min(returned));
        for row in rows {
            let point = point(row.id, row.payload, row.vector);
            if payload_matches_filter(&point.payload, filter) {
                hits.push(VectorSearchHit {
                    point,
                    score: row.score,
                });
                if hits.len() == limit {
                    return Ok(hits);
                }
            }
        }
        if returned < fetch {
            return Ok(hits);
        }
        fetch = fetch.saturating_mul(2).max(fetch.saturating_add(PAGE_SIZE));
    }
}

fn keyword_search(
    shard: &EdgeShard,
    filter: &Filter,
    text: &str,
    limit: usize,
) -> MemoryResult<Vec<VectorSearchHit>> {
    let terms: Vec<_> = text.split_whitespace().collect();
    let best = terms.len().max(1);
    let mut top = BTreeMap::new();
    let mut order = 0;
    scan(shard, filter, |point| {
        let score = if terms.is_empty() {
            1
        } else {
            let content = point.payload["content"]
                .as_str()
                .unwrap_or_default()
                .to_lowercase();
            terms.iter().filter(|term| content.contains(**term)).count()
        };
        if score != 0 {
            top.insert((Reverse(score), order), point);
            order += 1;
            if top.len() > limit {
                top.pop_last();
            }
        }
        if top.len() == limit
            && top
                .last_key_value()
                .is_some_and(|((Reverse(score), _), _)| *score == best)
        {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    })?;
    Ok(top
        .into_iter()
        .map(|((Reverse(score), _), point)| VectorSearchHit {
            point,
            score: score as f32,
        })
        .collect())
}
