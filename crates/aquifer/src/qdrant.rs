// SPDX-License-Identifier: Apache-2.0

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::net::IpAddr;
use std::path::Path;
use std::sync::{Arc, Mutex, Once, OnceLock};
use std::time::{Duration, Instant};

pub(crate) use crate::identity::qdrant_point_id;
use futures_util::{FutureExt, future::BoxFuture};
use qdrant_client::{
    Payload, Qdrant, QdrantError,
    qdrant::{
        Condition, CreateCollectionBuilder, CreateFieldIndexCollectionBuilder, DeletePointsBuilder,
        FacetCountsBuilder, FacetHit, FieldType, Filter, GetPointsBuilder, HnswConfigDiffBuilder,
        PayloadIncludeSelector, PayloadSchemaType, PointId, PointStruct, PointsIdsList,
        QuantizationType, QueryBatchPointsBuilder, QueryPointsBuilder, RetrievedPoint,
        ScalarQuantizationBuilder, ScoredPoint, ScrollPointsBuilder, ScrollResponse,
        SetPayloadPointsBuilder, UpdateMode, UpsertPointsBuilder, Value, VectorParamsBuilder,
        VectorsOutput, WriteOrdering, WriteOrderingType, facet_value, point_id::PointIdOptions,
    },
};
use serde_json::Value as JsonValue;

mod control;
mod hybrid;
pub(crate) use control::control_address;
pub use hybrid::EvidencePointer;

use crate::{
    Distance, Filter as MemoryFilter, FilterCondition, FilterValue, MemoryError, MemoryResult,
    PayloadIndex, RangeFilter, SnapshotReport, VectorCollection, VectorCollectionAdmin,
    VectorMemoryBackend, VectorMemoryConfig, VectorPoint, VectorQuantization, VectorSearch,
    VectorSearchHit, VectorSearchSource, VectorStore, VectorStoreCapabilities,
    goal::GoalEvidence,
    vector::{is_safe_field_path, payload_matches_filter},
};

pub type QdrantBackend = VectorMemoryBackend<QdrantVectorStore>;

/// HNSW graph connectivity (edges per node). 16 is Qdrant's balanced default — enough recall
/// without bloating the index for the 10^3–10^5-point collections Artesian targets.
const QDRANT_HNSW_M: u64 = 16;
/// HNSW build-time neighbour search width. Higher trades slower build for better recall; 100 is
/// the recommended balance at this scale.
const QDRANT_HNSW_EF_CONSTRUCT: u64 = 100;
/// Scalar-quantization clipping quantile: drop the extreme 1% of the value distribution before
/// the int8 mapping so outliers do not compress the useful range.
const QDRANT_QUANT_QUANTILE: f32 = 0.99;
const QDRANT_KEYWORD_PAGE_SIZE: u32 = 128;
const DISTINCT_FACET_LIMIT: usize = 10_000;

#[derive(Debug, Clone)]
pub struct QdrantVectorStoreConfig {
    pub url: String,
    pub rest_url: Option<String>,
    pub api_key: Option<String>,
    /// Optional secondary gRPC endpoint tried once if `url` fails transiently (connect/DNS
    /// errors). Intended for mDNS hosts (e.g. `http://foo.local:6334`) that occasionally fail to
    /// resolve — set this to the same server's stable LAN IP so a flapping mDNS lookup does not
    /// surface as a hard backend error. `None` disables the fallback attempt entirely.
    pub fallback_url: Option<String>,
    /// REST sibling of `fallback_url`, mirroring `rest_url`. Derived from `fallback_url` the same
    /// way `rest_url` is derived from `url` when left unset.
    pub fallback_rest_url: Option<String>,
    /// Bypass `HTTP_PROXY`/`HTTPS_PROXY` for REST calls even when the host is a DNS name.
    pub no_proxy: bool,
}

impl QdrantVectorStoreConfig {
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            rest_url: None,
            api_key: None,
            fallback_url: None,
            fallback_rest_url: None,
            no_proxy: false,
        }
    }

    pub fn normalized(&self) -> MemoryResult<Self> {
        let endpoints = QdrantEndpoints::from_urls(&self.url, self.rest_url.as_deref())?;
        let fallback_endpoints = self.fallback_endpoints()?;
        Ok(Self {
            url: endpoints.grpc_url,
            rest_url: Some(endpoints.rest_url),
            api_key: self.api_key.clone(),
            fallback_url: fallback_endpoints
                .as_ref()
                .map(|endpoints| endpoints.grpc_url.clone()),
            fallback_rest_url: fallback_endpoints.map(|endpoints| endpoints.rest_url),
            no_proxy: self.no_proxy,
        })
    }

    pub fn endpoints(&self) -> MemoryResult<QdrantEndpoints> {
        QdrantEndpoints::from_urls(&self.url, self.rest_url.as_deref())
    }

    /// Resolve `fallback_url`/`fallback_rest_url` into a normalized endpoint pair, or `Ok(None)`
    /// when no fallback is configured.
    pub fn fallback_endpoints(&self) -> MemoryResult<Option<QdrantEndpoints>> {
        match &self.fallback_url {
            Some(url) => {
                QdrantEndpoints::from_urls(url, self.fallback_rest_url.as_deref()).map(Some)
            }
            None => Ok(None),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QdrantEndpoints {
    pub grpc_url: String,
    pub rest_url: String,
}

impl QdrantEndpoints {
    pub fn from_urls(qdrant_url: &str, rest_url: Option<&str>) -> MemoryResult<Self> {
        let qdrant_url = normalize_url(qdrant_url)?;
        let rest_url = rest_url.map(normalize_url).transpose()?;
        let qdrant_port = qdrant_url.port();

        let (grpc_url, rest_url) = match (qdrant_port, rest_url) {
            (Some(6334), Some(rest_url)) => (qdrant_url, rest_url),
            (Some(6333), Some(rest_url)) => (derive_port(&qdrant_url, 6334)?, rest_url),
            (Some(6334), None) => (qdrant_url.clone(), derive_port(&qdrant_url, 6333)?),
            (Some(6333), None) => (derive_port(&qdrant_url, 6334)?, qdrant_url.clone()),
            (None, Some(rest_url)) => (derive_port(&qdrant_url, 6334)?, rest_url),
            (None, None) => (
                derive_port(&qdrant_url, 6334)?,
                derive_port(&qdrant_url, 6333)?,
            ),
            (Some(_), Some(rest_url)) => (qdrant_url, rest_url),
            (Some(port), None) => {
                return Err(MemoryError::InvalidFile(format!(
                    "cannot derive Qdrant REST endpoint from custom --qdrant-url port {port}; pass --qdrant-rest-url explicitly"
                )));
            }
        };

        Ok(Self {
            grpc_url: url_to_endpoint(&grpc_url),
            rest_url: url_to_endpoint(&rest_url),
        })
    }
}

pub struct QdrantVectorStore {
    config: QdrantVectorStoreConfig,
    client: Qdrant,
    /// Lazily built the first time a retried call needs it, so a configured-but-never-needed
    /// fallback never opens a connection, and an unconfigured fallback costs nothing.
    fallback_client: OnceLock<Result<Qdrant, Arc<QdrantError>>>,
    /// When the primary fails fast with a connect refusal/timeout and a fallback exists, skip
    /// re-probing the primary until this deadline to avoid stalling every request.
    primary_cooldown_until: Mutex<Option<Instant>>,
    vector_layouts: Mutex<HashMap<String, hybrid::Layout>>,
}

impl QdrantVectorStore {
    pub fn connect(config: QdrantVectorStoreConfig) -> MemoryResult<Self> {
        let config = config.normalized()?;
        let client =
            build_qdrant_client(&config.url, config.api_key.as_deref()).map_err(qdrant_error)?;
        Ok(Self {
            config,
            client,
            fallback_client: OnceLock::new(),
            primary_cooldown_until: Mutex::new(None),
            vector_layouts: Mutex::new(Default::default()),
        })
    }

    pub fn config(&self) -> &QdrantVectorStoreConfig {
        &self.config
    }

    pub fn client(&self) -> &Qdrant {
        &self.client
    }

    async fn get_point_with_options(
        &self,
        collection: &str,
        point_id: &str,
        with_vectors: bool,
    ) -> MemoryResult<Option<VectorPoint>> {
        let is_compat_lookup = point_id == crate::COMPAT_POINT_ID;
        let builder = GetPointsBuilder::new(collection, vec![resolve_lookup_point_id(point_id)])
            .with_payload(true)
            .with_vectors(with_vectors);
        let response = self
            .retry_request(|client| client.get_points(builder.clone()))
            .await
            .map_err(qdrant_error)?;
        match response.result.into_iter().next() {
            Some(point) if is_compat_lookup => {
                let payload = json_from_payload(point.payload)?;
                Ok(Some(VectorPoint {
                    id: payload_id(&payload),
                    vector: if with_vectors {
                        extract_vector(&point.vectors).unwrap_or_default()
                    } else {
                        Vec::new()
                    },
                    payload,
                }))
            }
            Some(point) => retrieved_memory_point(point),
            None => Ok(None),
        }
    }

    #[allow(dead_code)]
    async fn get_payload_by_filter(
        &self,
        collection: &str,
        filter: qdrant_client::qdrant::Filter,
    ) -> MemoryResult<Option<VectorPoint>> {
        use qdrant_client::qdrant::ScrollPointsBuilder;
        let response = self
            .retry_request(|client| {
                client.scroll(
                    ScrollPointsBuilder::new(collection)
                        .filter(filter.clone())
                        .limit(1)
                        .with_payload(true)
                        .with_vectors(false),
                )
            })
            .await
            .map_err(qdrant_error)?;
        match response.result.into_iter().next() {
            Some(point) => retrieved_memory_point(point),
            None => Ok(None),
        }
    }

    fn primary_in_cooldown(&self) -> bool {
        let guard = self
            .primary_cooldown_until
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.is_some_and(|until| Instant::now() < until)
    }

    fn enter_primary_cooldown(&self) {
        let mut guard = self
            .primary_cooldown_until
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = Some(Instant::now() + QDRANT_PRIMARY_COOLDOWN);
    }

    fn clear_primary_cooldown(&self) {
        let mut guard = self
            .primary_cooldown_until
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = None;
    }

    /// Only initialize the fallback when the primary has exhausted its retries.
    fn fallback_client(&self, url: &str) -> Result<&Qdrant, Arc<QdrantError>> {
        self.fallback_client
            .get_or_init(|| {
                build_qdrant_client(url, self.config.api_key.as_deref()).map_err(Arc::new)
            })
            .as_ref()
            .map_err(Arc::clone)
    }

    async fn retry_request<'a, T, F, Fut>(&'a self, op: F) -> Result<T, RetryFailure<QdrantError>>
    where
        F: Fn(&'a Qdrant) -> Fut,
        Fut: std::future::Future<Output = Result<T, QdrantError>>,
    {
        if let Some(url) = self.config.fallback_url.as_deref()
            && self.primary_in_cooldown()
        {
            let client = self
                .fallback_client(url)
                .map_err(|error| RetryFailure::Fallback {
                    primary: endpoint_origin(&self.config.url),
                    primary_failure: "primary in cooldown",
                    fallback: endpoint_origin(url),
                    error,
                })?;
            match op(client).await {
                Ok(value) => return Ok(value),
                Err(_) => self.clear_primary_cooldown(),
            }
        }
        let fallback = self.config.fallback_url.as_deref().map(|url| {
            (url, || async {
                let client = self.fallback_client(url)?;
                op(client).await.map_err(Arc::new)
            })
        });
        let result =
            retry_transient_inner(&self.config.url, || op(&self.client), fallback, true).await;
        if result.is_ok() {
            self.clear_primary_cooldown();
        } else if matches!(result, Err(RetryFailure::Fallback { .. })) {
            self.enter_primary_cooldown();
        }
        result
    }

    async fn scroll_page(
        &self,
        builder: ScrollPointsBuilder,
    ) -> Result<ScrollResponse, RetryFailure<QdrantError>> {
        self.retry_request(|client| client.scroll(builder.clone()))
            .await
    }

    async fn existing_payload_index_fields(
        &self,
        collection: &str,
    ) -> MemoryResult<BTreeSet<String>> {
        let collection = collection.to_string();
        let response = self
            .retry_request(|client| client.collection_info(collection.clone()))
            .await
            .map_err(qdrant_error)?;
        Ok(response
            .result
            .map(|info| info.payload_schema.into_keys().collect())
            .unwrap_or_default())
    }

    async fn create_payload_index_rpc(
        &self,
        collection: &str,
        index: PayloadIndex,
    ) -> MemoryResult<()> {
        let field_type = payload_index_field_type(&index.field);
        let native_field = ensure_qdrant_field_name(&index.field);
        let mut builder = CreateFieldIndexCollectionBuilder::new(
            collection.to_string(),
            native_field,
            field_type,
        )
        .wait(true);
        if index.field == "tenant_partition" {
            builder = builder.field_index_params(qdrant_client::qdrant::KeywordIndexParams {
                is_tenant: Some(true),
                ..Default::default()
            });
        }
        let result = self
            .retry_request(|client| client.create_field_index(builder.clone()))
            .await;
        match result {
            Ok(_) => Ok(()),
            Err(error) if error.to_string().contains("already exists") => Ok(()),
            Err(error) => Err(qdrant_error(error)),
        }
    }

    async fn collection_query_limit(&self, collection: &str) -> MemoryResult<Option<u32>> {
        let collection = collection.to_string();
        let response = self
            .retry_request(|client| client.collection_info(collection.clone()))
            .await
            .map_err(qdrant_error)?;
        Ok(response
            .result
            .and_then(|info| info.config)
            .and_then(|config| config.strict_mode_config)
            .filter(|strict| strict.enabled == Some(true))
            .and_then(|strict| strict.max_query_limit))
    }

    async fn bounded_scroll_page(
        &self,
        collection: &str,
        builder: ScrollPointsBuilder,
        mut requested: u32,
        page_size: &mut u32,
    ) -> MemoryResult<ScrollResponse> {
        loop {
            match self.scroll_page(builder.clone().limit(requested)).await {
                Ok(page) => return Ok(page),
                Err(error)
                    if matches!(error.terminal(), QdrantError::ResponseError { status }
                        if status.message().contains("Limit exceeded")
                            && status.message().contains("for \"limit\"")) =>
                {
                    let Some(server_limit) = self
                        .collection_query_limit(collection)
                        .await?
                        .filter(|max| *max > 0 && *max < requested)
                    else {
                        return Err(qdrant_error(error));
                    };
                    // Retry the same cursor with the server's allowed page size.
                    *page_size = server_limit;
                    requested = server_limit;
                }
                Err(error) => return Err(qdrant_error(error)),
            }
        }
    }

    async fn distinct_facets(
        &self,
        collection: &str,
        field: &str,
        projection: &PayloadIncludeSelector,
    ) -> Option<BTreeSet<String>> {
        let request = FacetCountsBuilder::new(collection, field)
            .limit(DISTINCT_FACET_LIMIT as u64)
            .exact(true);
        let (info, response) = tokio::try_join!(
            self.retry_request(|client| client.collection_info(collection)),
            self.retry_request(|client| client.facet(request.clone())),
        )
        .ok()?;
        // A UUID facet returns strings but omits stored strings that are not UUIDs.
        if info.result?.payload_schema.get(field)?.data_type != PayloadSchemaType::Keyword as i32 {
            return None;
        }
        let values = complete_string_facets(response.hits)?;

        // Qdrant facets also count array members. Verify one scalar, non-control
        // point per value; an ambiguous sample sends the whole read to the scroll.
        let candidates: Vec<_> = values.iter().collect();
        for batch in candidates.chunks(QDRANT_KEYWORD_PAGE_SIZE as usize) {
            let queries = batch
                .iter()
                .map(|value| {
                    QueryPointsBuilder::new(collection)
                        .filter(Filter::must([Condition::matches(field, (*value).clone())]))
                        .limit(1)
                        .with_payload(projection.clone())
                        .with_vectors(false)
                        .build()
                })
                .collect::<Vec<_>>();
            let request = QueryBatchPointsBuilder::new(collection, queries);
            let response = self
                .retry_request(|client| client.query_batch(request.clone()))
                .await
                .ok()?;
            if response.result.len() != batch.len() {
                return None;
            }
            for (result, value) in response.result.into_iter().zip(batch) {
                let point = result.result.into_iter().next()?;
                let payload = json_from_payload(point.payload).ok()?;
                if is_control_point(point.id.as_ref(), &payload)
                    || !is_recall_payload(&payload)
                    || json_field_string(&payload, field) != Some(value.as_str())
                {
                    return None;
                }
            }
        }

        Some(values)
    }

    async fn search_keyword(
        &self,
        collection: &str,
        filter: &MemoryFilter,
        text: &str,
        limit: usize,
    ) -> MemoryResult<Vec<VectorSearchHit>> {
        let text = text.to_lowercase();
        let terms: Vec<_> = text.split_whitespace().collect();
        self.search_keyword_matching(collection, filter, limit, terms.len(), |content| {
            let content = content.to_lowercase();
            terms.iter().filter(|term| content.contains(**term)).count()
        })
        .await
    }

    async fn search_keyword_matching(
        &self,
        collection: &str,
        filter: &MemoryFilter,
        limit: usize,
        max_score: usize,
        score: impl Fn(&str) -> usize + Send,
    ) -> MemoryResult<Vec<VectorSearchHit>> {
        let mut builder = ScrollPointsBuilder::new(collection)
            .with_payload(true)
            .with_vectors(false);
        if let Some(native_filter) = qdrant_keyword_filter(filter) {
            builder = builder.filter(native_filter);
        }

        let mut page_size = QDRANT_KEYWORD_PAGE_SIZE;
        let mut cursor: Option<PointId> = None;
        let mut visited = 0u64;
        // Best-first by hit count, then by Qdrant's default point-ID traversal order.
        let mut top: BTreeMap<(Reverse<usize>, u64), VectorPoint> = BTreeMap::new();
        'pages: loop {
            // Keep the initial read small for a small top-k. A continuation uses the
            // full bounded page size unless the server has a lower limit.
            let requested = if cursor.is_none() {
                page_size.min(scroll_candidate_limit(limit))
            } else {
                page_size
            };
            let mut page_builder = builder.clone();
            if let Some(cursor) = &cursor {
                page_builder = page_builder.offset(cursor.clone());
            }
            let page = self
                .bounded_scroll_page(collection, page_builder, requested, &mut page_size)
                .await?;
            let next = page.next_page_offset;
            if next.as_ref().is_some_and(|next| {
                page.result.is_empty() || !scroll_cursor_advances(cursor.as_ref(), next)
            }) {
                return Err(MemoryError::Backend(
                    "Qdrant returned a non-advancing keyword scroll cursor".to_string(),
                ));
            }

            for point in page.result {
                visited += 1;
                let Some(content) = point.payload.get("content").and_then(Value::as_str) else {
                    continue;
                };
                let score = score(content);
                if score == 0
                    || (top.len() == limit
                        && top
                            .last_key_value()
                            .is_some_and(|((Reverse(worst), _), _)| score <= *worst))
                {
                    continue;
                }
                let Some(point) = filtered_retrieved_point(point, filter)? else {
                    continue;
                };
                top.insert((Reverse(score), visited), point);
                if top.len() > limit {
                    top.pop_last();
                }
                // A later point can at most tie these scores and loses the point-ID tiebreak.
                if top.len() == limit
                    && top
                        .last_key_value()
                        .is_some_and(|((Reverse(worst), _), _)| *worst == max_score)
                {
                    break 'pages;
                }
            }

            if next.is_none() {
                break;
            }
            cursor = next;
        }
        Ok(top
            .into_iter()
            .map(|((Reverse(score), _), point)| VectorSearchHit {
                point,
                score: score as f32,
            })
            .collect())
    }

    pub fn memory_backend(
        self,
        collection: impl Into<String>,
    ) -> MemoryResult<VectorMemoryBackend<Self>> {
        VectorMemoryBackend::new(self, VectorMemoryConfig::new(collection))
    }

    pub async fn preflight(config: QdrantVectorStoreConfig) -> MemoryResult<QdrantPreflightReport> {
        preflight_qdrant(config).await
    }

    /// Convert `VectorPoint`s and upsert them. `wait=true` blocks until the collection index is
    /// updated; `wait=false` returns as soon as the server has accepted the batch (used during bulk
    /// import to pipeline batches and issue one final wait at the end).
    pub(crate) async fn upsert_points_internal(
        &self,
        collection: &str,
        points: Vec<VectorPoint>,
        wait: bool,
    ) -> MemoryResult<()> {
        self.write_points(collection, points, wait, false).await
    }

    async fn write_points(
        &self,
        collection: &str,
        points: Vec<VectorPoint>,
        wait: bool,
        insert_only: bool,
    ) -> MemoryResult<()> {
        if points.is_empty() {
            return Ok(());
        }
        let scoped: HashMap<_, _> = points
            .iter()
            .filter_map(|point| {
                let digest = point.payload.get("point_digest")?.as_str()?;
                Some((qdrant_point_id(&point.id), digest))
            })
            .collect();
        if !scoped.is_empty() {
            let request = GetPointsBuilder::new(
                collection,
                scoped
                    .keys()
                    .cloned()
                    .map(PointId::from)
                    .collect::<Vec<_>>(),
            )
            .with_payload(PayloadIncludeSelector {
                fields: vec!["point_digest".into()],
            });
            let existing = self
                .retry_request(|client| client.get_points(request.clone()))
                .await
                .map_err(qdrant_error)?;
            for point in existing.result {
                let payload = json_from_payload(point.payload)?;
                if point.id.is_none_or(|id| {
                    scoped.get(&point_id_to_string(&id)).copied()
                        != payload["point_digest"].as_str()
                }) {
                    return Err(MemoryError::InvalidFile(
                        "scoped Qdrant point digest collision".into(),
                    ));
                }
            }
        }
        let layout = self.vector_layout(collection).await?;
        let qdrant_points = points
            .into_iter()
            .map(|mut point| {
                strip_internal_payload_fields(&mut point.payload);
                hybrid::point(
                    layout,
                    resolve_lookup_point_id(&point.id),
                    point.vector,
                    point.payload,
                )
            })
            .collect::<MemoryResult<Vec<_>>>()?;
        let mut builder = UpsertPointsBuilder::new(collection, qdrant_points).wait(wait);
        if insert_only {
            builder = builder
                .update_mode(UpdateMode::InsertOnly)
                .ordering(WriteOrdering {
                    r#type: WriteOrderingType::Strong as i32,
                });
            self.client
                .upsert_points(builder)
                .await
                .map_err(qdrant_error)?;
            return Ok(());
        }
        self.retry_request(|client| client.upsert_points(builder.clone()))
            .await
            .map_err(qdrant_error)?;
        Ok(())
    }

    /// Scroll every point ID together with a canonical SHA-256 digest of its mutable payload.
    pub(crate) async fn scroll_all_payload_digests(
        &self,
        collection: &str,
        batch: u32,
    ) -> MemoryResult<HashMap<PhysicalPointId, String>> {
        let mut digests = HashMap::new();
        let mut offset: Option<PointId> = None;
        loop {
            let mut builder = ScrollPointsBuilder::new(collection)
                .limit(batch.max(1))
                .with_payload(true)
                .with_vectors(false);
            if let Some(off) = offset.clone() {
                builder = builder.offset(off);
            }
            let response = self.client.scroll(builder).await.map_err(qdrant_error)?;
            let next = response.next_page_offset.clone();
            for point in response.result {
                if let Some(id) = point.id.as_ref().and_then(PhysicalPointId::from_point_id) {
                    let payload = json_from_payload(point.payload)?;
                    digests.insert(id, canonical_payload_digest(&payload));
                }
            }
            match next {
                Some(next_offset) => offset = Some(next_offset),
                None => break,
            }
        }
        Ok(digests)
    }

    /// Delete physical `PointId`s directly without rehashing UUID or numeric IDs.
    async fn delete_physical_ids(
        &self,
        collection: &str,
        ids: Vec<PhysicalPointId>,
        batch: u32,
    ) -> MemoryResult<usize> {
        let total = ids.len();
        for chunk in ids.chunks(batch.max(1) as usize) {
            let point_ids: Vec<PointId> = chunk.iter().map(PhysicalPointId::to_point_id).collect();
            self.client
                .delete_points(
                    DeletePointsBuilder::new(collection)
                        .points(PointsIdsList { ids: point_ids })
                        .wait(true),
                )
                .await
                .map_err(qdrant_error)?;
        }
        Ok(total)
    }

    /// Delete `ids` (UUID strings) from `collection` on the target, batched to avoid
    /// oversized single requests. Used by incremental replication with `--prune`.
    async fn delete_ids(
        &self,
        collection: &str,
        ids: Vec<String>,
        batch: u32,
    ) -> MemoryResult<usize> {
        let total = ids.len();
        for chunk in ids.chunks(batch.max(1) as usize) {
            let point_ids: Vec<PointId> = chunk
                .iter()
                .map(|id| parse_physical_point_id(id).unwrap_or_else(|| id.clone().into()))
                .collect();
            self.client
                .delete_points(
                    DeletePointsBuilder::new(collection)
                        .points(PointsIdsList { ids: point_ids })
                        .wait(true),
                )
                .await
                .map_err(qdrant_error)?;
        }
        Ok(total)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QdrantPreflightReport {
    pub grpc_url: String,
    pub rest_url: String,
    pub grpc_version: String,
    pub rest_status: u16,
}

pub async fn preflight_qdrant(
    config: QdrantVectorStoreConfig,
) -> MemoryResult<QdrantPreflightReport> {
    let config = config.normalized()?;
    let client = preflight_client(&config)?;
    preflight_endpoints(&config, &client).await
}

/// Separate endpoint health from the authorization to inspect the configured collection.
#[derive(Debug)]
pub struct QdrantCollectionPreflight {
    pub endpoints: MemoryResult<QdrantPreflightReport>,
    /// A successful access check returns whether the collection exists.
    pub collection_exists: MemoryResult<bool>,
}

/// Probe only the named collection with a read-only gRPC request.
/// Both checks run so a REST health error does not obscure the gRPC result.
pub async fn preflight_qdrant_collection(
    config: QdrantVectorStoreConfig,
    collection: &str,
) -> MemoryResult<QdrantCollectionPreflight> {
    let config = config.normalized()?;
    let client = preflight_client(&config)?;
    let (endpoints, collection_exists) = tokio::join!(
        preflight_endpoints(&config, &client),
        client.collection_exists(collection)
    );
    let collection_exists = collection_exists.map_err(|error| {
        MemoryError::Backend(format!(
            "Qdrant gRPC CollectionExists at {}: {}",
            endpoint_origin(&config.url),
            qdrant_preflight_grpc_status(error)
        ))
    });
    Ok(QdrantCollectionPreflight {
        endpoints,
        collection_exists,
    })
}

fn preflight_client(config: &QdrantVectorStoreConfig) -> MemoryResult<Qdrant> {
    let mut builder = Qdrant::from_url(&config.url)
        .timeout(Duration::from_secs(3))
        .connect_timeout(Duration::from_secs(3))
        .skip_compatibility_check();
    if let Some(api_key) = &config.api_key {
        builder = builder.api_key(api_key.clone());
    }
    builder
        .build()
        .map_err(|error| MemoryError::Backend(error.to_string()))
}

fn endpoint_origin(endpoint: &str) -> String {
    reqwest::Url::parse(endpoint)
        .map(|url| url.origin().ascii_serialization())
        .unwrap_or_else(|_| "configured endpoint".into())
}

fn qdrant_preflight_grpc_status(error: QdrantError) -> String {
    let (status, retry_after) = match error {
        QdrantError::ResponseError { status } => (status, None),
        QdrantError::ResourceExhaustedError {
            status,
            retry_after_seconds,
        } => (status, Some(retry_after_seconds)),
        error => return error.to_string(),
    };
    let code = status.code();
    let mut diagnostic = format!("{code:?} ({})", code as i32);
    if let Some(seconds) = retry_after {
        diagnostic.push_str(&format!(", retry after {seconds}s"));
    }
    diagnostic
}

async fn preflight_endpoints(
    config: &QdrantVectorStoreConfig,
    client: &Qdrant,
) -> MemoryResult<QdrantPreflightReport> {
    let health = client.health_check().await.map_err(|error| {
        MemoryError::Backend(format!(
            "Qdrant gRPC preflight failed for {}: {}; expected the gRPC endpoint (default :6334)",
            endpoint_origin(&config.url),
            qdrant_preflight_grpc_status(error)
        ))
    })?;

    let rest_url = rest_url(config);
    let rest_health_url = format!("{rest_url}/healthz");
    let rest_health_endpoint = reqwest::Url::parse(&rest_health_url)
        .map(|url| format!("{}{}", url.origin().ascii_serialization(), url.path()))
        .unwrap_or_else(|_| "configured REST endpoint".into());
    let client = build_rest_client(&rest_health_url, config.no_proxy, Duration::from_secs(3))?;
    let mut request = client.get(rest_health_url);
    if let Some(api_key) = &config.api_key {
        request = request.header("api-key", api_key);
    }
    let response = request.send().await.map_err(|error| {
        MemoryError::Backend(format!(
            "Qdrant REST preflight failed for {rest_health_endpoint}: {}; expected the REST endpoint (default :6333)",
            error.without_url()
        ))
    })?;
    let status = response.status();
    if !status.is_success() {
        let guidance = match status {
            reqwest::StatusCode::UNAUTHORIZED | reqwest::StatusCode::FORBIDDEN => {
                ". Check authentication or proxy access policy for this REST endpoint"
            }
            _ => "",
        };
        return Err(MemoryError::Backend(format!(
            "Qdrant REST preflight failed for {rest_health_endpoint} with HTTP {status}{guidance}"
        )));
    }

    Ok(QdrantPreflightReport {
        grpc_url: config.url.clone(),
        rest_url,
        grpc_version: health.version,
        rest_status: status.as_u16(),
    })
}

/// Fixed-size striped mutex table for serializing in-process per-point counter updates
/// (`access_count`, `useful_count`) without unbounded memory growth.
const COUNTER_LOCK_STRIPES: usize = 256;

fn counter_stripe_lock(collection: &str, point_key: &str) -> &'static tokio::sync::Mutex<()> {
    static STRIPES: OnceLock<Vec<tokio::sync::Mutex<()>>> = OnceLock::new();
    let stripes = STRIPES.get_or_init(|| {
        (0..COUNTER_LOCK_STRIPES)
            .map(|_| tokio::sync::Mutex::new(()))
            .collect()
    });
    // FNV-1a 64-bit hash for deterministic, allocation-free striping.
    let mut hash: u64 = 0xcbf29ce484222325;
    for byte in collection.bytes().chain([0u8]).chain(point_key.bytes()) {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x00000100000001b3);
    }
    &stripes[(hash as usize) % COUNTER_LOCK_STRIPES]
}

/// Monotonic saturating merge for `u32` access counters and timestamps.
#[allow(dead_code)]
pub(crate) fn monotonic_counter_merge(
    current_count: u32,
    current_last: Option<chrono::DateTime<chrono::Utc>>,
    observed_at: chrono::DateTime<chrono::Utc>,
) -> (u32, chrono::DateTime<chrono::Utc>) {
    let next_count = current_count.saturating_add(1);
    let next_last = current_last.map_or(observed_at, |last| last.max(observed_at));
    (next_count, next_last)
}

impl VectorStore for QdrantVectorStore {
    fn collection_present(&self, collection: &str) -> BoxFuture<'_, MemoryResult<bool>> {
        let collection = collection.to_owned();
        async move {
            self.retry_request(|client| client.collection_exists(&collection))
                .await
                .map_err(qdrant_error)
        }
        .boxed()
    }

    fn list_collections(&self) -> BoxFuture<'_, MemoryResult<Vec<String>>> {
        async move {
            let response = self
                .retry_request(|client| client.list_collections())
                .await
                .map_err(qdrant_error)?;
            let mut names: Vec<String> = response
                .collections
                .into_iter()
                .map(|entry| entry.name)
                .collect();
            names.sort();
            names.dedup();
            Ok(names)
        }
        .boxed()
    }

    fn collection_vector_size(
        &self,
        collection: &str,
    ) -> BoxFuture<'_, MemoryResult<Option<usize>>> {
        let collection = collection.to_owned();
        async move { Ok(self.vector_layout(&collection).await?.dimensions) }.boxed()
    }

    fn control_journal(&self, collection: &str) -> Option<crate::control::ControlJournal> {
        Some(crate::control::ControlJournal::new(
            control::QdrantControlStorage::new(self.client.clone(), collection),
        ))
    }

    fn ensure_collection(&self, collection: VectorCollection) -> BoxFuture<'_, MemoryResult<()>> {
        async move {
            if self.collection_present(&collection.name).await? {
                return Ok(());
            }

            // Tune at the collection level so the config is explicit and inspectable:
            // an HNSW graph sized for this scale, and (opt-in) Int8 scalar quantization that
            // keeps 4x-smaller vectors in RAM for fast scoring while full-precision originals
            // stay on disk for rescoring. The default stays Float32.
            let mut builder = CreateCollectionBuilder::new(&collection.name).hnsw_config(
                HnswConfigDiffBuilder::default()
                    .m(QDRANT_HNSW_M)
                    .ef_construct(QDRANT_HNSW_EF_CONSTRUCT),
            );
            let dense = VectorParamsBuilder::new(
                collection.dimensions as u64,
                qdrant_distance(collection.distance),
            );
            if collection.dimensions == 384 && collection.distance == Distance::Cosine {
                builder = hybrid::configure(builder, dense);
            } else {
                builder = builder.vectors_config(dense);
            }
            if collection.quantization == VectorQuantization::Int8 {
                builder = builder.quantization_config(
                    ScalarQuantizationBuilder::default()
                        .r#type(QuantizationType::Int8 as i32)
                        .quantile(QDRANT_QUANT_QUANTILE)
                        .always_ram(true),
                );
            }

            self.retry_request(|client| client.create_collection(builder.clone()))
                .await
                .map_err(qdrant_error)?;
            Ok(())
        }
        .boxed()
    }

    fn ensure_payload_indexes<'a>(
        &'a self,
        collection: &'a str,
        indexes: &'a [PayloadIndex],
    ) -> BoxFuture<'a, MemoryResult<()>> {
        async move {
            if indexes.is_empty() {
                return Ok(());
            }
            let existing = self.existing_payload_index_fields(collection).await?;
            for index in indexes {
                let native = ensure_qdrant_field_name(&index.field);
                if existing.contains(&native) || existing.contains(index.field.as_str()) {
                    continue;
                }
                self.create_payload_index_rpc(collection, index.clone())
                    .await?;
            }
            Ok(())
        }
        .boxed()
    }

    fn ensure_payload_index(
        &self,
        collection: &str,
        index: PayloadIndex,
    ) -> BoxFuture<'_, MemoryResult<()>> {
        let collection = collection.to_string();
        async move {
            let existing = self.existing_payload_index_fields(&collection).await?;
            let native = ensure_qdrant_field_name(&index.field);
            if existing.contains(&native) || existing.contains(index.field.as_str()) {
                return Ok(());
            }
            self.create_payload_index_rpc(&collection, index).await
        }
        .boxed()
    }

    fn upsert(
        &self,
        collection: &str,
        points: Vec<VectorPoint>,
    ) -> BoxFuture<'_, MemoryResult<()>> {
        let collection = collection.to_string();
        async move { self.upsert_points_internal(&collection, points, true).await }.boxed()
    }

    fn insert_revision_points(
        &self,
        collection: &str,
        points: Vec<VectorPoint>,
    ) -> BoxFuture<'_, MemoryResult<()>> {
        let collection = collection.to_owned();
        async move { self.write_points(&collection, points, true, true).await }.boxed()
    }

    fn record_revision_usefulness(
        &self,
        collection: &str,
        id: &str,
    ) -> BoxFuture<'_, MemoryResult<()>> {
        use qdrant_client::qdrant::{Condition, SetPayloadPointsBuilder};
        let collection = collection.to_owned();
        let id = id.to_owned();
        async move {
            let _guard = counter_stripe_lock(&collection, &id).lock().await;
            const MAX_CAS_ATTEMPTS: usize = 8;
            for _ in 0..MAX_CAS_ATTEMPTS {
                let Some(point) = self.get(&collection, &id).await? else {
                    return Ok(());
                };
                let current = point.payload["useful_count"]
                    .as_u64()
                    .and_then(|value| u32::try_from(value).ok())
                    .unwrap_or_default();
                let next = current.saturating_add(1);
                let expected = if current == 0 {
                    Filter::should([
                        Condition::is_empty("useful_count"),
                        Condition::matches("useful_count", 0_i64),
                    ])
                    .into()
                } else {
                    Condition::matches("useful_count", i64::from(current))
                };
                let selector =
                    Filter::must([Condition::has_id([resolve_lookup_point_id(&id)]), expected]);
                let payload = Payload::try_from(serde_json::json!({"useful_count": next}))
                    .map_err(|error| MemoryError::InvalidFile(error.to_string()))?;
                self.client
                    .set_payload(
                        SetPayloadPointsBuilder::new(&collection, payload)
                            .points_selector(selector)
                            .wait(true),
                    )
                    .await
                    .map_err(qdrant_error)?;
                // Verify the conditional CAS update advanced the counter monotonically.
                if let Some(after) = self.get(&collection, &id).await? {
                    let observed = after.payload["useful_count"]
                        .as_u64()
                        .and_then(|value| u32::try_from(value).ok())
                        .unwrap_or_default();
                    if observed >= next {
                        return Ok(());
                    }
                } else {
                    return Ok(());
                }
            }
            Err(MemoryError::Backend(format!(
                "useful_count CAS update contended after {MAX_CAS_ATTEMPTS} attempts for {id}"
            )))
        }
        .boxed()
    }

    fn compare_revision_state(
        &self,
        collection: &str,
        id: &str,
        expected: crate::MemoryState,
        staged: bool,
        mut replacement: JsonValue,
    ) -> BoxFuture<'_, MemoryResult<()>> {
        let collection = collection.to_owned();
        let point = resolve_lookup_point_id(id);
        strip_internal_payload_fields(&mut replacement);
        async move {
            let phase_field = format!("metadata.{}", crate::revision::PHASE);
            let phase = Condition::matches(phase_field.clone(), crate::revision::STAGED.to_owned());
            let mut predicate = Filter::must([Condition::has_id([point])]);
            if expected == crate::MemoryState::Active {
                predicate.must.push(
                    Filter::should([
                        Condition::matches("state", "active".to_owned()),
                        Condition::is_empty("state"),
                    ])
                    .into(),
                );
            } else {
                predicate.must.push(Condition::matches(
                    "state",
                    crate::revision::state_name(expected).to_owned(),
                ));
            }
            if staged {
                predicate.must.push(phase);
            } else {
                predicate.must_not.push(phase);
            }
            let payload = Payload::try_from(replacement)
                .map_err(|error| MemoryError::InvalidFile(error.to_string()))?;
            let request = SetPayloadPointsBuilder::new(&collection, payload)
                .points_selector(predicate)
                .wait(true)
                .ordering(WriteOrdering {
                    r#type: WriteOrderingType::Strong as i32,
                });
            match self.client.set_payload(request.clone()).await {
                Ok(_) => Ok(()),
                Err(QdrantError::ResponseError { status })
                    if status.message().contains("Index required") =>
                {
                    for field in ["state", &phase_field] {
                        self.ensure_payload_index(
                            &collection,
                            PayloadIndex {
                                field: field.to_owned(),
                            },
                        )
                        .await?;
                    }
                    self.client
                        .set_payload(request)
                        .await
                        .map_err(qdrant_error)?;
                    Ok(())
                }
                Err(error) => Err(qdrant_error(error)),
            }
        }
        .boxed()
    }

    fn upsert_no_wait(
        &self,
        collection: &str,
        points: Vec<VectorPoint>,
    ) -> BoxFuture<'_, MemoryResult<()>> {
        let collection = collection.to_string();
        async move {
            self.upsert_points_internal(&collection, points, false)
                .await
        }
        .boxed()
    }

    fn record_access<'a>(
        &'a self,
        collection: &'a str,
        hits: &'a [crate::SearchHit],
        at: chrono::DateTime<chrono::Utc>,
    ) -> BoxFuture<'a, MemoryResult<()>> {
        use futures_util::stream::{self, StreamExt};
        use qdrant_client::qdrant::{
            Condition, DatetimeRange, ScrollPointsBuilder, SetPayloadPointsBuilder, Timestamp,
        };
        static CAS_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        const MAX_CONCURRENCY: usize = 8;
        async move {
            if hits.is_empty() {
                return Ok(());
            }
            // Single batched payload-only GET replaces the old 2xN sequential GET loop.
            let lookup_ids: Vec<PointId> = hits
                .iter()
                .map(|hit| resolve_lookup_point_id(hit.record.id.as_str()))
                .collect();
            let batch_builder = GetPointsBuilder::new(collection, lookup_ids)
                .with_payload(true)
                .with_vectors(false);
            let batch_resp = self
                .retry_request(|client| client.get_points(batch_builder.clone()))
                .await
                .map_err(qdrant_error)?;
            let mut by_id: HashMap<String, VectorPoint> =
                HashMap::with_capacity(batch_resp.result.len());
            for raw in batch_resp.result {
                if let Some(point) = retrieved_memory_point(raw)? {
                    if let Some(logical) = point.payload.get("id").and_then(JsonValue::as_str) {
                        by_id.insert(logical.to_owned(), point.clone());
                    }
                    by_id.entry(point.id.clone()).or_insert(point);
                }
            }

            let mut targets = Vec::with_capacity(hits.len());
            for hit in hits {
                let record = &hit.record;
                let id_str = record.id.to_string();
                let point = if let Some(found) = by_id.remove(&id_str) {
                    Some(found)
                } else {
                    let scope = record.project.as_ref().map_or_else(
                        || Condition::is_empty("project"),
                        |p| Condition::matches("project", p.clone()),
                    );
                    let identity_filter = Filter::must([
                        Condition::matches("node_id", record.node_id.clone()),
                        Condition::matches("id", id_str.clone()),
                        scope,
                    ]);
                    let response = self
                        .retry_request(|client| {
                            client.scroll(
                                ScrollPointsBuilder::new(collection)
                                    .filter(identity_filter.clone())
                                    .limit(2)
                                    .with_payload(true)
                                    .with_vectors(false),
                            )
                        })
                        .await
                        .map_err(qdrant_error)?;
                    match response.result.len() {
                        0 => None,
                        1 => {
                            let raw = response.result.into_iter().next().expect("len == 1");
                            retrieved_memory_point(raw)?
                        }
                        _ => {
                            return Err(MemoryError::Backend(format!(
                                "ambiguous access_count update for {id_str}: multiple points matched logical selector"
                            )));
                        }
                    }
                };
                if let Some(point) = point {
                    let key = point
                        .payload
                        .get(PHYSICAL_ID_FIELD)
                        .and_then(JsonValue::as_str)
                        .unwrap_or(&id_str)
                        .to_owned();
                    let pid = resolve_lookup_point_id(&key);
                    targets.push((key, pid, point));
                }
            }

            let results: Vec<MemoryResult<()>> = stream::iter(targets)
                .map(|(physical_key, physical_id, fresh)| async move {
                    let _guard = counter_stripe_lock(collection, &physical_key).lock().await;
                    let observed_count = fresh.payload["access_count"]
                        .as_u64()
                        .and_then(|v| u32::try_from(v).ok())
                        .unwrap_or(0);
                    let observed_last = fresh.payload["last_access"]
                        .as_str()
                        .and_then(|s| chrono::DateTime::parse_from_rfc3339(s).ok())
                        .map(|dt| dt.with_timezone(&chrono::Utc));

                    let next_count = observed_count.saturating_add(1);
                    let seq = CAS_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let jitter_ns =
                        ((u64::from(std::process::id()) % 997) * 1_000 + (seq % 999) + 1) as i64;
                    let base = match observed_last {
                        Some(prev) => at.max(prev + chrono::Duration::nanoseconds(1)),
                        None => at,
                    };
                    let mut when = base + chrono::Duration::nanoseconds(jitter_ns);
                    if let Some(prev) = observed_last
                        && when <= prev
                    {
                        when = prev + chrono::Duration::nanoseconds(jitter_ns);
                    }

                    let matches_count =
                        Condition::matches("access_count", i64::from(observed_count));
                    let count_match = if observed_count == 0 {
                        Filter::should([Condition::is_empty("access_count"), matches_count]).into()
                    } else {
                        matches_count
                    };
                    let exact_last_match = match observed_last {
                        Some(prev) => {
                            let prev_ts = Timestamp {
                                seconds: prev.timestamp(),
                                nanos: prev.timestamp_subsec_nanos() as i32,
                            };
                            Condition::datetime_range(
                                "last_access",
                                DatetimeRange {
                                    gte: Some(prev_ts),
                                    lte: Some(prev_ts),
                                    ..Default::default()
                                },
                            )
                        }
                        None => Condition::is_empty("last_access"),
                    };
                    let selector = Filter::must([
                        Condition::has_id([physical_id]),
                        count_match,
                        exact_last_match,
                    ]);
                    let payload = Payload::try_from(serde_json::json!({
                        "access_count": i64::from(next_count),
                        "last_access": when.to_rfc3339_opts(chrono::SecondsFormat::Nanos, true),
                    }))
                    .map_err(|error| MemoryError::InvalidFile(error.to_string()))?;
                    self.retry_request(|client| {
                        client.set_payload(
                            SetPayloadPointsBuilder::new(collection, payload.clone())
                                .points_selector(selector.clone())
                                .wait(false),
                        )
                    })
                    .await
                    .map_err(qdrant_error)?;
                    Ok(())
                })
                .buffer_unordered(MAX_CONCURRENCY)
                .collect()
                .await;
            for result in results {
                result?;
            }
            Ok(())
        }
        .boxed()
    }

    fn flush_upsert(&self, _collection: &str) -> BoxFuture<'_, MemoryResult<()>> {
        // Qdrant rejects empty `upsert_points` requests with `Bad request: Empty update request`.
        // Callers send the final batch with `upsert(..., wait=true)` instead.
        async { Ok(()) }.boxed()
    }

    fn delete_points(
        &self,
        collection: &str,
        ids: &[String],
    ) -> BoxFuture<'_, MemoryResult<usize>> {
        let collection = collection.to_string();
        let compat_point = qdrant_point_id(crate::COMPAT_POINT_ID);
        let ids: Vec<String> = ids
            .iter()
            .filter(|id| id.as_str() != crate::COMPAT_POINT_ID)
            .map(|id| {
                if parse_physical_point_id(id).is_some() {
                    id.clone()
                } else {
                    qdrant_point_id(id)
                }
            })
            .filter(|pid| *pid != compat_point && pid.as_str() != format!("uuid:{compat_point}"))
            .collect();
        async move {
            if ids.is_empty() {
                return Ok(0);
            }
            self.delete_ids(&collection, ids, 256).await
        }
        .boxed()
    }

    fn search(
        &self,
        collection: &str,
        search: VectorSearch,
    ) -> BoxFuture<'_, MemoryResult<Vec<VectorSearchHit>>> {
        let collection = collection.to_string();
        async move {
            match search.source {
                VectorSearchSource::Vector | VectorSearchSource::Hybrid
                    if search.vector.is_some() =>
                {
                    let layout = self.vector_layout(&collection).await?;
                    let mut builder = QueryPointsBuilder::new(&collection)
                        .query(search.vector.expect("vector checked above"))
                        .limit(search.limit as u64)
                        .with_payload(true);
                    if layout.named {
                        builder = builder.using(hybrid::DENSE);
                    }
                    if let Some(filter) = qdrant_filter(&search.filter) {
                        builder = builder.filter(filter);
                    }
                    let response = self
                        .retry_request(|client| client.query(builder.clone()))
                        .await
                        .map_err(qdrant_error)?;
                    response
                        .result
                        .into_iter()
                        .filter_map(|point| scored_point_to_hit(point, &search.filter).transpose())
                        .collect()
                }
                VectorSearchSource::Vector => Ok(Vec::new()),
                VectorSearchSource::Keyword | VectorSearchSource::Hybrid => {
                    if search.limit == 0 {
                        return Ok(Vec::new());
                    }
                    let text = search.text.as_deref().unwrap_or_default().trim();
                    if !text.is_empty() {
                        if self.vector_layout(&collection).await?.lexical
                            && let Some(hits) = self
                                .scoped_sparse_search(
                                    &collection,
                                    &search.filter,
                                    text,
                                    search.limit,
                                )
                                .await?
                        {
                            return Ok(hits);
                        }
                        return self
                            .search_keyword(&collection, &search.filter, text, search.limit)
                            .await;
                    }
                    // Control rows do not consume the bounded memory candidate budget.
                    let builder = scroll_builder(&collection, &search.filter).with_payload(true);
                    let mut budget = scroll_candidate_limit(search.limit);
                    let mut cursor: Option<PointId> = None;
                    let mut matches = Vec::new();
                    while budget > 0 {
                        let mut request = builder.clone().limit(budget);
                        if let Some(cursor) = &cursor {
                            request = request.offset(cursor.clone());
                        }
                        let page = self.scroll_page(request).await.map_err(qdrant_error)?;
                        budget = 0;
                        for raw in page.result {
                            let Some(point) = retrieved_memory_point(raw)? else {
                                budget += 1;
                                continue;
                            };
                            if payload_matches_filter(&point.payload, &search.filter) {
                                matches.push(VectorSearchHit { point, score: 1.0 });
                                if matches.len() == search.limit {
                                    return Ok(matches);
                                }
                            }
                        }
                        let Some(next) = page.next_page_offset else {
                            break;
                        };
                        if budget > 0 && !scroll_cursor_advances(cursor.as_ref(), &next) {
                            return Err(MemoryError::Backend(
                                "Qdrant returned a non-advancing browse scroll cursor".to_string(),
                            ));
                        }
                        cursor = Some(next);
                    }
                    Ok(matches)
                }
            }
        }
        .boxed()
    }

    fn get(
        &self,
        collection: &str,
        point_id: &str,
    ) -> BoxFuture<'_, MemoryResult<Option<VectorPoint>>> {
        let collection = collection.to_string();
        let point_id = point_id.to_string();
        async move {
            self.get_point_with_options(&collection, &point_id, true)
                .await
        }
        .boxed()
    }

    fn search_goal_keywords<'a>(
        &'a self,
        collection: &'a str,
        filter: MemoryFilter,
        goal: &str,
        limit: usize,
    ) -> BoxFuture<'a, MemoryResult<Vec<VectorSearchHit>>> {
        let evidence = GoalEvidence::new(goal);
        async move {
            if evidence.is_empty() || limit == 0 {
                return Ok(Vec::new());
            }
            self.search_keyword_matching(
                collection,
                &filter,
                limit,
                evidence.max_score(),
                |content| evidence.score(content).unwrap_or(0),
            )
            .await
        }
        .boxed()
    }

    fn visit_payloads<'a>(
        &'a self,
        collection: &str,
        filter: MemoryFilter,
        visit: &'a mut (dyn FnMut(VectorPoint) -> MemoryResult<()> + Send),
    ) -> BoxFuture<'a, MemoryResult<()>> {
        let collection = collection.to_owned();
        async move {
            let mut builder = ScrollPointsBuilder::new(&collection)
                .with_payload(true)
                .with_vectors(false);
            let mut indexed = filter.clone();
            // Existing collections need no new payload indexes for checkpoint lookup.
            indexed.must.retain(|condition| {
                !matches!(condition, FilterCondition::Eq { field, .. } if field == "source" || field == "tags")
            });
            if let Some(native) = qdrant_keyword_filter(&indexed) {
                builder = builder.filter(native);
            }
            let mut cursor: Option<PointId> = None;
            let mut page_size = QDRANT_KEYWORD_PAGE_SIZE;
            loop {
                let mut request = builder.clone();
                if let Some(cursor) = &cursor {
                    request = request.offset(cursor.clone());
                }
                let page = self
                    .bounded_scroll_page(&collection, request, page_size, &mut page_size)
                    .await?;
                let next = page.next_page_offset;
                if next.as_ref().is_some_and(|next| {
                    page.result.is_empty() || !scroll_cursor_advances(cursor.as_ref(), next)
                }) {
                    return Err(MemoryError::Backend(
                        "Qdrant returned a non-advancing payload scroll cursor".to_string(),
                    ));
                }
                for point in page.result {
                    if let Some(point) = filtered_retrieved_point(point, &filter)? {
                        visit(point)?;
                    }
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
        let collection = collection.to_string();
        let field = field.to_string();
        async move {
            let mut builder = ScrollPointsBuilder::new(&collection).with_vectors(false);
            if let Some(projection) = distinct_payload_projection(&field) {
                if field.split('.').all(|part| !part.is_empty())
                    && is_safe_field_path(&field)
                    && let Some(values) =
                        self.distinct_facets(&collection, &field, &projection).await
                {
                    return Ok(values.into_iter().collect());
                }
                builder = builder.with_payload(projection);
            } else {
                // Qdrant's selector grammar cannot quote a quote or backslash in a key.
                builder = builder.with_payload(true);
            }

            let mut values = BTreeSet::new();
            let mut cursor: Option<PointId> = None;
            let mut page_size = QDRANT_KEYWORD_PAGE_SIZE;
            loop {
                let mut request = builder.clone();
                if let Some(cursor) = &cursor {
                    request = request.offset(cursor.clone());
                }
                let page = self
                    .bounded_scroll_page(&collection, request, page_size, &mut page_size)
                    .await?;
                let next = page.next_page_offset;
                if next.as_ref().is_some_and(|next| {
                    page.result.is_empty() || !scroll_cursor_advances(cursor.as_ref(), next)
                }) {
                    return Err(MemoryError::Backend(
                        "Qdrant returned a non-advancing distinct payload scroll cursor".into(),
                    ));
                }
                for point in page.result {
                    if let Some(point) = retrieved_memory_point(point)?
                        && let Some(value) = json_field_string(&point.payload, &field)
                    {
                        values.insert(value.to_owned());
                    }
                }
                if next.is_none() {
                    break;
                }
                cursor = next;
            }
            Ok(values.into_iter().collect())
        }
        .boxed()
    }

    fn capabilities(&self) -> VectorStoreCapabilities {
        VectorStoreCapabilities {
            supports_server_side_hybrid: false,
            supports_sparse: false,
        }
    }

    fn uses_payload_keyword_scan(&self) -> bool {
        true
    }
}

/// Copy every point of `collection` from `source` into `target` (scroll + upsert, batched). The
/// target collection is created if missing (dimensions inferred from the first point, cosine
/// distance). Upsert is keyed by point id, so this MERGES rather than clobbers. Returns the number
/// of points copied — the primitive behind `artesian replicate` for local <-> LAN Qdrant sync.
pub async fn replicate_collection(
    source: &QdrantVectorStore,
    target: &QdrantVectorStore,
    source_collection: &str,
    target_collection: &str,
    batch: u32,
) -> MemoryResult<usize> {
    let mut offset: Option<PointId> = None;
    let mut ensured = false;
    let mut total = 0usize;
    loop {
        let mut builder = ScrollPointsBuilder::new(source_collection)
            .limit(batch.max(1))
            .with_payload(true)
            .with_vectors(true);
        if let Some(off) = offset.clone() {
            builder = builder.offset(off);
        }
        let response = source.client.scroll(builder).await.map_err(qdrant_error)?;
        let next = response.next_page_offset.clone();
        let retrieved = response.result;
        if retrieved.is_empty() {
            break;
        }
        if !ensured {
            let dimensions = source
                .vector_layout(source_collection)
                .await?
                .dimensions
                .ok_or_else(|| {
                    MemoryError::Backend("source collection has no supported dense vector".into())
                })?;
            target
                .ensure_collection(VectorCollection {
                    name: target_collection.to_string(),
                    dimensions,
                    distance: Distance::Cosine,
                    quantization: VectorQuantization::default(),
                })
                .await?;
            ensured = true;
        }
        total += retrieved.len();
        // Preserve the original id, vector, and payload (a raw point copy, not a re-embed).
        let layout = target.vector_layout(target_collection).await?;
        let points = retrieved
            .into_iter()
            .map(|point| hybrid::replica_point(layout, point))
            .collect::<MemoryResult<Vec<_>>>()?;
        target
            .client
            .upsert_points(UpsertPointsBuilder::new(target_collection, points).wait(true))
            .await
            .map_err(qdrant_error)?;
        match next {
            Some(next_offset) => offset = Some(next_offset),
            None => break,
        }
    }
    Ok(total)
}

/// Report returned by `replicate_collection_incremental`.
#[derive(Debug, Clone, Default)]
pub struct ReplicateReport {
    /// Points upserted to the target (new or changed).
    pub upserted: usize,
    /// Points removed from the target because they are no longer in the source (`--prune` only).
    pub deleted: usize,
    /// Points present in both source and target with matching IDs — not re-sent.
    pub unchanged: usize,
}

/// Typed representation of a physical Qdrant `PointId` so incremental replication never
/// rehashes already-physical UUID or numeric IDs via `qdrant_point_id()`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum PhysicalPointId {
    Uuid(String),
    Num(u64),
}

impl PhysicalPointId {
    fn from_point_id(id: &PointId) -> Option<Self> {
        match &id.point_id_options {
            Some(PointIdOptions::Uuid(uuid)) => Some(Self::Uuid(uuid.clone())),
            Some(PointIdOptions::Num(num)) => Some(Self::Num(*num)),
            None => None,
        }
    }

    fn to_point_id(&self) -> PointId {
        match self {
            Self::Uuid(uuid) => PointId::from(uuid.clone()),
            Self::Num(num) => PointId::from(*num),
        }
    }
}

fn canonicalize_json(value: &JsonValue) -> JsonValue {
    match value {
        JsonValue::Object(map) => {
            let mut sorted = BTreeMap::new();
            for (k, v) in map {
                sorted.insert(k.clone(), canonicalize_json(v));
            }
            let mut out = serde_json::Map::with_capacity(sorted.len());
            for (k, v) in sorted {
                out.insert(k, v);
            }
            JsonValue::Object(out)
        }
        JsonValue::Array(items) => JsonValue::Array(items.iter().map(canonicalize_json).collect()),
        _ => value.clone(),
    }
}

fn canonical_payload_digest(payload: &JsonValue) -> String {
    use sha2::{Digest, Sha256};
    let canonical = canonicalize_json(payload);
    let bytes = serde_json::to_vec(&canonical).unwrap_or_default();
    format!("{:x}", Sha256::digest(bytes))
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ReplicationDiff {
    to_upsert: Vec<PhysicalPointId>,
    to_delete: Vec<PhysicalPointId>,
    unchanged: usize,
}

fn compute_replication_diff(
    source: &HashMap<PhysicalPointId, String>,
    target: &HashMap<PhysicalPointId, String>,
    prune: bool,
) -> ReplicationDiff {
    let mut to_upsert = Vec::new();
    let mut unchanged = 0usize;
    for (id, src_digest) in source {
        match target.get(id) {
            Some(dst_digest) if dst_digest == src_digest => unchanged += 1,
            _ => to_upsert.push(id.clone()),
        }
    }
    to_upsert.sort();
    let mut to_delete = if prune {
        target
            .keys()
            .filter(|id| !source.contains_key(*id))
            .cloned()
            .collect()
    } else {
        Vec::new()
    };
    to_delete.sort();
    ReplicationDiff {
        to_upsert,
        to_delete,
        unchanged,
    }
}

/// Incremental replication: scroll IDs and payload digests from both source and target, upsert
/// only the points whose IDs are absent from the target or whose mutable payload changed, and
/// optionally delete from the target any IDs that are no longer in the source. A full-copy
/// fallback is available via `replicate_collection`.
///
/// - `prune`: if `true`, delete target points whose IDs are not in the source.
/// - `batch`: number of points per scroll/upsert call.
pub async fn replicate_collection_incremental(
    source: &QdrantVectorStore,
    target: &QdrantVectorStore,
    source_collection: &str,
    target_collection: &str,
    prune: bool,
    batch: u32,
) -> MemoryResult<ReplicateReport> {
    // Phase 1: collect physical IDs + canonical payload digests from both endpoints.
    let source_digests = source
        .scroll_all_payload_digests(source_collection, batch)
        .await
        .map_err(|error| {
            MemoryError::Backend(format!(
                "failed to scroll source payloads from {source_collection}: {error}"
            ))
        })?;
    let target_digests = if target.collection_present(target_collection).await? {
        target
            .scroll_all_payload_digests(target_collection, batch)
            .await
            .map_err(|error| {
                MemoryError::Backend(format!(
                    "failed to scroll target payloads from {target_collection}: {error}"
                ))
            })?
    } else {
        HashMap::new()
    };

    // Phase 2: compute payload-aware diff on physical typed PointIds.
    let diff = compute_replication_diff(&source_digests, &target_digests, prune);

    let mut report = ReplicateReport {
        upserted: 0,
        deleted: 0,
        unchanged: diff.unchanged,
    };

    if diff.to_upsert.is_empty() && diff.to_delete.is_empty() {
        return Ok(report);
    }

    // Ensure target collection exists (infer dimensions from source layout).
    if !diff.to_upsert.is_empty() {
        let dimensions = source
            .vector_layout(source_collection)
            .await?
            .dimensions
            .ok_or_else(|| {
                MemoryError::Backend("source collection has no supported dense vector".into())
            })?;
        target
            .ensure_collection(VectorCollection {
                name: target_collection.into(),
                dimensions,
                distance: Distance::Cosine,
                quantization: VectorQuantization::default(),
            })
            .await?;
        let layout = target.vector_layout(target_collection).await?;

        // Pipeline batches with wait(false) and send the final non-empty batch with wait(true),
        // never emitting an empty UpsertPointsBuilder barrier (rejected by Qdrant 1.19.2).
        let chunks: Vec<Vec<PointId>> = diff
            .to_upsert
            .chunks(batch.max(1) as usize)
            .map(|id_chunk| id_chunk.iter().map(PhysicalPointId::to_point_id).collect())
            .collect();
        report.upserted += send_replicated_batches(
            chunks,
            |point_ids| async move {
                let response = source
                    .client
                    .get_points(
                        GetPointsBuilder::new(source_collection, point_ids)
                            .with_payload(true)
                            .with_vectors(true),
                    )
                    .await
                    .map_err(qdrant_error)?;
                response
                    .result
                    .into_iter()
                    .map(|point| hybrid::replica_point(layout, point))
                    .collect::<MemoryResult<Vec<_>>>()
            },
            |points, wait| async move {
                target
                    .client
                    .upsert_points(UpsertPointsBuilder::new(target_collection, points).wait(wait))
                    .await
                    .map_err(qdrant_error)?;
                Ok(())
            },
        )
        .await?;
    }

    // Phase 3: delete target-only points (prune mode).
    if !diff.to_delete.is_empty() {
        report.deleted = target
            .delete_physical_ids(target_collection, diff.to_delete, batch)
            .await?;
    }

    Ok(report)
}

async fn send_replicated_batches<I, P, Fetch, FetchFut, Upsert, UpsertFut>(
    chunks: Vec<I>,
    mut fetch: Fetch,
    mut upsert: Upsert,
) -> MemoryResult<usize>
where
    Fetch: FnMut(I) -> FetchFut,
    FetchFut: std::future::Future<Output = MemoryResult<Vec<P>>>,
    Upsert: FnMut(Vec<P>, bool) -> UpsertFut,
    UpsertFut: std::future::Future<Output = MemoryResult<()>>,
{
    let mut upserted = 0usize;
    let mut pending: Option<Vec<P>> = None;
    for chunk in chunks {
        let points = fetch(chunk).await?;
        if points.is_empty() {
            continue;
        }
        if let Some(prev) = pending.replace(points) {
            let n = prev.len();
            upsert(prev, false).await?;
            upserted += n;
        }
    }
    if let Some(last) = pending {
        let n = last.len();
        upsert(last, true).await?;
        upserted += n;
    }
    Ok(upserted)
}

/// Extract a point's single unnamed dense vector, if present (handles both the legacy `data`
/// field and the newer nested dense oneof).
/// Choose the Qdrant payload index type for a field so filters use the right index:
/// full-text for `content`, datetime for RFC 3339 timestamp fields (range/recency filtering),
/// integer for token counts, keyword for everything else (the equality-filter default).
fn qdrant_payload_field(field: &str) -> std::borrow::Cow<'_, str> {
    match field {
        "relations.subject" => std::borrow::Cow::Borrowed("relations[].subject"),
        "relations.object" => std::borrow::Cow::Borrowed("relations[].object"),
        _ => std::borrow::Cow::Borrowed(field),
    }
}

fn ensure_qdrant_field_name(field: &str) -> String {
    qdrant_payload_field(field).into_owned()
}

/// Return the explicit Qdrant `payload_schema` type name for an indexed payload field.
pub fn payload_schema_type(field: &str) -> &'static str {
    match payload_index_field_type(field) {
        FieldType::Text => "text",
        FieldType::Datetime => "datetime",
        FieldType::Integer => "integer",
        _ => "keyword",
    }
}

fn payload_index_field_type(field: &str) -> FieldType {
    match field {
        "content" => FieldType::Text,
        "project" => FieldType::Keyword,
        "created_at" | "updated_at" | "committed_at" | "event_start" | "stale_after"
        | "expires_at" => FieldType::Datetime,
        "tokens" | "token_count" => FieldType::Integer,
        _ => FieldType::Keyword,
    }
}

// Modern Qdrant servers (1.10+) return the unnamed dense vector through the
// `vector_output::Vector::Dense` oneof; older servers populate the now-deprecated
// flat `VectorOutput::data` field. Support both so replication works across versions.
#[allow(deprecated)]
fn extract_vector(vectors: &Option<VectorsOutput>) -> Option<Vec<f32>> {
    use qdrant_client::qdrant::vector_output::Vector as VectorKind;
    use qdrant_client::qdrant::vectors_output::VectorsOptions;
    let vector = match vectors.as_ref()?.vectors_options.as_ref()? {
        VectorsOptions::Vector(vector) => vector,
        VectorsOptions::Vectors(vectors) => vectors.vectors.get(hybrid::DENSE)?,
    };
    match vector.vector.as_ref() {
        Some(VectorKind::Dense(dense)) => Some(dense.data.clone()),
        Some(_) => None,
        None if !vector.data.is_empty() => Some(vector.data.clone()),
        None => None,
    }
}

impl VectorCollectionAdmin for QdrantVectorStore {
    fn active_collection(&self, alias: &str) -> BoxFuture<'_, MemoryResult<Option<String>>> {
        let alias = alias.to_string();
        async move {
            let aliases = self.client.list_aliases().await.map_err(qdrant_error)?;
            Ok(aliases
                .aliases
                .into_iter()
                .find(|candidate| candidate.alias_name == alias)
                .map(|candidate| candidate.collection_name))
        }
        .boxed()
    }

    fn swap_alias(
        &self,
        alias: &str,
        old_collection: Option<&str>,
        new_collection: &str,
    ) -> BoxFuture<'_, MemoryResult<()>> {
        let alias = alias.to_string();
        let old_collection = old_collection.map(str::to_string);
        let new_collection = new_collection.to_string();
        async move {
            if old_collection.as_deref() == Some(new_collection.as_str()) {
                return Ok(());
            }
            let mut actions = Vec::new();
            if old_collection.is_some() {
                actions.push(serde_json::json!({
                    "delete_alias": {
                        "alias_name": alias
                    }
                }));
            }
            actions.push(serde_json::json!({
                "create_alias": {
                    "collection_name": new_collection,
                    "alias_name": alias
                }
            }));
            let alias_url = format!("{}/collections/aliases", rest_url(&self.config));
            let client =
                build_rest_client(&alias_url, self.config.no_proxy, QDRANT_REQUEST_TIMEOUT)?;
            let mut request = client
                .post(alias_url)
                .json(&serde_json::json!({ "actions": actions }));
            if let Some(api_key) = &self.config.api_key {
                request = request.header("api-key", api_key);
            }
            let response = request
                .send()
                .await
                .map_err(|error| MemoryError::Backend(error.to_string()))?;
            if !response.status().is_success() {
                let status = response.status();
                let text = response.text().await.unwrap_or_default();
                return Err(MemoryError::Backend(format!(
                    "Qdrant alias swap failed with {status}: {text}"
                )));
            }
            Ok(())
        }
        .boxed()
    }

    fn snapshot_collection(
        &self,
        collection: &str,
        target_dir: &Path,
    ) -> BoxFuture<'_, MemoryResult<SnapshotReport>> {
        let collection = collection.to_string();
        let target_dir = target_dir.to_path_buf();
        async move {
            std::fs::create_dir_all(&target_dir)?;
            let snapshot = self
                .client
                .create_snapshot(collection.clone())
                .await
                .map_err(qdrant_error)?
                .snapshot_description
                .ok_or_else(|| {
                    MemoryError::Backend("Qdrant returned no snapshot description".to_string())
                })?;
            let path = target_dir.join(&snapshot.name);
            download_snapshot_file(&self.config, &collection, &snapshot.name, &path).await?;
            Ok(SnapshotReport {
                collection,
                snapshot_name: snapshot.name,
                path,
                size_bytes: u64::try_from(snapshot.size).ok(),
                checksum: snapshot.checksum,
            })
        }
        .boxed()
    }

    fn delete_collection(&self, collection: &str) -> BoxFuture<'_, MemoryResult<()>> {
        let collection = collection.to_string();
        async move {
            self.client
                .delete_collection(collection)
                .await
                .map_err(qdrant_error)?;
            Ok(())
        }
        .boxed()
    }
}

pub(crate) fn qdrant_distance(distance: Distance) -> qdrant_client::qdrant::Distance {
    match distance {
        Distance::Cosine => qdrant_client::qdrant::Distance::Cosine,
        Distance::Dot => qdrant_client::qdrant::Distance::Dot,
        Distance::Euclidean => qdrant_client::qdrant::Distance::Euclid,
    }
}

fn scroll_candidate_limit(limit: usize) -> u32 {
    u32::try_from(limit.saturating_mul(10)).unwrap_or(u32::MAX)
}

fn scroll_cursor_advances(current: Option<&PointId>, next: &PointId) -> bool {
    use PointIdOptions::{Num, Uuid};

    // Qdrant sorts numeric IDs before UUIDs and returns canonical UUIDs on the wire.
    // Forward the original cursor unchanged when requesting the next page.
    match (
        current.and_then(|id| id.point_id_options.as_ref()),
        next.point_id_options.as_ref(),
    ) {
        (_, None) | (Some(Uuid(_)), Some(Num(_))) => false,
        (None, Some(_)) | (Some(Num(_)), Some(Uuid(_))) => true,
        (Some(Num(current)), Some(Num(next))) => current < next,
        (Some(Uuid(current)), Some(Uuid(next))) => current < next,
    }
}

fn scroll_builder(collection: &str, filter: &MemoryFilter) -> ScrollPointsBuilder {
    let mut builder = ScrollPointsBuilder::new(collection);
    if let Some(filter) = qdrant_filter(filter) {
        builder = builder.filter(filter);
    }
    builder
}

fn qdrant_filter(filter: &MemoryFilter) -> Option<Filter> {
    if filter.is_empty() {
        return None;
    }

    Some(Filter {
        must: filter.must.iter().filter_map(qdrant_condition).collect(),
        should: filter.should.iter().filter_map(qdrant_condition).collect(),
        must_not: filter
            .must_not
            .iter()
            .filter_map(qdrant_condition)
            .collect(),
        min_should: None,
    })
}

fn qdrant_keyword_filter(filter: &MemoryFilter) -> Option<Filter> {
    if filter.is_empty() {
        return None;
    }
    // Push only a superset of the eligible points. For a disjunction, dropping one
    // unrepresentable arm would narrow the results before the Rust filter can see them.
    Some(Filter {
        must: filter
            .must
            .iter()
            .filter_map(qdrant_keyword_condition)
            .collect(),
        should: filter
            .should
            .iter()
            .map(qdrant_keyword_condition)
            .collect::<Option<_>>()
            .unwrap_or_default(),
        must_not: filter
            .must_not
            .iter()
            .filter_map(|condition| match condition {
                // Only exact native exclusions are safe. The old schema needs no state index.
                FilterCondition::Eq { field, .. } if field == "node_id" || field == "tags" => {
                    qdrant_keyword_condition(condition)
                }
                _ => None,
            })
            .collect(),
        min_should: None,
    })
}

fn qdrant_keyword_condition(condition: &FilterCondition) -> Option<Condition> {
    let field = match condition {
        FilterCondition::In { values, .. }
            if values
                .iter()
                .any(|value| !matches!(value, FilterValue::String(_))) =>
        {
            return None;
        }
        FilterCondition::Eq { field, .. }
        | FilterCondition::In { field, .. }
        | FilterCondition::Exists { field } => field,
        FilterCondition::Range(range) => &range.field,
        FilterCondition::Nested(nested) => {
            return qdrant_keyword_filter(nested)
                .filter(|f| !f.must.is_empty() || !f.should.is_empty() || !f.must_not.is_empty())
                .map(Condition::from);
        }
    };
    if !is_safe_field_path(field) || field.split('.').any(str::is_empty) {
        return None;
    }
    qdrant_condition(condition)
}

fn qdrant_condition(condition: &FilterCondition) -> Option<Condition> {
    match condition {
        FilterCondition::Eq { field, value } => value_to_match(value)
            .map(|value| Condition::matches(ensure_qdrant_field_name(field), value)),
        FilterCondition::In { field, values } => {
            let values = values
                .iter()
                .filter_map(|value| match value {
                    FilterValue::String(value) => Some(value.clone()),
                    _ => None,
                })
                .collect::<Vec<String>>();
            if values.is_empty() {
                None
            } else {
                Some(Condition::matches(ensure_qdrant_field_name(field), values))
            }
        }
        FilterCondition::Range(range) => qdrant_range_condition(range),
        FilterCondition::Exists { field } => {
            Some(Condition::is_empty(ensure_qdrant_field_name(field)))
        }
        FilterCondition::Nested(nested) => qdrant_filter(nested).map(Condition::from),
    }
}

fn value_to_match(value: &FilterValue) -> Option<qdrant_client::qdrant::r#match::MatchValue> {
    match value {
        FilterValue::String(value) => Some(qdrant_client::qdrant::r#match::MatchValue::Keyword(
            value.clone(),
        )),
        FilterValue::Bool(value) => {
            Some(qdrant_client::qdrant::r#match::MatchValue::Boolean(*value))
        }
        FilterValue::Number(_) => None,
    }
}

fn qdrant_range_condition(range: &RangeFilter) -> Option<Condition> {
    use qdrant_client::qdrant::{FieldCondition, Range, condition::ConditionOneOf};

    Some(Condition {
        condition_one_of: Some(ConditionOneOf::Field(FieldCondition {
            key: range.field.clone(),
            range: Some(Range {
                lt: range.lt,
                gt: range.gt,
                gte: range.gte,
                lte: range.lte,
            }),
            ..Default::default()
        })),
    })
}

fn scored_point_to_hit(
    point: ScoredPoint,
    filter: &MemoryFilter,
) -> MemoryResult<Option<VectorSearchHit>> {
    let Some(vector_point) = scored_point_to_point(point)? else {
        return Ok(None);
    };
    if !payload_matches_filter(&vector_point.payload, filter) {
        return Ok(None);
    }
    let score = vector_point
        .payload
        .get("_score")
        .and_then(JsonValue::as_f64)
        .unwrap_or(0.0) as f32;
    Ok(Some(VectorSearchHit {
        point: strip_score(vector_point),
        score,
    }))
}

fn filtered_retrieved_point(
    point: RetrievedPoint,
    filter: &MemoryFilter,
) -> MemoryResult<Option<VectorPoint>> {
    Ok(retrieved_memory_point(point)?
        .filter(|point| payload_matches_filter(&point.payload, filter)))
}

fn scored_point_to_point(point: ScoredPoint) -> MemoryResult<Option<VectorPoint>> {
    let mut payload = json_from_payload(point.payload)?;
    if is_control_point(point.id.as_ref(), &payload) || !is_recall_payload(&payload) {
        return Ok(None);
    }
    verify_scoped_point(point.id.as_ref(), &payload)?;
    let logical_id = effective_point_id(point.id.as_ref(), &payload);
    attach_physical_point_id(&mut payload, point.id.as_ref());
    if let JsonValue::Object(map) = &mut payload {
        map.insert("_score".to_string(), JsonValue::from(point.score));
    }
    Ok(Some(VectorPoint {
        id: logical_id,
        vector: Vec::new(),
        payload,
    }))
}

fn retrieved_memory_point(point: RetrievedPoint) -> MemoryResult<Option<VectorPoint>> {
    let mut payload = json_from_payload(point.payload)?;
    if is_control_point(point.id.as_ref(), &payload) || !is_recall_payload(&payload) {
        return Ok(None);
    }
    verify_scoped_point(point.id.as_ref(), &payload)?;
    let logical_id = effective_point_id(point.id.as_ref(), &payload);
    attach_physical_point_id(&mut payload, point.id.as_ref());
    Ok(Some(VectorPoint {
        id: logical_id,
        vector: Vec::new(),
        payload,
    }))
}

pub(crate) const PHYSICAL_ID_FIELD: &str = "_artesian_qdrant_point_id";

fn effective_point_id(id: Option<&PointId>, payload: &JsonValue) -> String {
    let from_payload = payload_id(payload);
    if !from_payload.is_empty() {
        from_payload
    } else {
        id.map(point_id_to_string).unwrap_or_default()
    }
}

fn parse_physical_point_id(raw: &str) -> Option<PointId> {
    if let Some(num) = raw.strip_prefix("num:") {
        return num.parse::<u64>().ok().map(PointId::from);
    }
    if let Some(uuid) = raw.strip_prefix("uuid:")
        && !uuid.is_empty()
    {
        return Some(PointId::from(uuid.to_owned()));
    }
    None
}

fn resolve_lookup_point_id(raw: &str) -> PointId {
    parse_physical_point_id(raw).unwrap_or_else(|| PointId::from(qdrant_point_id(raw)))
}

fn attach_physical_point_id(payload: &mut JsonValue, id: Option<&PointId>) {
    // B-01: Always strip any payload-supplied physical ID first so a spoofed field can never
    // redirect mutations, then always record the real server-returned PointId (both `num:{n}`
    // and `uuid:{uuid}`, including canonical UUID points) so logical IDs like "num:7" can never
    // alias numeric point 7 during deletion or lookup.
    strip_internal_payload_fields(payload);
    let Some(id) = id else {
        return;
    };
    let encoded = match &id.point_id_options {
        Some(PointIdOptions::Num(n)) => Some(format!("num:{n}")),
        Some(PointIdOptions::Uuid(uuid)) if !uuid.is_empty() => Some(format!("uuid:{uuid}")),
        _ => None,
    };
    if let (Some(encoded), Some(map)) = (encoded, payload.as_object_mut()) {
        map.insert(PHYSICAL_ID_FIELD.to_string(), JsonValue::String(encoded));
    }
}

fn strip_internal_payload_fields(payload: &mut JsonValue) {
    if let Some(map) = payload.as_object_mut() {
        map.remove(PHYSICAL_ID_FIELD);
    }
}

pub(crate) fn is_compat_payload(payload: &JsonValue) -> bool {
    payload.get("kind").and_then(JsonValue::as_str) == Some("artesian.compat")
        || payload.get("id").and_then(JsonValue::as_str) == Some(crate::COMPAT_POINT_ID)
        || payload.get("node_id").and_then(JsonValue::as_str) == Some(crate::COMPAT_POINT_ID)
}

pub(crate) fn is_recall_payload(payload: &JsonValue) -> bool {
    !is_compat_payload(payload)
        && payload
            .get("entity_kind")
            .is_none_or(|kind| kind.as_str().is_some_and(crate::scope::is_memory_entity))
}

fn verify_scoped_point(id: Option<&PointId>, payload: &JsonValue) -> MemoryResult<()> {
    if let Some(digest) = payload.get("point_digest").and_then(JsonValue::as_str)
        && (digest.len() != 64
            || payload["id"].as_str() != Some(digest)
            || id.is_none_or(|id| point_id_to_string(id) != qdrant_point_id(digest)))
    {
        return Err(MemoryError::InvalidFile(
            "scoped Qdrant point identity mismatch".into(),
        ));
    }
    Ok(())
}

fn is_control_point(id: Option<&PointId>, payload: &JsonValue) -> bool {
    payload.get("kind").and_then(JsonValue::as_str) == Some(crate::control::CONTROL_KIND)
        && id.is_some_and(|id| control_address(&point_id_to_string(id), payload).is_some())
}

#[optimize(speed)]
pub(crate) fn json_from_payload(payload: HashMap<String, Value>) -> MemoryResult<JsonValue> {
    serde_json::to_value(Payload::from(payload))
        .map_err(|error| MemoryError::Backend(error.to_string()))
}

fn payload_id(payload: &JsonValue) -> String {
    payload
        .get("id")
        .and_then(JsonValue::as_str)
        .unwrap_or_default()
        .to_string()
}

fn distinct_payload_projection(field: &str) -> Option<PayloadIncludeSelector> {
    let first = field.split('.').next()?;
    let mut fields = vec![
        "kind".to_owned(),
        "id".to_owned(),
        "node_id".to_owned(),
        "entity_kind".to_owned(),
    ];
    if !fields.iter().any(|key| key == first) {
        let path = if !first.is_empty()
            && first
                .chars()
                .all(|c| c.is_alphanumeric() || c == '_' || c == '-')
        {
            first.to_owned()
        } else if first.contains(['"', '\\']) {
            return None;
        } else {
            format!("\"{first}\"")
        };
        fields.push(path);
    }
    Some(PayloadIncludeSelector { fields })
}

fn complete_string_facets(hits: Vec<FacetHit>) -> Option<BTreeSet<String>> {
    // Empty or non-string facets can come from an index of a different type.
    if hits.is_empty() || hits.len() >= DISTINCT_FACET_LIMIT {
        return None;
    }
    hits.into_iter()
        .map(|hit| match hit.value?.variant? {
            facet_value::Variant::StringValue(value) => Some(value),
            _ => None,
        })
        .collect()
}

fn json_field_string<'a>(payload: &'a JsonValue, field: &str) -> Option<&'a str> {
    let mut value = payload;
    for part in field.split('.') {
        value = value.get(part)?;
    }
    value.as_str()
}

fn strip_score(mut point: VectorPoint) -> VectorPoint {
    if let JsonValue::Object(map) = &mut point.payload {
        map.remove("_score");
    }
    point
}

/// Convert a Qdrant `PointId` back to a UUID string. The incremental replication ID-diff stores
/// IDs as UUID strings so they can be compared across source and target without round-tripping
/// through the Qdrant hash function.
fn point_id_to_string(id: &PointId) -> String {
    use qdrant_client::qdrant::point_id::PointIdOptions;
    match &id.point_id_options {
        Some(PointIdOptions::Uuid(uuid)) => uuid.clone(),
        Some(PointIdOptions::Num(n)) => n.to_string(),
        None => String::new(),
    }
}

pub(crate) fn qdrant_error(error: impl std::fmt::Display) -> MemoryError {
    MemoryError::Backend(error.to_string())
}

use crate::constants::{
    QDRANT_CONNECT_TIMEOUT, QDRANT_PRIMARY_COOLDOWN, QDRANT_REQUEST_TIMEOUT, QDRANT_RETRY_DELAY,
};

/// Return `true` when REST calls to `url` should ignore `HTTP_PROXY`/`HTTPS_PROXY`.
pub(crate) fn should_bypass_proxy(url: &str, explicit_no_proxy: bool) -> bool {
    if explicit_no_proxy {
        return true;
    }
    let Ok(parsed) = reqwest::Url::parse(url) else {
        return false;
    };
    let Some(host) = parsed.host_str() else {
        return false;
    };
    let host = host.trim_end_matches('.').to_ascii_lowercase();
    if host == "localhost" || host.ends_with(".local") {
        return true;
    }
    let host = host
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(&host);
    match host.parse::<IpAddr>() {
        Ok(IpAddr::V4(ip)) => {
            let octets = ip.octets();
            ip.is_loopback()
                || ip.is_private()
                || ip.is_link_local()
                || (octets[0] == 100 && (64..=127).contains(&octets[1]))
        }
        Ok(IpAddr::V6(ip)) => {
            let segments = ip.segments();
            ip.is_loopback() || (segments[0] & 0xfe00) == 0xfc00 || (segments[0] & 0xffc0) == 0xfe80
        }
        Err(_) => false,
    }
}

fn build_rest_client(
    url: &str,
    explicit_no_proxy: bool,
    timeout: Duration,
) -> MemoryResult<reqwest::Client> {
    let mut builder = reqwest::Client::builder()
        .connect_timeout(QDRANT_CONNECT_TIMEOUT)
        .timeout(timeout);
    if should_bypass_proxy(url, explicit_no_proxy) {
        builder = builder.no_proxy();
    }
    builder
        .build()
        .map_err(|error| MemoryError::Backend(error.to_string()))
}

/// Build a Qdrant gRPC client with bounded timeouts and no eager version probe at construction.
fn build_qdrant_client(url: &str, api_key: Option<&str>) -> Result<Qdrant, QdrantError> {
    let mut builder = Qdrant::from_url(url)
        .connect_timeout(QDRANT_CONNECT_TIMEOUT)
        .timeout(QDRANT_REQUEST_TIMEOUT)
        .keep_alive_while_idle()
        .skip_compatibility_check();
    if let Some(api_key) = api_key {
        builder = builder.api_key(api_key.to_string());
    }
    builder.build()
}

/// Substrings (matched case-insensitively) that identify a transient connect/DNS failure rather
/// than a semantic Qdrant error. The recurring real-world case is an mDNS host (e.g.
/// `foo.local:6334`) whose resolution flaps: a call fails once with a DNS/transport error and an
/// immediate retry succeeds. Kept deliberately narrow — anything not matching here (bad
/// collection name, auth failure, ...) is a real error and must not be retried or delayed.
const TRANSIENT_CONNECT_ERROR_PATTERNS: &[&str] = &[
    "dns error",
    "failed to lookup address",
    "connection refused",
    "connection reset",
    "timeout expired",
    "transport error",
    "connect error",
];

/// Returns the first matching pattern class (for the one-time warning message), or `None` if
/// `display` does not look like a transient connect/DNS failure.
fn transient_connect_error_class(display: &str) -> Option<&'static str> {
    let lower = display.to_ascii_lowercase();
    TRANSIENT_CONNECT_ERROR_PATTERNS
        .iter()
        .copied()
        .find(|pattern| lower.contains(pattern))
}

/// `true` if `display` (the `Display` rendering of a Qdrant/transport error) matches one of the
/// known transient connect/DNS patterns and is therefore safe to retry.
#[cfg(test)]
pub(crate) fn is_transient_connect_error(display: &str) -> bool {
    transient_connect_error_class(display).is_some()
}

// QDRANT_RETRY_DELAY imported from crate::constants.

/// Emits the one-time-per-process stderr warning for a transient Qdrant failure. Guarded by
/// `Once` so a host that keeps flapping does not spam stderr on every subsequent retry.
static QDRANT_TRANSIENT_WARNING: Once = Once::new();

fn warn_qdrant_transient_once(endpoint: &str, display: &str) {
    let class = transient_connect_error_class(display).unwrap_or("connect error");
    QDRANT_TRANSIENT_WARNING.call_once(|| {
        eprintln!(
            "warn: qdrant endpoint {} failed transiently ({class}); retrying",
            endpoint_origin(endpoint)
        );
    });
}

#[derive(Debug)]
enum RetryFailure<E> {
    Primary(E),
    Fallback {
        primary: String,
        primary_failure: &'static str,
        fallback: String,
        error: Arc<E>,
    },
}

impl<E> RetryFailure<E> {
    fn terminal(&self) -> &E {
        match self {
            Self::Primary(error) => error,
            Self::Fallback { error, .. } => error.as_ref(),
        }
    }
}

impl<E: std::fmt::Display> std::fmt::Display for RetryFailure<E> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Primary(error) => error.fmt(formatter),
            Self::Fallback {
                primary,
                primary_failure,
                fallback,
                error,
            } => write!(
                formatter,
                "Qdrant primary gRPC endpoint {primary} failed ({primary_failure}); fallback gRPC endpoint {fallback} failed: {error}"
            ),
        }
    }
}

/// Runs `op` and, on a transient connect/DNS error, waits `QDRANT_RETRY_DELAY` and retries `op`
/// once more against the same endpoint; if that retry also fails transiently and `fallback` is
/// `Some`, makes one further attempt against the fallback. A non-transient error from any attempt
/// is returned immediately with no further retries or delay. A failed fallback retains the
/// primary endpoint and cause in the returned diagnostic.
///
/// Attempt accounting (what the unit tests below assert): a single transient failure followed by
/// success costs exactly 2 calls to `op`; a persistent transient failure with no fallback costs
/// exactly 2 calls to `op` before returning `Err`; a non-transient error costs exactly 1 call.
fn is_fast_fail_connect_error(class: &str) -> bool {
    matches!(
        class,
        "connection refused" | "connect error" | "timeout expired"
    )
}

#[cfg(test)]
async fn retry_transient<T, E, F, Fut, F2, Fut2>(
    endpoint: &str,
    op: F,
    fallback: Option<(&str, F2)>,
) -> Result<T, RetryFailure<E>>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Result<T, E>>,
    F2: FnOnce() -> Fut2,
    Fut2: std::future::Future<Output = Result<T, Arc<E>>>,
    E: std::fmt::Display,
{
    retry_transient_inner(endpoint, op, fallback, false).await
}

async fn retry_transient_inner<T, E, F, Fut, F2, Fut2>(
    endpoint: &str,
    mut op: F,
    fallback: Option<(&str, F2)>,
    fast_fallback_on_connect: bool,
) -> Result<T, RetryFailure<E>>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Result<T, E>>,
    F2: FnOnce() -> Fut2,
    Fut2: std::future::Future<Output = Result<T, Arc<E>>>,
    E: std::fmt::Display,
{
    let first_error = match op().await {
        Ok(value) => return Ok(value),
        Err(error) => error,
    };
    let first_message = first_error.to_string();
    let Some(first_class) = transient_connect_error_class(&first_message) else {
        return Err(RetryFailure::Primary(first_error));
    };
    warn_qdrant_transient_once(endpoint, &first_message);
    if fast_fallback_on_connect
        && is_fast_fail_connect_error(first_class)
        && let Some((fallback_endpoint, fallback_op)) = fallback
    {
        return fallback_op().await.map_err(|error| RetryFailure::Fallback {
            primary: endpoint_origin(endpoint),
            primary_failure: first_class,
            fallback: endpoint_origin(fallback_endpoint),
            error,
        });
    }
    tokio::time::sleep(QDRANT_RETRY_DELAY).await;

    let second_error = match op().await {
        Ok(value) => return Ok(value),
        Err(error) => error,
    };
    let Some(primary_failure) = transient_connect_error_class(&second_error.to_string()) else {
        return Err(RetryFailure::Primary(second_error));
    };
    if let Some((fallback_endpoint, fallback_op)) = fallback {
        return fallback_op().await.map_err(|error| RetryFailure::Fallback {
            primary: endpoint_origin(endpoint),
            primary_failure,
            fallback: endpoint_origin(fallback_endpoint),
            error,
        });
    }
    Err(RetryFailure::Primary(second_error))
}

async fn download_snapshot_file(
    config: &QdrantVectorStoreConfig,
    collection: &str,
    snapshot_name: &str,
    path: &Path,
) -> MemoryResult<()> {
    let url = format!(
        "{}/collections/{}/snapshots/{}",
        rest_url(config),
        collection,
        snapshot_name
    );
    let client = build_rest_client(&url, config.no_proxy, QDRANT_REQUEST_TIMEOUT)?;
    let mut request = client.get(url);
    if let Some(api_key) = &config.api_key {
        request = request.header("api-key", api_key);
    }
    let response = request
        .send()
        .await
        .map_err(|error| MemoryError::Backend(error.to_string()))?;
    if !response.status().is_success() {
        let status = response.status();
        let text = response.text().await.unwrap_or_default();
        return Err(MemoryError::Backend(format!(
            "Qdrant snapshot download failed with {status}: {text}"
        )));
    }
    let bytes = response
        .bytes()
        .await
        .map_err(|error| MemoryError::Backend(error.to_string()))?;
    std::fs::write(path, bytes)?;
    Ok(())
}

fn rest_url(config: &QdrantVectorStoreConfig) -> String {
    if let Some(rest_url) = &config.rest_url {
        return rest_url.trim_end_matches('/').to_string();
    }
    if let Some(prefix) = config.url.strip_suffix(":6334") {
        return format!("{prefix}:6333");
    }
    config.url.trim_end_matches('/').to_string()
}

fn normalize_url(input: &str) -> MemoryResult<reqwest::Url> {
    let input = input.trim().trim_end_matches('/');
    reqwest::Url::parse(input).map_err(|error| {
        MemoryError::InvalidFile(format!(
            "invalid Qdrant URL `{input}`: {error}; expected http://HOST:6333 for REST or http://HOST:6334 for gRPC"
        ))
    })
}

fn derive_port(url: &reqwest::Url, port: u16) -> MemoryResult<reqwest::Url> {
    let mut derived = url.clone();
    derived.set_port(Some(port)).map_err(|()| {
        MemoryError::InvalidFile(format!(
            "cannot derive Qdrant endpoint from {}; pass both --qdrant-url and --qdrant-rest-url explicitly",
            url_to_endpoint(url)
        ))
    })?;
    Ok(derived)
}

fn url_to_endpoint(url: &reqwest::Url) -> String {
    url.to_string().trim_end_matches('/').to_string()
}

impl std::fmt::Display for QdrantEndpoints {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "grpc={} rest={}", self.grpc_url, self.rest_url)
    }
}

#[cfg(test)]
mod tests {
    use super::QdrantVectorStore;
    use super::{
        FilterCondition, FilterValue, HashMap, MemoryFilter, PhysicalPointId, QdrantEndpoints,
        QdrantVectorStoreConfig, RetryFailure, build_rest_client, canonical_payload_digest,
        compute_replication_diff, distinct_payload_projection, is_recall_payload,
        is_transient_connect_error, qdrant_filter, qdrant_point_id, retry_transient,
        send_replicated_batches, should_bypass_proxy,
    };
    use qdrant_client::{Qdrant, QdrantError};
    use std::sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicUsize, Ordering},
    };
    use std::time::Duration;

    #[test]
    fn distinct_facets_require_a_complete_string_result() {
        use super::{DISTINCT_FACET_LIMIT, FacetHit, complete_string_facets, facet_value::Variant};
        use qdrant_client::qdrant::FacetValue;

        let hit = |variant| FacetHit {
            value: Some(FacetValue {
                variant: Some(variant),
            }),
            count: 1,
        };
        let alpha = hit(Variant::StringValue("alpha".into()));
        let empty = hit(Variant::StringValue(String::new()));
        let values = complete_string_facets(vec![alpha.clone(), empty, alpha.clone()]).unwrap();
        assert_eq!(values.into_iter().collect::<Vec<_>>(), ["", "alpha"]);
        assert!(complete_string_facets(vec![hit(Variant::IntegerValue(42))]).is_none());
        assert!(complete_string_facets(vec![alpha; DISTINCT_FACET_LIMIT]).is_none());
    }

    #[test]
    fn distinct_scroll_projects_the_target_and_control_identity_only() {
        let selector = super::distinct_payload_projection("project").unwrap();
        assert_eq!(
            selector.fields,
            ["kind", "id", "node_id", "entity_kind", "project"]
        );
        let selector = super::distinct_payload_projection("metadata.parent").unwrap();
        assert_eq!(
            selector.fields,
            ["kind", "id", "node_id", "entity_kind", "metadata"]
        );
    }

    #[test]
    fn derives_grpc_from_rest_qdrant_url() {
        let endpoints = QdrantVectorStoreConfig::new("http://qdrant.local:6333")
            .endpoints()
            .expect("endpoints should derive");
        assert_eq!(
            endpoints,
            QdrantEndpoints {
                grpc_url: "http://qdrant.local:6334".to_string(),
                rest_url: "http://qdrant.local:6333".to_string(),
            }
        );
    }

    #[test]
    fn derives_rest_from_grpc_qdrant_url() {
        let endpoints = QdrantVectorStoreConfig::new("http://qdrant.local:6334")
            .endpoints()
            .expect("endpoints should derive");
        assert_eq!(endpoints.grpc_url, "http://qdrant.local:6334");
        assert_eq!(endpoints.rest_url, "http://qdrant.local:6333");
    }

    #[test]
    fn custom_qdrant_port_requires_explicit_rest_url() {
        let error = QdrantVectorStoreConfig::new("http://qdrant.local:7000")
            .endpoints()
            .expect_err("custom port without REST URL should fail");
        assert!(
            error
                .to_string()
                .contains("pass --qdrant-rest-url explicitly")
        );
    }

    #[test]
    fn fallback_endpoints_derive_like_primary_endpoints() {
        let mut config = QdrantVectorStoreConfig::new("http://primary.local:6334");
        config.fallback_url = Some("http://192.168.1.50:6333".to_string());
        let normalized = config.normalized().expect("should normalize");
        assert_eq!(
            normalized.fallback_url.as_deref(),
            Some("http://192.168.1.50:6334")
        );
        assert_eq!(
            normalized.fallback_rest_url.as_deref(),
            Some("http://192.168.1.50:6333")
        );
    }

    #[test]
    fn fallback_endpoints_absent_by_default() {
        let config = QdrantVectorStoreConfig::new("http://primary.local:6334");
        assert_eq!(config.fallback_endpoints().expect("should resolve"), None);
    }

    #[test]
    fn transient_classifier_matches_known_patterns_case_insensitively() {
        let patterns = [
            "dns error",
            "failed to lookup address",
            "connection refused",
            "connection reset",
            "timeout expired",
            "transport error",
            "connect error",
        ];
        for pattern in patterns {
            let lower = format!("backend error: some {pattern} happened");
            assert!(
                is_transient_connect_error(&lower),
                "expected `{lower}` to be classified as transient"
            );
            let upper = format!("BACKEND ERROR: {}", pattern.to_uppercase());
            assert!(
                is_transient_connect_error(&upper),
                "expected `{upper}` to be classified as transient"
            );
        }
    }

    #[test]
    fn transient_classifier_rejects_semantic_errors() {
        for message in [
            "collection not found",
            "invalid api key",
            "wrong vector dimensions",
        ] {
            assert!(
                !is_transient_connect_error(message),
                "expected `{message}` to NOT be classified as transient"
            );
        }
    }

    #[derive(Debug)]
    struct TestError(String);

    impl std::fmt::Display for TestError {
        fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(formatter, "{}", self.0)
        }
    }

    fn transient_test_error() -> TestError {
        TestError("dns error: failed to lookup address information".to_string())
    }

    fn non_transient_test_error() -> TestError {
        TestError("collection not found".to_string())
    }

    /// A typed `None` fallback for tests that never expect a fallback attempt: the closure type
    /// is never constructed (the `Option` is `None`), it only needs to type-check.
    #[allow(clippy::type_complexity)] // a test helper naming the full fn-pointer type once
    fn no_fallback<T, E>() -> Option<(&'static str, fn() -> std::future::Ready<Result<T, Arc<E>>>)>
    {
        None
    }

    #[tokio::test]
    async fn retry_transient_succeeds_after_one_transient_failure() {
        let attempts = AtomicUsize::new(0);
        let result: Result<&str, RetryFailure<TestError>> = retry_transient(
            "http://primary.local:6334",
            || {
                let attempt = attempts.fetch_add(1, Ordering::SeqCst);
                async move {
                    if attempt == 0 {
                        Err(transient_test_error())
                    } else {
                        Ok("ok")
                    }
                }
            },
            no_fallback(),
        )
        .await;
        assert_eq!(result.expect("should recover on retry"), "ok");
        assert_eq!(
            attempts.load(Ordering::SeqCst),
            2,
            "expected exactly one retry (2 total attempts)"
        );
    }

    #[tokio::test]
    async fn retry_transient_fails_after_exactly_two_attempts_without_fallback() {
        let attempts = AtomicUsize::new(0);
        let result: Result<&str, RetryFailure<TestError>> = retry_transient(
            "http://primary.local:6334",
            || {
                attempts.fetch_add(1, Ordering::SeqCst);
                async move { Err(transient_test_error()) }
            },
            no_fallback(),
        )
        .await;
        assert!(result.is_err());
        assert_eq!(
            attempts.load(Ordering::SeqCst),
            2,
            "persistent transient failure with no fallback must stop after 2 attempts"
        );
    }

    #[tokio::test]
    async fn retry_transient_makes_single_attempt_on_non_transient_error() {
        let attempts = AtomicUsize::new(0);
        let result: Result<&str, RetryFailure<TestError>> = retry_transient(
            "http://primary.local:6334",
            || {
                attempts.fetch_add(1, Ordering::SeqCst);
                async move { Err(non_transient_test_error()) }
            },
            Some(("http://fallback.local:6334", || async {
                Ok("fallback-should-not-run")
            })),
        )
        .await;
        assert!(result.is_err(), "fallback must not mask a real error");
        assert_eq!(
            attempts.load(Ordering::SeqCst),
            1,
            "non-transient errors must not be retried"
        );
    }

    #[tokio::test]
    async fn retry_transient_falls_back_when_primary_keeps_failing() {
        let primary_attempts = AtomicUsize::new(0);
        let result: Result<&str, RetryFailure<TestError>> = retry_transient(
            "http://primary.local:6334",
            || {
                primary_attempts.fetch_add(1, Ordering::SeqCst);
                async move { Err(transient_test_error()) }
            },
            Some(("http://fallback.local:6334", || async { Ok("fallback-ok") })),
        )
        .await;
        assert_eq!(result.expect("fallback should recover"), "fallback-ok");
        assert_eq!(
            primary_attempts.load(Ordering::SeqCst),
            2,
            "expected 2 primary attempts before falling back"
        );
    }

    #[tokio::test]
    async fn retry_transient_reports_both_failed_endpoint_origins() {
        let result: Result<(), RetryFailure<TestError>> = retry_transient(
            "http://fixture:synthetic@primary.local:16334?ignored=synthetic",
            || async { Err(transient_test_error()) },
            Some(("http://fallback.local:26334", || async {
                Err(Arc::new(non_transient_test_error()))
            })),
        )
        .await;
        let error = result.unwrap_err();
        assert_eq!(error.terminal().0, "collection not found");
        let diagnostic = error.to_string();
        assert!(
            diagnostic
                .contains("primary gRPC endpoint http://primary.local:16334 failed (dns error)")
        );
        assert!(diagnostic.contains(
            "fallback gRPC endpoint http://fallback.local:26334 failed: collection not found"
        ));
        assert!(!diagnostic.contains("synthetic"));
    }

    #[tokio::test]
    async fn retry_request_retains_lazy_fallback_construction_error() {
        let mut config = QdrantVectorStoreConfig::new("http://127.0.0.1:16334");
        // Force a URI rejected by the SDK without opening a socket.
        config.fallback_url = Some("http://127.0.0.1:26334/contains space".into());
        let store = QdrantVectorStore {
            client: Qdrant::from_url(&config.url)
                .skip_compatibility_check()
                .build()
                .unwrap(),
            config,
            fallback_client: OnceLock::new(),
            primary_cooldown_until: Mutex::new(None),
            vector_layouts: Mutex::new(Default::default()),
        };
        assert_eq!(store.retry_request(|_| async { Ok(42) }).await.unwrap(), 42);
        assert!(store.fallback_client.get().is_none());
        let attempts = AtomicUsize::new(0);
        let error = store
            .retry_request(|_| {
                attempts.fetch_add(1, Ordering::SeqCst);
                async { Err::<(), _>(std::io::Error::other("connection refused").into()) }
            })
            .await
            .unwrap_err();
        assert_eq!(attempts.load(Ordering::SeqCst), 1);
        assert!(store.primary_in_cooldown());
        assert!(matches!(error.terminal(), QdrantError::InvalidUri(_)));
        let diagnostic = error.to_string();
        assert!(diagnostic.contains("primary gRPC endpoint http://127.0.0.1:16334"));
        assert!(
            diagnostic
                .contains("fallback gRPC endpoint http://127.0.0.1:26334 failed: Invalid URI")
        );
    }

    #[test]
    fn should_bypass_proxy_matches_local_private_tailnet_and_explicit() {
        for url in [
            "http://127.0.0.1:6333/healthz",
            "http://localhost:6333/healthz",
            "http://host.local:6333/healthz",
            "http://192.168.1.50:6333/healthz",
            "http://10.0.0.5:6333/healthz",
            "http://172.16.4.2:6333/healthz",
            "http://100.64.0.10:6333/healthz",
            "http://169.254.1.1:6333/healthz",
            "http://[::1]:6333/healthz",
            "http://[fd00::1]:6333/healthz",
            "http://[fe80::1]:6333/healthz",
        ] {
            assert!(should_bypass_proxy(url, false), "expected bypass for {url}");
        }
        assert!(!should_bypass_proxy(
            "https://qdrant.example.com:6333",
            false
        ));
        assert!(should_bypass_proxy("https://qdrant.example.com:6333", true));
    }

    #[tokio::test]
    async fn rest_preflight_bypasses_proxy_for_loopback() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.expect("accept");
            let mut buf = [0u8; 512];
            let _ = socket.read(&mut buf).await;
            let _ = socket
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
                .await;
        });
        let url = format!("http://{addr}/healthz");
        let client = build_rest_client(&url, false, Duration::from_secs(2)).expect("client");
        let resp = client.get(&url).send().await.expect("loopback response");
        assert!(resp.status().is_success());
        server.await.expect("server task");
    }

    #[test]
    fn replication_diff_detects_changed_payloads_with_same_physical_id() {
        let uuid = "550e8400-e29b-41d4-a716-446655440000".to_string();
        let id_same = PhysicalPointId::Uuid(uuid.clone());
        let id_changed = PhysicalPointId::Num(42);
        let id_only_source =
            PhysicalPointId::Uuid("660e8400-e29b-41d4-a716-446655440001".to_string());
        let id_only_target = PhysicalPointId::Num(99);

        let payload_a = serde_json::json!({"b": 1, "a": "unchanged"});
        let payload_a_reordered = serde_json::json!({"a": "unchanged", "b": 1});
        let payload_v1 = serde_json::json!({"content": "v1", "state": "active"});
        let payload_v2 = serde_json::json!({"content": "v2", "state": "retracted"});

        let mut source = HashMap::new();
        source.insert(id_same.clone(), canonical_payload_digest(&payload_a));
        source.insert(id_changed.clone(), canonical_payload_digest(&payload_v2));
        source.insert(id_only_source.clone(), canonical_payload_digest(&payload_a));

        let mut target = HashMap::new();
        target.insert(
            id_same.clone(),
            canonical_payload_digest(&payload_a_reordered),
        );
        target.insert(id_changed.clone(), canonical_payload_digest(&payload_v1));
        target.insert(id_only_target.clone(), canonical_payload_digest(&payload_a));

        let diff = compute_replication_diff(&source, &target, true);
        assert_eq!(diff.unchanged, 1);
        assert_eq!(diff.to_upsert, vec![id_only_source, id_changed]);
        assert_eq!(diff.to_delete, vec![id_only_target]);

        // PhysicalPointId preserves already-physical UUID and numeric PointIds without rehashing.
        assert_ne!(
            qdrant_point_id(&uuid),
            uuid,
            "qdrant_point_id would rehash hyphenated UUIDs"
        );
        assert_eq!(
            PhysicalPointId::from_point_id(&id_same.to_point_id()),
            Some(id_same)
        );
        assert_eq!(
            PhysicalPointId::from_point_id(&PhysicalPointId::Num(42).to_point_id()),
            Some(PhysicalPointId::Num(42))
        );
    }

    #[test]
    fn recall_payload_excludes_compat_control_and_evidence_chunks() {
        let compat_by_kind = serde_json::json!({"id": "other", "kind": "artesian.compat"});
        let compat_by_id = serde_json::json!({"id": crate::COMPAT_POINT_ID});
        let compat_by_node_id = serde_json::json!({"id": "x", "node_id": crate::COMPAT_POINT_ID});
        let control_entity = serde_json::json!({"id": "c", "entity_kind": "control"});
        let evidence_entity = serde_json::json!({"id": "e", "entity_kind": "evidence_chunk"});
        let okf_entity = serde_json::json!({"id": "o", "entity_kind": "okf_concept"});
        let memory_entity = serde_json::json!({"id": "m", "entity_kind": "memory"});
        let legacy_entity = serde_json::json!({"id": "l", "content": "legacy"});

        assert!(!is_recall_payload(&compat_by_kind));
        assert!(!is_recall_payload(&compat_by_id));
        assert!(!is_recall_payload(&compat_by_node_id));
        assert!(!is_recall_payload(&control_entity));
        assert!(!is_recall_payload(&evidence_entity));
        assert!(is_recall_payload(&okf_entity));
        assert!(is_recall_payload(&memory_entity));
        assert!(is_recall_payload(&legacy_entity));

        let projection = distinct_payload_projection("project").expect("projection");
        assert!(projection.fields.iter().any(|f| f == "entity_kind"));
    }

    #[test]
    fn qdrant_filter_keeps_project_union_and_edge_disjunction_in_separate_must_groups() {
        let mut filter = MemoryFilter::project_union("proj-a");
        let mut edge_group = MemoryFilter::default();
        edge_group.should.push(FilterCondition::Eq {
            field: "relations.subject".into(),
            value: FilterValue::String("service:auth".into()),
        });
        edge_group.should.push(FilterCondition::Eq {
            field: "relations.object".into(),
            value: FilterValue::String("service:auth".into()),
        });
        filter.must.push(FilterCondition::Nested(edge_group));

        let native = qdrant_filter(&filter).expect("qdrant filter");
        assert!(
            native.should.is_empty(),
            "top-level should must stay empty so disjunctions never merge"
        );
        assert_eq!(native.must.len(), 2, "must contain 2 separate ANDed groups");
    }

    #[tokio::test]
    async fn replication_batches_skip_empty_upsert_barriers_and_wait_on_last_non_empty() {
        let mut calls = Vec::new();
        let count = send_replicated_batches(
            vec![vec![1, 2], vec![], vec![3], vec![]],
            |chunk| async move { Ok(chunk) },
            |points, wait| {
                calls.push((points, wait));
                async { Ok(()) }
            },
        )
        .await
        .unwrap();
        assert_eq!(count, 3);
        assert_eq!(calls, vec![(vec![1, 2], false), (vec![3], true)]);

        let mut empty_calls = Vec::new();
        let empty_count = send_replicated_batches(
            vec![Vec::<i32>::new(), Vec::new()],
            |chunk| async move { Ok(chunk) },
            |points, wait| {
                empty_calls.push((points, wait));
                async { Ok(()) }
            },
        )
        .await
        .unwrap();
        assert_eq!(empty_count, 0);
        assert!(empty_calls.is_empty(), "empty batch must skip barrier");
    }

    #[test]
    fn payload_schema_maps_temporal_fields_to_datetime_and_required_indexes_explicitly() {
        use super::{FieldType, payload_index_field_type, payload_schema_type};
        for field in [
            "created_at",
            "updated_at",
            "committed_at",
            "event_start",
            "stale_after",
            "expires_at",
        ] {
            assert_eq!(
                payload_index_field_type(field),
                FieldType::Datetime,
                "{field} must use explicit datetime index"
            );
            assert_eq!(payload_schema_type(field), "datetime");
        }
        for field in [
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
            "project",
            "namespace_path",
            "tenant_partition",
        ] {
            assert_eq!(
                payload_index_field_type(field),
                FieldType::Keyword,
                "{field} must use explicit keyword index"
            );
            assert_eq!(payload_schema_type(field), "keyword");
            assert!(
                crate::REQUIRED_PAYLOAD_INDEXES.contains(&field),
                "{field} must be listed in REQUIRED_PAYLOAD_INDEXES"
            );
        }
        for dt in ["event_start", "stale_after", "expires_at"] {
            assert!(
                crate::REQUIRED_PAYLOAD_INDEXES.contains(&dt),
                "{dt} must be listed in REQUIRED_PAYLOAD_INDEXES"
            );
        }
        assert_eq!(payload_schema_type("content"), "text");
        assert_eq!(payload_schema_type("token_count"), "integer");
    }

    #[tokio::test]
    async fn striped_counter_merge_is_monotonic_and_saturating_under_concurrency() {
        use std::sync::atomic::{AtomicU32, Ordering};
        let t0 = chrono::Utc::now();
        let t_earlier = t0 - chrono::Duration::seconds(60);
        let (c, ts) = super::monotonic_counter_merge(u32::MAX, Some(t0), t_earlier);
        assert_eq!(c, u32::MAX, "counter must saturate at u32::MAX");
        assert_eq!(ts, t0, "last_access must never regress");

        let shared = std::sync::Arc::new(AtomicU32::new(0));
        let mut handles = Vec::new();
        for _ in 0..32 {
            let shared = std::sync::Arc::clone(&shared);
            handles.push(tokio::spawn(async move {
                let _guard = super::counter_stripe_lock("col", "pt-1").lock().await;
                let cur = shared.load(Ordering::Relaxed);
                tokio::task::yield_now().await;
                let (next, _) = super::monotonic_counter_merge(cur, None, t0);
                shared.store(next, Ordering::Relaxed);
            }));
        }
        for h in handles {
            h.await.unwrap();
        }
        assert_eq!(shared.load(Ordering::Relaxed), 32);
    }

    #[test]
    fn physical_point_id_preserves_numeric_and_non_derived_uuid_points() {
        use super::{
            PHYSICAL_ID_FIELD, Payload, PointId, RetrievedPoint, resolve_lookup_point_id,
            retrieved_memory_point, strip_internal_payload_fields,
        };
        let numeric_point = RetrievedPoint {
            id: Some(PointId::from(42_u64)),
            payload: Payload::try_from(serde_json::json!({
                "id": "legacy-logical-42",
                "node_id": "note-42",
                "content": "imported numeric point",
                "tags": [],
                "metadata": {},
                "tier": "l1-atom",
                "created_at": "2025-01-01T00:00:00Z",
            }))
            .unwrap()
            .into(),
            ..Default::default()
        };
        let decoded = retrieved_memory_point(numeric_point)
            .expect("decode")
            .expect("memory point");
        assert_eq!(decoded.id, "legacy-logical-42");
        assert_eq!(
            decoded.payload[PHYSICAL_ID_FIELD].as_str(),
            Some("num:42"),
            "numeric point ID must be preserved instead of hashed"
        );
        assert_eq!(resolve_lookup_point_id("num:42"), PointId::from(42_u64));

        let mut payload = decoded.payload.clone();
        strip_internal_payload_fields(&mut payload);
        assert!(payload.get(PHYSICAL_ID_FIELD).is_none());

        let uuid_str = "11111111-2222-3333-4444-555555555555";
        let uuid_point = RetrievedPoint {
            id: Some(PointId::from(uuid_str.to_string())),
            payload: Payload::try_from(serde_json::json!({
                "id": "imported-uuid-logical",
                "node_id": "note-uuid",
                "content": "imported uuid point",
                "tags": [],
                "metadata": {},
                "tier": "l1-atom",
                "created_at": "2025-01-01T00:00:00Z",
            }))
            .unwrap()
            .into(),
            ..Default::default()
        };
        let decoded_uuid = retrieved_memory_point(uuid_point)
            .expect("decode")
            .expect("memory point");
        assert_eq!(
            decoded_uuid.payload[PHYSICAL_ID_FIELD].as_str(),
            Some("uuid:11111111-2222-3333-4444-555555555555")
        );
        assert_eq!(
            resolve_lookup_point_id("uuid:11111111-2222-3333-4444-555555555555"),
            PointId::from(uuid_str.to_string())
        );

        // B-01: Spoofed PHYSICAL_ID_FIELD must always be overwritten with the real server-returned
        // PointId on BOTH canonical UUID points and numeric points.
        let canonical_uuid = super::qdrant_point_id("canonical-logical-a");
        let spoofed_canonical = RetrievedPoint {
            id: Some(PointId::from(canonical_uuid.clone())),
            payload: Payload::try_from(serde_json::json!({
                "id": "canonical-logical-a",
                "node_id": "note-a",
                "content": "tenant a",
                "tags": [],
                "metadata": {},
                "tier": "l1-atom",
                "created_at": "2025-01-01T00:00:00Z",
                PHYSICAL_ID_FIELD: "num:999",
            }))
            .unwrap()
            .into(),
            ..Default::default()
        };
        let decoded_canonical = retrieved_memory_point(spoofed_canonical)
            .expect("decode canonical")
            .expect("memory point");
        assert_eq!(
            decoded_canonical.payload[PHYSICAL_ID_FIELD].as_str(),
            Some(format!("uuid:{canonical_uuid}").as_str()),
            "canonical UUID points must always carry their real uuid: physical id"
        );

        // B-01 regression: canonical UUID point whose logical ID looks like "num:7" must carry
        // "uuid:<canonical>" and never resolve to numeric point 7.
        let num_like_canonical = super::qdrant_point_id("num:7");
        let num_like_point = RetrievedPoint {
            id: Some(PointId::from(num_like_canonical.clone())),
            payload: Payload::try_from(serde_json::json!({
                "id": "num:7",
                "node_id": "note-num-like",
                "content": "tenant a logical id num:7",
                "tags": [],
                "metadata": {},
                "tier": "l1-atom",
                "created_at": "2025-01-01T00:00:00Z",
            }))
            .unwrap()
            .into(),
            ..Default::default()
        };
        let decoded_num_like = retrieved_memory_point(num_like_point)
            .expect("decode num-like canonical")
            .expect("memory point");
        let expected_tag = format!("uuid:{num_like_canonical}");
        assert_eq!(
            decoded_num_like.payload[PHYSICAL_ID_FIELD].as_str(),
            Some(expected_tag.as_str())
        );
        assert_eq!(
            resolve_lookup_point_id(&expected_tag),
            PointId::from(num_like_canonical),
            "uuid: physical id for logical 'num:7' must resolve as UUID, never numeric 7"
        );

        let spoofed_numeric = RetrievedPoint {
            id: Some(PointId::from(7_u64)),
            payload: Payload::try_from(serde_json::json!({
                "id": "legacy-logical-7",
                "node_id": "note-7",
                "content": "tenant a numeric",
                "tags": [],
                "metadata": {},
                "tier": "l1-atom",
                "created_at": "2025-01-01T00:00:00Z",
                PHYSICAL_ID_FIELD: "num:999",
            }))
            .unwrap()
            .into(),
            ..Default::default()
        };
        let decoded_spoofed_num = retrieved_memory_point(spoofed_numeric)
            .expect("decode spoofed numeric")
            .expect("memory point");
        assert_eq!(
            decoded_spoofed_num.payload[PHYSICAL_ID_FIELD].as_str(),
            Some("num:7"),
            "spoofed physical id must be overwritten from real PointId"
        );
    }
}
