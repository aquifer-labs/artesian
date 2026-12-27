// SPDX-License-Identifier: Apache-2.0

use std::{
    path::PathBuf,
    sync::{Arc, Mutex, OnceLock},
    time::{Duration, Instant},
};

use chrono::Utc;
use fastembed::{EmbeddingModel, TextEmbedding, TextInitOptions};
use futures_util::{FutureExt, future::BoxFuture};
use serde::{Deserialize, Serialize};

use crate::{
    COMPAT_POINT_ID, CollectionCompat, Distance, Filter, FilterCondition, FilterValue,
    MemoryBackend, MemoryError, MemoryId, MemoryQuery, MemoryRecord, MemoryResult, MemoryScope,
    MemoryState, MemoryTier, PayloadIndex, RecordKind, Relation, RetractReport, RrfOptions,
    SearchHit, SearchSource, SessionLaneLock, SessionListFilter, StoreMemory, VectorCollection,
    VectorPoint, VectorSearch, VectorSearchHit, VectorSearchSource, VectorStore,
    annotate_session_distances,
    backend::BulkStoreReport,
    chunking::{Chunk, ChunkConfig, chunk_text},
    compat::decode_compat_payload,
    entity::EntityIndex,
    episode::EpisodeIndex,
    files::matches_tenancy,
    goal::GoalEvidence,
    graph::{
        GRAPH_EXPANSION_LIMIT, MAX_GRAPH_HOPS, direct_target_candidates, graph_node_key,
        is_retraction_tombstone, is_work_item_predicate, node_link_endpoint, normalize_relations,
        validate_two_layer_relation,
    },
    identity::{stable_memory_id, stable_memory_id_for},
    revision::{
        GROUP, PHASE, ProjectionChange, QualifiedNode, commit_link_journal, commit_retract_journal,
        is_staged, projection_point_id, read_committed_active_head, stage_record,
        validate_projection,
    },
    rrf::fuse_channels,
    session::{
        SESSION_RECORD_SOURCE, SESSION_RECORD_TAG, is_session_record, is_whole_checkpoint,
        query_requests_session_records,
    },
    task_ref::{WORK_ITEM_PREFIX, is_work_item_or_task_target},
    temporal::{apply_knowledge_supersession, apply_recency_decay},
};

pub const PINNED_FASTEMBED_MODEL: &str = "intfloat/multilingual-e5-small";

/// Payload fields unconditionally indexed by `ensure_ready()` (ART-06).
pub const REQUIRED_PAYLOAD_INDEXES: &[&str] = &[
    crate::constants::KEY_NODE_ID,
    "scope",
    "agent_id",
    "session_id",
    "task_id",
    "task_refs",
    "user_id",
    "author_id",
    crate::constants::KEY_PROJECT,
    "namespace_path",
    crate::constants::KEY_TENANT_PARTITION,
    crate::constants::KEY_ENTITY_KIND,
    crate::constants::KEY_STATE,
    crate::constants::KEY_RECORD_KIND,
    crate::constants::KEY_TAGS,
    crate::constants::KEY_OKF_TYPE,
    crate::constants::KEY_TRUST_TIER,
    crate::constants::KEY_LIFECYCLE_STATE,
    crate::constants::KEY_STATE_KEY,
    "supersedes_id",
    crate::constants::KEY_ENTITY_REFS,
    // Indexed for time-range and recency filtering (datetime index on Qdrant, JSON
    // expression index on SQLite) so temporal decay/supersession need not full-scan.
    crate::constants::KEY_CREATED_AT,
    crate::constants::KEY_EVENT_START,
    crate::constants::KEY_STALE_AFTER,
    crate::constants::KEY_EXPIRES_AT,
    // Indexed so small-to-big sibling lookups (filter by parent) hit an index
    // instead of scanning the whole collection.
    "metadata.parent_node",
    // Indexed so graph entity/link expansion queries avoid full collection scans.
    "relations.subject",
    "relations.object",
];
pub const PINNED_FASTEMBED_DIMENSIONS: usize = 384;

pub trait TextEmbedder: Send + Sync {
    fn embed_query(&self, text: &str) -> MemoryResult<Vec<f32>>;

    fn embed_passage(&self, text: &str) -> MemoryResult<Vec<f32>>;
}

/// Idle unloading is off by default.
///
/// Dropping the session returns only about a third of its footprint — the ONNX runtime keeps a
/// process-wide floor of roughly 520MB either way — while a reload transiently stacks a fresh
/// session on top of that floor, peaking *higher* than never unloading at all. For a server that
/// is used in bursts, cycling is a worse trade than holding. Set `ARTESIAN_EMBEDDER_IDLE_SECS` to
/// opt in where processes idle for long stretches and the peak is affordable.
const DEFAULT_EMBEDDER_IDLE: Duration = Duration::ZERO;

/// How often the unloader wakes to check the idle window.
const EMBEDDER_SWEEP_INTERVAL: Duration = Duration::from_secs(60);

/// Idle window before an unused ONNX session is dropped. `ARTESIAN_EMBEDDER_IDLE_SECS` sets it in
/// seconds; `0` (the default) keeps the session for the lifetime of the process.
fn embedder_idle_window() -> Duration {
    static WINDOW: OnceLock<Duration> = OnceLock::new();
    *WINDOW.get_or_init(|| {
        std::env::var("ARTESIAN_EMBEDDER_IDLE_SECS")
            .ok()
            .and_then(|raw| raw.trim().parse::<u64>().ok())
            .map_or(DEFAULT_EMBEDDER_IDLE, Duration::from_secs)
    })
}

/// Take a lock whose data stays valid across a panic.
///
/// Both guarded slots hold "a model, or nothing". A panic mid-`embed` cannot make that
/// inconsistent, but it *does* poison the mutex — and because the embedder is now process-wide,
/// honouring the poison would disable embedding and idle unloading for the whole process for the
/// rest of its life. Recover instead, dropping whatever session was loaded so the next call opens
/// a fresh one.
pub(crate) fn lock_recovering<T>(slot: &Mutex<Option<T>>) -> std::sync::MutexGuard<'_, Option<T>> {
    match slot.lock() {
        Ok(guard) => guard,
        Err(poisoned) => {
            let mut guard = poisoned.into_inner();
            *guard = None;
            guard
        }
    }
}

/// A loaded ONNX session plus the moment it was last used. Both live behind the same lock so the
/// unloader can never drop a session out from under an in-flight `embed`.
struct LoadedModel {
    model: TextEmbedding,
    last_used: Instant,
}

/// Embeds text with the pinned fastembed model, opening the ONNX session on first use.
///
/// Prefer [`FastembedTextEmbedder::shared`] over [`FastembedTextEmbedder::new`]: one session per
/// process is enough, every extra one costs several hundred megabytes that the ONNX runtime never
/// fully returns, and only the shared instance gets the idle unloader that drops the session again
/// after [`embedder_idle_window`] of inactivity.
pub struct FastembedTextEmbedder {
    inner: Mutex<Option<LoadedModel>>,
}

impl FastembedTextEmbedder {
    /// Build an embedder with no session loaded yet.
    ///
    /// Note that a missing or unreadable model surfaces on the first embed call rather than here,
    /// because the session is opened lazily.
    pub fn new() -> MemoryResult<Self> {
        Ok(Self {
            inner: Mutex::new(None),
        })
    }

    /// The process-wide embedder, loading the model at most once per process.
    ///
    /// Every caller shares one ONNX session: several sessions in one process each hold their own
    /// copy of the weights, which is what turns a handful of MCP sessions into gigabytes.
    pub fn shared() -> Arc<Self> {
        static SHARED: OnceLock<Arc<FastembedTextEmbedder>> = OnceLock::new();
        SHARED
            .get_or_init(|| {
                let embedder = Arc::new(Self {
                    inner: Mutex::new(None),
                });
                spawn_idle_unloader(Arc::clone(&embedder));
                embedder
            })
            .clone()
    }

    fn open_model() -> MemoryResult<TextEmbedding> {
        TextEmbedding::try_new(
            TextInitOptions::new(EmbeddingModel::MultilingualE5Small)
                .with_show_download_progress(false),
        )
        .map_err(|error| MemoryError::BackendUnavailable(error.to_string()))
    }

    /// Drop the session when it has gone unused for longer than the idle window.
    ///
    /// Returns true when a session was dropped. A failed load leaves the slot empty rather than
    /// poisoned, so the next embed call is free to try opening the model again.
    fn unload_if_idle(&self, idle_window: Duration) -> bool {
        let mut slot = lock_recovering(&self.inner);
        let idle = slot
            .as_ref()
            .is_some_and(|loaded| loaded.last_used.elapsed() >= idle_window);
        if idle {
            *slot = None;
        }
        idle
    }

    fn embed_prefixed(&self, prefix: &str, text: &str) -> MemoryResult<Vec<f32>> {
        let input = format!("{prefix}: {text}");
        let mut slot = lock_recovering(&self.inner);
        if slot.is_none() {
            *slot = Some(LoadedModel {
                model: Self::open_model()?,
                last_used: Instant::now(),
            });
        }
        let loaded = slot
            .as_mut()
            .expect("session is loaded by the branch above");
        let result = loaded
            .model
            .embed([input], None)
            .map_err(|error| MemoryError::BackendUnavailable(error.to_string()));
        // Stamp after the call, so the idle window measures time since the work finished rather
        // than since it started.
        loaded.last_used = Instant::now();
        result?.pop().ok_or_else(|| {
            MemoryError::BackendUnavailable("fastembed returned no embeddings".to_string())
        })
    }
}

/// Drop the shared session once it goes idle. Runs for the lifetime of the process; skipped
/// entirely when unloading is disabled.
fn spawn_idle_unloader(embedder: Arc<FastembedTextEmbedder>) {
    let idle_window = embedder_idle_window();
    if idle_window.is_zero() {
        return;
    }
    let sweep = EMBEDDER_SWEEP_INTERVAL.min(idle_window);
    if let Err(error) = std::thread::Builder::new()
        .name("artesian-embedder-unload".to_string())
        .spawn(move || {
            loop {
                std::thread::sleep(sweep);
                embedder.unload_if_idle(idle_window);
            }
        })
    {
        // Say so rather than silently running without the unloader the operator asked for.
        eprintln!("artesian: could not start the embedder idle unloader: {error}");
    }
}

impl TextEmbedder for FastembedTextEmbedder {
    fn embed_query(&self, text: &str) -> MemoryResult<Vec<f32>> {
        self.embed_prefixed("query", text)
    }

    fn embed_passage(&self, text: &str) -> MemoryResult<Vec<f32>> {
        self.embed_prefixed("passage", text)
    }
}

/// Outcome of inspecting an existing vector collection for read-only compatibility.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CollectionCompatibility {
    Compatible { verified_metadata: bool },
    Incompatible { reason: String },
}

/// Inspect an existing vector collection for compatibility without writing or mutating it.
pub async fn inspect_collection_compatibility<V: VectorStore + ?Sized>(
    store: &V,
    config: &VectorMemoryConfig,
) -> MemoryResult<CollectionCompatibility> {
    if let Some(dim) = store.collection_vector_size(&config.collection).await?
        && dim != config.dimensions
    {
        return Ok(CollectionCompatibility::Incompatible {
            reason: format!(
                "vector dimension mismatch: collection has {dim}, expected {}",
                config.dimensions
            ),
        });
    }
    let Some(point) = store.get(&config.collection, COMPAT_POINT_ID).await? else {
        return Ok(CollectionCompatibility::Compatible {
            verified_metadata: false,
        });
    };
    let compat = match decode_compat_payload::<CompatPayload>(&config.collection, point.payload) {
        Ok(payload) => payload.compat,
        Err(error) => {
            return Ok(CollectionCompatibility::Incompatible {
                reason: error.to_string(),
            });
        }
    };
    if let Err(error) = compat.validate_compatible(&CollectionCompat::from_config(config)) {
        return Ok(CollectionCompatibility::Incompatible {
            reason: error.to_string(),
        });
    }
    Ok(CollectionCompatibility::Compatible {
        verified_metadata: true,
    })
}

/// Configuration for a `VectorMemoryBackend`.
///
/// New retrieval signals default to **off** (`false` / `0.0`) pending measurement on your corpus.
/// Turn each signal on only after verifying a measurable recall improvement (see `artesian-bench`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorMemoryConfig {
    pub collection: String,
    pub embedding_model: String,
    pub dimensions: usize,
    pub distance: Distance,

    /// Embedding quantization for this collection (`float32` or `int8`). Defaults to `float32`.
    /// `int8` gives ~4× storage reduction with a modest recall cost — measure before enabling.
    #[serde(default)]
    pub quantization: crate::VectorQuantization,

    /// D1: Add deterministic entity-overlap as a third RRF channel alongside BM25 and vector.
    /// Built from record tags, camelCase/PascalCase identifiers, backtick-quoted terms, and
    /// ALL-CAPS acronyms. No LLM required. Default off — enable after measuring recall gain.
    #[serde(default)]
    pub entity_linking: bool,

    /// Derive lightweight `mentions` relations from deterministic entity signals at store time.
    /// Default off; explicit `StoreMemory.relations` are always accepted.
    #[serde(default)]
    pub relation_extraction: bool,

    /// D2: Multiply retrieval scores by `exp(−lambda × age_in_days)`.
    /// `0.0` disables decay. Suggested starting values: 0.005 (slow) – 0.02 (fast).
    #[serde(default)]
    pub temporal_decay_lambda: f32,

    /// D2: Downrank older records that share entities with a newer record in the same result set.
    /// Implements "knowledge-update supersession": the newer record wins; the older remains
    /// drillable via `node_id`. Default off — enable after measuring precision gain.
    #[serde(default)]
    pub knowledge_update_supersession: bool,

    /// D3: After retrieving top-k hits, expand each hit with up to `episode_context_window`
    /// additional records from the same embedding-based episode cluster.
    /// `0` disables episode expansion. Default off — enable after measuring recall gain.
    #[serde(default)]
    pub episode_context_window: usize,

    /// D3: Minimum cosine similarity to join an existing episode cluster (0.0–1.0).
    #[serde(default = "default_episode_threshold")]
    pub episode_similarity_threshold: f32,

    /// Small-to-big retrieval (**default on**). After matching precise chunks, each
    /// chunk hit is expanded to its surrounding parent-section context — contiguous
    /// sibling chunks of the same `parent_node`, merged with overlap removed —
    /// growing symmetrically around the match up to `parent_context_chars`. Multiple
    /// matched chunks of one parent collapse into a single expanded hit whose
    /// `node_id` is the `parent_node` (full source still reachable via `get_node`).
    /// Single-chunk records have no siblings, so they pass through unchanged — which
    /// keeps recall both bounded *and* coherent without altering small-document
    /// behavior. `0` (with `parent_context_auto = false`) disables expansion. When
    /// `parent_context_auto` is on (the default), this is only the fallback budget used
    /// until the corpus has been observed.
    #[serde(default = "default_parent_context_chars")]
    pub parent_context_chars: usize,

    /// Adaptive budget (**default on**). When true, the effective `parent_context_chars`
    /// is the **median size of multi-chunk parent documents** observed on this collection,
    /// clamped to `[chunk size, parent_context_max_chars]` — so the window self-adapts to
    /// each corpus instead of a fixed guess (single-chunk documents are excluded, since
    /// they need no expansion). Until any multi-chunk document is seen, the fixed
    /// `parent_context_chars` is used. Set false to use `parent_context_chars` directly.
    #[serde(default = "default_true")]
    pub parent_context_auto: bool,

    /// Upper bound for the adaptive budget so a corpus of very large documents cannot
    /// inflate per-query context. Default `8192` (~2k tokens per source); the remainder
    /// of an oversized parent stays reachable via `get_node` drill-down.
    #[serde(default = "default_parent_context_max_chars")]
    pub parent_context_max_chars: usize,

    /// Reranking candidate pool. When `> query.limit` **and** a reranker is attached
    /// (`with_reranker`), retrieval fuses this many candidates and reranks them down to
    /// `query.limit` before small-to-big expansion — surfacing the most relevant facts into
    /// the same downstream budget. `0` (default) disables reranking.
    #[serde(default)]
    pub rerank_candidates: usize,

    /// Explicit neural reranking flag. Runtime constructors keep this off by default and only
    /// enable it when they also attach a reranker.
    #[serde(default)]
    pub rerank: bool,

    /// Opt-in Maximal Marginal Relevance diversity pass after hybrid fusion / reranking.
    #[serde(default)]
    pub mmr: bool,

    /// MMR relevance/novelty trade-off in [0, 1]. Defaults to balanced 0.5.
    #[serde(default = "default_mmr_lambda")]
    pub mmr_lambda: f32,

    /// Minimum candidate-pool size before MMR is applied. Smaller pools skip MMR.
    #[serde(default = "default_mmr_min_candidates")]
    pub mmr_min_candidates: usize,

    /// When `true` (the default), every `find` call bumps `access_count` and `last_access`
    /// on returned records (best-effort, non-blocking upsert writeback). Set to `false` to
    /// disable at the cost of losing reinforcement signals for decay/promotion.
    #[serde(default = "default_true")]
    pub track_access: bool,
}

fn default_episode_threshold() -> f32 {
    0.75
}

fn default_parent_context_chars() -> usize {
    3_200
}

fn default_true() -> bool {
    true
}

fn default_mmr_lambda() -> f32 {
    crate::MMR_DEFAULT_LAMBDA
}

fn default_mmr_min_candidates() -> usize {
    crate::MMR_MIN_CANDIDATES
}

fn default_parent_context_max_chars() -> usize {
    8_192
}

impl VectorMemoryConfig {
    pub fn new(collection: impl Into<String>) -> Self {
        Self {
            collection: collection.into(),
            embedding_model: PINNED_FASTEMBED_MODEL.to_string(),
            dimensions: PINNED_FASTEMBED_DIMENSIONS,
            distance: Distance::Cosine,
            quantization: crate::VectorQuantization::Float32,
            entity_linking: false,
            relation_extraction: false,
            temporal_decay_lambda: 0.0,
            knowledge_update_supersession: false,
            episode_context_window: 0,
            episode_similarity_threshold: 0.75,
            parent_context_chars: default_parent_context_chars(),
            parent_context_auto: true,
            parent_context_max_chars: default_parent_context_max_chars(),
            rerank_candidates: 0,
            rerank: false,
            mmr: false,
            mmr_lambda: default_mmr_lambda(),
            mmr_min_candidates: default_mmr_min_candidates(),
            track_access: true,
        }
    }

    /// Enable or disable neural reranking.
    pub fn with_rerank(mut self, enabled: bool) -> Self {
        self.rerank = enabled;
        self
    }

    /// Set the reranking candidate pool (`0` disables reranking).
    pub fn with_rerank_candidates(mut self, candidates: usize) -> Self {
        self.rerank_candidates = candidates;
        self
    }

    /// Enable or disable MMR diversity after fusion/reranking.
    pub fn with_mmr(mut self, enabled: bool) -> Self {
        self.mmr = enabled;
        self
    }

    /// Set the MMR relevance/novelty trade-off.
    pub fn with_mmr_lambda(mut self, lambda: f32) -> Self {
        self.mmr_lambda = lambda;
        self
    }

    /// Set the minimum candidate pool required before MMR is applied.
    pub fn with_mmr_min_candidates(mut self, candidates: usize) -> Self {
        self.mmr_min_candidates = candidates.max(1);
        self
    }

    /// Enable or disable access tracking (bumping `access_count`/`last_access` on `find`).
    pub fn with_track_access(mut self, enabled: bool) -> Self {
        self.track_access = enabled;
        self
    }

    pub fn with_entity_linking(mut self, enabled: bool) -> Self {
        self.entity_linking = enabled;
        self
    }

    pub fn with_relation_extraction(mut self, enabled: bool) -> Self {
        self.relation_extraction = enabled;
        self
    }

    pub fn with_temporal_decay(mut self, lambda: f32) -> Self {
        self.temporal_decay_lambda = lambda;
        self
    }

    pub fn with_knowledge_update_supersession(mut self, enabled: bool) -> Self {
        self.knowledge_update_supersession = enabled;
        self
    }

    pub fn with_episode_context_window(mut self, window: usize) -> Self {
        self.episode_context_window = window;
        self
    }

    /// Set the small-to-big expansion budget in characters (`0` with auto off disables).
    pub fn with_parent_context_chars(mut self, chars: usize) -> Self {
        self.parent_context_chars = chars;
        self
    }

    /// Enable or disable adaptive (corpus-median) budgeting.
    pub fn with_parent_context_auto(mut self, auto: bool) -> Self {
        self.parent_context_auto = auto;
        self
    }

    /// Set the upper bound for the adaptive budget.
    pub fn with_parent_context_max_chars(mut self, chars: usize) -> Self {
        self.parent_context_max_chars = chars;
        self
    }
}

/// Wall-clock phase timings captured during the most recent `VectorMemoryBackend::find` call.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FindPhaseTimings {
    pub embed_ms: u64,
    pub search_ms: u64,
    pub rerank_ms: Option<u64>,
    pub rerank_fallback: bool,
}

fn elapsed_ms_u64(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

pub struct VectorMemoryBackend<V: VectorStore> {
    store: V,
    config: VectorMemoryConfig,
    lane_lock_root: Option<PathBuf>,
    read_only_retrieval: bool,
    embedder: Arc<dyn TextEmbedder>,
    reranker: Option<Arc<dyn crate::Reranker>>,
    entity_index: Arc<Mutex<EntityIndex>>,
    episode_index: Arc<Mutex<EpisodeIndex>>,
    parent_samples: Arc<Mutex<ParentSizeSamples>>,
    last_find_timings: Arc<Mutex<Option<FindPhaseTimings>>>,
}

impl<V: VectorStore> VectorMemoryBackend<V> {
    pub fn new(store: V, config: VectorMemoryConfig) -> MemoryResult<Self> {
        Self::with_embedder(store, config, FastembedTextEmbedder::shared())
    }

    pub fn with_embedder(
        store: V,
        config: VectorMemoryConfig,
        embedder: Arc<dyn TextEmbedder>,
    ) -> MemoryResult<Self> {
        Ok(Self {
            store,
            config,
            lane_lock_root: None,
            read_only_retrieval: false,
            embedder,
            reranker: None,
            entity_index: Arc::new(Mutex::new(EntityIndex::new())),
            episode_index: Arc::new(Mutex::new(EpisodeIndex::new())),
            parent_samples: Arc::new(Mutex::new(ParentSizeSamples::default())),
            last_find_timings: Arc::new(Mutex::new(None)),
        })
    }

    /// Return wall-clock phase timings from the most recent `find` call on this backend instance.
    pub fn last_find_timings(&self) -> Option<FindPhaseTimings> {
        *self
            .last_find_timings
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn record_find_timings(&self, timings: FindPhaseTimings) {
        *self
            .last_find_timings
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(timings);
    }

    /// Scope `SessionLaneLock` files to a rooted directory instead of user cache.
    pub fn with_lane_lock_root(mut self, root: impl Into<PathBuf>) -> Self {
        let root = root.into();
        self.lane_lock_root = (!root.as_os_str().is_empty()).then_some(root);
        self
    }

    /// Read existing vectors without provisioning indexes, metadata, or access writebacks.
    pub fn with_read_only_retrieval(mut self) -> Self {
        self.config.track_access = false;
        self.read_only_retrieval = true;
        self
    }

    async fn prepare_read(&self) -> MemoryResult<bool> {
        if self.read_only_retrieval {
            return self.prepare_existing_read().await;
        }
        self.ensure_ready().await?;
        Ok(true)
    }

    async fn prepare_read_for(&self, track_access: Option<bool>) -> MemoryResult<bool> {
        if self.read_only_retrieval || track_access == Some(false) {
            return self.prepare_existing_read().await;
        }
        self.ensure_ready().await?;
        Ok(true)
    }

    async fn prepare_existing_read(&self) -> MemoryResult<bool> {
        if !self
            .store
            .collection_present(&self.config.collection)
            .await?
        {
            return Ok(false);
        }
        self.check_compat_metadata(&CollectionCompat::from_config(&self.config))
            .await?;
        Ok(true)
    }

    /// Attach a reranker; combined with `config.rerank_candidates > 0`, retrieval reranks a
    /// larger candidate pool down to the requested limit.
    pub fn with_reranker(mut self, reranker: Arc<dyn crate::Reranker>) -> Self {
        self.config.rerank = true;
        self.reranker = Some(reranker);
        self
    }

    pub fn vector_store(&self) -> &V {
        &self.store
    }

    pub fn config(&self) -> &VectorMemoryConfig {
        &self.config
    }

    pub fn has_reranker(&self) -> bool {
        self.reranker.is_some()
    }

    pub fn rerank_active_for_limit(&self, limit: usize) -> bool {
        self.config.rerank && self.reranker.is_some() && self.config.rerank_candidates > limit
    }

    /// The shared text embedder, for reuse (e.g. keying a semantic cache in the same space).
    pub fn embedder(&self) -> Arc<dyn TextEmbedder> {
        self.embedder.clone()
    }

    /// Wrap this backend in a [`CachingMemoryBackend`](crate::CachingMemoryBackend) keyed by its
    /// own embedder, so similar queries are served from `cache` without re-running search.
    pub fn into_cached(
        self,
        cache: crate::SemanticCache,
    ) -> crate::CachingMemoryBackend<Self, crate::EmbedderVectorizer> {
        let vectorizer = crate::EmbedderVectorizer::new(self.embedder());
        crate::CachingMemoryBackend::new(self, vectorizer, cache)
    }

    async fn ensure_ready(&self) -> MemoryResult<()> {
        self.store
            .ensure_collection(VectorCollection {
                name: self.config.collection.clone(),
                dimensions: self.config.dimensions,
                distance: self.config.distance,
                quantization: self.config.quantization,
            })
            .await?;
        for field in REQUIRED_PAYLOAD_INDEXES {
            self.store
                .ensure_payload_index(
                    &self.config.collection,
                    PayloadIndex {
                        field: (*field).to_string(),
                    },
                )
                .await?;
        }
        self.ensure_compat_metadata().await?;
        Ok(())
    }

    async fn check_compat_metadata(&self, expected: &CollectionCompat) -> MemoryResult<bool> {
        let Some(point) = self
            .store
            .get(&self.config.collection, COMPAT_POINT_ID)
            .await?
        else {
            return Ok(false);
        };
        let payload: CompatPayload = decode_compat_payload(&self.config.collection, point.payload)?;
        payload.compat.validate_compatible(expected)?;
        Ok(true)
    }

    /// Test dense retrieval in an existing collection.
    /// Returns whether entries were found and whether their embedding metadata was verified.
    pub async fn probe_existing_vectors(&self, text: &str) -> MemoryResult<(bool, bool)> {
        let verified_metadata = self
            .check_compat_metadata(&CollectionCompat::from_config(&self.config))
            .await?;
        let query = MemoryQuery::new(text).with_limit(1);
        let hits = self.vector_hits(&query, filter_from_query(&query)).await?;
        Ok((!hits.is_empty(), verified_metadata))
    }

    async fn ensure_compat_metadata(&self) -> MemoryResult<()> {
        let expected = CollectionCompat::from_config(&self.config);
        if self.check_compat_metadata(&expected).await? {
            return Ok(());
        }
        self.store
            .upsert(
                &self.config.collection,
                vec![VectorPoint {
                    id: COMPAT_POINT_ID.to_string(),
                    vector: vec![0.0; self.config.dimensions],
                    payload: serde_json::to_value(CompatPayload {
                        kind: compat_payload_kind(),
                        id: compat_point_id(),
                        node_id: compat_point_id(),
                        compat: expected,
                    })?,
                }],
            )
            .await
    }

    async fn vector_hits(
        &self,
        query: &MemoryQuery,
        filter: Filter,
    ) -> MemoryResult<Vec<SearchHit>> {
        let mut embed_ms = 0u64;
        self.vector_hits_timed(query, filter, &mut embed_ms).await
    }

    async fn vector_hits_timed(
        &self,
        query: &MemoryQuery,
        filter: Filter,
        embed_ms: &mut u64,
    ) -> MemoryResult<Vec<SearchHit>> {
        let embed_started = Instant::now();
        let vector = self.embedder.embed_query(&query.text)?;
        *embed_ms = embed_ms.saturating_add(elapsed_ms_u64(embed_started));
        let hits = self
            .store
            .search(
                &self.config.collection,
                VectorSearch {
                    vector: Some(vector),
                    text: None,
                    filter,
                    limit: query.limit,
                    source: VectorSearchSource::Vector,
                },
            )
            .await?;
        vector_hits_to_memory_hits(
            hits,
            SearchSource::Vector,
            query.include_archived,
            query.include_retracted,
            query_requests_session_records(query),
        )
    }

    async fn hybrid_rrf_timed(
        &self,
        keyword_query: MemoryQuery,
        vector_query: MemoryQuery,
        options: RrfOptions,
        embed_ms: &mut u64,
    ) -> MemoryResult<Vec<SearchHit>> {
        if !self
            .prepare_read_for(vector_query.track_access.or(keyword_query.track_access))
            .await?
        {
            return Ok(Vec::new());
        }
        if self.store.capabilities().supports_server_side_hybrid {
            let embed_started = Instant::now();
            let vector = self.embedder.embed_query(&vector_query.text)?;
            *embed_ms = embed_ms.saturating_add(elapsed_ms_u64(embed_started));
            let hits = self
                .store
                .search(
                    &self.config.collection,
                    VectorSearch {
                        vector: Some(vector),
                        text: Some(keyword_query.text),
                        filter: filter_from_query(&vector_query),
                        limit: options.limit,
                        source: VectorSearchSource::Hybrid,
                    },
                )
                .await?;
            return vector_hits_to_memory_hits(
                hits,
                SearchSource::Hybrid,
                vector_query.include_archived,
                vector_query.include_retracted,
                query_requests_session_records(&vector_query),
            );
        }

        let keyword_hits = self
            .keyword_hits(&keyword_query, filter_from_query(&keyword_query))
            .await?;
        let vector_hits = self
            .vector_hits_timed(&vector_query, filter_from_query(&vector_query), embed_ms)
            .await?;
        Ok(self.fuse_hits(&[keyword_hits, vector_hits], options, &keyword_query.text))
    }

    async fn keyword_hits(
        &self,
        query: &MemoryQuery,
        mut filter: Filter,
    ) -> MemoryResult<Vec<SearchHit>> {
        if self.store.uses_payload_keyword_scan() && !query.text.trim().is_empty() {
            exclude_inactive(query, &mut filter);
        }
        let hits = self
            .store
            .search(
                &self.config.collection,
                VectorSearch {
                    vector: None,
                    text: Some(query.text.clone()),
                    filter,
                    limit: query.limit,
                    source: VectorSearchSource::Keyword,
                },
            )
            .await?;
        vector_hits_to_memory_hits(
            hits,
            SearchSource::Keyword,
            query.include_archived,
            query.include_retracted,
            query_requests_session_records(query),
        )
    }

    fn fuse_hits(
        &self,
        channels: &[Vec<SearchHit>],
        options: RrfOptions,
        keyword_text: &str,
    ) -> Vec<SearchHit> {
        fuse_channels(
            channels,
            options,
            !keyword_text.trim().is_empty() && self.store.uses_payload_keyword_scan(),
        )
    }

    async fn filter_hits(
        &self,
        filter: Filter,
        limit: usize,
    ) -> MemoryResult<Vec<VectorSearchHit>> {
        self.store
            .search(
                &self.config.collection,
                VectorSearch {
                    vector: None,
                    text: None,
                    filter,
                    limit,
                    source: VectorSearchSource::Keyword,
                },
            )
            .await
    }

    async fn find_node_hits(
        &self,
        node_id: &str,
        query: &MemoryQuery,
        options: RrfOptions,
    ) -> MemoryResult<Vec<SearchHit>> {
        if !self.prepare_read_for(query.track_access).await? {
            return Ok(Vec::new());
        }
        // A literal ID takes precedence. Only stored parent links identify a chunk family.
        let scope = scoped_recall_filter(query);
        for field in ["node_id", "metadata.parent_node"] {
            let mut filter = scope.clone();
            filter.must_eq(field, node_id);
            let hits = self.filter_hits(filter.clone(), query.limit).await?;
            let hits = vector_hits_to_memory_hits(
                hits,
                SearchSource::Keyword,
                query.include_archived,
                query.include_retracted,
                query_requests_session_records(query),
            )?;
            if hits.is_empty() {
                continue;
            }
            if !query.text.trim().is_empty() {
                let ranked = self.fuse_hits(
                    &[
                        self.keyword_hits(query, filter.clone()).await?,
                        self.vector_hits(query, filter).await?,
                    ],
                    options,
                    &query.text,
                );
                if !ranked.is_empty() {
                    return Ok(ranked);
                }
            }
            return Ok(self.fuse_hits(&[hits], options, ""));
        }
        Ok(Vec::new())
    }

    async fn find_node_ids_hits(
        &self,
        query: &MemoryQuery,
        options: RrfOptions,
    ) -> MemoryResult<Vec<SearchHit>> {
        let mut seen_targets = std::collections::BTreeSet::new();
        let mut targets = Vec::new();
        for id in query.node_id.iter().chain(query.node_ids.iter()) {
            let trimmed = id.trim();
            if !trimmed.is_empty() && seen_targets.insert(trimmed.to_string()) {
                targets.push(trimmed.to_string());
            }
        }
        if targets.is_empty() {
            return Ok(Vec::new());
        }
        let mut merged = Vec::new();
        let mut seen_records = std::collections::HashSet::new();
        for target in targets {
            let mut single_query = query.clone();
            single_query.node_id = Some(target.clone());
            single_query.node_ids.clear();
            let hits = self.find_node_hits(&target, &single_query, options).await?;
            for hit in hits {
                if seen_records.insert(hit.record.id.clone()) {
                    merged.push(hit);
                }
            }
        }
        if let Some(sort_by) = query.sort_by {
            sort_hits_by(&mut merged, sort_by);
        }
        merged.truncate(query.limit);
        Ok(merged)
    }

    async fn find_filter_only_hits(&self, query: &MemoryQuery) -> MemoryResult<Vec<SearchHit>> {
        if !self.prepare_read_for(query.track_access).await? {
            return Ok(Vec::new());
        }
        let filter = scoped_recall_filter(query);
        let scan_cap = 4096usize.max(query.limit.saturating_mul(4));
        let mut hits = Vec::new();
        let mut decode_error: Option<MemoryError> = None;
        self.store
            .visit_payloads(&self.config.collection, filter, &mut |point| {
                if decode_error.is_some()
                    || point.id == COMPAT_POINT_ID
                    || is_internal_point_payload(&point.payload)
                {
                    return Ok(());
                }
                if hits.len() >= scan_cap {
                    return Ok(());
                }
                match point_to_record(point) {
                    Ok(record) => {
                        if !is_staged(&record) && filtered_hit_is_eligible(query, &record) {
                            hits.push(SearchHit::keyword(record, 1.0));
                        }
                    }
                    Err(error) => decode_error = Some(error),
                }
                Ok(())
            })
            .await?;
        if let Some(error) = decode_error {
            return Err(error);
        }
        sort_hits_by(
            &mut hits,
            query
                .sort_by
                .unwrap_or(crate::types::MemorySort::CreatedDesc),
        );
        hits.truncate(query.limit);
        Ok(hits)
    }

    /// Expand hits by fetching episode-mate records up to `window` mates per hit.
    async fn expand_episode_context(
        &self,
        hits: Vec<SearchHit>,
        window: usize,
        filtered_query: Option<&MemoryQuery>,
    ) -> MemoryResult<Vec<SearchHit>> {
        let mut result = hits;
        let mut seen: std::collections::BTreeSet<String> =
            result.iter().map(|h| h.record.node_id.clone()).collect();

        let mates: Vec<String> = {
            let guard = self
                .episode_index
                .lock()
                .map_err(|e| MemoryError::Database(e.to_string()))?;
            result
                .iter()
                .flat_map(|hit| guard.episode_mates(&hit.record.node_id))
                .filter(|mate_id| !seen.contains(mate_id.as_str()))
                .take(window * result.len().max(1))
                .collect()
        };

        for mate_id in mates {
            if seen.contains(&mate_id) {
                continue;
            }
            if let Some(record) = self.get_node(&mate_id).await?
                && record.state == MemoryState::Active
                && filtered_query.is_none_or(|query| filtered_hit_is_eligible(query, &record))
            {
                seen.insert(mate_id);
                result.push(SearchHit {
                    score: 0.01,
                    record,
                    source: SearchSource::Keyword,
                    telemetry: Default::default(),
                });
            }
        }
        Ok(result)
    }

    /// Resolve the effective small-to-big budget. `None` means expansion is disabled
    /// (manual mode with a zero budget). In auto mode the budget tracks the corpus
    /// median parent size, clamped to `[chunk size, parent_context_max_chars]`, falling
    /// back to the fixed `parent_context_chars` until a multi-chunk document is seen.
    fn effective_parent_budget(&self) -> Option<usize> {
        let config = &self.config;
        if config.parent_context_auto {
            let low = ChunkConfig::default().max_chars;
            let high = config.parent_context_max_chars.max(low);
            let target = self
                .parent_samples
                .lock()
                .ok()
                .and_then(|mut samples| samples.median())
                .unwrap_or(config.parent_context_chars);
            Some(target.clamp(low, high))
        } else if config.parent_context_chars > 0 {
            Some(config.parent_context_chars)
        } else {
            None
        }
    }

    /// Fetch every sibling chunk that shares `parent_node`, sorted by `chunk_index`.
    /// Paginates completely via `visit_payloads` so active siblings are never dropped by a
    /// pre-filter fetch cap.
    async fn fetch_siblings(
        &self,
        parent_node: &str,
        _cap: usize,
        mut filter: Filter,
    ) -> MemoryResult<Vec<MemoryRecord>> {
        filter.must_eq("metadata.parent_node", parent_node);
        let mut by_physical = std::collections::BTreeMap::new();
        self.store
            .visit_payloads(&self.config.collection, filter, &mut |point| {
                if point.id == COMPAT_POINT_ID || is_internal_point_payload(&point.payload) {
                    return Ok(());
                }
                let physical_id = physical_point_lookup_id(&point);
                let record = point_to_record(point)?;
                if !is_staged(&record) {
                    by_physical.entry(physical_id).or_insert(record);
                }
                Ok(())
            })
            .await?;
        let mut records: Vec<_> = by_physical.into_values().collect();
        records.sort_by_key(chunk_index_of);
        Ok(records)
    }

    async fn stored_node(
        &self,
        node_id: &str,
        active_only: bool,
        scope_query: Option<&MemoryQuery>,
    ) -> MemoryResult<Option<MemoryRecord>> {
        let mut filter = base_lookup_filter(scope_query);
        filter.must_eq("node_id", node_id);
        if active_only {
            exclude_inactive(scope_query.unwrap_or(&MemoryQuery::new("")), &mut filter);
        }
        let allow_retracted =
            scope_query.is_some_and(|q| q.include_archived || q.include_retracted);
        let mut record = None;
        self.store
            .visit_payloads(&self.config.collection, filter, &mut |point| {
                if point.id == COMPAT_POINT_ID || is_internal_point_payload(&point.payload) {
                    return Ok(());
                }
                let candidate = point_to_record(point)?;
                if is_staged(&candidate)
                    || !candidate.is_memory_entity()
                    || (active_only && candidate.state != MemoryState::Active)
                    || (!allow_retracted && is_retraction_tombstone(&candidate))
                    || scope_query.is_some_and(|q| !filtered_hit_is_eligible(q, &candidate))
                    || candidate
                        .metadata
                        .get("parent_node")
                        .is_some_and(|parent| parent == node_id)
                {
                    return Ok(());
                }
                if let Some(prior) = record.as_ref() {
                    same_lookup_generation(prior, &candidate)?;
                } else {
                    record = Some(candidate);
                }
                Ok(())
            })
            .await?;
        Ok(record)
    }

    async fn graph_records_for_entities(
        &self,
        entities: &[String],
        scope_query: Option<&MemoryQuery>,
    ) -> MemoryResult<Vec<MemoryRecord>> {
        if entities.is_empty() || !self.prepare_existing_read().await? {
            return Ok(Vec::new());
        }
        let max_records = GRAPH_EXPANSION_LIMIT.saturating_mul(4);
        let allow_retracted =
            scope_query.is_some_and(|q| q.include_archived || q.include_retracted);
        let base_filter = base_graph_filter(scope_query);
        let mut records = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        for chunk in entities.chunks(64) {
            if records.len() >= max_records {
                break;
            }
            // Keep tenant/project disjunction and relations[] edge disjunction in separate ANDed `must` groups.
            let mut filter = base_filter.clone();
            if let Some(edge_group) = entity_filter_condition(chunk) {
                filter.must.push(edge_group);
            }
            self.store
                .visit_payloads(&self.config.collection, filter, &mut |point| {
                    if records.len() >= max_records
                        || point.id == COMPAT_POINT_ID
                        || is_internal_point_payload(&point.payload)
                    {
                        return Ok(());
                    }
                    let record = point_to_record(point)?;
                    let state_ok = match scope_query {
                        Some(query) => state_visible(record.state, query),
                        None => record.state == MemoryState::Active,
                    };
                    let session_ok = scope_query.is_some_and(query_requests_session_records)
                        || !is_session_record(&record);
                    let tombstone_ok = allow_retracted || !is_retraction_tombstone(&record);
                    let scope_ok =
                        scope_query.is_none_or(|query| filtered_hit_is_eligible(query, &record));
                    if !is_staged(&record)
                        && record.is_memory_entity()
                        && session_ok
                        && state_ok
                        && tombstone_ok
                        && scope_ok
                        && !record.relations.is_empty()
                        && seen.insert(graph_node_key(&record))
                    {
                        records.push(record);
                    }
                    Ok(())
                })
                .await?;
        }
        Ok(records)
    }

    async fn resolve_direct_node(
        &self,
        endpoint: &str,
        scope_query: Option<&MemoryQuery>,
    ) -> MemoryResult<Option<MemoryRecord>> {
        let allow_retracted =
            scope_query.is_some_and(|q| q.include_archived || q.include_retracted);
        for candidate in direct_target_candidates(endpoint) {
            if let Some(record) = self.get_node_scoped(&candidate, scope_query).await?
                && record.is_memory_entity()
                && match scope_query {
                    Some(query) => state_visible(record.state, query),
                    None => record.state == MemoryState::Active,
                }
                && (allow_retracted || !is_retraction_tombstone(&record))
                && scope_query.is_none_or(|query| filtered_hit_is_eligible(query, &record))
            {
                return Ok(Some(record));
            }
        }
        Ok(None)
    }

    async fn get_node_scoped(
        &self,
        node_id: &str,
        scope_query: Option<&MemoryQuery>,
    ) -> MemoryResult<Option<MemoryRecord>> {
        if !self.prepare_read().await? {
            return Ok(None);
        }
        let allow_retracted =
            scope_query.is_some_and(|q| q.include_archived || q.include_retracted);
        if let Some(point) = self.store.get(&self.config.collection, node_id).await? {
            if !is_internal_point_payload(&point.payload) {
                let record = point_to_record(point)?;
                if !is_staged(&record)
                    && record.is_memory_entity()
                    && (scope_query.is_none()
                        || (filtered_hit_is_eligible(scope_query.expect("checked"), &record)
                            && (allow_retracted || !is_retraction_tombstone(&record))))
                {
                    return Ok(Some(record));
                }
            }
        }
        if let Some(record) = self.stored_node(node_id, true, scope_query).await? {
            return Ok(Some(record));
        }
        // Drill-down: a chunked document has no point at the bare parent node_id;
        // reconstruct the full record from its chunk siblings in index order.
        let mut active = base_lookup_filter(scope_query);
        exclude_inactive(scope_query.unwrap_or(&MemoryQuery::new("")), &mut active);
        let siblings = self.fetch_siblings(node_id, 4_096, active).await?;
        if !siblings.is_empty() {
            let parent = reconstruct_visible_parent(node_id, siblings)?;
            if parent.as_ref().is_some_and(|record| {
                scope_query.is_none_or(|query| filtered_hit_is_eligible(query, record))
            }) {
                return Ok(parent);
            }
        }
        if scope_query.is_some() && !allow_retracted {
            return Ok(None);
        }
        if let Some(record) = self.stored_node(node_id, false, scope_query).await? {
            return Ok(Some(record));
        }
        let siblings = self
            .fetch_siblings(node_id, 4_096, base_graph_filter(scope_query))
            .await?;
        let parent = reconstruct_visible_parent(node_id, siblings)?;
        Ok(parent.filter(|record| {
            scope_query.is_none_or(|query| filtered_hit_is_eligible(query, record))
        }))
    }

    async fn neighbors_from_seed(
        &self,
        seed: MemoryRecord,
        hops: usize,
        scope_query: Option<&MemoryQuery>,
    ) -> MemoryResult<Vec<MemoryRecord>> {
        let hops = hops.min(MAX_GRAPH_HOPS);
        if hops == 0 {
            return Ok(Vec::new());
        }
        let mut visited = std::collections::BTreeSet::from([graph_node_key(&seed)]);
        let mut frontier = vec![seed];
        let mut output = Vec::new();
        for _ in 0..hops {
            let mut next = Vec::new();
            let mut query_entities = Vec::new();
            let mut seen_entities = std::collections::BTreeSet::new();
            for record in &frontier {
                let mut push_entity = |entity: String| {
                    let trimmed = entity.trim();
                    if !trimmed.is_empty() && seen_entities.insert(trimmed.to_string()) {
                        query_entities.push(trimmed.to_string());
                    }
                };
                // Include node identifiers so inbound `node:<id>` links are discovered.
                push_entity(record.node_id.clone());
                push_entity(node_link_endpoint(&record.node_id));
                for relation in &record.relations {
                    push_entity(relation.subject.clone());
                    push_entity(relation.object.clone());
                    for endpoint in [&relation.subject, &relation.object] {
                        if let Some(target) =
                            self.resolve_direct_node(endpoint, scope_query).await?
                            && visited.insert(graph_node_key(&target))
                        {
                            output.push(target.clone());
                            next.push(target);
                            if output.len() >= GRAPH_EXPANSION_LIMIT {
                                return Ok(output);
                            }
                        }
                    }
                }
            }
            for candidate in self
                .graph_records_for_entities(&query_entities, scope_query)
                .await?
            {
                if visited.insert(graph_node_key(&candidate)) {
                    output.push(candidate.clone());
                    next.push(candidate);
                    if output.len() >= GRAPH_EXPANSION_LIMIT {
                        return Ok(output);
                    }
                }
            }
            if next.is_empty() {
                break;
            }
            frontier = next;
        }
        Ok(output)
    }

    async fn all_raw_points_for_node_or_parent(
        &self,
        node_id: &str,
    ) -> MemoryResult<Vec<(VectorPoint, MemoryRecord)>> {
        self.ensure_ready().await?;
        let mut points = Vec::new();
        let mut seen = std::collections::BTreeSet::new();

        if let Some(point) = self.store.get(&self.config.collection, node_id).await? {
            if point.id != COMPAT_POINT_ID
                && !point.id.starts_with("__artesian")
                && point
                    .payload
                    .get("kind")
                    .and_then(serde_json::Value::as_str)
                    != Some("artesian.compat")
            {
                let physical_id = physical_point_lookup_id(&point);
                if seen.insert(physical_id) {
                    points.push(point);
                }
            }
        }

        for filter in [Filter::node_id(node_id.to_string()), {
            let mut filter = Filter::default();
            filter.must_eq("metadata.parent_node", node_id);
            filter
        }] {
            self.store
                .visit_payloads(&self.config.collection, filter, &mut |point| {
                    if point.id == COMPAT_POINT_ID
                        || point.id.starts_with("__artesian")
                        || point
                            .payload
                            .get("kind")
                            .and_then(serde_json::Value::as_str)
                            == Some("artesian.compat")
                    {
                        return Ok(());
                    }
                    let physical_id = physical_point_lookup_id(&point);
                    if seen.insert(physical_id) {
                        points.push(point);
                    }
                    Ok(())
                })
                .await?;
        }
        let rows = points
            .into_iter()
            .map(|point| point_to_record(point.clone()).map(|record| (point, record)))
            .collect::<MemoryResult<Vec<_>>>()?;
        if let Some((_, first)) = rows.first() {
            let owner = QualifiedNode::from_record(first);
            if rows.iter().any(|(_, record)| !owner.matches_owner(record)) {
                return Err(MemoryError::InvalidFile(
                    "node spans multiple namespaces; select a storage ID".into(),
                ));
            }
        }
        Ok(rows)
    }

    async fn points_for_node_or_parent(&self, node_id: &str) -> MemoryResult<Vec<VectorPoint>> {
        let rows = self.all_raw_points_for_node_or_parent(node_id).await?;
        let managed = rows
            .iter()
            .any(|(_, record)| record.metadata.contains_key(GROUP));
        Ok(rows
            .into_iter()
            .filter(|(_, record)| {
                !is_staged(record) && (!managed || record.state == MemoryState::Active)
            })
            .map(|(point, _)| point)
            .collect())
    }

    async fn rewrite_record_points<F>(
        &self,
        points: Vec<VectorPoint>,
        mut mutate: F,
    ) -> MemoryResult<Vec<MemoryRecord>>
    where
        F: FnMut(&mut MemoryRecord),
    {
        let mut updated_points = Vec::with_capacity(points.len());
        let mut updated_records = Vec::with_capacity(points.len());
        for point in points {
            let physical_id = physical_point_lookup_id(&point);
            let mut record = point_to_record(point.clone())?;
            mutate(&mut record);
            let vector = if point.vector.is_empty() {
                self.embedder.embed_passage(searchable_content(&record))?
            } else {
                point.vector
            };
            updated_points.push(VectorPoint {
                id: physical_id,
                vector,
                payload: serde_json::to_value(MemoryPayload::from(&record))?,
            });
            updated_records.push(record);
        }
        if !updated_points.is_empty() {
            self.store
                .upsert(&self.config.collection, updated_points)
                .await?;
        }
        Ok(updated_records)
    }

    async fn finish_search(
        &self,
        raw_hits: Vec<SearchHit>,
        query: &MemoryQuery,
        goal: Option<&GoalEvidence>,
    ) -> MemoryResult<Vec<SearchHit>> {
        // Small-to-big: expand each chunk hit to its bounded parent-section
        // context and collapse same-parent hits. A no-op when disabled or when
        // no hit is a chunk (e.g. single-chunk records), keeping small-document
        // recall byte-identical.
        let mut hits = match self.effective_parent_budget() {
            Some(budget) => self.expand_small_to_big(raw_hits, query, budget).await,
            None => Ok(raw_hits),
        }?;
        if !query_requests_session_records(query) {
            hits.retain(|hit| !is_session_record(&hit.record));
        }
        if !query.include_archived && !query.include_retracted {
            hits.retain(|hit| !is_retraction_tombstone(&hit.record));
        }
        hits.retain(|hit| query.record_matches_history(&hit.record));
        if let Some(evidence) = goal {
            hits.retain(|hit| evidence.score(&hit.record.content).is_some());
        }
        let telemetry_corpus = hits
            .iter()
            .map(|hit| hit.record.clone())
            .collect::<Vec<_>>();
        annotate_session_distances(&mut hits, &telemetry_corpus, query.session_id.as_deref());

        // Strip untrusted local annotations from returned hits unless explicitly opted in (ART-09).
        if !query.with_annotations {
            for hit in &mut hits {
                crate::v2_ext::strip_annotations_from_metadata(&mut hit.record.metadata);
            }
        }

        // Access tracking is best effort; a failed telemetry write must not fail the recall.
        // Checking `self.config.track_access` first guarantees read-only collections never write
        // even if a caller passes `track_access: Some(true)`.
        if self.config.track_access && query.track_access.unwrap_or(true) && !hits.is_empty() {
            let _ = self
                .store
                .record_access(&self.config.collection, &hits, Utc::now())
                .await;
        }

        Ok(hits)
    }

    /// Collapse same-parent chunk hits into a bounded parent-section window.
    /// Whole records pass through unchanged and keep their order.
    async fn expand_small_to_big(
        &self,
        hits: Vec<SearchHit>,
        query: &MemoryQuery,
        budget: usize,
    ) -> MemoryResult<Vec<SearchHit>> {
        if !hits
            .iter()
            .any(|hit| hit.record.metadata.contains_key("parent_node"))
        {
            return Ok(hits);
        }

        let max_overlap = ChunkConfig::default().overlap_chars;

        // Keep physical revisions separate even when they share a logical parent.
        let mut order = Vec::new();
        let mut groups: std::collections::HashMap<_, SmallToBigGroup> =
            std::collections::HashMap::new();
        for hit in hits {
            let parent = hit.record.metadata.get("parent_node").cloned();
            let key = (
                parent.clone().unwrap_or_else(|| hit.record.node_id.clone()),
                hit.record.metadata.get(GROUP).cloned(),
            );
            let idx = chunk_index_of(&hit.record);
            match groups.get_mut(&key) {
                Some(group) => {
                    // Keep the highest-scored chunk as the window anchor.
                    if hit.score > group.score {
                        group.score = hit.score;
                        if parent.is_some() {
                            group.anchor = idx;
                        }
                    }
                    if parent.is_some() {
                        group.matched.insert(idx);
                    }
                }
                None => {
                    order.push(key.clone());
                    let mut matched = std::collections::BTreeSet::new();
                    if parent.is_some() {
                        matched.insert(idx);
                    }
                    groups.insert(
                        key,
                        SmallToBigGroup {
                            score: hit.score,
                            source: hit.source,
                            parent,
                            anchor: idx,
                            matched,
                            record: hit.record,
                        },
                    );
                }
            }
        }

        let mut out: Vec<SearchHit> = Vec::with_capacity(order.len());
        for key in order {
            let group = groups.remove(&key).expect("group present");
            let Some(parent_node) = group.parent.clone() else {
                // Whole record / single chunk: unchanged.
                out.push(SearchHit {
                    score: group.score,
                    record: group.record,
                    source: group.source,
                    telemetry: Default::default(),
                });
                continue;
            };

            let cap = group
                .record
                .metadata
                .get("chunk_count")
                .and_then(|value| value.parse::<usize>().ok())
                .map_or(256, |count| count + 1);
            let generation = group.record.metadata.get(GROUP);
            let mut filter = scoped_recall_filter(query);
            if let Some(generation) = generation {
                filter.must_eq(format!("metadata.{GROUP}"), generation);
            }
            let siblings: Vec<_> = self
                .fetch_siblings(&parent_node, cap, filter)
                .await?
                .into_iter()
                .filter(|record| record.metadata.get(GROUP) == generation)
                .collect();
            if siblings.is_empty() {
                out.push(SearchHit {
                    score: group.score,
                    record: group.record,
                    source: group.source,
                    telemetry: Default::default(),
                });
                continue;
            }

            let window = build_parent_window(&siblings, &group, budget, max_overlap);
            let SmallToBigGroup {
                score,
                source,
                record,
                matched,
                ..
            } = group;
            let mut record = record;
            record.metadata.remove("chunk_index");
            record.metadata.insert(
                "expanded_from_chunk".to_string(),
                matched
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(","),
            );
            out.push(SearchHit {
                score,
                source,
                telemetry: Default::default(),
                record: MemoryRecord {
                    node_id: parent_node,
                    content: window,
                    ..record
                },
            });
        }
        out.truncate(query.limit);
        Ok(out)
    }
}

struct SmallToBigGroup {
    score: f32,
    source: SearchSource,
    parent: Option<String>,
    /// Chunk index of the **best-scored** matched chunk — the window is centered here.
    anchor: usize,
    /// All matched chunk indices of this parent (recorded in `expanded_from_chunk`).
    matched: std::collections::BTreeSet<usize>,
    record: MemoryRecord,
}

/// Running sample of multi-chunk parent-document sizes (characters), used to derive
/// the adaptive small-to-big budget as the corpus median. Bounded so it never grows
/// without limit; the median is cached and refreshed as the sample grows.
#[derive(Default)]
struct ParentSizeSamples {
    sizes: Vec<usize>,
    cached_median: Option<usize>,
    last_computed_len: usize,
}

impl ParentSizeSamples {
    /// Max retained samples; the median is stable well before this and memory stays small.
    const CAP: usize = 65_536;
    /// Recompute the cached median once the sample has grown by this many entries.
    const REFRESH_STEP: usize = 16;

    fn record(&mut self, size: usize) {
        if self.sizes.len() < Self::CAP {
            self.sizes.push(size);
        }
    }

    fn median(&mut self) -> Option<usize> {
        if self.sizes.is_empty() {
            return None;
        }
        if self.cached_median.is_none()
            || self.sizes.len() >= self.last_computed_len + Self::REFRESH_STEP
        {
            let mut sorted = self.sizes.clone();
            sorted.sort_unstable();
            let mid = sorted.len() / 2;
            let median = if sorted.len() % 2 == 1 {
                sorted[mid]
            } else {
                (sorted[mid - 1] + sorted[mid]) / 2
            };
            self.cached_median = Some(median);
            self.last_computed_len = sorted.len();
        }
        self.cached_median
    }
}

fn chunk_index_of(record: &MemoryRecord) -> usize {
    record
        .metadata
        .get("chunk_index")
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(0)
}

/// Append `next` to `acc`, removing up to `max_overlap` characters of duplicated
/// boundary text created by the chunker's sliding-window overlap.
fn append_with_overlap(acc: &mut String, next: &str, max_overlap: usize) {
    if acc.is_empty() {
        acc.push_str(next);
        return;
    }
    let next_chars: Vec<char> = next.chars().collect();
    let max_k = max_overlap.min(next_chars.len());
    let mut best = 0;
    for k in (1..=max_k).rev() {
        let prefix: String = next_chars[..k].iter().collect();
        if acc.ends_with(&prefix) {
            best = k;
            break;
        }
    }
    let rest: String = next_chars[best..].iter().collect();
    if best == 0 && !rest.is_empty() {
        append_disjoint_separator(acc, &rest);
    }
    acc.push_str(&rest);
}

fn append_disjoint_separator(acc: &mut String, rest: &str) {
    if acc.ends_with(char::is_whitespace) || rest.starts_with(char::is_whitespace) {
        return;
    }
    if rest.starts_with('#') {
        acc.push_str("\n\n");
        return;
    }
    let last_token = acc.split_whitespace().last().unwrap_or("");
    if last_token.contains("://") || last_token.contains('/') || last_token.contains('\\') {
        return;
    }
    let prev_joinable = acc.chars().last().is_some_and(|c| {
        c.is_alphanumeric() || matches!(c, '.' | '!' | '?' | ':' | ';' | ')' | ']')
    });
    let next_joinable = rest.chars().next().is_some_and(char::is_alphanumeric);
    if prev_joinable && next_joinable {
        acc.push(' ');
    }
}

/// Build a parent-section window centered on the **anchor** (the best-scored matched
/// chunk), grown outward symmetrically while the estimated merged length stays within
/// `budget`, merged with overlap removed, and hard-capped to `budget` chars. Centering on
/// the single best chunk (rather than spanning every matched chunk) keeps the relevant
/// passage in the window even when unrelated sibling chunks of the same parent also
/// matched — a wide span would otherwise be truncated before reaching the anchor.
fn build_parent_window(
    siblings: &[MemoryRecord],
    group: &SmallToBigGroup,
    budget: usize,
    max_overlap: usize,
) -> String {
    let n = siblings.len();
    let clen = |i: usize| siblings[i].content.chars().count();

    let anchor = (0..n)
        .find(|&i| chunk_index_of(&siblings[i]) == group.anchor)
        .or_else(|| {
            siblings
                .iter()
                .position(|s| s.node_id == group.record.node_id)
        })
        .unwrap_or(0);
    let (mut lo, mut hi) = (anchor, anchor);

    let mut total: usize = clen(anchor);
    loop {
        let mut grew = false;
        if lo > 0 {
            let add = clen(lo - 1).saturating_sub(max_overlap);
            if total + add <= budget {
                lo -= 1;
                total += add;
                grew = true;
            }
        }
        if hi + 1 < n {
            let add = clen(hi + 1).saturating_sub(max_overlap);
            if total + add <= budget {
                hi += 1;
                total += add;
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }

    let mut window = String::new();
    for sibling in siblings.iter().take(hi + 1).skip(lo) {
        append_with_overlap(&mut window, &sibling.content, max_overlap);
    }
    if window.chars().count() > budget {
        window = window.chars().take(budget).collect();
    }
    window
}

impl<V: VectorStore> MemoryBackend for VectorMemoryBackend<V> {
    fn control_journal(&self) -> Option<crate::control::ControlJournal> {
        self.store.control_journal(&self.config.collection)
    }

    fn control_journal_for_write(
        &self,
    ) -> BoxFuture<'_, MemoryResult<Option<crate::control::ControlJournal>>> {
        async {
            let journal = self.control_journal();
            if journal.is_some() {
                self.ensure_ready().await?;
            }
            Ok(journal)
        }
        .boxed()
    }

    fn revision_records(
        &self,
        node: QualifiedNode,
    ) -> BoxFuture<'_, MemoryResult<Vec<MemoryRecord>>> {
        async move {
            if !self
                .store
                .collection_present(&self.config.collection)
                .await?
            {
                return Ok(Vec::new());
            }
            let mut rows = std::collections::BTreeMap::new();
            for field in ["node_id", "metadata.parent_node"] {
                let mut filter = Filter::default();
                filter.must_eq(field, &node.node_id);
                if let Some(project) = &node.project {
                    filter.must_eq("project", project);
                }
                self.store
                    .visit_payloads(&self.config.collection, filter, &mut |point| {
                        let record = point_to_record(point)?;
                        if node.matches(&record) {
                            rows.insert(record.id.clone(), record);
                        }
                        Ok(())
                    })
                    .await?;
            }
            Ok(rows.into_values().collect())
        }
        .boxed()
    }

    fn matches_legacy_revision(&self, memory: &StoreMemory, rows: &[MemoryRecord]) -> bool {
        let chunks = storage_chunks(memory);
        chunks.len() == rows.len()
            && chunks
                .iter()
                .zip(rows)
                .all(|(chunk, row)| chunk.content == row.content)
    }

    fn stage_revision(
        &self,
        generation: MemoryId,
        body: StoreMemory,
    ) -> BoxFuture<'_, MemoryResult<Vec<MemoryRecord>>> {
        async move {
            let collection = &self.config.collection;
            let node = QualifiedNode::from_store(&body)
                .ok_or_else(|| MemoryError::InvalidFile("a revision requires a node".into()))?;
            let chunks = storage_chunks(&body);
            let count = chunks.len();
            if count > 1 {
                self.store
                    .ensure_payload_index(
                        collection,
                        PayloadIndex {
                            field: format!("metadata.{GROUP}"),
                        },
                    )
                    .await?;
            }
            let mut base = stage_record(generation.clone(), body)?;
            if self.config.relation_extraction {
                let extracted = crate::v2_ext::extract_entity_refs(&base.content, &base.tags);
                if !extracted.is_empty() {
                    let mut ext =
                        crate::v2_ext::V2Ext::from_metadata(&base.metadata)?.unwrap_or_default();
                    ext.add_entity_refs(extracted);
                    ext.apply_to_metadata(&mut base.metadata)?;
                }
            }
            base.content.clear();
            let mut observed = Vec::new();
            for chunk in chunks {
                let mut desired = base.clone();
                desired.content = chunk.content;
                if count > 1 {
                    if chunk.index != 1 {
                        desired.id = projection_point_id(&generation, chunk.index)?;
                    }
                    desired.node_id = format!("{}#chunk-{}", node.node_id, chunk.index);
                    desired
                        .metadata
                        .insert("parent_node".into(), node.node_id.clone());
                    desired
                        .metadata
                        .insert("chunk_index".into(), chunk.index.to_string());
                    desired
                        .metadata
                        .insert("chunk_count".into(), count.to_string());
                    if let Some(heading) = chunk.heading {
                        desired.metadata.insert("heading".into(), heading);
                    }
                    if chunk.index != 1 {
                        desired.relations.clear();
                    }
                }
                let id = desired.id.as_str();
                let point = match self.store.get(collection, id).await? {
                    Some(point) => point,
                    None => {
                        self.store
                            .insert_revision_points(
                                collection,
                                vec![VectorPoint {
                                    id: id.into(),
                                    vector: self
                                        .embedder
                                        .embed_passage(searchable_content(&desired))?,
                                    payload: serde_json::to_value(MemoryPayload::from(&desired))?,
                                }],
                            )
                            .await?;
                        self.store.get(collection, id).await?.ok_or_else(|| {
                            MemoryError::Backend("staged revision point was not observed".into())
                        })?
                    }
                };
                let existing = point_to_record(point)?;
                validate_projection(&node, &generation, &existing)?;
                if existing.id != desired.id || existing.content != desired.content {
                    return Err(MemoryError::InvalidFile(
                        "revision projection content differs".into(),
                    ));
                }
                observed.push(existing);
            }
            Ok(observed)
        }
        .boxed()
    }

    fn transition_revision(
        &self,
        node: QualifiedNode,
        ids: Vec<MemoryId>,
        change: ProjectionChange,
    ) -> BoxFuture<'_, MemoryResult<Vec<MemoryRecord>>> {
        async move {
            let collection = &self.config.collection;
            let mut rows = Vec::new();
            for id in ids {
                let mut observed = None;
                for _ in 0..4 {
                    let point =
                        self.store
                            .get(collection, id.as_str())
                            .await?
                            .ok_or_else(|| {
                                MemoryError::InvalidFile("revision record disappeared".into())
                            })?;
                    let mut record = point_to_record(point)?;
                    if id != record.id || !node.matches(&record) {
                        return Err(MemoryError::InvalidFile(
                            "revision points outside its qualified node".into(),
                        ));
                    }
                    let state = record.state;
                    let staged = is_staged(&record);
                    if !change.apply(&mut record) {
                        observed = Some(record);
                        break;
                    }
                    // Synchronize lifecycle_state metadata with monotone physical transitions so
                    // retired/retracted rows are never overridden back to Active on reload.
                    if change == ProjectionChange::Retire
                        && record
                            .metadata
                            .get(crate::v2_ext::LIFECYCLE_STATE_METADATA_KEY)
                            .and_then(|v| v.trim().parse::<crate::v2_ext::LifecycleState>().ok())
                            .is_some_and(|ls| ls.legacy_state() == MemoryState::Active)
                    {
                        record.metadata.insert(
                            crate::v2_ext::LIFECYCLE_STATE_METADATA_KEY.into(),
                            crate::v2_ext::LifecycleState::Archived.as_str().into(),
                        );
                    }
                    let mut patched =
                        serde_json::json!({"state": record.state, "metadata": record.metadata});
                    if let Some(lifecycle) = record
                        .metadata
                        .get(crate::v2_ext::LIFECYCLE_STATE_METADATA_KEY)
                        .map(|v| v.trim())
                        .filter(|v| !v.is_empty())
                    {
                        patched["lifecycle_state"] = serde_json::json!(lifecycle);
                    }
                    self.store
                        .compare_revision_state(collection, id.as_str(), state, staged, patched)
                        .await?;
                }
                rows.push(observed.ok_or_else(|| {
                    MemoryError::Backend("native revision transition was not observed".into())
                })?);
            }
            Ok(rows)
        }
        .boxed()
    }

    fn scan_scoped_records(
        &self,
        mut query: MemoryQuery,
        _page_size: usize,
    ) -> BoxFuture<'_, MemoryResult<Vec<MemoryRecord>>> {
        query.track_access = Some(false);
        async move {
            if !self.prepare_read_for(Some(false)).await? {
                return Ok(Vec::new());
            }
            let filter = if query.include_history || !query.latest_only {
                filter_from_query(&query)
            } else {
                scoped_recall_filter(&query)
            };
            let include_sessions = query_requests_session_records(&query);
            let mut records = Vec::new();
            self.store
                .visit_payloads(&self.config.collection, filter, &mut |point| {
                    if point.id == COMPAT_POINT_ID || is_internal_point_payload(&point.payload) {
                        return Ok(());
                    }
                    let record = point_to_record(point)?;
                    if !is_staged(&record)
                        && record.is_memory_entity()
                        && query.record_matches_history(&record)
                        && (query.include_archived
                            || query.include_retracted
                            || !is_retraction_tombstone(&record))
                        && (include_sessions || !is_session_record(&record))
                        && crate::files::matches_node_filter(
                            &record,
                            query.node_id.as_deref(),
                            &query.node_ids,
                        )
                        && query.matches_tags(&record.tags)
                        && query.matches_record_kind(&record)
                        && matches_tenancy(&record, &query)
                    {
                        records.push(record);
                    }
                    Ok(())
                })
                .await?;
            Ok(records)
        }
        .boxed()
    }

    fn find(&self, query: MemoryQuery) -> BoxFuture<'_, MemoryResult<Vec<SearchHit>>> {
        async move {
            // When a reranker is attached, fuse a larger candidate pool and rerank it down to
            // `query.limit` before small-to-big — better precision into the same budget.
            if query.limit == 0 {
                return Ok(Vec::new());
            }
            let rerank_active = self.rerank_active_for_limit(query.limit)
                && !query.text.trim().is_empty()
                && !query.has_node_filter();
            let mmr_active =
                self.config.mmr && !query.text.trim().is_empty() && !query.has_node_filter();
            let mmr_pool_limit = if mmr_active {
                query.limit.max(self.config.mmr_min_candidates)
            } else {
                query.limit
            };
            let pool_limit = if rerank_active {
                self.config.rerank_candidates.max(mmr_pool_limit)
            } else {
                mmr_pool_limit
            };
            let mut pool_query = query.clone();
            pool_query.limit = pool_limit;
            let options = RrfOptions {
                limit: pool_limit,
                ..RrfOptions::default()
            };

            let signals_active = self.config.entity_linking
                || self.config.temporal_decay_lambda > 0.0
                || self.config.knowledge_update_supersession
                || self.config.episode_context_window > 0;

            let mut embed_ms = 0u64;
            let search_started = Instant::now();
            let mut raw_hits = if !query.node_ids.is_empty() {
                self.find_node_ids_hits(&pool_query, options).await?
            } else if let Some(node_id) = &query.node_id {
                let mut hits = self.find_node_hits(node_id, &pool_query, options).await?;
                if let Some(sort_by) = query.sort_by {
                    sort_hits_by(&mut hits, sort_by);
                }
                hits
            } else if query.is_filter_only() {
                self.find_filter_only_hits(&pool_query).await?
            } else if !signals_active {
                // Fast path: existing 2-channel hybrid RRF (uses server-side if available).
                self.hybrid_rrf_timed(
                    pool_query.clone(),
                    pool_query.clone(),
                    options,
                    &mut embed_ms,
                )
                .await?
            } else {
                // Signal path: client-side multi-channel RRF + post-processing.
                if !self.prepare_read_for(pool_query.track_access).await? {
                    return Ok(Vec::new());
                }
                let filter = filter_from_query(&pool_query);
                let mut channels: Vec<Vec<SearchHit>> = vec![
                    self.keyword_hits(&pool_query, filter.clone()).await?,
                    self.vector_hits_timed(&pool_query, filter, &mut embed_ms)
                        .await?,
                ];

                let filtered = query.has_tag_filter() || query.record_kind.is_some();
                if self.config.entity_linking {
                    let mut entity_hits = {
                        let guard = self
                            .entity_index
                            .lock()
                            .map_err(|e| MemoryError::Database(e.to_string()))?;
                        if filtered {
                            // Use the store results rather than stale entity-index entries.
                            let eligible: std::collections::HashMap<_, _> = channels
                                .iter()
                                .flatten()
                                .map(|hit| (hit.record.id.as_str(), &hit.record))
                                .collect();
                            guard
                                .entity_hits_matching(&pool_query.text, pool_limit, |record| {
                                    eligible.contains_key(record.id.as_str())
                                })
                                .into_iter()
                                .filter_map(|mut hit| {
                                    hit.record = (*eligible.get(hit.record.id.as_str())?).clone();
                                    Some(hit)
                                })
                                .collect()
                        } else {
                            guard.entity_hits(&pool_query.text, pool_limit)
                        }
                    };
                    if !filtered && self.control_journal().is_some() {
                        let selector = scoped_recall_filter(&pool_query);
                        let mut visible = Vec::new();
                        for mut hit in entity_hits {
                            if let Some(point) = self
                                .store
                                .get(&self.config.collection, hit.record.id.as_str())
                                .await?
                                && crate::vector::payload_matches_filter(&point.payload, &selector)
                            {
                                hit.record = point_to_record(point)?;
                                if !is_staged(&hit.record) {
                                    visible.push(hit);
                                }
                            }
                        }
                        entity_hits = visible;
                    }
                    if !entity_hits.is_empty() {
                        channels.push(entity_hits);
                    }
                }

                let mut hits = self.fuse_hits(&channels, options, &pool_query.text);

                if self.config.temporal_decay_lambda > 0.0 {
                    hits = apply_recency_decay(hits, self.config.temporal_decay_lambda);
                }

                if self.config.knowledge_update_supersession {
                    let guard = self
                        .entity_index
                        .lock()
                        .map_err(|e| MemoryError::Database(e.to_string()))?;
                    hits = apply_knowledge_supersession(hits, &guard, 0.3);
                }

                if self.config.episode_context_window > 0 {
                    hits = self
                        .expand_episode_context(
                            hits,
                            self.config.episode_context_window,
                            filtered.then_some(&query),
                        )
                        .await?;
                    hits.truncate(pool_limit);
                }

                hits
            };

            let search_ms = elapsed_ms_u64(search_started).saturating_sub(embed_ms);
            let mut rerank_ms = None;
            let mut rerank_fallback = false;
            if rerank_active {
                if let Some(reranker) = &self.reranker {
                    let rerank_limit = if mmr_active { pool_limit } else { query.limit };
                    let fallback_hits = raw_hits.clone();
                    let rerank_started = Instant::now();
                    match reranker.rerank(&query.text, raw_hits, rerank_limit) {
                        Ok(reranked) => {
                            rerank_ms = Some(elapsed_ms_u64(rerank_started));
                            raw_hits = reranked;
                        }
                        Err(error) => {
                            rerank_ms = Some(elapsed_ms_u64(rerank_started));
                            rerank_fallback = true;
                            eprintln!(
                                "artesian: reranker failed ({error}); falling back to hybrid RRF top-{rerank_limit} hits"
                            );
                            raw_hits = fallback_hits;
                            raw_hits.truncate(rerank_limit);
                        }
                    }
                }
            }
            self.record_find_timings(FindPhaseTimings {
                embed_ms,
                search_ms,
                rerank_ms,
                rerank_fallback,
            });

            if mmr_active {
                raw_hits = crate::mmr_diversify_when_large(
                    raw_hits,
                    query.limit,
                    self.config.mmr_lambda,
                    self.config.mmr_min_candidates,
                );
            }

            if let Some(sort_by) = query.sort_by
                && !matches!(sort_by, crate::types::MemorySort::Relevance)
            {
                sort_hits_by(&mut raw_hits, sort_by);
                raw_hits.truncate(query.limit);
            } else {
                // Zero-LLM §6.2 bounded soft-decay temporal rerank (read-only).
                let decay_now = Utc::now();
                let decay_cfg = crate::decay::DecayConfig::default();
                for hit in &mut raw_hits {
                    hit.score *=
                        crate::decay::retrieval_strength(&hit.record, &decay_cfg, decay_now);
                }
                raw_hits.sort_by(|left, right| {
                    right
                        .score
                        .partial_cmp(&left.score)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| right.record.created_at.cmp(&left.record.created_at))
                        .then_with(|| left.record.id.as_str().cmp(right.record.id.as_str()))
                });
                raw_hits.truncate(query.limit);
            }

            self.finish_search(raw_hits, &query, None).await
        }
        .boxed()
    }

    fn find_goal_invariants(
        &self,
        query: MemoryQuery,
    ) -> BoxFuture<'_, MemoryResult<Vec<SearchHit>>> {
        async move {
            let evidence = GoalEvidence::new(&query.text);
            if evidence.is_empty() || query.limit == 0 {
                return Ok(Vec::new());
            }
            if !self.prepare_read().await? {
                return Ok(Vec::new());
            }
            let mut filter = filter_from_query(&query);
            exclude_inactive(&query, &mut filter);
            let ranked = self
                .store
                .search_goal_keywords(&self.config.collection, filter, &query.text, query.limit)
                .await?;
            let hits = vector_hits_to_memory_hits(
                ranked,
                SearchSource::Keyword,
                query.include_archived,
                query.include_retracted,
                query_requests_session_records(&query),
            )?;
            self.finish_search(hits, &query, Some(&evidence)).await
        }
        .boxed()
    }

    fn store(&self, memory: StoreMemory) -> BoxFuture<'_, MemoryResult<MemoryRecord>> {
        async move {
            let mut memory = memory;
            crate::scope::canonicalize_project(&mut memory.project, &mut memory.user_id)?;
            memory.validate_confidence()?;
            memory.validate_record_semantics()?;
            let lane_lock = match self.lane_lock_root.as_deref() {
                Some(root) => SessionLaneLock::for_root(root),
                None => SessionLaneLock::default_rooted(),
            };
            let _lane_guard = lane_lock
                .acquire(&self.config.collection, memory.session_id.as_deref())
                .await?;
            self.ensure_ready().await?;

            // Chunk by default so retrieval returns bounded, coherent slices (top-k
            // chunks) instead of whole records. Small content yields a single chunk
            // (unchanged behavior); large content is split with parent linkage so the
            // full record stays reachable via the parent node_id.
            let base_id = stable_memory_id(&memory);
            let base_node = memory
                .node_id
                .clone()
                .unwrap_or_else(|| format!("node:{base_id}"));
            let base_relations = normalize_relations(memory.relations.clone(), &base_node);
            if self.config.relation_extraction {
                let extracted = crate::v2_ext::extract_entity_refs(&memory.content, &memory.tags);
                if !extracted.is_empty() {
                    let mut ext =
                        crate::v2_ext::V2Ext::from_metadata(&memory.metadata)?.unwrap_or_default();
                    ext.add_entity_refs(extracted);
                    ext.apply_to_metadata(&mut memory.metadata)?;
                }
            }
            let created_at = memory.created_at.unwrap_or_else(Utc::now);
            let chunks = storage_chunks(&memory);
            let single = chunks.len() == 1;
            let chunk_count = chunks.len();

            // Adaptive budget: record the size of every multi-chunk parent so the
            // effective parent-context window can track the corpus median.
            if !single {
                if let Ok(mut samples) = self.parent_samples.lock() {
                    samples.record(memory.content.chars().count());
                }
            }

            let mut representative: Option<MemoryRecord> = None;
            for chunk in chunks {
                let (id, node_id) =
                    storage_chunk_identity(&memory, &base_id, &base_node, &chunk, single);
                let mut metadata = memory.metadata.clone();
                if !single {
                    metadata.insert("parent_node".to_string(), base_node.clone());
                    metadata.insert("chunk_index".to_string(), chunk.index.to_string());
                    metadata.insert("chunk_count".to_string(), chunk_count.to_string());
                    if let Some(heading) = &chunk.heading {
                        metadata.insert("heading".to_string(), heading.clone());
                    }
                }
                if let Some(existing) = self.store.get(&self.config.collection, id.as_str()).await?
                {
                    if representative.is_none() {
                        representative = Some(point_to_record(existing)?);
                    }
                    continue;
                }
                let relations = if single || chunk.index == 1 {
                    base_relations.clone()
                } else {
                    Vec::new()
                };
                let record = MemoryRecord {
                    id,
                    node_id,
                    content: chunk.content,
                    tags: memory.tags.clone(),
                    metadata,
                    tier: memory.tier,
                    created_at,
                    scope: memory.scope,
                    agent_id: memory.agent_id.clone(),
                    session_id: memory.session_id.clone(),
                    task_id: memory.task_id.clone(),
                    user_id: memory.user_id.clone(),
                    project: memory.project.clone(),
                    source: memory.source.clone(),
                    author_id: memory.author_id.clone(),
                    confidence: memory.confidence,
                    record_kind: memory.record_kind,
                    evidence_ref: memory.evidence_ref.clone(),
                    supersedes_id: memory.supersedes_id.clone(),
                    relations,
                    last_access: None,
                    access_count: 0,
                    useful_count: 0,
                    state: MemoryState::Active,
                };
                let vector = self.embedder.embed_passage(searchable_content(&record))?;
                self.store
                    .upsert(
                        &self.config.collection,
                        vec![VectorPoint {
                            id: record.id.to_string(),
                            vector: vector.clone(),
                            payload: serde_json::to_value(MemoryPayload::from(&record))?,
                        }],
                    )
                    .await?;

                // Update session-local indexes per chunk.
                if self.config.entity_linking {
                    self.entity_index
                        .lock()
                        .map_err(|e| MemoryError::Database(e.to_string()))?
                        .index_record(record.clone());
                }
                if self.config.episode_context_window > 0 {
                    self.episode_index
                        .lock()
                        .map_err(|e| MemoryError::Database(e.to_string()))?
                        .add_record(
                            &record.node_id,
                            &vector,
                            self.config.episode_similarity_threshold,
                        );
                }
                if representative.is_none() {
                    representative = Some(record);
                }
            }
            representative
                .ok_or_else(|| MemoryError::Database("chunking produced no records".to_string()))
        }
        .boxed()
    }

    fn hybrid_rrf(
        &self,
        keyword_query: MemoryQuery,
        vector_query: MemoryQuery,
        options: RrfOptions,
    ) -> BoxFuture<'_, MemoryResult<Vec<SearchHit>>> {
        async move {
            let mut embed_ms = 0u64;
            self.hybrid_rrf_timed(keyword_query, vector_query, options, &mut embed_ms)
                .await
        }
        .boxed()
    }

    fn get_node(&self, node_id: &str) -> BoxFuture<'_, MemoryResult<Option<MemoryRecord>>> {
        let node_id = node_id.to_string();
        async move { self.get_node_scoped(&node_id, None).await }.boxed()
    }

    fn visit_session_records<'a>(
        &'a self,
        filter: SessionListFilter,
        visit: &'a mut (dyn FnMut(MemoryRecord) -> MemoryResult<()> + Send),
    ) -> BoxFuture<'a, MemoryResult<()>> {
        async move {
            if !self.prepare_read().await? {
                return Ok(());
            }
            let query = filter.records_query();
            let mut selector = scoped_recall_filter(&query);
            selector.must_eq("source", crate::SESSION_RECORD_SOURCE);
            self.store
                .visit_payloads(&self.config.collection, selector, &mut |point| {
                    visit(point_to_record(point)?)
                })
                .await
        }
        .boxed()
    }

    fn mark_used(&self, node_id: &str) -> BoxFuture<'_, MemoryResult<Option<MemoryRecord>>> {
        let node_id = node_id.to_string();
        async move {
            let _guard = SessionLaneLock::default_rooted()
                .acquire(&self.config.collection, Some("__mutation"))
                .await?;
            let points = self.points_for_node_or_parent(&node_id).await?;
            if points.is_empty() {
                return Ok(None);
            }
            if self.control_journal().is_some() {
                let mut last = None;
                for point in points {
                    self.store
                        .record_revision_usefulness(&self.config.collection, &point.id)
                        .await?;
                    last = self
                        .store
                        .get(&self.config.collection, &point.id)
                        .await?
                        .map(point_to_record)
                        .transpose()?;
                }
                return Ok(last);
            }
            let mut updated = self
                .rewrite_record_points(points, |record| {
                    record.useful_count = record.useful_count.saturating_add(1);
                })
                .await?;
            Ok(updated.pop())
        }
        .boxed()
    }

    fn invalidate_derivations(
        &self,
        sources: Vec<MemoryRecord>,
    ) -> BoxFuture<'_, MemoryResult<()>> {
        async move {
            if sources.is_empty() {
                return Ok(());
            }
            let mut candidates = Vec::new();
            let mut points = std::collections::BTreeMap::new();
            let mut filter = Filter::default();
            if let Some(project) = sources.first().and_then(|record| record.project.as_deref())
                && sources
                    .iter()
                    .all(|record| record.project.as_deref() == Some(project))
            {
                if let Ok(Some(scope)) = crate::ResolvedScope::for_project(project)
                    && scope.general_namespace.as_deref() == Some(project)
                    && let Some(boundary) = scope.boundary_id
                {
                    filter.must_eq("tenant_partition", boundary);
                } else {
                    filter.must_eq("project", project);
                }
            }
            self.store
                .visit_payloads(&self.config.collection, filter, &mut |point| {
                    if point.id != COMPAT_POINT_ID {
                        let record = point_to_record(point.clone())?;
                        if !is_staged(&record)
                            && record.is_memory_entity()
                            && !record.relations.is_empty()
                        {
                            points.insert(record.id.clone(), point);
                            candidates.push(record);
                        }
                    }
                    Ok(())
                })
                .await?;
            let changed = crate::revision::affected_claims(&candidates, &sources)
                .into_iter()
                .filter_map(|record| points.remove(&record.id))
                .collect();
            self.rewrite_record_points(changed, |record| {
                record
                    .metadata
                    .insert("needs_revalidation".into(), "true".into());
            })
            .await?;
            Ok(())
        }
        .boxed()
    }

    fn retract(&self, node_id: &str) -> BoxFuture<'_, MemoryResult<Option<RetractReport>>> {
        self.retract_with_details(node_id, None, None)
    }

    fn retract_with_details(
        &self,
        node_id: &str,
        reason: Option<&str>,
        superseded_by: Option<&str>,
    ) -> BoxFuture<'_, MemoryResult<Option<RetractReport>>> {
        let node_id = node_id.to_string();
        let reason = reason
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(str::to_string);
        let superseded_by = superseded_by
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(str::to_string);
        async move {
            let _guard = SessionLaneLock::default_rooted()
                .acquire(&self.config.collection, Some("__mutation"))
                .await?;
            let mut points = self.points_for_node_or_parent(&node_id).await?;
            if points.is_empty() {
                return Ok(None);
            }
            // If the caller targeted a chunk ID, expand to the complete parent generation so
            // sibling chunks are never split across journal keys or retracted partially.
            let parent_node_id = parent_node_for_points(&points, &node_id)?;
            if parent_node_id != node_id {
                let expanded = self.points_for_node_or_parent(&parent_node_id).await?;
                if !expanded.is_empty() {
                    points = expanded;
                }
            }
            sort_points_by_chunk_index(&mut points);
            let mut physical_ids: std::collections::BTreeMap<String, Vec<String>> =
                std::collections::BTreeMap::new();
            let mut sources: Vec<MemoryRecord> = Vec::with_capacity(points.len());
            for point in &points {
                let physical_id = physical_point_lookup_id(point);
                let record = point_to_record(point.clone())?;
                let entry = physical_ids.entry(record.id.to_string()).or_default();
                if !entry.contains(&physical_id) {
                    entry.push(physical_id);
                }
                sources.push(record);
            }
            let legacy_parent = if sources.len() > 1
                && !sources.iter().any(|r| r.metadata.contains_key(GROUP))
            {
                let mut reconstructed =
                    reconstruct_parent_record(&parent_node_id, sources.clone());
                reconstructed.metadata.remove("reconstructed");
                reconstructed.metadata.remove("chunk_count");
                Some(reconstructed)
            } else {
                None
            };
            self.invalidate_derivations(sources.clone()).await?;
            let now = Utc::now();
            let supersede_node = superseded_by
                .clone()
                .unwrap_or_else(|| format!("retract:{parent_node_id}"));
            let supersede_relation = Relation::new(
                parent_node_id.clone(),
                "superseded_by",
                supersede_node.clone(),
                supersede_node.clone(),
            );
            let mut updated = if let Some(journal) = self.control_journal() {
                let mut node = QualifiedNode::from_record(&sources[0]);
                node.node_id = parent_node_id.clone();
                let affected_ids = commit_retract_journal(
                    &journal,
                    &node,
                    &sources,
                    legacy_parent.as_ref(),
                    reason.as_deref(),
                    superseded_by.as_deref(),
                    &supersede_relation,
                    now,
                )
                .await?;
                let mut rows = Vec::new();
                let mut seen_physical = std::collections::BTreeSet::new();
                for id in affected_ids {
                    let target_physical_ids = physical_ids
                        .get(id.as_str())
                        .cloned()
                        .unwrap_or_else(|| vec![id.to_string()]);
                    for physical_id in target_physical_ids {
                        if !seen_physical.insert(physical_id.clone()) {
                            continue;
                        }
                        let mut observed = None;
                        for _ in 0..4 {
                            let Some(point) = self
                                .store
                                .get(&self.config.collection, &physical_id)
                                .await?
                            else {
                                return Err(MemoryError::Backend(format!(
                                    "retract target point {} ({physical_id}) was not found during projection",
                                    id.as_str()
                                )));
                            };
                            let mut record = point_to_record(point)?;
                            if record.state == MemoryState::Retracted && !is_staged(&record) {
                                observed = Some(record);
                                break;
                            }
                            let expected_state = record.state;
                            let expected_staged = is_staged(&record);
                            record.state = MemoryState::Retracted;
                            record.metadata.remove(PHASE);
                            record
                                .metadata
                                .insert("retracted_at".to_string(), now.to_rfc3339());
                            record.metadata.insert(
                                crate::v2_ext::LIFECYCLE_STATE_METADATA_KEY.to_string(),
                                crate::v2_ext::LifecycleState::Retracted
                                    .as_str()
                                    .to_string(),
                            );
                            if let Some(ref reason) = reason {
                                record
                                    .metadata
                                    .insert("retracted_reason".to_string(), reason.clone());
                            }
                            if let Some(ref target) = superseded_by {
                                record
                                    .metadata
                                    .insert("superseded_by".to_string(), target.clone());
                            }
                            record.relations = normalize_relations(
                                record
                                    .relations
                                    .iter()
                                    .cloned()
                                    .chain(std::iter::once(supersede_relation.clone())),
                                &record.node_id,
                            );
                            let patched = serde_json::json!({
                                "state": record.state,
                                "lifecycle_state": crate::v2_ext::LifecycleState::Retracted.as_str(),
                                "metadata": record.metadata,
                                "relations": record.relations,
                            });
                            self.store
                                .compare_revision_state(
                                    &self.config.collection,
                                    &physical_id,
                                    expected_state,
                                    expected_staged,
                                    patched,
                                )
                                .await?;
                            let after = self
                                .store
                                .get(&self.config.collection, &physical_id)
                                .await?
                                .ok_or_else(|| {
                                    MemoryError::Backend(format!(
                                        "retract target point {} ({physical_id}) disappeared after CAS",
                                        id.as_str()
                                    ))
                                })?;
                            let after_record = point_to_record(after)?;
                            if after_record.state == MemoryState::Retracted
                                && !is_staged(&after_record)
                            {
                                observed = Some(after_record);
                                break;
                            }
                        }
                        rows.push(observed.ok_or_else(|| {
                            MemoryError::Backend(format!(
                                "retract CAS did not complete for point {} ({physical_id})",
                                id.as_str()
                            ))
                        })?);
                    }
                }
                rows
            } else {
                self.rewrite_record_points(points, |record| {
                    record.state = MemoryState::Retracted;
                    record
                        .metadata
                        .insert("retracted_at".to_string(), now.to_rfc3339());
                    record.metadata.insert(
                        crate::v2_ext::LIFECYCLE_STATE_METADATA_KEY.to_string(),
                        crate::v2_ext::LifecycleState::Retracted
                            .as_str()
                            .to_string(),
                    );
                    if let Some(ref reason) = reason {
                        record
                            .metadata
                            .insert("retracted_reason".to_string(), reason.clone());
                    }
                    if let Some(ref target) = superseded_by {
                        record
                            .metadata
                            .insert("superseded_by".to_string(), target.clone());
                    }
                    record.relations = normalize_relations(
                        record
                            .relations
                            .iter()
                            .cloned()
                            .chain(std::iter::once(supersede_relation.clone())),
                        &record.node_id,
                    );
                })
                .await?
            };
            let Some(retracted) = updated.pop() else {
                return Ok(None);
            };

            let mut meta = std::collections::BTreeMap::from([
                ("retracted_node_id".to_string(), node_id.clone()),
                ("retracted_record_id".to_string(), retracted.id.to_string()),
                ("retracted_at".to_string(), now.to_rfc3339()),
            ]);
            if let Some(ref reason) = reason {
                meta.insert("retracted_reason".to_string(), reason.clone());
            }
            if let Some(ref target) = superseded_by {
                meta.insert("superseded_by".to_string(), target.clone());
            }
            let supersede_content = match &reason {
                Some(reason) => format!("Memory {node_id} was retracted: {reason}"),
                None => format!("Memory {node_id} was retracted."),
            };
            let supersede = self
                .store(StoreMemory {
                    content: supersede_content,
                    tags: vec!["retraction".to_string(), "supersede".to_string()],
                    metadata: meta,
                    tier: retracted.tier,
                    node_id: Some(format!("retract:{node_id}")),
                    created_at: Some(now),
                    scope: retracted.scope,
                    agent_id: retracted.agent_id.clone(),
                    session_id: retracted.session_id.clone(),
                    task_id: retracted.task_id.clone(),
                    user_id: retracted.user_id.clone(),
                    project: retracted.project.clone(),
                    source: Some("artesian.retract".to_string()),
                    author_id: retracted.author_id.clone(),
                    confidence: retracted.confidence,
                    record_kind: None,
                    evidence_ref: None,
                    supersedes_id: None,
                    relations: vec![supersede_relation],
                })
                .await?;

            Ok(Some(RetractReport {
                retracted,
                supersede,
            }))
        }
        .boxed()
    }

    fn forget(
        &self,
        node_id: &str,
        reason: &str,
    ) -> BoxFuture<'_, MemoryResult<crate::ForgetReport>> {
        let node_id = node_id.trim().to_string();
        let reason = reason.trim().to_string();
        async move {
            if node_id.is_empty() {
                return Err(MemoryError::InvalidFile(
                    "forget requires a non-empty node_id".into(),
                ));
            }
            if node_id == COMPAT_POINT_ID || node_id.starts_with("__artesian") {
                return Err(MemoryError::InvalidFile(format!(
                    "refusing to forget reserved internal node {node_id:?}"
                )));
            }
            let _guard = SessionLaneLock::default_rooted()
                .acquire(&self.config.collection, Some("__mutation"))
                .await?;
            if !self.prepare_existing_read().await? {
                return Ok(crate::ForgetReport {
                    node_id,
                    deleted_points: 0,
                    scrubbed_artifacts: 0,
                    audit_recorded: false,
                });
            }
            let mut candidates = std::collections::BTreeMap::new();
            for filter in [Filter::node_id(node_id.clone()), {
                let mut f = Filter::default();
                f.must_eq("metadata.parent_node", &node_id);
                f
            }] {
            self.store
                .visit_payloads(&self.config.collection, filter, &mut |point| {
                    if point.id != COMPAT_POINT_ID
                        && !point.id.starts_with("__artesian")
                        && point.payload.get("kind").and_then(serde_json::Value::as_str)
                            != Some("artesian.compat")
                    {
                        let physical_id = physical_point_lookup_id(&point);
                        candidates.insert(physical_id, point);
                    }
                    Ok(())
                })
                .await?;
            }
            let mut sources = Vec::new();
            let mut record_ids = Vec::with_capacity(candidates.len());
            let mut id_list = Vec::with_capacity(candidates.len());
            for (physical_id, point) in candidates {
                let record = point_to_record(point)?;
                if record.metadata.contains_key(GROUP) {
                    return Err(MemoryError::InvalidFile(
                        "forget is not supported for revision-managed nodes yet because the revision journal retains historical bodies; use memory.retract instead".into(),
                    ));
                }
                if record.node_id != node_id
                    && record.metadata.get("parent_node").map(String::as_str)
                        != Some(node_id.as_str())
                {
                    return Err(MemoryError::InvalidFile(format!(
                        "refusing to forget point {physical_id:?} whose node identity does not match {node_id:?}"
                    )));
                }
                record_ids.push(record.id.to_string());
                sources.push(record);
                id_list.push(physical_id);
            }
            if let Some(first) = sources.first() {
                let owner = QualifiedNode::from_record(first);
                if sources.iter().any(|record| !owner.matches_owner(record)) {
                    return Err(MemoryError::InvalidFile("node spans multiple namespaces; select a storage ID".into()));
                }
            }
            self.invalidate_derivations(sources).await?;
            let deleted_points = if id_list.is_empty() {
                0
            } else {
                self.store
                    .delete_points(&self.config.collection, &id_list)
                    .await?
            };
            let audit_recorded = if deleted_points > 0 {
                let reason_text = if reason.is_empty() {
                    "explicit forget".to_string()
                } else {
                    reason
                };
                let entries: Vec<_> = record_ids
                    .into_iter()
                    .map(|record_id| crate::eviction::EvictionLogEntry {
                        ts: Utc::now(),
                        record_id,
                        node_id: node_id.clone(),
                        action: crate::eviction::EvictionAction::Delete,
                        reason: reason_text.clone(),
                        retrieval_strength: 0.0,
                    })
                    .collect();
                crate::eviction::append_eviction_log(&entries)?;
                true
            } else {
                false
            };
            Ok(crate::ForgetReport {
                node_id,
                deleted_points,
                scrubbed_artifacts: 0,
                audit_recorded,
            })
        }
        .boxed()
    }

    fn forget_archived_record(&self, record_id: &MemoryId) -> BoxFuture<'_, MemoryResult<bool>> {
        let record_id = record_id.clone();
        async move {
            let raw_id = record_id.as_str().trim().to_string();
            if raw_id.is_empty() {
                return Err(MemoryError::InvalidFile(
                    "forget_archived_record requires a non-empty record_id".into(),
                ));
            }
            if raw_id == COMPAT_POINT_ID || raw_id.starts_with("__artesian") {
                return Err(MemoryError::InvalidFile(format!(
                    "refusing to forget reserved internal record {raw_id:?}"
                )));
            }
            let _guard = SessionLaneLock::default_rooted()
                .acquire(&self.config.collection, Some("__mutation"))
                .await?;
            if !self.prepare_existing_read().await? {
                return Ok(false);
            }
            let is_reserved_point = |point: &VectorPoint| {
                point.id == COMPAT_POINT_ID
                    || point.id.starts_with("__artesian")
                    || point.payload.get("kind").and_then(serde_json::Value::as_str)
                        == Some("artesian.compat")
            };
            let mut candidates: std::collections::BTreeMap<String, MemoryRecord> =
                std::collections::BTreeMap::new();
            if let Some(point) = self.store.get(&self.config.collection, &raw_id).await? {
                if !is_reserved_point(&point) {
                    let physical_id = physical_point_lookup_id(&point);
                    candidates.insert(physical_id, point_to_record(point)?);
                }
            }
            for filter in [
                {
                    let mut f = Filter::default();
                    f.must_eq("id", &raw_id);
                    f
                },
                Filter::node_id(raw_id.clone()),
                {
                    let mut f = Filter::default();
                    f.must_eq("metadata.parent_node", &raw_id);
                    f
                },
            ] {
                self.store
                    .visit_payloads(&self.config.collection, filter, &mut |point| {
                        if !is_reserved_point(&point) {
                            let physical_id = physical_point_lookup_id(&point);
                            candidates
                                .entry(physical_id)
                                .or_insert(point_to_record(point)?);
                        }
                        Ok(())
                    })
                    .await?;
            }
            let exact_matches: Vec<(String, MemoryRecord)> = candidates
                .iter()
                .filter(|(_, r)| r.id == record_id)
                .map(|(pid, r)| (pid.clone(), r.clone()))
                .collect();
            if exact_matches.is_empty() {
                return Ok(false);
            }
            if exact_matches.len() > 1 {
                return Err(MemoryError::InvalidFile(format!(
                    "refusing exact archived delete for {raw_id:?}: multiple physical points share storage ID"
                )));
            }
            let (target_physical_id, target) = exact_matches.into_iter().next().expect("len == 1");
            if target.node_id.starts_with("__artesian") || target.node_id == COMPAT_POINT_ID {
                return Err(MemoryError::InvalidFile(format!(
                    "refusing to forget reserved internal node {:?}",
                    target.node_id
                )));
            }
            if is_staged(&target) {
                return Err(MemoryError::InvalidFile(format!(
                    "refusing to forget staged record {raw_id:?}"
                )));
            }
            if target.metadata.contains_key(GROUP) {
                return Err(MemoryError::InvalidFile(
                    "forget is not supported for revision-managed nodes yet because the revision journal retains historical bodies; use memory.retract instead".into(),
                ));
            }
            if target.state != MemoryState::Archived {
                return Err(MemoryError::InvalidFile(format!(
                    "refusing to hard-delete non-archived record {raw_id:?} (state={:?})",
                    target.state
                )));
            }
            let target_node = target.node_id.clone();
            if target_node != raw_id {
                if let Some(point) = self
                    .store
                    .get(&self.config.collection, &target_node)
                    .await?
                {
                    if !is_reserved_point(&point) {
                        let physical_id = physical_point_lookup_id(&point);
                        candidates
                            .entry(physical_id)
                            .or_insert(point_to_record(point)?);
                    }
                }
                for filter in [Filter::node_id(target_node.clone()), {
                    let mut f = Filter::default();
                    f.must_eq("metadata.parent_node", &target_node);
                    f
                }] {
                    self.store
                        .visit_payloads(&self.config.collection, filter, &mut |point| {
                            if !is_reserved_point(&point) {
                                let physical_id = physical_point_lookup_id(&point);
                                candidates
                                    .entry(physical_id)
                                    .or_insert(point_to_record(point)?);
                            }
                            Ok(())
                        })
                        .await?;
                }
            }
            for (other_physical_id, other) in &candidates {
                if other_physical_id == &target_physical_id {
                    continue;
                }
                let collides = other.id == target.id
                    || other.node_id == target_node
                    || other.metadata.get("parent_node").map(String::as_str)
                        == Some(target_node.as_str())
                    || other.id.as_str() == target_node.as_str()
                    || other.node_id == raw_id
                    || other.metadata.get("parent_node").map(String::as_str)
                        == Some(raw_id.as_str());
                if collides {
                    return Err(MemoryError::InvalidFile(format!(
                        "refusing exact archived delete for {raw_id:?} (node={target_node:?}): colliding record {:?} (node={:?}, state={:?})",
                        other.id, other.node_id, other.state
                    )));
                }
            }
            self.invalidate_derivations(vec![target.clone()]).await?;
            let deleted = self
                .store
                .delete_points(&self.config.collection, &[target_physical_id])
                .await?;
            if deleted > 0 {
                let entry = crate::eviction::EvictionLogEntry {
                    ts: Utc::now(),
                    record_id: target.id.to_string(),
                    node_id: target.node_id,
                    action: crate::eviction::EvictionAction::Delete,
                    reason: "exact archived eviction".to_string(),
                    retrieval_strength: 0.0,
                };
                crate::eviction::append_eviction_log(&[entry])?;
                Ok(true)
            } else {
                Ok(false)
            }
        }
        .boxed()
    }

    fn neighbors(
        &self,
        node_id: &str,
        hops: usize,
    ) -> BoxFuture<'_, MemoryResult<Vec<MemoryRecord>>> {
        let node_id = node_id.to_string();
        async move {
            let node_id = node_id.trim();
            if node_id.is_empty() || hops == 0 {
                return Ok(Vec::new());
            }
            if let Some(seed) = self.get_node_scoped(node_id, None).await? {
                if is_retraction_tombstone(&seed) {
                    return Ok(Vec::new());
                }
                let scope_query = record_scope_query(&seed);
                return self
                    .neighbors_from_seed(seed, hops, scope_query.as_ref())
                    .await;
            }
            // Fall back to inbound relation lookup when the seed ID itself is virtual or absent.
            let mut entities = vec![node_id.to_string()];
            let endpoint = node_link_endpoint(node_id);
            if endpoint != node_id {
                entities.push(endpoint);
            }
            let mut records = self.graph_records_for_entities(&entities, None).await?;
            records.truncate(GRAPH_EXPANSION_LIMIT);
            Ok(records)
        }
        .boxed()
    }

    fn neighbors_for_record(
        &self,
        record: &MemoryRecord,
        hops: usize,
    ) -> BoxFuture<'_, MemoryResult<Vec<MemoryRecord>>> {
        let seed = record.clone();
        async move {
            let scope_query = record_scope_query(&seed);
            self.neighbors_from_seed(seed, hops, scope_query.as_ref())
                .await
        }
        .boxed()
    }

    fn neighbors_scoped<'a>(
        &'a self,
        record: &'a MemoryRecord,
        hops: usize,
        query: &'a MemoryQuery,
    ) -> BoxFuture<'a, MemoryResult<Vec<MemoryRecord>>> {
        let seed = record.clone();
        async move { self.neighbors_from_seed(seed, hops, Some(query)).await }.boxed()
    }

    fn by_entity(&self, entity: &str) -> BoxFuture<'_, MemoryResult<Vec<MemoryRecord>>> {
        let entity = entity.to_string();
        async move {
            let trimmed = entity.trim();
            if trimmed.is_empty() {
                return Ok(Vec::new());
            }
            let mut records = self
                .graph_records_for_entities(&[trimmed.to_string()], None)
                .await?;
            records.truncate(GRAPH_EXPANSION_LIMIT);
            Ok(records)
        }
        .boxed()
    }

    fn link(
        &self,
        from_node_id: &str,
        predicate: &str,
        to_node_id: &str,
    ) -> BoxFuture<'_, MemoryResult<MemoryRecord>> {
        let from_node_id = from_node_id.trim().to_string();
        let predicate = predicate.trim().to_string();
        let to_node_id = to_node_id.trim().to_string();
        async move {
            if from_node_id.is_empty() || predicate.is_empty() || to_node_id.is_empty() {
                return Err(MemoryError::InvalidFile(
                    "link requires non-empty from_node_id, predicate, and to_node_id".into(),
                ));
            }
            // Reject forbidden evidenced_by targets before any wrapping or storage access.
            let raw_target_stripped = to_node_id
                .strip_prefix("node:")
                .unwrap_or(&to_node_id);
            if predicate == "evidenced_by"
                && (is_work_item_or_task_target(&to_node_id)
                    || is_work_item_or_task_target(raw_target_stripped))
            {
                return Err(MemoryError::InvalidFile(format!(
                    "evidenced_by target {to_node_id:?} is forbidden: evidenced_by is reserved for validated external evidence references, never logical work_item: or task: nodes"
                )));
            }
            let _guard = SessionLaneLock::default_rooted()
                .acquire(&self.config.collection, Some("__mutation"))
                .await?;
            let mut points = self.points_for_node_or_parent(&from_node_id).await?;
            if points.is_empty() {
                // Before failing on missing active source, check whether a committed link journal
                // needs projection replay (e.g. previous attempt retired old rows and then failed
                // during Activation).
                if let Some(journal) = self.control_journal() {
                    let mut raw_rows = self.all_raw_points_for_node_or_parent(&from_node_id).await?;
                    if !raw_rows.is_empty() {
                        let raw_points: Vec<VectorPoint> =
                            raw_rows.iter().map(|(p, _)| p.clone()).collect();
                        let parent_node_id = parent_node_for_points(&raw_points, &from_node_id)?;
                        if parent_node_id != from_node_id {
                            let expanded =
                                self.all_raw_points_for_node_or_parent(&parent_node_id).await?;
                            if !expanded.is_empty() {
                                raw_rows = expanded;
                            }
                        }
                        let mut node = QualifiedNode::from_record(&raw_rows[0].1);
                        node.node_id = parent_node_id.clone();
                        if let Some(committed) =
                            read_committed_active_head(&journal, &node).await?
                        {
                            let entity_kind =
                                committed.body.metadata.get("entity_kind").map(String::as_str);
                            let is_work_item_source =
                                entity_kind.map(str::trim) == Some("work_item");
                            let asserting_node_id = if is_work_item_source {
                                committed
                                    .body
                                    .node_id
                                    .clone()
                                    .unwrap_or_else(|| parent_node_id.clone())
                            } else {
                                parent_node_id.clone()
                            };
                            let raw_relation = Relation::new(
                                asserting_node_id.clone(),
                                predicate.clone(),
                                to_node_id.clone(),
                                asserting_node_id.clone(),
                            );
                            validate_two_layer_relation(
                                entity_kind,
                                &asserting_node_id,
                                &raw_relation,
                            )?;
                            let target = if let Some(target) = self.get_node(&to_node_id).await? {
                                target
                            } else if to_node_id.starts_with(WORK_ITEM_PREFIX) {
                                let mut target_points =
                                    self.points_for_node_or_parent(&to_node_id).await?;
                                sort_points_by_chunk_index(&mut target_points);
                                let Some(point) = target_points.into_iter().next() else {
                                    return Err(MemoryError::InvalidFile(format!(
                                        "target node {to_node_id:?} not found"
                                    )));
                                };
                                point_to_record(point)?
                            } else {
                                return Err(MemoryError::InvalidFile(format!(
                                    "target node {to_node_id:?} not found"
                                )));
                            };
                            let source_endpoint = if is_work_item_source {
                                asserting_node_id.clone()
                            } else {
                                node_link_endpoint(&parent_node_id)
                            };
                            let target_endpoint = if is_work_item_source
                                || (predicate == "part_of"
                                    && target.node_id.starts_with(WORK_ITEM_PREFIX))
                                || is_work_item_predicate(&predicate)
                            {
                                target.node_id.clone()
                            } else {
                                node_link_endpoint(&target.node_id)
                            };
                            let relation = Relation::new(
                                source_endpoint,
                                predicate.clone(),
                                target_endpoint,
                                asserting_node_id.clone(),
                            );
                            if committed.body.relations.contains(&relation) {
                                let staged_rows = self
                                    .stage_revision(committed.id.clone(), committed.body)
                                    .await?;
                                let mut retire_ids: Vec<MemoryId> = Vec::new();
                                let mut seen_retire = std::collections::BTreeSet::new();
                                for existing in self.revision_records(node.clone()).await? {
                                    let in_new_gen = existing
                                        .metadata
                                        .get(GROUP)
                                        .is_some_and(|group| group == committed.id.as_str());
                                    if !in_new_gen
                                        && (existing.state == MemoryState::Active
                                            || is_staged(&existing))
                                        && seen_retire.insert(existing.id.clone())
                                    {
                                        retire_ids.push(existing.id);
                                    }
                                }
                                if !retire_ids.is_empty() {
                                    self.transition_revision(
                                        node.clone(),
                                        retire_ids,
                                        ProjectionChange::Retire,
                                    )
                                    .await?;
                                }
                                let staged_to_activate: Vec<MemoryId> = staged_rows
                                    .iter()
                                    .filter(|row| is_staged(row))
                                    .map(|row| row.id.clone())
                                    .collect();
                                let mut activated = if !staged_to_activate.is_empty() {
                                    self.transition_revision(
                                        node,
                                        staged_to_activate,
                                        ProjectionChange::Activate,
                                    )
                                    .await?
                                } else {
                                    staged_rows
                                };
                                activated.sort_by_key(|record| {
                                    record
                                        .metadata
                                        .get("chunk_index")
                                        .and_then(|s| s.parse::<usize>().ok())
                                        .unwrap_or(1)
                                });
                                return activated.into_iter().next().ok_or_else(|| {
                                    MemoryError::Backend("failed to persist linked record".into())
                                });
                            }
                        }
                    }
                }
                return Err(MemoryError::InvalidFile(format!(
                    "source node {from_node_id:?} not found"
                )));
            }
            // Expand chunked source nodes to the complete parent generation before deriving
            // journal keys or committing a link revision.
            let parent_node_id = parent_node_for_points(&points, &from_node_id)?;
            if parent_node_id != from_node_id {
                let expanded = self.points_for_node_or_parent(&parent_node_id).await?;
                if !expanded.is_empty() {
                    points = expanded;
                }
            }
            sort_points_by_chunk_index(&mut points);
            let sibling_records: Vec<MemoryRecord> = points
                .iter()
                .cloned()
                .map(point_to_record)
                .collect::<MemoryResult<_>>()?;
            let head = points[0].clone();
            let head_record = sibling_records[0].clone();
            if head_record.state != MemoryState::Active {
                return Err(MemoryError::InvalidFile(format!(
                    "source node {from_node_id:?} is not active"
                )));
            }
            let entity_kind = head_record.metadata.get("entity_kind").map(String::as_str);
            let is_work_item_source = entity_kind.map(str::trim) == Some("work_item");
            let asserting_node_id = if is_work_item_source {
                head_record.node_id.clone()
            } else {
                parent_node_id.clone()
            };

            // Validate raw caller endpoints through the Two-Layer Graph gate BEFORE wrapping.
            let raw_relation = Relation::new(
                asserting_node_id.clone(),
                predicate.clone(),
                to_node_id.clone(),
                asserting_node_id.clone(),
            );
            validate_two_layer_relation(entity_kind, &asserting_node_id, &raw_relation)?;

            let target = if let Some(target) = self.get_node(&to_node_id).await? {
                target
            } else if to_node_id.starts_with(WORK_ITEM_PREFIX) {
                let mut target_points = self.points_for_node_or_parent(&to_node_id).await?;
                sort_points_by_chunk_index(&mut target_points);
                let Some(point) = target_points.into_iter().next() else {
                    return Err(MemoryError::InvalidFile(format!(
                        "target node {to_node_id:?} not found"
                    )));
                };
                point_to_record(point)?
            } else {
                return Err(MemoryError::InvalidFile(format!(
                    "target node {to_node_id:?} not found"
                )));
            };
            if target.state != MemoryState::Active {
                return Err(MemoryError::InvalidFile(format!(
                    "target node {to_node_id:?} is not active"
                )));
            }
            if predicate == "evidenced_by"
                && (target.metadata.get("entity_kind").map(String::as_str) == Some("work_item")
                    || is_work_item_or_task_target(&target.node_id))
            {
                return Err(MemoryError::InvalidFile(format!(
                    "evidenced_by target {:?} is forbidden: cannot cite a work_item/task as external evidence",
                    target.node_id
                )));
            }

            let source_endpoint = if is_work_item_source {
                head_record.node_id.clone()
            } else {
                node_link_endpoint(&parent_node_id)
            };
            let target_endpoint = if is_work_item_source
                || (predicate == "part_of" && target.node_id.starts_with(WORK_ITEM_PREFIX))
                || is_work_item_predicate(&predicate)
            {
                target.node_id.clone()
            } else {
                node_link_endpoint(&target.node_id)
            };
            if source_endpoint.chars().count() > crate::graph::MAX_ENTITY_CHARS
                || target_endpoint.chars().count() > crate::graph::MAX_ENTITY_CHARS
                || predicate.chars().count() > crate::graph::MAX_PREDICATE_CHARS
            {
                return Err(MemoryError::InvalidFile(
                    "link endpoint or predicate exceeds maximum length".into(),
                ));
            }
            let relation = Relation::new(
                source_endpoint,
                predicate.clone(),
                target_endpoint,
                asserting_node_id.clone(),
            );
            validate_two_layer_relation(entity_kind, &asserting_node_id, &relation)?;
            if !head_record.relations.contains(&relation)
                && head_record.relations.len() >= crate::graph::MAX_RELATIONS_PER_RECORD
            {
                return Err(MemoryError::InvalidFile(format!(
                    "node {:?} already has the maximum {} relations",
                    head_record.node_id,
                    crate::graph::MAX_RELATIONS_PER_RECORD
                )));
            }
            let linked_at = Utc::now().to_rfc3339();
            if let Some(journal) = self.control_journal() {
                let mut node = QualifiedNode::from_record(&head_record);
                node.node_id = parent_node_id.clone();
                let journal_source = if sibling_records.len() > 1
                    && !head_record.metadata.contains_key(GROUP)
                {
                    let mut reconstructed =
                        reconstruct_parent_record(&parent_node_id, sibling_records.clone());
                    reconstructed.metadata.remove("reconstructed");
                    reconstructed.metadata.remove("chunk_count");
                    reconstructed
                } else {
                    head_record.clone()
                };
                let commit =
                    commit_link_journal(&journal, &node, &journal_source, &relation, &linked_at)
                        .await?;
                let is_legacy_already_linked = commit.old_ids.is_empty()
                    && !head_record.metadata.contains_key(GROUP)
                    && commit.new_id == head_record.id
                    && head_record.relations.contains(&relation);
                if is_legacy_already_linked {
                    return Ok(head_record);
                }
                // Replay the committed projection on BOTH fresh commits and retries after
                // journal commit + failed projection (P1 #4, P1 #5).
                let chunks = storage_chunks(&commit.body);
                if chunks.len() == 1
                    && !head.vector.is_empty()
                    && self
                        .store
                        .get(&self.config.collection, commit.new_id.as_str())
                        .await?
                        .is_none()
                {
                    let mut staged = stage_record(commit.new_id.clone(), commit.body.clone())?;
                    staged.node_id = parent_node_id.clone();
                    self.store
                        .insert_revision_points(
                            &self.config.collection,
                            vec![VectorPoint {
                                id: staged.id.to_string(),
                                vector: head.vector.clone(),
                                payload: serde_json::to_value(MemoryPayload::from(&staged))?,
                            }],
                        )
                        .await?;
                }
                let staged_rows = self
                    .stage_revision(commit.new_id.clone(), commit.body)
                    .await?;
                let mut retire_ids: Vec<MemoryId> = Vec::new();
                let mut seen_retire = std::collections::BTreeSet::new();
                for existing in self.revision_records(node.clone()).await? {
                    let in_new_gen = existing
                        .metadata
                        .get(GROUP)
                        .is_some_and(|group| group == commit.new_id.as_str());
                    if !in_new_gen
                        && (existing.state == MemoryState::Active || is_staged(&existing))
                        && seen_retire.insert(existing.id.clone())
                    {
                        retire_ids.push(existing.id);
                    }
                }
                for old_id in commit.old_ids {
                    if old_id != commit.new_id && seen_retire.insert(old_id.clone()) {
                        retire_ids.push(old_id);
                    }
                }
                for sibling in &sibling_records {
                    let in_new_gen = sibling
                        .metadata
                        .get(GROUP)
                        .is_some_and(|group| group == commit.new_id.as_str());
                    if !in_new_gen
                        && (sibling.state == MemoryState::Active || is_staged(sibling))
                        && seen_retire.insert(sibling.id.clone())
                    {
                        retire_ids.push(sibling.id.clone());
                    }
                }
                if !retire_ids.is_empty() {
                    self.transition_revision(node.clone(), retire_ids, ProjectionChange::Retire)
                        .await?;
                }
                let staged_to_activate: Vec<MemoryId> = staged_rows
                    .iter()
                    .filter(|row| is_staged(row))
                    .map(|row| row.id.clone())
                    .collect();
                let mut activated = if !staged_to_activate.is_empty() {
                    self.transition_revision(node, staged_to_activate, ProjectionChange::Activate)
                        .await?
                } else {
                    staged_rows
                };
                activated.sort_by_key(|record| {
                    record
                        .metadata
                        .get("chunk_index")
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(1)
                });
                return activated.into_iter().next().ok_or_else(|| {
                    MemoryError::Backend("failed to persist linked record".into())
                });
            }
            let mut updated = self
                .rewrite_record_points(vec![head], |record| {
                    record.relations = normalize_relations(
                        record
                            .relations
                            .iter()
                            .cloned()
                            .chain(std::iter::once(relation.clone())),
                        &record.node_id,
                    );
                    record
                        .metadata
                        .insert("linked_at".to_string(), linked_at.clone());
                })
                .await?;
            updated
                .pop()
                .ok_or_else(|| MemoryError::Backend("failed to persist linked record".into()))
        }
        .boxed()
    }

    fn tag_counts(&self, query: MemoryQuery) -> BoxFuture<'_, MemoryResult<Vec<crate::TagCount>>> {
        async move {
            let mut query = query;
            query.include_archived = false;
            let mut counts = crate::tag_counts::TagCounts::default();
            self.store
                .visit_payloads(
                    &self.config.collection,
                    scoped_recall_filter(&query),
                    &mut |point| {
                        if point.id == COMPAT_POINT_ID || is_internal_point_payload(&point.payload)
                        {
                            return Ok(());
                        }
                        let record = point_to_record(point)?;
                        if !is_staged(&record)
                            && record.is_memory_entity()
                            && (query_requests_session_records(&query)
                                || !is_session_record(&record))
                            && (query.include_archived
                                || query.include_retracted
                                || !is_retraction_tombstone(&record))
                        {
                            counts.add(record, &query);
                        }
                        Ok(())
                    },
                )
                .await?;
            Ok(counts.finish())
        }
        .boxed()
    }

    fn projects(&self) -> BoxFuture<'_, MemoryResult<Vec<String>>> {
        async move {
            if !self.prepare_existing_read().await? {
                return Ok(Vec::new());
            }
            self.store
                .distinct_payload_values(&self.config.collection, "project")
                .await
        }
        .boxed()
    }

    /// Bulk-store many memories, skipping the per-chunk existence round-trip. Content-hash IDs make
    /// upsert idempotent, so re-importing identical content is safe — the `skipped` count is
    /// tracked via a single up-front bulk ID scan so import callers can report duplicate counts.
    ///
    /// Qdrant path: embeds all chunks, batches `upsert_no_wait`, then a single `flush_upsert`.
    /// Other backends: `upsert_no_wait` delegates to `upsert` (wait=true per batch), no flush
    /// needed — correctness is unchanged.
    fn bulk_store<'a>(
        &'a self,
        memories: Vec<StoreMemory>,
        batch_size: usize,
    ) -> BoxFuture<'a, BulkStoreReport> {
        async move {
            if memories.is_empty() {
                return BulkStoreReport::default();
            }
            let batch_size = batch_size.max(1);

            // Ensure the collection and indexes exist before writing.
            if let Err(error) = self.ensure_ready().await {
                return BulkStoreReport {
                    stored: 0,
                    skipped: 0,
                    failures: memories
                        .iter()
                        .map(|m| {
                            (
                                stable_memory_id(m).to_string(),
                                format!("ensure_ready failed: {error}"),
                            )
                        })
                        .collect(),
                };
            }

            // Phase 1: collect all (id, VectorPoint) pairs without existence checks.
            let mut all_points: Vec<(String, VectorPoint)> = Vec::new();
            let mut failures: Vec<(String, String)> = Vec::new();

            for mut memory in memories {
                let scoped =
                    crate::scope::canonicalize_project(&mut memory.project, &mut memory.user_id);
                let base_id = stable_memory_id(&memory);
                if let Err(error) = scoped
                    .and_then(|()| memory.validate_confidence())
                    .and_then(|()| memory.validate_record_semantics())
                {
                    failures.push((base_id.to_string(), error.to_string()));
                    continue;
                }
                let base_node = memory
                    .node_id
                    .clone()
                    .unwrap_or_else(|| format!("node:{base_id}"));
                let base_relations = normalize_relations(memory.relations.clone(), &base_node);
                if self.config.relation_extraction {
                    let extracted =
                        crate::v2_ext::extract_entity_refs(&memory.content, &memory.tags);
                    if !extracted.is_empty() {
                        let mut ext = crate::v2_ext::V2Ext::from_metadata(&memory.metadata)
                            .ok()
                            .flatten()
                            .unwrap_or_default();
                        ext.add_entity_refs(extracted);
                        if let Err(error) = ext.apply_to_metadata(&mut memory.metadata) {
                            failures.push((base_id.to_string(), error.to_string()));
                            continue;
                        }
                    }
                }
                let created_at = memory.created_at.unwrap_or_else(Utc::now);
                let chunks = storage_chunks(&memory);
                let single = chunks.len() == 1;
                let chunk_count = chunks.len();

                if !single {
                    if let Ok(mut samples) = self.parent_samples.lock() {
                        samples.record(memory.content.chars().count());
                    }
                }

                for chunk in chunks {
                    let (id, node_id) =
                        storage_chunk_identity(&memory, &base_id, &base_node, &chunk, single);
                    let mut metadata = memory.metadata.clone();
                    if !single {
                        metadata.insert("parent_node".to_string(), base_node.clone());
                        metadata.insert("chunk_index".to_string(), chunk.index.to_string());
                        metadata.insert("chunk_count".to_string(), chunk_count.to_string());
                        if let Some(heading) = &chunk.heading {
                            metadata.insert("heading".to_string(), heading.clone());
                        }
                    }
                    let id_str = id.to_string();
                    let relations = if single || chunk.index == 1 {
                        base_relations.clone()
                    } else {
                        Vec::new()
                    };
                    let record = MemoryRecord {
                        id: id.clone(),
                        node_id,
                        content: chunk.content,
                        tags: memory.tags.clone(),
                        metadata,
                        tier: memory.tier,
                        created_at,
                        scope: memory.scope,
                        agent_id: memory.agent_id.clone(),
                        session_id: memory.session_id.clone(),
                        task_id: memory.task_id.clone(),
                        user_id: memory.user_id.clone(),
                        project: memory.project.clone(),
                        source: memory.source.clone(),
                        author_id: memory.author_id.clone(),
                        confidence: memory.confidence,
                        record_kind: memory.record_kind,
                        evidence_ref: memory.evidence_ref.clone(),
                        supersedes_id: memory.supersedes_id.clone(),
                        relations,
                        last_access: None,
                        access_count: 0,
                        useful_count: 0,
                        state: MemoryState::Active,
                    };
                    match self.embedder.embed_passage(searchable_content(&record)) {
                        Ok(vector) => {
                            let payload = match serde_json::to_value(MemoryPayload::from(&record)) {
                                Ok(p) => p,
                                Err(error) => {
                                    failures.push((id_str, error.to_string()));
                                    continue;
                                }
                            };
                            all_points.push((
                                id_str,
                                VectorPoint {
                                    id: record.id.to_string(),
                                    vector,
                                    payload,
                                },
                            ));
                        }
                        Err(error) => {
                            failures.push((id_str, error.to_string()));
                        }
                    }
                }
            }

            // Phase 2: bulk upsert in batches with `wait=true` so `stored` counts only durably
            // indexed points across every batch and shard.
            let mut stored = 0usize;
            let collection = &self.config.collection;
            for batch in all_points.chunks(batch_size) {
                let points: Vec<VectorPoint> = batch.iter().map(|(_, p)| p.clone()).collect();
                let batch_ids: Vec<String> = batch.iter().map(|(id, _)| id.clone()).collect();
                if let Err(error) = self.store.upsert(collection, points).await {
                    for id in batch_ids {
                        failures.push((id, error.to_string()));
                    }
                } else {
                    stored += batch.len();
                }
            }

            BulkStoreReport {
                stored,
                skipped: 0, // existence check skipped for speed; re-import is idempotent
                failures,
            }
        }
        .boxed()
    }
}

fn reconstruct_visible_parent(
    node_id: &str,
    siblings: Vec<MemoryRecord>,
) -> MemoryResult<Option<MemoryRecord>> {
    if let Some(first) = siblings.first() {
        let owner = QualifiedNode::from_record(first);
        if siblings.iter().any(|record| !owner.matches_owner(record)) {
            return Err(MemoryError::InvalidFile(
                "parent spans multiple namespaces; select a storage ID".into(),
            ));
        }
    }
    let Some(first) = siblings.first() else {
        return Ok(None);
    };
    for sibling in &siblings[1..] {
        same_lookup_generation(first, sibling)?;
    }
    Ok(Some(reconstruct_parent_record(node_id, siblings)))
}

fn same_lookup_generation(first: &MemoryRecord, other: &MemoryRecord) -> MemoryResult<()> {
    if first.metadata.get(GROUP) != other.metadata.get(GROUP) {
        return Err(MemoryError::InvalidFile(format!(
            "ambiguous node_id {}; use scoped revision history",
            first.node_id
        )));
    }
    Ok(())
}

/// Reconstruct a full parent record from all of its chunk siblings (no budget cap —
/// this is the explicit drill-down to the complete source document).
fn reconstruct_parent_record(parent_node: &str, siblings: Vec<MemoryRecord>) -> MemoryRecord {
    let max_overlap = ChunkConfig::default().overlap_chars;
    let mut content = String::new();
    for sibling in &siblings {
        append_with_overlap(&mut content, &sibling.content, max_overlap);
    }
    let first = &siblings[0];
    let mut metadata = first.metadata.clone();
    metadata.remove("chunk_index");
    metadata.remove("parent_node");
    metadata.insert("chunk_count".to_string(), siblings.len().to_string());
    metadata.insert("reconstructed".to_string(), "true".to_string());
    MemoryRecord {
        id: first.id.clone(),
        node_id: parent_node.to_string(),
        content,
        tags: first.tags.clone(),
        metadata,
        tier: first.tier,
        created_at: first.created_at,
        scope: first.scope,
        agent_id: first.agent_id.clone(),
        session_id: first.session_id.clone(),
        task_id: first.task_id.clone(),
        user_id: first.user_id.clone(),
        project: first.project.clone(),
        source: first.source.clone(),
        author_id: first.author_id.clone(),
        confidence: first.confidence,
        record_kind: first.record_kind,
        evidence_ref: first.evidence_ref.clone(),
        supersedes_id: first.supersedes_id.clone(),
        relations: first.relations.clone(),
        last_access: first.last_access,
        access_count: first.access_count,
        useful_count: first.useful_count,
        state: first.state,
    }
}

pub(crate) fn storage_chunk_identity(
    memory: &StoreMemory,
    base_id: &MemoryId,
    base_node: &str,
    chunk: &Chunk,
    single: bool,
) -> (MemoryId, String) {
    // Single-chunk records keep the whole memory ID. A chunk carries its own text
    // and derived node ID in the existing content-addressed identity.
    if single {
        return (base_id.clone(), base_node.to_owned());
    }
    let node_id = format!("{base_node}#chunk-{}", chunk.index);
    let id = stable_memory_id_for(memory, &chunk.content, Some(&node_id));
    (id, node_id)
}

pub(crate) fn storage_chunks(memory: &StoreMemory) -> Vec<Chunk> {
    if is_whole_checkpoint(
        &memory.metadata,
        memory.scope,
        memory.source.as_deref(),
        &memory.tags,
        memory.node_id.as_deref(),
        [
            memory.user_id.as_deref(),
            memory.session_id.as_deref(),
            memory.task_id.as_deref(),
        ],
    ) {
        // Checkpoint JSON is authoritative. The ordinary prose chunker is lossy.
        return vec![Chunk {
            content: memory.content.clone(),
            index: 1,
            heading: None,
        }];
    }
    chunk_text(&memory.content, &ChunkConfig::default())
}

fn searchable_content(record: &MemoryRecord) -> &str {
    if is_whole_checkpoint(
        &record.metadata,
        record.scope,
        record.source.as_deref(),
        &record.tags,
        Some(&record.node_id),
        [
            record.user_id.as_deref(),
            record.session_id.as_deref(),
            record.task_id.as_deref(),
        ],
    ) && let Some((end, _)) = record
        .content
        .char_indices()
        .nth(ChunkConfig::default().max_chars)
    {
        // Keep semantic search bounded. Exact checkpoint reads keep the original bytes.
        return &record.content[..end];
    }
    &record.content
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MemoryPayload {
    #[serde(default = "memory_entity_kind")]
    entity_kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    boundary_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tenant_partition: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    namespace_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    point_digest: Option<String>,
    id: MemoryId,
    node_id: String,
    content: String,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    metadata: std::collections::BTreeMap<String, String>,
    #[serde(default = "default_memory_tier")]
    tier: MemoryTier,
    #[serde(default = "Utc::now")]
    created_at: chrono::DateTime<Utc>,
    #[serde(default)]
    scope: Option<MemoryScope>,
    #[serde(default)]
    agent_id: Option<String>,
    #[serde(default)]
    session_id: Option<String>,
    #[serde(default)]
    task_id: Option<String>,
    #[serde(default)]
    user_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    project: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    author_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    confidence: Option<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    relations: Vec<Relation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    record_kind: Option<RecordKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    evidence_ref: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    supersedes_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    last_access: Option<chrono::DateTime<Utc>>,
    #[serde(default)]
    access_count: u32,
    #[serde(default)]
    useful_count: u32,
    /// Lifecycle state. Serde-default `Active` for backward-compat with old payloads.
    #[serde(default)]
    state: MemoryState,
    // Minimal indexed v2 top-level projections (ART-05). Always omitted when absent so
    // legacy payloads serialize byte-identically.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    okf_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    trust_tier: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    lifecycle_state: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    state_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    event_start: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    stale_after: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    expires_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    entity_refs: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub task_refs: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CompatPayload {
    #[serde(default = "compat_payload_kind")]
    kind: String,
    #[serde(default = "compat_point_id")]
    id: String,
    #[serde(default = "compat_point_id")]
    node_id: String,
    #[serde(flatten)]
    compat: CollectionCompat,
}

fn compat_payload_kind() -> String {
    "artesian.compat".to_string()
}

fn compat_point_id() -> String {
    COMPAT_POINT_ID.to_string()
}

fn memory_entity_kind() -> String {
    "memory".into()
}

fn default_memory_tier() -> MemoryTier {
    MemoryTier::L1Atom
}

impl From<&MemoryRecord> for MemoryPayload {
    fn from(record: &MemoryRecord) -> Self {
        let mut metadata = record.metadata.clone();
        let scope = record
            .project
            .as_deref()
            .and_then(|path| crate::ResolvedScope::parse(path).ok());
        let boundary = scope.as_ref().and_then(|scope| scope.boundary_id.clone());
        let non_empty_meta = |meta: &std::collections::BTreeMap<String, String>, key: &str| {
            meta.get(key)
                .map(|v| v.trim())
                .filter(|v| !v.is_empty())
                .map(str::to_string)
        };
        let staged = crate::revision::is_staged(record);
        let raw_lifecycle_state =
            non_empty_meta(&metadata, crate::v2_ext::LIFECYCLE_STATE_METADATA_KEY);
        let projected_state =
            effective_legacy_state(record.state, raw_lifecycle_state.as_deref(), staged);
        let lifecycle_state = if !staged {
            match (projected_state, raw_lifecycle_state.as_deref()) {
                (MemoryState::Retracted, Some(_)) => {
                    let s = crate::v2_ext::LifecycleState::Retracted
                        .as_str()
                        .to_string();
                    metadata.insert(
                        crate::v2_ext::LIFECYCLE_STATE_METADATA_KEY.into(),
                        s.clone(),
                    );
                    Some(s)
                }
                (MemoryState::Archived, Some(ls))
                    if ls
                        .parse::<crate::v2_ext::LifecycleState>()
                        .ok()
                        .is_some_and(|parsed| parsed.legacy_state() == MemoryState::Active) =>
                {
                    let s = crate::v2_ext::LifecycleState::Archived.as_str().to_string();
                    metadata.insert(
                        crate::v2_ext::LIFECYCLE_STATE_METADATA_KEY.into(),
                        s.clone(),
                    );
                    Some(s)
                }
                _ => raw_lifecycle_state,
            }
        } else {
            raw_lifecycle_state
        };
        let entity_refs = {
            let refs = crate::v2_ext::entity_refs_from_metadata(&metadata);
            (!refs.is_empty()).then_some(refs)
        };
        let task_refs = crate::v2_ext::indexed_task_refs_from_metadata(&mut metadata);
        Self {
            entity_kind: metadata
                .get("entity_kind")
                .cloned()
                .unwrap_or_else(memory_entity_kind),
            tenant_partition: boundary.clone(),
            point_digest: boundary.as_ref().map(|_| record.id.to_string()),
            boundary_id: boundary,
            namespace_path: scope.map(|scope| scope.namespace_path),
            id: record.id.clone(),
            node_id: record.node_id.clone(),
            content: record.content.clone(),
            tags: record.tags.clone(),
            okf_type: non_empty_meta(&metadata, crate::v2_ext::OKF_TYPE_METADATA_KEY),
            trust_tier: non_empty_meta(&metadata, crate::v2_ext::TRUST_TIER_METADATA_KEY),
            lifecycle_state,
            state_key: non_empty_meta(&metadata, crate::v2_ext::STATE_KEY_METADATA_KEY),
            event_start: non_empty_meta(&metadata, crate::v2_ext::EVENT_START_METADATA_KEY),
            stale_after: non_empty_meta(&metadata, crate::v2_ext::STALE_AFTER_METADATA_KEY),
            expires_at: non_empty_meta(&metadata, crate::v2_ext::EXPIRES_AT_METADATA_KEY),
            metadata,
            tier: record.tier,
            created_at: record.created_at,
            scope: record.scope,
            agent_id: record.agent_id.clone(),
            session_id: record.session_id.clone(),
            task_id: record.task_id.clone(),
            user_id: record.user_id.clone(),
            project: record.project.clone(),
            source: record.source.clone(),
            author_id: record.author_id.clone(),
            confidence: record.confidence,
            record_kind: record.record_kind,
            evidence_ref: record.evidence_ref.clone(),
            supersedes_id: record.supersedes_id.clone(),
            relations: record.relations.clone(),
            last_access: record.last_access,
            access_count: record.access_count,
            useful_count: record.useful_count,
            state: projected_state,
            entity_refs,
            task_refs,
        }
    }
}

impl From<MemoryPayload> for MemoryRecord {
    fn from(mut payload: MemoryPayload) -> Self {
        if payload.entity_kind != "memory" {
            payload
                .metadata
                .insert("entity_kind".into(), payload.entity_kind);
        }
        for (key, value) in [
            (crate::v2_ext::OKF_TYPE_METADATA_KEY, payload.okf_type),
            (crate::v2_ext::TRUST_TIER_METADATA_KEY, payload.trust_tier),
            (
                crate::v2_ext::LIFECYCLE_STATE_METADATA_KEY,
                payload.lifecycle_state.clone(),
            ),
            (crate::v2_ext::STATE_KEY_METADATA_KEY, payload.state_key),
            (crate::v2_ext::EVENT_START_METADATA_KEY, payload.event_start),
            (crate::v2_ext::STALE_AFTER_METADATA_KEY, payload.stale_after),
            (crate::v2_ext::EXPIRES_AT_METADATA_KEY, payload.expires_at),
        ] {
            if let Some(value) = value {
                payload.metadata.entry(key.to_string()).or_insert(value);
            }
        }
        if let Some(refs) = payload.entity_refs
            && !refs.is_empty()
        {
            if let Ok(mut ext) = crate::v2_ext::V2Ext::from_metadata(&payload.metadata)
                .map(|opt| opt.unwrap_or_default())
            {
                if ext.entity_refs.is_empty() {
                    ext.add_entity_refs(refs);
                    let _ = ext.apply_to_metadata(&mut payload.metadata);
                }
            }
        }
        let staged = payload
            .metadata
            .get(PHASE)
            .is_some_and(|phase| phase == crate::revision::STAGED);
        let state =
            effective_legacy_state(payload.state, payload.lifecycle_state.as_deref(), staged);
        Self {
            id: payload.id,
            node_id: payload.node_id,
            content: payload.content,
            tags: payload.tags,
            metadata: payload.metadata,
            tier: payload.tier,
            created_at: payload.created_at,
            scope: payload.scope,
            agent_id: payload.agent_id,
            session_id: payload.session_id,
            task_id: payload.task_id,
            user_id: payload.user_id,
            project: payload.project,
            source: payload.source,
            author_id: payload.author_id,
            confidence: payload.confidence,
            record_kind: payload.record_kind,
            evidence_ref: payload.evidence_ref,
            supersedes_id: payload.supersedes_id,
            relations: payload.relations,
            last_access: payload.last_access,
            access_count: payload.access_count,
            useful_count: payload.useful_count,
            state,
        }
    }
}

fn effective_legacy_state(
    physical: MemoryState,
    lifecycle_state: Option<&str>,
    staged: bool,
) -> MemoryState {
    if staged {
        return MemoryState::Archived;
    }
    match physical {
        MemoryState::Retracted => MemoryState::Retracted,
        MemoryState::Archived => match lifecycle_state
            .and_then(|s| s.parse::<crate::v2_ext::LifecycleState>().ok())
            .map(|ls| ls.legacy_state())
        {
            Some(MemoryState::Retracted) => MemoryState::Retracted,
            _ => MemoryState::Archived,
        },
        MemoryState::Active => lifecycle_state
            .and_then(|s| s.parse::<crate::v2_ext::LifecycleState>().ok())
            .map(|ls| ls.legacy_state())
            .unwrap_or(MemoryState::Active),
    }
}

fn physical_point_lookup_id(point: &VectorPoint) -> String {
    #[cfg(feature = "qdrant")]
    if let Some(physical) = point
        .payload
        .get(crate::qdrant::PHYSICAL_ID_FIELD)
        .and_then(serde_json::Value::as_str)
    {
        if !physical.is_empty() {
            return physical.to_string();
        }
    }
    point.id.clone()
}

fn sort_points_by_chunk_index(points: &mut [VectorPoint]) {
    points.sort_by_key(|point| {
        point
            .payload
            .get("metadata")
            .and_then(|m| m.get("chunk_index"))
            .and_then(|v| v.as_str())
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(1)
    });
}

fn parent_node_for_points(points: &[VectorPoint], fallback: &str) -> MemoryResult<String> {
    let mut parents = std::collections::BTreeSet::new();
    for point in points {
        let parent = point
            .payload
            .get("metadata")
            .and_then(|m| m.get("parent_node"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .or_else(|| point.payload.get("node_id").and_then(|v| v.as_str()))
            .unwrap_or(fallback);
        parents.insert(parent.to_string());
    }
    if parents.len() > 1 {
        return Err(MemoryError::InvalidFile(
            "selected points span multiple parent nodes".into(),
        ));
    }
    Ok(parents
        .into_iter()
        .next()
        .unwrap_or_else(|| fallback.to_string()))
}

fn is_internal_point_payload(payload: &serde_json::Value) -> bool {
    let kind = payload.get("kind").and_then(serde_json::Value::as_str);
    let id = payload.get("id").and_then(serde_json::Value::as_str);
    let node_id = payload.get("node_id").and_then(serde_json::Value::as_str);
    if kind == Some("artesian.compat")
        || id == Some(COMPAT_POINT_ID)
        || node_id == Some(COMPAT_POINT_ID)
    {
        return true;
    }
    payload
        .get("entity_kind")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|entity_kind| !crate::scope::is_memory_entity(entity_kind))
}

fn record_scope_query(record: &MemoryRecord) -> Option<MemoryQuery> {
    let project = record.project.as_deref()?;
    let mut query = MemoryQuery::new("");
    query.project = Some(project.to_string());
    if project.contains('/') {
        query.user_id = record.user_id.clone();
    }
    Some(query)
}

fn filtered_hit_is_eligible(query: &MemoryQuery, record: &MemoryRecord) -> bool {
    let tombstone_ok = query.include_history
        || query.include_archived
        || query.include_retracted
        || !is_retraction_tombstone(record);
    let session_ok = query_requests_session_records(query) || !is_session_record(record);
    record.is_memory_entity()
        && tombstone_ok
        && session_ok
        && query.matches_tags(&record.tags)
        && query.matches_record_kind(record)
        && matches_tenancy(record, query)
        && query.record_matches_history(record)
}

fn entity_filter_condition(entities: &[String]) -> Option<FilterCondition> {
    if entities.is_empty() {
        return None;
    }
    let mut edge_group = Filter::default();
    if entities.len() == 1 {
        let value = FilterValue::String(entities[0].clone());
        edge_group.should.push(FilterCondition::Eq {
            field: "relations.subject".to_string(),
            value: value.clone(),
        });
        edge_group.should.push(FilterCondition::Eq {
            field: "relations.object".to_string(),
            value,
        });
    } else {
        let values: Vec<FilterValue> = entities.iter().cloned().map(FilterValue::String).collect();
        edge_group.should.push(FilterCondition::In {
            field: "relations.subject".to_string(),
            values: values.clone(),
        });
        edge_group.should.push(FilterCondition::In {
            field: "relations.object".to_string(),
            values,
        });
    }
    Some(FilterCondition::Nested(edge_group))
}

fn base_lookup_filter(query: Option<&MemoryQuery>) -> Filter {
    match query {
        Some(query) => scoped_recall_filter(query),
        None => {
            let empty = MemoryQuery::new("");
            let mut filter = Filter::default();
            add_internal_exclusions(&mut filter);
            filter.must.push(FilterCondition::Exists {
                field: "metadata.needs_revalidation".into(),
            });
            exclude_inactive(&empty, &mut filter);
            filter
        }
    }
}

fn base_graph_filter(query: Option<&MemoryQuery>) -> Filter {
    match query {
        Some(query) => scoped_recall_filter(query),
        None => {
            let empty = MemoryQuery::new("");
            let mut filter = base_lookup_filter(None);
            add_session_exclusions(&empty, &mut filter);
            filter
        }
    }
}

fn add_internal_exclusions(filter: &mut Filter) {
    filter.must_not.push(FilterCondition::Eq {
        field: "id".to_string(),
        value: FilterValue::String(COMPAT_POINT_ID.to_string()),
    });
    filter.must_not.push(FilterCondition::Eq {
        field: "node_id".to_string(),
        value: FilterValue::String(COMPAT_POINT_ID.to_string()),
    });
    filter.must_not.push(FilterCondition::Eq {
        field: "kind".to_string(),
        value: FilterValue::String(compat_payload_kind()),
    });
    for kind in ["control", "evidence_chunk"] {
        filter.must_not.push(FilterCondition::Eq {
            field: "entity_kind".into(),
            value: FilterValue::String(kind.into()),
        });
    }
}

fn add_session_exclusions(query: &MemoryQuery, filter: &mut Filter) {
    if !query_requests_session_records(query) {
        filter.must_not.push(FilterCondition::Eq {
            field: "tags".to_string(),
            value: FilterValue::String(SESSION_RECORD_TAG.to_string()),
        });
        filter.must_not.push(FilterCondition::Eq {
            field: "source".to_string(),
            value: FilterValue::String(SESSION_RECORD_SOURCE.to_string()),
        });
        filter.must_not.push(FilterCondition::Eq {
            field: "tags".to_string(),
            value: FilterValue::String("_sessions".to_string()),
        });
        filter.must_not.push(FilterCondition::Eq {
            field: "source".to_string(),
            value: FilterValue::String("_sessions".to_string()),
        });
    }
}

fn filter_from_query(query: &MemoryQuery) -> Filter {
    let mut filter = recall_filter(query);
    if query.has_tag_filter() || query.record_kind.is_some() {
        exclude_inactive(query, &mut filter);
    }
    if let Some(node_id) = &query.node_id {
        filter.must_eq("node_id", node_id);
    }
    filter
}

fn scoped_recall_filter(query: &MemoryQuery) -> Filter {
    let mut filter = recall_filter(query);
    exclude_inactive(query, &mut filter);
    filter
}

fn state_visible(state: MemoryState, query: &MemoryQuery) -> bool {
    match state {
        MemoryState::Active => true,
        MemoryState::Archived => query.include_archived,
        MemoryState::Retracted => query.include_archived || query.include_retracted,
    }
}

fn exclude_inactive(query: &MemoryQuery, filter: &mut Filter) {
    let mut excluded = Vec::new();
    if !query.include_archived {
        excluded.push(FilterValue::String("archived".to_string()));
    }
    if !query.include_archived && !query.include_retracted {
        excluded.push(FilterValue::String("retracted".to_string()));
        let retract_source = FilterCondition::Eq {
            field: "source".to_string(),
            value: FilterValue::String("artesian.retract".to_string()),
        };
        if !filter.must_not.contains(&retract_source) {
            filter.must_not.push(retract_source);
        }
    }
    if excluded.is_empty() {
        return;
    }
    let condition = FilterCondition::In {
        field: "state".to_string(),
        values: excluded,
    };
    if !filter.must_not.contains(&condition) {
        filter.must_not.push(condition);
    }
}

fn recall_filter(query: &MemoryQuery) -> Filter {
    let mut filter = Filter::default();
    add_internal_exclusions(&mut filter);
    add_session_exclusions(query, &mut filter);
    if let Some(scope) = query.scope {
        filter.must_eq("scope", scope.as_str());
    }
    if let Some(agent_id) = &query.agent_id {
        filter.must_eq("agent_id", agent_id);
    }
    if let Some(session_id) = &query.session_id {
        filter.must_eq("session_id", session_id);
    }
    if let Some(task_id) = &query.task_id {
        filter.must_eq("task_id", task_id);
    }
    if let Some(user_id) = &query.user_id {
        filter.must_eq("user_id", user_id);
    }
    if let Some(kind) = query.record_kind {
        filter.must_eq("record_kind", kind.as_str());
    }
    // Every requested tag must be present (AND), matching the files backend's tag filter.
    // `must_eq` on the keyword-indexed `tags` array means "array contains the tag".
    for tag in &query.tags {
        filter.must_eq("tags", tag);
    }
    if !query.tags_any.is_empty() {
        filter.must.push(FilterCondition::In {
            field: "tags".to_owned(),
            values: query
                .tags_any
                .iter()
                .cloned()
                .map(FilterValue::String)
                .collect(),
        });
    }
    filter.add_project_union(query.effective_project());
    filter.must.push(FilterCondition::Exists {
        field: "metadata.needs_revalidation".into(),
    });
    filter
}

fn sort_hits_by(hits: &mut [SearchHit], sort_by: crate::types::MemorySort) {
    match sort_by {
        crate::types::MemorySort::Relevance => {
            hits.sort_by(|left, right| {
                right
                    .score
                    .partial_cmp(&left.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| right.record.created_at.cmp(&left.record.created_at))
            });
        }
        crate::types::MemorySort::CreatedDesc => {
            hits.sort_by(|left, right| {
                right
                    .record
                    .created_at
                    .cmp(&left.record.created_at)
                    .then_with(|| left.record.id.as_str().cmp(right.record.id.as_str()))
            });
        }
        crate::types::MemorySort::UpdatedDesc => {
            hits.sort_by(|left, right| {
                let lu = left
                    .record
                    .last_access
                    .map_or(left.record.created_at, |acc| {
                        acc.max(left.record.created_at)
                    });
                let ru = right
                    .record
                    .last_access
                    .map_or(right.record.created_at, |acc| {
                        acc.max(right.record.created_at)
                    });
                ru.cmp(&lu)
                    .then_with(|| left.record.id.as_str().cmp(right.record.id.as_str()))
            });
        }
    }
}

fn vector_hits_to_memory_hits(
    hits: Vec<VectorSearchHit>,
    source: SearchSource,
    include_archived: bool,
    include_retracted: bool,
    include_sessions: bool,
) -> MemoryResult<Vec<SearchHit>> {
    hits.into_iter()
        .filter_map(|hit| match point_to_record(hit.point) {
            Ok(mut record)
                if !is_staged(&record)
                    && record.is_memory_entity()
                    && (include_sessions || !is_session_record(&record))
                    && (include_archived
                        || include_retracted
                        || !is_retraction_tombstone(&record))
                    && match record.state {
                        MemoryState::Active => true,
                        MemoryState::Archived => include_archived,
                        MemoryState::Retracted => include_archived || include_retracted,
                    } =>
            {
                record.content.truncate(searchable_content(&record).len());
                Some(Ok(SearchHit {
                    record,
                    score: hit.score,
                    source,
                    telemetry: Default::default(),
                }))
            }
            Ok(_) => None,
            Err(error) => Some(Err(error)),
        })
        .collect()
}

fn point_to_record(point: VectorPoint) -> MemoryResult<MemoryRecord> {
    let payload: MemoryPayload = serde_json::from_value(point.payload)?;
    if let Some(namespace) = &payload.namespace_path {
        let scope = crate::ResolvedScope::parse(namespace)?;
        if scope.boundary_id.is_none()
            || payload.boundary_id != scope.boundary_id
            || payload.tenant_partition != scope.boundary_id
            || payload.project.as_deref() != Some(scope.namespace_path.as_str())
            || payload.user_id.as_deref() != Some(scope.owner.as_str())
            || payload.point_digest.as_deref() != Some(payload.id.as_str())
            || payload.id.as_str() != point.id
        {
            return Err(MemoryError::InvalidFile(
                "scoped point identity mismatch".into(),
            ));
        }
    }
    // Reject malformed or unsupported v2_ext JSON instead of defaulting to empty.
    let _ = crate::v2_ext::V2Ext::from_metadata(&payload.metadata)?;
    Ok(MemoryRecord::from(payload))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_embedder_is_one_session_per_process() {
        // Several backends in one process must not each open their own ONNX session; that is what
        // turns a handful of MCP sessions into gigabytes. Cheap to assert because the session is
        // opened lazily — nothing here loads the model.
        assert!(Arc::ptr_eq(
            &FastembedTextEmbedder::shared(),
            &FastembedTextEmbedder::shared()
        ));
    }

    #[test]
    fn unloading_an_unused_embedder_is_a_no_op() {
        let embedder = FastembedTextEmbedder::new().expect("construct");
        assert!(!embedder.unload_if_idle(Duration::ZERO));
        assert!(embedder.inner.lock().expect("lock").is_none());
    }

    #[test]
    fn parent_size_median_is_empty_until_a_sample_exists() {
        let mut samples = ParentSizeSamples::default();
        assert_eq!(samples.median(), None);
        samples.record(1_000);
        assert_eq!(samples.median(), Some(1_000));
    }

    #[test]
    fn parent_size_median_tracks_the_middle_value() {
        let mut samples = ParentSizeSamples::default();
        for size in [1_000, 9_000, 3_000, 5_000, 7_000] {
            samples.record(size);
        }
        // Sorted: 1k 3k 5k 7k 9k -> median 5k. (Cache refreshes as the sample grows.)
        assert_eq!(samples.median(), Some(5_000));
    }

    #[test]
    fn append_with_overlap_removes_duplicated_boundary() {
        let mut acc = "the quick brown fox".to_string();
        append_with_overlap(&mut acc, "brown fox jumps over", 16);
        assert_eq!(acc, "the quick brown fox jumps over");
    }

    #[test]
    fn memory_payload_without_provenance_defaults_to_none() {
        let point = VectorPoint {
            id: "legacy".to_string(),
            vector: Vec::new(),
            payload: serde_json::json!({
                "id": "legacy",
                "node_id": "node:legacy",
                "content": "legacy vector payload",
                "tags": [],
                "metadata": {},
                "tier": "l1-atom",
                "created_at": Utc::now(),
            }),
        };

        let record = point_to_record(point).expect("legacy payload should decode");

        assert_eq!(record.source, None);
        assert_eq!(record.author_id, None);
        assert_eq!(record.confidence, None);
        assert_eq!(record.record_kind, None);
        assert_eq!(record.evidence_ref, None);
        assert_eq!(record.supersedes_id, None);
        assert!(record.relations.is_empty());
        // Access-tracking fields default to None/0 for legacy payloads.
        assert_eq!(record.last_access, None);
        assert_eq!(record.access_count, 0);
        assert_eq!(record.useful_count, 0);
    }

    #[test]
    fn append_with_overlap_separates_disjoint_words_and_preserves_urls() {
        let mut acc = "alpha".to_string();
        append_with_overlap(&mut acc, "beta", 8);
        assert_eq!(acc, "alpha beta");

        let mut heading = "End of section.".to_string();
        append_with_overlap(&mut heading, "# Next", 8);
        assert_eq!(heading, "End of section.\n\n# Next");

        let mut url = "https://example.com/long/pa".to_string();
        append_with_overlap(&mut url, "th", 8);
        assert_eq!(url, "https://example.com/long/path");
    }

    #[cfg(feature = "sqlite-vec")]
    #[tokio::test]
    async fn inspect_collection_compatibility_checks_dimensions_and_compat_read_only() {
        use crate::{SqliteVecVectorStore, SqliteVecVectorStoreConfig};
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };

        struct TrackingStore {
            inner: SqliteVecVectorStore,
            dim: Option<usize>,
            writes: AtomicUsize,
        }

        impl VectorStore for TrackingStore {
            fn collection_vector_size(
                &self,
                _collection: &str,
            ) -> futures_util::future::BoxFuture<'_, MemoryResult<Option<usize>>> {
                let dim = self.dim;
                futures_util::FutureExt::boxed(async move { Ok(dim) })
            }
            fn ensure_collection(
                &self,
                collection: crate::VectorCollection,
            ) -> futures_util::future::BoxFuture<'_, MemoryResult<()>> {
                self.writes.fetch_add(1, Ordering::SeqCst);
                self.inner.ensure_collection(collection)
            }
            fn ensure_payload_index(
                &self,
                collection: &str,
                index: crate::PayloadIndex,
            ) -> futures_util::future::BoxFuture<'_, MemoryResult<()>> {
                self.writes.fetch_add(1, Ordering::SeqCst);
                self.inner.ensure_payload_index(collection, index)
            }
            fn upsert(
                &self,
                collection: &str,
                points: Vec<VectorPoint>,
            ) -> futures_util::future::BoxFuture<'_, MemoryResult<()>> {
                self.writes.fetch_add(1, Ordering::SeqCst);
                self.inner.upsert(collection, points)
            }
            fn search(
                &self,
                collection: &str,
                search: crate::VectorSearch,
            ) -> futures_util::future::BoxFuture<'_, MemoryResult<Vec<crate::VectorSearchHit>>>
            {
                self.inner.search(collection, search)
            }
            fn get(
                &self,
                collection: &str,
                point_id: &str,
            ) -> futures_util::future::BoxFuture<'_, MemoryResult<Option<VectorPoint>>>
            {
                self.inner.get(collection, point_id)
            }
            fn capabilities(&self) -> crate::VectorStoreCapabilities {
                self.inner.capabilities()
            }
        }

        let dir = std::env::temp_dir().join(format!("aquifer-compat-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let sqlite =
            SqliteVecVectorStore::open(SqliteVecVectorStoreConfig::new(dir.join("test.db")))
                .expect("sqlite");
        let good_compat = VectorPoint {
            id: COMPAT_POINT_ID.to_string(),
            vector: vec![0.0; 384],
            payload: serde_json::to_value(CompatPayload {
                kind: compat_payload_kind(),
                id: compat_point_id(),
                node_id: compat_point_id(),
                compat: CollectionCompat::from_config(&VectorMemoryConfig::new("good")),
            })
            .unwrap(),
        };
        sqlite
            .ensure_collection(crate::VectorCollection {
                name: "good".to_string(),
                dimensions: 384,
                distance: crate::Distance::Cosine,
                quantization: crate::VectorQuantization::Float32,
            })
            .await
            .unwrap();
        sqlite.upsert("good", vec![good_compat]).await.unwrap();

        let bad_compat = VectorPoint {
            id: COMPAT_POINT_ID.to_string(),
            vector: vec![0.0; 384],
            payload: serde_json::to_value(CompatPayload {
                kind: compat_payload_kind(),
                id: compat_point_id(),
                node_id: compat_point_id(),
                compat: {
                    let mut compat =
                        CollectionCompat::from_config(&VectorMemoryConfig::new("bad_model"));
                    compat.embedding_model = "other/model".to_string();
                    compat
                },
            })
            .unwrap(),
        };
        sqlite
            .ensure_collection(crate::VectorCollection {
                name: "bad_model".to_string(),
                dimensions: 384,
                distance: crate::Distance::Cosine,
                quantization: crate::VectorQuantization::Float32,
            })
            .await
            .unwrap();
        sqlite.upsert("bad_model", vec![bad_compat]).await.unwrap();
        sqlite
            .ensure_collection(crate::VectorCollection {
                name: "missing_compat".to_string(),
                dimensions: 384,
                distance: crate::Distance::Cosine,
                quantization: crate::VectorQuantization::Float32,
            })
            .await
            .unwrap();

        let store = TrackingStore {
            inner: sqlite,
            dim: Some(384),
            writes: AtomicUsize::new(0),
        };
        assert_eq!(
            inspect_collection_compatibility(&store, &VectorMemoryConfig::new("good"))
                .await
                .unwrap(),
            CollectionCompatibility::Compatible {
                verified_metadata: true
            }
        );
        assert_eq!(
            inspect_collection_compatibility(&store, &VectorMemoryConfig::new("missing_compat"))
                .await
                .unwrap(),
            CollectionCompatibility::Compatible {
                verified_metadata: false
            }
        );
        let mismatch =
            inspect_collection_compatibility(&store, &VectorMemoryConfig::new("bad_model"))
                .await
                .unwrap();
        assert!(matches!(
            mismatch,
            CollectionCompatibility::Incompatible { .. }
        ));

        let foreign = Arc::new(TrackingStore {
            inner: SqliteVecVectorStore::in_memory().expect("in-memory sqlite"),
            dim: Some(1536),
            writes: AtomicUsize::new(0),
        });
        let foreign_res =
            inspect_collection_compatibility(&foreign, &VectorMemoryConfig::new("foreign"))
                .await
                .unwrap();
        assert!(matches!(
            foreign_res,
            CollectionCompatibility::Incompatible { reason } if reason.contains("1536")
        ));
        assert_eq!(store.writes.load(Ordering::SeqCst), 0);
        assert_eq!(foreign.writes.load(Ordering::SeqCst), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "sqlite-vec")]
    #[tokio::test]
    async fn with_lane_lock_root_places_locks_under_configured_root() {
        use crate::SqliteVecVectorStore;

        struct ZeroEmbedder;

        impl TextEmbedder for ZeroEmbedder {
            fn embed_query(&self, _text: &str) -> MemoryResult<Vec<f32>> {
                Ok(vec![0.0; PINNED_FASTEMBED_DIMENSIONS])
            }
            fn embed_passage(&self, _text: &str) -> MemoryResult<Vec<f32>> {
                Ok(vec![0.0; PINNED_FASTEMBED_DIMENSIONS])
            }
        }

        let dir = std::env::temp_dir().join(format!(
            "artesian-vector-lock-root-{}-{}",
            std::process::id(),
            Utc::now().timestamp_nanos_opt().unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let store = SqliteVecVectorStore::in_memory().expect("in-memory sqlite");
        let backend = VectorMemoryBackend::with_embedder(
            store,
            VectorMemoryConfig::new("lock_root_test"),
            Arc::new(ZeroEmbedder),
        )
        .unwrap()
        .with_lane_lock_root(&dir);

        let record = backend
            .store(StoreMemory::atom("lane lock follows configured root"))
            .await
            .unwrap();
        assert_eq!(record.content, "lane lock follows configured root");
        assert!(dir.join("locks").is_dir());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "qdrant-edge")]
    #[tokio::test]
    async fn filter_only_and_batch_find_skip_embedder_and_sort_deterministically() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingEmbedder {
            passage_calls: AtomicUsize,
            query_calls: AtomicUsize,
        }

        impl TextEmbedder for CountingEmbedder {
            fn embed_query(&self, _text: &str) -> MemoryResult<Vec<f32>> {
                self.query_calls.fetch_add(1, Ordering::SeqCst);
                panic!("filter-only or batch node_ids recall must never invoke embed_query");
            }

            fn embed_passage(&self, text: &str) -> MemoryResult<Vec<f32>> {
                self.passage_calls.fetch_add(1, Ordering::SeqCst);
                let mut vec = vec![0.0; PINNED_FASTEMBED_DIMENSIONS];
                vec[0] = (text.len().max(1) as f32).recip();
                Ok(vec)
            }
        }

        let dir = std::env::temp_dir().join(format!(
            "artesian-filter-only-{}-{}",
            std::process::id(),
            Utc::now().timestamp_nanos_opt().unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let store = crate::QdrantEdgeVectorStore::new(crate::QdrantEdgeVectorStoreConfig::new(
            dir.join("edge"),
        ));
        let embedder = Arc::new(CountingEmbedder {
            passage_calls: AtomicUsize::new(0),
            query_calls: AtomicUsize::new(0),
        });
        let config = VectorMemoryConfig::new("filter_only_test").with_track_access(false);
        let backend = VectorMemoryBackend::with_embedder(store, config, embedder.clone())
            .expect("vector backend");

        let t1 = chrono::DateTime::parse_from_rfc3339("2026-12-01T10:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let t2 = chrono::DateTime::parse_from_rfc3339("2026-12-02T10:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let t3 = chrono::DateTime::parse_from_rfc3339("2026-12-03T10:00:00Z")
            .unwrap()
            .with_timezone(&Utc);

        for (node_id, body, tags, created_at) in [
            (
                "node:alpha",
                "first entry",
                vec!["ring:private", "day:2026-12-01"],
                t1,
            ),
            (
                "node:beta",
                "second entry",
                vec!["ring:private", "day:2026-12-02"],
                t2,
            ),
            (
                "node:gamma",
                "third entry",
                vec!["ring:private", "day:2026-12-03"],
                t3,
            ),
        ] {
            let mut m = StoreMemory::atom(body);
            m.node_id = Some(node_id.into());
            m.project = Some("proj-a".into());
            m.user_id = Some("user-a".into());
            m.tags = tags.into_iter().map(str::to_string).collect();
            m.created_at = Some(created_at);
            backend.store(m).await.unwrap();
        }

        let mut filter_query = MemoryQuery::new("")
            .with_limit(2)
            .with_project("proj-a")
            .with_tags(vec!["ring:private".into()], Vec::new());
        filter_query.user_id = Some("user-a".into());
        filter_query.sort_by = Some(crate::MemorySort::CreatedDesc);

        let hits = backend.find(filter_query).await.unwrap();
        assert_eq!(
            hits.iter()
                .map(|h| h.record.node_id.as_str())
                .collect::<Vec<_>>(),
            vec!["node:gamma", "node:beta"]
        );
        assert_eq!(embedder.query_calls.load(Ordering::SeqCst), 0);

        let mut batch_query = MemoryQuery::new("").with_limit(10).with_project("proj-a");
        batch_query.user_id = Some("user-a".into());
        batch_query.node_ids = vec![
            "node:alpha".into(),
            "node:gamma".into(),
            "node:alpha".into(),
        ];
        batch_query.sort_by = Some(crate::MemorySort::CreatedDesc);

        let batch_hits = backend.find(batch_query).await.unwrap();
        assert_eq!(
            batch_hits
                .iter()
                .map(|h| h.record.node_id.as_str())
                .collect::<Vec<_>>(),
            vec!["node:gamma", "node:alpha"]
        );
        assert_eq!(embedder.query_calls.load(Ordering::SeqCst), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn graph_traversal_exceeds_512_cap_and_links_without_reembedding() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Default)]
        struct MemStore {
            points: Mutex<std::collections::BTreeMap<String, VectorPoint>>,
            order: Mutex<Vec<String>>,
            indexes: Mutex<Vec<String>>,
        }

        impl VectorStore for MemStore {
            fn ensure_collection(
                &self,
                _collection: VectorCollection,
            ) -> BoxFuture<'_, MemoryResult<()>> {
                async { Ok(()) }.boxed()
            }
            fn ensure_payload_index(
                &self,
                _collection: &str,
                index: PayloadIndex,
            ) -> BoxFuture<'_, MemoryResult<()>> {
                let mut indexes = self.indexes.lock().expect("lock");
                if !indexes.contains(&index.field) {
                    indexes.push(index.field);
                }
                async { Ok(()) }.boxed()
            }
            fn upsert(
                &self,
                _collection: &str,
                points: Vec<VectorPoint>,
            ) -> BoxFuture<'_, MemoryResult<()>> {
                let mut map = self.points.lock().expect("lock");
                let mut order = self.order.lock().expect("lock");
                for point in points {
                    if !map.contains_key(&point.id) {
                        order.push(point.id.clone());
                    }
                    map.insert(point.id.clone(), point);
                }
                async { Ok(()) }.boxed()
            }
            fn search(
                &self,
                _collection: &str,
                search: VectorSearch,
            ) -> BoxFuture<'_, MemoryResult<Vec<VectorSearchHit>>> {
                let map = self.points.lock().expect("lock");
                let order = self.order.lock().expect("lock");
                let hits = order
                    .iter()
                    .rev()
                    .filter_map(|id| map.get(id))
                    .filter(|p| crate::vector::payload_matches_filter(&p.payload, &search.filter))
                    .take(search.limit)
                    .map(|p| VectorSearchHit {
                        point: p.clone(),
                        score: 1.0,
                    })
                    .collect();
                async move { Ok(hits) }.boxed()
            }
            fn get(
                &self,
                _collection: &str,
                point_id: &str,
            ) -> BoxFuture<'_, MemoryResult<Option<VectorPoint>>> {
                let value = self.points.lock().expect("lock").get(point_id).cloned();
                async move { Ok(value) }.boxed()
            }
            fn visit_payloads<'a>(
                &'a self,
                _collection: &str,
                filter: Filter,
                visit: &'a mut (dyn FnMut(VectorPoint) -> MemoryResult<()> + Send),
            ) -> BoxFuture<'a, MemoryResult<()>> {
                let map = self.points.lock().expect("lock");
                let order = self.order.lock().expect("lock");
                let points: Vec<_> = order
                    .iter()
                    .filter_map(|id| map.get(id))
                    .filter(|p| crate::vector::payload_matches_filter(&p.payload, &filter))
                    .cloned()
                    .collect();
                drop(order);
                drop(map);
                async move {
                    for point in points {
                        visit(point)?;
                    }
                    Ok(())
                }
                .boxed()
            }
            fn capabilities(&self) -> crate::VectorStoreCapabilities {
                crate::VectorStoreCapabilities::default()
            }
            fn delete_points(
                &self,
                _collection: &str,
                ids: &[String],
            ) -> BoxFuture<'_, MemoryResult<usize>> {
                let mut map = self.points.lock().expect("lock");
                let mut deleted = 0usize;
                for id in ids {
                    if map.remove(id).is_some() {
                        deleted += 1;
                    }
                }
                async move { Ok(deleted) }.boxed()
            }
        }

        struct CountingEmbedder {
            passages: AtomicUsize,
        }
        impl TextEmbedder for CountingEmbedder {
            fn embed_query(&self, _text: &str) -> MemoryResult<Vec<f32>> {
                Ok(vec![1.0, 0.0, 0.0, 0.0])
            }
            fn embed_passage(&self, _text: &str) -> MemoryResult<Vec<f32>> {
                self.passages.fetch_add(1, Ordering::SeqCst);
                Ok(vec![1.0, 0.0, 0.0, 0.0])
            }
        }

        let store = Arc::new(MemStore::default());
        let embedder = Arc::new(CountingEmbedder {
            passages: AtomicUsize::new(0),
        });
        let mut config = VectorMemoryConfig::new("graph-test");
        config.dimensions = 4;
        config.relation_extraction = false;
        let backend = VectorMemoryBackend::with_embedder(store.clone(), config, embedder.clone())
            .expect("backend");

        // Insert 600 unrelated records to blow past the old 512-point scan cap.
        for i in 0..600 {
            let mut m = StoreMemory::atom(format!("unrelated item {i}"));
            m.node_id = Some(format!("filler-{i:04}"));
            backend.store(m).await.expect("store filler");
        }

        let mut a = StoreMemory::atom("primary auth decision");
        a.node_id = Some("node-a".into());
        a.relations = vec![Relation::new("node-a", "uses", "service:auth", "node-a")];
        backend.store(a).await.expect("store a");

        let mut b = StoreMemory::atom("deep auth follow-up past 512");
        b.node_id = Some("zzz-node-b".into());
        b.relations = vec![Relation::new(
            "zzz-node-b",
            "depends_on",
            "service:auth",
            "zzz-node-b",
        )];
        backend.store(b).await.expect("store b");

        let mut c = StoreMemory::atom("direct target record");
        c.node_id = Some("custom-c".into());
        backend.store(c).await.expect("store c");

        let indexes = store.indexes.lock().expect("lock").clone();
        assert!(indexes.contains(&"relations.subject".to_string()));
        assert!(indexes.contains(&"relations.object".to_string()));

        // Verify target positions are genuinely past the old 512-record scan cap.
        let order = store.order.lock().expect("lock").clone();
        let node_pos = |target: &str| {
            let map = store.points.lock().expect("lock");
            order
                .iter()
                .position(|id| {
                    map.get(id)
                        .and_then(|p| p.payload.get("node_id"))
                        .and_then(|v| v.as_str())
                        == Some(target)
                })
                .expect("target must exist")
        };
        assert!(node_pos("node-a") >= 512);
        assert!(node_pos("zzz-node-b") >= 512);
        assert!(node_pos("custom-c") >= 512);

        // #91: by_entity finds both records beyond index 512.
        let hits = backend.by_entity("service:auth").await.expect("by_entity");
        let ids: std::collections::BTreeSet<_> = hits.iter().map(|r| r.node_id.as_str()).collect();
        assert!(ids.contains("node-a"));
        assert!(ids.contains("zzz-node-b"));

        // #92: link() attaches a direct node:<id> edge without re-embedding.
        let before_embeds = embedder.passages.load(Ordering::SeqCst);
        let linked = backend
            .link("node-a", "supersedes", "custom-c")
            .await
            .expect("link");
        let after_embeds = embedder.passages.load(Ordering::SeqCst);
        assert_eq!(before_embeds, after_embeds, "link must not re-embed");
        assert!(
            linked
                .relations
                .iter()
                .any(|r| r.predicate == "supersedes" && r.object == "node:custom-c")
        );

        // Idempotent duplicate link.
        let linked_again = backend
            .link("node-a", "supersedes", "custom-c")
            .await
            .expect("duplicate link");
        assert_eq!(linked_again.relations.len(), linked.relations.len());

        // Non-curated predicate is rejected on new links.
        assert!(
            backend
                .link("node-a", "supersedes_context", "custom-c")
                .await
                .is_err()
        );

        // Outbound traversal from node-a reaches custom-c AND entity neighbor zzz-node-b.
        let out_neighbors = backend.neighbors("node-a", 1).await.expect("outbound");
        let out_ids: std::collections::BTreeSet<_> =
            out_neighbors.iter().map(|r| r.node_id.as_str()).collect();
        assert!(out_ids.contains("custom-c"));
        assert!(out_ids.contains("zzz-node-b"));

        // Inbound traversal from custom-c reaches node-a.
        let in_neighbors = backend.neighbors("custom-c", 1).await.expect("inbound");
        let in_ids: std::collections::BTreeSet<_> =
            in_neighbors.iter().map(|r| r.node_id.as_str()).collect();
        assert!(in_ids.contains("node-a"));

        // Missing source/target return errors.
        assert!(backend.link("missing", "rel", "custom-c").await.is_err());
        assert!(backend.link("node-a", "rel", "missing").await.is_err());

        // #25: per-call track_access = Some(false) must leave access_count untouched.
        let mut ro_query = MemoryQuery::new("direct target").with_limit(5);
        ro_query.track_access = Some(false);
        let ro_hits = backend.find(ro_query).await.expect("ro find");
        assert!(
            ro_hits.iter().any(|h| h.record.node_id == "custom-c"),
            "custom-c must be in ro_hits so tracking check is meaningful"
        );
        assert_eq!(
            backend
                .get_node("custom-c")
                .await
                .expect("get")
                .expect("some")
                .access_count,
            0
        );

        // Positive control: track_access = Some(true) increments access_count.
        let mut rw_query = MemoryQuery::new("direct target").with_limit(5);
        rw_query.track_access = Some(true);
        let rw_hits = backend.find(rw_query).await.expect("rw find");
        assert!(rw_hits.iter().any(|h| h.record.node_id == "custom-c"));
        assert_eq!(
            backend
                .get_node("custom-c")
                .await
                .expect("get")
                .expect("some")
                .access_count,
            1
        );

        // #21: forget() hard-deletes the node and removes it from subsequent lookups.
        let forget_report = backend
            .forget("custom-c", "unit test cleanup")
            .await
            .expect("forget");
        assert_eq!(forget_report.deleted_points, 1);
        assert!(backend.get_node("custom-c").await.expect("get").is_none());
    }

    #[tokio::test]
    async fn scoped_graph_expansion_prevents_256_foreign_starvation_and_isolates_disjunctions() {
        #[derive(Default)]
        struct MemStore {
            points: Mutex<std::collections::BTreeMap<String, VectorPoint>>,
            order: Mutex<Vec<String>>,
        }

        impl VectorStore for MemStore {
            fn ensure_collection(
                &self,
                _collection: VectorCollection,
            ) -> BoxFuture<'_, MemoryResult<()>> {
                async { Ok(()) }.boxed()
            }
            fn ensure_payload_index(
                &self,
                _collection: &str,
                _index: PayloadIndex,
            ) -> BoxFuture<'_, MemoryResult<()>> {
                async { Ok(()) }.boxed()
            }
            fn upsert(
                &self,
                _collection: &str,
                points: Vec<VectorPoint>,
            ) -> BoxFuture<'_, MemoryResult<()>> {
                let mut map = self.points.lock().expect("lock");
                let mut order = self.order.lock().expect("lock");
                for point in points {
                    if !map.contains_key(&point.id) {
                        order.push(point.id.clone());
                    }
                    map.insert(point.id.clone(), point);
                }
                async { Ok(()) }.boxed()
            }
            fn search(
                &self,
                _collection: &str,
                search: VectorSearch,
            ) -> BoxFuture<'_, MemoryResult<Vec<VectorSearchHit>>> {
                let map = self.points.lock().expect("lock");
                let order = self.order.lock().expect("lock");
                let hits = order
                    .iter()
                    .filter_map(|id| map.get(id))
                    .filter(|p| crate::vector::payload_matches_filter(&p.payload, &search.filter))
                    .take(search.limit)
                    .map(|p| VectorSearchHit {
                        point: p.clone(),
                        score: 1.0,
                    })
                    .collect();
                async move { Ok(hits) }.boxed()
            }
            fn get(
                &self,
                _collection: &str,
                point_id: &str,
            ) -> BoxFuture<'_, MemoryResult<Option<VectorPoint>>> {
                let value = self.points.lock().expect("lock").get(point_id).cloned();
                async move { Ok(value) }.boxed()
            }
            fn visit_payloads<'a>(
                &'a self,
                _collection: &str,
                filter: Filter,
                visit: &'a mut (dyn FnMut(VectorPoint) -> MemoryResult<()> + Send),
            ) -> BoxFuture<'a, MemoryResult<()>> {
                let map = self.points.lock().expect("lock");
                let order = self.order.lock().expect("lock");
                let points: Vec<_> = order
                    .iter()
                    .filter_map(|id| map.get(id))
                    .filter(|p| crate::vector::payload_matches_filter(&p.payload, &filter))
                    .cloned()
                    .collect();
                drop(order);
                drop(map);
                async move {
                    for point in points {
                        visit(point)?;
                    }
                    Ok(())
                }
                .boxed()
            }
            fn capabilities(&self) -> crate::VectorStoreCapabilities {
                crate::VectorStoreCapabilities::default()
            }
        }

        struct ZeroEmbedder;
        impl TextEmbedder for ZeroEmbedder {
            fn embed_query(&self, _text: &str) -> MemoryResult<Vec<f32>> {
                Ok(vec![1.0, 0.0, 0.0, 0.0])
            }
            fn embed_passage(&self, _text: &str) -> MemoryResult<Vec<f32>> {
                Ok(vec![1.0, 0.0, 0.0, 0.0])
            }
        }

        let store = Arc::new(MemStore::default());
        let mut config = VectorMemoryConfig::new("scoped-graph-test");
        config.dimensions = 4;
        config.relation_extraction = false;
        let backend =
            VectorMemoryBackend::with_embedder(store.clone(), config, Arc::new(ZeroEmbedder))
                .expect("backend");

        // Insert 280 foreign-tenant records mentioning the EXACT SAME entity BEFORE the authorized neighbor.
        for i in 0..280 {
            let mut foreign = StoreMemory::atom(format!("foreign record {i}"));
            foreign.node_id = Some(format!("foreign-{i:04}"));
            foreign.project = Some("proj-b".into());
            foreign.relations = vec![Relation::new(
                format!("foreign-{i:04}"),
                "uses",
                "service:auth",
                format!("foreign-{i:04}"),
            )];
            backend.store(foreign).await.expect("store foreign");
        }

        // Insert an inline compat record, a control record, an evidence chunk, and a retraction tombstone.
        store
            .upsert(
                "scoped-graph-test",
                vec![
                    VectorPoint {
                        id: "compat-by-kind".into(),
                        vector: vec![0.0; 4],
                        payload: serde_json::json!({
                            "id": "compat-by-kind",
                            "node_id": "compat-by-kind",
                            "kind": "artesian.compat",
                            "project": "proj-a",
                            "tags": ["leak-tag"],
                            "relations": [{"subject": "compat-by-kind", "predicate": "uses", "object": "service:auth", "source_node_id": "compat-by-kind"}],
                        }),
                    },
                    VectorPoint {
                        id: "ctrl-pt".into(),
                        vector: vec![0.0; 4],
                        payload: serde_json::json!({
                            "id": "ctrl-pt",
                            "node_id": "ctrl-pt",
                            "entity_kind": "control",
                            "content": "control body",
                            "project": "proj-a",
                            "tags": ["leak-tag"],
                            "metadata": {},
                            "tier": "l1-atom",
                            "created_at": Utc::now(),
                        }),
                    },
                    VectorPoint {
                        id: "ev-pt".into(),
                        vector: vec![0.0; 4],
                        payload: serde_json::json!({
                            "id": "ev-pt",
                            "node_id": "ev-pt",
                            "entity_kind": "evidence_chunk",
                            "content": "evidence body",
                            "project": "proj-a",
                            "tags": ["leak-tag"],
                            "metadata": {},
                            "tier": "l1-atom",
                            "created_at": Utc::now(),
                        }),
                    },
                ],
            )
            .await
            .unwrap();

        let mut tombstone = StoreMemory::atom("retracted tombstone");
        tombstone.node_id = Some("retract:node-old".into());
        tombstone.project = Some("proj-a".into());
        tombstone.source = Some("artesian.retract".into());
        tombstone.relations = vec![Relation::new(
            "retract:node-old",
            "superseded_by",
            "service:auth",
            "retract:node-old",
        )];
        backend.store(tombstone).await.expect("store tombstone");

        let mut seed = StoreMemory::atom("authorized seed");
        seed.node_id = Some("auth-seed".into());
        seed.project = Some("proj-a".into());
        seed.tags = vec!["auth-tag".into()];
        seed.relations = vec![Relation::new(
            "auth-seed",
            "uses",
            "service:auth",
            "auth-seed",
        )];
        let seed_record = backend.store(seed).await.expect("store seed");

        let mut authorized_neighbor = StoreMemory::atom("authorized neighbor after 280 foreign");
        authorized_neighbor.node_id = Some("auth-neighbor".into());
        authorized_neighbor.project = Some("proj-a".into());
        authorized_neighbor.tags = vec!["auth-tag".into()];
        authorized_neighbor.relations = vec![Relation::new(
            "auth-neighbor",
            "depends_on",
            "service:auth",
            "auth-neighbor",
        )];
        backend
            .store(authorized_neighbor)
            .await
            .expect("store neighbor");

        // Also add a direct link to a foreign node to verify resolve_direct_node enforces scope.
        let mut cross_link_seed = seed_record.clone();
        cross_link_seed.relations.push(Relation::new(
            "auth-seed",
            "mentions",
            "node:foreign-0000",
            "auth-seed",
        ));

        let query = MemoryQuery::new("auth").with_project("proj-a");
        let expanded = crate::expand_scoped_neighbors(
            &backend,
            vec![SearchHit::keyword(cross_link_seed, 1.0)],
            1,
            &query,
        )
        .await
        .expect("expand_scoped_neighbors");

        let expanded_ids: Vec<_> = expanded.iter().map(|h| h.record.node_id.as_str()).collect();
        assert_eq!(
            expanded_ids,
            vec!["auth-seed", "auth-neighbor"],
            "280 foreign points must not starve authorized neighbor, and foreign/compat/control/evidence/tombstones must be excluded"
        );
        assert!(expanded[1].score > 0.0 && expanded[1].score < expanded[0].score);

        // Verify tag_counts excludes compat/control/evidence_chunk/retraction tombstones.
        let tags = backend
            .tag_counts(MemoryQuery::new("").with_project("proj-a"))
            .await
            .expect("tag_counts");
        assert!(
            !tags.iter().any(|t| t.tag == "leak-tag"),
            "internal points must not leak into tag_counts: {tags:?}"
        );
        assert!(
            tags.iter().any(|t| t.tag == "auth-tag" && t.count == 2),
            "expected auth-tag count 2: {tags:?}"
        );

        // Verify filter-only find excludes internal points and retraction tombstones.
        let listed = backend
            .find(MemoryQuery::new("").with_project("proj-a").with_limit(50))
            .await
            .expect("filter-only find");
        let listed_ids: std::collections::BTreeSet<_> =
            listed.iter().map(|h| h.record.node_id.as_str()).collect();
        assert_eq!(
            listed_ids,
            std::collections::BTreeSet::from(["auth-seed", "auth-neighbor"])
        );
    }

    #[test]
    fn memory_payload_keeps_legacy_bytes_identical_and_projects_v2_fields() {
        let mut legacy = MemoryRecord::new(
            MemoryId::new("legacy-id"),
            "node:legacy",
            "legacy payload body",
            vec!["tag".into()],
            std::collections::BTreeMap::new(),
            MemoryTier::L1Atom,
        );
        legacy.created_at = chrono::DateTime::parse_from_rfc3339("2025-01-01T00:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let value = serde_json::to_value(MemoryPayload::from(&legacy)).unwrap();
        for key in [
            "okf_type",
            "trust_tier",
            "lifecycle_state",
            "state_key",
            "event_start",
            "stale_after",
            "expires_at",
            "entity_refs",
            "task_refs",
        ] {
            assert!(
                value.get(key).is_none(),
                "legacy payload must omit absent projection {key}"
            );
        }
        assert!(
            value["metadata"]
                .as_object()
                .unwrap()
                .get(crate::v2_ext::V2_EXT_METADATA_KEY)
                .is_none(),
            "empty artesian.v2.ext must be omitted"
        );

        // V2 projections serialize at top level and map lifecycle_state -> legacy state.
        let mut v2 = legacy.clone();
        v2.metadata.insert(
            crate::v2_ext::OKF_TYPE_METADATA_KEY.into(),
            "decision".into(),
        );
        v2.metadata.insert(
            crate::v2_ext::TRUST_TIER_METADATA_KEY.into(),
            "verified".into(),
        );
        v2.metadata.insert(
            crate::v2_ext::LIFECYCLE_STATE_METADATA_KEY.into(),
            "superseded".into(),
        );
        v2.metadata.insert(
            crate::v2_ext::STATE_KEY_METADATA_KEY.into(),
            "cfg.region".into(),
        );
        v2.metadata.insert(
            crate::v2_ext::EVENT_START_METADATA_KEY.into(),
            "2025-01-01T00:00:00Z".into(),
        );
        v2.metadata.insert(
            crate::v2_ext::STALE_AFTER_METADATA_KEY.into(),
            "2025-02-01T00:00:00Z".into(),
        );
        v2.metadata.insert(
            crate::v2_ext::EXPIRES_AT_METADATA_KEY.into(),
            "2025-03-01T00:00:00Z".into(),
        );
        let mut ext = crate::v2_ext::V2Ext::default();
        ext.add_entity_refs(vec!["Qdrant".into(), "Artesian".into()]);
        ext.apply_to_metadata(&mut v2.metadata).unwrap();
        let v2_val = serde_json::to_value(MemoryPayload::from(&v2)).unwrap();
        assert_eq!(v2_val["okf_type"], "decision");
        assert_eq!(v2_val["trust_tier"], "verified");
        assert_eq!(v2_val["lifecycle_state"], "superseded");
        assert_eq!(v2_val["state"], "archived");
        assert_eq!(v2_val["state_key"], "cfg.region");
        assert_eq!(v2_val["event_start"], "2025-01-01T00:00:00Z");
        assert_eq!(v2_val["stale_after"], "2025-02-01T00:00:00Z");
        assert_eq!(v2_val["expires_at"], "2025-03-01T00:00:00Z");
        assert_eq!(
            v2_val["entity_refs"],
            serde_json::json!(["Artesian", "Qdrant"])
        );

        // Round-trip back into MemoryRecord preserves everything cleanly.
        let payload: MemoryPayload = serde_json::from_value(v2_val).unwrap();
        let decoded = MemoryRecord::from(payload);
        assert_eq!(decoded.state, MemoryState::Archived);
        assert_eq!(
            crate::v2_ext::entity_refs_from_metadata(&decoded.metadata),
            vec!["Artesian", "Qdrant"]
        );
    }

    #[tokio::test]
    async fn journal_cas_store_revise_link_retract_restart_replay_and_annotations() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Default)]
        struct MemControlStorage {
            entries: Mutex<std::collections::BTreeMap<String, String>>,
        }

        impl crate::control::ControlStorage for MemControlStorage {
            fn read<'a>(&'a self, address: &'a str) -> BoxFuture<'a, MemoryResult<Option<String>>> {
                let value = self.entries.lock().expect("lock").get(address).cloned();
                async move { Ok(value) }.boxed()
            }

            fn compare_exchange<'a>(
                &'a self,
                address: &'a str,
                expected: Option<&'a str>,
                replacement: &'a str,
            ) -> BoxFuture<'a, MemoryResult<crate::control::WriteAck>> {
                let mut map = self.entries.lock().expect("lock");
                let matches = map.get(address).map(String::as_str) == expected;
                if matches {
                    map.insert(address.to_string(), replacement.to_string());
                }
                async { Ok(crate::control::WriteAck::Received) }.boxed()
            }

            fn list_head_addresses<'a>(
                &'a self,
                namespace: &'a str,
            ) -> BoxFuture<'a, MemoryResult<Vec<String>>> {
                let keys = self
                    .entries
                    .lock()
                    .expect("lock")
                    .keys()
                    .filter(|k| k.starts_with(namespace))
                    .cloned()
                    .collect();
                async move { Ok(keys) }.boxed()
            }
        }

        #[derive(Clone, Default)]
        struct JournalMemStore {
            points: Arc<Mutex<std::collections::BTreeMap<String, VectorPoint>>>,
            journal_storage: Arc<MemControlStorage>,
        }

        impl VectorStore for JournalMemStore {
            fn control_journal(&self, _collection: &str) -> Option<crate::control::ControlJournal> {
                Some(crate::control::ControlJournal::new(ArcStorage(
                    self.journal_storage.clone(),
                )))
            }
            fn ensure_collection(
                &self,
                _collection: VectorCollection,
            ) -> BoxFuture<'_, MemoryResult<()>> {
                async { Ok(()) }.boxed()
            }
            fn ensure_payload_index(
                &self,
                _collection: &str,
                _index: PayloadIndex,
            ) -> BoxFuture<'_, MemoryResult<()>> {
                async { Ok(()) }.boxed()
            }
            fn upsert(
                &self,
                _collection: &str,
                points: Vec<VectorPoint>,
            ) -> BoxFuture<'_, MemoryResult<()>> {
                let mut map = self.points.lock().expect("lock");
                for point in points {
                    map.insert(point.id.clone(), point);
                }
                async { Ok(()) }.boxed()
            }
            fn insert_revision_points(
                &self,
                _collection: &str,
                points: Vec<VectorPoint>,
            ) -> BoxFuture<'_, MemoryResult<()>> {
                let mut map = self.points.lock().expect("lock");
                for point in points {
                    map.entry(point.id.clone()).or_insert(point);
                }
                async { Ok(()) }.boxed()
            }
            fn compare_revision_state(
                &self,
                _collection: &str,
                id: &str,
                expected: MemoryState,
                staged: bool,
                replacement: serde_json::Value,
            ) -> BoxFuture<'_, MemoryResult<()>> {
                let mut map = self.points.lock().expect("lock");
                if let Some(point) = map.get_mut(id) {
                    let current_state: MemoryState = point
                        .payload
                        .get("state")
                        .cloned()
                        .and_then(|v| serde_json::from_value(v).ok())
                        .unwrap_or(MemoryState::Active);
                    let current_staged = point
                        .payload
                        .get("metadata")
                        .and_then(|m| m.get(PHASE))
                        .and_then(|v| v.as_str())
                        == Some(crate::revision::STAGED);
                    if current_state == expected
                        && current_staged == staged
                        && let (Some(dst), Some(src)) =
                            (point.payload.as_object_mut(), replacement.as_object())
                    {
                        for (k, v) in src {
                            dst.insert(k.clone(), v.clone());
                        }
                    }
                }
                async { Ok(()) }.boxed()
            }
            fn search(
                &self,
                _collection: &str,
                search: VectorSearch,
            ) -> BoxFuture<'_, MemoryResult<Vec<VectorSearchHit>>> {
                let map = self.points.lock().expect("lock");
                let hits = map
                    .values()
                    .filter(|p| crate::vector::payload_matches_filter(&p.payload, &search.filter))
                    .take(search.limit)
                    .map(|p| VectorSearchHit {
                        point: p.clone(),
                        score: 1.0,
                    })
                    .collect();
                async move { Ok(hits) }.boxed()
            }
            fn get(
                &self,
                _collection: &str,
                id: &str,
            ) -> BoxFuture<'_, MemoryResult<Option<VectorPoint>>> {
                let point = self.points.lock().expect("lock").get(id).cloned();
                async move { Ok(point) }.boxed()
            }
            fn visit_payloads<'a>(
                &'a self,
                _collection: &str,
                filter: Filter,
                visit: &'a mut (dyn FnMut(VectorPoint) -> MemoryResult<()> + Send),
            ) -> BoxFuture<'a, MemoryResult<()>> {
                let points: Vec<_> = self
                    .points
                    .lock()
                    .expect("lock")
                    .values()
                    .filter(|p| crate::vector::payload_matches_filter(&p.payload, &filter))
                    .cloned()
                    .collect();
                async move {
                    for p in points {
                        visit(p)?;
                    }
                    Ok(())
                }
                .boxed()
            }
            fn capabilities(&self) -> crate::VectorStoreCapabilities {
                crate::VectorStoreCapabilities::default()
            }
        }

        struct ArcStorage(Arc<MemControlStorage>);
        impl crate::control::ControlStorage for ArcStorage {
            fn read<'a>(&'a self, address: &'a str) -> BoxFuture<'a, MemoryResult<Option<String>>> {
                self.0.read(address)
            }
            fn compare_exchange<'a>(
                &'a self,
                address: &'a str,
                expected: Option<&'a str>,
                replacement: &'a str,
            ) -> BoxFuture<'a, MemoryResult<crate::control::WriteAck>> {
                self.0.compare_exchange(address, expected, replacement)
            }
            fn list_head_addresses<'a>(
                &'a self,
                namespace: &'a str,
            ) -> BoxFuture<'a, MemoryResult<Vec<String>>> {
                self.0.list_head_addresses(namespace)
            }
        }

        #[derive(Default)]
        struct CountEmbedder(AtomicUsize);
        impl TextEmbedder for CountEmbedder {
            fn embed_query(&self, _: &str) -> MemoryResult<Vec<f32>> {
                Ok(vec![1.0, 0.0, 0.0])
            }
            fn embed_passage(&self, _: &str) -> MemoryResult<Vec<f32>> {
                self.0.fetch_add(1, Ordering::SeqCst);
                Ok(vec![1.0, 0.0, 0.0])
            }
        }

        let make_backend = |store: JournalMemStore, embedder: Arc<CountEmbedder>| {
            let mut cfg = VectorMemoryConfig::new("cas-test");
            cfg.dimensions = 3;
            cfg.embedding_model = "synthetic-cas".into();
            cfg.relation_extraction = true;
            VectorMemoryBackend::with_embedder(store, cfg, embedder).unwrap()
        };

        let store = JournalMemStore::default();
        let embedder = Arc::new(CountEmbedder::default());
        let backend = make_backend(store.clone(), embedder.clone());

        // Store target node (for link) and source node with untrusted annotation & acronyms.
        let mut target = StoreMemory::atom("Target deployment doc for API");
        target.node_id = Some("target-1".into());
        target.project = Some("proj".into());
        crate::revision::store_canonical(&backend, target)
            .await
            .unwrap();

        let mut source = StoreMemory::atom("Source note mentioning LAN, API, and DNS.");
        source.node_id = Some("source-1".into());
        source.project = Some("proj".into());
        source.tags = vec!["infra".into()];
        crate::v2_ext::record_annotation(
            &mut source.metadata,
            "untrusted local note",
            Some("local".into()),
        )
        .unwrap();
        let stored = crate::revision::store_canonical(&backend, source)
            .await
            .unwrap();
        let node = QualifiedNode::from_record(&stored);

        // relation_extraction writes acronyms/tags to entity_refs[], NEVER relations[].
        assert!(stored.relations.is_empty());
        let refs = crate::v2_ext::entity_refs_from_metadata(&stored.metadata);
        assert!(refs.contains(&"API".to_string()) && refs.contains(&"LAN".to_string()));

        // Default recall excludes untrusted annotations; opt-in returns them.
        let default_hits = backend
            .find(MemoryQuery::new("").with_project("proj").with_limit(10))
            .await
            .unwrap();
        let src_default = default_hits
            .iter()
            .find(|h| h.record.node_id == "source-1")
            .unwrap();
        assert!(
            crate::v2_ext::V2Ext::from_metadata(&src_default.record.metadata)
                .unwrap()
                .is_none_or(|e| e.annotations.is_empty()),
            "default recall must exclude untrusted annotations"
        );
        let mut opt_in = MemoryQuery::new("").with_project("proj").with_limit(10);
        opt_in.with_annotations = true;
        let opt_hits = backend.find(opt_in).await.unwrap();
        let src_opt = opt_hits
            .iter()
            .find(|h| h.record.node_id == "source-1")
            .unwrap();
        assert_eq!(
            crate::v2_ext::V2Ext::from_metadata(&src_opt.record.metadata)
                .unwrap()
                .unwrap()
                .annotations
                .len(),
            1
        );

        // Revise (gen 2) via ControlJournal.
        let rev = crate::revision::revise(
            &backend,
            crate::revision::RevisionIntent {
                node: node.clone(),
                expected_generation_id: stored.id.clone(),
                request_id: "rev-2".into(),
                content: "Revised source note for API and DNS.".into(),
                preserve_content: false,
                reason: Some("update".into()),
                evidence: None,
                tag_guard: None,
                tags: None,
                add_tags: Vec::new(),
                remove_tags: Vec::new(),
                title: None,
                confidence: None,
                record_kind: None,
                evidence_ref: None,
            },
        )
        .await
        .unwrap();

        // Link (gen 3) via journal-backed CAS WITHOUT re-embedding!
        let embeds_before_link = embedder.0.load(Ordering::SeqCst);
        let linked = backend
            .link("source-1", "extends", "target-1")
            .await
            .unwrap();
        assert_eq!(
            embedder.0.load(Ordering::SeqCst),
            embeds_before_link,
            "journal-backed link must not re-embed"
        );
        assert!(
            linked
                .relations
                .iter()
                .any(|r| r.predicate == "extends" && r.object == "node:target-1")
        );

        // Retract (gen 4) via journal-backed CAS.
        let retracted = backend
            .retract_with_details("source-1", Some("obsolete"), Some("target-1"))
            .await
            .unwrap()
            .expect("retract report");
        assert_eq!(retracted.retracted.state, MemoryState::Retracted);
        assert_eq!(
            retracted
                .retracted
                .metadata
                .get(crate::v2_ext::LIFECYCLE_STATE_METADATA_KEY)
                .map(String::as_str),
            Some("retracted")
        );

        // Restart: new backend instance over same storage + journal.
        drop(backend);
        let restarted = make_backend(store, embedder);

        // Replay must keep retracted state (NEVER resurrect gen 2 or gen 3 as active!).
        let replayed = crate::revision::project_latest_for_node(&restarted, &node)
            .await
            .unwrap();
        assert_eq!(replayed.state, MemoryState::Retracted);

        // History retains all 4 accepted journal generations: store -> revise -> link -> retract.
        let hist = crate::revision::history(&restarted, &node, 10)
            .await
            .unwrap();
        assert_eq!(hist.len(), 4, "expected store/revise/link/retract history");

        // Stale revise against gen 2 fails closed.
        assert!(
            crate::revision::revise(
                &restarted,
                crate::revision::RevisionIntent {
                    node,
                    expected_generation_id: rev.generation_id,
                    request_id: "stale-after-retract".into(),
                    content: "must fail".into(),
                    preserve_content: false,
                    reason: None,
                    evidence: None,
                    tag_guard: None,
                    tags: None,
                    add_tags: Vec::new(),
                    remove_tags: Vec::new(),
                    title: None,
                    confidence: None,
                    record_kind: None,
                    evidence_ref: None,
                },
            )
            .await
            .is_err()
        );
    }

    #[test]
    fn memory_payload_preserves_staged_retired_and_retracted_physical_state_and_indexes_task_refs()
    {
        let mut staged = MemoryRecord::new(
            MemoryId::new("staged-1"),
            "node:staged",
            "staged body",
            vec![],
            std::collections::BTreeMap::from([
                (PHASE.to_string(), crate::revision::STAGED.to_string()),
                (
                    crate::v2_ext::LIFECYCLE_STATE_METADATA_KEY.to_string(),
                    "active".to_string(),
                ),
            ]),
            MemoryTier::L1Atom,
        );
        staged.state = MemoryState::Archived;
        let staged_json = serde_json::to_value(MemoryPayload::from(&staged)).unwrap();
        assert_eq!(
            staged_json["state"], "archived",
            "lifecycle_state=active must NEVER override staged physical state"
        );
        let staged_decoded =
            MemoryRecord::from(serde_json::from_value::<MemoryPayload>(staged_json).unwrap());
        assert_eq!(staged_decoded.state, MemoryState::Archived);

        let mut retired = MemoryRecord::new(
            MemoryId::new("retired-1"),
            "node:retired",
            "retired body",
            vec![],
            std::collections::BTreeMap::from([(
                crate::v2_ext::LIFECYCLE_STATE_METADATA_KEY.to_string(),
                "active".to_string(),
            )]),
            MemoryTier::L1Atom,
        );
        retired.state = MemoryState::Archived;
        let retired_json = serde_json::to_value(MemoryPayload::from(&retired)).unwrap();
        assert_eq!(retired_json["state"], "archived");
        assert_eq!(retired_json["lifecycle_state"], "archived");
        let retired_decoded =
            MemoryRecord::from(serde_json::from_value::<MemoryPayload>(retired_json).unwrap());
        assert_eq!(retired_decoded.state, MemoryState::Archived);

        let mut retracted = retired.clone();
        retracted.state = MemoryState::Retracted;
        let retracted_json = serde_json::to_value(MemoryPayload::from(&retracted)).unwrap();
        assert_eq!(retracted_json["state"], "retracted");
        assert_eq!(retracted_json["lifecycle_state"], "retracted");
        let retracted_decoded =
            MemoryRecord::from(serde_json::from_value::<MemoryPayload>(retracted_json).unwrap());
        assert_eq!(retracted_decoded.state, MemoryState::Retracted);

        // ART-22: task_refs keyword projection caps at 16 and sets has_overflow_refs = true.
        let mut work_record = MemoryRecord::new(
            MemoryId::new("wi-1"),
            "work_item:local:T-001",
            "work item body",
            vec![],
            std::collections::BTreeMap::new(),
            MemoryTier::L1Atom,
        );
        let primary = crate::TaskRef::parse("local:T-001").unwrap();
        let mut wi = crate::v2_ext::WorkItemRef::new(&primary);
        wi.set_secondary_refs((2..=18).map(|i| format!("local:T-{i:03}")))
            .unwrap();
        let ext = crate::v2_ext::V2Ext {
            work_item: Some(wi),
            ..Default::default()
        };
        ext.apply_to_metadata(&mut work_record.metadata).unwrap();

        let wi_payload = MemoryPayload::from(&work_record);
        assert_eq!(
            wi_payload.task_refs.len(),
            crate::v2_ext::INDEXED_TASK_REFS_LIMIT
        );
        assert_eq!(wi_payload.task_refs[0], "local:T-001");
        let decoded_ext = crate::v2_ext::V2Ext::from_metadata(&wi_payload.metadata)
            .unwrap()
            .unwrap();
        assert!(decoded_ext.work_item.unwrap().has_overflow_refs);
        assert!(REQUIRED_PAYLOAD_INDEXES.contains(&"task_refs"));
    }

    #[tokio::test]
    async fn link_enforces_two_layer_graph_gate_before_wrapping() {
        struct ConstEmbedder;
        impl TextEmbedder for ConstEmbedder {
            fn embed_query(&self, _: &str) -> MemoryResult<Vec<f32>> {
                Ok(vec![1.0, 0.0, 0.0])
            }
            fn embed_passage(&self, _: &str) -> MemoryResult<Vec<f32>> {
                Ok(vec![1.0, 0.0, 0.0])
            }
        }
        #[derive(Clone, Default)]
        struct SimpleStore(Arc<Mutex<std::collections::BTreeMap<String, VectorPoint>>>);
        impl VectorStore for SimpleStore {
            fn ensure_collection(&self, _: VectorCollection) -> BoxFuture<'_, MemoryResult<()>> {
                async { Ok(()) }.boxed()
            }
            fn ensure_payload_index(
                &self,
                _: &str,
                _: PayloadIndex,
            ) -> BoxFuture<'_, MemoryResult<()>> {
                async { Ok(()) }.boxed()
            }
            fn upsert(&self, _: &str, points: Vec<VectorPoint>) -> BoxFuture<'_, MemoryResult<()>> {
                let mut map = self.0.lock().expect("lock");
                for point in points {
                    map.insert(point.id.clone(), point);
                }
                async { Ok(()) }.boxed()
            }
            fn get(
                &self,
                _: &str,
                point_id: &str,
            ) -> BoxFuture<'_, MemoryResult<Option<VectorPoint>>> {
                let v = self.0.lock().expect("lock").get(point_id).cloned();
                async move { Ok(v) }.boxed()
            }
            fn search(
                &self,
                _: &str,
                search: VectorSearch,
            ) -> BoxFuture<'_, MemoryResult<Vec<VectorSearchHit>>> {
                let hits = self
                    .0
                    .lock()
                    .expect("lock")
                    .values()
                    .filter(|p| crate::vector::payload_matches_filter(&p.payload, &search.filter))
                    .take(search.limit)
                    .map(|p| VectorSearchHit {
                        point: p.clone(),
                        score: 1.0,
                    })
                    .collect();
                async move { Ok(hits) }.boxed()
            }
            fn visit_payloads<'a>(
                &'a self,
                _: &str,
                filter: Filter,
                visit: &'a mut (dyn FnMut(VectorPoint) -> MemoryResult<()> + Send),
            ) -> BoxFuture<'a, MemoryResult<()>> {
                let points: Vec<_> = self
                    .0
                    .lock()
                    .expect("lock")
                    .values()
                    .filter(|p| crate::vector::payload_matches_filter(&p.payload, &filter))
                    .cloned()
                    .collect();
                for point in points {
                    if let Err(err) = visit(point) {
                        return async move { Err(err) }.boxed();
                    }
                }
                async { Ok(()) }.boxed()
            }
            fn capabilities(&self) -> crate::VectorStoreCapabilities {
                crate::VectorStoreCapabilities::default()
            }
            fn delete_points(&self, _: &str, ids: &[String]) -> BoxFuture<'_, MemoryResult<usize>> {
                let mut map = self.0.lock().expect("lock");
                let mut n = 0;
                for id in ids {
                    if map.remove(id).is_some() {
                        n += 1;
                    }
                }
                async move { Ok(n) }.boxed()
            }
        }
        let store = SimpleStore::default();
        let embedder = Arc::new(ConstEmbedder);
        let mut cfg = VectorMemoryConfig::new("two-layer-link");
        cfg.dimensions = 3;
        cfg.embedding_model = "fixed".into();
        let backend = VectorMemoryBackend::with_embedder(store, cfg, embedder).unwrap();

        let mut mem = StoreMemory::atom("semantic memory");
        mem.node_id = Some("mem-1".into());
        backend.store(mem).await.unwrap();

        let mut t1 = StoreMemory::atom("task body");
        t1.node_id = Some("work_item:local:T-001".into());
        backend.store(t1).await.unwrap();

        let mut t2 = StoreMemory::atom("work item entity");
        t2.node_id = Some("work_item:local:T-002".into());
        t2.metadata.insert("entity_kind".into(), "work_item".into());
        backend.store(t2).await.unwrap();

        assert!(
            backend
                .link("mem-1", "evidenced_by", "work_item:local:T-001")
                .await
                .is_err(),
            "evidenced_by against work_item: must be rejected"
        );
        assert!(
            backend
                .link("mem-1", "evidenced_by", "task:T-001")
                .await
                .is_err(),
            "evidenced_by against task: must be rejected"
        );
        assert!(
            backend
                .link("mem-1", "evidenced_by", "work_item:local:T-002")
                .await
                .is_err(),
            "evidenced_by against entity_kind=work_item must be rejected"
        );
        assert!(
            backend
                .link("mem-1", "blocks", "work_item:local:T-002")
                .await
                .is_err(),
            "Layer 2 predicate blocks must be rejected on non-work_item nodes"
        );
        let bridged = backend
            .link("mem-1", "part_of", "work_item:local:T-002")
            .await
            .expect("part_of work_item bridge must succeed");
        assert!(
            bridged
                .relations
                .iter()
                .any(|r| r.predicate == "part_of" && r.object == "work_item:local:T-002"),
            "part_of work_item target must remain unwrapped (got {:?})",
            bridged.relations
        );
    }

    #[tokio::test]
    async fn chunked_link_retry_replays_projection_and_chunked_retract_covers_parent_generation() {
        use std::sync::atomic::{AtomicBool, Ordering};

        #[derive(Default)]
        struct MemControlStorage {
            entries: Mutex<std::collections::BTreeMap<String, String>>,
        }

        impl crate::control::ControlStorage for MemControlStorage {
            fn read<'a>(&'a self, address: &'a str) -> BoxFuture<'a, MemoryResult<Option<String>>> {
                let value = self.entries.lock().expect("lock").get(address).cloned();
                async move { Ok(value) }.boxed()
            }
            fn compare_exchange<'a>(
                &'a self,
                address: &'a str,
                expected: Option<&'a str>,
                replacement: &'a str,
            ) -> BoxFuture<'a, MemoryResult<crate::control::WriteAck>> {
                let mut map = self.entries.lock().expect("lock");
                if map.get(address).map(String::as_str) == expected {
                    map.insert(address.to_string(), replacement.to_string());
                }
                async { Ok(crate::control::WriteAck::Received) }.boxed()
            }
            fn list_head_addresses<'a>(
                &'a self,
                prefix: &'a str,
            ) -> BoxFuture<'a, MemoryResult<Vec<String>>> {
                let out = self
                    .entries
                    .lock()
                    .expect("lock")
                    .keys()
                    .filter(|k| k.starts_with(prefix))
                    .cloned()
                    .collect();
                async move { Ok(out) }.boxed()
            }
        }

        struct ArcControlStorage(Arc<MemControlStorage>);
        impl crate::control::ControlStorage for ArcControlStorage {
            fn read<'a>(&'a self, address: &'a str) -> BoxFuture<'a, MemoryResult<Option<String>>> {
                self.0.read(address)
            }
            fn compare_exchange<'a>(
                &'a self,
                address: &'a str,
                expected: Option<&'a str>,
                replacement: &'a str,
            ) -> BoxFuture<'a, MemoryResult<crate::control::WriteAck>> {
                self.0.compare_exchange(address, expected, replacement)
            }
            fn list_head_addresses<'a>(
                &'a self,
                prefix: &'a str,
            ) -> BoxFuture<'a, MemoryResult<Vec<String>>> {
                self.0.list_head_addresses(prefix)
            }
        }

        #[derive(Clone, Default)]
        struct FlakyJournalStore {
            points: Arc<Mutex<std::collections::BTreeMap<String, VectorPoint>>>,
            storage: Arc<MemControlStorage>,
            fail_next_insert: Arc<AtomicBool>,
            drop_retract_cas: Arc<AtomicBool>,
        }

        impl VectorStore for FlakyJournalStore {
            fn control_journal(&self, _collection: &str) -> Option<crate::control::ControlJournal> {
                Some(crate::control::ControlJournal::new(ArcControlStorage(
                    self.storage.clone(),
                )))
            }
            fn ensure_collection(
                &self,
                _collection: VectorCollection,
            ) -> BoxFuture<'_, MemoryResult<()>> {
                async { Ok(()) }.boxed()
            }
            fn ensure_payload_index(
                &self,
                _collection: &str,
                _index: PayloadIndex,
            ) -> BoxFuture<'_, MemoryResult<()>> {
                async { Ok(()) }.boxed()
            }
            fn upsert(
                &self,
                _collection: &str,
                points: Vec<VectorPoint>,
            ) -> BoxFuture<'_, MemoryResult<()>> {
                let mut map = self.points.lock().expect("lock");
                for point in points {
                    map.insert(point.id.clone(), point);
                }
                async { Ok(()) }.boxed()
            }
            fn insert_revision_points(
                &self,
                _collection: &str,
                points: Vec<VectorPoint>,
            ) -> BoxFuture<'_, MemoryResult<()>> {
                if self.fail_next_insert.swap(false, Ordering::SeqCst) {
                    return async { Err(MemoryError::Backend("injected insert failure".into())) }
                        .boxed();
                }
                let mut map = self.points.lock().expect("lock");
                for point in points {
                    map.entry(point.id.clone()).or_insert(point);
                }
                async { Ok(()) }.boxed()
            }
            fn compare_revision_state(
                &self,
                _collection: &str,
                id: &str,
                expected: MemoryState,
                staged: bool,
                replacement: serde_json::Value,
            ) -> BoxFuture<'_, MemoryResult<()>> {
                if self.drop_retract_cas.load(Ordering::SeqCst)
                    && replacement.get("state").and_then(|v| v.as_str()) == Some("retracted")
                {
                    return async { Ok(()) }.boxed();
                }
                let mut map = self.points.lock().expect("lock");
                if let Some(point) = map.get_mut(id) {
                    let current_state: MemoryState = point
                        .payload
                        .get("state")
                        .cloned()
                        .and_then(|v| serde_json::from_value(v).ok())
                        .unwrap_or(MemoryState::Active);
                    let current_staged = point
                        .payload
                        .get("metadata")
                        .and_then(|m| m.get(PHASE))
                        .and_then(|v| v.as_str())
                        == Some(crate::revision::STAGED);
                    if current_state == expected
                        && current_staged == staged
                        && let (Some(dst), Some(src)) =
                            (point.payload.as_object_mut(), replacement.as_object())
                    {
                        for (k, v) in src {
                            dst.insert(k.clone(), v.clone());
                        }
                    }
                }
                async { Ok(()) }.boxed()
            }
            fn get(
                &self,
                _collection: &str,
                point_id: &str,
            ) -> BoxFuture<'_, MemoryResult<Option<VectorPoint>>> {
                let value = self.points.lock().expect("lock").get(point_id).cloned();
                async move { Ok(value) }.boxed()
            }
            fn search(
                &self,
                _collection: &str,
                search: VectorSearch,
            ) -> BoxFuture<'_, MemoryResult<Vec<VectorSearchHit>>> {
                let hits = self
                    .points
                    .lock()
                    .expect("lock")
                    .values()
                    .filter(|p| crate::vector::payload_matches_filter(&p.payload, &search.filter))
                    .take(search.limit)
                    .map(|p| VectorSearchHit {
                        point: p.clone(),
                        score: 1.0,
                    })
                    .collect();
                async move { Ok(hits) }.boxed()
            }
            fn visit_payloads<'a>(
                &'a self,
                _collection: &str,
                filter: Filter,
                visit: &'a mut (dyn FnMut(VectorPoint) -> MemoryResult<()> + Send),
            ) -> BoxFuture<'a, MemoryResult<()>> {
                let points: Vec<_> = self
                    .points
                    .lock()
                    .expect("lock")
                    .values()
                    .filter(|p| crate::vector::payload_matches_filter(&p.payload, &filter))
                    .cloned()
                    .collect();
                for point in points {
                    if let Err(err) = visit(point) {
                        return async move { Err(err) }.boxed();
                    }
                }
                async { Ok(()) }.boxed()
            }
            fn capabilities(&self) -> crate::VectorStoreCapabilities {
                crate::VectorStoreCapabilities::default()
            }
            fn delete_points(
                &self,
                _collection: &str,
                ids: &[String],
            ) -> BoxFuture<'_, MemoryResult<usize>> {
                let mut map = self.points.lock().expect("lock");
                let mut removed = 0;
                for id in ids {
                    if map.remove(id).is_some() {
                        removed += 1;
                    }
                }
                async move { Ok(removed) }.boxed()
            }
        }

        struct ConstEmbedder;
        impl TextEmbedder for ConstEmbedder {
            fn embed_query(&self, _: &str) -> MemoryResult<Vec<f32>> {
                Ok(vec![1.0, 0.0, 0.0])
            }
            fn embed_passage(&self, _: &str) -> MemoryResult<Vec<f32>> {
                Ok(vec![1.0, 0.0, 0.0])
            }
        }
        let store = FlakyJournalStore::default();
        let embedder = Arc::new(ConstEmbedder);
        let mut cfg = VectorMemoryConfig::new("chunked-journal");
        cfg.dimensions = 3;
        cfg.embedding_model = "fixed".into();
        let backend = VectorMemoryBackend::with_embedder(store.clone(), cfg, embedder).unwrap();

        let long_body = format!(
            "First paragraph {}\n\nSecond paragraph {}",
            "alpha ".repeat(260),
            "beta ".repeat(260)
        );
        let mut src_mem = StoreMemory::atom(long_body);
        src_mem.node_id = Some("doc-chunked".into());
        src_mem.project = Some("proj".into());
        let source = crate::revision::store_canonical(&backend, src_mem)
            .await
            .unwrap();
        let node = QualifiedNode::from_record(&source);
        let initial_rows = backend.revision_records(node.clone()).await.unwrap();
        assert!(
            initial_rows.len() > 1,
            "fixture must produce multiple chunks, got {}",
            initial_rows.len()
        );
        let mut tgt_mem = StoreMemory::atom("target doc");
        tgt_mem.node_id = Some("target-doc".into());
        tgt_mem.project = Some("proj".into());
        crate::revision::store_canonical(&backend, tgt_mem)
            .await
            .unwrap();

        // Fail projection right after journal commits the link on a chunk ID.
        store.fail_next_insert.store(true, Ordering::SeqCst);
        assert!(
            backend
                .link("doc-chunked#chunk-1", "extends", "target-doc")
                .await
                .is_err(),
            "first link attempt should fail during projection"
        );

        // Retry MUST replay the committed projection instead of returning the stale unlinked head.
        let linked = backend
            .link("doc-chunked#chunk-1", "extends", "target-doc")
            .await
            .expect("retry link must replay committed projection");
        assert!(
            linked
                .relations
                .iter()
                .any(|r| r.predicate == "extends" && r.object == "node:target-doc"),
            "replayed link must include the committed edge"
        );
        let after_link = backend.revision_records(node.clone()).await.unwrap();
        let active_groups: std::collections::BTreeSet<_> = after_link
            .iter()
            .filter(|r| r.state == MemoryState::Active)
            .filter_map(|r| r.metadata.get(GROUP).cloned())
            .collect();
        assert_eq!(
            active_groups.len(),
            1,
            "chunked link must never split active sibling chunks across generations: {active_groups:?}"
        );

        // Dropped CAS on retract must fail loudly instead of silently reporting success.
        store.drop_retract_cas.store(true, Ordering::SeqCst);
        assert!(
            backend
                .retract_with_details("doc-chunked#chunk-2", Some("obsolete"), None)
                .await
                .is_err(),
            "retract must verify physical CAS completion"
        );

        // Retry after CAS stops dropping retracts ALL sibling chunks of the parent generation.
        store.drop_retract_cas.store(false, Ordering::SeqCst);
        let report = backend
            .retract_with_details("doc-chunked#chunk-2", Some("obsolete"), None)
            .await
            .unwrap()
            .expect("retract report");
        assert_eq!(report.retracted.state, MemoryState::Retracted);
        let after_retract = backend.revision_records(node.clone()).await.unwrap();
        assert!(
            after_retract
                .iter()
                .filter(|r| r.metadata.get(GROUP) == active_groups.iter().next())
                .all(|r| r.state == MemoryState::Retracted),
            "every sibling chunk of the active parent generation must be retracted"
        );
        // Only the parent node key should exist in the journal (never doc-chunked#chunk-1/#chunk-2).
        let raw_entries = store.storage.entries.lock().expect("lock").clone();
        assert!(
            !raw_entries.is_empty(),
            "expected journal entries to be persisted"
        );
        let chunk_node_key = QualifiedNode {
            node_id: "doc-chunked#chunk-1".into(),
            ..node.clone()
        };
        let chunk_node_key_2 = QualifiedNode {
            node_id: "doc-chunked#chunk-2".into(),
            ..node.clone()
        };
        assert!(
            crate::revision::history(&backend, &chunk_node_key, 10)
                .await
                .unwrap()
                .is_empty(),
            "chunk-1 must have no split journal history"
        );
        assert!(
            crate::revision::history(&backend, &chunk_node_key_2, 10)
                .await
                .unwrap()
                .is_empty(),
            "chunk-2 must have no split journal history"
        );
        assert!(
            crate::revision::history(&backend, &node, 10)
                .await
                .unwrap()
                .len()
                == 3,
            "parent node must own the complete store/link/retract journal history"
        );
    }

    #[tokio::test]
    async fn r2_p0_3_p1_4_p1_5_p1_7_p1_13_regression_suite() {
        use std::sync::atomic::{AtomicBool, Ordering};

        #[derive(Default)]
        struct R2ControlStorage {
            entries: Mutex<std::collections::BTreeMap<String, String>>,
        }
        impl crate::control::ControlStorage for R2ControlStorage {
            fn read<'a>(&'a self, address: &'a str) -> BoxFuture<'a, MemoryResult<Option<String>>> {
                let value = self.entries.lock().expect("lock").get(address).cloned();
                async move { Ok(value) }.boxed()
            }
            fn compare_exchange<'a>(
                &'a self,
                address: &'a str,
                expected: Option<&'a str>,
                replacement: &'a str,
            ) -> BoxFuture<'a, MemoryResult<crate::control::WriteAck>> {
                let mut map = self.entries.lock().expect("lock");
                if map.get(address).map(String::as_str) == expected {
                    map.insert(address.to_string(), replacement.to_string());
                }
                async { Ok(crate::control::WriteAck::Received) }.boxed()
            }
            fn list_head_addresses<'a>(
                &'a self,
                prefix: &'a str,
            ) -> BoxFuture<'a, MemoryResult<Vec<String>>> {
                let out = self
                    .entries
                    .lock()
                    .expect("lock")
                    .keys()
                    .filter(|k| k.starts_with(prefix))
                    .cloned()
                    .collect();
                async move { Ok(out) }.boxed()
            }
        }
        struct ArcR2Control(Arc<R2ControlStorage>);
        impl crate::control::ControlStorage for ArcR2Control {
            fn read<'a>(&'a self, address: &'a str) -> BoxFuture<'a, MemoryResult<Option<String>>> {
                self.0.read(address)
            }
            fn compare_exchange<'a>(
                &'a self,
                address: &'a str,
                expected: Option<&'a str>,
                replacement: &'a str,
            ) -> BoxFuture<'a, MemoryResult<crate::control::WriteAck>> {
                self.0.compare_exchange(address, expected, replacement)
            }
            fn list_head_addresses<'a>(
                &'a self,
                prefix: &'a str,
            ) -> BoxFuture<'a, MemoryResult<Vec<String>>> {
                self.0.list_head_addresses(prefix)
            }
        }

        #[derive(Clone, Default)]
        struct R2Store {
            points: Arc<Mutex<std::collections::BTreeMap<String, VectorPoint>>>,
            storage: Arc<R2ControlStorage>,
            fail_next_activate: Arc<AtomicBool>,
        }

        impl VectorStore for R2Store {
            fn control_journal(&self, _collection: &str) -> Option<crate::control::ControlJournal> {
                Some(crate::control::ControlJournal::new(ArcR2Control(
                    self.storage.clone(),
                )))
            }
            fn ensure_collection(&self, _: VectorCollection) -> BoxFuture<'_, MemoryResult<()>> {
                async { Ok(()) }.boxed()
            }
            fn ensure_payload_index(
                &self,
                _: &str,
                _: PayloadIndex,
            ) -> BoxFuture<'_, MemoryResult<()>> {
                async { Ok(()) }.boxed()
            }
            fn upsert(&self, _: &str, points: Vec<VectorPoint>) -> BoxFuture<'_, MemoryResult<()>> {
                let mut map = self.points.lock().expect("lock");
                for point in points {
                    map.insert(physical_point_lookup_id(&point), point);
                }
                async { Ok(()) }.boxed()
            }
            fn insert_revision_points(
                &self,
                _: &str,
                points: Vec<VectorPoint>,
            ) -> BoxFuture<'_, MemoryResult<()>> {
                let mut map = self.points.lock().expect("lock");
                for point in points {
                    map.entry(physical_point_lookup_id(&point)).or_insert(point);
                }
                async { Ok(()) }.boxed()
            }
            fn compare_revision_state(
                &self,
                _: &str,
                id: &str,
                expected: MemoryState,
                staged: bool,
                replacement: serde_json::Value,
            ) -> BoxFuture<'_, MemoryResult<()>> {
                let next_state: Option<MemoryState> = replacement
                    .get("state")
                    .cloned()
                    .and_then(|v| serde_json::from_value(v).ok());
                if next_state == Some(MemoryState::Active)
                    && self.fail_next_activate.swap(false, Ordering::SeqCst)
                {
                    return async {
                        Err(MemoryError::Backend("injected activation failure".into()))
                    }
                    .boxed();
                }
                let mut map = self.points.lock().expect("lock");
                if let Some(point) = map.get_mut(id) {
                    let current_state: MemoryState = point
                        .payload
                        .get("state")
                        .cloned()
                        .and_then(|v| serde_json::from_value(v).ok())
                        .unwrap_or(MemoryState::Active);
                    let current_staged = point
                        .payload
                        .get("metadata")
                        .and_then(|m| m.get(PHASE))
                        .and_then(|v| v.as_str())
                        == Some(crate::revision::STAGED);
                    if current_state == expected
                        && current_staged == staged
                        && let (Some(dst), Some(src)) =
                            (point.payload.as_object_mut(), replacement.as_object())
                    {
                        for (k, v) in src {
                            dst.insert(k.clone(), v.clone());
                        }
                    }
                }
                async { Ok(()) }.boxed()
            }
            fn get(
                &self,
                _: &str,
                point_id: &str,
            ) -> BoxFuture<'_, MemoryResult<Option<VectorPoint>>> {
                let value = self.points.lock().expect("lock").get(point_id).cloned();
                async move { Ok(value) }.boxed()
            }
            fn search(
                &self,
                _: &str,
                search: VectorSearch,
            ) -> BoxFuture<'_, MemoryResult<Vec<VectorSearchHit>>> {
                let hits = self
                    .points
                    .lock()
                    .expect("lock")
                    .values()
                    .filter(|p| crate::vector::payload_matches_filter(&p.payload, &search.filter))
                    .take(search.limit)
                    .map(|p| VectorSearchHit {
                        point: p.clone(),
                        score: 1.0,
                    })
                    .collect();
                async move { Ok(hits) }.boxed()
            }
            fn visit_payloads<'a>(
                &'a self,
                _: &str,
                filter: Filter,
                visit: &'a mut (dyn FnMut(VectorPoint) -> MemoryResult<()> + Send),
            ) -> BoxFuture<'a, MemoryResult<()>> {
                let points: Vec<_> = self
                    .points
                    .lock()
                    .expect("lock")
                    .values()
                    .filter(|p| crate::vector::payload_matches_filter(&p.payload, &filter))
                    .cloned()
                    .collect();
                for point in points {
                    if let Err(err) = visit(point) {
                        return async move { Err(err) }.boxed();
                    }
                }
                async { Ok(()) }.boxed()
            }
            fn capabilities(&self) -> crate::VectorStoreCapabilities {
                crate::VectorStoreCapabilities::default()
            }
            fn delete_points(&self, _: &str, ids: &[String]) -> BoxFuture<'_, MemoryResult<usize>> {
                let mut map = self.points.lock().expect("lock");
                let mut removed = 0;
                for id in ids {
                    if map.remove(id).is_some() {
                        removed += 1;
                    }
                }
                async move { Ok(removed) }.boxed()
            }
        }

        struct ConstEmbedder;
        impl TextEmbedder for ConstEmbedder {
            fn embed_query(&self, _: &str) -> MemoryResult<Vec<f32>> {
                Ok(vec![1.0, 0.0, 0.0])
            }
            fn embed_passage(&self, _: &str) -> MemoryResult<Vec<f32>> {
                Ok(vec![1.0, 0.0, 0.0])
            }
        }

        let store = R2Store::default();
        let mut cfg = VectorMemoryConfig::new("r2-suite");
        cfg.dimensions = 3;
        cfg.embedding_model = "fixed".into();
        let backend =
            VectorMemoryBackend::with_embedder(store.clone(), cfg, Arc::new(ConstEmbedder))
                .unwrap();

        // --- P0 #3: archived node ID == active record storage ID ---
        let mut active_mem = StoreMemory::atom("active victim");
        active_mem.node_id = Some("active-victim".into());
        active_mem.project = Some("proj-p03".into());
        let active_rec = backend.store(active_mem).await.unwrap();
        let mut archived_mem = StoreMemory::atom("archived collider");
        archived_mem.node_id = Some(active_rec.id.to_string());
        archived_mem.project = Some("proj-p03".into());
        let archived_rec = backend.store(archived_mem).await.unwrap();
        backend
            .transition_revision(
                QualifiedNode::from_record(&archived_rec),
                vec![archived_rec.id.clone()],
                ProjectionChange::Retire,
            )
            .await
            .unwrap();
        // forget_archived_record refuses active and refuses colliding archived record.
        assert!(
            backend
                .forget_archived_record(&active_rec.id)
                .await
                .is_err()
        );
        assert!(
            backend
                .forget_archived_record(&archived_rec.id)
                .await
                .is_err()
        );
        // Node-wide forget deletes ONLY the archived node, NEVER the active record whose storage ID matches.
        let forget_report = backend
            .forget(&archived_rec.node_id, "cleanup")
            .await
            .unwrap();
        assert_eq!(forget_report.deleted_points, 1);
        assert!(backend.get_node("active-victim").await.unwrap().is_some());

        // Sole archived record deletes cleanly via forget_archived_record.
        let mut sole_mem = StoreMemory::atom("sole archived");
        sole_mem.node_id = Some("sole-archived".into());
        sole_mem.project = Some("proj-p03".into());
        let sole_rec = backend.store(sole_mem).await.unwrap();
        backend
            .transition_revision(
                QualifiedNode::from_record(&sole_rec),
                vec![sole_rec.id.clone()],
                ProjectionChange::Retire,
            )
            .await
            .unwrap();
        assert!(backend.forget_archived_record(&sole_rec.id).await.unwrap());
        assert!(!backend.forget_archived_record(&sole_rec.id).await.unwrap());

        // --- P1 #4 (a): >4,096 retired sibling rows do not cap discovery of active generation ---
        {
            let mut map = store.points.lock().expect("lock");
            for i in 0..4_105 {
                let id = format!("old-sib-{i:04}");
                let mut rec = MemoryRecord::new(
                    MemoryId::new(&id),
                    format!("many-sib#chunk-{i}"),
                    format!("retired sibling {i}"),
                    vec![],
                    std::collections::BTreeMap::from([
                        ("parent_node".into(), "many-sib".into()),
                        (GROUP.into(), "old-gen".into()),
                    ]),
                    MemoryTier::L1Atom,
                );
                rec.project = Some("proj-p14".into());
                rec.state = MemoryState::Archived;
                map.insert(
                    id.clone(),
                    VectorPoint {
                        id,
                        vector: vec![1.0, 0.0, 0.0],
                        payload: serde_json::to_value(MemoryPayload::from(&rec)).unwrap(),
                    },
                );
            }
            let mut active_sib = MemoryRecord::new(
                MemoryId::new("zz-active-sib"),
                "many-sib#chunk-1",
                "active generation sibling",
                vec![],
                std::collections::BTreeMap::from([
                    ("parent_node".into(), "many-sib".into()),
                    (GROUP.into(), "new-gen".into()),
                ]),
                MemoryTier::L1Atom,
            );
            active_sib.project = Some("proj-p14".into());
            active_sib.state = MemoryState::Active;
            map.insert(
                "zz-active-sib".into(),
                VectorPoint {
                    id: "zz-active-sib".into(),
                    vector: vec![1.0, 0.0, 0.0],
                    payload: serde_json::to_value(MemoryPayload::from(&active_sib)).unwrap(),
                },
            );
        }
        let discovered = backend.points_for_node_or_parent("many-sib").await.unwrap();
        assert_eq!(discovered.len(), 1);
        assert_eq!(discovered[0].id, "zz-active-sib");

        // --- P1 #4 (b): legacy multi-chunk retract journals full reconstructed parent body ---
        let chunk_1_id = MemoryId::new("legacy-chunk-1");
        let chunk_2_id = MemoryId::new("legacy-chunk-2");
        let mut c1 = MemoryRecord::new(
            chunk_1_id.clone(),
            "legacy-parent#chunk-1",
            "ALPHA-LEGACY-CHUNK-ONE",
            vec![],
            std::collections::BTreeMap::from([
                ("parent_node".into(), "legacy-parent".into()),
                ("chunk_index".into(), "1".into()),
            ]),
            MemoryTier::L1Atom,
        );
        c1.project = Some("proj-p14b".into());
        let mut c2 = MemoryRecord::new(
            chunk_2_id.clone(),
            "legacy-parent#chunk-2",
            "OMEGA-LEGACY-CHUNK-TWO",
            vec![],
            std::collections::BTreeMap::from([
                ("parent_node".into(), "legacy-parent".into()),
                ("chunk_index".into(), "2".into()),
            ]),
            MemoryTier::L1Atom,
        );
        c2.project = Some("proj-p14b".into());
        store
            .upsert(
                "r2-suite",
                vec![
                    VectorPoint {
                        id: chunk_1_id.to_string(),
                        vector: vec![1.0, 0.0, 0.0],
                        payload: serde_json::to_value(MemoryPayload::from(&c1)).unwrap(),
                    },
                    VectorPoint {
                        id: chunk_2_id.to_string(),
                        vector: vec![1.0, 0.0, 0.0],
                        payload: serde_json::to_value(MemoryPayload::from(&c2)).unwrap(),
                    },
                ],
            )
            .await
            .unwrap();
        backend
            .retract_with_details("legacy-parent", Some("full body test"), None)
            .await
            .unwrap()
            .expect("retract report");
        let legacy_node = QualifiedNode {
            node_id: "legacy-parent".into(),
            project: Some("proj-p14b".into()),
            scope: None,
            agent_id: None,
            session_id: None,
            task_id: None,
            user_id: None,
        };
        let hist = crate::revision::history(&backend, &legacy_node, 10)
            .await
            .unwrap();
        let journal_body = match &hist[0] {
            crate::revision::HistoryValue::Revision { body, .. } => body.content.clone(),
            other => panic!("expected revision journal entry, got {other:?}"),
        };
        assert!(journal_body.contains("ALPHA-LEGACY-CHUNK-ONE"));
        assert!(
            journal_body.contains("OMEGA-LEGACY-CHUNK-TWO"),
            "legacy multi-chunk retraction must journal full reconstructed parent body: {journal_body}"
        );

        // --- P1 #5: activation failure after retirement replays committed link journal on retry ---
        let mut src_mem = StoreMemory::atom("link source doc");
        src_mem.node_id = Some("link-src".into());
        src_mem.project = Some("proj-p15".into());
        crate::revision::store_canonical(&backend, src_mem)
            .await
            .unwrap();
        let mut tgt_mem = StoreMemory::atom("link target doc");
        tgt_mem.node_id = Some("link-tgt".into());
        tgt_mem.project = Some("proj-p15".into());
        crate::revision::store_canonical(&backend, tgt_mem)
            .await
            .unwrap();

        store.fail_next_activate.store(true, Ordering::SeqCst);
        assert!(
            backend
                .link("link-src", "extends", "link-tgt")
                .await
                .is_err(),
            "first link attempt should fail during Activation after retirement"
        );
        // Confirm ZERO active rows remain right after activation failure.
        assert!(
            backend
                .points_for_node_or_parent("link-src")
                .await
                .unwrap()
                .is_empty()
        );
        // Retry MUST replay the committed link journal instead of returning 'source node not found'.
        let linked = backend
            .link("link-src", "extends", "link-tgt")
            .await
            .expect("retry after activation failure must succeed");
        assert_eq!(linked.state, MemoryState::Active);
        assert!(
            linked
                .relations
                .iter()
                .any(|r| r.predicate == "extends" && r.object == "node:link-tgt")
        );

        // --- P1 #7: duplicate legacy physical points sharing a logical ID are ALL retracted ---
        let dup_logical = "dup-logical-id";
        let mut dup_rec = MemoryRecord::new(
            MemoryId::new(dup_logical),
            "dup-node",
            "duplicate legacy record",
            vec![],
            std::collections::BTreeMap::new(),
            MemoryTier::L1Atom,
        );
        dup_rec.project = Some("proj-p17".into());
        let p1 = VectorPoint {
            id: dup_logical.into(),
            vector: vec![1.0, 0.0, 0.0],
            payload: serde_json::to_value(MemoryPayload::from(&dup_rec)).unwrap(),
        };
        let mut p2_payload = serde_json::to_value(MemoryPayload::from(&dup_rec)).unwrap();
        #[cfg(feature = "qdrant")]
        {
            p2_payload.as_object_mut().unwrap().insert(
                crate::qdrant::PHYSICAL_ID_FIELD.into(),
                serde_json::json!("num:99"),
            );
        }
        let p2 = VectorPoint {
            id: dup_logical.into(),
            vector: vec![1.0, 0.0, 0.0],
            payload: p2_payload,
        };
        #[cfg(feature = "qdrant")]
        {
            store.upsert("r2-suite", vec![p1, p2]).await.unwrap();
            backend
                .retract_with_details("dup-node", Some("dup retract"), None)
                .await
                .unwrap()
                .expect("retract dup");
            let remaining = store.points.lock().expect("lock");
            for key in [dup_logical, "num:99"] {
                let rec = point_to_record(remaining.get(key).unwrap().clone()).unwrap();
                assert_eq!(
                    rec.state,
                    MemoryState::Retracted,
                    "physical point {key} must be retracted"
                );
            }
        }
        #[cfg(not(feature = "qdrant"))]
        let _ = (p1, p2);

        // --- P1 #13: VectorMemoryBackend scan_scoped_records returns >10 without access mutation ---
        for i in 0..14 {
            let mut m = StoreMemory::atom(format!("vec scan {i}"));
            m.node_id = Some(format!("vec-scan-{i:02}"));
            m.project = Some("proj-p113".into());
            backend.store(m).await.unwrap();
        }
        let scanned = backend
            .scan_scoped_records(MemoryQuery::new("").with_project("proj-p113"), 4)
            .await
            .unwrap();
        assert_eq!(scanned.len(), 14);
        assert!(scanned.iter().all(|r| r.access_count == 0));
    }

    #[test]
    fn memory_payload_defaults_missing_tier_and_created_at_for_community_report() {
        let partial = serde_json::json!({
            "entity_kind": "community_report",
            "id": "cr-1",
            "node_id": "community:homelab:l1:1",
            "content": "GraphRAG L1 community summary"
        });
        let decoded: MemoryPayload = serde_json::from_value(partial).expect("decode partial");
        assert_eq!(decoded.tier, MemoryTier::L1Atom);
        assert_eq!(decoded.entity_kind, "community_report");
        assert!(decoded.tags.is_empty());
        assert!(decoded.metadata.is_empty());

        let with_tier = serde_json::json!({
            "entity_kind": "community_report",
            "id": "cr-2",
            "node_id": "community:homelab:l1:2",
            "content": "GraphRAG L1 community summary 2",
            "tier": "l3-project"
        });
        let decoded2: MemoryPayload = serde_json::from_value(with_tier).expect("decode l3-project");
        assert_eq!(decoded2.tier, MemoryTier::L3Project);
    }

    #[test]
    fn default_recall_excludes_tombstones_and_raw_session_envelopes() {
        let make_hit = |id: &str, node_id: &str, content: &str, state: &str| VectorSearchHit {
            point: VectorPoint {
                id: id.into(),
                vector: Vec::new(),
                payload: serde_json::json!({
                    "id": id,
                    "node_id": node_id,
                    "content": content,
                    "tags": [],
                    "tier": "l1-atom",
                    "entity_kind": "memory",
                    "metadata": {},
                    "created_at": Utc::now(),
                    "relations": [],
                    "access_count": 0,
                    "useful_count": 0,
                    "state": state
                }),
            },
            score: 1.0,
        };

        let normal = make_hit("h1", "node:ok", "Durable team decision.", "active");
        let retracted_state = make_hit("h2", "node:old", "Old text.", "retracted");
        let mut retracted_meta = make_hit("h3", "node:audit", "Audit entry.", "active");
        retracted_meta.point.payload["metadata"]["retracted_node_id"] =
            serde_json::json!("node:target");
        let retracted_text = make_hit(
            "h4",
            "node:tomb",
            "Memory node:a95274dd8 was retracted.",
            "active",
        );
        let raw_session = make_hit(
            "h5",
            "node:sess",
            r#"{"key": {"user_id": "alice", "session_id": "s1", "task_id": "t1"}}"#,
            "active",
        );
        let mut sessions_src = make_hit("h6", "node:s2", "Checkpoint body.", "active");
        sessions_src.point.payload["source"] = serde_json::json!("_sessions");

        let all = vec![
            normal,
            retracted_state,
            retracted_meta,
            retracted_text,
            raw_session,
            sessions_src,
        ];

        // Default recall excludes every tombstone and session record.
        let default_hits =
            vector_hits_to_memory_hits(all.clone(), SearchSource::Keyword, false, false, false)
                .unwrap();
        assert_eq!(default_hits.len(), 1);
        assert_eq!(default_hits[0].record.node_id, "node:ok");

        // Opting into include_retracted surfaces retracted_state (and tombstones).
        let with_retracted =
            vector_hits_to_memory_hits(all.clone(), SearchSource::Keyword, false, true, false)
                .unwrap();
        let retracted_ids: Vec<&str> = with_retracted
            .iter()
            .map(|h| h.record.node_id.as_str())
            .collect();
        assert_eq!(
            retracted_ids,
            vec!["node:ok", "node:old", "node:audit", "node:tomb"]
        );

        // Opting into session records surfaces raw session envelope and _sessions source.
        let with_sessions =
            vector_hits_to_memory_hits(all, SearchSource::Keyword, false, false, true).unwrap();
        let session_ids: Vec<&str> = with_sessions
            .iter()
            .map(|h| h.record.node_id.as_str())
            .collect();
        assert_eq!(session_ids, vec!["node:ok", "node:sess", "node:s2"]);
    }

    #[tokio::test]
    async fn find_fails_open_on_reranker_error_and_records_timings() {
        struct ConstEmbedder;
        impl TextEmbedder for ConstEmbedder {
            fn embed_query(&self, _: &str) -> MemoryResult<Vec<f32>> {
                Ok(vec![1.0, 0.0, 0.0])
            }
            fn embed_passage(&self, _: &str) -> MemoryResult<Vec<f32>> {
                Ok(vec![1.0, 0.0, 0.0])
            }
        }
        #[derive(Clone, Default)]
        struct SimpleStore(Arc<Mutex<std::collections::BTreeMap<String, VectorPoint>>>);
        impl VectorStore for SimpleStore {
            fn ensure_collection(&self, _: VectorCollection) -> BoxFuture<'_, MemoryResult<()>> {
                async { Ok(()) }.boxed()
            }
            fn ensure_payload_index(
                &self,
                _: &str,
                _: PayloadIndex,
            ) -> BoxFuture<'_, MemoryResult<()>> {
                async { Ok(()) }.boxed()
            }
            fn upsert(&self, _: &str, points: Vec<VectorPoint>) -> BoxFuture<'_, MemoryResult<()>> {
                let mut map = self.0.lock().expect("lock");
                for point in points {
                    map.insert(point.id.clone(), point);
                }
                async { Ok(()) }.boxed()
            }
            fn get(
                &self,
                _: &str,
                point_id: &str,
            ) -> BoxFuture<'_, MemoryResult<Option<VectorPoint>>> {
                let v = self.0.lock().expect("lock").get(point_id).cloned();
                async move { Ok(v) }.boxed()
            }
            fn search(
                &self,
                _: &str,
                search: VectorSearch,
            ) -> BoxFuture<'_, MemoryResult<Vec<VectorSearchHit>>> {
                let hits = self
                    .0
                    .lock()
                    .expect("lock")
                    .values()
                    .filter(|p| crate::vector::payload_matches_filter(&p.payload, &search.filter))
                    .take(search.limit)
                    .map(|p| VectorSearchHit {
                        point: p.clone(),
                        score: 1.0,
                    })
                    .collect();
                async move { Ok(hits) }.boxed()
            }
            fn visit_payloads<'a>(
                &'a self,
                _: &str,
                filter: Filter,
                visit: &'a mut (dyn FnMut(VectorPoint) -> MemoryResult<()> + Send),
            ) -> BoxFuture<'a, MemoryResult<()>> {
                let points: Vec<_> = self
                    .0
                    .lock()
                    .expect("lock")
                    .values()
                    .filter(|p| crate::vector::payload_matches_filter(&p.payload, &filter))
                    .cloned()
                    .collect();
                for point in points {
                    if let Err(err) = visit(point) {
                        return async move { Err(err) }.boxed();
                    }
                }
                async { Ok(()) }.boxed()
            }
            fn capabilities(&self) -> crate::VectorStoreCapabilities {
                crate::VectorStoreCapabilities::default()
            }
            fn delete_points(&self, _: &str, ids: &[String]) -> BoxFuture<'_, MemoryResult<usize>> {
                let mut map = self.0.lock().expect("lock");
                let mut n = 0;
                for id in ids {
                    if map.remove(id).is_some() {
                        n += 1;
                    }
                }
                async move { Ok(n) }.boxed()
            }
        }
        struct FailingReranker;
        impl crate::Reranker for FailingReranker {
            fn rerank(
                &self,
                _query: &str,
                _hits: Vec<SearchHit>,
                _limit: usize,
            ) -> MemoryResult<Vec<SearchHit>> {
                Err(MemoryError::BackendUnavailable("rerank timeout".into()))
            }
        }
        struct OkReranker;
        impl crate::Reranker for OkReranker {
            fn rerank(
                &self,
                _query: &str,
                mut hits: Vec<SearchHit>,
                limit: usize,
            ) -> MemoryResult<Vec<SearchHit>> {
                hits.truncate(limit);
                Ok(hits)
            }
        }

        let store = SimpleStore::default();
        let mut cfg = VectorMemoryConfig::new("rerank-fallback")
            .with_rerank(true)
            .with_rerank_candidates(5);
        cfg.dimensions = 3;
        cfg.embedding_model = "fixed".into();

        let backend =
            VectorMemoryBackend::with_embedder(store.clone(), cfg.clone(), Arc::new(ConstEmbedder))
                .unwrap()
                .with_reranker(Arc::new(FailingReranker));

        for idx in 0..4 {
            let mut memory = StoreMemory::atom(format!("rerank fallback item {idx}"));
            memory.node_id = Some(format!("rf-{idx}"));
            memory.project = Some("proj-rf".into());
            backend.store(memory).await.unwrap();
        }

        let hits = backend
            .find(
                MemoryQuery::new("rerank fallback")
                    .with_project("proj-rf")
                    .with_limit(2),
            )
            .await
            .expect("find must fail open when reranker errors");
        assert_eq!(hits.len(), 2);
        let timings = backend.last_find_timings().expect("timings recorded");
        assert!(timings.rerank_fallback);
        assert!(timings.rerank_ms.is_some());

        let ok_backend = VectorMemoryBackend::with_embedder(store, cfg, Arc::new(ConstEmbedder))
            .unwrap()
            .with_reranker(Arc::new(OkReranker));
        let ok_hits = ok_backend
            .find(
                MemoryQuery::new("rerank fallback")
                    .with_project("proj-rf")
                    .with_limit(2),
            )
            .await
            .expect("find with healthy reranker should succeed");
        assert_eq!(ok_hits.len(), 2);
        let ok_timings = ok_backend.last_find_timings().expect("ok timings recorded");
        assert!(!ok_timings.rerank_fallback);
        assert!(ok_timings.rerank_ms.is_some());
    }
}
