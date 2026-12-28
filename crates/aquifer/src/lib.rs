// SPDX-License-Identifier: Apache-2.0

//! Aquifer memory API and local backends.

mod anchor;
mod backend;
mod backfill;
mod chunking;
#[cfg(feature = "vector")]
mod compat;
pub mod constants;
pub mod control;
pub mod decay;
pub mod dream_provider;
pub mod enrichment;
pub mod entity;
pub mod episode;
pub mod event;
pub mod eviction;
mod evidence;
pub use evidence::evidence_is_current;
mod files;
#[cfg(any(feature = "sqlite-vec", feature = "files-index"))]
pub mod files_index;
mod goal;
pub mod governor;
pub mod graph;
pub mod graphrag;
mod harness_import;
#[cfg(feature = "vector")]
mod headwater_coverage;
mod identity;
#[cfg(all(unix, feature = "vector"))]
mod inference_worker;
#[cfg(all(not(unix), feature = "vector"))]
mod inference_worker {
    use crate::{
        FastembedReranker, FastembedTextEmbedder, MemoryError, MemoryResult, Reranker, SearchHit,
        TextEmbedder,
    };

    /// Internal executable entry point used by both the multicall binary and standalone MCP.
    pub const INFERENCE_WORKER_ARG: &str = "--inference-worker";

    /// Non-Unix fallback that executes inference in-process instead of over a Unix socket.
    #[derive(Clone, Copy, Debug, Default)]
    pub struct SharedInferenceClient;

    impl SharedInferenceClient {
        pub fn token_counts(_texts: &[&str]) -> MemoryResult<Vec<usize>> {
            Err(MemoryError::BackendUnavailable(
                "shared inference worker is only supported on Unix".to_string(),
            ))
        }
    }

    impl TextEmbedder for SharedInferenceClient {
        fn embed_query(&self, text: &str) -> MemoryResult<Vec<f32>> {
            FastembedTextEmbedder::shared().embed_query(text)
        }

        fn embed_passage(&self, text: &str) -> MemoryResult<Vec<f32>> {
            FastembedTextEmbedder::shared().embed_passage(text)
        }

        fn embed_passages(&self, texts: &[&str]) -> MemoryResult<Vec<Vec<f32>>> {
            FastembedTextEmbedder::shared().embed_passages(texts)
        }
    }

    impl Reranker for SharedInferenceClient {
        fn rerank(
            &self,
            query: &str,
            hits: Vec<SearchHit>,
            limit: usize,
        ) -> MemoryResult<Vec<SearchHit>> {
            FastembedReranker::shared().rerank(query, hits, limit)
        }
    }

    pub fn run_inference_worker(_count_tokens: fn(&str) -> usize) -> MemoryResult<()> {
        Err(MemoryError::BackendUnavailable(
            "shared inference worker is only supported on Unix".to_string(),
        ))
    }
}
mod lane_lock;
mod mmr;
mod okf;
#[cfg(feature = "qdrant")]
pub mod okf_exchange;
pub mod provenance;
pub mod tag_schema;
pub mod task_ref;
pub mod text_quality;
pub mod upkeep;
pub use okf::{
    ChunkReconstructStats, OkfBackend, OkfBundleExportReport, OkfBundleImportReport,
    OkfBundleValidationReport, OkfConceptVerification, OkfContext, okf_context, okf_export_bundle,
    okf_import_bundle, okf_validate_bundle, okf_verify_concept, publication as okf_publication,
    reconstruct_parent_chunks,
};
#[cfg(feature = "pgvector")]
mod pgvector;
#[cfg(feature = "qdrant")]
mod qdrant;
#[cfg(feature = "qdrant-edge")]
mod qdrant_edge;
pub mod reconcile;
mod retrieval;
pub mod revision;
mod rrf;
mod scope;
mod semantic_cache;
mod session;
#[cfg(any(feature = "sqlite-vec", feature = "pgvector"))]
mod sql_common;
#[cfg(feature = "sqlite-vec")]
mod sqlite_vec;
mod tag_counts;
pub mod temporal;
pub mod txn;
mod types;
mod upgrade;
pub mod v2_ext;
#[cfg(feature = "vector")]
mod vector;
#[cfg(feature = "vector")]
mod vector_memory;
mod working;

pub use anchor::{
    AnchorAnchorStore, RecoveryContext, SessionAnchor, recover_after_compaction,
    recover_scoped_anchor, scoped_anchor_key,
};
pub use backend::{BulkStoreReport, MemoryBackend};
pub use backfill::{
    BackfillFailure, BackfillOptions, BackfillStats, backfill_directory,
    backfill_directory_with_options, backfill_directory_with_project, collect_memory_paths,
    parse_memory_path,
};
pub use chunking::{Chunk, ChunkConfig, chunk_text};
#[cfg(feature = "vector")]
pub use compat::CollectionCompat;
pub use constants::COMPAT_POINT_ID;
pub use decay::{DecayConfig, retrieval_strength};
pub use enrichment::{
    COMPLEMENTS_STRONG_THRESHOLD, DEFAULT_MIN_LINK_SCORE, EXTENDS_LINK_THRESHOLD,
    EnrichmentSummary, LinkCandidate, OKF_TYPES, TITLE_MAX_CHARS, auto_link_candidates, dedup_key,
    derive_clean_title, enrich_record_metadata, extract_clean_entity_refs, extract_event_start,
    format_node_endpoint, infer_memory_class, infer_okf_type, infer_record_kind, is_dirty_title,
    parse_chunk_parent,
};
pub use entity::{EntityIndex, extract_entities};
pub use episode::EpisodeIndex;
pub use event::{Event, assemble_events};
pub use eviction::{
    EvictionAction, EvictionLogEntry, EvictionPolicy, EvictionReport, append_eviction_log,
    append_eviction_log_to, evict, resolve_eviction_log_path,
};
pub use files::{
    FilesBackend, parse_record as files_parse_record, render_record as files_render_record,
};
#[allow(deprecated)]
pub use graph::{
    CURATED_PREDICATES, ComputedWorkItemEdge, DEFAULT_GRAPH_HOPS, FallbackMatch,
    FallbackMatchReason, FallbackPageRequest, GRAPH_EXPANSION_LIMIT, GRAPH_SCAN_LIMIT,
    MAX_GRAPH_HOPS, MAX_RELATIONS_PER_RECORD, Relation, WORK_ITEM_PREDICATES, WorkItemFallbackPage,
    direct_target_candidates, expand_hits_with_neighbors, expand_scoped_neighbors,
    expand_scoped_neighbors_with_options, inverse_work_item_predicate, is_curated_predicate,
    is_retraction_tombstone, is_work_item_predicate, is_work_item_record, neighbor_node_ids,
    node_link_endpoint, scan_work_item_refs_page, try_node_link_endpoint,
    validate_curated_predicate, validate_two_layer_relation, work_item_edges_for_key,
};
pub use graphrag::{
    COMMUNITY_UUID_NAMESPACE, CommunityAssignment, CommunityBuildResult, CommunityReport,
    GraphNodeInput, SearchMode, build_communities, deterministic_uuid_v5, find_with_mode,
    is_community_report_hit, sparse_encode_lexical,
};
pub use harness_import::{
    HarnessKind, HarnessMemoryCandidate, HarnessParseReport, parse_harness_candidates,
};
#[cfg(feature = "vector")]
pub use headwater_coverage::{HeadwaterCoverage, check_headwater_coverage};
pub use identity::stable_memory_id;
#[cfg(feature = "vector")]
pub use inference_worker::{INFERENCE_WORKER_ARG, SharedInferenceClient, run_inference_worker};
pub use lane_lock::{SessionLaneGuard, SessionLaneLock};
pub use mmr::{MMR_DEFAULT_LAMBDA, MMR_MIN_CANDIDATES, mmr_diversify, mmr_diversify_when_large};
#[cfg(feature = "pgvector")]
pub use pgvector::{PgVectorBackend, PgVectorStore};
pub use provenance::{PROVENANCE_METADATA_KEY, WriteProvenance, stamp_provenance};
#[cfg(feature = "qdrant")]
pub use qdrant::{
    EvidencePointer, QdrantBackend, QdrantCollectionPreflight, QdrantEndpoints,
    QdrantPreflightReport, QdrantVectorStore, QdrantVectorStoreConfig, ReplicateReport,
    payload_schema_type, preflight_qdrant, preflight_qdrant_collection, replicate_collection,
    replicate_collection_incremental,
};
#[cfg(feature = "qdrant-edge")]
pub use qdrant_edge::{QdrantEdgeBackend, QdrantEdgeVectorStore, QdrantEdgeVectorStoreConfig};
pub use reconcile::{DEFAULT_RECONCILE_THRESHOLD, ReconcileConfig, ReconcileDecision, reconcile};
#[cfg(feature = "vector")]
pub use retrieval::FastembedReranker;
pub use retrieval::{LocalLexicalReranker, Reranker};
pub use rrf::reciprocal_rank_fusion;
pub use scope::{EntryProvenance, ResolvedScope, project_union_labels};
#[cfg(feature = "vector")]
pub use semantic_cache::EmbedderVectorizer;
pub use semantic_cache::{CachingMemoryBackend, QueryVectorizer, SemanticCache, cosine_similarity};
pub use session::{
    DEFAULT_SESSION_COMPONENT, SESSION_RECORD_SOURCE, SESSION_RECORD_TAG, Session, SessionKey,
    SessionListFilter, SessionStore, SessionSummary, SessionTaskMatch, is_session_record,
    query_requests_session_records,
};
#[cfg(feature = "sqlite-vec")]
pub use sqlite_vec::{SqliteVecBackend, SqliteVecVectorStore, SqliteVecVectorStoreConfig};
pub use tag_counts::TagCount;
pub use tag_schema::{
    TagSchema, TagSchemaMode, TagSeparatorStyle, TagValidationOutcome, apply_tag_schema,
};
pub use task_ref::{
    BUILTIN_PROVIDERS, LEGACY_TASK_PREFIX, MAX_PARSE_INPUT_BYTES, MAX_TASK_REF_CHARS,
    MAX_WORK_ITEM_NODE_CHARS, ParseTaskRefsConfig, ParsedTaskRefs, TaskRef, TrackerPatternRule,
    UrlValidationPolicy, WORK_ITEM_PREFIX, WorkItemKey, encode_path_segment, encode_query_value,
    is_work_item_or_task_target, parse_task_refs, render_task_url, validate_external_url,
    validate_work_item_node_id,
};
pub use temporal::{
    apply_knowledge_supersession, apply_recency_decay, entity_timeline, sort_hits_by_event_time,
};
pub use text_quality::{
    DegradedTextPolicy, HygieneFinding, HygieneKind, TextQualityFinding, enforce_memory_hygiene,
    enforce_text_quality, inspect_memory_hygiene, inspect_text_quality,
};
#[allow(deprecated)]
pub use txn::sync_okf_directory;
pub use txn::{
    CommitLog, SyncReport, TransactionalMemory, TxnError, TxnSeq, sync_headwater_directory,
};
pub use types::{
    ForgetReport, MemoryError, MemoryId, MemoryQuery, MemoryRecord, MemoryResult, MemoryScope,
    MemorySort, MemoryState, MemoryTier, ProcedureStep, RecallTelemetry, RecordKind, RetractReport,
    RrfOptions, SHARED_PROJECT, SKILL_PROCEDURE_METADATA_KEY, SearchHit, SearchSource, StoreMemory,
    UNTAGGED_PROJECT_LABEL, annotate_session_distances, insert_skill_procedure_metadata,
    normalize_project, skill_procedure_from_metadata,
};
#[cfg(feature = "vector")]
#[allow(deprecated)]
pub use upgrade::migrate_okf_bundle;
pub use upgrade::{
    HeadwaterExportReport, HeadwaterVerifyReport, MigrationReport, SnapshotReport,
    export_headwater_bundle, migration_manifest_path, verify_headwater_bundle,
};
#[cfg(feature = "vector")]
pub use upgrade::{
    MigrationPlan, VectorCollectionAdmin, default_migration_collection, migrate_headwater_bundle,
};
#[allow(deprecated)]
pub use upgrade::{OkfExportReport, OkfVerifyReport, export_okf_bundle, verify_okf_bundle};
#[cfg(feature = "sqlite-vec")]
pub use upgrade::{RechunkReport, rechunk_oversized_sqlite};
pub use upkeep::{
    UPKEEP_STATE_FILE, UpkeepEvictMode, UpkeepOutcome, UpkeepPolicy, UpkeepReport, UpkeepRole,
    UpkeepRunOptions, UpkeepSkipReason, UpkeepState, default_upkeep_state_path, load_upkeep_state,
    run_upkeep, save_upkeep_state, upkeep_state_path_for,
};
pub use v2_ext::{
    EVENT_START_METADATA_KEY, EXPIRES_AT_METADATA_KEY, FeedbackKind, FeedbackReason,
    GENERATED_BY_METADATA_KEY, INDEXED_TASK_REFS_LIMIT, InferMode, LIFECYCLE_STATE_METADATA_KEY,
    LifecycleState, LocalAnnotation, MAX_SECONDARY_REFS_PER_RECORD, MAX_WORK_ITEM_TITLE_CHARS,
    OKF_TYPE_METADATA_KEY, STALE_AFTER_METADATA_KEY, STATE_KEY_METADATA_KEY,
    TRUST_TIER_METADATA_KEY, V2_EXT_METADATA_KEY, V2_EXT_VERSION, V2Ext, WORK_ITEM_STATUSES,
    WorkItemExt, WorkItemRef, WriteHygieneOptions, WriteHygieneReport, extract_entity_refs,
    format_untrusted_annotations, record_annotation, record_feedback,
    strip_annotations_from_metadata, validate_write_hygiene,
};
#[cfg(feature = "vector")]
pub use vector::{
    Distance, Filter, FilterCondition, FilterValue, PayloadIndex, RangeFilter, VectorCollection,
    VectorPoint, VectorQuantization, VectorSearch, VectorSearchHit, VectorSearchSource,
    VectorStore, VectorStoreCapabilities,
};
#[cfg(feature = "vector")]
pub use vector_memory::{
    CollectionCompatibility, FastembedTextEmbedder, FindPhaseTimings, PINNED_FASTEMBED_DIMENSIONS,
    PINNED_FASTEMBED_MODEL, REQUIRED_PAYLOAD_INDEXES, TextEmbedder, VectorMemoryBackend,
    VectorMemoryConfig, inspect_collection_compatibility,
};
pub const HEADWATER_VERSION: &str = "1";
#[deprecated(note = "renamed to HEADWATER_VERSION")]
pub const OKF_VERSION: &str = HEADWATER_VERSION;

/// Enable cross-process inference for a binary which handles `INFERENCE_WORKER_ARG`.
/// Library consumers use an in-process model until their entry point opts in.
#[cfg(feature = "vector")]
pub fn enable_shared_inference() {
    // These targets provide kernel-authenticated Unix peer credentials.
    #[cfg(any(
        target_os = "linux",
        target_os = "android",
        target_vendor = "apple",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "dragonfly"
    ))]
    SHARED_INFERENCE.store(true, std::sync::atomic::Ordering::Release);
}

#[cfg(all(unix, feature = "vector"))]
static SHARED_INFERENCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(feature = "vector")]
pub fn shared_inference_enabled() -> bool {
    #[cfg(unix)]
    {
        SHARED_INFERENCE.load(std::sync::atomic::Ordering::Acquire)
    }
    #[cfg(not(unix))]
    {
        false
    }
}

#[cfg(feature = "vector")]
pub fn runtime_embedder() -> std::sync::Arc<dyn TextEmbedder> {
    #[cfg(unix)]
    if shared_inference_enabled() {
        return std::sync::Arc::new(SharedInferenceClient);
    }
    FastembedTextEmbedder::shared()
}

#[cfg(feature = "vector")]
pub fn runtime_reranker() -> std::sync::Arc<dyn Reranker> {
    #[cfg(unix)]
    if shared_inference_enabled() {
        return std::sync::Arc::new(SharedInferenceClient);
    }
    FastembedReranker::shared()
}

pub use working::{
    InMemoryWorkingMemory, WorkingMemory, WorkingMemoryMode, WorkingMemoryView, WorkingTurn,
};

pub mod consolidation;
pub use consolidation::{
    ConsolidationClaim, ConsolidationOptions, ConsolidationReport, GovernanceFields,
    consolidation_pass,
};

pub mod dream;
pub use dream::{
    DreamDecision, DreamError, DreamOptions, DreamQualifyRecord, DreamResult, DreamSnapshotEntry,
    dream, render_diary, write_dream_bundle,
};
