// SPDX-License-Identifier: Apache-2.0

//! Centralized typed constants for Aquifer payload keys, GraphRAG entities,
//! lifecycle states, compiler markers, and operational limits/timeouts.

use std::time::Duration;

// ── Payload & Metadata Keys ───────────────────────────────────────────────────
#[deprecated(note = "compatibility constant; prefer typed MemoryRecord fields")]
pub const KEY_ID: &str = "id";
pub const KEY_NODE_ID: &str = "node_id";
#[deprecated(note = "compatibility constant; prefer typed KEY_ENTITY_KIND or RecordKind")]
pub const KEY_KIND: &str = "kind";
pub const KEY_ENTITY_KIND: &str = "entity_kind";
#[deprecated(note = "compatibility constant; prefer typed MemoryRecord fields")]
pub const KEY_CONTENT: &str = "content";
#[deprecated(note = "compatibility constant; prefer typed MemoryRecord fields")]
pub const KEY_METADATA: &str = "metadata";
#[deprecated(note = "compatibility constant; prefer typed metadata helpers")]
pub const KEY_HEADING: &str = "heading";
#[deprecated(note = "compatibility constant; prefer typed metadata helpers")]
pub const KEY_TITLE: &str = "title";
pub const KEY_TAGS: &str = "tags";
pub const KEY_ENTITY_REFS: &str = "entity_refs";
#[deprecated(note = "compatibility constant; prefer typed MemoryRecord fields")]
pub const KEY_RELATIONS: &str = "relations";
pub const KEY_TENANT_PARTITION: &str = "tenant_partition";
pub const KEY_PROJECT: &str = "project";
pub const KEY_STATE: &str = "state";
pub const KEY_RECORD_KIND: &str = "record_kind";
pub const KEY_OKF_TYPE: &str = "okf_type";
pub const KEY_TRUST_TIER: &str = "trust_tier";
pub const KEY_LIFECYCLE_STATE: &str = "lifecycle_state";
pub const KEY_STATE_KEY: &str = "state_key";
pub const KEY_EVENT_START: &str = "event_start";
pub const KEY_STALE_AFTER: &str = "stale_after";
pub const KEY_EXPIRES_AT: &str = "expires_at";
pub const KEY_CREATED_AT: &str = "created_at";
#[deprecated(note = "compatibility constant; prefer typed MemoryRecord fields")]
pub const KEY_ACCESS_COUNT: &str = "access_count";
#[deprecated(note = "compatibility constant; prefer typed MemoryRecord fields")]
pub const KEY_USEFUL_COUNT: &str = "useful_count";
#[deprecated(note = "compatibility constant; prefer typed MemoryRecord fields")]
pub const KEY_TIER: &str = "tier";
#[deprecated(note = "compatibility constant; prefer typed MemoryRecord fields")]
pub const KEY_EVIDENCE_REF: &str = "evidence_ref";
#[deprecated(note = "compatibility constant; prefer typed metadata helpers")]
pub const KEY_QUARANTINED: &str = "quarantined";
#[deprecated(note = "compatibility constant; prefer typed metadata helpers")]
pub const KEY_IMMUTABLE: &str = "immutable";
#[deprecated(note = "compatibility constant; prefer typed metadata helpers")]
pub const KEY_EXCLUDE_FROM_DREAM: &str = "exclude_from_dream";

// ── Compiler & Consolidation Markers ──────────────────────────────────────────
pub const COMPILED_MARKER_KEY: &str = "artesian.compiled_v1";
pub const COMPILED_V2_MARKER_KEY: &str = "artesian.compiled_v2";
pub const ARCHIVE_REASON_KEY: &str = "artesian.archive_reason";
pub const CONSOLIDATED_INTO_KEY: &str = "artesian.consolidated_into";

// ── System & GraphRAG Entity Kinds / Types ────────────────────────────────────
pub const ENTITY_KIND_MEMORY: &str = "memory";
pub const ENTITY_KIND_WORK_ITEM: &str = "work_item";
pub const ENTITY_KIND_EVIDENCE_CHUNK: &str = "evidence_chunk";
pub const ENTITY_KIND_CONTROL: &str = "control";
pub const ENTITY_KIND_COMPAT: &str = "compat";
pub const COMPAT_POINT_ID: &str = "__artesian_compat";
pub const COMMUNITY_REPORT_ENTITY_KIND: &str = "community_report";
pub const COMMUNITY_REPORT_OKF_TYPE: &str = "CommunityReport";

// ── GraphRAG Payload Fields ───────────────────────────────────────────────────
pub const KEY_COMMUNITY_ID: &str = "community_id";
pub const KEY_COMMUNITY_LEVEL: &str = "community_level";
pub const KEY_PARENT_COMMUNITY_ID: &str = "parent_community_id";
pub const KEY_CHILD_COMMUNITY_IDS: &str = "child_community_ids";
pub const KEY_MEMBER_COUNT: &str = "member_count";
pub const KEY_TOP_ENTITIES: &str = "top_entities";
pub const KEY_MEMBER_NODE_IDS: &str = "member_node_ids";

// ── Named Vector Schema ───────────────────────────────────────────────────────
pub const VECTOR_DENSE: &str = "dense";
pub const VECTOR_LEXICAL: &str = "lexical_v1";

// ── Record States ─────────────────────────────────────────────────────────────
pub const STATE_ACTIVE: &str = "active";
pub const STATE_ARCHIVED: &str = "archived";
#[deprecated(note = "compatibility constant; prefer MemoryState::Retracted")]
pub const STATE_RETRACTED: &str = "retracted";
pub const LIFECYCLE_COLD_ARCHIVE: &str = "cold_archive";

// ── GraphRAG & Consolidation Limits ───────────────────────────────────────────
pub const CONSOLIDATION_ATOMIC_MAX_CHARS: usize = 1_500;
pub const CONSOLIDATION_NEAR_DUP_MAX_CHARS: usize = 2_500;
pub const CONSOLIDATION_MAX_NEAR_DUP_ABSORBS: usize = 4;
pub const NEAR_DUP_COSINE_THRESHOLD: f32 = 0.96;
pub const GRAPHRAG_L0_RESOLUTION: f64 = 1.5;
pub const GRAPHRAG_L1_RESOLUTION: f64 = 0.65;
pub const GRAPHRAG_MAX_ITERATIONS: usize = 20;
pub const GRAPHRAG_MAX_ENTITY_DF: usize = 64;
pub const GRAPHRAG_RELATION_WEIGHT: f64 = 3.0;
pub const GRAPHRAG_MAX_TOP_ENTITIES: usize = 12;
pub const GRAPHRAG_MAX_MEMBER_IDS: usize = 256;
pub const GRAPHRAG_MAX_REPORT_CHARS: usize = 1_500;
pub const GRAPHRAG_DRIFT_PRIMERS: usize = 3;

// ── Network / Qdrant Timeouts ─────────────────────────────────────────────────
pub const QDRANT_CONNECT_TIMEOUT: Duration = Duration::from_secs(2);
pub const QDRANT_REQUEST_TIMEOUT: Duration = Duration::from_secs(10);
pub const QDRANT_PRIMARY_COOLDOWN: Duration = Duration::from_secs(30);
pub const QDRANT_RETRY_DELAY: Duration = Duration::from_millis(250);
