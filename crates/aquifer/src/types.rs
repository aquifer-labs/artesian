// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::Relation;

pub const SKILL_PROCEDURE_METADATA_KEY: &str = "procedure";
pub const SHARED_PROJECT: &str = "shared";
pub const UNTAGGED_PROJECT_LABEL: &str = "(untagged)";

// ── OCF-aligned record state ──────────────────────────────────────────────────

/// Lifecycle state of a [`MemoryRecord`].
///
/// Mirrors the OCF forgetting model: decay dampens *accessibility* (retrieval strength) without
/// silent deletion. `Archived` records are excluded from default `find` but remain stored and
/// are reachable via `get_node` or `--include-archived`. Hard deletion is explicit and audited.
///
/// The serde default is `Active` so that records written before this field existed round-trip
/// correctly (backward-compat).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum MemoryState {
    /// Normal, retrieval-eligible state (default).
    #[default]
    Active,
    /// Soft-archived: excluded from default `find`, stored, drillable via `get_node`.
    Archived,
    /// Explicitly retracted: excluded from default `find`, stored for audit/drill-down.
    Retracted,
}

pub type MemoryResult<T> = Result<T, MemoryError>;

#[derive(Debug, Error)]
pub enum MemoryError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("failed to encode metadata: {0}")]
    Encode(#[from] toml::ser::Error),
    #[error("failed to decode metadata: {0}")]
    Decode(#[from] toml::de::Error),
    #[error("failed to decode headwater front matter: {0}")]
    YamlDecode(#[from] serde_yaml::Error),
    #[error("failed to convert memory payload: {0}")]
    Payload(#[from] serde_json::Error),
    #[error("invalid memory file: {0}")]
    InvalidFile(String),
    #[error("evidence_ref is required for record_kind `record`")]
    MissingEvidenceRef,
    #[error("confidence must be within 0.0..=1.0, got {0}")]
    InvalidConfidence(f32),
    #[error("database error: {0}")]
    Database(String),
    #[error("backend error: {0}")]
    Backend(String),
    #[error("backend is not available in this build: {0}")]
    BackendUnavailable(String),
    #[error(
        "collection embedding metadata mismatch: collection={collection_model}/{collection_dimensions}, configured={configured_model}/{configured_dimensions}; run artesian migrate before reading or writing"
    )]
    CompatMismatch {
        collection_model: String,
        collection_dimensions: usize,
        configured_model: String,
        configured_dimensions: usize,
    },
    #[error("timed out acquiring session lane lock for {lane} after {timeout_millis}ms")]
    LaneLockTimeout { lane: String, timeout_millis: u128 },
}

#[derive(Debug, Error)]
#[error("inference socket deadline exceeded")]
pub(crate) struct InferenceWorkerDeadline;

impl MemoryError {
    /// Whether a local inference worker ran out of time while opening or using its socket.
    pub fn is_inference_worker_deadline(&self) -> bool {
        matches!(self, Self::Io(error) if error.get_ref().is_some_and(|source| source.is::<InferenceWorkerDeadline>()))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct MemoryId(String);

impl MemoryId {
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for MemoryId {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MemoryTier {
    L0Raw,
    L1Atom,
    L2Scenario,
    L3Project,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MemoryScope {
    Shared,
    Agent,
    Session,
    Task,
}

impl MemoryScope {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Shared => "shared",
            Self::Agent => "agent",
            Self::Session => "session",
            Self::Task => "task",
        }
    }
}

/// The knowledge layer, independent of the record's lifecycle state.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum RecordKind {
    State,
    History,
    Record,
}

impl RecordKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::State => "state",
            Self::History => "history",
            Self::Record => "record",
        }
    }
}

impl std::fmt::Display for RecordKind {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl std::str::FromStr for RecordKind {
    type Err = MemoryError;

    fn from_str(value: &str) -> MemoryResult<Self> {
        match value {
            "state" => Ok(Self::State),
            "history" => Ok(Self::History),
            "record" => Ok(Self::Record),
            _ => Err(MemoryError::InvalidFile(format!(
                "unknown record kind: {value}"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryRecord {
    pub id: MemoryId,
    pub node_id: String,
    pub content: String,
    pub tags: Vec<String>,
    pub metadata: BTreeMap<String, String>,
    pub tier: MemoryTier,
    pub created_at: DateTime<Utc>,
    #[serde(default)]
    pub scope: Option<MemoryScope>,
    #[serde(default)]
    pub agent_id: Option<String>,
    #[serde(default)]
    pub session_id: Option<String>,
    #[serde(default)]
    pub task_id: Option<String>,
    #[serde(default)]
    pub user_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// Writer identity/provenance. Distinct from `scope`, `user_id`, and project routing keys.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub author_id: Option<String>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_opt_finite_f32"
    )]
    pub confidence: Option<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub relations: Vec<Relation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub record_kind: Option<RecordKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence_ref: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supersedes_id: Option<String>,
    /// Last time this record was returned by a `find` call (access-tracking signal for decay).
    /// `None` for records that pre-date access tracking or that have never been retrieved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_access: Option<DateTime<Utc>>,
    /// Number of times this record has been returned by `find`. Zero for legacy records.
    #[serde(default)]
    pub access_count: u32,
    /// Number of times downstream code confirmed this record was actually used/kept.
    #[serde(default)]
    pub useful_count: u32,
    /// Lifecycle state: `Active` (default) or `Archived` (soft-deleted, excluded from default find).
    /// Serde-default `Active` preserves backward-compat for records that pre-date this field.
    #[serde(default)]
    pub state: MemoryState,
}

/// Invariant: `confidence` is validated to be finite and within `0.0..=1.0` on write via
/// `validate_confidence()`. IEEE `-0.0 == 0.0` holds under `PartialEq`.
impl Eq for MemoryRecord {}

impl MemoryRecord {
    pub fn new(
        id: MemoryId,
        node_id: impl Into<String>,
        content: impl Into<String>,
        tags: Vec<String>,
        metadata: BTreeMap<String, String>,
        tier: MemoryTier,
    ) -> Self {
        Self {
            id,
            node_id: node_id.into(),
            content: content.into(),
            tags,
            metadata,
            tier,
            created_at: Utc::now(),
            scope: None,
            agent_id: None,
            session_id: None,
            task_id: None,
            user_id: None,
            project: None,
            source: None,
            author_id: None,
            confidence: None,
            relations: Vec::new(),
            record_kind: None,
            evidence_ref: None,
            supersedes_id: None,
            last_access: None,
            access_count: 0,
            useful_count: 0,
            state: MemoryState::Active,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoreMemory {
    pub content: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
    pub tier: MemoryTier,
    #[serde(default)]
    pub node_id: Option<String>,
    #[serde(default)]
    pub created_at: Option<DateTime<Utc>>,
    #[serde(default)]
    pub scope: Option<MemoryScope>,
    #[serde(default)]
    pub agent_id: Option<String>,
    #[serde(default)]
    pub session_id: Option<String>,
    #[serde(default)]
    pub task_id: Option<String>,
    #[serde(default)]
    pub user_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// Writer identity/provenance. Distinct from `scope`, `user_id`, and project routing keys.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub author_id: Option<String>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_opt_finite_f32"
    )]
    pub confidence: Option<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub relations: Vec<Relation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub record_kind: Option<RecordKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence_ref: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supersedes_id: Option<String>,
}

/// Invariant: `confidence` is validated to be finite and within `0.0..=1.0` on write via
/// `validate_confidence()`. IEEE `-0.0 == 0.0` holds under `PartialEq`.
impl Eq for StoreMemory {}

impl StoreMemory {
    /// Attach the optional OKF presentation fields using Artesian's existing import metadata.
    pub fn with_concept_fields(mut self, kind: Option<String>, title: Option<String>) -> Self {
        for (key, value) in [("okf_type", kind), ("heading", title)] {
            if let Some(value) = value.filter(|v| !v.trim().is_empty()) {
                self.metadata.insert(key.into(), value);
            }
        }
        self
    }

    pub fn atom(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            tags: Vec::new(),
            metadata: BTreeMap::new(),
            tier: MemoryTier::L1Atom,
            node_id: None,
            created_at: None,
            scope: None,
            agent_id: None,
            session_id: None,
            task_id: None,
            user_id: None,
            project: None,
            source: None,
            author_id: None,
            confidence: None,
            relations: Vec::new(),
            record_kind: None,
            evidence_ref: None,
            supersedes_id: None,
        }
    }

    pub fn with_record_kind(mut self, kind: RecordKind) -> Self {
        self.record_kind = Some(kind);
        self
    }

    pub fn with_evidence_ref(mut self, evidence_ref: impl Into<String>) -> Self {
        self.evidence_ref = Some(evidence_ref.into());
        self
    }

    pub fn with_supersedes_id(mut self, supersedes_id: impl Into<String>) -> Self {
        self.supersedes_id = Some(supersedes_id.into());
        self
    }

    pub fn validate_record_semantics(&self) -> MemoryResult<()> {
        if self.record_kind == Some(RecordKind::Record)
            && self
                .evidence_ref
                .as_deref()
                .is_none_or(|value| value.trim().is_empty())
        {
            return Err(MemoryError::MissingEvidenceRef);
        }
        Ok(())
    }

    pub fn validate_confidence(&self) -> MemoryResult<()> {
        if let Some(confidence) = self.confidence
            && !(0.0..=1.0).contains(&confidence)
        {
            return Err(MemoryError::InvalidConfidence(confidence));
        }
        Ok(())
    }
}

fn deserialize_opt_finite_f32<'de, D>(deserializer: D) -> Result<Option<f32>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = Option::<f32>::deserialize(deserializer)?;
    if let Some(v) = value
        && !v.is_finite()
    {
        return Err(serde::de::Error::custom(format!(
            "confidence must be finite, got {v}"
        )));
    }
    Ok(value)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProcedureStep {
    pub run: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guard: Option<String>,
}

impl ProcedureStep {
    pub fn new(run: impl Into<String>, guard: Option<String>) -> Self {
        Self {
            run: run.into(),
            guard,
        }
    }
}

pub fn insert_skill_procedure_metadata(
    metadata: &mut BTreeMap<String, String>,
    procedure: &[ProcedureStep],
) -> MemoryResult<()> {
    if procedure.is_empty() {
        metadata.remove(SKILL_PROCEDURE_METADATA_KEY);
        return Ok(());
    }
    metadata.insert(
        SKILL_PROCEDURE_METADATA_KEY.to_string(),
        serde_json::to_string(procedure)?,
    );
    Ok(())
}

pub fn skill_procedure_from_metadata(
    metadata: &BTreeMap<String, String>,
) -> MemoryResult<Option<Vec<ProcedureStep>>> {
    metadata
        .get(SKILL_PROCEDURE_METADATA_KEY)
        .map(|raw| serde_json::from_str(raw).map_err(MemoryError::from))
        .transpose()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetractReport {
    pub retracted: MemoryRecord,
    pub supersede: MemoryRecord,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ForgetReport {
    pub node_id: String,
    pub deleted_points: usize,
    pub scrubbed_artifacts: usize,
    pub audit_recorded: bool,
}

/// Explicit sort order for `memory.find` queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum MemorySort {
    Relevance,
    #[serde(alias = "created_desc")]
    CreatedDesc,
    #[serde(alias = "updated_desc")]
    UpdatedDesc,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryQuery {
    pub text: String,
    pub limit: usize,
    /// Require every listed tag, with exact case-sensitive matching.
    pub tags: Vec<String>,
    /// If this list has entries, require at least one of these exact tags as well.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags_any: Vec<String>,
    pub node_id: Option<String>,
    /// Optional batch of logical `node_id` (or record `id`) targets.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub node_ids: Vec<String>,
    #[serde(default)]
    pub scope: Option<MemoryScope>,
    #[serde(default)]
    pub agent_id: Option<String>,
    #[serde(default)]
    pub session_id: Option<String>,
    #[serde(default)]
    pub task_id: Option<String>,
    #[serde(default)]
    pub user_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    /// When `true`, maintenance scans (`upkeep`) traverse all projects inside the collection
    /// instead of defaulting `project: None` to `"shared"`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub all_projects: bool,
    /// Require this exact knowledge layer; unclassified records do not match.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub record_kind: Option<RecordKind>,
    /// When `true`, include `Archived` records in results. Default `false` (exclude archived).
    #[serde(default)]
    pub include_archived: bool,
    /// When `true`, include `Retracted` records in results. Default `false` (exclude retracted).
    #[serde(default)]
    pub include_retracted: bool,
    /// Per-call override for access-count write-back (`last_access` / `access_count`).
    /// `Some(false)` makes this recall strictly read-only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub track_access: Option<bool>,
    /// Sort order override for returned hits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sort_by: Option<MemorySort>,
    /// When `true`, include untrusted local annotations from `metadata["artesian.v2.ext"]`.
    /// Default `false` (excluded from default recall to avoid prompt-injection leakage).
    #[serde(default)]
    pub with_annotations: bool,
    /// When `true` (default), exclude `T4`, `superseded`, `retracted`, and `archived` records.
    /// Overridden when `include_history` is `true`.
    #[serde(default = "default_true")]
    pub latest_only: bool,
    /// When `true`, include historical/superseded/retracted/archived/T4 records.
    #[serde(default)]
    pub include_history: bool,
    /// GraphRAG retrieval mode (`hybrid`, `local`, `global`, `drift`).
    #[serde(default)]
    pub mode: crate::SearchMode,
}

const fn default_true() -> bool {
    true
}

impl MemoryQuery {
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            limit: 10,
            tags: Vec::new(),
            tags_any: Vec::new(),
            node_id: None,
            node_ids: Vec::new(),
            scope: None,
            agent_id: None,
            session_id: None,
            task_id: None,
            user_id: None,
            project: None,
            all_projects: false,
            record_kind: None,
            include_archived: false,
            include_retracted: false,
            track_access: None,
            sort_by: None,
            with_annotations: false,
            latest_only: true,
            include_history: false,
            mode: crate::SearchMode::Hybrid,
        }
    }

    /// Returns `true` when this query should restrict results to current/active non-T4 records.
    #[deprecated(
        note = "use record_matches_history or check `self.latest_only && !self.include_history` directly"
    )]
    pub fn enforces_latest_only(&self) -> bool {
        self.latest_only && !self.include_history
    }

    /// Returns `true` when a record is eligible under `latest_only` filtering
    /// (not `T4`, not `superseded`/`retracted`/`archived`).
    pub fn record_matches_history(&self, record: &MemoryRecord) -> bool {
        if self.include_history || !self.latest_only {
            return true;
        }
        if crate::graph::is_retraction_tombstone(record)
            && !(self.include_archived || self.include_retracted)
        {
            return false;
        }
        let state_ok = match record.state {
            MemoryState::Active => true,
            MemoryState::Archived => self.include_archived,
            MemoryState::Retracted => self.include_archived || self.include_retracted,
        };
        if !state_ok {
            return false;
        }
        if record
            .metadata
            .get(crate::v2_ext::TRUST_TIER_METADATA_KEY)
            .is_some_and(|v| v.trim().eq_ignore_ascii_case("t4"))
        {
            return false;
        }
        for key in [crate::v2_ext::LIFECYCLE_STATE_METADATA_KEY, "status"] {
            if let Some(val) = record.metadata.get(key) {
                let lower = val.trim().to_ascii_lowercase();
                let blocked = match lower.as_str() {
                    "superseded" => true,
                    "archived" => !self.include_archived,
                    "retracted" => !(self.include_archived || self.include_retracted),
                    _ => false,
                };
                if blocked {
                    return false;
                }
            }
        }
        true
    }

    pub fn with_limit(mut self, limit: usize) -> Self {
        self.limit = limit;
        self
    }

    pub fn with_project(mut self, project: impl Into<String>) -> Self {
        self.project = normalize_project(project.into());
        self
    }

    /// Add required tags and set the optional alternative tag list.
    pub fn with_tags(mut self, tags_all: Vec<String>, tags_any: Vec<String>) -> Self {
        self.tags.extend(tags_all);
        self.tags_any = tags_any;
        self
    }

    pub fn with_record_kind(mut self, kind: RecordKind) -> Self {
        self.record_kind = Some(kind);
        self
    }

    pub(crate) fn matches_record_kind(&self, record: &MemoryRecord) -> bool {
        self.record_kind
            .is_none_or(|kind| record.record_kind == Some(kind))
    }

    pub(crate) fn has_tag_filter(&self) -> bool {
        !self.tags.is_empty() || !self.tags_any.is_empty()
    }

    pub(crate) fn matches_tags(&self, tags: &[String]) -> bool {
        self.tags.iter().all(|tag| tags.contains(tag))
            && (self.tags_any.is_empty() || self.tags_any.iter().any(|tag| tags.contains(tag)))
    }

    pub fn has_node_filter(&self) -> bool {
        self.node_id.is_some() || !self.node_ids.is_empty()
    }

    pub fn has_explicit_filter(&self) -> bool {
        self.has_node_filter()
            || self.has_tag_filter()
            || self.user_id.is_some()
            || self.scope.is_some()
            || self.agent_id.is_some()
            || self.session_id.is_some()
            || self.task_id.is_some()
            || self.record_kind.is_some()
    }

    pub fn is_filter_only(&self) -> bool {
        self.text.trim().is_empty()
            && (self.has_explicit_filter() || self.sort_by.is_some() || self.project.is_some())
    }

    pub fn effective_project(&self) -> &str {
        self.project.as_deref().unwrap_or(SHARED_PROJECT)
    }
}

pub fn normalize_project(project: impl Into<String>) -> Option<String> {
    let project = project.into();
    let project = project.trim();
    (!project.is_empty()).then(|| project.to_string())
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecallTelemetry {
    /// Number of distinct session IDs between the record's write session and the recall session.
    /// `None` means neither session_id nor corpus timestamps were sufficient to infer it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_distance: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SearchSource {
    Keyword,
    Vector,
    Hybrid,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchHit {
    pub record: MemoryRecord,
    pub score: f32,
    pub source: SearchSource,
    #[serde(default, skip_serializing_if = "RecallTelemetry::is_empty")]
    pub telemetry: RecallTelemetry,
}

impl SearchHit {
    pub fn keyword(record: MemoryRecord, score: f32) -> Self {
        Self {
            record,
            score,
            source: SearchSource::Keyword,
            telemetry: RecallTelemetry::default(),
        }
    }
}

impl RecallTelemetry {
    pub fn is_empty(&self) -> bool {
        self.session_distance.is_none()
    }
}

pub fn annotate_session_distances(
    hits: &mut [SearchHit],
    corpus: &[MemoryRecord],
    current_session_id: Option<&str>,
) {
    let mut session_times: BTreeMap<String, DateTime<Utc>> = BTreeMap::new();
    for record in corpus.iter().chain(hits.iter().map(|hit| &hit.record)) {
        let Some(session_id) = record.session_id.as_ref().filter(|value| !value.is_empty()) else {
            continue;
        };
        session_times
            .entry(session_id.clone())
            .and_modify(|seen_at| *seen_at = (*seen_at).max(record.created_at))
            .or_insert(record.created_at);
    }
    if let Some(session_id) = current_session_id.filter(|value| !value.is_empty()) {
        session_times
            .entry(session_id.to_string())
            .or_insert_with(Utc::now);
    }

    if session_times.is_empty() {
        return;
    }

    let mut ordered = session_times.into_iter().collect::<Vec<_>>();
    ordered.sort_by(|left, right| left.1.cmp(&right.1).then_with(|| left.0.cmp(&right.0)));
    let ranks = ordered
        .iter()
        .enumerate()
        .map(|(index, (session_id, _))| (session_id.clone(), index))
        .collect::<BTreeMap<_, _>>();
    let current_rank = current_session_id
        .and_then(|session_id| ranks.get(session_id).copied())
        .unwrap_or_else(|| ordered.len().saturating_sub(1));

    for hit in hits {
        hit.telemetry.session_distance = hit
            .record
            .session_id
            .as_ref()
            .and_then(|session_id| ranks.get(session_id).copied())
            .map(|record_rank| current_rank.saturating_sub(record_rank))
            .or_else(|| {
                let newer_sessions = ordered
                    .iter()
                    .filter(|(_, created_at)| *created_at > hit.record.created_at)
                    .count();
                (newer_sessions > 0).then_some(newer_sessions)
            });
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RrfOptions {
    pub rank_constant: f32,
    pub limit: usize,
}

impl Default for RrfOptions {
    fn default() -> Self {
        Self {
            rank_constant: 60.0,
            limit: 10,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v05_json_has_no_record_layer_fields() {
        let record: MemoryRecord = serde_json::from_str(
            r#"{
            "id":"legacy", "node_id":"node:legacy", "content":"legacy memory",
            "tags":[], "metadata":{}, "tier":"l1-atom", "created_at":"2025-01-01T00:00:00Z"
        }"#,
        )
        .unwrap();
        assert_eq!(
            (
                record.record_kind,
                &record.evidence_ref,
                &record.supersedes_id
            ),
            (None, &None, &None)
        );
        let value = serde_json::to_value(record).unwrap();
        for key in ["record_kind", "evidence_ref", "supersedes_id"] {
            assert!(value.get(key).is_none());
        }
    }

    #[test]
    fn record_kind_uses_lowercase_names() {
        for (kind, name) in [
            (RecordKind::State, "state"),
            (RecordKind::History, "history"),
            (RecordKind::Record, "record"),
        ] {
            assert_eq!(kind.to_string(), name);
            assert_eq!(name.parse::<RecordKind>().unwrap(), kind);
            assert_eq!(serde_json::to_value(kind).unwrap(), name);
        }
        assert!("unknown".parse::<RecordKind>().is_err());
    }

    #[test]
    fn only_records_require_nonblank_evidence() {
        let mut memory = StoreMemory::atom("claim").with_evidence_ref(" \t");
        for kind in [None, Some(RecordKind::State), Some(RecordKind::History)] {
            memory.record_kind = kind;
            assert!(memory.validate_record_semantics().is_ok());
        }
        memory.record_kind = Some(RecordKind::Record);
        assert!(matches!(
            memory.validate_record_semantics(),
            Err(MemoryError::MissingEvidenceRef)
        ));
        assert!(
            memory
                .with_evidence_ref("ledger#7")
                .validate_record_semantics()
                .is_ok()
        );
    }

    #[test]
    fn m3_serde_rejects_non_finite_confidence() {
        let mut store = StoreMemory::atom("hello");
        store.confidence = Some(0.5);
        let mut val = serde_json::to_value(&store).unwrap();
        val["confidence"] = serde_json::json!(0.5);
        assert!(serde_json::from_value::<StoreMemory>(val).is_ok());

        // TOML supports literal `nan` / `inf` floats directly.
        let toml_nan = "content = \"hello\"\ntier = \"l1_atom\"\nconfidence = nan\n";
        assert!(toml::from_str::<StoreMemory>(toml_nan).is_err());

        let toml_inf = "content = \"hello\"\ntier = \"l1_atom\"\nconfidence = inf\n";
        assert!(toml::from_str::<StoreMemory>(toml_inf).is_err());

        let rec_nan = format!(
            "id = \"r1\"\nnode_id = \"n1\"\ncontent = \"hello\"\ntags = []\ntier = \"l1_atom\"\ncreated_at = \"{}\"\nconfidence = nan\n[metadata]\n",
            chrono::Utc::now().to_rfc3339()
        );
        assert!(toml::from_str::<MemoryRecord>(&rec_nan).is_err());
    }
}
