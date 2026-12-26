// SPDX-License-Identifier: Apache-2.0

use std::{cmp::Reverse, collections::BTreeMap, sync::Arc};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::{
    MemoryBackend, MemoryError, MemoryId, MemoryQuery, MemoryRecord, MemoryResult, MemoryScope,
    MemoryState, MemoryTier, StoreMemory, files::matches_tenancy,
};

pub const DEFAULT_SESSION_COMPONENT: &str = "default";
pub const SESSION_RECORD_TAG: &str = "artesian-session";
pub const SESSION_RECORD_SOURCE: &str = "artesian-session";
const FORMAT_KEY: &str = "session_format";
const WHOLE_JSON: &str = "ocf-json";

/// Agent-agnostic address for a resumable session.
///
/// `agent_id` is intentionally absent: producers record themselves in the OCF manifest's
/// `session.handed_off_from`, while consumers resolve by `(user_id, session_id, task_id)`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SessionKey {
    pub user_id: String,
    pub session_id: String,
    pub task_id: String,
}

impl SessionKey {
    pub fn new(
        user_id: Option<String>,
        session_id: Option<String>,
        task_id: Option<String>,
    ) -> Self {
        Self {
            user_id: normalize_component(user_id),
            session_id: normalize_component(session_id),
            task_id: normalize_component(task_id),
        }
    }

    pub fn default_session() -> Self {
        Self::default()
    }

    pub fn is_default(&self) -> bool {
        self.user_id == DEFAULT_SESSION_COMPONENT
            && self.session_id == DEFAULT_SESSION_COMPONENT
            && self.task_id == DEFAULT_SESSION_COMPONENT
    }

    pub fn node_id(&self) -> String {
        Self::node_id_for([&self.user_id, &self.session_id, &self.task_id])
    }

    fn node_id_for([user, session, task]: [&str; 3]) -> String {
        let mut hasher = Sha256::new();
        hasher.update(user.as_bytes());
        hasher.update([0]);
        hasher.update(session.as_bytes());
        hasher.update([0]);
        hasher.update(task.as_bytes());
        format!("session:{:x}", hasher.finalize())
    }
}

impl Default for SessionKey {
    fn default() -> Self {
        Self {
            user_id: DEFAULT_SESSION_COMPONENT.to_string(),
            session_id: DEFAULT_SESSION_COMPONENT.to_string(),
            task_id: DEFAULT_SESSION_COMPONENT.to_string(),
        }
    }
}

/// Persisted OCF handoff bundle for one [`SessionKey`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Session {
    pub key: SessionKey,
    pub manifest: Value,
    pub schema: Value,
    pub snapshot: Value,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub qualify: Vec<Value>,
    pub updated_at: DateTime<Utc>,
}

impl Session {
    pub fn new(
        key: SessionKey,
        manifest: Value,
        schema: Value,
        snapshot: Value,
        qualify: Vec<Value>,
    ) -> Self {
        Self {
            key,
            manifest,
            schema,
            snapshot,
            qualify,
            updated_at: Utc::now(),
        }
    }

    pub fn handed_off_from(&self) -> Option<String> {
        self.manifest
            .get("session")
            .and_then(|session| session.get("handed_off_from"))
            .and_then(Value::as_str)
            .map(ToString::to_string)
    }

    pub fn entry_count(&self) -> usize {
        self.snapshot
            .get("entries")
            .and_then(Value::as_array)
            .map_or(0, Vec::len)
    }

    pub fn token_count(&self) -> Option<usize> {
        self.snapshot
            .get("token_count")
            .and_then(Value::as_u64)
            .and_then(|value| usize::try_from(value).ok())
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SessionListFilter {
    pub namespace: Option<String>,
    pub user_id: Option<String>,
    pub session_id: Option<String>,
    pub task_id: Option<String>,
}

impl SessionListFilter {
    pub(crate) fn records_query(&self) -> MemoryQuery {
        let mut query = MemoryQuery::new("").with_limit(usize::MAX);
        query.tags.push(SESSION_RECORD_TAG.to_owned());
        query.scope = Some(MemoryScope::Session);
        query.project = self.namespace.clone();
        query.user_id = self
            .user_id
            .clone()
            .map(|value| normalize_component(Some(value)));
        query.session_id = self
            .session_id
            .clone()
            .map(|value| normalize_component(Some(value)));
        query.task_id = self
            .task_id
            .clone()
            .map(|value| normalize_component(Some(value)));
        query
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionSummary {
    pub key: SessionKey,
    pub updated_at: DateTime<Utc>,
    pub handed_off_from: Option<String>,
    pub entry_count: usize,
    pub token_count: Option<usize>,
}

impl From<&Session> for SessionSummary {
    fn from(session: &Session) -> Self {
        Self {
            key: session.key.clone(),
            updated_at: session.updated_at,
            handed_off_from: session.handed_off_from(),
            entry_count: session.entry_count(),
            token_count: session.token_count(),
        }
    }
}

/// The most recent matching checkpoint and the other matching session keys with their dates.
pub struct SessionTaskMatch {
    pub session: Session,
    pub alternatives: Vec<(SessionKey, DateTime<Utc>)>,
}

struct Revision<T> {
    created_at: DateTime<Utc>,
    id: MemoryId,
    value: T,
}

#[derive(Clone)]
pub struct SessionStore {
    backend: Arc<dyn MemoryBackend>,
    namespace: Option<String>,
}

impl SessionStore {
    pub fn new(backend: Arc<dyn MemoryBackend>) -> Self {
        Self {
            backend,
            namespace: None,
        }
    }

    pub fn with_namespace(mut self, namespace: Option<&str>) -> MemoryResult<Self> {
        if let Some(scope) = crate::ResolvedScope::for_project(namespace.unwrap_or_default())? {
            if scope.boundary_id.is_none() {
                return Err(MemoryError::InvalidFile(
                    "checkpoint requires a complete namespace".into(),
                ));
            }
            self.namespace = Some(scope.namespace_path);
        }
        Ok(self)
    }

    pub async fn store(&self, mut session: Session) -> MemoryResult<SessionSummary> {
        if let Some(namespace) = &self.namespace {
            if session
                .manifest
                .get("default_namespace")
                .and_then(Value::as_str)
                .is_some_and(|existing| existing != namespace)
            {
                return Err(MemoryError::InvalidFile(
                    "checkpoint namespace mismatch".into(),
                ));
            }
            session.manifest["default_namespace"] = Value::from(namespace.as_str());
        }
        Self::store_to(self.backend.as_ref(), session).await
    }

    /// Write a complete checkpoint using an already borrowed memory backend.
    pub async fn store_to(
        backend: &dyn MemoryBackend,
        mut session: Session,
    ) -> MemoryResult<SessionSummary> {
        session.updated_at = Utc::now();
        let key = session.key.clone();
        let namespace = session
            .manifest
            .get("default_namespace")
            .and_then(Value::as_str);
        let scope = crate::ResolvedScope::for_project(namespace.unwrap_or_default())?;
        if scope
            .as_ref()
            .is_some_and(|scope| scope.boundary_id.is_none() || scope.owner != key.user_id)
        {
            return Err(MemoryError::InvalidFile(
                "checkpoint owner does not match the namespace".into(),
            ));
        }
        let content = serde_json::to_string(&session)?;
        let metadata = BTreeMap::from([
            ("record_type".to_string(), SESSION_RECORD_TAG.to_string()),
            (FORMAT_KEY.to_string(), WHOLE_JSON.to_string()),
        ]);
        backend
            .store(StoreMemory {
                content,
                tags: vec![SESSION_RECORD_TAG.to_string()],
                metadata,
                tier: MemoryTier::L2Scenario,
                node_id: Some(key.node_id()),
                created_at: Some(session.updated_at),
                scope: Some(MemoryScope::Session),
                agent_id: None,
                session_id: Some(key.session_id.clone()),
                task_id: Some(key.task_id.clone()),
                user_id: Some(key.user_id.clone()),
                project: scope.map(|scope| scope.namespace_path),
                source: Some(SESSION_RECORD_SOURCE.to_string()),
                author_id: None,
                confidence: Some(1.0),
                record_kind: None,
                evidence_ref: None,
                supersedes_id: None,
                relations: Vec::new(),
            })
            .await?;
        Ok(SessionSummary::from(&session))
    }

    pub async fn load(&self, key: &SessionKey) -> MemoryResult<Option<Session>> {
        self.latest_revisions(
            SessionListFilter {
                namespace: self.namespace.clone(),
                user_id: Some(key.user_id.clone()),
                session_id: Some(key.session_id.clone()),
                task_id: Some(key.task_id.clone()),
            },
            None,
            |_, record| record,
        )
        .await?
        .remove(key)
        .map(|revision| session_from_record(key, &revision.value))
        .transpose()
    }

    pub async fn list(&self, filter: SessionListFilter) -> MemoryResult<Vec<SessionSummary>> {
        self.latest_revisions(
            SessionListFilter {
                namespace: self.namespace.clone().or(filter.namespace.clone()),
                ..filter
            },
            None,
            |key, record| {
                session_from_record(key, &record).map(|session| SessionSummary::from(&session))
            },
        )
        .await?
        .into_values()
        .map(|revision| revision.value)
        .collect()
    }

    /// Match a substring of the task ID without regard to case, preferring the latest revision.
    /// A missing user selector considers all users in the backend's usual project scope.
    pub async fn load_by_task(
        &self,
        task_query: &str,
        user_id: Option<String>,
    ) -> MemoryResult<Option<SessionTaskMatch>> {
        let task_query = task_query.to_lowercase();
        let filter = SessionListFilter {
            namespace: self.namespace.clone(),
            user_id,
            ..SessionListFilter::default()
        };
        let query = filter.records_query();
        let mut matches: Vec<_> = self
            .latest_revisions(filter, Some(&task_query), |key, record| {
                session_updated_at(key, &record).unwrap_or(record.created_at)
            })
            .await?
            .into_iter()
            .collect();
        matches.sort_by_key(|(_, revision)| Reverse(revision.value));
        let mut matches = matches.into_iter();
        let Some((key, revision)) = matches.next() else {
            return Ok(None);
        };
        // The finder keeps only identity and timestamps for alternative checkpoints. Recheck
        // the selected physical record in case it changed or disappeared during the scan.
        let matches_revision = |record: &MemoryRecord| {
            record.id == revision.id
                && record.created_at == revision.created_at
                && checkpoint_key(record, &query).as_ref() == Some(&key)
        };
        let mut record = self
            .backend
            .get_node(revision.id.as_str())
            .await?
            .filter(matches_revision);
        if record.is_none() {
            // Third-party backends may only implement get_node for the logical ID.
            self.backend
                .visit_session_records(
                    SessionListFilter {
                        namespace: self.namespace.clone(),
                        user_id: Some(key.user_id.clone()),
                        session_id: Some(key.session_id.clone()),
                        task_id: Some(key.task_id.clone()),
                    },
                    &mut |candidate| {
                        if matches_revision(&candidate) {
                            record = Some(candidate);
                        }
                        Ok(())
                    },
                )
                .await?;
        }
        let record = record.ok_or_else(|| {
            checkpoint_error(&key, "the selected record changed during lookup; retry")
        })?;
        let session = session_from_record(&key, &record)?;
        if session.updated_at != revision.value {
            return Err(checkpoint_error(
                &key,
                "the selected record changed during lookup; retry",
            ));
        }
        Ok(Some(SessionTaskMatch {
            session,
            alternatives: matches
                .map(|(key, revision)| (key, revision.value))
                .collect(),
        }))
    }

    async fn latest_revisions<T: Send>(
        &self,
        filter: SessionListFilter,
        task_substring: Option<&str>,
        mut project: impl FnMut(&SessionKey, MemoryRecord) -> T + Send,
    ) -> MemoryResult<BTreeMap<SessionKey, Revision<T>>> {
        let query = filter.records_query();
        let mut latest: BTreeMap<SessionKey, Revision<T>> = BTreeMap::new();
        self.backend
            .visit_session_records(filter, &mut |record| {
                if let Some(key) = checkpoint_key(&record, &query)
                    && task_substring
                        .is_none_or(|substring| key.task_id.to_lowercase().contains(substring))
                    && latest.get(&key).is_none_or(|current| {
                        (record.created_at, &record.id) > (current.created_at, &current.id)
                    })
                {
                    let revision = Revision {
                        created_at: record.created_at,
                        id: record.id.clone(),
                        value: project(&key, record),
                    };
                    latest.insert(key, revision);
                }
                Ok(())
            })
            .await?;
        Ok(latest)
    }
}

pub fn is_session_record(record: &MemoryRecord) -> bool {
    record.source.as_deref() == Some(SESSION_RECORD_SOURCE)
        || record.source.as_deref() == Some("_sessions")
        || record
            .tags
            .iter()
            .any(|tag| tag == SESSION_RECORD_TAG || tag == "_sessions")
        || record.node_id.starts_with("session:")
        || record.node_id.starts_with("_sessions:")
        || record.node_id.starts_with("_sessions/")
        || record
            .metadata
            .get("collection")
            .is_some_and(|c| c == "_sessions")
        || is_raw_session_envelope(&record.content)
}

fn is_raw_session_envelope(content: &str) -> bool {
    let prefix: String = content
        .chars()
        .filter(|c| !c.is_whitespace())
        .take(24)
        .collect();
    prefix.starts_with("{\"key\":{\"user_id\":")
}

pub fn query_requests_session_records(query: &MemoryQuery) -> bool {
    query.scope == Some(MemoryScope::Session)
        || query.session_id.is_some()
        || query.tags.iter().any(|tag| tag == SESSION_RECORD_TAG)
        || query.tags_any.iter().any(|tag| tag == SESSION_RECORD_TAG)
        || query
            .node_id
            .as_deref()
            .is_some_and(|id| id.starts_with("session:"))
        || query.node_ids.iter().any(|id| id.starts_with("session:"))
}

pub(crate) fn matches_checkpoint_record(record: &MemoryRecord, query: &MemoryQuery) -> bool {
    record.state == MemoryState::Active
        && record.scope == Some(MemoryScope::Session)
        && record.tags.iter().any(|tag| tag == SESSION_RECORD_TAG)
        && record.source.as_deref() == Some(SESSION_RECORD_SOURCE)
        && query
            .project
            .as_ref()
            .is_none_or(|project| record.project.as_ref() == Some(project))
        && matches_tenancy(record, query)
}

fn checkpoint_key(record: &MemoryRecord, query: &MemoryQuery) -> Option<SessionKey> {
    if !matches_checkpoint_record(record, query) {
        return None;
    }
    let key = SessionKey {
        user_id: record.user_id.clone()?,
        session_id: record.session_id.clone()?,
        task_id: record.task_id.clone()?,
    };
    let node_id = key.node_id();
    (record.node_id == node_id || record.metadata.get("parent_node") == Some(&node_id))
        .then_some(key)
}

fn is_whole_record(key: &SessionKey, record: &MemoryRecord) -> bool {
    record.node_id == key.node_id()
        && !record.metadata.contains_key("parent_node")
        && !record.metadata.contains_key("reconstructed")
}

fn session_updated_at(key: &SessionKey, record: &MemoryRecord) -> Option<DateTime<Utc>> {
    #[derive(Deserialize)]
    struct Timestamp {
        updated_at: DateTime<Utc>,
    }

    // Imported intact checkpoints can have different record and packet timestamps.
    // Deserialize only the date for fuzzy ordering. Decode the chosen packet after selection.
    if !is_whole_record(key, record) {
        return None;
    }
    serde_json::from_str::<Timestamp>(&record.content)
        .ok()
        .map(|timestamp| timestamp.updated_at)
}

fn checkpoint_error(key: &SessionKey, reason: &str) -> MemoryError {
    MemoryError::Backend(format!(
        "checkpoint for user_id={} session_id={} task_id={} cannot be restored: {reason}",
        key.user_id, key.session_id, key.task_id,
    ))
}

fn session_from_record(key: &SessionKey, record: &MemoryRecord) -> MemoryResult<Session> {
    let incompatible = |reason: &str| {
        checkpoint_error(
            key,
            &format!("{reason}. Create a new checkpoint from the original session if available"),
        )
    };
    if !is_whole_record(key, record) {
        return Err(incompatible(
            "stored as legacy search chunks without the original JSON",
        ));
    }
    if record
        .metadata
        .get(FORMAT_KEY)
        .is_some_and(|format| format != WHOLE_JSON)
    {
        return Err(incompatible("unsupported checkpoint format"));
    }
    let id = record.id.as_str();
    if !record.metadata.contains_key(FORMAT_KEY)
        && record
            .metadata
            .get("record_type")
            .is_some_and(|kind| kind == SESSION_RECORD_TAG)
        && id.len() == 64
        && id
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
        && crate::identity::stable_record_id(record) != record.id
    {
        // Old writers assigned the ID before chunking. Even one syntactically valid
        // JSON row could have lost separators or whitespace inside string fields.
        return Err(incompatible(
            "legacy content does not match the checkpoint's original ID",
        ));
    }
    let session: Session = serde_json::from_str(&record.content)
        .map_err(|error| incompatible(&format!("invalid session JSON ({error})")))?;
    if session.key != *key {
        return Err(incompatible(
            "the stored session identity does not match the record",
        ));
    }
    Ok(session)
}

#[cfg(feature = "vector")]
pub(crate) fn is_whole_checkpoint(
    metadata: &BTreeMap<String, String>,
    scope: Option<MemoryScope>,
    source: Option<&str>,
    tags: &[String],
    node_id: Option<&str>,
    identity: [Option<&str>; 3],
) -> bool {
    metadata
        .get(FORMAT_KEY)
        .is_some_and(|format| format == WHOLE_JSON)
        && metadata
            .get("record_type")
            .is_some_and(|kind| kind == SESSION_RECORD_TAG)
        && scope == Some(MemoryScope::Session)
        && source == Some(SESSION_RECORD_SOURCE)
        && tags.iter().any(|tag| tag == SESSION_RECORD_TAG)
        && matches!(identity, [Some(user), Some(session), Some(task)]
            if node_id == Some(SessionKey::node_id_for([user, session, task]).as_str()))
}

fn normalize_component(value: Option<String>) -> String {
    value
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| DEFAULT_SESSION_COMPONENT.to_string())
}
