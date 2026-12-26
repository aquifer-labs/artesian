// SPDX-License-Identifier: Apache-2.0

use std::{
    cmp::Reverse,
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use chrono::{DateTime, Utc};
use futures_util::{FutureExt, future::BoxFuture};
use serde::{Deserialize, Serialize};
use tokio::{fs, io::AsyncWriteExt};

use crate::{
    MemoryBackend, MemoryError, MemoryId, MemoryQuery, MemoryRecord, MemoryResult, MemoryScope,
    MemoryState, MemoryTier, RecordKind, Relation, RetractReport, SearchHit, SearchSource,
    SessionLaneLock, SessionListFilter, StoreMemory, annotate_session_distances,
    decay::{DecayConfig, retrieval_strength},
    goal::GoalEvidence,
    graph::{by_entity_node_ids, neighbor_node_ids, normalize_relations, records_by_node_ids},
    identity::stable_memory_id,
    revision::{
        GROUP, ProjectionChange, QualifiedNode, is_staged, stage_record, validate_projection,
    },
    session::matches_checkpoint_record,
};

#[derive(Debug, Clone)]
pub struct FilesBackend {
    root: PathBuf,
    /// When `true` (the default), every `find` call bumps `access_count` and sets
    /// `last_access` on returned records (best-effort, non-blocking writeback).
    track_access: bool,
    /// Configuration for recency-aware soft-decay re-ranking at retrieval time.
    /// Records without `last_access` are unaffected (strength = 1.0).
    decay_config: DecayConfig,
}

impl FilesBackend {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            track_access: true,
            decay_config: DecayConfig::default(),
        }
    }

    /// Disable or enable access tracking for this backend instance.
    pub fn with_track_access(mut self, enabled: bool) -> Self {
        self.track_access = enabled;
        self
    }

    /// Override the recency-decay configuration used at retrieval time.
    pub fn with_decay_config(mut self, config: DecayConfig) -> Self {
        self.decay_config = config;
        self
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn memory_dir(&self) -> PathBuf {
        self.root.join("memory")
    }

    fn record_path(&self, date_tag: &str, id: &MemoryId) -> PathBuf {
        self.memory_dir().join(date_tag).join(format!("{id}.md"))
    }

    fn load_records(&self) -> MemoryResult<Vec<MemoryRecord>> {
        let mut records = Vec::new();
        self.visit_records(&mut |record| {
            records.push(record);
            Ok(())
        })?;
        records.sort_by_key(|record| Reverse(record.created_at));
        Ok(records)
    }

    fn visit_records(
        &self,
        visit: &mut impl FnMut(MemoryRecord) -> MemoryResult<()>,
    ) -> MemoryResult<()> {
        let memory_dir = self.memory_dir();
        let read_root = if memory_dir.exists() {
            memory_dir
        } else if self.root.exists() {
            self.root.clone()
        } else {
            return Ok(());
        };
        visit_records(&read_root, visit)
    }

    async fn mark_derivations(&self, sources: &[MemoryRecord]) -> MemoryResult<()> {
        for record in crate::revision::affected_claims(&self.load_records()?, sources) {
            if let Some((path, _)) = self.load_record_with_path(record.id.as_str())? {
                write_record_atomically(&path, render_record(&record)?).await?;
            }
        }
        Ok(())
    }

    async fn ensure_reserved_files(&self) -> MemoryResult<()> {
        let memory_dir = self.memory_dir();
        fs::create_dir_all(&memory_dir).await?;
        let index = memory_dir.join("index.md");
        if !index.exists() {
            fs::write(
                &index,
                "---\ntype: index\ntitle: Artesian Memory Index\n---\n\n# Artesian Memory Index\n",
            )
            .await?;
        }
        let log = memory_dir.join("log.md");
        if !log.exists() {
            fs::write(
                &log,
                "---\ntype: log\ntitle: Artesian Memory Log\n---\n\n# Log\n",
            )
            .await?;
        }
        Ok(())
    }

    async fn append_update_log(&self, record: &MemoryRecord) -> MemoryResult<()> {
        let mut log = fs::OpenOptions::new()
            .append(true)
            .create(true)
            .open(self.memory_dir().join("log.md"))
            .await?;
        log.write_all(
            format!(
                "\n- {} stored memory `{}` node `{}`\n",
                record.created_at.to_rfc3339(),
                record.id,
                record.node_id
            )
            .as_bytes(),
        )
        .await?;
        log.flush().await?;
        Ok(())
    }

    fn load_record_with_path(
        &self,
        node_id: &str,
    ) -> MemoryResult<Option<(PathBuf, MemoryRecord)>> {
        let memory_dir = self.memory_dir();
        if !memory_dir.exists() {
            return Ok(None);
        }
        let mut paths = Vec::new();
        collect_paths(&memory_dir, &mut paths)?;
        let mut first = None;
        for path in paths {
            let text = std::fs::read_to_string(&path)?;
            let record = parse_record(&text)?;
            if is_staged(&record) {
                continue;
            }
            let managed = record.metadata.contains_key(GROUP);
            if managed && record.state != MemoryState::Active {
                continue;
            }
            if (managed && record.node_id == node_id) || record.id.as_str() == node_id {
                return Ok(Some((path, record)));
            }
            if first.is_none() && record.node_id == node_id {
                first = Some((path, record));
            }
        }
        Ok(first)
    }

    fn find_revision_record(&self, id: &MemoryId) -> MemoryResult<Option<PathBuf>> {
        match find_existing_record_path(&self.memory_dir(), id)? {
            Some(path) => Ok(Some(path)),
            None if self.root.exists() => find_existing_record_path(&self.root, id),
            None => Ok(None),
        }
    }

    fn find_scored(
        &self,
        query: MemoryQuery,
        score: impl FnMut(MemoryRecord) -> Option<SearchHit> + Send + 'static,
    ) -> BoxFuture<'_, MemoryResult<Vec<SearchHit>>> {
        async move {
            let now = Utc::now();
            let include_sessions = crate::query_requests_session_records(&query);
            let sort_by = query.sort_by;
            let limit = query.limit;
            let session_id = query.session_id.clone();
            let decay_config = self.decay_config.clone();

            let all_records = self.load_records()?;
            let mut hits = all_records
                .into_iter()
                // Exclude T4/superseded/retracted/archived unless include_history (or legacy flags) opt in.
                .filter(|record| !is_staged(record) && query.record_matches_history(record))
                .filter(|record| include_sessions || !crate::is_session_record(record))
                .filter(|record| {
                    matches_node_filter(record, query.node_id.as_deref(), &query.node_ids)
                })
                .filter(|record| {
                    query.matches_tags(&record.tags) && query.matches_record_kind(record)
                })
                .filter(|record| matches_tenancy(record, &query))
                .filter_map(score)
                .collect::<Vec<_>>();

            // Apply recency-aware soft-decay unless an explicit chronological sort was requested.
            // The stored `score` on the record is never mutated.
            match sort_by {
                Some(crate::types::MemorySort::CreatedDesc) => {
                    hits.sort_by(|left, right| {
                        right
                            .record
                            .created_at
                            .cmp(&left.record.created_at)
                            .then_with(|| left.record.id.as_str().cmp(right.record.id.as_str()))
                    });
                }
                Some(crate::types::MemorySort::UpdatedDesc) => {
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
                None | Some(crate::types::MemorySort::Relevance) => {
                    hits.sort_by(|left, right| {
                        let ls = left.score * retrieval_strength(&left.record, &decay_config, now);
                        let rs =
                            right.score * retrieval_strength(&right.record, &decay_config, now);
                        rs.partial_cmp(&ls)
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then_with(|| right.record.created_at.cmp(&left.record.created_at))
                    });
                }
            }
            hits.truncate(limit);
            annotate_session_distances(&mut hits, &self.load_records()?, session_id.as_deref());

            // Access tracking: bump access_count / last_access on returned records.
            // Best-effort, non-blocking: a failed write must never fail the query result.
            if self.track_access && query.track_access.unwrap_or(true) {
                let now = Utc::now();
                let memory_dir = self.memory_dir();
                for hit in &hits {
                    let memory_dir = memory_dir.clone();
                    let id = hit.record.id.clone();
                    // Fire-and-forget on the Tokio executor; errors are silently dropped.
                    tokio::spawn(async move {
                        let _ = track_record_access(&memory_dir, &id, now).await;
                    });
                }
            }

            Ok(hits)
        }
        .boxed()
    }
}

impl MemoryBackend for FilesBackend {
    fn control_journal(&self) -> Option<crate::control::ControlJournal> {
        Some(crate::control::ControlJournal::files(&self.root))
    }

    fn find(&self, query: MemoryQuery) -> BoxFuture<'_, MemoryResult<Vec<SearchHit>>> {
        let terms = query_terms(&query.text);
        // Ordinary tagged recall and filter-only lookups can browse records without text overlap.
        let keep_zero = query.has_tag_filter() || query.is_filter_only();
        self.find_scored(query, move |record| score_record(record, &terms, keep_zero))
    }

    fn scan_scoped_records(
        &self,
        mut query: MemoryQuery,
        _page_size: usize,
    ) -> BoxFuture<'_, MemoryResult<Vec<MemoryRecord>>> {
        query.track_access = Some(false);
        async move {
            let include_sessions = crate::query_requests_session_records(&query);
            let all_records = self.load_records()?;
            Ok(all_records
                .into_iter()
                .filter(|record| {
                    !is_staged(record)
                        && query.record_matches_history(record)
                        && (include_sessions || !crate::is_session_record(record))
                        && matches_node_filter(record, query.node_id.as_deref(), &query.node_ids)
                        && query.matches_tags(&record.tags)
                        && query.matches_record_kind(record)
                        && matches_tenancy(record, &query)
                })
                .collect())
        }
        .boxed()
    }

    fn find_goal_invariants(
        &self,
        query: MemoryQuery,
    ) -> BoxFuture<'_, MemoryResult<Vec<SearchHit>>> {
        let evidence = GoalEvidence::new(&query.text);
        if evidence.is_empty() || query.limit == 0 {
            return async { Ok(Vec::new()) }.boxed();
        }
        self.find_scored(query, move |record| evidence.rank(record))
    }

    fn store(&self, memory: StoreMemory) -> BoxFuture<'_, MemoryResult<MemoryRecord>> {
        async move {
            let mut memory = memory;
            crate::scope::canonicalize_project(&mut memory.project, &mut memory.user_id)?;
            memory.validate_confidence()?;
            memory.validate_record_semantics()?;
            let collection = self.root.display().to_string();
            let _lane_guard = SessionLaneLock::for_root(&self.root)
                .acquire(&collection, memory.session_id.as_deref())
                .await?;
            let _guard = memory_write_lock(&self.memory_dir()).await?;
            let id = stable_memory_id(&memory);
            let existing_path = find_existing_record_path(&self.memory_dir(), &id)?;
            if let Some(path) = existing_path {
                let text = fs::read_to_string(path).await?;
                return parse_record(&text);
            }

            self.ensure_reserved_files().await?;
            let now = memory.created_at.unwrap_or_else(Utc::now);
            let date_tag = now.format("%Y-%m-%d").to_string();
            let node_id = memory
                .node_id
                .clone()
                .unwrap_or_else(|| format!("node:{id}"));
            let relations = normalize_relations(memory.relations.clone(), &node_id);
            let record = MemoryRecord {
                id,
                node_id,
                content: memory.content,
                tags: memory.tags,
                metadata: memory.metadata,
                tier: memory.tier,
                created_at: now,
                scope: memory.scope,
                agent_id: memory.agent_id,
                session_id: memory.session_id,
                task_id: memory.task_id,
                user_id: memory.user_id,
                project: memory.project,
                source: memory.source,
                author_id: memory.author_id,
                confidence: memory.confidence,
                record_kind: memory.record_kind,
                evidence_ref: memory.evidence_ref,
                supersedes_id: memory.supersedes_id,
                relations,
                last_access: None,
                access_count: 0,
                useful_count: 0,
                state: MemoryState::Active,
            };
            let path = self.record_path(&date_tag, &record.id);
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).await?;
            }
            write_record_atomically(&path, render_record(&record)?).await?;
            self.append_update_log(&record).await?;
            Ok(record)
        }
        .boxed()
    }

    fn revision_records(
        &self,
        node: QualifiedNode,
    ) -> BoxFuture<'_, MemoryResult<Vec<MemoryRecord>>> {
        async move {
            let mut rows = Vec::new();
            self.visit_records(&mut |record| {
                if node.matches(&record) {
                    rows.push(record);
                }
                Ok(())
            })?;
            Ok(rows)
        }
        .boxed()
    }

    fn stage_revision(
        &self,
        generation: MemoryId,
        body: StoreMemory,
    ) -> BoxFuture<'_, MemoryResult<Vec<MemoryRecord>>> {
        async move {
            let node = QualifiedNode::from_store(&body)
                .ok_or_else(|| MemoryError::InvalidFile("a revision requires a node".into()))?;
            let _guard = memory_write_lock(&self.memory_dir()).await?;
            if let Some(path) = self.find_revision_record(&generation)? {
                let record = parse_record(&fs::read_to_string(path).await?)?;
                validate_projection(&node, &generation, &record)?;
                return Ok(vec![record]);
            }
            self.ensure_reserved_files().await?;
            let record = stage_record(generation, body)?;
            let date = record.created_at.format("%Y-%m-%d").to_string();
            let path = self.record_path(&date, &record.id);
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).await?;
            }
            write_record_atomically(&path, render_record(&record)?).await?;
            self.append_update_log(&record).await?;
            Ok(vec![record])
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
            let _guard = memory_write_lock(&self.memory_dir()).await?;
            let mut rows = Vec::new();
            for id in ids {
                let path = self.find_revision_record(&id)?.ok_or_else(|| {
                    MemoryError::InvalidFile("revision record disappeared".into())
                })?;
                let mut record = parse_record(&fs::read_to_string(&path).await?)?;
                if id != record.id || !node.matches(&record) {
                    return Err(MemoryError::InvalidFile(
                        "revision points outside its qualified node".into(),
                    ));
                }
                if change.apply(&mut record) {
                    write_record_atomically(&path, render_record(&record)?).await?;
                }
                rows.push(record);
            }
            Ok(rows)
        }
        .boxed()
    }

    fn get_node(&self, node_id: &str) -> BoxFuture<'_, MemoryResult<Option<MemoryRecord>>> {
        let node_id = node_id.to_string();
        async move {
            let mut found: Option<MemoryRecord> = None;
            self.visit_records(&mut |record| {
                if !is_staged(&record)
                    && matches_node_filter(&record, Some(&node_id), &[])
                    && found.as_ref().is_none_or(|current| {
                        if record.id.as_str() == node_id || current.id.as_str() == node_id {
                            return record.id.as_str() == node_id;
                        }
                        if record.metadata.contains_key(GROUP)
                            || current.metadata.contains_key(GROUP)
                        {
                            return (record.state == MemoryState::Active, record.created_at)
                                > (current.state == MemoryState::Active, current.created_at);
                        }
                        record.created_at > current.created_at
                    })
                {
                    found = Some(record);
                }
                Ok(())
            })?;
            Ok(found)
        }
        .boxed()
    }

    fn visit_session_records<'a>(
        &'a self,
        filter: SessionListFilter,
        visit: &'a mut (dyn FnMut(MemoryRecord) -> MemoryResult<()> + Send),
    ) -> BoxFuture<'a, MemoryResult<()>> {
        async move {
            let query = filter.records_query();
            self.visit_records(&mut |record| {
                if matches_checkpoint_record(&record, &query) {
                    visit(record)?;
                }
                Ok(())
            })
        }
        .boxed()
    }

    fn mark_used(&self, node_id: &str) -> BoxFuture<'_, MemoryResult<Option<MemoryRecord>>> {
        let node_id = node_id.to_string();
        async move {
            if !self.memory_dir().exists() {
                return Ok(None);
            }
            let _guard = memory_write_lock(&self.memory_dir()).await?;
            let Some((path, mut record)) = self.load_record_with_path(&node_id)? else {
                return Ok(None);
            };
            record.useful_count = record.useful_count.saturating_add(1);
            write_record_atomically(&path, render_record(&record)?).await?;
            Ok(Some(record))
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
            let _guard = memory_write_lock(&self.memory_dir()).await?;
            self.mark_derivations(&sources).await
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
            if !self.memory_dir().exists() {
                return Ok(None);
            }
            let guard = memory_write_lock(&self.memory_dir()).await?;
            let Some((path, mut record)) = self.load_record_with_path(&node_id)? else {
                return Ok(None);
            };
            let now = Utc::now();
            record.state = MemoryState::Retracted;
            record
                .metadata
                .insert("retracted_at".to_string(), now.to_rfc3339());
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
            let supersede_node = superseded_by
                .clone()
                .unwrap_or_else(|| format!("retract:{}", record.node_id));
            let supersede_relation = Relation::new(
                record.node_id.clone(),
                "superseded_by",
                supersede_node.clone(),
                supersede_node.clone(),
            );
            record.relations = normalize_relations(
                record
                    .relations
                    .iter()
                    .cloned()
                    .chain(std::iter::once(supersede_relation.clone())),
                &record.node_id,
            );
            self.mark_derivations(std::slice::from_ref(&record)).await?;
            write_record_atomically(&path, render_record(&record)?).await?;
            drop(guard);

            let mut meta = BTreeMap::from([
                ("retracted_node_id".to_string(), record.node_id.clone()),
                ("retracted_record_id".to_string(), record.id.to_string()),
                ("retracted_at".to_string(), now.to_rfc3339()),
            ]);
            if let Some(ref reason) = reason {
                meta.insert("retracted_reason".to_string(), reason.clone());
            }
            if let Some(ref target) = superseded_by {
                meta.insert("superseded_by".to_string(), target.clone());
            }
            let supersede_content = match &reason {
                Some(reason) => format!("Memory {} was retracted: {reason}", record.node_id),
                None => format!("Memory {} was retracted.", record.node_id),
            };
            let supersede = self
                .store(StoreMemory {
                    content: supersede_content,
                    tags: vec!["retraction".to_string(), "supersede".to_string()],
                    metadata: meta,
                    tier: record.tier,
                    node_id: Some(format!("retract:{}", record.node_id)),
                    created_at: Some(now),
                    scope: record.scope,
                    agent_id: record.agent_id.clone(),
                    session_id: record.session_id.clone(),
                    task_id: record.task_id.clone(),
                    user_id: record.user_id.clone(),
                    project: record.project.clone(),
                    source: Some("artesian.retract".to_string()),
                    author_id: record.author_id.clone(),
                    confidence: record.confidence,
                    record_kind: None,
                    evidence_ref: None,
                    supersedes_id: None,
                    relations: vec![supersede_relation],
                })
                .await?;

            Ok(Some(RetractReport {
                retracted: record,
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
            if node_id.starts_with("__artesian") {
                return Err(MemoryError::InvalidFile(format!(
                    "refusing to forget reserved internal node {node_id:?}"
                )));
            }
            if !self.memory_dir().exists() {
                return Ok(crate::ForgetReport {
                    node_id,
                    deleted_points: 0,
                    scrubbed_artifacts: 0,
                    audit_recorded: false,
                });
            }
            let _guard = memory_write_lock(&self.memory_dir()).await?;
            let Some((path, record)) = self.load_record_with_path(&node_id)? else {
                return Ok(crate::ForgetReport {
                    node_id,
                    deleted_points: 0,
                    scrubbed_artifacts: 0,
                    audit_recorded: false,
                });
            };
            if record.metadata.contains_key(crate::revision::GROUP) {
                return Err(MemoryError::InvalidFile(
                    "forget is not supported for revision-managed nodes yet because the revision journal retains historical bodies; use memory.retract instead".into(),
                ));
            }
            let record_id = record.id.to_string();
            let memory_dir = self.memory_dir();
            let mut scrubbed = 0usize;
            for name in ["index.md", "log.md"] {
                let derived = memory_dir.join(name);
                if derived.is_file() {
                    let text = std::fs::read_to_string(&derived)?;
                    let filtered: Vec<&str> = text
                        .lines()
                        .filter(|line| !line_references_exact_node(line, &node_id))
                        .collect();
                    if filtered.len() != text.lines().count() {
                        let next = filtered.join("\n");
                        let out = if text.ends_with('\n') && !next.is_empty() {
                            format!("{next}\n")
                        } else {
                            next
                        };
                        write_record_atomically(&derived, out).await?;
                        scrubbed += 1;
                    }
                }
            }
            self.mark_derivations(std::slice::from_ref(&record)).await?;
            std::fs::remove_file(&path)?;
            let entry = crate::eviction::EvictionLogEntry {
                ts: Utc::now(),
                record_id,
                node_id: node_id.clone(),
                action: crate::eviction::EvictionAction::Delete,
                reason: if reason.is_empty() {
                    "explicit forget".to_string()
                } else {
                    reason
                },
                retrieval_strength: 0.0,
            };
            crate::eviction::append_eviction_log(&[entry])?;
            Ok(crate::ForgetReport {
                node_id,
                deleted_points: 1,
                scrubbed_artifacts: scrubbed,
                audit_recorded: true,
            })
        }
        .boxed()
    }

    fn forget_archived_record(&self, record_id: &MemoryId) -> BoxFuture<'_, MemoryResult<bool>> {
        let record_id = record_id.clone();
        async move {
            if record_id.as_str().is_empty() {
                return Err(MemoryError::InvalidFile(
                    "forget_archived_record requires a non-empty record_id".into(),
                ));
            }
            if record_id.as_str() == crate::COMPAT_POINT_ID
                || record_id.as_str().starts_with("__artesian")
            {
                return Err(MemoryError::InvalidFile(format!(
                    "refusing to forget reserved internal record {record_id:?}"
                )));
            }
            let memory_dir = self.memory_dir();
            if !memory_dir.exists() {
                return Ok(false);
            }
            let _guard = memory_write_lock(&memory_dir).await?;
            let mut paths = Vec::new();
            collect_paths(&memory_dir, &mut paths)?;
            let mut loaded = Vec::with_capacity(paths.len());
            for path in paths {
                let text = std::fs::read_to_string(&path)?;
                let record = parse_record(&text)?;
                loaded.push((path, record));
            }
            let mut exact_matches: Vec<(PathBuf, MemoryRecord)> = loaded
                .iter()
                .filter(|(_, r)| r.id == record_id)
                .cloned()
                .collect();
            if exact_matches.is_empty() {
                return Ok(false);
            }
            if exact_matches.len() > 1 {
                return Err(MemoryError::InvalidFile(format!(
                    "refusing exact archived delete for {record_id:?}: multiple files share storage ID"
                )));
            }
            let (target_path, target) = exact_matches.pop().expect("len checked == 1");
            if target.node_id.starts_with("__artesian")
                || target.node_id == crate::COMPAT_POINT_ID
            {
                return Err(MemoryError::InvalidFile(format!(
                    "refusing to forget reserved internal node {:?}",
                    target.node_id
                )));
            }
            if is_staged(&target) {
                return Err(MemoryError::InvalidFile(format!(
                    "refusing to forget staged record {record_id:?}"
                )));
            }
            if target.metadata.contains_key(crate::revision::GROUP) {
                return Err(MemoryError::InvalidFile(
                    "forget is not supported for revision-managed nodes yet because the revision journal retains historical bodies; use memory.retract instead".into(),
                ));
            }
            if target.state != MemoryState::Archived {
                return Err(MemoryError::InvalidFile(format!(
                    "refusing to hard-delete non-archived record {record_id:?} (state={:?})",
                    target.state
                )));
            }
            let target_node = target.node_id.as_str();
            for (other_path, other) in &loaded {
                if other_path == &target_path {
                    continue;
                }
                let collides = other.id == target.id
                    || other.node_id == target_node
                    || other.metadata.get("parent_node").map(String::as_str) == Some(target_node)
                    || other.id.as_str() == target_node
                    || other.node_id == record_id.as_str()
                    || other.metadata.get("parent_node").map(String::as_str)
                        == Some(record_id.as_str());
                if collides {
                    return Err(MemoryError::InvalidFile(format!(
                        "refusing exact archived delete for {record_id:?} (node={target_node:?}): colliding record {:?} (node={:?}, state={:?})",
                        other.id, other.node_id, other.state
                    )));
                }
            }
            let mut scrubbed = 0usize;
            for name in ["index.md", "log.md"] {
                let derived = memory_dir.join(name);
                if derived.is_file() {
                    let text = std::fs::read_to_string(&derived)?;
                    let filtered: Vec<&str> = text
                        .lines()
                        .filter(|line| !line_references_exact_node(line, target_node))
                        .collect();
                    if filtered.len() != text.lines().count() {
                        let next = filtered.join("\n");
                        let out = if text.ends_with('\n') && !next.is_empty() {
                            format!("{next}\n")
                        } else {
                            next
                        };
                        write_record_atomically(&derived, out).await?;
                        scrubbed += 1;
                    }
                }
            }
            let _ = scrubbed;
            self.mark_derivations(std::slice::from_ref(&target)).await?;
            std::fs::remove_file(&target_path)?;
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
            let records = self.load_records()?;
            let node_ids = neighbor_node_ids(&records, &node_id, hops);
            Ok(records_by_node_ids(&records, node_ids))
        }
        .boxed()
    }

    fn neighbors_scoped<'a>(
        &'a self,
        record: &'a MemoryRecord,
        hops: usize,
        query: &'a MemoryQuery,
    ) -> BoxFuture<'a, MemoryResult<Vec<MemoryRecord>>> {
        let seed_node = record.node_id.clone();
        async move {
            if seed_node.trim().is_empty() || hops == 0 {
                return Ok(Vec::new());
            }
            let include_sessions = crate::query_requests_session_records(query);
            let allow_retracted = query.include_archived || query.include_retracted;
            let eligible: Vec<MemoryRecord> = self
                .load_records()?
                .into_iter()
                .filter(|candidate| {
                    let state_ok = match candidate.state {
                        MemoryState::Active => true,
                        MemoryState::Archived => query.include_archived,
                        MemoryState::Retracted => allow_retracted,
                    };
                    let session_ok = include_sessions || !crate::is_session_record(candidate);
                    let tombstone_ok = allow_retracted
                        || (!candidate.metadata.contains_key("retracted_at")
                            && candidate.source.as_deref() != Some("artesian.retract"));
                    !is_staged(candidate)
                        && state_ok
                        && session_ok
                        && tombstone_ok
                        && candidate.is_memory_entity()
                        && matches_tenancy(candidate, query)
                        && query.matches_tags(&candidate.tags)
                        && query.matches_record_kind(candidate)
                })
                .collect();
            if !eligible
                .iter()
                .any(|candidate| candidate.node_id == seed_node)
            {
                return Ok(Vec::new());
            }
            let node_ids = neighbor_node_ids(&eligible, &seed_node, hops);
            Ok(records_by_node_ids(&eligible, node_ids))
        }
        .boxed()
    }

    fn by_entity(&self, entity: &str) -> BoxFuture<'_, MemoryResult<Vec<MemoryRecord>>> {
        let entity = entity.to_string();
        async move {
            let records = self.load_records()?;
            let node_ids = by_entity_node_ids(&records, &entity);
            Ok(records_by_node_ids(&records, node_ids))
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
            if predicate == "evidenced_by"
                && crate::task_ref::is_work_item_or_task_target(&to_node_id)
            {
                return Err(MemoryError::InvalidFile(format!(
                    "evidenced_by target {to_node_id:?} is forbidden: evidenced_by is reserved for validated external evidence references, never logical work_item: or task: nodes"
                )));
            }
            if !self.memory_dir().exists() {
                return Err(MemoryError::InvalidFile(format!(
                    "source node {from_node_id:?} not found"
                )));
            }
            let _guard = memory_write_lock(&self.memory_dir()).await?;
            let Some((path, mut record)) = self.load_record_with_path(&from_node_id)? else {
                return Err(MemoryError::InvalidFile(format!(
                    "source node {from_node_id:?} not found"
                )));
            };
            let entity_kind = record.metadata.get("entity_kind").map(String::as_str);
            let is_work_item_source = entity_kind.map(str::trim) == Some("work_item");
            let asserting_node_id = record.node_id.clone();

            // Validate raw caller endpoints through the Two-Layer Graph gate BEFORE wrapping.
            let raw_relation = Relation::new(
                asserting_node_id.clone(),
                predicate.clone(),
                to_node_id.clone(),
                asserting_node_id.clone(),
            );
            crate::graph::validate_two_layer_relation(
                entity_kind,
                &asserting_node_id,
                &raw_relation,
            )?;

            let Some((_, target)) = self.load_record_with_path(&to_node_id)? else {
                return Err(MemoryError::InvalidFile(format!(
                    "target node {to_node_id:?} not found"
                )));
            };
            if predicate == "evidenced_by"
                && (target
                    .metadata
                    .get("entity_kind")
                    .map(String::as_str)
                    .map(str::trim)
                    == Some("work_item")
                    || crate::task_ref::is_work_item_or_task_target(&target.node_id))
            {
                return Err(MemoryError::InvalidFile(format!(
                    "evidenced_by target {:?} is forbidden: cannot cite a work_item/task as external evidence",
                    target.node_id
                )));
            }
            let source_endpoint = if is_work_item_source {
                record.node_id.clone()
            } else {
                crate::graph::node_link_endpoint(&record.node_id)
            };
            let target_endpoint = if is_work_item_source
                || (predicate == "part_of"
                    && target.node_id.starts_with(crate::task_ref::WORK_ITEM_PREFIX))
                || crate::graph::is_work_item_predicate(&predicate)
            {
                target.node_id.clone()
            } else {
                crate::graph::node_link_endpoint(&target.node_id)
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
            crate::graph::validate_two_layer_relation(
                entity_kind,
                &asserting_node_id,
                &relation,
            )?;
            let already_present = record.relations.contains(&relation);
            if !already_present && record.relations.len() >= crate::graph::MAX_RELATIONS_PER_RECORD
            {
                return Err(MemoryError::InvalidFile(format!(
                    "node {:?} already has the maximum {} relations",
                    record.node_id,
                    crate::graph::MAX_RELATIONS_PER_RECORD
                )));
            }
            record.relations = normalize_relations(
                record
                    .relations
                    .into_iter()
                    .chain(std::iter::once(relation)),
                &record.node_id,
            );
            record
                .metadata
                .insert("linked_at".to_string(), Utc::now().to_rfc3339());
            write_record_atomically(&path, render_record(&record)?).await?;
            Ok(record)
        }
        .boxed()
    }

    fn tag_counts(&self, query: MemoryQuery) -> BoxFuture<'_, MemoryResult<Vec<crate::TagCount>>> {
        async move {
            Ok(crate::tag_counts::count_records(
                self.load_records()?,
                &query,
            ))
        }
        .boxed()
    }

    fn projects(&self) -> BoxFuture<'_, MemoryResult<Vec<String>>> {
        async move {
            let mut projects = self
                .load_records()?
                .into_iter()
                .filter_map(|record| record.project)
                .collect::<Vec<_>>();
            projects.sort();
            projects.dedup();
            Ok(projects)
        }
        .boxed()
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct FileHeader {
    id: MemoryId,
    node_id: String,
    tier: MemoryTier,
    tags: Vec<String>,
    metadata: BTreeMap<String, String>,
    created_at: DateTime<Utc>,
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
    #[serde(default)]
    project: Option<String>,
    #[serde(default)]
    source: Option<String>,
    #[serde(default)]
    author_id: Option<String>,
    #[serde(default)]
    confidence: Option<f32>,
    #[serde(default)]
    relations: Vec<Relation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    record_kind: Option<RecordKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    evidence_ref: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    supersedes_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    last_access: Option<DateTime<Utc>>,
    #[serde(default)]
    access_count: u32,
    #[serde(default)]
    useful_count: u32,
    /// Lifecycle state; serde-default `Active` for backward-compat.
    #[serde(default)]
    state: MemoryState,
}

#[derive(Debug, Serialize, Deserialize)]
struct HeadwaterHeader {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<MemoryId>,
    #[serde(default)]
    #[serde(skip_serializing_if = "Option::is_none")]
    title: Option<String>,
    #[serde(default)]
    #[serde(skip_serializing_if = "Option::is_none")]
    description: Option<String>,
    #[serde(default)]
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tags: Vec<String>,
    #[serde(default)]
    #[serde(skip_serializing_if = "Option::is_none")]
    timestamp: Option<DateTime<Utc>>,
    #[serde(default)]
    #[serde(skip_serializing_if = "Option::is_none")]
    node_id: Option<String>,
    #[serde(default)]
    #[serde(skip_serializing_if = "Option::is_none")]
    tier: Option<MemoryTier>,
    #[serde(default)]
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    metadata: BTreeMap<String, String>,
    #[serde(default)]
    #[serde(skip_serializing_if = "Option::is_none")]
    scope: Option<MemoryScope>,
    #[serde(default)]
    #[serde(skip_serializing_if = "Option::is_none")]
    agent_id: Option<String>,
    #[serde(default)]
    #[serde(skip_serializing_if = "Option::is_none")]
    session_id: Option<String>,
    #[serde(default)]
    #[serde(skip_serializing_if = "Option::is_none")]
    task_id: Option<String>,
    #[serde(default)]
    #[serde(skip_serializing_if = "Option::is_none")]
    user_id: Option<String>,
    #[serde(default)]
    #[serde(skip_serializing_if = "Option::is_none")]
    project: Option<String>,
    #[serde(default)]
    #[serde(skip_serializing_if = "Option::is_none")]
    source: Option<String>,
    #[serde(default)]
    #[serde(skip_serializing_if = "Option::is_none")]
    author_id: Option<String>,
    #[serde(default)]
    #[serde(skip_serializing_if = "Option::is_none")]
    confidence: Option<f32>,
    #[serde(default)]
    #[serde(skip_serializing_if = "Vec::is_empty")]
    relations: Vec<Relation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    record_kind: Option<RecordKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    evidence_ref: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    supersedes_id: Option<String>,
    #[serde(default)]
    #[serde(skip_serializing_if = "Option::is_none")]
    last_access: Option<DateTime<Utc>>,
    /// Persisted so that access bumps survive reloads. Omitted when zero (backward-compat).
    #[serde(default)]
    #[serde(skip_serializing_if = "is_zero_u32")]
    access_count: u32,
    /// Persisted downstream-use signal. Omitted when zero (backward-compat).
    #[serde(default)]
    #[serde(skip_serializing_if = "is_zero_u32")]
    useful_count: u32,
    /// Lifecycle state; omitted when Active (serde default) for backward-compat.
    #[serde(default)]
    #[serde(skip_serializing_if = "is_active_state")]
    state: MemoryState,
    #[serde(flatten)]
    unknown: BTreeMap<String, serde_yaml::Value>,
}

/// Replace a record file atomically.
///
/// `fs::write` truncates before it writes, so a concurrent reader can observe the
/// file empty and fail to parse it. This backend creates exactly that race on its
/// own: every `find` spawns best-effort access-tracking writes over the same
/// records the next query is about to walk. Writing a sibling temp file and
/// renaming makes the swap atomic — a reader sees either the previous record or
/// the new one — and an interrupted write leaves the old file intact rather than
/// a truncated one.
fn line_references_exact_node(line: &str, node_id: &str) -> bool {
    if node_id.is_empty() {
        return false;
    }
    let trimmed = line.trim();
    if trimmed == node_id {
        return true;
    }
    let patterns = [
        format!("`{node_id}`"),
        format!("[[{node_id}]]"),
        format!("({node_id})"),
        format!("node_id={node_id}"),
        format!("node_id: {node_id}"),
        format!("node_id: \"{node_id}\""),
        format!("node_id: '{node_id}'"),
        format!("\"{node_id}\""),
    ];
    if patterns.iter().any(|pattern| line.contains(pattern)) {
        return true;
    }
    // Markdown table cell or bullet prefix carrying a bare node identifier: `| node_id |` or `- node_id:`
    for cell in line.split('|') {
        if cell.trim() == node_id {
            return true;
        }
    }
    let after_bullet = trimmed
        .strip_prefix("- ")
        .or_else(|| trimmed.strip_prefix("* "))
        .unwrap_or(trimmed);
    after_bullet
        .strip_prefix(node_id)
        .is_some_and(|rest| rest.starts_with(':') || rest.is_empty())
}

async fn write_record_atomically(path: &Path, text: String) -> MemoryResult<()> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    // The .tmp extension keeps collect_records from reading the file mid-write:
    // it only accepts .md, so a partial temp file is never a parse candidate.
    let temp = parent.join(format!(
        ".{}.{}.{}.tmp",
        path.file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("record"),
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    fs::write(&temp, text).await?;
    if let Err(error) = fs::rename(&temp, path).await {
        let _ = fs::remove_file(&temp).await;
        return Err(error.into());
    }
    Ok(())
}

async fn memory_write_lock(root: &Path) -> MemoryResult<std::fs::File> {
    let root = root.to_path_buf();
    tokio::task::spawn_blocking(move || {
        std::fs::create_dir_all(&root)?;
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(root.join(".artesian-write.lock"))?;
        fs2::FileExt::lock_exclusive(&file)?;
        Ok(file)
    })
    .await
    .map_err(|error| MemoryError::Backend(error.to_string()))?
}

async fn track_record_access(root: &Path, id: &MemoryId, now: DateTime<Utc>) -> MemoryResult<()> {
    let _guard = memory_write_lock(root).await?;
    let Some(path) = find_existing_record_path(root, id)? else {
        return Ok(());
    };
    let mut record = parse_record(&fs::read_to_string(&path).await?)?;
    if record.state != MemoryState::Active || is_staged(&record) {
        return Ok(());
    }
    record.access_count = record.access_count.saturating_add(1);
    record.last_access = Some(record.last_access.map_or(now, |previous| previous.max(now)));
    write_record_atomically(&path, render_record(&record)?).await
}

fn visit_records(
    dir: &Path,
    visit: &mut impl FnMut(MemoryRecord) -> MemoryResult<()>,
) -> MemoryResult<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            visit_records(&path, visit)?;
        } else if path.extension().is_some_and(|extension| extension == "md")
            && !is_reserved_headwater_file(&path)
        {
            let text = std::fs::read_to_string(&path)?;
            visit(parse_record(&text)?)?;
        }
    }
    Ok(())
}

pub fn render_record(record: &MemoryRecord) -> MemoryResult<String> {
    let header = FileHeader {
        id: record.id.clone(),
        node_id: record.node_id.clone(),
        tier: record.tier,
        tags: record.tags.clone(),
        metadata: record.metadata.clone(),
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
        state: record.state,
    };
    Ok(format!(
        "---\n{}---\n\n{}\n",
        render_headwater_header(header),
        record.content
    ))
}

fn render_headwater_header(header: FileHeader) -> String {
    let headwater = HeadwaterHeader {
        kind: "memory".to_string(),
        id: Some(header.id),
        title: None,
        description: None,
        tags: header.tags,
        timestamp: Some(header.created_at),
        node_id: Some(header.node_id),
        tier: Some(header.tier),
        metadata: header.metadata,
        scope: header.scope,
        agent_id: header.agent_id,
        session_id: header.session_id,
        task_id: header.task_id,
        user_id: header.user_id,
        project: header.project,
        source: header.source,
        author_id: header.author_id,
        confidence: header.confidence,
        record_kind: header.record_kind,
        evidence_ref: header.evidence_ref,
        supersedes_id: header.supersedes_id,
        relations: header.relations,
        last_access: header.last_access,
        access_count: header.access_count,
        useful_count: header.useful_count,
        state: header.state,
        unknown: BTreeMap::new(),
    };
    serde_yaml::to_string(&headwater).expect("headwater header serialization should be infallible")
}

pub fn parse_record(text: &str) -> MemoryResult<MemoryRecord> {
    if text.starts_with("---\n") {
        return parse_headwater_record(text);
    }

    let rest = text
        .strip_prefix("+++\n")
        .ok_or_else(|| MemoryError::InvalidFile("missing TOML front matter".to_string()))?;
    let (header, body) = rest
        .split_once("\n+++\n")
        .ok_or_else(|| MemoryError::InvalidFile("unterminated TOML front matter".to_string()))?;
    let header: FileHeader = toml::from_str(header)?;
    let date_tag = header.created_at.format("%Y-%m-%d").to_string();
    let content = body
        .trim()
        .strip_prefix(&format!("[{date_tag}] "))
        .unwrap_or_else(|| body.trim())
        .to_string();

    let node_id = header.node_id;
    let relations = normalize_relations(header.relations, &node_id);
    Ok(MemoryRecord {
        id: header.id,
        node_id,
        content,
        tags: header.tags,
        metadata: header.metadata,
        tier: header.tier,
        created_at: header.created_at,
        scope: header.scope,
        agent_id: header.agent_id,
        session_id: header.session_id,
        task_id: header.task_id,
        user_id: header.user_id,
        project: header.project,
        source: header.source,
        author_id: header.author_id,
        confidence: header.confidence,
        record_kind: header.record_kind,
        evidence_ref: header.evidence_ref,
        supersedes_id: header.supersedes_id,
        relations,
        last_access: header.last_access,
        access_count: header.access_count,
        useful_count: header.useful_count,
        state: header.state,
    })
}

fn parse_headwater_record(text: &str) -> MemoryResult<MemoryRecord> {
    let rest = text
        .strip_prefix("---\n")
        .ok_or_else(|| MemoryError::InvalidFile("missing headwater front matter".to_string()))?;
    let (header, body) = rest.split_once("\n---\n").ok_or_else(|| {
        MemoryError::InvalidFile("unterminated headwater front matter".to_string())
    })?;
    let header: HeadwaterHeader = serde_yaml::from_str(header)?;
    let kind = header.kind.to_ascii_lowercase();
    if !matches!(
        kind.as_str(),
        "memory" | "decision" | "runbook" | "reference" | "incident" | "feedback" | "user"
    ) {
        return Err(MemoryError::InvalidFile(format!(
            "unsupported headwater record type: {}",
            header.kind
        )));
    }

    let created_at = header.timestamp.unwrap_or_else(Utc::now);
    let content = body.trim().to_string();
    let mut metadata = header.metadata;
    if kind != "memory" {
        metadata.insert("headwater_type".to_string(), kind);
    }
    if let Some(title) = header.title {
        metadata.insert("title".to_string(), title);
    }
    if let Some(description) = header.description {
        metadata.insert("description".to_string(), description);
    }
    for (key, value) in header.unknown {
        if let Some(value) = scalar_to_string(value) {
            metadata.entry(key).or_insert(value);
        }
    }

    let store_memory = StoreMemory {
        content: content.clone(),
        tags: header.tags.clone(),
        metadata: metadata.clone(),
        tier: header.tier.unwrap_or(MemoryTier::L1Atom),
        node_id: header.node_id.clone(),
        created_at: Some(created_at),
        scope: header.scope,
        agent_id: header.agent_id.clone(),
        session_id: header.session_id.clone(),
        task_id: header.task_id.clone(),
        user_id: header.user_id.clone(),
        project: header.project.clone(),
        source: header.source.clone(),
        author_id: header.author_id.clone(),
        confidence: header.confidence,
        record_kind: header.record_kind,
        evidence_ref: header.evidence_ref,
        supersedes_id: header.supersedes_id,
        relations: header.relations.clone(),
    };
    let id = header.id.unwrap_or_else(|| stable_memory_id(&store_memory));
    let node_id = header.node_id.unwrap_or_else(|| format!("node:{id}"));
    let relations = normalize_relations(header.relations, &node_id);
    Ok(MemoryRecord {
        id,
        node_id,
        content,
        tags: header.tags,
        metadata,
        tier: store_memory.tier,
        created_at,
        scope: store_memory.scope,
        agent_id: header.agent_id,
        session_id: header.session_id,
        task_id: header.task_id,
        user_id: header.user_id,
        project: header.project,
        source: header.source,
        author_id: header.author_id,
        confidence: header.confidence,
        record_kind: store_memory.record_kind,
        evidence_ref: store_memory.evidence_ref,
        supersedes_id: store_memory.supersedes_id,
        relations,
        last_access: header.last_access,
        access_count: header.access_count,
        useful_count: header.useful_count,
        state: header.state,
    })
}

fn find_existing_record_path(root: &Path, id: &MemoryId) -> MemoryResult<Option<PathBuf>> {
    if !root.exists() {
        return Ok(None);
    }
    let mut paths = Vec::new();
    collect_paths(root, &mut paths)?;
    Ok(paths
        .into_iter()
        .find(|path| path.file_stem().and_then(|stem| stem.to_str()) == Some(id.as_str())))
}

fn collect_paths(dir: &Path, paths: &mut Vec<PathBuf>) -> MemoryResult<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            collect_paths(&path, paths)?;
        } else if path.extension().is_some_and(|extension| extension == "md")
            && !is_reserved_headwater_file(&path)
        {
            paths.push(path);
        }
    }
    Ok(())
}

fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

fn is_active_state(state: &MemoryState) -> bool {
    *state == MemoryState::Active
}

pub(crate) fn query_terms(input: &str) -> Vec<String> {
    input
        .split_whitespace()
        .map(str::to_ascii_lowercase)
        .filter(|term| !term.is_empty())
        .collect()
}

pub(crate) fn matches_node_filter(
    record: &MemoryRecord,
    node_id: Option<&str>,
    node_ids: &[String],
) -> bool {
    if node_id.is_none() && node_ids.is_empty() {
        return true;
    }
    node_id.is_some_and(|id| record.node_id == id || record.id.as_str() == id)
        || node_ids
            .iter()
            .any(|id| record.node_id == *id || record.id.as_str() == *id)
}

pub(crate) fn matches_tenancy(record: &MemoryRecord, query: &MemoryQuery) -> bool {
    matches_tenancy_with_work_items(record, query, false)
}

pub(crate) fn matches_tenancy_with_work_items(
    record: &MemoryRecord,
    query: &MemoryQuery,
    allow_work_items: bool,
) -> bool {
    let entity_ok = record.is_memory_entity()
        || (allow_work_items && crate::graph::is_work_item_record(record));
    query.scope.is_none_or(|scope| record.scope == Some(scope))
        && query
            .agent_id
            .as_ref()
            .is_none_or(|agent_id| record.agent_id.as_ref() == Some(agent_id))
        && query
            .session_id
            .as_ref()
            .is_none_or(|session_id| record.session_id.as_ref() == Some(session_id))
        && query
            .task_id
            .as_ref()
            .is_none_or(|task_id| record.task_id.as_ref() == Some(task_id))
        && query
            .user_id
            .as_ref()
            .is_none_or(|user_id| record.user_id.as_ref() == Some(user_id))
        && entity_ok
        && !record.metadata.contains_key("needs_revalidation")
        && crate::scope::matches_project(record, query.effective_project())
}

pub(crate) fn score_record(
    record: MemoryRecord,
    terms: &[String],
    keep_zero: bool,
) -> Option<SearchHit> {
    if terms.is_empty() {
        return Some(SearchHit {
            record,
            score: 1.0,
            source: SearchSource::Keyword,
            telemetry: Default::default(),
        });
    }

    let haystack = format!(
        "{} {} {}",
        record.content.to_ascii_lowercase(),
        record.tags.join(" ").to_ascii_lowercase(),
        record
            .metadata
            .values()
            .cloned()
            .collect::<Vec<_>>()
            .join(" ")
            .to_ascii_lowercase()
    );
    let score = terms
        .iter()
        .map(|term| haystack.matches(term).count() as f32)
        .sum::<f32>();
    (score > 0.0 || keep_zero).then_some(SearchHit {
        record,
        score,
        source: SearchSource::Keyword,
        telemetry: Default::default(),
    })
}

fn is_reserved_headwater_file(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| matches!(name, "index.md" | "log.md"))
}

fn scalar_to_string(value: serde_yaml::Value) -> Option<String> {
    match value {
        serde_yaml::Value::String(value) => Some(value),
        serde_yaml::Value::Number(value) => Some(value.to_string()),
        serde_yaml::Value::Bool(value) => Some(value.to_string()),
        _ => None,
    }
}

#[cfg(test)]
mod r2_tests {
    use super::*;
    use artesian_test_support::TempDir;

    #[tokio::test]
    async fn p0_2_files_neighbors_scoped_excludes_foreign_bridge_nodes() {
        let dir = TempDir::new("files-p0-2-bridge");
        let backend = FilesBackend::new(dir.path()).with_track_access(false);

        let mut local_a = StoreMemory::atom("local A");
        local_a.node_id = Some("local-a".into());
        local_a.project = Some("proj-a".into());
        local_a.relations.push(Relation::new(
            "node:local-a",
            "extends",
            "node:foreign-bridge",
            "local-a",
        ));
        let rec_a = backend.store(local_a).await.unwrap();

        let mut foreign = StoreMemory::atom("foreign bridge");
        foreign.node_id = Some("foreign-bridge".into());
        foreign.project = Some("proj-b".into());
        foreign.relations.push(Relation::new(
            "node:foreign-bridge",
            "extends",
            "node:local-b",
            "foreign-bridge",
        ));
        backend.store(foreign).await.unwrap();

        let mut local_b = StoreMemory::atom("local B");
        local_b.node_id = Some("local-b".into());
        local_b.project = Some("proj-a".into());
        backend.store(local_b).await.unwrap();

        let query = MemoryQuery::new("q").with_project("proj-a");
        let neighbors = backend.neighbors_scoped(&rec_a, 2, &query).await.unwrap();
        assert!(
            neighbors.is_empty(),
            "foreign bridge node must never influence 2-hop traversal: {neighbors:?}"
        );

        let expanded = crate::graph::expand_scoped_neighbors(
            &backend,
            vec![SearchHit::keyword(rec_a, 1.0)],
            2,
            &query,
        )
        .await
        .unwrap();
        assert_eq!(expanded.len(), 1);
        assert_eq!(expanded[0].record.node_id, "local-a");
    }

    #[tokio::test]
    async fn p0_3_files_forget_archived_record_rejects_collisions_and_active() {
        let dir = TempDir::new("files-p0-3-archived");
        let backend = FilesBackend::new(dir.path()).with_track_access(false);

        let mut active = StoreMemory::atom("active target");
        active.node_id = Some("active-node".into());
        active.project = Some("proj".into());
        let active_rec = backend.store(active).await.unwrap();
        assert!(
            backend
                .forget_archived_record(&active_rec.id)
                .await
                .is_err()
        );

        // Archived node whose node_id equals the active record's storage ID.
        let mut archived = StoreMemory::atom("archived colliding");
        archived.node_id = Some(active_rec.id.to_string());
        archived.project = Some("proj".into());
        let archived_rec = backend.store(archived).await.unwrap();
        backend
            .transition_revision(
                QualifiedNode::from_record(&archived_rec),
                vec![archived_rec.id.clone()],
                ProjectionChange::Retire,
            )
            .await
            .unwrap();
        assert!(
            backend
                .forget_archived_record(&archived_rec.id)
                .await
                .is_err(),
            "must refuse exact archived delete when node_id collides with active storage ID"
        );
        assert!(backend.get_node("active-node").await.unwrap().is_some());

        // Sole archived record deletes cleanly and returns false on repeat.
        let mut sole = StoreMemory::atom("sole archived");
        sole.node_id = Some("sole-archived".into());
        sole.project = Some("proj".into());
        let sole_rec = backend.store(sole).await.unwrap();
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
        assert!(backend.get_node("active-node").await.unwrap().is_some());
    }

    #[tokio::test]
    async fn p1_8_files_link_enforces_two_layer_graph_gate() {
        let dir = TempDir::new("files-p1-8-gate");
        let backend = FilesBackend::new(dir.path()).with_track_access(false);

        let mut src = StoreMemory::atom("memory source");
        src.node_id = Some("mem-src".into());
        src.project = Some("proj".into());
        backend.store(src).await.unwrap();

        let mut target = StoreMemory::atom("memory target");
        target.node_id = Some("mem-tgt".into());
        target.project = Some("proj".into());
        backend.store(target).await.unwrap();

        let mut wi = StoreMemory::atom("work item");
        wi.node_id = Some("work_item:jira:PROJ-1".into());
        wi.project = Some("proj".into());
        wi.metadata.insert("entity_kind".into(), "work_item".into());
        backend.store(wi).await.unwrap();

        assert!(
            backend
                .link("mem-src", "evidenced_by", "work_item:jira:PROJ-1")
                .await
                .is_err()
        );
        assert!(
            backend
                .link("mem-src", "evidenced_by", "node:work_item:jira:PROJ-1")
                .await
                .is_err()
        );
        assert!(
            backend.link("mem-src", "blocks", "mem-tgt").await.is_err(),
            "Layer 2 predicate on non-work_item source must be rejected"
        );
        let ok = backend.link("mem-src", "extends", "mem-tgt").await.unwrap();
        assert!(
            ok.relations
                .iter()
                .any(|r| r.predicate == "extends" && r.object == "node:mem-tgt")
        );
    }

    #[tokio::test]
    async fn p1_13_files_wrappers_scan_scoped_records_without_limit_10_or_access_mutation() {
        use crate::{CachingMemoryBackend, SemanticCache, TransactionalMemory};

        struct FixedVec;
        impl crate::QueryVectorizer for FixedVec {
            fn vectorize(&self, _: &str) -> Vec<f32> {
                vec![1.0, 0.0]
            }
        }

        let dir = TempDir::new("files-p1-13-scan");
        let files = FilesBackend::new(dir.path()).with_track_access(true);
        for i in 0..15 {
            let mut m = StoreMemory::atom(format!("scan record {i}"));
            m.node_id = Some(format!("scan-{i:02}"));
            m.project = Some("proj-scan".into());
            files.store(m).await.unwrap();
        }
        let query = MemoryQuery::new("").with_project("proj-scan");
        assert_eq!(
            files
                .scan_scoped_records(query.clone(), 4)
                .await
                .unwrap()
                .len(),
            15
        );

        let txn = TransactionalMemory::new(std::sync::Arc::new(files.clone()));
        assert_eq!(
            txn.scan_scoped_records(query.clone(), 4)
                .await
                .unwrap()
                .len(),
            15
        );

        let cached =
            CachingMemoryBackend::new(files.clone(), FixedVec, SemanticCache::new(16, 0.99));
        let scanned = cached.scan_scoped_records(query, 4).await.unwrap();
        assert_eq!(scanned.len(), 15);
        assert!(
            scanned.iter().all(|r| r.access_count == 0),
            "scan_scoped_records must not bump access_count"
        );
    }
}
