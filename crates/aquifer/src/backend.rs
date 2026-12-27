// SPDX-License-Identifier: Apache-2.0

use futures_util::{FutureExt, future::BoxFuture};

use crate::{
    ForgetReport, MemoryError, MemoryId, MemoryQuery, MemoryRecord, MemoryResult, RetractReport,
    RrfOptions, SearchHit, StoreMemory, reciprocal_rank_fusion,
    revision::{ProjectionChange, QualifiedNode},
};

/// Aggregate counts returned by `MemoryBackend::bulk_store`.
#[derive(Debug, Clone, Default)]
pub struct BulkStoreReport {
    /// Number of chunks newly written.
    pub stored: usize,
    /// Number of chunks that already existed and were skipped.
    pub skipped: usize,
    /// IDs of chunks that failed to store, with error messages.
    pub failures: Vec<(String, String)>,
}

/// Pluggable memory backend contract.
///
/// Backends must support storing durable memories, finding relevant memories, hybrid RRF fusion,
/// and deterministic drill-down by `node_id` so summaries stay traceable to ground-truth records.
/// Backends may also expose an entity-relation layer; the default graph methods return empty so
/// older or non-indexing backends remain valid.
///
/// ```
/// # use futures_util::{future::BoxFuture, FutureExt};
/// # use aquifer::{
/// #     MemoryBackend, MemoryQuery, MemoryRecord, MemoryResult, RrfOptions, SearchHit,
/// #     StoreMemory,
/// # };
/// # struct EmptyBackend;
/// # impl MemoryBackend for EmptyBackend {
/// #     fn find(&self, _: MemoryQuery) -> BoxFuture<'_, MemoryResult<Vec<SearchHit>>> {
/// #         async { Ok(Vec::new()) }.boxed()
/// #     }
/// #     fn store(&self, _: StoreMemory) -> BoxFuture<'_, MemoryResult<MemoryRecord>> {
/// #         async { unimplemented!("example backend") }.boxed()
/// #     }
/// #     fn get_node(&self, _: &str) -> BoxFuture<'_, MemoryResult<Option<MemoryRecord>>> {
/// #         async { Ok(None) }.boxed()
/// #     }
/// # }
/// let backend = EmptyBackend;
/// let query = MemoryQuery::new("project convention");
/// # let _ = (backend, query, RrfOptions::default());
/// ```
pub trait MemoryBackend: Send + Sync {
    /// Return the backend's durable control journal when the adapter supports one.
    /// Constructing a handle must leave stored memory unchanged.
    fn control_journal(&self) -> Option<crate::control::ControlJournal> {
        None
    }

    /// Open a writable control journal after normal backend initialization.
    /// Read-only callers should use `control_journal`.
    fn control_journal_for_write(
        &self,
    ) -> BoxFuture<'_, MemoryResult<Option<crate::control::ControlJournal>>> {
        async { Ok(self.control_journal()) }.boxed()
    }

    fn find(&self, query: MemoryQuery) -> BoxFuture<'_, MemoryResult<Vec<SearchHit>>>;

    /// Find goal matches with lexical evidence from their text.
    ///
    /// The caller sets the invariant tag and scope in the query.
    /// Implementations can qualify hits before ranking and applying the limit.
    /// The default checks the candidates from an ordinary backend search.
    fn find_goal_invariants(
        &self,
        query: MemoryQuery,
    ) -> BoxFuture<'_, MemoryResult<Vec<SearchHit>>> {
        async move {
            let evidence = crate::goal::GoalEvidence::new(&query.text);
            if evidence.is_empty() || query.limit == 0 {
                return Ok(Vec::new());
            }
            let mut hits = self.find(query).await?;
            hits.retain(|hit| evidence.score(&hit.record.content).is_some());
            Ok(hits)
        }
        .boxed()
    }

    fn store(&self, memory: StoreMemory) -> BoxFuture<'_, MemoryResult<MemoryRecord>>;

    /// Visit all retained physical records for exactly this logical node.
    fn revision_records(
        &self,
        _node: QualifiedNode,
    ) -> BoxFuture<'_, MemoryResult<Vec<MemoryRecord>>> {
        async {
            Err(MemoryError::Backend(
                "memory revisions are unavailable".into(),
            ))
        }
        .boxed()
    }

    /// Mark active records with direct or transitive derivations from superseded sources.
    fn invalidate_derivations(
        &self,
        _sources: Vec<MemoryRecord>,
    ) -> BoxFuture<'_, MemoryResult<()>> {
        async { Ok(()) }.boxed()
    }

    /// Check whether an ordinary retry matches a complete retained legacy write.
    fn matches_legacy_revision(&self, memory: &StoreMemory, rows: &[MemoryRecord]) -> bool {
        matches!(rows, [row] if row.content == memory.content)
    }

    /// Insert the immutable projection for an accepted generation. New rows must
    /// start hidden, and an existing row (including its state) is preserved.
    fn stage_revision(
        &self,
        _generation: MemoryId,
        _body: StoreMemory,
    ) -> BoxFuture<'_, MemoryResult<Vec<MemoryRecord>>> {
        async {
            Err(MemoryError::Backend(
                "memory revisions are unavailable".into(),
            ))
        }
        .boxed()
    }

    /// Apply a monotone lifecycle transition to exactly these native rows. An
    /// already retired or retracted row must never be activated again.
    fn transition_revision(
        &self,
        _node: QualifiedNode,
        _ids: Vec<MemoryId>,
        _change: ProjectionChange,
    ) -> BoxFuture<'_, MemoryResult<Vec<MemoryRecord>>> {
        async {
            Err(MemoryError::Backend(
                "memory revisions are unavailable".into(),
            ))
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
            let keyword_hits = self.find(keyword_query).await?;
            let vector_hits = self.find(vector_query).await?;
            Ok(reciprocal_rank_fusion(
                &[keyword_hits, vector_hits],
                options,
            ))
        }
        .boxed()
    }

    fn get_node(&self, node_id: &str) -> BoxFuture<'_, MemoryResult<Option<MemoryRecord>>>;

    /// Visit stored checkpoint records matching a session selector, without text ranking.
    ///
    /// Backends that chunk search results must return the original records instead of
    /// retrieval windows. The default suits backends that return whole records from `find`.
    fn visit_session_records<'a>(
        &'a self,
        filter: crate::SessionListFilter,
        visit: &'a mut (dyn FnMut(MemoryRecord) -> MemoryResult<()> + Send),
    ) -> BoxFuture<'a, MemoryResult<()>> {
        async move {
            let mut query = filter.records_query();
            query.track_access = Some(false);
            for hit in self.find(query).await? {
                visit(hit.record)?;
            }
            Ok(())
        }
        .boxed()
    }

    /// Paginated, scope-exact maintenance scan that NEVER bumps `access_count`/`last_access`
    /// (`track_access = false`). Replaces silent fixed fetch caps in upkeep/consolidation/dream.
    fn scan_scoped_records(
        &self,
        mut query: MemoryQuery,
        _page_size: usize,
    ) -> BoxFuture<'_, MemoryResult<Vec<MemoryRecord>>> {
        query.track_access = Some(false);
        async move {
            let hits = self.find(query).await?;
            Ok(hits.into_iter().map(|hit| hit.record).collect())
        }
        .boxed()
    }

    /// Mark a recalled memory as actually used downstream.
    ///
    /// Backends that persist utility signals should increment `useful_count` and return the
    /// updated record. The default keeps third-party backends source-compatible.
    fn mark_used(&self, _node_id: &str) -> BoxFuture<'_, MemoryResult<Option<MemoryRecord>>> {
        async { Ok(None) }.boxed()
    }

    /// Mark only the exact authorized physical record matching `(expected_id, project, user_id)`
    /// as used downstream.
    fn mark_used_expected(
        &self,
        expected_id: &MemoryId,
        expected_project: Option<&str>,
        expected_user_id: Option<&str>,
    ) -> BoxFuture<'_, MemoryResult<Option<MemoryRecord>>> {
        let expected_id = expected_id.clone();
        let expected_project = expected_project.map(str::to_string);
        let expected_user_id = expected_user_id.map(str::to_string);
        async move {
            let Some(current) = self.get_node(expected_id.as_str()).await? else {
                return Ok(None);
            };
            if current.id != expected_id
                || current.project.as_deref() != expected_project.as_deref()
                || current.user_id.as_deref() != expected_user_id.as_deref()
            {
                return Err(MemoryError::InvalidFile(format!(
                    "refusing to mark_used {:?}: ownership or record identity changed before mutation",
                    current.node_id
                )));
            }
            self.mark_used(expected_id.as_str()).await
        }
        .boxed()
    }

    /// Retract a memory without hard-deleting it.
    ///
    /// Implementations should mark the original record `Retracted` and emit an auditable
    /// supersede/retraction record. The default keeps third-party backends source-compatible.
    fn retract(&self, _node_id: &str) -> BoxFuture<'_, MemoryResult<Option<RetractReport>>> {
        async { Ok(None) }.boxed()
    }

    /// Retract a memory with optional audit reason and superseding record reference.
    fn retract_with_details(
        &self,
        node_id: &str,
        _reason: Option<&str>,
        _superseded_by: Option<&str>,
    ) -> BoxFuture<'_, MemoryResult<Option<RetractReport>>> {
        self.retract(node_id)
    }

    /// Retract only the exact authorized physical record matching `(expected_id, project, user_id)`.
    /// Backends that hold a write lock override this so concurrent retracts cannot jump to another
    /// tenant's record sharing the same `node_id`.
    fn retract_expected(
        &self,
        expected_id: &MemoryId,
        expected_project: Option<&str>,
        expected_user_id: Option<&str>,
        reason: Option<&str>,
        superseded_by: Option<&str>,
    ) -> BoxFuture<'_, MemoryResult<Option<RetractReport>>> {
        let expected_id = expected_id.clone();
        let expected_project = expected_project.map(str::to_string);
        let expected_user_id = expected_user_id.map(str::to_string);
        let reason = reason.map(str::to_string);
        let superseded_by = superseded_by.map(str::to_string);
        async move {
            let Some(current) = self.get_node(expected_id.as_str()).await? else {
                return Ok(None);
            };
            if current.id != expected_id
                || current.project.as_deref() != expected_project.as_deref()
                || current.user_id.as_deref() != expected_user_id.as_deref()
            {
                return Err(MemoryError::InvalidFile(format!(
                    "refusing to retract {:?}: ownership or record identity changed before mutation",
                    current.node_id
                )));
            }
            self.retract_with_details(
                expected_id.as_str(),
                reason.as_deref(),
                superseded_by.as_deref(),
            )
            .await
        }
        .boxed()
    }

    /// Hard-delete a specific memory node (all chunks/revisions) and record a content-free audit
    /// entry.
    fn forget(&self, _node_id: &str, _reason: &str) -> BoxFuture<'_, MemoryResult<ForgetReport>> {
        async { Err(MemoryError::BackendUnavailable("memory forget".into())) }.boxed()
    }

    /// Hard-delete only the exact authorized record family matching
    /// `(expected_id, expected_project, expected_user_id)`.
    fn forget_expected(
        &self,
        expected_id: &MemoryId,
        expected_project: Option<&str>,
        expected_user_id: Option<&str>,
        reason: &str,
    ) -> BoxFuture<'_, MemoryResult<ForgetReport>> {
        let expected_id = expected_id.clone();
        let expected_project = expected_project.map(str::to_string);
        let expected_user_id = expected_user_id.map(str::to_string);
        let reason = reason.to_string();
        async move {
            let Some(current) = self.get_node(expected_id.as_str()).await? else {
                return Ok(ForgetReport {
                    node_id: expected_id.to_string(),
                    deleted_points: 0,
                    scrubbed_artifacts: 0,
                    audit_recorded: false,
                });
            };
            if current.id != expected_id
                || current.project.as_deref() != expected_project.as_deref()
                || current.user_id.as_deref() != expected_user_id.as_deref()
            {
                return Err(MemoryError::InvalidFile(format!(
                    "refusing to forget {:?}: ownership or record identity changed before mutation",
                    current.node_id
                )));
            }
            self.forget(expected_id.as_str(), &reason).await
        }
        .boxed()
    }

    /// Atomically delete a single archived record by exact storage `record_id` under one lock
    /// window, refusing non-archived, staged, revision-managed, reserved, duplicate-physical, or
    /// colliding sibling/node-ID/parent_node records. Returns `Ok(true)` if deleted, `Ok(false)`
    /// if absent.
    fn forget_archived_record(&self, _record_id: &MemoryId) -> BoxFuture<'_, MemoryResult<bool>> {
        async {
            Err(MemoryError::BackendUnavailable(
                "exact archived record forget".into(),
            ))
        }
        .boxed()
    }

    fn neighbors(
        &self,
        _node_id: &str,
        _hops: usize,
    ) -> BoxFuture<'_, MemoryResult<Vec<MemoryRecord>>> {
        async { Ok(Vec::new()) }.boxed()
    }

    /// Expand a specific search hit. Backends with versioned nodes can use its storage ID.
    fn neighbors_for_record(
        &self,
        record: &MemoryRecord,
        hops: usize,
    ) -> BoxFuture<'_, MemoryResult<Vec<MemoryRecord>>> {
        self.neighbors(&record.node_id, hops)
    }

    /// Expand a specific search hit with the caller's authorized recall query scope pushed into storage lookups.
    /// Fail-closed by default so no backend silently inherits an unscoped neighbor fallback.
    fn neighbors_scoped<'a>(
        &'a self,
        _record: &'a MemoryRecord,
        _hops: usize,
        _query: &'a MemoryQuery,
    ) -> BoxFuture<'a, MemoryResult<Vec<MemoryRecord>>> {
        async { Ok(Vec::new()) }.boxed()
    }

    fn by_entity(&self, _entity: &str) -> BoxFuture<'_, MemoryResult<Vec<MemoryRecord>>> {
        async { Ok(Vec::new()) }.boxed()
    }

    /// Add a direct `node:<from>` --(`predicate`)--> `node:<to>` relation without rewriting
    /// content or re-embedding the record.
    fn link(
        &self,
        _from_node_id: &str,
        _predicate: &str,
        _to_node_id: &str,
    ) -> BoxFuture<'_, MemoryResult<MemoryRecord>> {
        async { Err(MemoryError::BackendUnavailable("memory linking".into())) }.boxed()
    }

    /// Add a direct relation binding exact source and target physical identities and owners.
    #[allow(clippy::too_many_arguments)]
    fn link_expected(
        &self,
        from_id: &MemoryId,
        from_project: Option<&str>,
        from_user_id: Option<&str>,
        predicate: &str,
        to_id: &MemoryId,
        to_project: Option<&str>,
        to_user_id: Option<&str>,
    ) -> BoxFuture<'_, MemoryResult<MemoryRecord>> {
        let from_id = from_id.clone();
        let from_project = from_project.map(str::to_string);
        let from_user_id = from_user_id.map(str::to_string);
        let predicate = predicate.to_string();
        let to_id = to_id.clone();
        let to_project = to_project.map(str::to_string);
        let to_user_id = to_user_id.map(str::to_string);
        async move {
            let source = self
                .get_node(from_id.as_str())
                .await?
                .ok_or_else(|| MemoryError::InvalidFile(format!("source node {from_id:?} not found")))?;
            if source.id != from_id
                || source.project.as_deref() != from_project.as_deref()
                || source.user_id.as_deref() != from_user_id.as_deref()
            {
                return Err(MemoryError::InvalidFile(format!(
                    "refusing to link {:?}: source ownership or record identity changed before mutation",
                    source.node_id
                )));
            }
            let target = self
                .get_node(to_id.as_str())
                .await?
                .ok_or_else(|| MemoryError::InvalidFile(format!("target node {to_id:?} not found")))?;
            if target.id != to_id
                || target.project.as_deref() != to_project.as_deref()
                || target.user_id.as_deref() != to_user_id.as_deref()
            {
                return Err(MemoryError::InvalidFile(format!(
                    "refusing to link {:?}: target ownership or record identity changed before mutation",
                    target.node_id
                )));
            }
            self.link(from_id.as_str(), &predicate, to_id.as_str()).await
        }
        .boxed()
    }

    fn projects(&self) -> BoxFuture<'_, MemoryResult<Vec<String>>> {
        async { Ok(Vec::new()) }.boxed()
    }

    /// Count tags on active logical nodes within the query's tenancy and project union.
    /// No text ranking or result cap is applied. Backends may report unsupported enumeration.
    fn tag_counts(&self, _query: MemoryQuery) -> BoxFuture<'_, MemoryResult<Vec<crate::TagCount>>> {
        async {
            Err(crate::MemoryError::BackendUnavailable(
                "tag counts".to_owned(),
            ))
        }
        .boxed()
    }

    /// Store many memories in bulk. The default implementation is a sequential loop over
    /// `store()`, which is correct for all backends. Backends that support batch upsert (e.g.
    /// `VectorMemoryBackend<QdrantVectorStore>`) override this to batch the upserts and skip the
    /// per-chunk existence round-trip, making large imports dramatically faster.
    ///
    /// Content-hash IDs are deterministic so re-importing identical content is idempotent:
    /// the `skipped` count reflects duplicates detected by a single up-front bulk ID check;
    /// `stored` counts newly written chunks.
    fn bulk_store<'a>(
        &'a self,
        memories: Vec<StoreMemory>,
        _batch_size: usize,
    ) -> BoxFuture<'a, BulkStoreReport> {
        async move {
            let mut report = BulkStoreReport::default();
            for memory in memories {
                let id = crate::identity::stable_memory_id(&memory);
                match self.store(memory).await {
                    Ok(_) => report.stored += 1,
                    Err(error) => report.failures.push((id.to_string(), error.to_string())),
                }
            }
            report
        }
        .boxed()
    }
}

/// Delegating impl so an `Arc<T>` (including `Arc<dyn MemoryBackend>`) can be used wherever a
/// `MemoryBackend` is expected (e.g. wrapping a runtime-selected backend in an adapter).
impl<T: MemoryBackend + ?Sized> MemoryBackend for std::sync::Arc<T> {
    fn control_journal(&self) -> Option<crate::control::ControlJournal> {
        (**self).control_journal()
    }

    fn control_journal_for_write(
        &self,
    ) -> BoxFuture<'_, MemoryResult<Option<crate::control::ControlJournal>>> {
        (**self).control_journal_for_write()
    }

    fn find(&self, query: MemoryQuery) -> BoxFuture<'_, MemoryResult<Vec<SearchHit>>> {
        (**self).find(query)
    }

    fn find_goal_invariants(
        &self,
        query: MemoryQuery,
    ) -> BoxFuture<'_, MemoryResult<Vec<SearchHit>>> {
        (**self).find_goal_invariants(query)
    }

    fn store(&self, memory: StoreMemory) -> BoxFuture<'_, MemoryResult<MemoryRecord>> {
        (**self).store(memory)
    }

    fn revision_records(
        &self,
        node: QualifiedNode,
    ) -> BoxFuture<'_, MemoryResult<Vec<MemoryRecord>>> {
        (**self).revision_records(node)
    }

    fn invalidate_derivations(
        &self,
        sources: Vec<MemoryRecord>,
    ) -> BoxFuture<'_, MemoryResult<()>> {
        self.as_ref().invalidate_derivations(sources)
    }

    fn matches_legacy_revision(&self, memory: &StoreMemory, rows: &[MemoryRecord]) -> bool {
        (**self).matches_legacy_revision(memory, rows)
    }

    fn stage_revision(
        &self,
        generation: MemoryId,
        body: StoreMemory,
    ) -> BoxFuture<'_, MemoryResult<Vec<MemoryRecord>>> {
        (**self).stage_revision(generation, body)
    }

    fn transition_revision(
        &self,
        node: QualifiedNode,
        ids: Vec<MemoryId>,
        change: ProjectionChange,
    ) -> BoxFuture<'_, MemoryResult<Vec<MemoryRecord>>> {
        (**self).transition_revision(node, ids, change)
    }

    fn get_node(&self, node_id: &str) -> BoxFuture<'_, MemoryResult<Option<MemoryRecord>>> {
        (**self).get_node(node_id)
    }

    fn visit_session_records<'a>(
        &'a self,
        filter: crate::SessionListFilter,
        visit: &'a mut (dyn FnMut(MemoryRecord) -> MemoryResult<()> + Send),
    ) -> BoxFuture<'a, MemoryResult<()>> {
        (**self).visit_session_records(filter, visit)
    }

    fn scan_scoped_records(
        &self,
        query: MemoryQuery,
        page_size: usize,
    ) -> BoxFuture<'_, MemoryResult<Vec<MemoryRecord>>> {
        (**self).scan_scoped_records(query, page_size)
    }

    fn mark_used(&self, node_id: &str) -> BoxFuture<'_, MemoryResult<Option<MemoryRecord>>> {
        (**self).mark_used(node_id)
    }

    fn mark_used_expected(
        &self,
        expected_id: &MemoryId,
        expected_project: Option<&str>,
        expected_user_id: Option<&str>,
    ) -> BoxFuture<'_, MemoryResult<Option<MemoryRecord>>> {
        (**self).mark_used_expected(expected_id, expected_project, expected_user_id)
    }

    fn retract(&self, node_id: &str) -> BoxFuture<'_, MemoryResult<Option<RetractReport>>> {
        (**self).retract(node_id)
    }

    fn retract_with_details(
        &self,
        node_id: &str,
        reason: Option<&str>,
        superseded_by: Option<&str>,
    ) -> BoxFuture<'_, MemoryResult<Option<RetractReport>>> {
        (**self).retract_with_details(node_id, reason, superseded_by)
    }

    fn retract_expected(
        &self,
        expected_id: &MemoryId,
        expected_project: Option<&str>,
        expected_user_id: Option<&str>,
        reason: Option<&str>,
        superseded_by: Option<&str>,
    ) -> BoxFuture<'_, MemoryResult<Option<RetractReport>>> {
        (**self).retract_expected(
            expected_id,
            expected_project,
            expected_user_id,
            reason,
            superseded_by,
        )
    }

    fn forget(&self, node_id: &str, reason: &str) -> BoxFuture<'_, MemoryResult<ForgetReport>> {
        (**self).forget(node_id, reason)
    }

    fn forget_expected(
        &self,
        expected_id: &MemoryId,
        expected_project: Option<&str>,
        expected_user_id: Option<&str>,
        reason: &str,
    ) -> BoxFuture<'_, MemoryResult<ForgetReport>> {
        (**self).forget_expected(expected_id, expected_project, expected_user_id, reason)
    }

    fn forget_archived_record(&self, record_id: &MemoryId) -> BoxFuture<'_, MemoryResult<bool>> {
        (**self).forget_archived_record(record_id)
    }

    fn neighbors(
        &self,
        node_id: &str,
        hops: usize,
    ) -> BoxFuture<'_, MemoryResult<Vec<MemoryRecord>>> {
        (**self).neighbors(node_id, hops)
    }

    fn neighbors_for_record(
        &self,
        record: &MemoryRecord,
        hops: usize,
    ) -> BoxFuture<'_, MemoryResult<Vec<MemoryRecord>>> {
        (**self).neighbors_for_record(record, hops)
    }

    fn neighbors_scoped<'a>(
        &'a self,
        record: &'a MemoryRecord,
        hops: usize,
        query: &'a MemoryQuery,
    ) -> BoxFuture<'a, MemoryResult<Vec<MemoryRecord>>> {
        (**self).neighbors_scoped(record, hops, query)
    }

    fn by_entity(&self, entity: &str) -> BoxFuture<'_, MemoryResult<Vec<MemoryRecord>>> {
        (**self).by_entity(entity)
    }

    fn link(
        &self,
        from_node_id: &str,
        predicate: &str,
        to_node_id: &str,
    ) -> BoxFuture<'_, MemoryResult<MemoryRecord>> {
        (**self).link(from_node_id, predicate, to_node_id)
    }

    fn link_expected(
        &self,
        from_id: &MemoryId,
        from_project: Option<&str>,
        from_user_id: Option<&str>,
        predicate: &str,
        to_id: &MemoryId,
        to_project: Option<&str>,
        to_user_id: Option<&str>,
    ) -> BoxFuture<'_, MemoryResult<MemoryRecord>> {
        (**self).link_expected(
            from_id,
            from_project,
            from_user_id,
            predicate,
            to_id,
            to_project,
            to_user_id,
        )
    }

    fn projects(&self) -> BoxFuture<'_, MemoryResult<Vec<String>>> {
        (**self).projects()
    }

    fn tag_counts(&self, query: MemoryQuery) -> BoxFuture<'_, MemoryResult<Vec<crate::TagCount>>> {
        (**self).tag_counts(query)
    }

    fn bulk_store<'a>(
        &'a self,
        memories: Vec<StoreMemory>,
        batch_size: usize,
    ) -> BoxFuture<'a, BulkStoreReport> {
        (**self).bulk_store(memories, batch_size)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    use super::*;

    struct ScopedSpyBackend {
        scoped_called: Arc<AtomicBool>,
        unscoped_called: Arc<AtomicBool>,
        observed_project: Arc<std::sync::Mutex<Option<String>>>,
    }

    impl MemoryBackend for ScopedSpyBackend {
        fn find(&self, _: MemoryQuery) -> BoxFuture<'_, MemoryResult<Vec<SearchHit>>> {
            async { Ok(Vec::new()) }.boxed()
        }
        fn store(&self, _: StoreMemory) -> BoxFuture<'_, MemoryResult<MemoryRecord>> {
            async { Err(MemoryError::Backend("unused".into())) }.boxed()
        }
        fn get_node(&self, _: &str) -> BoxFuture<'_, MemoryResult<Option<MemoryRecord>>> {
            async { Ok(None) }.boxed()
        }
        fn neighbors_for_record(
            &self,
            _: &MemoryRecord,
            _: usize,
        ) -> BoxFuture<'_, MemoryResult<Vec<MemoryRecord>>> {
            self.unscoped_called.store(true, Ordering::SeqCst);
            async { Ok(Vec::new()) }.boxed()
        }
        fn neighbors_scoped<'a>(
            &'a self,
            _: &'a MemoryRecord,
            _: usize,
            query: &'a MemoryQuery,
        ) -> BoxFuture<'a, MemoryResult<Vec<MemoryRecord>>> {
            self.scoped_called.store(true, Ordering::SeqCst);
            *self.observed_project.lock().unwrap() = query.project.clone();
            async { Ok(Vec::new()) }.boxed()
        }
    }

    #[tokio::test]
    async fn arc_forwards_neighbors_scoped_without_unscoped_fallback() {
        let scoped_called = Arc::new(AtomicBool::new(false));
        let unscoped_called = Arc::new(AtomicBool::new(false));
        let observed_project = Arc::new(std::sync::Mutex::new(None));
        let concrete = Arc::new(ScopedSpyBackend {
            scoped_called: Arc::clone(&scoped_called),
            unscoped_called: Arc::clone(&unscoped_called),
            observed_project: Arc::clone(&observed_project),
        });
        let erased: Arc<dyn MemoryBackend> = concrete.clone();

        let seed = MemoryRecord::new(
            MemoryId::new("seed-1"),
            "node:seed",
            "seed",
            vec![],
            Default::default(),
            crate::MemoryTier::L1Atom,
        );
        let mut query = MemoryQuery::new("q");
        query.project = Some("personal/alice/work/acme/projA".into());

        let _ = concrete.neighbors_scoped(&seed, 1, &query).await.unwrap();
        assert!(scoped_called.load(Ordering::SeqCst));
        assert!(!unscoped_called.load(Ordering::SeqCst));
        assert_eq!(
            observed_project.lock().unwrap().as_deref(),
            Some("personal/alice/work/acme/projA")
        );

        scoped_called.store(false, Ordering::SeqCst);
        *observed_project.lock().unwrap() = None;
        let _ = erased.neighbors_scoped(&seed, 2, &query).await.unwrap();
        assert!(scoped_called.load(Ordering::SeqCst));
        assert!(!unscoped_called.load(Ordering::SeqCst));
        assert_eq!(
            observed_project.lock().unwrap().as_deref(),
            Some("personal/alice/work/acme/projA")
        );
    }

    #[tokio::test]
    async fn default_neighbors_scoped_is_fail_closed_without_unscoped_fallback() {
        struct UnscopedOnlyBackend;
        impl MemoryBackend for UnscopedOnlyBackend {
            fn find(&self, _: MemoryQuery) -> BoxFuture<'_, MemoryResult<Vec<SearchHit>>> {
                async { Ok(Vec::new()) }.boxed()
            }
            fn store(&self, _: StoreMemory) -> BoxFuture<'_, MemoryResult<MemoryRecord>> {
                async { Err(MemoryError::Backend("unused".into())) }.boxed()
            }
            fn get_node(&self, _: &str) -> BoxFuture<'_, MemoryResult<Option<MemoryRecord>>> {
                async { Ok(None) }.boxed()
            }
            fn neighbors_for_record(
                &self,
                _: &MemoryRecord,
                _: usize,
            ) -> BoxFuture<'_, MemoryResult<Vec<MemoryRecord>>> {
                panic!("neighbors_scoped must never fall back to unscoped neighbors_for_record");
            }
        }

        let seed = MemoryRecord::new(
            MemoryId::new("seed-1"),
            "node:seed",
            "seed",
            vec![],
            Default::default(),
            crate::MemoryTier::L1Atom,
        );
        let query = MemoryQuery::new("q").with_project("projA");
        let got = UnscopedOnlyBackend
            .neighbors_scoped(&seed, 1, &query)
            .await
            .unwrap();
        assert!(got.is_empty());
    }
}
