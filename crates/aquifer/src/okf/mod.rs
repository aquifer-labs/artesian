// SPDX-License-Identifier: Apache-2.0

//! A Git-friendly OKF bundle. Each typed Markdown document is one memory record.
//! File-backed reads see manual changes directly. Ordinary exchange never replaces
//! a divergent concept; application mutations require the record just read.

pub(crate) mod anchors;
mod bundle;
pub(crate) mod codec;
pub(crate) mod control_file;
#[cfg(feature = "qdrant")]
pub(crate) mod delivery;
mod disk;
mod links;
pub mod publication;
/// Exact predecessor retained alongside a revision's logical `revision_of` relation.
pub(crate) const REVISION_PARENT_ID: &str = "artesian.okf.revision_parent_id";
pub use bundle::{
    ChunkReconstructStats, OkfBundleExportReport, OkfBundleImportReport, OkfBundleValidationReport,
    OkfConceptVerification, okf_export_bundle, okf_import_bundle, okf_validate_bundle,
    okf_verify_concept, reconstruct_parent_chunks,
};
pub(crate) use codec::same_okf_record;
pub use codec::{OkfContext, okf_context};
#[cfg(feature = "qdrant")]
pub(crate) use codec::{is_manual_concept, rehome_revision, revision_digest};

use crate::{
    MemoryBackend, MemoryError, MemoryId, MemoryQuery, MemoryRecord, MemoryResult, MemoryState,
    Relation, RetractReport, SearchHit, SessionListFilter, StoreMemory, annotate_session_distances,
    decay::{DecayConfig, retrieval_strength},
    files::{matches_node_filter, matches_tenancy, query_terms, score_record},
    goal::GoalEvidence,
    graph::{by_entity_node_ids, normalize_relations, records_by_node_ids},
    identity::stable_memory_id,
    revision::{
        GROUP, ProjectionChange, QualifiedNode, is_staged, stage_record, validate_projection,
    },
    session::matches_checkpoint_record,
};
use cap_std::fs::Dir;
use chrono::Utc;
use disk::{Catalog, invalid};
use futures_util::{FutureExt, future::BoxFuture};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};

#[derive(Debug, Clone)]
pub struct OkfBackend {
    root: PathBuf,
}

#[derive(Debug, Default)]
pub(crate) struct OkfWriteReport {
    pub(crate) written: usize,
    pub(crate) unchanged: usize,
    pub(crate) conflicts: Vec<String>,
}

fn snapshot(dir: Option<&Dir>, intent: disk::Intent) -> MemoryResult<Catalog> {
    snapshot_at(dir, None, intent)
}

fn snapshot_at(
    dir: Option<&Dir>,
    revisions: Option<&mut disk::Revisions>,
    intent: disk::Intent,
) -> MemoryResult<Catalog> {
    let Some(dir) = dir else {
        return Ok(Catalog::new());
    };
    let (paths, mut rows): (Vec<_>, Vec<_>) = disk::scan(dir, revisions, intent)
        .map_err(|e| invalid(format!("could not scan bundle: {e}")))?
        .into_iter()
        .unzip();
    links::link_concepts(&mut rows)?;
    Ok(paths.into_iter().zip(rows).collect())
}

fn find_node<'a>(
    records: &'a Catalog,
    key: &str,
) -> MemoryResult<Option<(&'a PathBuf, &'a MemoryRecord)>> {
    if let Some(exact) = records.iter().find(|(_, r)| r.id.as_str() == key) {
        return Ok((!is_staged(exact.1)).then_some(exact));
    }
    let active: Vec<_> = records
        .iter()
        .filter(|(_, row)| {
            row.node_id == key && row.state == MemoryState::Active && !is_staged(row)
        })
        .collect();
    if let [only] = active.as_slice()
        && only.1.metadata.contains_key(GROUP)
    {
        return Ok(Some(*only));
    }
    let mut found = records
        .iter()
        .filter(|(_, r)| r.node_id == key && !is_staged(r));
    let first = found.next();
    if found.next().is_some() {
        return Err(invalid(format!(
            "ambiguous node_id {key}; use the exact memory id"
        )));
    }
    Ok(first)
}

pub(crate) fn rehome_previous_document(memory: &mut StoreMemory, new_id: &MemoryId) {
    codec::rehome_previous_document(memory, new_id);
}

impl OkfBackend {
    /// The root is the actual bundle directory, including its optional root index.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn initialize(&self) -> MemoryResult<()> {
        self.write(|dir| {
            let catalog = snapshot(Some(dir), disk::Intent::Write)?;
            if disk::read_index(Some(dir))?.is_none() {
                let index = disk::index_text(None, &catalog)?;
                disk::write_index(dir, &index, None)?;
            }
            Ok(())
        })
    }

    fn write<T>(&self, action: impl FnOnce(&Dir) -> MemoryResult<T>) -> MemoryResult<T> {
        let dir =
            disk::open_root(&self.root, true)?.ok_or_else(|| invalid("missing OKF bundle root"))?;
        let _lock = disk::lock(&dir).map_err(|e| invalid(format!("could not lock bundle: {e}")))?;
        action(&dir)
    }

    fn read(&self) -> MemoryResult<Catalog> {
        let dir = disk::open_root(&self.root, false)?;
        disk::consistent_read(dir.as_ref(), || snapshot(dir.as_ref(), disk::Intent::Read))
    }

    /// The exchange caller must point at an existing input bundle.
    #[cfg(any(test, feature = "qdrant"))]
    pub(crate) fn records(&self) -> MemoryResult<Vec<MemoryRecord>> {
        let dir = disk::open_root(&self.root, false)?.ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "OKF input bundle does not exist",
            )
        })?;
        disk::consistent_read(Some(&dir), || {
            Ok(snapshot(Some(&dir), disk::Intent::Read)?
                .into_values()
                .collect())
        })
    }

    #[cfg(any(test, feature = "qdrant"))]
    pub(crate) fn write_records(
        &self,
        records: &[MemoryRecord],
        dry_run: bool,
    ) -> MemoryResult<OkfWriteReport> {
        if dry_run {
            let root = disk::open_root(&self.root, false)?;
            return disk::consistent_read(root.as_ref(), || {
                plan(
                    root.as_ref(),
                    snapshot(root.as_ref(), disk::Intent::Write)?,
                    records,
                    &disk::Revisions::new(),
                    true,
                )
            });
        }
        self.write(|dir| {
            plan(
                Some(dir),
                snapshot(Some(dir), disk::Intent::Write)?,
                records,
                &disk::Revisions::new(),
                false,
            )
        })
    }

    async fn blocking<T: Send + 'static>(
        &self,
        f: impl FnOnce(Self) -> MemoryResult<T> + Send + 'static,
    ) -> MemoryResult<T> {
        let this = self.clone();
        tokio::task::spawn_blocking(move || f(this))
            .await
            .map_err(|e| MemoryError::Backend(e.to_string()))?
    }
}

fn plan(
    root: Option<&Dir>,
    mut catalog: Catalog,
    input: &[MemoryRecord],
    replace: &disk::Revisions,
    dry_run: bool,
) -> MemoryResult<OkfWriteReport> {
    let mut report = OkfWriteReport::default();
    let mut by_id: BTreeMap<_, _> = catalog
        .iter()
        .map(|(p, r)| (r.id.clone(), p.clone()))
        .collect();
    let mut changes = BTreeMap::new();
    for incoming in input {
        let path = match by_id.get(&incoming.id) {
            Some(path) => path.clone(),
            None => codec::record_path(incoming)?,
        };
        disk::validate_target(root, &path)?;
        if let Some(current) = catalog.get(&path) {
            let equivalent = if replace.contains_key(&current.id) {
                same_okf_record(current, incoming)?
            } else {
                // Activity in either live backend is expected between transfers.
                // Keep the destination's counters when this is the only difference.
                let mut comparable = incoming.clone();
                comparable.last_access = current.last_access;
                comparable.access_count = current.access_count;
                comparable.useful_count = current.useful_count;
                same_okf_record(current, &comparable)?
            };
            if equivalent {
                report.unchanged += 1;
                continue;
            }
            if current.id != incoming.id
                || !replace.contains_key(&current.id)
                || changes.contains_key(&path)
            {
                report.conflicts.push(format!(
                    "{}: divergent record at {}",
                    incoming.id,
                    path.display()
                ));
                continue;
            }
        } else if let Some(dir) = root
            && disk::exists(dir, &path)?
        {
            report
                .conflicts
                .push(format!("{}: occupied path {}", incoming.id, path.display()));
            continue;
        }
        // Capture the current bytes only for an explicitly authorized mutation.
        let previous = if let Some(expected) = replace.get(&incoming.id) {
            let text = disk::original(
                root.ok_or_else(|| invalid("replacement requires a bundle"))?,
                &path,
                codec::MAX_DOCUMENT_BYTES,
            )?;
            if text.as_deref().map(disk::revision).as_ref() != Some(expected) {
                report
                    .conflicts
                    .push(format!("{} changed during update", path.display()));
                continue;
            }
            text
        } else {
            None
        };
        by_id.insert(incoming.id.clone(), path.clone());
        catalog.insert(path.clone(), incoming.clone());
        changes.insert(path, previous);
    }
    if changes.values().any(Option::is_none) {
        report.conflicts.extend(disk::namespace_conflicts(
            root,
            catalog.keys().map(PathBuf::as_path),
        )?);
    }
    if !report.conflicts.is_empty() {
        return Ok(report);
    }
    let previous = disk::read_index(root)?;
    let index = disk::index_text(previous.as_deref(), &catalog)?;
    let target_keys: BTreeSet<_> = input
        .iter()
        .flat_map(|r| [r.id.as_str(), r.node_id.as_str()])
        .collect();
    let (paths, rows): (Vec<_>, Vec<_>) = catalog.into_iter().unzip();
    let resolved = links::resolved_links(&rows)?;
    let mut files = Vec::new();
    report.written = changes.len();
    for (path, record) in paths.into_iter().zip(&rows) {
        let before = if let Some(previous) = changes.remove(&path) {
            previous
        } else if let Some(dir) = root {
            // A previously unresolved target may appear or become ambiguous.
            // Only refresh the derived links of affected, still-current writers.
            if record.relations.is_empty()
                || (!target_keys.contains(record.id.as_str())
                    && !record
                        .relations
                        .iter()
                        .any(|e| target_keys.contains(e.object.as_str())))
            {
                continue;
            }
            let Some(current) = disk::original(dir, &path, codec::MAX_DOCUMENT_BYTES)? else {
                return Err(invalid(format!(
                    "{} disappeared during link refresh",
                    path.display()
                )));
            };
            let Some(mut on_disk) = codec::parse_record(&path, &current)? else {
                continue;
            };
            codec::add_inferred_relations(&mut on_disk, codec::inferred_relations(record))?;
            if &on_disk != record {
                continue;
            }
            Some(current)
        } else {
            continue;
        };
        let links = resolved
            .get(&record.id)
            .map(Vec::as_slice)
            .unwrap_or_default();
        let text = codec::render_record_with_links(&path, record, links)?;
        if text.len() > codec::MAX_DOCUMENT_BYTES {
            return Err(invalid(format!(
                "{} exceeds OKF document limit",
                path.display()
            )));
        }
        if before.as_deref() != Some(&text) {
            files.push((path, text, before));
        }
    }
    if !dry_run {
        let dir = root.ok_or_else(|| invalid("missing output directory"))?;
        for (path, text, before) in files {
            disk::publish(dir, &path, &text, before.as_deref())
                .map_err(|e| invalid(format!("publishing {}: {e}", path.display())))?;
        }
        // Re-running after interruption also repairs a missing/out-of-date index.
        disk::write_index(dir, &index, previous.as_deref())
            .map_err(|e| invalid(format!("publishing index.md: {e}")))?;
    }
    Ok(report)
}

fn no_conflicts(report: OkfWriteReport) -> MemoryResult<()> {
    if report.conflicts.is_empty() {
        Ok(())
    } else {
        Err(invalid(report.conflicts.join("; ")))
    }
}

pub(crate) fn as_record(
    memory: StoreMemory,
    id: MemoryId,
    existing: Option<&MemoryRecord>,
) -> MemoryResult<MemoryRecord> {
    memory.validate_confidence()?;
    memory.validate_record_semantics()?;
    let node_id = memory.node_id.unwrap_or_else(|| format!("node:{id}"));
    let relations = normalize_relations(memory.relations, &node_id);
    Ok(MemoryRecord {
        id,
        node_id,
        content: memory.content,
        tags: memory.tags,
        metadata: memory.metadata,
        tier: memory.tier,
        created_at: memory
            .created_at
            .or_else(|| existing.map(|r| r.created_at))
            .unwrap_or_else(Utc::now),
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
        last_access: existing.and_then(|r| r.last_access),
        access_count: existing.map_or(0, |r| r.access_count),
        useful_count: existing.map_or(0, |r| r.useful_count),
        state: existing.map_or(MemoryState::Active, |r| r.state),
    })
}

impl OkfBackend {
    fn find_scored(
        &self,
        query: MemoryQuery,
        mut score: impl FnMut(MemoryRecord) -> Option<SearchHit> + Send + 'static,
    ) -> BoxFuture<'_, MemoryResult<Vec<SearchHit>>> {
        self.blocking(move |this| {
            let records: Vec<_> = this.read()?.into_values().collect();
            let now = Utc::now();
            let decay = DecayConfig::default();
            let sort_by = query.sort_by;
            let limit = query.limit;
            let include_sessions = crate::query_requests_session_records(&query);
            let session_id = query.session_id.clone();
            let with_annotations = query.with_annotations;
            let mut hits: Vec<_> = records
                .iter()
                .filter(|r| !is_staged(r) && query.record_matches_history(r))
                .filter(|r| include_sessions || !crate::is_session_record(r))
                .filter(|r| {
                    matches_node_filter(r, query.node_id.as_deref(), &query.node_ids)
                        && query.matches_tags(&r.tags)
                        && query.matches_record_kind(r)
                        && matches_tenancy(r, &query)
                })
                .filter_map(|r| score(r.clone()))
                .collect();
            match sort_by {
                Some(crate::types::MemorySort::CreatedDesc) => {
                    hits.sort_by(|a, b| {
                        b.record
                            .created_at
                            .cmp(&a.record.created_at)
                            .then_with(|| a.record.id.cmp(&b.record.id))
                    });
                }
                Some(crate::types::MemorySort::UpdatedDesc) => {
                    hits.sort_by(|a, b| {
                        let au = a
                            .record
                            .last_access
                            .map_or(a.record.created_at, |acc| acc.max(a.record.created_at));
                        let bu = b
                            .record
                            .last_access
                            .map_or(b.record.created_at, |acc| acc.max(b.record.created_at));
                        bu.cmp(&au).then_with(|| a.record.id.cmp(&b.record.id))
                    });
                }
                None | Some(crate::types::MemorySort::Relevance) => {
                    hits.sort_by(|a, b| {
                        let ranked = |hit: &SearchHit| {
                            hit.score * retrieval_strength(&hit.record, &decay, now)
                        };
                        ranked(b)
                            .total_cmp(&ranked(a))
                            .then_with(|| b.record.created_at.cmp(&a.record.created_at))
                            .then_with(|| a.record.id.cmp(&b.record.id))
                    });
                }
            }
            hits.truncate(limit);
            if !with_annotations {
                for hit in &mut hits {
                    crate::v2_ext::strip_annotations_from_metadata(&mut hit.record.metadata);
                    crate::okf::codec::sanitize_source_for_recall(&mut hit.record.metadata);
                }
            }
            annotate_session_distances(&mut hits, &records, session_id.as_deref());
            Ok(hits)
        })
        .boxed()
    }
}

impl MemoryBackend for OkfBackend {
    fn control_journal(&self) -> Option<crate::control::ControlJournal> {
        Some(crate::control::ControlJournal::files(&self.root))
    }

    fn store(&self, memory: StoreMemory) -> BoxFuture<'_, MemoryResult<MemoryRecord>> {
        self.blocking(move |this| {
            let mut memory = memory;
            crate::scope::canonicalize_project(&mut memory.project, &mut memory.user_id)?;
            this.write(|dir| {
                let catalog = snapshot(Some(dir), disk::Intent::Write)?;
                let id = stable_memory_id(&memory);
                let existing = catalog.values().find(|r| r.id == id);
                let record = as_record(memory, id, existing)?;
                no_conflicts(plan(
                    Some(dir),
                    catalog,
                    std::slice::from_ref(&record),
                    &disk::Revisions::new(),
                    false,
                )?)?;
                Ok(record)
            })
        })
        .boxed()
    }

    fn revision_records(
        &self,
        node: QualifiedNode,
    ) -> BoxFuture<'_, MemoryResult<Vec<MemoryRecord>>> {
        self.blocking(move |this| {
            Ok(this
                .read()?
                .into_values()
                .filter(|record| node.matches(record))
                .collect())
        })
        .boxed()
    }

    fn stage_revision(
        &self,
        generation: MemoryId,
        body: StoreMemory,
    ) -> BoxFuture<'_, MemoryResult<Vec<MemoryRecord>>> {
        self.blocking(move |this| {
            this.write(|dir| {
                let node = QualifiedNode::from_store(&body)
                    .ok_or_else(|| invalid("a revision requires a node"))?;
                let catalog = snapshot(Some(dir), disk::Intent::Write)?;
                if let Some(existing) = catalog.values().find(|record| record.id == generation) {
                    validate_projection(&node, &generation, existing)?;
                    return Ok(vec![existing.clone()]);
                }
                let record = stage_record(generation, body)?;
                no_conflicts(plan(
                    Some(dir),
                    catalog,
                    std::slice::from_ref(&record),
                    &disk::Revisions::new(),
                    false,
                )?)?;
                Ok(vec![record])
            })
        })
        .boxed()
    }

    fn transition_revision(
        &self,
        node: QualifiedNode,
        ids: Vec<MemoryId>,
        change: ProjectionChange,
    ) -> BoxFuture<'_, MemoryResult<Vec<MemoryRecord>>> {
        self.blocking(move |this| {
            this.write(|dir| {
                let mut revisions = disk::Revisions::new();
                let catalog = snapshot_at(Some(dir), Some(&mut revisions), disk::Intent::Write)?;
                let mut rows = Vec::new();
                let mut updated = Vec::new();
                let mut allowed = BTreeMap::new();
                for id in ids {
                    let mut record = catalog
                        .values()
                        .find(|record| record.id == id)
                        .cloned()
                        .ok_or_else(|| invalid("revision record disappeared"))?;
                    if !node.matches(&record) {
                        return Err(invalid("revision points outside its qualified node"));
                    }
                    if change.apply(&mut record) {
                        allowed.insert(id.clone(), revisions[&id]);
                        updated.push(record.clone());
                    }
                    rows.push(record);
                }
                if !updated.is_empty() {
                    no_conflicts(plan(Some(dir), catalog, &updated, &allowed, false)?)?;
                }
                Ok(rows)
            })
        })
        .boxed()
    }

    fn find(&self, query: MemoryQuery) -> BoxFuture<'_, MemoryResult<Vec<SearchHit>>> {
        let terms = query_terms(&query.text);
        // Ordinary tagged recall and filter-only lookups can browse records without text overlap.
        let keep_zero = query.has_tag_filter() || query.is_filter_only();
        let with_annotations = query.with_annotations;
        self.find_scored(query, move |record| {
            score_record(record, &terms, keep_zero, with_annotations)
        })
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

    fn get_node(&self, key: &str) -> BoxFuture<'_, MemoryResult<Option<MemoryRecord>>> {
        let key = key.to_owned();
        self.blocking(move |this| Ok(find_node(&this.read()?, &key)?.map(|(_, r)| r.clone())))
            .boxed()
    }

    fn visit_session_records<'a>(
        &'a self,
        filter: SessionListFilter,
        visit: &'a mut (dyn FnMut(MemoryRecord) -> MemoryResult<()> + Send),
    ) -> BoxFuture<'a, MemoryResult<()>> {
        async move {
            let query = filter.records_query();
            let catalog = self.blocking(|this| this.read()).await?;
            for record in catalog
                .into_values()
                .filter(|record| matches_checkpoint_record(record, &query))
            {
                visit(record)?;
            }
            Ok(())
        }
        .boxed()
    }

    fn scan_scoped_records(
        &self,
        mut query: MemoryQuery,
        _page_size: usize,
    ) -> BoxFuture<'_, MemoryResult<Vec<MemoryRecord>>> {
        query.track_access = Some(false);
        self.blocking(move |this| {
            let include_sessions = crate::query_requests_session_records(&query);
            Ok(this
                .read()?
                .into_values()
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
        })
        .boxed()
    }

    fn tag_counts(&self, query: MemoryQuery) -> BoxFuture<'_, MemoryResult<Vec<crate::TagCount>>> {
        self.blocking(move |this| {
            Ok(crate::tag_counts::count_records(
                this.read()?.into_values(),
                &query,
            ))
        })
        .boxed()
    }

    fn projects(&self) -> BoxFuture<'_, MemoryResult<Vec<String>>> {
        self.blocking(|this| {
            Ok(this
                .read()?
                .into_values()
                .filter_map(|r| r.project)
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect())
        })
        .boxed()
    }

    fn neighbors_for_record(
        &self,
        record: &MemoryRecord,
        hops: usize,
    ) -> BoxFuture<'_, MemoryResult<Vec<MemoryRecord>>> {
        self.neighbors(record.id.as_str(), hops)
    }

    fn neighbors_scoped<'a>(
        &'a self,
        record: &'a MemoryRecord,
        hops: usize,
        query: &'a MemoryQuery,
    ) -> BoxFuture<'a, MemoryResult<Vec<MemoryRecord>>> {
        let key = record.id.as_str().to_owned();
        async move {
            if key.trim().is_empty() || hops == 0 {
                return Ok(Vec::new());
            }
            let include_sessions = crate::query_requests_session_records(query);
            let allow_retracted = query.include_archived || query.include_retracted;
            let query = query.clone();
            self.blocking(move |this| {
                let records = this.read()?;
                let eligible: BTreeMap<_, _> = records
                    .into_iter()
                    .filter(|(_, candidate)| {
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
                            && matches_tenancy(candidate, &query)
                            && query.matches_tags(&candidate.tags)
                            && query.matches_record_kind(candidate)
                    })
                    .collect();
                let Some((_, origin)) = find_node(&eligible, &key)? else {
                    return Ok(vec![]);
                };
                let rows: Vec<_> = eligible
                    .values()
                    .filter(|target| links::may_reference(origin, target))
                    .cloned()
                    .collect();
                links::linked_neighbors(&rows, origin, hops)
            })
            .await
        }
        .boxed()
    }

    fn by_entity(&self, entity: &str) -> BoxFuture<'_, MemoryResult<Vec<MemoryRecord>>> {
        let entity = entity.to_owned();
        self.blocking(move |this| {
            let rows: Vec<_> = this.read()?.into_values().collect();
            Ok(records_by_node_ids(
                &rows,
                by_entity_node_ids(&rows, &entity),
            ))
        })
        .boxed()
    }

    fn neighbors(&self, key: &str, hops: usize) -> BoxFuture<'_, MemoryResult<Vec<MemoryRecord>>> {
        let key = key.to_owned();
        self.blocking(move |this| {
            let records = this.read()?;
            let Some((_, origin)) = find_node(&records, &key)? else {
                return Ok(vec![]);
            };
            let rows: Vec<_> = records
                .values()
                .filter(|target| links::may_reference(origin, target))
                .cloned()
                .collect();
            links::linked_neighbors(&rows, origin, hops)
        })
        .boxed()
    }

    fn mark_used(&self, key: &str) -> BoxFuture<'_, MemoryResult<Option<MemoryRecord>>> {
        let key = key.to_owned();
        self.blocking(move |this| {
            this.write(|dir| {
                let mut revisions = disk::Revisions::new();
                let catalog = snapshot_at(Some(dir), Some(&mut revisions), disk::Intent::Write)?;
                let Some((_, record)) = find_node(&catalog, &key)? else {
                    return Ok(None);
                };
                let mut updated = record.clone();
                updated.useful_count = updated.useful_count.saturating_add(1);
                let allowed = BTreeMap::from([(updated.id.clone(), revisions[&updated.id])]);
                no_conflicts(plan(
                    Some(dir),
                    catalog,
                    std::slice::from_ref(&updated),
                    &allowed,
                    false,
                )?)?;
                Ok(Some(updated))
            })
        })
        .boxed()
    }

    fn invalidate_derivations(
        &self,
        sources: Vec<MemoryRecord>,
    ) -> BoxFuture<'_, MemoryResult<()>> {
        self.blocking(move |this| {
            if sources.is_empty() {
                return Ok(());
            }
            this.write(|dir| {
                let mut revisions = disk::Revisions::new();
                let catalog = snapshot_at(Some(dir), Some(&mut revisions), disk::Intent::Write)?;
                let candidates = catalog.values().cloned().collect::<Vec<_>>();
                let changed = crate::revision::affected_claims(&candidates, &sources);
                let allowed = changed
                    .iter()
                    .map(|record| (record.id.clone(), revisions[&record.id]))
                    .collect();
                no_conflicts(plan(Some(dir), catalog, &changed, &allowed, false)?)
            })
        })
        .boxed()
    }

    fn retract(&self, key: &str) -> BoxFuture<'_, MemoryResult<Option<RetractReport>>> {
        let key = key.to_owned();
        self.blocking(move |this| {
            this.write(|dir| {
                let mut revisions = disk::Revisions::new();
                let catalog = snapshot_at(Some(dir), Some(&mut revisions), disk::Intent::Write)?;
                let Some((_, record)) = find_node(&catalog, &key)? else {
                    return Ok(None);
                };
                let mut original = record.clone();
                // The audit record id is stable even if a previous write stopped before updating the index.
                let audit_node = format!("retract:{}", original.node_id);
                let rel =
                    Relation::new(&original.node_id, "superseded_by", &audit_node, &audit_node);
                let mut audit =
                    StoreMemory::atom(format!("Memory {} was retracted.", original.node_id));
                audit.node_id = Some(audit_node);
                audit.scope = original.scope;
                audit.tier = original.tier;
                audit.project = original.project.clone();
                audit.user_id = original.user_id.clone();
                audit.agent_id = original.agent_id.clone();
                audit.session_id = original.session_id.clone();
                audit.task_id = original.task_id.clone();
                audit.author_id = original.author_id.clone();
                audit.source = Some("artesian.retract".into());
                audit.confidence = original.confidence;
                audit.tags = vec!["retraction".into(), "supersede".into()];
                audit.relations = vec![rel.clone()];
                let audit_id = stable_memory_id(&audit);
                let previous = catalog.values().find(|r| r.id == audit_id);
                let at = original
                    .metadata
                    .get("retracted_at")
                    .and_then(|s| s.parse().ok())
                    .or_else(|| previous.map(|r| r.created_at))
                    .unwrap_or_else(Utc::now);
                audit.created_at = Some(at);
                audit.metadata = BTreeMap::from([
                    ("retracted_at".into(), at.to_rfc3339()),
                    ("retracted_node_id".into(), original.node_id.clone()),
                    ("retracted_record_id".into(), original.id.to_string()),
                ]);
                let supersede = as_record(audit, audit_id, previous)?;
                original.state = MemoryState::Retracted;
                original
                    .metadata
                    .insert("retracted_at".into(), at.to_rfc3339());
                original.relations = normalize_relations(
                    original.relations.into_iter().chain([rel]),
                    &original.node_id,
                );
                let candidates = catalog.values().cloned().collect::<Vec<_>>();
                let mut changed =
                    crate::revision::affected_claims(&candidates, std::slice::from_ref(&original));
                changed.push(original.clone());
                let allowed = changed
                    .iter()
                    .map(|record| (record.id.clone(), revisions[&record.id]))
                    .collect();
                changed.push(supersede.clone());
                no_conflicts(plan(Some(dir), catalog, &changed, &allowed, false)?)?;
                Ok(Some(RetractReport {
                    retracted: original,
                    supersede,
                }))
            })
        })
        .boxed()
    }
}

#[cfg(test)]
mod tests;
