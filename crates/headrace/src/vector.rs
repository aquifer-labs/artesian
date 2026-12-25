// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, sync::Arc};

use aquifer::{
    MemoryBackend, MemoryQuery, MemoryTier, Relation, StoreMemory,
    task_ref::{TaskRef, WORK_ITEM_PREFIX},
    v2_ext::{V2Ext, WorkItemRef},
};
use futures_util::{FutureExt, future::BoxFuture};

use crate::{
    ClaimRequest, FilesTaskStore, NewTask, Task, TaskImportOutcome, TaskResult, TaskStore,
    TransitionTask,
};

#[derive(Clone)]
pub struct VectorTaskStore {
    source: FilesTaskStore,
    memory: Arc<dyn MemoryBackend>,
}

impl VectorTaskStore {
    pub fn new(source: FilesTaskStore, memory: Arc<dyn MemoryBackend>) -> Self {
        Self { source, memory }
    }

    pub fn source(&self) -> &FilesTaskStore {
        &self.source
    }

    pub async fn import_task(&self, task: Task) -> TaskResult<TaskImportOutcome> {
        let outcome = self.source.import_task(task).await?;
        self.index_task(outcome.task()).await?;
        Ok(outcome)
    }

    /// Replay every remaining `.reservations/.pending-sync/<id>` marker from the
    /// authoritative Markdown file into `memory`, recovering from crashes between
    /// filesystem commit and vector upsert.
    pub async fn reconcile_pending_sync(&self) -> TaskResult<usize> {
        let entries = self.source.pending_sync_entries()?;
        let mut replayed = 0usize;
        for entry in entries {
            match self.source.get(&entry.id).await? {
                Some(task) => {
                    self.index_task(&task).await?;
                    replayed += 1;
                }
                None => {
                    // Authoritative Markdown file was removed; drop stale marker.
                    self.source.clear_pending_sync(&entry.id)?;
                }
            }
        }
        Ok(replayed)
    }

    async fn index_task(&self, task: &Task) -> TaskResult<()> {
        // Durable pending-sync journal marker written before modifying the vector backend.
        self.source.record_pending_sync(task)?;

        let canonical_ref = normalize_task_ref(&task.id);
        let (node_id, task_id_field, relations, mut metadata) = if let Some(ref parsed) = canonical_ref {
            let self_node = parsed.node_id();
            let mut wi = WorkItemRef::new(parsed);
            wi.status = Some(task.status.directory().to_string());
            wi.title = Some(task.title.chars().take(240).collect());

            if let Some(parent_val) = task.extra.get("parent_ref").and_then(|v| v.as_str()) {
                if let Some(parent_ref) = normalize_task_ref(parent_val) {
                    wi.parent_ref = Some(parent_ref.canonical);
                }
            }
            if let Some(ext_url) = task.extra.get("external_url").and_then(|v| v.as_str()) {
                wi.external_url = Some(ext_url.to_string());
            }
            if let Some(sec_seq) = task.extra.get("secondary_refs").and_then(|v| v.as_sequence()) {
                let sec_refs: Vec<String> = sec_seq
                    .iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect();
                let _ = wi.set_secondary_refs(sec_refs);
            }

            let mut ext = V2Ext::default();
            ext.work_item = Some(wi);
            let mut meta = BTreeMap::new();
            meta.insert("entity_kind".to_string(), "work_item".to_string());
            meta.insert("task_id".to_string(), parsed.canonical.clone());
            meta.insert(
                "task_status".to_string(),
                task.status.directory().to_string(),
            );
            ext.apply_to_metadata(&mut meta)?;

            let mut rels = Vec::new();
            for blocker in &task.blockers {
                if let Some(bref) = normalize_task_ref(blocker) {
                    rels.push(Relation::new(
                        bref.node_id(),
                        "blocks",
                        self_node.clone(),
                        self_node.clone(),
                    ));
                }
            }
            for child in &task.children {
                if let Some(cref) = normalize_task_ref(child) {
                    rels.push(Relation::new(
                        self_node.clone(),
                        "parent_of",
                        cref.node_id(),
                        self_node.clone(),
                    ));
                }
            }

            (self_node, parsed.canonical.clone(), rels, meta)
        } else {
            // Legacy unprefixed IDs stay readable/indexable without silent renaming.
            let mut meta = BTreeMap::new();
            meta.insert("entity_kind".to_string(), "work_item".to_string());
            meta.insert("task_id".to_string(), task.id.clone());
            meta.insert(
                "task_status".to_string(),
                task.status.directory().to_string(),
            );
            (
                format!("{WORK_ITEM_PREFIX}{}", task.id),
                task.id.clone(),
                Vec::new(),
                meta,
            )
        };

        if let Some(ref claimant) = task.claimed_by {
            metadata.insert("claimed_by".to_string(), claimant.clone());
        }

        self.memory
            .store(StoreMemory {
                content: format!("{} {}", task.title, task.description),
                tags: vec!["task".to_string(), task.status.directory().to_string()],
                metadata,
                tier: MemoryTier::L1Atom,
                node_id: Some(node_id),
                created_at: Some(task.updated_at),
                scope: None,
                agent_id: None,
                session_id: None,
                task_id: Some(task_id_field),
                user_id: None,
                project: None,
                source: None,
                author_id: None,
                confidence: None,
                record_kind: None,
                evidence_ref: None,
                supersedes_id: None,
                relations,
            })
            .await?;

        self.source.clear_pending_sync(&task.id)?;
        Ok(())
    }
}

fn normalize_task_ref(raw: &str) -> Option<TaskRef> {
    let trimmed = raw.trim();
    if let Ok(parsed) = TaskRef::parse(trimmed) {
        return Some(parsed);
    }
    if trimmed.starts_with("T-") || trimmed.starts_with("t-") {
        return TaskRef::from_parts("local", trimmed).ok();
    }
    None
}

impl TaskStore for VectorTaskStore {
    fn create(&self, task: NewTask) -> BoxFuture<'_, TaskResult<Task>> {
        async move {
            let task = self.source.create(task).await?;
            self.index_task(&task).await?;
            Ok(task)
        }
        .boxed()
    }

    fn claim(&self, request: ClaimRequest) -> BoxFuture<'_, TaskResult<Option<Task>>> {
        async move {
            let task = self.source.claim(request).await?;
            if let Some(task) = &task {
                self.index_task(task).await?;
            }
            Ok(task)
        }
        .boxed()
    }

    fn transition(&self, transition: TransitionTask) -> BoxFuture<'_, TaskResult<Task>> {
        async move {
            let task = self.source.transition(transition).await?;
            self.index_task(&task).await?;
            Ok(task)
        }
        .boxed()
    }

    fn get(&self, id: &str) -> BoxFuture<'_, TaskResult<Option<Task>>> {
        self.source.get(id)
    }

    fn list(&self) -> BoxFuture<'_, TaskResult<Vec<Task>>> {
        self.source.list()
    }

    fn find(&self, query: &str) -> BoxFuture<'_, TaskResult<Vec<Task>>> {
        let query = query.to_string();
        async move {
            let hits = self
                .memory
                .find(MemoryQuery::new(query.clone()).with_limit(25))
                .await?;
            let mut tasks = Vec::new();
            for hit in hits {
                // Accept canonical task_id, metadata["task_id"], work_item:<id>, and legacy task:<id>.
                let candidate_id = hit
                    .record
                    .task_id
                    .as_deref()
                    .or_else(|| hit.record.metadata.get("task_id").map(String::as_str))
                    .or_else(|| hit.record.node_id.strip_prefix(WORK_ITEM_PREFIX))
                    .or_else(|| hit.record.node_id.strip_prefix("task:"));
                let Some(task_id) = candidate_id else {
                    continue;
                };
                if let Some(task) = self.source.get(task_id).await? {
                    if !tasks.iter().any(|existing: &Task| existing.id == task.id) {
                        tasks.push(task);
                    }
                }
            }
            if tasks.is_empty() {
                return self.source.find(&query).await;
            }
            Ok(tasks)
        }
        .boxed()
    }
}
