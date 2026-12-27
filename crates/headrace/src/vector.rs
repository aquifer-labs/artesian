// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, sync::Arc};

use aquifer::{
    MemoryBackend, MemoryQuery, MemoryScope, MemoryTier, Relation, ResolvedScope, StoreMemory,
    task_ref::{TaskRef, WORK_ITEM_PREFIX, WorkItemKey},
    v2_ext::{V2Ext, WorkItemRef},
};
use futures_util::{FutureExt, future::BoxFuture};

use crate::{
    ClaimRequest, FilesTaskStore, NewTask, Task, TaskError, TaskImportOutcome, TaskResult,
    TaskStore, TransitionTask,
};

const DEFAULT_WORK_ITEM_COLLECTION: &str = "default";

#[derive(Debug, Clone, PartialEq, Eq)]
struct ResolvedTaskScope {
    collection: String,
    resolved_scope: String,
    project: String,
    owner: String,
    scope: MemoryScope,
    work_item_key: Option<WorkItemKey>,
}

#[derive(Clone)]
pub struct VectorTaskStore {
    source: FilesTaskStore,
    memory: Arc<dyn MemoryBackend>,
    collection: Option<String>,
    project: Option<String>,
    owner: Option<String>,
    scope: Option<MemoryScope>,
}

impl VectorTaskStore {
    pub fn new(source: FilesTaskStore, memory: Arc<dyn MemoryBackend>) -> Self {
        Self {
            source,
            memory,
            collection: None,
            project: None,
            owner: None,
            scope: None,
        }
    }

    /// Construct a scope-bound `VectorTaskStore` and eagerly validate its canonical
    /// `collection`, `project`, and `owner` bindings.
    pub fn scoped(
        source: FilesTaskStore,
        memory: Arc<dyn MemoryBackend>,
        collection: impl Into<String>,
        project: impl Into<String>,
        owner: impl Into<String>,
    ) -> TaskResult<Self> {
        let store = Self::new(source, memory).with_scope(collection, project, owner);
        let _ = store.resolve_store_scope()?;
        Ok(store)
    }

    pub fn with_scope(
        mut self,
        collection: impl Into<String>,
        project: impl Into<String>,
        owner: impl Into<String>,
    ) -> Self {
        self.collection = Some(collection.into());
        self.project = Some(project.into());
        self.owner = Some(owner.into());
        self
    }

    #[deprecated(since = "0.8.6", note = "use with_scope() instead")]
    pub fn with_collection(mut self, collection: impl Into<String>) -> Self {
        self.collection = Some(collection.into());
        self
    }

    pub fn with_project(mut self, project: impl Into<String>) -> Self {
        self.project = Some(project.into());
        self
    }

    pub fn with_owner(mut self, owner: impl Into<String>) -> Self {
        self.owner = Some(owner.into());
        self
    }

    #[deprecated(
        since = "0.8.6",
        note = "explicit memory scope override is superseded by with_scope()"
    )]
    pub fn with_memory_scope(mut self, scope: MemoryScope) -> Self {
        self.scope = Some(scope);
        self
    }

    pub fn source(&self) -> &FilesTaskStore {
        &self.source
    }

    pub fn collection(&self) -> Option<&str> {
        self.collection.as_deref()
    }

    pub fn project(&self) -> Option<&str> {
        self.project.as_deref()
    }

    pub fn owner(&self) -> Option<&str> {
        self.owner.as_deref()
    }

    pub async fn import_task(&self, task: Task) -> TaskResult<TaskImportOutcome> {
        let canonical_ref = normalize_task_ref(&task.id);
        let _ = self.resolve_task_scope(&task, canonical_ref.as_ref())?;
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

    fn resolve_store_scope(&self) -> TaskResult<Option<ResolvedTaskScope>> {
        resolve_scope_fields(
            self.collection.as_deref(),
            self.project.as_deref(),
            self.owner.as_deref(),
            self.scope,
            None,
            None,
        )
    }

    fn resolve_task_scope(
        &self,
        task: &Task,
        canonical_ref: Option<&TaskRef>,
    ) -> TaskResult<Option<ResolvedTaskScope>> {
        let task_collection = extra_non_empty_str(&task.extra, "collection")?;
        let task_project = extra_non_empty_str(&task.extra, "project")?;
        let task_owner_raw = extra_non_empty_str(&task.extra, "owner")?;
        let task_user_id_raw = extra_non_empty_str(&task.extra, "user_id")?;
        let task_owner = match (task_owner_raw, task_user_id_raw) {
            (Some(owner), Some(user_id)) if owner != user_id => {
                return Err(TaskError::InvalidFile(format!(
                    "task {} has conflicting owner {owner:?} and user_id {user_id:?}",
                    task.id
                )));
            }
            (Some(owner), _) | (None, Some(owner)) => Some(owner),
            (None, None) => None,
        };
        let task_scope = match extra_non_empty_str(&task.extra, "scope")? {
            Some(raw) => Some(parse_memory_scope(&raw).ok_or_else(|| {
                TaskError::InvalidFile(format!("invalid task scope {raw:?} on task {}", task.id))
            })?),
            None => None,
        };
        let explicit_key = extra_non_empty_str(&task.extra, "work_item_key")?;

        let collection = merge_scope_field(
            "collection",
            &task.id,
            self.collection.as_deref(),
            task_collection.as_deref(),
        )?;
        let project = merge_scope_field(
            "project",
            &task.id,
            self.project.as_deref(),
            task_project.as_deref(),
        )?;
        let owner = merge_scope_field(
            "owner",
            &task.id,
            self.owner.as_deref(),
            task_owner.as_deref(),
        )?;
        let scope = match (self.scope, task_scope) {
            (Some(store_s), Some(task_s)) if store_s != task_s => {
                return Err(TaskError::InvalidFile(format!(
                    "task {} scope {task_s:?} conflicts with store scope {store_s:?}",
                    task.id
                )));
            }
            (Some(s), _) | (None, Some(s)) => Some(s),
            (None, None) => None,
        };

        resolve_scope_fields(
            collection.as_deref(),
            project.as_deref(),
            owner.as_deref(),
            scope,
            canonical_ref,
            explicit_key.as_deref(),
        )
    }

    async fn index_task(&self, task: &Task) -> TaskResult<()> {
        let canonical_ref = normalize_task_ref(&task.id);
        let resolved_scope = self.resolve_task_scope(task, canonical_ref.as_ref())?.ok_or_else(
            || {
                TaskError::InvalidFile(format!(
                    "ambiguous task scope: task {} requires canonical collection/project/owner scope",
                    task.id
                ))
            },
        )?;

        // Durable pending-sync journal marker written before modifying the vector backend.
        self.source.record_pending_sync(task)?;

        let (node_id, task_id_field, relations, mut metadata) =
            if let Some(ref parsed) = canonical_ref {
                let self_node = parsed.node_id();
                let mut wi = WorkItemRef::new(parsed);
                wi.status = Some(task.status.directory().to_string());
                wi.title = Some(task.title.chars().take(240).collect());

                if let Some(parent_val) = task.extra.get("parent_ref").and_then(|v| v.as_str())
                    && let Some(parent_ref) = normalize_task_ref(parent_val)
                {
                    wi.parent_ref = Some(parent_ref.canonical);
                }
                if let Some(ext_url) = task.extra.get("external_url").and_then(|v| v.as_str()) {
                    wi.external_url = Some(ext_url.to_string());
                }
                if let Some(sec_seq) = task
                    .extra
                    .get("secondary_refs")
                    .and_then(|v| v.as_sequence())
                {
                    let sec_refs: Vec<String> = sec_seq
                        .iter()
                        .filter_map(|v| v.as_str().map(str::to_string))
                        .collect();
                    let _ = wi.set_secondary_refs(sec_refs);
                }

                let ext = V2Ext {
                    work_item: Some(wi),
                    ..Default::default()
                };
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

        let (scope, user_id, project) = {
            metadata.insert("collection".to_string(), resolved_scope.collection.clone());
            metadata.insert(
                "resolved_scope".to_string(),
                resolved_scope.resolved_scope.clone(),
            );
            metadata.insert("project".to_string(), resolved_scope.project.clone());
            metadata.insert("owner".to_string(), resolved_scope.owner.clone());
            if let Some(ref key) = resolved_scope.work_item_key {
                metadata.insert("work_item_key".to_string(), key.to_string());
            }
            (
                Some(resolved_scope.scope),
                Some(resolved_scope.owner.clone()),
                Some(resolved_scope.project.clone()),
            )
        };

        self.memory
            .store(StoreMemory {
                content: format!("{} {}", task.title, task.description),
                tags: vec!["task".to_string(), task.status.directory().to_string()],
                metadata,
                tier: MemoryTier::L1Atom,
                node_id: Some(node_id),
                created_at: Some(task.updated_at),
                scope,
                agent_id: None,
                session_id: None,
                task_id: Some(task_id_field),
                user_id,
                project,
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

fn parse_memory_scope(raw: &str) -> Option<MemoryScope> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "shared" => Some(MemoryScope::Shared),
        "agent" => Some(MemoryScope::Agent),
        "session" => Some(MemoryScope::Session),
        "task" => Some(MemoryScope::Task),
        _ => None,
    }
}

fn extra_non_empty_str(
    extra: &BTreeMap<String, serde_yaml::Value>,
    key: &str,
) -> TaskResult<Option<String>> {
    match extra.get(key) {
        None | Some(serde_yaml::Value::Null) => Ok(None),
        Some(serde_yaml::Value::String(raw)) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err(TaskError::InvalidFile(format!(
                    "task front matter key {key:?} must not be empty"
                )));
            }
            Ok(Some(trimmed.to_string()))
        }
        Some(_) => Err(TaskError::InvalidFile(format!(
            "task front matter key {key:?} must be a string"
        ))),
    }
}

fn merge_scope_field(
    field: &str,
    task_id: &str,
    store_value: Option<&str>,
    task_value: Option<&str>,
) -> TaskResult<Option<String>> {
    let store_trimmed = store_value.map(str::trim).filter(|s| !s.is_empty());
    let task_trimmed = task_value.map(str::trim).filter(|s| !s.is_empty());
    if let (Some(sv), Some(tv)) = (store_trimmed, task_trimmed)
        && sv != tv
    {
        return Err(TaskError::InvalidFile(format!(
            "task {task_id} {field} {tv:?} conflicts with store {field} {sv:?}"
        )));
    }
    Ok(store_trimmed.or(task_trimmed).map(str::to_string))
}

fn resolve_scope_fields(
    collection: Option<&str>,
    project: Option<&str>,
    owner: Option<&str>,
    scope: Option<MemoryScope>,
    canonical_ref: Option<&TaskRef>,
    explicit_work_item_key: Option<&str>,
) -> TaskResult<Option<ResolvedTaskScope>> {
    let collection_trimmed = collection.map(str::trim);
    let project_trimmed = project.map(str::trim);
    let owner_trimmed = owner.map(str::trim);

    if collection_trimmed.is_some_and(str::is_empty) {
        return Err(TaskError::InvalidFile(
            "task collection must not be empty".into(),
        ));
    }
    if project_trimmed.is_some_and(str::is_empty) {
        return Err(TaskError::InvalidFile(
            "task project must not be empty".into(),
        ));
    }
    if owner_trimmed.is_some_and(str::is_empty) {
        return Err(TaskError::InvalidFile(
            "task owner must not be empty".into(),
        ));
    }

    let any_scope = collection_trimmed.is_some()
        || project_trimmed.is_some()
        || owner_trimmed.is_some()
        || explicit_work_item_key.is_some();
    if !any_scope {
        return Err(TaskError::InvalidFile(
            "ambiguous task scope: collection, project, and owner are required".into(),
        ));
    }

    let Some(raw_project) = project_trimmed else {
        return Err(TaskError::InvalidFile(
            "ambiguous task scope: project is required when owner, collection, or work_item_key is set"
                .into(),
        ));
    };

    let (resolved_collection, resolved_project, resolved_owner, resolved_scope_str) = if let Some(
        ns,
    ) =
        ResolvedScope::for_project(raw_project)
            .map_err(|error| TaskError::InvalidFile(error.to_string()))?
    {
        if ns.boundary_id.is_none() {
            return Err(TaskError::InvalidFile(format!(
                "ambiguous task scope: namespace {raw_project:?} is missing an organization boundary"
            )));
        }
        if let Some(explicit_owner) = owner_trimmed
            && explicit_owner != ns.owner
        {
            return Err(TaskError::InvalidFile(format!(
                "task owner {explicit_owner:?} does not match namespace owner {:?}",
                ns.owner
            )));
        }
        let coll = match collection_trimmed {
            Some(explicit_coll) if explicit_coll != ns.collection => {
                return Err(TaskError::InvalidFile(format!(
                    "task collection {explicit_coll:?} does not match namespace collection {:?}",
                    ns.collection
                )));
            }
            Some(explicit_coll) => explicit_coll.to_string(),
            None => ns.collection,
        };
        (coll, ns.namespace_path.clone(), ns.owner, ns.namespace_path)
    } else {
        let Some(explicit_owner) = owner_trimmed else {
            return Err(TaskError::InvalidFile(format!(
                "ambiguous task scope: owner is required for project {raw_project:?}"
            )));
        };
        let coll = collection_trimmed
            .unwrap_or(DEFAULT_WORK_ITEM_COLLECTION)
            .to_string();
        (
            coll,
            raw_project.to_string(),
            explicit_owner.to_string(),
            format!("{explicit_owner}/{raw_project}"),
        )
    };

    let work_item_key = match canonical_ref {
        Some(parsed) => {
            let key =
                WorkItemKey::new(&resolved_collection, &resolved_scope_str, &parsed.canonical)
                    .map_err(|error| TaskError::InvalidFile(error.to_string()))?;
            if let Some(explicit_key) = explicit_work_item_key {
                let expected = key.to_string();
                if explicit_key != expected {
                    return Err(TaskError::InvalidFile(format!(
                        "task work_item_key {explicit_key:?} does not match resolved key {expected:?}"
                    )));
                }
            }
            Some(key)
        }
        None => {
            if explicit_work_item_key.is_some() {
                return Err(TaskError::InvalidFile(
                    "task work_item_key requires a canonical task_ref id".into(),
                ));
            }
            None
        }
    };

    Ok(Some(ResolvedTaskScope {
        collection: resolved_collection,
        resolved_scope: resolved_scope_str,
        project: resolved_project,
        owner: resolved_owner,
        scope: scope.unwrap_or(MemoryScope::Task),
        work_item_key,
    }))
}

fn hit_matches_resolved_scope(
    record: &aquifer::MemoryRecord,
    expected: &ResolvedTaskScope,
) -> bool {
    if record.project.as_deref() != Some(expected.project.as_str()) {
        return false;
    }
    if record.user_id.as_deref() != Some(expected.owner.as_str()) {
        return false;
    }
    if let Some(actual_collection) = record.metadata.get("collection")
        && actual_collection != &expected.collection
    {
        return false;
    }
    let has_canonical_ref = record
        .task_id
        .as_deref()
        .or_else(|| record.node_id.strip_prefix(WORK_ITEM_PREFIX))
        .is_some_and(|raw| normalize_task_ref(raw).is_some());
    match record.metadata.get("work_item_key") {
        Some(actual_key) => {
            let prefix = format!("{}::{}::", expected.collection, expected.resolved_scope);
            if !actual_key.starts_with(&prefix) {
                return false;
            }
        }
        None if has_canonical_ref => return false,
        None => {}
    }
    true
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
            let _ = self.resolve_store_scope()?;
            let task = self.source.create(task).await?;
            self.index_task(&task).await?;
            Ok(task)
        }
        .boxed()
    }

    fn claim(&self, request: ClaimRequest) -> BoxFuture<'_, TaskResult<Option<Task>>> {
        async move {
            let _ = self.resolve_store_scope()?;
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
            let _ = self.resolve_store_scope()?;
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
            let resolved = self.resolve_store_scope()?.ok_or_else(|| {
                TaskError::InvalidFile(
                    "ambiguous task scope: VectorTaskStore find requires canonical scope".into(),
                )
            })?;
            let mut memory_query = MemoryQuery::new(query.clone()).with_limit(25);
            memory_query.project = Some(resolved.project.clone());
            memory_query.user_id = Some(resolved.owner.clone());
            memory_query.scope = Some(resolved.scope);
            let hits = self.memory.find(memory_query).await?;
            let mut tasks = Vec::new();
            for hit in hits {
                if !hit_matches_resolved_scope(&hit.record, &resolved) {
                    continue;
                }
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
                    let Ok(Some(task_scope)) =
                        self.resolve_task_scope(&task, normalize_task_ref(&task.id).as_ref())
                    else {
                        continue;
                    };
                    if task_scope.project != resolved.project
                        || task_scope.owner != resolved.owner
                        || task_scope.collection != resolved.collection
                    {
                        continue;
                    }
                    if !tasks.iter().any(|existing: &Task| existing.id == task.id) {
                        tasks.push(task);
                    }
                }
            }
            if tasks.is_empty() {
                let fallback = self.source.find(&query).await?;
                return Ok(fallback
                    .into_iter()
                    .filter(|task| {
                        self.resolve_task_scope(task, normalize_task_ref(&task.id).as_ref())
                            .ok()
                            .flatten()
                            .is_some_and(|ts| {
                                ts.project == resolved.project
                                    && ts.owner == resolved.owner
                                    && ts.collection == resolved.collection
                            })
                    })
                    .collect());
            }
            Ok(tasks)
        }
        .boxed()
    }
}
