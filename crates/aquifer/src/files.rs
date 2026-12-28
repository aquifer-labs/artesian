// SPDX-License-Identifier: Apache-2.0

use std::{
    cmp::Reverse,
    collections::{BTreeMap, HashMap, HashSet},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::SystemTime,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FileStamp {
    modified: Option<SystemTime>,
    len: u64,
    #[cfg(unix)]
    ino: u64,
    #[cfg(unix)]
    ctime: i64,
    #[cfg(unix)]
    ctime_nsec: i64,
}

impl FileStamp {
    fn from_metadata(meta: &std::fs::Metadata) -> Self {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;
        Self {
            modified: meta.modified().ok(),
            len: meta.len(),
            #[cfg(unix)]
            ino: meta.ino(),
            #[cfg(unix)]
            ctime: meta.ctime(),
            #[cfg(unix)]
            ctime_nsec: meta.ctime_nsec(),
        }
    }
}

#[derive(Debug, Clone)]
struct CachedEntry {
    stamp: FileStamp,
    record: MemoryRecord,
}

#[derive(Debug, Default)]
struct FileCache {
    root: Option<PathBuf>,
    has_memory_dir: bool,
    entries: HashMap<PathBuf, CachedEntry>,
    by_node_id: HashMap<String, Vec<PathBuf>>,
    by_id: HashMap<String, PathBuf>,
    sorted_paths: Vec<PathBuf>,
}

impl FileCache {
    fn clear(&mut self) {
        self.root = None;
        self.has_memory_dir = false;
        self.entries.clear();
        self.by_node_id.clear();
        self.by_id.clear();
        self.sorted_paths.clear();
    }

    fn rebuild_indexes(&mut self) {
        self.by_node_id.clear();
        self.by_id.clear();
        self.sorted_paths.clear();
        self.sorted_paths.reserve(self.entries.len());
        for path in self.entries.keys() {
            self.sorted_paths.push(path.clone());
        }
        let entries = &self.entries;
        self.sorted_paths
            .sort_by_key(|path| Reverse(entries[path].record.created_at));
        for path in &self.sorted_paths {
            let record = &self.entries[path].record;
            self.by_id
                .entry(record.id.as_str().to_owned())
                .or_insert_with(|| path.clone());
            self.by_node_id
                .entry(record.node_id.clone())
                .or_default()
                .push(path.clone());
        }
    }

    fn refresh(&mut self, collection_root: &Path) -> MemoryResult<()> {
        let memory_dir = collection_root.join("memory");
        let has_memory_dir = std::fs::symlink_metadata(&memory_dir).is_ok();
        let root_exists = std::fs::symlink_metadata(collection_root).is_ok();
        if !has_memory_dir && !root_exists {
            self.clear();
            return Ok(());
        }
        if has_memory_dir {
            verify_not_symlink(&memory_dir)?;
        } else {
            verify_not_symlink(collection_root)?;
        }
        let root_changed =
            self.root.as_deref() != Some(collection_root) || self.has_memory_dir != has_memory_dir;
        let mut seen = HashSet::with_capacity(if root_changed { 0 } else { self.entries.len() });
        let mut staged: Vec<(PathBuf, CachedEntry)> = Vec::new();
        // Stage all disk reads before mutating cache entries/indexes so a scan error
        // (e.g. a malformed file) leaves the previous cache snapshot completely intact.
        let mut visit = |path: PathBuf,
                         meta: std::fs::Metadata,
                         skip_non_memory_prose: bool|
         -> MemoryResult<()> {
            let stamp = FileStamp::from_metadata(&meta);
            if !root_changed
                && let Some(existing) = self.entries.get(&path)
                && existing.stamp == stamp
            {
                seen.insert(path);
                return Ok(());
            }
            let text = match std::fs::read_to_string(&path) {
                Ok(text) => text,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
                Err(error) => return Err(error.into()),
            };
            if skip_non_memory_prose && !has_record_front_matter(&text) {
                return Ok(());
            }
            let record = parse_record(&text)?;
            staged.push((path.clone(), CachedEntry { stamp, record }));
            seen.insert(path);
            Ok(())
        };
        if has_memory_dir {
            // B-02: Scan BOTH memory/ (recursively) and direct top-level *.md files in
            // collection_root (non-recursively, skipping memory/) so creating memory/ for a
            // supersede tombstone can never hide remaining active legacy root-level checkpoints.
            // Skip non-memory prose files at collection_root (e.g. master-role.md written by
            // `artesian init`) that lack record front matter, while still failing loudly on
            // malformed front matter or malformed files inside memory/.
            visit_md_metadata(&memory_dir, &mut |path, meta| visit(path, meta, false))?;
            if root_exists {
                visit_direct_md_metadata(collection_root, &mut |path, meta| {
                    visit(path, meta, true)
                })?;
            }
        } else {
            visit_md_metadata(collection_root, &mut |path, meta| visit(path, meta, false))?;
        }
        let mut dirty = false;
        if root_changed {
            self.entries.clear();
            self.root = Some(collection_root.to_path_buf());
            self.has_memory_dir = has_memory_dir;
            dirty = true;
        }
        if !staged.is_empty() {
            for (path, entry) in staged {
                self.entries.insert(path, entry);
            }
            dirty = true;
        }
        if seen.len() != self.entries.len() {
            self.entries.retain(|path, _| seen.contains(path));
            dirty = true;
        }
        if dirty {
            self.rebuild_indexes();
        }
        Ok(())
    }

    fn select_node_entry(&self, node_id: &str) -> Option<(PathBuf, MemoryRecord)> {
        let mut found: Option<(&PathBuf, &MemoryRecord)> = None;
        let id_path = self.by_id.get(node_id);
        let candidates = id_path.into_iter().chain(
            self.by_node_id
                .get(node_id)
                .into_iter()
                .flatten()
                .filter(|path| Some(*path) != id_path),
        );
        for path in candidates {
            let Some(entry) = self.entries.get(path) else {
                continue;
            };
            let record = &entry.record;
            if is_staged(record) || !matches_node_filter(record, Some(node_id), &[]) {
                continue;
            }
            let rank = (
                record.id.as_str() == node_id,
                record.state == MemoryState::Active,
                record.created_at,
                record.id.as_str(),
            );
            if found.is_none_or(|(_, current)| {
                let current_rank = (
                    current.id.as_str() == node_id,
                    current.state == MemoryState::Active,
                    current.created_at,
                    current.id.as_str(),
                );
                rank > current_rank
            }) {
                found = Some((path, record));
            }
        }
        found.map(|(path, record)| (path.clone(), record.clone()))
    }

    fn lookup_revision_path(&self, node_id: &str) -> Option<(PathBuf, MemoryRecord)> {
        self.select_node_entry(node_id).filter(|(_, record)| {
            let managed = record.metadata.contains_key(GROUP);
            !(managed && record.state != MemoryState::Active)
        })
    }

    fn lookup_node(&self, node_id: &str) -> Option<MemoryRecord> {
        self.select_node_entry(node_id).map(|(_, record)| record)
    }
}

#[derive(Debug, Clone)]
pub struct FilesBackend {
    root: PathBuf,
    /// When `true` (the default), every `find` call bumps `access_count` and sets
    /// `last_access` on returned records (best-effort, non-blocking writeback).
    track_access: bool,
    /// Configuration for recency-aware soft-decay re-ranking at retrieval time.
    /// Records without `last_access` are unaffected (strength = 1.0).
    decay_config: DecayConfig,
    /// Metadata-validated (`mtime` + `len` + `ino`/`ctime`) in-memory record cache & ID index.
    cache: Arc<Mutex<FileCache>>,
    /// Optional override for the eviction audit log path (used by tests to stay isolated).
    eviction_log_path: Option<PathBuf>,
}

impl FilesBackend {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            track_access: true,
            decay_config: DecayConfig::default(),
            cache: Arc::new(Mutex::new(FileCache::default())),
            eviction_log_path: None,
        }
    }

    /// Override the eviction audit log path used by `forget` operations on this backend.
    pub fn with_eviction_log_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.eviction_log_path = Some(path.into());
        self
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

    /// Return the disposable SQLite FTS5 sidecar index co-located under this backend's root.
    #[cfg(any(feature = "sqlite-vec", feature = "files-index"))]
    pub fn sidecar_index(&self) -> crate::files_index::FilesSidecarIndex {
        crate::files_index::FilesSidecarIndex::for_root(&self.root)
    }

    /// Incrementally sync Markdown records into `files_index.sqlite3` under `artesian_pal::PlatformLock`.
    #[cfg(any(feature = "sqlite-vec", feature = "files-index"))]
    pub async fn sync_sidecar_index(&self) -> MemoryResult<crate::files_index::SidecarSyncStats> {
        let records = self.load_records_async().await?;
        let sidecar = self.sidecar_index();
        let mut owned = Vec::with_capacity(records.len());
        for rec in &records {
            let synth_path = self.root.join("records").join(format!("{}.md", rec.id));
            let stamp = crate::files_index::SidecarStamp {
                mtime_nanos: rec.created_at.timestamp_nanos_opt().unwrap_or(0),
                len: rec.content.len() as u64,
                ino: 0,
                sha256: format!(
                    "{:x}",
                    <sha2::Sha256 as sha2::Digest>::digest(rec.content.as_bytes())
                ),
            };
            owned.push((synth_path, stamp, rec));
        }
        sidecar.sync_entries(&owned)
    }

    /// Fast `<10 ms` BM25 search via the rebuildable `files_index.sqlite3` FTS5 sidecar.
    #[cfg(any(feature = "sqlite-vec", feature = "files-index"))]
    pub fn search_sidecar_bm25(
        &self,
        query: &str,
        project: Option<&str>,
        limit: usize,
    ) -> MemoryResult<Vec<crate::files_index::SidecarSearchHit>> {
        self.sidecar_index().search_bm25(query, project, limit)
    }

    fn memory_dir(&self) -> PathBuf {
        self.root.join("memory")
    }

    fn record_path(&self, date_tag: &str, id: &MemoryId) -> MemoryResult<PathBuf> {
        validate_single_filename_component(date_tag, "date directory")?;
        validate_single_filename_component(id.as_str(), "record id")?;
        Ok(self.memory_dir().join(date_tag).join(format!("{id}.md")))
    }

    fn read_root(&self) -> Option<PathBuf> {
        let memory_dir = self.memory_dir();
        if std::fs::symlink_metadata(&memory_dir).is_ok() {
            Some(memory_dir)
        } else if std::fs::symlink_metadata(&self.root).is_ok() {
            Some(self.root.clone())
        } else {
            None
        }
    }

    fn with_cache<R>(&self, f: impl FnOnce(&FileCache) -> MemoryResult<R>) -> MemoryResult<R> {
        let mut cache = self
            .cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        cache.refresh(&self.root)?;
        f(&cache)
    }

    async fn with_cache_blocking<R: Send + 'static>(
        &self,
        f: impl FnOnce(&FileCache) -> MemoryResult<R> + Send + 'static,
    ) -> MemoryResult<R> {
        let root = self.root.clone();
        let cache = Arc::clone(&self.cache);
        tokio::task::spawn_blocking(move || {
            let mut cache = cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            cache.refresh(&root)?;
            f(&cache)
        })
        .await
        .map_err(|error| MemoryError::Backend(error.to_string()))?
    }

    async fn load_records_async(&self) -> MemoryResult<Vec<MemoryRecord>> {
        self.with_cache_blocking(|cache| {
            Ok(cache
                .sorted_paths
                .iter()
                .map(|path| cache.entries[path].record.clone())
                .collect())
        })
        .await
    }

    fn load_records(&self) -> MemoryResult<Vec<MemoryRecord>> {
        self.with_cache(|cache| {
            Ok(cache
                .sorted_paths
                .iter()
                .map(|path| cache.entries[path].record.clone())
                .collect())
        })
    }

    #[allow(dead_code)]
    fn visit_records(
        &self,
        visit: &mut impl FnMut(MemoryRecord) -> MemoryResult<()>,
    ) -> MemoryResult<()> {
        for record in self.load_records()? {
            visit(record)?;
        }
        Ok(())
    }

    async fn resolve_exact_record_path_async(
        &self,
        target: &MemoryRecord,
    ) -> MemoryResult<Option<PathBuf>> {
        if self.read_root().is_none() {
            return Ok(None);
        }
        let expected_id = target.id.clone();
        let expected_node_id = target.node_id.clone();
        let expected_project = target.project.clone();
        let expected_user_id = target.user_id.clone();
        self.with_cache_blocking(move |cache| {
            let matches: Vec<PathBuf> = cache
                .sorted_paths
                .iter()
                .filter(|path| {
                    let existing = &cache.entries[*path].record;
                    existing.id == expected_id
                        && existing.node_id == expected_node_id
                        && existing.project == expected_project
                        && existing.user_id == expected_user_id
                })
                .cloned()
                .collect();
            match matches.as_slice() {
                [] => Ok(None),
                [path] => Ok(Some(path.clone())),
                _ => Err(MemoryError::InvalidFile(format!(
                    "ambiguous record identity ({:?}, {:?}, {:?}, {:?}): {} distinct files matched",
                    expected_id.as_str(),
                    expected_node_id,
                    expected_project,
                    expected_user_id,
                    matches.len()
                ))),
            }
        })
        .await
    }

    async fn mark_derivations(&self, sources: &[MemoryRecord]) -> MemoryResult<()> {
        for record in crate::revision::affected_claims(&self.load_records_async().await?, sources) {
            if let Some(path) = self.resolve_exact_record_path_async(&record).await? {
                write_record_atomically(&path, render_record(&record)?).await?;
            }
        }
        Ok(())
    }

    async fn ensure_reserved_files(&self) -> MemoryResult<()> {
        let memory_dir = self.memory_dir();
        verify_no_symlink_components(&self.root, &memory_dir)?;
        fs::create_dir_all(&memory_dir).await?;
        let index = memory_dir.join("index.md");
        verify_no_symlink_components(&self.root, &index)?;
        if !index.exists() {
            fs::write(
                &index,
                "---\ntype: index\ntitle: Artesian Memory Index\n---\n\n# Artesian Memory Index\n",
            )
            .await?;
        }
        let log = memory_dir.join("log.md");
        verify_no_symlink_components(&self.root, &log)?;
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
        let log_path = self.memory_dir().join("log.md");
        verify_no_symlink_components(&self.root, &log_path)?;
        let mut log = fs::OpenOptions::new()
            .append(true)
            .create(true)
            .open(&log_path)
            .await?;
        log.write_all(
            format!(
                "\n- {} stored memory `{}` node `{}`\n",
                record.created_at.to_rfc3339(),
                escape_log_field(record.id.as_str()),
                escape_log_field(&record.node_id)
            )
            .as_bytes(),
        )
        .await?;
        log.flush().await?;
        Ok(())
    }

    async fn load_record_with_path_async(
        &self,
        node_id: &str,
    ) -> MemoryResult<Option<(PathBuf, MemoryRecord)>> {
        if self.read_root().is_none() {
            return Ok(None);
        }
        let node_id = node_id.to_owned();
        self.with_cache_blocking(move |cache| Ok(cache.lookup_revision_path(&node_id)))
            .await
    }

    #[allow(dead_code)]
    fn load_record_with_path(
        &self,
        node_id: &str,
    ) -> MemoryResult<Option<(PathBuf, MemoryRecord)>> {
        if self.read_root().is_none() {
            return Ok(None);
        }
        self.with_cache(|cache| Ok(cache.lookup_revision_path(node_id)))
    }

    async fn find_legacy_root_record(
        &self,
        node_id: &str,
        expected_id: Option<&MemoryId>,
    ) -> MemoryResult<Option<(PathBuf, MemoryRecord)>> {
        let root = self.root.clone();
        let node_id = node_id.to_owned();
        let expected_id = expected_id.cloned();
        tokio::task::spawn_blocking(move || {
            let mut found: Option<(PathBuf, MemoryRecord)> = None;
            visit_md_metadata(&root, &mut |path, _| {
                if found.is_some() {
                    return Ok(());
                }
                let text = match std::fs::read_to_string(&path) {
                    Ok(text) => text,
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
                    Err(error) => return Err(error.into()),
                };
                let record = parse_record(&text)?;
                if is_staged(&record) {
                    return Ok(());
                }
                let managed = record.metadata.contains_key(GROUP);
                if managed && record.state != MemoryState::Active {
                    return Ok(());
                }
                let matches = match expected_id.as_ref() {
                    Some(id) => record.id == *id,
                    None => record.id.as_str() == node_id || record.node_id == node_id,
                };
                if matches {
                    found = Some((path, record));
                }
                Ok(())
            })?;
            Ok(found)
        })
        .await
        .map_err(|error| MemoryError::Backend(error.to_string()))?
    }

    async fn retract_under_lock(
        &self,
        node_id: &str,
        expected: Option<(&MemoryId, Option<&str>, Option<&str>)>,
        reason: Option<String>,
        superseded_by: Option<String>,
    ) -> MemoryResult<Option<RetractReport>> {
        let Some(lock_root) = self.read_root() else {
            return Ok(None);
        };
        let guard = memory_write_lock(&lock_root).await?;
        let mut found = match expected {
            Some((expected_id, _, _)) => {
                let expected_id = expected_id.clone();
                self.with_cache_blocking(move |cache| {
                    let Some(path) = cache.by_id.get(expected_id.as_str()) else {
                        return Ok(None);
                    };
                    let Some(entry) = cache.entries.get(path) else {
                        return Ok(None);
                    };
                    if is_staged(&entry.record) {
                        return Ok(None);
                    }
                    let managed = entry.record.metadata.contains_key(GROUP);
                    if managed && entry.record.state != MemoryState::Active {
                        return Ok(None);
                    }
                    Ok(Some((path.clone(), entry.record.clone())))
                })
                .await?
            }
            None => self.load_record_with_path_async(node_id).await?,
        };
        if found.is_none() && lock_root != self.root && self.root.exists() {
            found = self
                .find_legacy_root_record(node_id, expected.map(|(id, _, _)| id))
                .await?;
        }
        let Some((path, mut record)) = found else {
            return Ok(None);
        };
        verify_no_symlink_components(&self.root, &path)?;
        if let Some((expected_id, expected_project, expected_user_id)) = expected
            && (record.id != *expected_id
                || record.project.as_deref() != expected_project
                || record.user_id.as_deref() != expected_user_id)
        {
            return Err(MemoryError::InvalidFile(format!(
                "refusing to retract {:?}: ownership or record identity changed before mutation",
                record.node_id
            )));
        }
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
        mut score: impl FnMut(MemoryRecord) -> Option<SearchHit> + Send + 'static,
    ) -> BoxFuture<'_, MemoryResult<Vec<SearchHit>>> {
        async move {
            let now = Utc::now();
            let include_sessions = crate::query_requests_session_records(&query);
            let sort_by = query.sort_by;
            let limit = query.limit;
            let session_id = query.session_id.clone();
            let decay_config = self.decay_config.clone();

            let track_access = self.track_access && query.track_access.unwrap_or(true);
            let with_annotations = query.with_annotations;
            let (all_records, access_paths) = self
                .with_cache_blocking(move |cache| {
                    let records = cache
                        .sorted_paths
                        .iter()
                        .map(|path| cache.entries[path].record.clone())
                        .collect::<Vec<_>>();
                    let paths = track_access.then(|| cache.by_id.clone());
                    Ok((records, paths))
                })
                .await?;
            let mut hits = all_records
                .iter()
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
                .filter_map(|record| score(record.clone()))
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
            if !with_annotations {
                for hit in &mut hits {
                    crate::v2_ext::strip_annotations_from_metadata(&mut hit.record.metadata);
                    crate::okf::codec::sanitize_source_for_recall(&mut hit.record.metadata);
                }
            }
            annotate_session_distances(&mut hits, &all_records, session_id.as_deref());

            // Access tracking: bump access_count / last_access on returned records.
            // Batched under a single write lock using already-resolved record paths.
            if let Some(path_map) = access_paths
                && !hits.is_empty()
            {
                let now = Utc::now();
                let memory_dir = self.memory_dir();
                let targets: Vec<(MemoryId, Option<PathBuf>)> = hits
                    .iter()
                    .map(|hit| {
                        let known_path = path_map.get(hit.record.id.as_str()).cloned();
                        (hit.record.id.clone(), known_path)
                    })
                    .collect();
                // Fire-and-forget on the Tokio executor; errors are silently dropped.
                tokio::spawn(async move {
                    let _ = track_records_access(&memory_dir, targets, now).await;
                });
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
        let with_annotations = query.with_annotations;
        self.find_scored(query, move |record| {
            score_record(record, &terms, keep_zero, with_annotations)
        })
    }

    fn scan_scoped_records(
        &self,
        mut query: MemoryQuery,
        _page_size: usize,
    ) -> BoxFuture<'_, MemoryResult<Vec<MemoryRecord>>> {
        query.track_access = Some(false);
        async move {
            let include_sessions = crate::query_requests_session_records(&query);
            let all_records = self.load_records_async().await?;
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
                let text = fs::read_to_string(&path).await?;
                let existing = parse_record(&text)?;
                if existing.id == id {
                    return Ok(existing);
                }
                return Err(MemoryError::InvalidFile(format!(
                    "refusing to return or overwrite conflicting record {} at {} while storing {}",
                    existing.id,
                    path.display(),
                    id
                )));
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
            let path = self.record_path(&date_tag, &record.id)?;
            verify_no_symlink_components(&self.root, &path)?;
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).await?;
            }
            verify_no_symlink_components(&self.root, &path)?;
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
            for record in self.load_records_async().await? {
                if node.matches(&record) {
                    rows.push(record);
                }
            }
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
            // M-13: Validate generation ID lexically as a single normal filename component BEFORE
            // creating any directories or touching the filesystem.
            validate_single_filename_component(generation.as_str(), "staging generation id")?;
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
            let path = self.record_path(&date, &record.id)?;
            verify_no_symlink_components(&self.root, &path)?;
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).await?;
            }
            verify_no_symlink_components(&self.root, &path)?;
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
                verify_no_symlink_components(&self.root, &path)?;
                let mut record = parse_record(&fs::read_to_string(&path).await?)?;
                if id != record.id || !node.matches(&record) {
                    return Err(MemoryError::InvalidFile(
                        "revision points outside its qualified node".into(),
                    ));
                }
                if change.apply(&mut record) {
                    verify_no_symlink_components(&self.root, &path)?;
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
            self.with_cache_blocking(move |cache| Ok(cache.lookup_node(&node_id)))
                .await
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
            for record in self.load_records_async().await? {
                if matches_checkpoint_record(&record, &query) {
                    visit(record)?;
                }
            }
            Ok(())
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
            let Some((path, mut record)) = self.load_record_with_path_async(&node_id).await? else {
                return Ok(None);
            };
            record.useful_count = record.useful_count.saturating_add(1);
            write_record_atomically(&path, render_record(&record)?).await?;
            Ok(Some(record))
        }
        .boxed()
    }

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
            let Some(lock_root) = self.read_root() else {
                return Ok(None);
            };
            let _guard = memory_write_lock(&lock_root).await?;
            let id_key = expected_id.clone();
            let found = self
                .with_cache_blocking(move |cache| {
                    let Some(path) = cache.by_id.get(id_key.as_str()) else {
                        return Ok(None);
                    };
                    let Some(entry) = cache.entries.get(path) else {
                        return Ok(None);
                    };
                    if is_staged(&entry.record) {
                        return Ok(None);
                    }
                    Ok(Some((path.clone(), entry.record.clone())))
                })
                .await?;
            let Some((path, mut record)) = found else {
                return Ok(None);
            };
            if record.id != expected_id
                || record.project.as_deref() != expected_project.as_deref()
                || record.user_id.as_deref() != expected_user_id.as_deref()
            {
                return Err(MemoryError::InvalidFile(format!(
                    "refusing to mark_used {:?}: ownership or record identity changed before mutation",
                    record.node_id
                )));
            }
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
            self.retract_under_lock(&node_id, None, reason, superseded_by)
                .await
        }
        .boxed()
    }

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
        let reason = reason
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(str::to_string);
        let superseded_by = superseded_by
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(str::to_string);
        async move {
            self.retract_under_lock(
                expected_id.as_str(),
                Some((
                    &expected_id,
                    expected_project.as_deref(),
                    expected_user_id.as_deref(),
                )),
                reason,
                superseded_by,
            )
            .await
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
            let Some((path, record)) = self.load_record_with_path_async(&node_id).await? else {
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
            let artifact_dir = if path.starts_with(self.memory_dir()) {
                self.memory_dir()
            } else {
                self.root.clone()
            };
            let mut scrubbed = 0usize;
            for name in ["index.md", "log.md"] {
                let derived = artifact_dir.join(name);
                if derived.is_file() {
                    let text = std::fs::read_to_string(&derived)?;
                    let filtered: Vec<&str> = text
                        .lines()
                        .filter(|line| {
                            !line_references_exact_record(
                                line,
                                &record_id,
                                &node_id,
                                record.project.as_deref(),
                                record.user_id.as_deref(),
                            )
                        })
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
            let canonical_root = std::fs::canonicalize(&self.root)?;
            let sym_meta = std::fs::symlink_metadata(&path)?;
            if sym_meta.file_type().is_symlink() {
                return Err(MemoryError::InvalidFile(format!(
                    "refusing to forget symlinked record at {}",
                    path.display()
                )));
            }
            let canonical_path = std::fs::canonicalize(&path)?;
            if !canonical_path.starts_with(&canonical_root) {
                return Err(MemoryError::InvalidFile(format!(
                    "refusing to forget record outside collection root: {}",
                    path.display()
                )));
            }
            let on_disk = parse_record(&std::fs::read_to_string(&canonical_path)?)?;
            if on_disk.id != record.id {
                return Err(MemoryError::InvalidFile(format!(
                    "refusing to forget {node_id:?}: file at {} now holds record {}",
                    path.display(),
                    on_disk.id
                )));
            }
            std::fs::remove_file(&canonical_path)?;
            sync_parent_dir_blocking(&canonical_path)?;
            let entry = crate::eviction::EvictionLogEntry::delete_now(
                record_id,
                node_id.clone(),
                if reason.is_empty() {
                    "explicit forget".to_string()
                } else {
                    reason
                },
            );
            crate::eviction::append_eviction_log_for(self.eviction_log_path.as_deref(), &[entry])?;
            Ok(crate::ForgetReport {
                node_id,
                deleted_points: 1,
                scrubbed_artifacts: scrubbed,
                audit_recorded: true,
            })
        }
        .boxed()
    }

    fn forget_expected(
        &self,
        expected_id: &MemoryId,
        expected_project: Option<&str>,
        expected_user_id: Option<&str>,
        reason: &str,
    ) -> BoxFuture<'_, MemoryResult<crate::ForgetReport>> {
        let expected_id = expected_id.clone();
        let expected_project = expected_project.map(str::to_string);
        let expected_user_id = expected_user_id.map(str::to_string);
        let reason = reason.trim().to_string();
        async move {
            if expected_id.as_str().trim().is_empty() {
                return Err(MemoryError::InvalidFile(
                    "forget_expected requires a non-empty expected_id".into(),
                ));
            }
            if expected_id.as_str().starts_with("__artesian") {
                return Err(MemoryError::InvalidFile(format!(
                    "refusing to forget reserved internal node {:?}",
                    expected_id.as_str()
                )));
            }
            let Some(lock_root) = self.read_root() else {
                return Ok(crate::ForgetReport {
                    node_id: expected_id.to_string(),
                    deleted_points: 0,
                    scrubbed_artifacts: 0,
                    audit_recorded: false,
                });
            };
            let _guard = memory_write_lock(&lock_root).await?;
            let id_key = expected_id.clone();
            let found = self
                .with_cache_blocking(move |cache| {
                    let Some(path) = cache.by_id.get(id_key.as_str()) else {
                        return Ok(None);
                    };
                    let Some(entry) = cache.entries.get(path) else {
                        return Ok(None);
                    };
                    if is_staged(&entry.record) {
                        return Ok(None);
                    }
                    Ok(Some((path.clone(), entry.record.clone())))
                })
                .await?;
            let Some((path, record)) = found else {
                return Ok(crate::ForgetReport {
                    node_id: expected_id.to_string(),
                    deleted_points: 0,
                    scrubbed_artifacts: 0,
                    audit_recorded: false,
                });
            };
            if record.id != expected_id
                || record.project.as_deref() != expected_project.as_deref()
                || record.user_id.as_deref() != expected_user_id.as_deref()
            {
                return Err(MemoryError::InvalidFile(format!(
                    "refusing to forget {:?}: ownership or record identity changed before mutation",
                    record.node_id
                )));
            }
            if record.metadata.contains_key(crate::revision::GROUP) {
                return Err(MemoryError::InvalidFile(
                    "forget is not supported for revision-managed nodes yet because the revision journal retains historical bodies; use memory.retract instead".into(),
                ));
            }
            let node_id = record.node_id.clone();
            let record_id = record.id.to_string();
            let artifact_dir = if path.starts_with(self.memory_dir()) {
                self.memory_dir()
            } else {
                self.root.clone()
            };
            let mut scrubbed = 0usize;
            for name in ["index.md", "log.md"] {
                let derived = artifact_dir.join(name);
                if derived.is_file() {
                    verify_no_symlink_components(&self.root, &derived)?;
                    let text = std::fs::read_to_string(&derived)?;
                    let filtered: Vec<&str> = text
                        .lines()
                        .filter(|line| {
                            !line_references_exact_record(
                                line,
                                &record_id,
                                &node_id,
                                record.project.as_deref(),
                                record.user_id.as_deref(),
                            )
                        })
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
            verify_no_symlink_components(&self.root, &path)?;
            let canonical_root = std::fs::canonicalize(&self.root)?;
            let canonical_path = std::fs::canonicalize(&path)?;
            if !canonical_path.starts_with(&canonical_root) {
                return Err(MemoryError::InvalidFile(format!(
                    "refusing to forget record outside collection root: {}",
                    path.display()
                )));
            }
            let on_disk = parse_record(&std::fs::read_to_string(&canonical_path)?)?;
            if on_disk.id != record.id
                || on_disk.project.as_deref() != expected_project.as_deref()
                || on_disk.user_id.as_deref() != expected_user_id.as_deref()
            {
                return Err(MemoryError::InvalidFile(format!(
                    "refusing to forget {node_id:?}: file at {} now holds record {}",
                    path.display(),
                    on_disk.id
                )));
            }
            std::fs::remove_file(&canonical_path)?;
            sync_parent_dir_blocking(&canonical_path)?;
            let entry = crate::eviction::EvictionLogEntry::delete_now(
                record_id,
                node_id.clone(),
                if reason.is_empty() {
                    "explicit forget".to_string()
                } else {
                    reason
                },
            );
            crate::eviction::append_eviction_log_for(self.eviction_log_path.as_deref(), &[entry])?;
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
                        .filter(|line| {
                            !line_references_exact_record(
                                line,
                                record_id.as_str(),
                                target_node,
                                target.project.as_deref(),
                                target.user_id.as_deref(),
                            )
                        })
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
            let canonical_root = std::fs::canonicalize(&self.root)?;
            let sym_meta = std::fs::symlink_metadata(&target_path)?;
            if sym_meta.file_type().is_symlink() {
                return Err(MemoryError::InvalidFile(format!(
                    "refusing exact archived delete for {record_id:?}: target is a symlink"
                )));
            }
            let canonical_target = std::fs::canonicalize(&target_path)?;
            if !canonical_target.starts_with(&canonical_root) {
                return Err(MemoryError::InvalidFile(format!(
                    "refusing exact archived delete for {record_id:?}: target escapes collection root"
                )));
            }
            let on_disk = parse_record(&std::fs::read_to_string(&canonical_target)?)?;
            if on_disk.id != record_id || on_disk.state != MemoryState::Archived {
                return Err(MemoryError::InvalidFile(format!(
                    "refusing exact archived delete for {record_id:?}: target changed before unlink"
                )));
            }
            std::fs::remove_file(&canonical_target)?;
            sync_parent_dir_blocking(&canonical_target)?;
            let entry = crate::eviction::EvictionLogEntry::delete_now(
                target.id.to_string(),
                target.node_id,
                "exact archived eviction".to_string(),
            );
            crate::eviction::append_eviction_log_for(self.eviction_log_path.as_deref(), &[entry])?;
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
            let records = self.load_records_async().await?;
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
            let eligible: Vec<MemoryRecord> = self
                .load_records()?
                .into_iter()
                .filter(|candidate| {
                    let session_ok = include_sessions || !crate::is_session_record(candidate);
                    !is_staged(candidate)
                        && query.record_matches_history(candidate)
                        && session_ok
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
            let records = self.load_records_async().await?;
            let node_ids = by_entity_node_ids(&records, &entity);
            Ok(records_by_node_ids(&records, node_ids))
        }
        .boxed()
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
        let from_id = from_id.clone();
        let from_project = from_project.map(str::to_string);
        let from_user_id = from_user_id.map(str::to_string);
        let predicate = predicate.trim().to_string();
        let to_id = to_id.clone();
        let to_project = to_project.map(str::to_string);
        let to_user_id = to_user_id.map(str::to_string);
        async move {
            if from_id.as_str().trim().is_empty()
                || predicate.is_empty()
                || to_id.as_str().trim().is_empty()
            {
                return Err(MemoryError::InvalidFile(
                    "link_expected requires non-empty from_id, predicate, and to_id".into(),
                ));
            }
            let Some(lock_root) = self.read_root() else {
                return Err(MemoryError::InvalidFile(format!(
                    "source node {from_id:?} not found"
                )));
            };
            let _guard = memory_write_lock(&lock_root).await?;
            let src_key = from_id.clone();
            let dst_key = to_id.clone();
            let (src_found, dst_found) = self
                .with_cache_blocking(move |cache| {
                    let lookup = |id: &MemoryId| {
                        let path = cache.by_id.get(id.as_str())?;
                        let entry = cache.entries.get(path)?;
                        if is_staged(&entry.record) {
                            return None;
                        }
                        Some((path.clone(), entry.record.clone()))
                    };
                    Ok((lookup(&src_key), lookup(&dst_key)))
                })
                .await?;
            let Some((path, mut record)) = src_found else {
                return Err(MemoryError::InvalidFile(format!(
                    "source node {from_id:?} not found"
                )));
            };
            if record.id != from_id
                || record.project.as_deref() != from_project.as_deref()
                || record.user_id.as_deref() != from_user_id.as_deref()
            {
                return Err(MemoryError::InvalidFile(format!(
                    "refusing to link {:?}: source ownership or record identity changed before mutation",
                    record.node_id
                )));
            }
            let Some((_, target)) = dst_found else {
                return Err(MemoryError::InvalidFile(format!(
                    "target node {to_id:?} not found"
                )));
            };
            if target.id != to_id
                || target.project.as_deref() != to_project.as_deref()
                || target.user_id.as_deref() != to_user_id.as_deref()
            {
                return Err(MemoryError::InvalidFile(format!(
                    "refusing to link {:?}: target ownership or record identity changed before mutation",
                    target.node_id
                )));
            }
            let entity_kind = record.metadata.get("entity_kind").map(String::as_str);
            let is_work_item_source = entity_kind.map(str::trim) == Some("work_item");
            let asserting_node_id = record.node_id.clone();
            let raw_relation = Relation::new(
                asserting_node_id.clone(),
                predicate.clone(),
                target.node_id.clone(),
                asserting_node_id.clone(),
            );
            crate::graph::validate_two_layer_relation(
                entity_kind,
                &asserting_node_id,
                &raw_relation,
            )?;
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
            let relation = crate::graph::build_validated_link_relation(
                &record.node_id,
                &record.node_id,
                entity_kind,
                is_work_item_source,
                &target.node_id,
                &predicate,
                &asserting_node_id,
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
            verify_no_symlink_components(&self.root, &path)?;
            write_record_atomically(&path, render_record(&record)?).await?;
            Ok(record)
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
            let Some((path, mut record)) = self.load_record_with_path_async(&from_node_id).await? else {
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

            let Some((_, target)) = self.load_record_with_path_async(&to_node_id).await? else {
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
            let relation = crate::graph::build_validated_link_relation(
                &record.node_id,
                &record.node_id,
                entity_kind,
                is_work_item_source,
                &target.node_id,
                &predicate,
                &asserting_node_id,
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
                self.load_records_async().await?,
                &query,
            ))
        }
        .boxed()
    }

    fn projects(&self) -> BoxFuture<'_, MemoryResult<Vec<String>>> {
        async move {
            let mut projects = self
                .load_records_async()
                .await?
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
fn escape_log_field(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '`' => out.push_str("\\`"),
            other => out.push(other),
        }
    }
    out
}

fn unquote_field_value(raw: &str) -> &str {
    if raw.len() >= 2
        && ((raw.starts_with('"') && raw.ends_with('"'))
            || (raw.starts_with('\'') && raw.ends_with('\'')))
    {
        &raw[1..raw.len() - 1]
    } else {
        raw
    }
}

fn extract_delimited_kv<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    for token in line
        .split(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | '|' | '(' | ')' | '[' | ']'))
    {
        if let Some(rest) = token.strip_prefix(key)
            && let Some(val) = rest.strip_prefix('=')
        {
            return Some(unquote_field_value(val));
        }
    }
    None
}

fn extract_stored_memory_id(line: &str) -> Option<&str> {
    let after = line.split_once("stored memory `")?.1;
    let end = after.find('`')?;
    Some(&after[..end])
}

fn line_references_exact_record(
    line: &str,
    record_id: &str,
    _node_id: &str,
    project: Option<&str>,
    user_id: Option<&str>,
) -> bool {
    if record_id.is_empty() {
        return false;
    }
    // M-01: Parse exact delimited identity fields rather than substring `contains()` so deleting
    // record `x` (project `p`, user `u`) can never strip `node_id=xyz project=prod user_id=user2`.
    let escaped_id = escape_log_field(record_id);
    if let Some(logged_id) = extract_stored_memory_id(line) {
        if logged_id != escaped_id && logged_id != record_id {
            return false;
        }
    } else if !line_references_exact_node(line, record_id) {
        return false;
    }
    if let Some(p) = project
        && let Some(line_project) = extract_delimited_kv(line, "project")
        && line_project != p
    {
        return false;
    }
    if let Some(u) = user_id
        && let Some(line_user) = extract_delimited_kv(line, "user_id")
        && line_user != u
    {
        return false;
    }
    true
}

fn line_references_exact_node(line: &str, node_id: &str) -> bool {
    if node_id.is_empty() {
        return false;
    }
    let trimmed = line.trim();
    if trimmed == node_id {
        return true;
    }
    if let Some(val) = extract_delimited_kv(line, "node_id")
        && val == node_id
    {
        return true;
    }
    let exact_wrapped = [
        format!("`{node_id}`"),
        format!("[[{node_id}]]"),
        format!("({node_id})"),
        format!("\"{node_id}\""),
    ];
    if exact_wrapped.iter().any(|pattern| line.contains(pattern)) {
        return true;
    }
    if let Some(after) = trimmed.strip_prefix("node_id:")
        && unquote_field_value(after.trim()) == node_id
    {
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
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    // The .tmp extension keeps collect_records from reading the file mid-write:
    // it only accepts .md, so a partial temp file is never a parse candidate.
    // Open with O_CREAT|O_EXCL so existing files and symlinks are never followed or truncated.
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("record");
    let mut created = None;
    for _ in 0..1024 {
        let candidate = parent.join(format!(
            ".{file_name}.{}.{}.tmp",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
            .await
        {
            Ok(file) => {
                created = Some((candidate, file));
                break;
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error.into()),
        }
    }
    let (temp, mut file) = created.ok_or_else(|| {
        MemoryError::Backend(format!(
            "failed to allocate unique temp file for {}",
            path.display()
        ))
    })?;
    if let Err(error) = async {
        file.write_all(text.as_bytes()).await?;
        file.flush().await?;
        file.sync_all().await
    }
    .await
    {
        drop(file);
        let _ = fs::remove_file(&temp).await;
        return Err(error.into());
    }
    drop(file);
    if let Err(error) = fs::rename(&temp, path).await {
        let _ = fs::remove_file(&temp).await;
        return Err(error.into());
    }
    let parent = path.to_path_buf();
    tokio::task::spawn_blocking(move || sync_parent_dir_blocking(&parent))
        .await
        .map_err(|error| MemoryError::Backend(error.to_string()))??;
    Ok(())
}

fn sync_parent_dir_blocking(path: &Path) -> MemoryResult<()> {
    #[cfg(unix)]
    {
        if let Some(parent) = path.parent() {
            let dir = std::fs::File::open(parent)?;
            dir.sync_all()?;
        }
    }
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

async fn memory_write_lock(root: &Path) -> MemoryResult<std::fs::File> {
    let root = root.to_path_buf();
    tokio::task::spawn_blocking(move || {
        // M20: Reject symlinked lock directories and lock files before creating or opening.
        verify_not_symlink(&root)?;
        std::fs::create_dir_all(&root)?;
        verify_not_symlink(&root)?;
        let lock_path = root.join(".artesian-write.lock");
        verify_not_symlink(&lock_path)?;
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)?;
        fs2::FileExt::lock_exclusive(&file)?;
        Ok(file)
    })
    .await
    .map_err(|error| MemoryError::Backend(error.to_string()))?
}

fn verify_not_symlink(path: &Path) -> MemoryResult<()> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => Err(MemoryError::InvalidFile(format!(
            "refusing symlinked path: {}",
            path.display()
        ))),
        Ok(_) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

async fn track_records_access(
    root: &Path,
    targets: Vec<(MemoryId, Option<PathBuf>)>,
    now: DateTime<Utc>,
) -> MemoryResult<()> {
    if !root.exists() {
        return Ok(());
    }
    let _guard = memory_write_lock(root).await?;
    let Ok(canonical_root) = std::fs::canonicalize(root) else {
        return Ok(());
    };
    for (id, known_path) in targets {
        let path = match known_path {
            Some(path) if path.exists() => path,
            _ => match find_existing_record_path(root, &id)? {
                Some(path) => path,
                None => continue,
            },
        };
        let Ok(canonical_path) = std::fs::canonicalize(&path) else {
            continue;
        };
        if !canonical_path.starts_with(&canonical_root) {
            continue;
        }
        let Ok(text) = fs::read_to_string(&canonical_path).await else {
            continue;
        };
        let Ok(mut record) = parse_record(&text) else {
            continue;
        };
        if record.id != id || record.state != MemoryState::Active || is_staged(&record) {
            continue;
        }
        record.access_count = record.access_count.saturating_add(1);
        record.last_access = Some(record.last_access.map_or(now, |previous| previous.max(now)));
        let _ = write_record_atomically(&canonical_path, render_record(&record)?).await;
    }
    Ok(())
}

fn verify_no_symlink_components(root: &Path, target: &Path) -> MemoryResult<()> {
    let rel = target.strip_prefix(root).map_err(|_| {
        MemoryError::InvalidFile(format!(
            "refusing path outside collection root: {}",
            target.display()
        ))
    })?;
    let mut cur = root.to_path_buf();
    for component in rel.components() {
        cur.push(component);
        match std::fs::symlink_metadata(&cur) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(MemoryError::InvalidFile(format!(
                    "refusing symlinked path component: {}",
                    cur.display()
                )));
            }
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => break,
            Err(error) => return Err(error.into()),
        }
    }
    if let Ok(canonical_root) = std::fs::canonicalize(root)
        && let Some(existing_ancestor) = cur.ancestors().find(|p| p.exists())
        && let Ok(canonical_ancestor) = std::fs::canonicalize(existing_ancestor)
        && !canonical_ancestor.starts_with(&canonical_root)
    {
        return Err(MemoryError::InvalidFile(format!(
            "refusing path escaping collection root: {}",
            target.display()
        )));
    }
    Ok(())
}

fn validate_single_filename_component(value: &str, label: &str) -> MemoryResult<()> {
    if value.is_empty()
        || value == "."
        || value == ".."
        || value.contains('/')
        || value.contains('\\')
        || value.contains('\0')
    {
        return Err(MemoryError::InvalidFile(format!(
            "invalid {label}: must be a single normal filename component"
        )));
    }
    let mut components = Path::new(value).components();
    match (components.next(), components.next()) {
        (Some(std::path::Component::Normal(_)), None) => Ok(()),
        _ => Err(MemoryError::InvalidFile(format!(
            "invalid {label}: must be a single normal filename component"
        ))),
    }
}

fn visit_direct_md_metadata(
    dir: &Path,
    visit: &mut impl FnMut(PathBuf, std::fs::Metadata) -> MemoryResult<()>,
) -> MemoryResult<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = match entry {
            Ok(entry) => entry,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error.into()),
        };
        let path = entry.path();
        if path.file_name().and_then(|n| n.to_str()) == Some("memory") {
            continue;
        }
        let meta = match std::fs::symlink_metadata(&path) {
            Ok(meta) => meta,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error.into()),
        };
        if meta.file_type().is_symlink() || meta.is_dir() {
            continue;
        }
        if meta.is_file()
            && path.extension().is_some_and(|extension| extension == "md")
            && !is_reserved_headwater_file(&path)
        {
            visit(path, meta)?;
        }
    }
    Ok(())
}

fn visit_md_metadata(
    dir: &Path,
    visit: &mut impl FnMut(PathBuf, std::fs::Metadata) -> MemoryResult<()>,
) -> MemoryResult<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = match entry {
            Ok(entry) => entry,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error.into()),
        };
        let path = entry.path();
        let meta = match std::fs::symlink_metadata(&path) {
            Ok(meta) => meta,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error.into()),
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            visit_md_metadata(&path, visit)?;
        } else if meta.is_file()
            && path.extension().is_some_and(|extension| extension == "md")
            && !is_reserved_headwater_file(&path)
        {
            visit(path, meta)?;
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

fn has_record_front_matter(text: &str) -> bool {
    text.starts_with("+++\n") || text.starts_with("---\n")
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
    if let Some(c) = header.confidence
        && !c.is_finite()
    {
        return Err(MemoryError::InvalidConfidence(c));
    }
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
    if let Some(c) = header.confidence
        && !c.is_finite()
    {
        return Err(MemoryError::InvalidConfidence(c));
    }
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
        let file_type = entry.file_type()?;
        if file_type.is_symlink() {
            continue;
        }
        let path = entry.path();
        if file_type.is_dir() {
            collect_paths(&path, paths)?;
        } else if file_type.is_file()
            && path.extension().is_some_and(|extension| extension == "md")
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
        && (query.all_projects || crate::scope::matches_project(record, query.effective_project()))
}

pub(crate) fn score_record(
    record: MemoryRecord,
    terms: &[String],
    keep_zero: bool,
    with_annotations: bool,
) -> Option<SearchHit> {
    if terms.is_empty() {
        return Some(SearchHit {
            record,
            score: 1.0,
            source: SearchSource::Keyword,
            telemetry: Default::default(),
        });
    }

    let metadata_text = record
        .metadata
        .iter()
        .filter_map(|(key, value)| {
            if key == crate::okf::codec::SOURCE {
                return None;
            }
            if key == crate::v2_ext::V2_EXT_METADATA_KEY {
                if !with_annotations {
                    return None;
                }
                return Some(value.clone());
            }
            Some(value.clone())
        })
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase();
    let haystack = format!(
        "{} {} {}",
        record.content.to_ascii_lowercase(),
        record.tags.join(" ").to_ascii_lowercase(),
        metadata_text,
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
        let backend = FilesBackend::new(dir.path())
            .with_track_access(false)
            .with_eviction_log_path(dir.path().join("eviction.jsonl"));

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

    #[tokio::test]
    async fn atomic_write_flushes_and_leaves_no_temp_files() {
        let dir = TempDir::new("files-atomic-flush");
        let path = dir.path().join("record.md");
        write_record_atomically(&path, "hello durable world".into())
            .await
            .unwrap();
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "hello durable world"
        );
        let leftovers: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftovers.is_empty());
    }

    #[tokio::test]
    async fn partial_cache_refresh_does_not_delete_replaced_record() {
        let dir = TempDir::new("files-transactional-cache");
        let backend = FilesBackend::new(dir.path())
            .with_track_access(false)
            .with_eviction_log_path(dir.path().join("eviction.jsonl"));

        let mut mem_a = StoreMemory::atom("record A content");
        mem_a.node_id = Some("node:a".into());
        mem_a.project = Some("proj".into());
        let rec_a = backend.store(mem_a).await.unwrap();

        let mut mem_b = StoreMemory::atom("record B content");
        mem_b.node_id = Some("node:b".into());
        mem_b.project = Some("proj".into());
        let rec_b = backend.store(mem_b).await.unwrap();

        // Populate cache with both A and B.
        assert_eq!(
            backend.get_node("node:a").await.unwrap().unwrap().id,
            rec_a.id
        );
        assert_eq!(
            backend.get_node("node:b").await.unwrap().unwrap().id,
            rec_b.id
        );

        // Locate A's file and overwrite it with B's serialized record, then add a malformed file.
        let path_a = find_existing_record_path(&backend.memory_dir(), &rec_a.id)
            .unwrap()
            .unwrap();
        let path_b = find_existing_record_path(&backend.memory_dir(), &rec_b.id)
            .unwrap()
            .unwrap();
        let b_text = std::fs::read_to_string(&path_b).unwrap();
        std::fs::remove_file(&path_b).unwrap();
        std::fs::write(&path_a, b_text).unwrap();
        let bad_path = backend.memory_dir().join("zzz-malformed.md");
        std::fs::write(&bad_path, "not valid frontmatter").unwrap();

        // Refresh must fail transactionally without mutating entries/indexes.
        assert!(backend.forget(rec_a.id.as_str(), "cleanup").await.is_err());

        // Remove malformed file; next lookup must see B at path_a and NOT A.
        std::fs::remove_file(&bad_path).unwrap();
        assert!(backend.get_node(rec_a.id.as_str()).await.unwrap().is_none());
        let report = backend.forget(rec_a.id.as_str(), "cleanup").await.unwrap();
        assert_eq!(report.deleted_points, 0);
        assert!(
            path_a.exists(),
            "record B must not be deleted when forgetting A"
        );
        assert_eq!(
            backend
                .get_node(rec_b.id.as_str())
                .await
                .unwrap()
                .unwrap()
                .id,
            rec_b.id
        );
    }

    #[tokio::test]
    async fn shared_node_id_uses_same_selection_for_lookup_and_retract() {
        let dir = TempDir::new("files-tenant-selection");
        let backend = FilesBackend::new(dir.path()).with_track_access(false);
        let t_old = Utc::now() - chrono::Duration::hours(2);
        let t_new = Utc::now() - chrono::Duration::hours(1);

        // Older managed Active record in project B.
        let mut mem_b = StoreMemory::atom("managed record in B");
        mem_b.node_id = Some("shared:node".into());
        mem_b.project = Some("proj-b".into());
        mem_b.created_at = Some(t_old);
        mem_b.metadata.insert(GROUP.into(), "gen-b".into());
        let rec_b = backend.store(mem_b).await.unwrap();

        // Newer unmanaged Active record in project A sharing the same node_id.
        let mut mem_a = StoreMemory::atom("unmanaged record in A");
        mem_a.node_id = Some("shared:node".into());
        mem_a.project = Some("proj-a".into());
        mem_a.created_at = Some(t_new);
        let rec_a = backend.store(mem_a).await.unwrap();

        let authorized = backend.get_node("shared:node").await.unwrap().unwrap();
        assert_eq!(authorized.id, rec_a.id);
        let report = backend
            .retract_with_details("shared:node", Some("obsolete"), None)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            report.retracted.id, authorized.id,
            "retract must mutate the exact record returned by get_node"
        );
        let still_active_b = backend.get_node(rec_b.id.as_str()).await.unwrap().unwrap();
        assert_eq!(still_active_b.state, MemoryState::Active);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn cache_tracks_symlink_target_and_access_tracking_checks_containment() {
        let dir = TempDir::new("files-symlink-cache");
        let outside = TempDir::new("files-symlink-outside");
        let backend = FilesBackend::new(dir.path()).with_track_access(false);
        std::fs::create_dir_all(backend.memory_dir()).unwrap();

        let rec_1 = MemoryRecord::new(
            MemoryId::new("outside-rec-1"),
            "node:sym",
            "target one",
            vec![],
            BTreeMap::new(),
            MemoryTier::L1Atom,
        );

        let outside_1 = outside.path().join("one.md");
        std::fs::write(&outside_1, render_record(&rec_1).unwrap()).unwrap();
        let mut rec_2 = rec_1.clone();
        rec_2.id = MemoryId::new("different-id");
        rec_2.content = "target two".into();
        let outside_2 = outside.path().join("two.md");
        std::fs::write(&outside_2, render_record(&rec_2).unwrap()).unwrap();

        let link_path = backend.memory_dir().join("linked.md");
        std::os::unix::fs::symlink(&outside_1, &link_path).unwrap();
        // M20: visit_md_metadata uses symlink_metadata and must skip symlinked records.
        assert!(backend.get_node(rec_1.id.as_str()).await.unwrap().is_none());

        // Retargeting the symlink must remain invisible to the cache.
        std::fs::remove_file(&link_path).unwrap();
        std::os::unix::fs::symlink(&outside_2, &link_path).unwrap();
        assert!(backend.get_node(rec_2.id.as_str()).await.unwrap().is_none());

        // track_records_access must refuse to rewrite targets outside memory_dir.
        let before = std::fs::read_to_string(&outside_2).unwrap();
        track_records_access(
            &backend.memory_dir(),
            vec![(rec_2.id.clone(), Some(link_path))],
            Utc::now(),
        )
        .await
        .unwrap();
        assert_eq!(std::fs::read_to_string(&outside_2).unwrap(), before);
    }

    #[test]
    fn score_record_skips_untrusted_annotations_by_default() {
        let mut metadata = BTreeMap::new();
        let mut ext = crate::v2_ext::V2Ext::default();
        ext.add_annotation("injected secret token", Some("attacker".into()))
            .unwrap();
        ext.apply_to_metadata(&mut metadata).unwrap();

        let record = MemoryRecord::new(
            MemoryId::new("ann-1"),
            "node:ann-1",
            "ordinary memory text",
            Vec::new(),
            metadata,
            MemoryTier::L1Atom,
        );
        let terms = query_terms("injected");
        assert!(score_record(record.clone(), &terms, false, false).is_none());
        assert!(score_record(record, &terms, false, true).is_some());
    }

    #[tokio::test]
    async fn visit_records_allows_reentrant_cache_access() {
        let dir = TempDir::new("files-visit-reentrant");
        let backend = FilesBackend::new(dir.path()).with_track_access(false);
        let stored = backend.store(StoreMemory::atom("hello")).await.unwrap();
        let mut seen = Vec::new();
        backend
            .visit_records(&mut |record| {
                let fetched = backend.load_records()?;
                assert!(fetched.iter().any(|r| r.id == record.id));
                seen.push(record.id);
                Ok(())
            })
            .unwrap();
        assert_eq!(seen, vec![stored.id]);
    }

    #[tokio::test]
    async fn retract_expected_refuses_owner_mismatch_and_ignores_sibling_node() {
        let dir = TempDir::new("files-retract-expected");
        let backend = FilesBackend::new(dir.path()).with_track_access(false);
        let mut mem_a = StoreMemory::atom("tenant A");
        mem_a.node_id = Some("shared:node".into());
        mem_a.project = Some("proj-a".into());
        let rec_a = backend.store(mem_a).await.unwrap();

        let mut mem_b = StoreMemory::atom("tenant B");
        mem_b.node_id = Some("shared:node".into());
        mem_b.project = Some("proj-b".into());
        let rec_b = backend.store(mem_b).await.unwrap();

        // Wrong owner must fail without mutating either record.
        assert!(
            backend
                .retract_expected(&rec_a.id, Some("proj-b"), None, Some("bad"), None)
                .await
                .is_err()
        );
        assert_eq!(
            backend
                .get_node(rec_a.id.as_str())
                .await
                .unwrap()
                .unwrap()
                .state,
            MemoryState::Active
        );
        assert_eq!(
            backend
                .get_node(rec_b.id.as_str())
                .await
                .unwrap()
                .unwrap()
                .state,
            MemoryState::Active
        );

        // Retracting rec_a twice must never touch rec_b even though both share node_id.
        let r1 = backend
            .retract_expected(&rec_a.id, Some("proj-a"), None, Some("done"), None)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(r1.retracted.id, rec_a.id);
        let r2 = backend
            .retract_expected(&rec_a.id, Some("proj-a"), None, Some("again"), None)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(r2.retracted.id, rec_a.id);
        assert_eq!(
            backend
                .get_node(rec_b.id.as_str())
                .await
                .unwrap()
                .unwrap()
                .state,
            MemoryState::Active
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn forget_archived_skips_symlinked_dirs_and_write_never_truncates_symlink() {
        let dir = TempDir::new("files-symlink-evict");
        let outside = TempDir::new("files-symlink-evict-outside");
        let backend = FilesBackend::new(dir.path())
            .with_track_access(false)
            .with_eviction_log_path(dir.path().join("eviction.jsonl"));
        std::fs::create_dir_all(backend.memory_dir()).unwrap();

        let mut archived = MemoryRecord::new(
            MemoryId::new("ext-archived-1"),
            "node:ext-archived-1",
            "outside archived",
            Vec::new(),
            BTreeMap::new(),
            MemoryTier::L1Atom,
        );
        archived.state = MemoryState::Archived;
        let outside_file = outside.path().join("ext-archived-1.md");
        std::fs::write(&outside_file, render_record(&archived).unwrap()).unwrap();
        let sym_dir = backend.memory_dir().join("symdir");
        std::os::unix::fs::symlink(outside.path(), &sym_dir).unwrap();

        let deleted = backend.forget_archived_record(&archived.id).await.unwrap();
        assert!(!deleted, "symlinked directory must not be traversed");
        assert!(
            outside_file.exists(),
            "external archived record must remain intact"
        );
    }

    #[tokio::test]
    async fn store_refuses_to_return_replaced_conflicting_record_at_same_filename() {
        let dir = TempDir::new("files-store-id-mismatch");
        let backend = FilesBackend::new(dir.path());
        let mem_a = StoreMemory::atom("record alpha");
        let id_a = stable_memory_id(&mem_a);
        let mem_b = StoreMemory::atom("record beta");
        let stored_b = backend.store(mem_b).await.unwrap();
        let path_a = backend
            .record_path(&stored_b.created_at.format("%Y-%m-%d").to_string(), &id_a)
            .unwrap();
        std::fs::create_dir_all(path_a.parent().unwrap()).unwrap();
        std::fs::write(&path_a, render_record(&stored_b).unwrap()).unwrap();

        let err = backend.store(mem_a).await.unwrap_err();
        assert!(
            err.to_string().contains("conflicting record"),
            "unexpected error: {err}"
        );
    }

    #[tokio::test]
    async fn b1_m5_m20_files_expected_mutations_annotations_and_symlinks() {
        let dir = TempDir::new("files-b1-m5-m20");
        let backend = FilesBackend::new(dir.path())
            .with_track_access(false)
            .with_eviction_log_path(dir.path().join("eviction.jsonl"));

        let mut mem = StoreMemory::atom("visible content");
        mem.project = Some("proj-a".into());
        mem.user_id = Some("alice".into());
        mem.metadata.insert(
            crate::v2_ext::V2_EXT_METADATA_KEY.into(),
            r#"{"v":1,"custom_flag":"keep","annotations":[{"id":"a1","body":"secret-note","created_at":"2026-01-01T00:00:00Z","trusted":false}]}"#.into(),
        );
        mem.metadata.insert(
            crate::okf::codec::SOURCE.into(),
            "secret-original-capsule".into(),
        );
        let stored = backend.store(mem).await.unwrap();

        // B1: wrong project/owner must fail closed for mark_used_expected, link_expected, forget_expected.
        assert!(
            backend
                .mark_used_expected(&stored.id, Some("proj-b"), Some("alice"))
                .await
                .is_err()
        );
        assert!(
            backend
                .forget_expected(&stored.id, Some("proj-b"), Some("alice"), "bad")
                .await
                .is_err()
        );
        assert!(
            backend
                .link_expected(
                    &stored.id,
                    Some("proj-b"),
                    Some("alice"),
                    "extends",
                    &stored.id,
                    Some("proj-a"),
                    Some("alice"),
                )
                .await
                .is_err()
        );
        assert!(
            backend
                .get_node(stored.id.as_str())
                .await
                .unwrap()
                .is_some()
        );

        // M5: filter-only find must strip annotations while preserving unknown fields.
        let mut filter_q = MemoryQuery::new("");
        filter_q.project = Some("proj-a".into());
        filter_q.user_id = Some("alice".into());
        let hits = backend.find(filter_q).await.unwrap();
        assert_eq!(hits.len(), 1);
        let ext: serde_json::Value = serde_json::from_str(
            hits[0]
                .record
                .metadata
                .get(crate::v2_ext::V2_EXT_METADATA_KEY)
                .unwrap(),
        )
        .unwrap();
        assert!(ext.get("annotations").is_none());
        assert_eq!(ext["custom_flag"], "keep");

        // M5: score_record ignores artesian.okf.original.v1 and artesian.v2.ext when !with_annotations.
        assert!(
            score_record(
                stored.clone(),
                &["secret-original-capsule".into()],
                false,
                false
            )
            .is_none()
        );
        assert!(score_record(stored.clone(), &["secret-note".into()], false, false).is_none());

        // M20: symlinked markdown file inside memory/ must be skipped by FileCache.
        #[cfg(unix)]
        {
            let outside_dir = TempDir::new("files-m20-outside");
            let outside_file = outside_dir.path().join("outside.md");
            let mut ext_mem = StoreMemory::atom("outside leaked secret");
            ext_mem.project = Some("proj-a".into());
            let ext_rec = MemoryRecord::new(
                MemoryId::new("outside-id"),
                "node:outside",
                ext_mem.content,
                vec![],
                BTreeMap::new(),
                MemoryTier::L1Atom,
            );
            std::fs::write(&outside_file, render_record(&ext_rec).unwrap()).unwrap();
            let link_path = dir.path().join("memory").join("symlink.md");
            std::os::unix::fs::symlink(&outside_file, &link_path).unwrap();
            assert!(backend.get_node("outside-id").await.unwrap().is_none());

            // M20: symlinked log.md must fail closed on store.
            let log_path = dir.path().join("memory").join("log.md");
            let _ = std::fs::remove_file(&log_path);
            let outside_log = outside_dir.path().join("log.md");
            std::fs::write(&outside_log, "").unwrap();
            std::os::unix::fs::symlink(&outside_log, &log_path).unwrap();
            let err = backend
                .store(StoreMemory::atom("blocked write"))
                .await
                .unwrap_err();
            assert!(
                err.to_string().contains("symlink"),
                "unexpected error: {err}"
            );
        }
    }

    #[tokio::test]
    async fn b1_forget_expected_log_scrub_is_record_id_qualified() {
        let dir = TempDir::new("files-b1-log-scrub");
        let backend =
            FilesBackend::new(dir.path()).with_eviction_log_path(dir.path().join("eviction.jsonl"));
        let mut mem_a = StoreMemory::atom("tenant a note");
        mem_a.node_id = Some("node:shared".into());
        mem_a.project = Some("proj-a".into());
        mem_a.user_id = Some("alice".into());
        let rec_a = backend.store(mem_a).await.unwrap();

        let mut mem_b = StoreMemory::atom("tenant b note");
        mem_b.node_id = Some("node:shared".into());
        mem_b.project = Some("proj-b".into());
        mem_b.user_id = Some("bob".into());
        let rec_b = backend.store(mem_b).await.unwrap();

        let report = backend
            .forget_expected(&rec_a.id, Some("proj-a"), Some("alice"), "cleanup")
            .await
            .unwrap();
        assert_eq!(report.deleted_points, 1);

        let log = std::fs::read_to_string(dir.path().join("memory").join("log.md")).unwrap();
        assert!(
            !log.contains(&format!("stored memory `{}`", rec_a.id)),
            "deleted record log line must be scrubbed"
        );
        assert!(
            log.contains(&format!("stored memory `{}`", rec_b.id)),
            "other tenant's log line sharing node_id must survive"
        );
    }

    #[tokio::test]
    async fn b2_session_archive_retracts_root_level_legacy_checkpoints() {
        let dir = TempDir::new("files-b2-root-archive");
        let backend = FilesBackend::new(dir.path());
        let key = crate::SessionKey {
            user_id: "alice".into(),
            session_id: "sess-1".into(),
            task_id: "task-1".into(),
        };
        let make_checkpoint = |id: &str, summary: &str, ts: &str| {
            let created_at: DateTime<Utc> = ts.parse().unwrap();
            let mut session = crate::Session::new(
                key.clone(),
                serde_json::json!({}),
                serde_json::json!({}),
                serde_json::json!({ "summary": summary }),
                vec![],
            );
            session.updated_at = created_at;
            let content = serde_json::to_string(&session).unwrap();
            let mut rec = MemoryRecord::new(
                MemoryId::new(id),
                key.node_id(),
                content,
                vec![crate::SESSION_RECORD_TAG.into()],
                BTreeMap::new(),
                MemoryTier::L1Atom,
            );
            rec.created_at = created_at;
            rec.scope = Some(MemoryScope::Session);
            rec.user_id = Some("alice".into());
            rec.session_id = Some("sess-1".into());
            rec.task_id = Some("task-1".into());
            rec.source = Some(crate::SESSION_RECORD_SOURCE.into());
            rec
        };
        let cp1 = make_checkpoint("cp-root-1", "first", "2026-01-01T00:00:00Z");
        let cp2 = make_checkpoint("cp-root-2", "second", "2026-01-02T00:00:00Z");
        std::fs::write(
            dir.path().join("cp-root-1.md"),
            render_record(&cp1).unwrap(),
        )
        .unwrap();
        std::fs::write(
            dir.path().join("cp-root-2.md"),
            render_record(&cp2).unwrap(),
        )
        .unwrap();
        assert!(!dir.path().join("memory").exists());

        let store = crate::SessionStore::new(Arc::new(backend));
        let archived = store.archive(&key, Some("done")).await.unwrap();
        assert!(archived.is_some());
        assert!(
            store.load(&key).await.unwrap().is_none(),
            "archived root-level checkpoints must not remain active"
        );
        for name in ["cp-root-1.md", "cp-root-2.md"] {
            let parsed =
                parse_record(&std::fs::read_to_string(dir.path().join(name)).unwrap()).unwrap();
            assert_eq!(
                parsed.state,
                MemoryState::Retracted,
                "{name} must be retracted"
            );
        }
    }

    #[tokio::test]
    async fn root_non_memory_prose_is_skipped_when_memory_dir_exists() {
        let dir = TempDir::new("files-root-prose");
        let memory_dir = dir.path().join("memory");
        std::fs::create_dir_all(&memory_dir).unwrap();
        std::fs::write(
            dir.path().join("master-role.md"),
            "<!-- SPDX-License-Identifier: Apache-2.0 -->\n\n# Artesian Lead Role Skill\n",
        )
        .unwrap();
        let legacy = MemoryRecord::new(
            MemoryId::new("legacy-root-1"),
            "node:legacy-root",
            "legacy record content",
            vec![],
            BTreeMap::new(),
            MemoryTier::L1Atom,
        );
        std::fs::write(
            dir.path().join("legacy-root-1.md"),
            render_record(&legacy).unwrap(),
        )
        .unwrap();

        let backend = FilesBackend::new(dir.path());
        backend
            .store(StoreMemory::atom("fresh record"))
            .await
            .unwrap();
        let found = backend.get_node("node:legacy-root").await.unwrap();
        assert!(found.is_some(), "legacy root record must remain visible");

        // Malformed root file WITH front matter must still fail loudly.
        let bad_root = dir.path().join("bad-root.md");
        std::fs::write(&bad_root, "+++\nnot valid toml = [\n+++\nbody\n").unwrap();
        assert!(backend.get_node("node:legacy-root").await.is_err());
        std::fs::remove_file(&bad_root).unwrap();

        // Malformed file INSIDE memory/ without front matter must still fail loudly.
        let bad_mem = memory_dir.join("bad-mem.md");
        std::fs::write(&bad_mem, "# not a record\n").unwrap();
        assert!(backend.get_node("node:legacy-root").await.is_err());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn m20_rejects_symlinked_memory_dir_and_lock_file() {
        let dir = TempDir::new("files-m20-dir-sym");
        let outside = TempDir::new("files-m20-dir-outside");
        std::os::unix::fs::symlink(outside.path(), dir.path().join("memory")).unwrap();
        let backend = FilesBackend::new(dir.path());
        let err = backend.get_node("any").await.unwrap_err();
        assert!(
            err.to_string().contains("symlink"),
            "symlinked memory/ must fail closed on read: {err}"
        );
        let err = backend
            .store(StoreMemory::atom("blocked"))
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("symlink"),
            "symlinked memory/ must fail closed on write: {err}"
        );

        let dir2 = TempDir::new("files-m20-lock-sym");
        let mem_dir = dir2.path().join("memory");
        std::fs::create_dir_all(&mem_dir).unwrap();
        let outside_lock = outside.path().join("outside.lock");
        std::fs::write(&outside_lock, "").unwrap();
        std::os::unix::fs::symlink(&outside_lock, mem_dir.join(".artesian-write.lock")).unwrap();
        let backend2 = FilesBackend::new(dir2.path());
        let err = backend2
            .store(StoreMemory::atom("blocked by lock symlink"))
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("symlink"),
            "symlinked lock file must fail closed: {err}"
        );
    }

    #[tokio::test]
    async fn b02_archiving_one_legacy_checkpoint_keeps_other_visible_and_archivable() {
        let dir = TempDir::new("files-b02-two-root-checkpoints");
        let backend = FilesBackend::new(dir.path()).with_track_access(false);
        let key_a = crate::SessionKey {
            user_id: "alice".into(),
            session_id: "sess-a".into(),
            task_id: "task-a".into(),
        };
        let key_b = crate::SessionKey {
            user_id: "alice".into(),
            session_id: "sess-b".into(),
            task_id: "task-b".into(),
        };
        for (id, key) in [("cp-a", &key_a), ("cp-b", &key_b)] {
            let created_at: DateTime<Utc> = "2026-01-01T00:00:00Z".parse().unwrap();
            let mut session = crate::Session::new(
                key.clone(),
                serde_json::json!({}),
                serde_json::json!({}),
                serde_json::json!({ "summary": id }),
                vec![],
            );
            session.updated_at = created_at;
            let mut rec = MemoryRecord::new(
                MemoryId::new(id),
                key.node_id(),
                serde_json::to_string(&session).unwrap(),
                vec![crate::SESSION_RECORD_TAG.into()],
                BTreeMap::new(),
                MemoryTier::L1Atom,
            );
            rec.created_at = created_at;
            rec.scope = Some(MemoryScope::Session);
            rec.user_id = Some(key.user_id.clone());
            rec.session_id = Some(key.session_id.clone());
            rec.task_id = Some(key.task_id.clone());
            rec.source = Some(crate::SESSION_RECORD_SOURCE.into());
            std::fs::write(
                dir.path().join(format!("{id}.md")),
                render_record(&rec).unwrap(),
            )
            .unwrap();
        }
        assert!(!dir.path().join("memory").exists());

        let store = crate::SessionStore::new(Arc::new(backend));
        assert!(
            store
                .archive(&key_a, Some("done A"))
                .await
                .unwrap()
                .is_some()
        );
        assert!(
            dir.path().join("memory").exists(),
            "supersede tombstone created memory/"
        );
        assert!(
            store.load(&key_b).await.unwrap().is_some(),
            "B-02: legacy root-level checkpoint B must stay visible after memory/ is created"
        );
        assert!(
            store
                .archive(&key_b, Some("done B"))
                .await
                .unwrap()
                .is_some(),
            "B-02: archiving checkpoint B must succeed"
        );
        assert!(store.load(&key_b).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn m01_exact_token_scrubbing_and_legacy_root_layout() {
        assert!(line_references_exact_record(
            "- 2026-01-01T00:00:00Z stored memory `x` node `nx` project=p user_id=u",
            "x",
            "nx",
            Some("p"),
            Some("u"),
        ));
        assert!(!line_references_exact_record(
            "- node_id=xyz project=prod user_id=user2",
            "x",
            "x",
            Some("p"),
            Some("u"),
        ));
        assert!(!line_references_exact_record(
            "- 2026-01-01T00:00:00Z stored memory `x` node `nx` project=prod user_id=u",
            "x",
            "nx",
            Some("p"),
            Some("u"),
        ));
        assert!(!line_references_exact_record(
            "- 2026-01-01T00:00:00Z stored memory `x` node `nx` project=p user_id=user2",
            "x",
            "nx",
            Some("p"),
            Some("u"),
        ));
        assert_eq!(escape_log_field("a\nb`c\td"), "a\\nb\\`c\\td");

        let dir = TempDir::new("files-m01-root-scrub");
        let mut rec = MemoryRecord::new(
            MemoryId::new("legacy-x"),
            "node:legacy-x",
            "root body",
            vec![],
            BTreeMap::new(),
            MemoryTier::L1Atom,
        );
        rec.project = Some("p".into());
        rec.user_id = Some("u".into());
        std::fs::write(dir.path().join("legacy-x.md"), render_record(&rec).unwrap()).unwrap();
        std::fs::write(
            dir.path().join("index.md"),
            "node_id=legacy-x project=p user_id=u\nnode_id=legacy-xyz project=prod user_id=user2\n",
        )
        .unwrap();
        let backend = FilesBackend::new(dir.path())
            .with_track_access(false)
            .with_eviction_log_path(dir.path().join("eviction.jsonl"));
        let report = backend
            .forget_expected(&rec.id, Some("p"), Some("u"), "cleanup")
            .await
            .unwrap();
        assert_eq!(report.deleted_points, 1);
        assert_eq!(report.scrubbed_artifacts, 1);
        let remaining = std::fs::read_to_string(dir.path().join("index.md")).unwrap();
        assert!(!remaining.contains("node_id=legacy-x "));
        assert!(remaining.contains("node_id=legacy-xyz project=prod user_id=user2"));
    }

    #[tokio::test]
    async fn m13_stage_revision_rejects_traversal_generation_before_creating_dirs() {
        let base = TempDir::new("files-m13-traversal");
        let collection = base.join("a").join("b").join("c").join("collection");
        let outside = base.join("outside");
        std::fs::create_dir_all(&collection).unwrap();
        assert!(!outside.exists());

        let backend = FilesBackend::new(&collection);
        let mut body = StoreMemory::atom("escape attempt");
        body.node_id = Some("node:m13".into());
        body.project = Some("proj".into());
        let err = backend
            .stage_revision(MemoryId::new("../../../outside/file"), body)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("single normal filename component"),
            "unexpected error: {err}"
        );
        assert!(
            !outside.exists(),
            "M-13: traversal generation ID must not create directories outside collection"
        );
    }

    #[tokio::test]
    async fn n01_mark_derivations_mixed_layout_never_overwrites_newer_memory_record() {
        // Case 1: older root record and newer memory/ record share bare `id`, distinct `node_id`.
        let dir = TempDir::new("files-n01-mixed-layout");
        let memory_dir = dir.path().join("memory");
        std::fs::create_dir_all(&memory_dir).unwrap();

        let mut source = MemoryRecord::new(
            MemoryId::new("src-1"),
            "node:src-1",
            "source fact",
            vec![],
            BTreeMap::new(),
            MemoryTier::L1Atom,
        );
        source.project = Some("p".into());
        source.user_id = Some("u".into());
        source.created_at = Utc::now() - chrono::Duration::hours(2);

        let mut root_derived = MemoryRecord::new(
            MemoryId::new("shared-id"),
            "node:root-derived",
            "older root derived body",
            vec![],
            BTreeMap::new(),
            MemoryTier::L1Atom,
        );
        root_derived.project = Some("p".into());
        root_derived.user_id = Some("u".into());
        root_derived.created_at = Utc::now() - chrono::Duration::hours(1);
        root_derived.relations.push(Relation::new(
            "node:root-derived",
            "derived_from",
            "node:src-1",
            "node:src-1",
        ));

        let mut newer_memory = MemoryRecord::new(
            MemoryId::new("shared-id"),
            "node:newer-memory",
            "newer memory record must stay untouched",
            vec![],
            BTreeMap::new(),
            MemoryTier::L1Atom,
        );
        newer_memory.project = Some("p".into());
        newer_memory.user_id = Some("u".into());
        newer_memory.created_at = Utc::now();

        let root_path = dir.path().join("legacy-derived.md");
        let memory_path = memory_dir.join("newer.md");
        std::fs::write(
            memory_dir.join("source.md"),
            render_record(&source).unwrap(),
        )
        .unwrap();
        std::fs::write(&root_path, render_record(&root_derived).unwrap()).unwrap();
        let original_newer = render_record(&newer_memory).unwrap();
        std::fs::write(&memory_path, &original_newer).unwrap();

        let backend = FilesBackend::new(dir.path()).with_track_access(false);
        backend
            .invalidate_derivations(vec![source.clone()])
            .await
            .unwrap();

        let after_newer = std::fs::read_to_string(&memory_path).unwrap();
        assert_eq!(
            after_newer, original_newer,
            "N-01: invalidating root record must never overwrite newer memory/ record sharing bare id"
        );
        let after_root = parse_record(&std::fs::read_to_string(&root_path).unwrap()).unwrap();
        assert_eq!(after_root.node_id, "node:root-derived");

        // Case 2: exact 4-tuple collision (id, node_id, project, user_id) must fail closed.
        let dup_dir = TempDir::new("files-n01-ambiguous");
        let dup_mem = dup_dir.path().join("memory");
        std::fs::create_dir_all(&dup_mem).unwrap();
        let dup_root_path = dup_dir.path().join("dup-root.md");
        let dup_mem_path = dup_mem.join("dup-mem.md");
        let mut newer_dup = root_derived.clone();
        newer_dup.content = "newer exact collision must not be overwritten".into();
        newer_dup.created_at = Utc::now();
        let dup_mem_raw = render_record(&newer_dup).unwrap();
        std::fs::write(dup_mem.join("source.md"), render_record(&source).unwrap()).unwrap();
        std::fs::write(&dup_root_path, render_record(&root_derived).unwrap()).unwrap();
        std::fs::write(&dup_mem_path, &dup_mem_raw).unwrap();

        let dup_backend = FilesBackend::new(dup_dir.path()).with_track_access(false);
        let err = dup_backend
            .invalidate_derivations(vec![source])
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("ambiguous record identity"),
            "unexpected error: {err}"
        );
        assert_eq!(std::fs::read_to_string(&dup_mem_path).unwrap(), dup_mem_raw);
    }

    #[tokio::test]
    async fn n03_default_recall_strips_okf_original_v1_while_get_node_retains_it() {
        let dir = TempDir::new("files-n03-strip-okf-original");
        let mut meta = BTreeMap::new();
        meta.insert(
            crate::okf::codec::SOURCE.to_string(),
            r#"{"annotations":[{"body":"untrusted"}]}"#.to_string(),
        );
        let rec = MemoryRecord::new(
            MemoryId::new("okf-orig-1"),
            "node:okf-orig-1",
            "searchable alpha token body",
            vec![],
            meta,
            MemoryTier::L1Atom,
        );
        std::fs::write(
            dir.path().join("okf-orig-1.md"),
            render_record(&rec).unwrap(),
        )
        .unwrap();

        let backend = FilesBackend::new(dir.path()).with_track_access(false);
        let default_hits = backend.find(MemoryQuery::new("alpha")).await.unwrap();
        assert_eq!(default_hits.len(), 1);
        assert!(
            !default_hits[0]
                .record
                .metadata
                .contains_key(crate::okf::codec::SOURCE),
            "default recall must strip artesian.okf.original.v1"
        );

        let fetched = backend.get_node("node:okf-orig-1").await.unwrap().unwrap();
        assert!(
            fetched.metadata.contains_key(crate::okf::codec::SOURCE),
            "get_node must retain artesian.okf.original.v1 for persistence"
        );
    }
}
