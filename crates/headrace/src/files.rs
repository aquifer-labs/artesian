// SPDX-License-Identifier: Apache-2.0

//! Single-host POSIX file-backed task store (`headrace`).
//!
//! ## Supported Filesystem Scope
//! Concurrent multi-process `local:T-NNN` minting, permanent ID reservations
//! (`.reservations/<id>` via `O_CREAT | O_EXCL`), advisory locking (`.lock` via `flock`),
//! and no-clobber publication (`link(2)` / `std::fs::hard_link`) apply **strictly to
//! single-host POSIX local filesystems** (APFS, ext4, tmpfs).
//!
//! **Distributed, network, or cloud-synced filesystems (NFS, SMB, iCloud Drive,
//! Obsidian Sync, Dropbox) are explicitly NOT supported for concurrent multi-writer
//! minting.** Use a single writer or an external tracker / centralized Artesian MCP
//! server on those filesystems.

use std::{
    collections::BTreeMap,
    ffi::OsStr,
    fs::{File, OpenOptions},
    io::Write,
    path::{Component, Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};

use aquifer::task_ref::TaskRef;
use chrono::{DateTime, Utc};
use fs2::FileExt;
use futures_util::{FutureExt, future::BoxFuture};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    ClaimRequest, NewTask, Task, TaskError, TaskKind, TaskResult, TaskStatus, TaskStore,
    TransitionTask,
};

const MAX_LOCAL_MINT_RETRIES: usize = 64;
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TaskImportOutcome {
    Imported(Task),
    SkippedDuplicate(Task),
}

impl TaskImportOutcome {
    pub fn task(&self) -> &Task {
        match self {
            Self::Imported(task) | Self::SkippedDuplicate(task) => task,
        }
    }

    pub const fn imported(&self) -> bool {
        matches!(self, Self::Imported(_))
    }
}

/// Durable marker under `tasks/.reservations/.pending-sync/<id>` written before
/// updating Qdrant and removed only after upsert succeeds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingSyncEntry {
    pub id: String,
    pub updated_at: DateTime<Utc>,
}

/// Parsed Obsidian task item (`### T-12 Title` or `- [ ] Title ^T-12`) mapped to
/// canonical `obs:<path>#<ANCHOR>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObsidianTaskRef {
    pub task_ref: String,
    pub status: TaskStatus,
    pub title: String,
    pub path: String,
    pub anchor: String,
}

/// Parse Obsidian heading and checkbox tasks from `markdown` located at `vault_rel_path`,
/// producing canonical `obs:<path>#<ANCHOR>` references with status mapped from checkbox
/// state (`[ ]` -> `Todo`, `[/]` -> `Doing`, `[x]` -> `Done`, `[-]` -> `Blocked`).
pub fn parse_obsidian_tasks(vault_rel_path: &str, markdown: &str) -> Vec<ObsidianTaskRef> {
    let clean_path = vault_rel_path
        .trim()
        .strip_suffix(".md")
        .unwrap_or(vault_rel_path.trim());
    if clean_path.is_empty() || clean_path.starts_with('/') || clean_path.contains('\\') {
        return Vec::new();
    }

    let mut out = Vec::new();
    for line in markdown.lines() {
        let trimmed = line.trim();
        if let Some(parsed) = parse_obsidian_checkbox_line(clean_path, trimmed) {
            out.push(parsed);
            continue;
        }
        if let Some(parsed) = parse_obsidian_heading_line(clean_path, trimmed) {
            out.push(parsed);
        }
    }
    out
}

/// Format an [`ObsidianTaskRef`] back into a canonical Obsidian checkbox line for round-trips.
pub fn format_obsidian_task_line(task: &ObsidianTaskRef) -> String {
    let mark = match task.status {
        TaskStatus::Todo => " ",
        TaskStatus::Doing => "/",
        TaskStatus::Done => "x",
        TaskStatus::Blocked => "-",
    };
    format!("- [{mark}] {} ^{}", task.title, task.anchor)
}

fn parse_obsidian_checkbox_line(clean_path: &str, line: &str) -> Option<ObsidianTaskRef> {
    let after_bullet = line
        .strip_prefix("- ")
        .or_else(|| line.strip_prefix("* "))?;
    let (status, rest) = if let Some(r) = after_bullet.strip_prefix("[ ] ") {
        (TaskStatus::Todo, r)
    } else if let Some(r) = after_bullet.strip_prefix("[/] ") {
        (TaskStatus::Doing, r)
    } else if let Some(r) = after_bullet
        .strip_prefix("[x] ")
        .or_else(|| after_bullet.strip_prefix("[X] "))
    {
        (TaskStatus::Done, r)
    } else {
        let r = after_bullet.strip_prefix("[-] ")?;
        (TaskStatus::Blocked, r)
    };

    let (title_part, anchor_raw) = rest.rsplit_once(" ^")?;
    let anchor_raw = anchor_raw.trim();
    if anchor_raw.is_empty() || anchor_raw.contains(char::is_whitespace) {
        return None;
    }
    let parsed = TaskRef::from_parts("obs", &format!("{clean_path}#{anchor_raw}")).ok()?;
    let (path, anchor) = parsed.obsidian_parts()?;
    Some(ObsidianTaskRef {
        task_ref: parsed.canonical.clone(),
        status,
        title: title_part.trim().to_string(),
        path: path.to_string(),
        anchor: anchor.to_string(),
    })
}

fn parse_obsidian_heading_line(clean_path: &str, line: &str) -> Option<ObsidianTaskRef> {
    let hashes = line.bytes().take_while(|b| *b == b'#').count();
    if hashes == 0 || hashes > 6 {
        return None;
    }
    let rest = line[hashes..].strip_prefix(' ')?.trim();
    let (id_token, title_raw) = rest.split_once(char::is_whitespace)?;
    let id_clean = id_token.trim_end_matches(':');
    // Match heading anchors shaped like T-12 / t-04.
    let digits = id_clean
        .strip_prefix("T-")
        .or_else(|| id_clean.strip_prefix("t-"))?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let title_trimmed = title_raw.trim_start_matches(['-', ':', ' ']).trim();
    let (status, title) = if let Some(r) = title_trimmed
        .strip_prefix("[x] ")
        .or_else(|| title_trimmed.strip_prefix("[X] "))
    {
        (TaskStatus::Done, r.trim())
    } else if let Some(r) = title_trimmed.strip_prefix("[/] ") {
        (TaskStatus::Doing, r.trim())
    } else if let Some(r) = title_trimmed.strip_prefix("[-] ") {
        (TaskStatus::Blocked, r.trim())
    } else if let Some(r) = title_trimmed.strip_prefix("[ ] ") {
        (TaskStatus::Todo, r.trim())
    } else {
        (TaskStatus::Todo, title_trimmed)
    };
    let parsed = TaskRef::from_parts("obs", &format!("{clean_path}#{id_clean}")).ok()?;
    let (path, anchor) = parsed.obsidian_parts()?;
    Some(ObsidianTaskRef {
        task_ref: parsed.canonical.clone(),
        status,
        title: title.to_string(),
        path: path.to_string(),
        anchor: anchor.to_string(),
    })
}

/// Write `contents` to `dest` via temp file + `fsync` + POSIX `link(2)` (`hard_link`).
///
/// Never overwrites an existing file: if `dest` already exists (`EEXIST` / `AlreadyExists`),
/// removes the temp file and returns `TaskError::InvalidFile` instead of clobbering.
pub fn publish_file_no_clobber(dest: &Path, contents: &[u8]) -> TaskResult<()> {
    let parent = dest.parent().ok_or_else(|| {
        TaskError::InvalidFile(format!("destination missing parent: {}", dest.display()))
    })?;
    std::fs::create_dir_all(parent)?;

    let tmp_path = unique_temp_path(parent);
    {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        file.write_all(contents)?;
        file.sync_all()?;
    }

    let link_res = std::fs::hard_link(&tmp_path, dest);
    let _ = std::fs::remove_file(&tmp_path);
    match link_res {
        Ok(()) => {
            sync_dir(parent)?;
            Ok(())
        }
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            Err(TaskError::InvalidFile(format!(
                "refusing to clobber existing task file: {}",
                dest.display()
            )))
        }
        Err(error) => Err(TaskError::Io(error)),
    }
}

fn replace_file_atomic(dest: &Path, contents: &[u8]) -> TaskResult<()> {
    let parent = dest.parent().ok_or_else(|| {
        TaskError::InvalidFile(format!("destination missing parent: {}", dest.display()))
    })?;
    std::fs::create_dir_all(parent)?;

    let tmp_path = unique_temp_path(parent);
    {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        file.write_all(contents)?;
        file.sync_all()?;
    }
    if let Err(error) = std::fs::rename(&tmp_path, dest) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(TaskError::Io(error));
    }
    sync_dir(parent)?;
    Ok(())
}

fn unique_temp_path(parent: &Path) -> PathBuf {
    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    parent.join(format!(".tmp.{}.{seq}.{nanos}", std::process::id()))
}

fn sync_dir(dir: &Path) -> TaskResult<()> {
    let f = File::open(dir)?;
    let _ = f.sync_all();
    Ok(())
}

fn validate_safe_task_id(raw: &str) -> TaskResult<()> {
    if raw.is_empty() || raw.trim().is_empty() {
        return Err(TaskError::InvalidFile("task id must not be empty".into()));
    }
    if raw != raw.trim() {
        return Err(TaskError::InvalidFile(format!(
            "task id must not have leading or trailing whitespace: {raw:?}"
        )));
    }
    if raw.starts_with('.') {
        return Err(TaskError::InvalidFile(format!(
            "task id must not start with '.': {raw:?}"
        )));
    }
    if raw.contains('\0') || raw.chars().any(char::is_control) {
        return Err(TaskError::InvalidFile(format!(
            "task id must not contain NUL or control characters: {raw:?}"
        )));
    }
    if raw.contains('/') || raw.contains('\\') {
        return Err(TaskError::InvalidFile(format!(
            "task id must not contain path separators: {raw:?}"
        )));
    }
    if raw.contains("..") {
        return Err(TaskError::InvalidFile(format!(
            "task id must not contain '..': {raw:?}"
        )));
    }
    Ok(())
}

fn validate_safe_path_component(component: &str) -> TaskResult<()> {
    validate_safe_task_id(component)?;
    let mut components = Path::new(component).components();
    match (components.next(), components.next()) {
        (Some(Component::Normal(name)), None) if name == OsStr::new(component) => Ok(()),
        _ => Err(TaskError::InvalidFile(format!(
            "task id is not a single safe path component: {component:?}"
        ))),
    }
}

fn safe_child_path(dir: &Path, file_name: &str) -> TaskResult<PathBuf> {
    validate_safe_path_component(file_name)?;
    let path = dir.join(file_name);
    if path.parent() != Some(dir) {
        return Err(TaskError::InvalidFile(format!(
            "task path escaped parent directory: {file_name:?}"
        )));
    }
    Ok(path)
}

/// Validate a task ID as safe for single-component path use and canonicalize
/// tracker references (for example `local:T-1` -> `local:T-001`, `LOCAL:t-01` -> `local:T-001`).
fn canonicalize_task_id(raw: &str) -> TaskResult<String> {
    validate_safe_task_id(raw)?;
    let canonical = if let Some((provider, _)) = raw.split_once(':') {
        if provider.eq_ignore_ascii_case("local") {
            TaskRef::parse(raw)
                .map_err(|error| TaskError::InvalidFile(error.to_string()))?
                .canonical
        } else if let Ok(parsed) = TaskRef::parse(raw) {
            parsed.canonical
        } else {
            raw.to_string()
        }
    } else if parse_local_number(raw).is_some() {
        TaskRef::from_parts("local", raw)
            .map_err(|error| TaskError::InvalidFile(error.to_string()))?
            .canonical
    } else {
        raw.to_string()
    };

    validate_safe_task_id(&canonical)?;
    validate_safe_path_component(task_file_stem(&canonical))?;
    Ok(canonical)
}

fn reservation_file_name(id: &str) -> String {
    id.replace([':', '/', '\\'], "-")
}

fn task_file_stem(id: &str) -> &str {
    id.strip_prefix("local:").unwrap_or(id)
}

fn parse_local_number(raw: &str) -> Option<u64> {
    let stripped = raw
        .strip_prefix("local:")
        .or_else(|| raw.strip_prefix("LOCAL:"))
        .unwrap_or(raw);
    let digits = stripped
        .strip_prefix("T-")
        .or_else(|| stripped.strip_prefix("t-"))?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse::<u64>().ok()
}

struct FileLockGuard {
    file: File,
}

impl Drop for FileLockGuard {
    fn drop(&mut self) {
        let _ = fs2::FileExt::unlock(&self.file);
    }
}

#[derive(Debug, Clone)]
pub struct FilesTaskStore {
    root: PathBuf,
    mutation_lock: Arc<Mutex<()>>,
}

impl FilesTaskStore {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            mutation_lock: Arc::new(Mutex::new(())),
        }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn tasks_dir(&self) -> PathBuf {
        self.root.join("tasks")
    }

    fn lock_path(&self) -> PathBuf {
        self.tasks_dir().join(".lock")
    }

    fn reservations_dir(&self) -> PathBuf {
        self.tasks_dir().join(".reservations")
    }

    fn pending_sync_dir(&self) -> PathBuf {
        self.reservations_dir().join(".pending-sync")
    }

    fn status_dir(&self, status: TaskStatus) -> PathBuf {
        self.tasks_dir().join(status.directory())
    }

    fn task_path(&self, status: TaskStatus, id: &str) -> TaskResult<PathBuf> {
        let canonical = canonicalize_task_id(id)?;
        let stem = task_file_stem(&canonical);
        validate_safe_path_component(stem)?;
        safe_child_path(&self.status_dir(status), &format!("{stem}.md"))
    }

    fn reservation_path(&self, id: &str) -> TaskResult<PathBuf> {
        let canonical = canonicalize_task_id(id)?;
        safe_child_path(&self.reservations_dir(), &reservation_file_name(&canonical))
    }

    fn pending_sync_path(&self, id: &str) -> TaskResult<PathBuf> {
        let canonical = canonicalize_task_id(id)?;
        safe_child_path(&self.pending_sync_dir(), &reservation_file_name(&canonical))
    }

    fn ensure_dirs(&self) -> TaskResult<()> {
        for status in Self::STATUSES {
            std::fs::create_dir_all(self.status_dir(status))?;
        }
        std::fs::create_dir_all(self.reservations_dir())?;
        std::fs::create_dir_all(self.pending_sync_dir())?;
        Ok(())
    }

    /// Acquire the persistent cross-process advisory `flock` at `tasks/.lock`.
    fn acquire_cross_process_lock(&self) -> TaskResult<FileLockGuard> {
        self.ensure_dirs()?;
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(self.lock_path())?;
        file.lock_exclusive()?;
        Ok(FileLockGuard { file })
    }

    /// Atomically create a permanent reservation marker `.reservations/<id>` using
    /// `O_CREAT | O_EXCL` (`create_new(true)`). Reservation markers are never deleted,
    /// guaranteeing monotonic non-reusable IDs across slug renames and deletions.
    fn reserve_id(&self, id: &str) -> TaskResult<String> {
        let canonical = canonicalize_task_id(id)?;
        let dir = self.reservations_dir();
        std::fs::create_dir_all(&dir)?;
        let marker = self.reservation_path(&canonical)?;
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&marker)
        {
            Ok(mut file) => {
                writeln!(file, "{canonical}")?;
                file.sync_all()?;
                sync_dir(&dir)?;
                Ok(canonical)
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => Err(
                TaskError::InvalidFile(format!("task id already reserved: {canonical}")),
            ),
            Err(error) => Err(TaskError::Io(error)),
        }
    }

    /// Scan all 4 status dirs and `.reservations/` for the highest `^(local:)?T-(\d+)$`
    /// numeric suffix, then claim the next `local:T-NNN` via permanent `O_CREAT | O_EXCL`
    /// reservation (bounded retry budget of 64 attempts).
    fn mint_next_local_id_locked(&self) -> TaskResult<String> {
        let mut max_n: u64 = 0;

        for status in Self::STATUSES {
            let Ok(entries) = std::fs::read_dir(self.status_dir(status)) else {
                continue;
            };
            for entry in entries {
                let path = entry?.path();
                if path.extension().is_none_or(|ext| ext != "md") {
                    continue;
                }
                if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                    let prefix = stem.split('-').take(2).collect::<Vec<_>>().join("-");
                    if let Some(n) = parse_local_number(&prefix) {
                        max_n = max_n.max(n);
                    }
                }
                if let Ok(task) = Self::read_task_at(&path)
                    && let Some(n) = parse_local_number(&task.id)
                {
                    max_n = max_n.max(n);
                }
            }
        }

        if let Ok(entries) = std::fs::read_dir(self.reservations_dir()) {
            for entry in entries {
                let name = entry?.file_name();
                let name = name.to_string_lossy();
                if name.starts_with('.') {
                    continue;
                }
                let normalized = name.strip_prefix("local-").unwrap_or(&name);
                if let Some(n) = parse_local_number(normalized) {
                    max_n = max_n.max(n);
                }
            }
        }

        for attempt in 1..=MAX_LOCAL_MINT_RETRIES {
            let candidate_num = max_n.saturating_add(attempt as u64);
            let candidate = if candidate_num < 1000 {
                format!("local:T-{candidate_num:03}")
            } else {
                format!("local:T-{candidate_num}")
            };
            let marker = self
                .reservations_dir()
                .join(reservation_file_name(&candidate));
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&marker)
            {
                Ok(mut file) => {
                    writeln!(file, "{candidate}")?;
                    file.sync_all()?;
                    sync_dir(&self.reservations_dir())?;
                    return Ok(candidate);
                }
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(TaskError::Io(error)),
            }
        }

        Err(TaskError::InvalidFile(format!(
            "exhausted {MAX_LOCAL_MINT_RETRIES} retries minting next local:T-NNN id"
        )))
    }

    #[deprecated(
        since = "0.8.6",
        note = "create_task mints and reserves local IDs atomically under the store lock"
    )]
    pub fn mint_next_local_id(&self) -> TaskResult<String> {
        let _thread_guard = self
            .mutation_lock
            .lock()
            .map_err(|error| TaskError::InvalidFile(error.to_string()))?;
        let _file_guard = self.acquire_cross_process_lock()?;
        self.mint_next_local_id_locked()
    }

    /// Record a durable crash-recovery journal entry prior to Qdrant upsert.
    pub fn record_pending_sync(&self, task: &Task) -> TaskResult<()> {
        let canonical = canonicalize_task_id(&task.id)?;
        let dir = self.pending_sync_dir();
        std::fs::create_dir_all(&dir)?;
        let entry = PendingSyncEntry {
            id: canonical.clone(),
            updated_at: task.updated_at,
        };
        let dest = self.pending_sync_path(&canonical)?;
        replace_file_atomic(&dest, &serde_json::to_vec(&entry)?)
    }

    /// Clear a crash-recovery journal entry after Qdrant confirms upsert.
    pub fn clear_pending_sync(&self, id: &str) -> TaskResult<()> {
        let dest = self.pending_sync_path(id)?;
        match std::fs::remove_file(&dest) {
            Ok(()) => {
                sync_dir(&self.pending_sync_dir())?;
                Ok(())
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(TaskError::Io(error)),
        }
    }

    /// List all pending sync markers awaiting replay from authoritative Markdown files.
    pub fn pending_sync_entries(&self) -> TaskResult<Vec<PendingSyncEntry>> {
        let dir = self.pending_sync_dir();
        let Ok(entries) = std::fs::read_dir(&dir) else {
            return Ok(Vec::new());
        };
        let mut out = Vec::new();
        for entry in entries {
            let path = entry?.path();
            if path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with('.'))
            {
                continue;
            }
            let raw = std::fs::read_to_string(&path)?;
            if let Ok(parsed) = serde_json::from_str::<PendingSyncEntry>(&raw) {
                out.push(parsed);
            }
        }
        out.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(out)
    }

    fn read_task_at(path: &Path) -> TaskResult<Task> {
        parse_task(&std::fs::read_to_string(path)?)
    }

    const STATUSES: [TaskStatus; 4] = [
        TaskStatus::Todo,
        TaskStatus::Doing,
        TaskStatus::Done,
        TaskStatus::Blocked,
    ];

    /// Locate the file holding `id`, whatever it is called.
    ///
    /// Front matter `id` is authoritative; the file name is not.
    fn find_path(&self, id: &str) -> TaskResult<Option<(TaskStatus, PathBuf)>> {
        let canonical = canonicalize_task_id(id)?;
        // Fast path: the canonical name this store writes for itself.
        for status in Self::STATUSES {
            let path = self.task_path(status, &canonical)?;
            if path.exists() {
                return Ok(Some((status, path)));
            }
        }
        // Otherwise ask the files themselves, comparing canonicalized identities.
        for status in Self::STATUSES {
            let Ok(entries) = std::fs::read_dir(self.status_dir(status)) else {
                continue;
            };
            for entry in entries {
                let path = entry?.path();
                if path.extension().is_none_or(|extension| extension != "md") {
                    continue;
                }
                if Self::read_task_at(&path).is_ok_and(|task| {
                    canonicalize_task_id(&task.id).is_ok_and(|tid| tid == canonical)
                        || task.id == canonical
                }) {
                    return Ok(Some((status, path)));
                }
            }
        }
        Ok(None)
    }

    /// Where a task file lands when its status changes, keeping its current name.
    fn moved_path(&self, status: TaskStatus, current: &Path, id: &str) -> TaskResult<PathBuf> {
        let name = match current.file_name().and_then(|n| n.to_str()) {
            Some(existing) => existing.to_string(),
            None => {
                let canonical = canonicalize_task_id(id)?;
                format!("{}.md", task_file_stem(&canonical))
            }
        };
        safe_child_path(&self.status_dir(status), &name)
    }

    pub fn is_task_like_path(path: &Path) -> bool {
        path.components().any(|component| {
            let name = component.as_os_str().to_string_lossy().to_ascii_lowercase();
            matches!(
                name.as_str(),
                "task" | "tasks" | "todo" | "doing" | "done" | "blocked" | "status" | "statuses"
            )
        }) || path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| {
                let name = name.to_ascii_lowercase();
                name == "status.md" || name.ends_with(".task.md")
            })
    }

    pub fn parse_task_like_markdown(path: &Path, text: &str) -> TaskResult<Task> {
        if let Ok(mut task) = parse_task(text) {
            task.id = canonicalize_task_id(&task.id)?;
            return Ok(task);
        }
        let mut task = inferred_task_from_markdown(path, text)?;
        task.id = canonicalize_task_id(&task.id)?;
        Ok(task)
    }

    pub async fn import_task(&self, mut task: Task) -> TaskResult<TaskImportOutcome> {
        task.id = canonicalize_task_id(&task.id)?;
        let _thread_guard = self
            .mutation_lock
            .lock()
            .map_err(|error| TaskError::InvalidFile(error.to_string()))?;
        let _file_guard = self.acquire_cross_process_lock()?;
        if let Some((_, path)) = self.find_path(&task.id)? {
            return Self::read_task_at(&path).map(TaskImportOutcome::SkippedDuplicate);
        }
        self.reserve_id(&task.id)?;
        let path = self.task_path(task.status, &task.id)?;
        publish_file_no_clobber(&path, render_task(&task)?.as_bytes())?;
        Ok(TaskImportOutcome::Imported(task))
    }
}

impl TaskStore for FilesTaskStore {
    fn create(&self, task: NewTask) -> BoxFuture<'_, TaskResult<Task>> {
        async move {
            let _thread_guard = self
                .mutation_lock
                .lock()
                .map_err(|error| TaskError::InvalidFile(error.to_string()))?;
            let _file_guard = self.acquire_cross_process_lock()?;
            let now = Utc::now();
            let id = match task.id {
                Some(explicit) => {
                    let canonical = canonicalize_task_id(&explicit)?;
                    if self.find_path(&canonical)?.is_some() {
                        return Err(TaskError::InvalidFile(format!(
                            "task already exists: {canonical}"
                        )));
                    }
                    self.reserve_id(&canonical)?
                }
                None => self.mint_next_local_id_locked()?,
            };
            let task = Task {
                id,
                title: task.title,
                description: task.description,
                role: task.role,
                status: TaskStatus::Todo,
                kind: task.kind,
                blockers: task.blockers,
                children: task.children,
                claimed_by: None,
                verifier_names: task.verifier_names,
                created_at: now,
                updated_at: now,
                extra: BTreeMap::new(),
            };
            let path = self.task_path(TaskStatus::Todo, &task.id)?;
            publish_file_no_clobber(&path, render_task(&task)?.as_bytes())?;
            Ok(task)
        }
        .boxed()
    }

    fn claim(&self, request: ClaimRequest) -> BoxFuture<'_, TaskResult<Option<Task>>> {
        async move {
            let _thread_guard = self
                .mutation_lock
                .lock()
                .map_err(|error| TaskError::InvalidFile(error.to_string()))?;
            let _file_guard = self.acquire_cross_process_lock()?;
            let requested_id = request
                .task_id
                .as_deref()
                .map(canonicalize_task_id)
                .transpose()?;
            let tasks = self.list_blocking()?;
            let candidate = tasks
                .iter()
                .filter(|task| {
                    requested_id.as_deref().is_none_or(|id| {
                        canonicalize_task_id(&task.id).is_ok_and(|tid| tid == id)
                            || task.id.as_str() == id
                    })
                })
                .find(|task| task.is_dispatch_eligible(&tasks))
                .cloned();
            let Some(mut task) = candidate else {
                return Ok(None);
            };
            let Some((_, old_path)) = self.find_path(&task.id)? else {
                return Ok(None);
            };
            let new_path = self.moved_path(TaskStatus::Doing, &old_path, &task.id)?;
            task.status = TaskStatus::Doing;
            task.claimed_by = Some(request.claimant);
            task.updated_at = Utc::now();
            let payload = render_task(&task)?;

            if old_path == new_path {
                replace_file_atomic(&new_path, payload.as_bytes())?;
            } else {
                // No-clobber link(2) publication: fails closed on EEXIST instead of overwriting.
                publish_file_no_clobber(&new_path, payload.as_bytes())?;
                match std::fs::remove_file(&old_path) {
                    Ok(()) => {
                        if let Some(old_parent) = old_path.parent() {
                            sync_dir(old_parent)?;
                        }
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                    Err(error) => return Err(TaskError::Io(error)),
                }
            }
            Ok(Some(task))
        }
        .boxed()
    }

    fn transition(&self, transition: TransitionTask) -> BoxFuture<'_, TaskResult<Task>> {
        async move {
            let _thread_guard = self
                .mutation_lock
                .lock()
                .map_err(|error| TaskError::InvalidFile(error.to_string()))?;
            let _file_guard = self.acquire_cross_process_lock()?;
            let Some((old_status, old_path)) = self.find_path(&transition.id)? else {
                return Err(TaskError::NotFound(transition.id));
            };
            let mut task = Self::read_task_at(&old_path)?;
            task.status = transition.status;
            task.updated_at = Utc::now();
            let new_path = self.moved_path(task.status, &old_path, &task.id)?;
            let payload = render_task(&task)?;

            if old_status == task.status {
                replace_file_atomic(&new_path, payload.as_bytes())?;
            } else {
                // No-clobber link(2) publication: fails closed on EEXIST instead of overwriting.
                publish_file_no_clobber(&new_path, payload.as_bytes())?;
                match std::fs::remove_file(&old_path) {
                    Ok(()) => {
                        if let Some(old_parent) = old_path.parent() {
                            sync_dir(old_parent)?;
                        }
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                    Err(error) => return Err(TaskError::Io(error)),
                }
            }
            Ok(task)
        }
        .boxed()
    }

    fn get(&self, id: &str) -> BoxFuture<'_, TaskResult<Option<Task>>> {
        let id = id.to_string();
        async move {
            let Some((_, path)) = self.find_path(&id)? else {
                return Ok(None);
            };
            Self::read_task_at(&path).map(Some)
        }
        .boxed()
    }

    fn list(&self) -> BoxFuture<'_, TaskResult<Vec<Task>>> {
        async move { self.list_blocking() }.boxed()
    }

    fn find(&self, query: &str) -> BoxFuture<'_, TaskResult<Vec<Task>>> {
        let query = query.to_ascii_lowercase();
        async move {
            let mut tasks = self
                .list_blocking()?
                .into_iter()
                .filter(|task| {
                    format!("{} {} {}", task.id, task.title, task.description)
                        .to_ascii_lowercase()
                        .contains(&query)
                })
                .collect::<Vec<_>>();
            tasks.sort_by_key(|task| task.updated_at);
            tasks.reverse();
            Ok(tasks)
        }
        .boxed()
    }
}

impl FilesTaskStore {
    fn list_blocking(&self) -> TaskResult<Vec<Task>> {
        self.ensure_dirs()?;
        let mut tasks = Vec::new();
        for status in Self::STATUSES {
            let dir = self.status_dir(status);
            for entry in std::fs::read_dir(dir)? {
                let path = entry?.path();
                if path.extension().is_some_and(|extension| extension == "md") {
                    tasks.push(Self::read_task_at(&path)?);
                }
            }
        }
        tasks.sort_by(|left, right| left.id.cmp(&right.id));
        Ok(tasks)
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct TaskHeader {
    #[serde(rename = "type")]
    kind_name: String,
    id: String,
    title: String,
    role: artesian_core::Role,
    status: TaskStatus,
    kind: TaskKind,
    blockers: Vec<String>,
    children: Vec<String>,
    claimed_by: Option<String>,
    verifier_names: Vec<String>,
    created_at: DateTime<Utc>,
    updated_at: DateTime<Utc>,
    #[serde(flatten)]
    unknown: BTreeMap<String, serde_yaml::Value>,
}

fn render_task(task: &Task) -> TaskResult<String> {
    let header = TaskHeader {
        kind_name: "task".to_string(),
        id: task.id.clone(),
        title: task.title.clone(),
        role: task.role,
        status: task.status,
        kind: task.kind,
        blockers: task.blockers.clone(),
        children: task.children.clone(),
        claimed_by: task.claimed_by.clone(),
        verifier_names: task.verifier_names.clone(),
        created_at: task.created_at,
        updated_at: task.updated_at,
        unknown: task.extra.clone(),
    };
    Ok(format!(
        "---\n{}---\n\n{}\n",
        serde_yaml::to_string(&header)?,
        task.description
    ))
}

fn parse_task(text: &str) -> TaskResult<Task> {
    let rest = text
        .strip_prefix("---\n")
        .ok_or_else(|| TaskError::InvalidFile("missing task front matter".to_string()))?;
    let (header, body) = rest
        .split_once("\n---\n")
        .ok_or_else(|| TaskError::InvalidFile("unterminated task front matter".to_string()))?;
    let header: TaskHeader = serde_yaml::from_str(header)?;
    if !header.kind_name.eq_ignore_ascii_case("task") {
        return Err(TaskError::InvalidFile(format!(
            "unsupported headwater type: {}",
            header.kind_name
        )));
    }
    Ok(Task {
        id: header.id,
        title: header.title,
        description: body.trim().to_string(),
        role: header.role,
        status: header.status,
        kind: header.kind,
        blockers: header.blockers,
        children: header.children,
        claimed_by: header.claimed_by,
        verifier_names: header.verifier_names,
        created_at: header.created_at,
        updated_at: header.updated_at,
        extra: header.unknown,
    })
}

fn inferred_task_from_markdown(path: &Path, text: &str) -> TaskResult<Task> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(TaskError::InvalidFile(
            "empty task-like markdown".to_string(),
        ));
    }
    let now = Utc::now();
    let title = first_heading(trimmed)
        .or_else(|| {
            path.file_stem()
                .and_then(|stem| stem.to_str())
                .map(humanize_stem)
        })
        .unwrap_or_else(|| "Imported task".to_string());
    let status = status_from_path(path).unwrap_or(TaskStatus::Todo);
    Ok(Task {
        id: stable_imported_task_id(trimmed),
        title,
        description: trimmed.to_string(),
        role: artesian_core::Role::Worker,
        status,
        kind: TaskKind::Primitive,
        blockers: Vec::new(),
        children: Vec::new(),
        claimed_by: None,
        verifier_names: Vec::new(),
        created_at: now,
        updated_at: now,
        extra: BTreeMap::new(),
    })
}

fn first_heading(text: &str) -> Option<String> {
    text.lines().find_map(|line| {
        line.strip_prefix("# ")
            .map(str::trim)
            .filter(|title| !title.is_empty())
            .map(str::to_string)
    })
}

fn humanize_stem(stem: &str) -> String {
    stem.replace(['-', '_'], " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn status_from_path(path: &Path) -> Option<TaskStatus> {
    path.components().find_map(|component| {
        let name = component.as_os_str().to_string_lossy().to_ascii_lowercase();
        match name.as_str() {
            "todo" => Some(TaskStatus::Todo),
            "doing" => Some(TaskStatus::Doing),
            "done" => Some(TaskStatus::Done),
            "blocked" => Some(TaskStatus::Blocked),
            _ => None,
        }
    })
}

fn stable_imported_task_id(text: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(text.as_bytes());
    let digest = format!("{:x}", hasher.finalize());
    format!("task-{}", &digest[..12])
}
