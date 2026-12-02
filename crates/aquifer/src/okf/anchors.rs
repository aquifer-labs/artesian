// SPDX-License-Identifier: Apache-2.0

use std::{
    io::{BufRead, BufReader, ErrorKind},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use cap_std::fs::Dir;
use chrono::Utc;
use sha2::{Digest, Sha256};

use super::disk;
use crate::{
    MemoryResult, SessionAnchor, SessionKey,
    anchor::{
        LEGACY_LOG_HEADER, anchor_matches, latest_attached_anchor, parse_anchor_at_start,
        render_anchor,
    },
};

pub(crate) const STATE_DIR: &str = ".artesian-okf-anchors";
const ARCHIVE_PREFIX: &str = ".artesian-okf-legacy-";
const LEGACY_LOGS: [&str; 2] = ["log.md", "memory/log.md"];
static ARCHIVE_ID: AtomicU64 = AtomicU64::new(0);

pub(crate) fn read(root: &Path, key: &SessionKey) -> MemoryResult<Option<SessionAnchor>> {
    let Some(dir) = disk::open_root(root, false)? else {
        return Ok(None);
    };
    disk::consistent_read(Some(&dir), || {
        if let Some(state) = state_dir(&dir, false)? {
            let path = current_path(key);
            if let Some(text) = original(&state, &path)? {
                return read_current(&text, &path, key).map(Some);
            }
        }

        let mut latest = None;
        for path in LEGACY_LOGS.map(Path::new) {
            let Some(text) = visible_log(&dir, path, false)? else {
                continue;
            };
            let anchor = if has_frontmatter(text.as_bytes()) {
                last_matching(owned_legacy(&text, path)?, key)
            } else {
                latest_attached_anchor(&text, key)
            };
            if let Some(anchor) = anchor {
                keep_latest(&mut latest, anchor);
            }
        }
        for entry in dir.entries()? {
            let entry = entry?;
            if !entry
                .file_name()
                .as_encoded_bytes()
                .starts_with(ARCHIVE_PREFIX.as_bytes())
                || !entry.file_type()?.is_dir()
            {
                continue;
            }
            let archived = PathBuf::from(entry.file_name()).join("log.md");
            if let Some(text) = original(&dir, &archived)?
                && let Ok(anchors) = generated_anchors(&text)
                && let Some(anchor) = last_matching(anchors, key)
            {
                keep_latest(&mut latest, anchor);
            }
        }
        Ok(latest)
    })
}

pub(crate) fn write(root: &Path, mut anchor: SessionAnchor) -> MemoryResult<SessionAnchor> {
    let dir = disk::open_root(root, true)?.expect("OKF writer creates its bundle root");
    let _guard = disk::lock(&dir)?;
    let default_key = SessionKey::default_session();
    let key = anchor.session.as_ref().unwrap_or(&default_key);
    let state = state_dir(&dir, true)?.expect("OKF writer creates its anchor directory");
    let path = current_path(key);
    let previous = original(&state, &path)?;
    if let Some(text) = &previous {
        read_current(text, &path, key)?;
    }

    // Validate both legacy slots before moving either. Plain OKF logs remain readable in place.
    let mut legacy = Vec::new();
    for path in LEGACY_LOGS.map(Path::new) {
        if let Some(text) = visible_log(&dir, path, true)? {
            owned_legacy(&text, path)?;
            legacy.push((path, text));
        }
    }
    for (path, text) in legacy {
        archive(&dir, path, &text)?;
    }

    anchor.updated_at = Utc::now();
    let text = serde_json::to_string(&anchor)?;
    disk::publish(&state, &path, &text, previous.as_deref())?;
    Ok(anchor)
}

fn state_dir(root: &Dir, create: bool) -> MemoryResult<Option<Dir>> {
    match root.symlink_metadata(STATE_DIR) {
        Ok(meta) if !meta.is_dir() => {
            return Err(disk::invalid(format!("{STATE_DIR} must be a directory")));
        }
        Ok(_) => (),
        Err(error) if error.kind() == ErrorKind::NotFound && create => {
            root.create_dir(STATE_DIR)?
        }
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    }
    Ok(Some(root.open_dir(STATE_DIR)?))
}

fn current_path(key: &SessionKey) -> PathBuf {
    let mut digest = Sha256::new();
    for field in [&key.user_id, &key.session_id, &key.task_id] {
        digest.update((field.len() as u64).to_be_bytes());
        digest.update(field.as_bytes());
    }
    PathBuf::from(format!("session-{:x}.json", digest.finalize()))
}

fn read_current(text: &str, path: &Path, key: &SessionKey) -> MemoryResult<SessionAnchor> {
    let anchor = serde_json::from_str(text)
        .map_err(|error| disk::invalid(format!("{STATE_DIR}/{}: {error}", path.display())))?;
    if !anchor_matches(&anchor, key) {
        return Err(disk::invalid(format!(
            "{STATE_DIR}/{} belongs to a different session",
            path.display()
        )));
    }
    Ok(anchor)
}

fn original(dir: &Dir, path: &Path) -> MemoryResult<Option<String>> {
    disk::original(dir, path, usize::MAX - 1)
}

fn visible_log(root: &Dir, path: &Path, frontmatter_only: bool) -> MemoryResult<Option<String>> {
    // The scanner reserves the exact spelling. On a case-insensitive volume a
    // distinct concept such as Log.md must not be interpreted as runtime state.
    let parent = path.parent().unwrap_or(Path::new(""));
    let directory = if parent.as_os_str().is_empty() {
        root.try_clone()?
    } else {
        let Some(entry) = exact_entry(root, parent.as_os_str())? else {
            return Ok(None);
        };
        if !entry.file_type()?.is_dir() {
            return Ok(None);
        }
        root.open_dir(parent)?
    };
    let Some(entry) = exact_entry(&directory, "log.md".as_ref())? else {
        return Ok(None);
    };
    if !entry.file_type()?.is_file() {
        return Ok(None);
    }
    let mut reader = BufReader::new(disk::open_regular(&directory, Path::new("log.md"))?);
    if frontmatter_only && !has_frontmatter(reader.fill_buf()?) {
        return Ok(None);
    }
    disk::read_utf8(reader, path, usize::MAX - 1).map(Some)
}

fn exact_entry(dir: &Dir, name: &std::ffi::OsStr) -> MemoryResult<Option<cap_std::fs::DirEntry>> {
    for entry in dir.entries()? {
        let entry = entry?;
        if entry.file_name() == name {
            return Ok(Some(entry));
        }
    }
    Ok(None)
}

fn has_frontmatter(bytes: &[u8]) -> bool {
    bytes.starts_with(b"---\n") || bytes.starts_with(b"---\r\n")
}

fn owned_legacy(text: &str, path: &Path) -> MemoryResult<Vec<SessionAnchor>> {
    generated_anchors(text).map_err(|_| disk::invalid(format!(
        "{} has frontmatter and is not an unmodified Artesian anchor log. Preserve a copy and resolve the log's frontmatter before retrying",
        path.display()
    )))
}

fn last_matching(anchors: Vec<SessionAnchor>, key: &SessionKey) -> Option<SessionAnchor> {
    anchors
        .into_iter()
        .rev()
        .find(|anchor| anchor_matches(anchor, key))
}

fn keep_latest(latest: &mut Option<SessionAnchor>, anchor: SessionAnchor) {
    if latest
        .as_ref()
        .is_none_or(|current| anchor.updated_at > current.updated_at)
    {
        *latest = Some(anchor);
    }
}

fn generated_anchors(text: &str) -> MemoryResult<Vec<SessionAnchor>> {
    let invalid = || disk::invalid("unexpected content in an Artesian anchor log");
    let mut rest = text.strip_prefix(LEGACY_LOG_HEADER).ok_or_else(invalid)?;
    let mut anchors = Vec::new();
    while !rest.is_empty() {
        let (anchor, unread) = parse_anchor_at_start(rest.strip_prefix('\n').ok_or_else(invalid)?)?;
        let remaining = unread.strip_prefix('\n').ok_or_else(invalid)?;
        // A matching header alone does not establish that the rest belongs to Artesian.
        if rest[..rest.len() - remaining.len()] != render_anchor(&anchor)? {
            return Err(invalid());
        }
        anchors.push(anchor);
        rest = remaining;
    }
    Ok(anchors)
}

fn archive(root: &Dir, source: &Path, expected: &str) -> MemoryResult<()> {
    // Reserve a new destination directory so the rename cannot replace an existing archive.
    let name = loop {
        let name = format!(
            "{ARCHIVE_PREFIX}{}-{}",
            std::process::id(),
            ARCHIVE_ID.fetch_add(1, Ordering::Relaxed),
        );
        match root.create_dir(&name) {
            Ok(()) => break name,
            Err(error) if error.kind() == ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error.into()),
        }
    };
    let archive = root.open_dir(&name)?;
    let archived = Path::new("log.md");
    root.rename(source, &archive, archived)?;
    if matches!(original(&archive, archived), Ok(Some(text)) if text == expected) {
        return Ok(());
    }

    // A non-cooperating writer could replace the source after inspection. Restore
    // its entry only if the visible name is free, and keep the moved bytes either way.
    let _ = archive.hard_link(archived, root, source);
    Err(disk::invalid(format!(
        "{} changed during archival; the moved file is preserved at {name}/log.md",
        source.display()
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anchor_names_keep_component_boundaries() {
        let first = SessionKey::new(Some("sample\0two".into()), Some("three".into()), None);
        let second = SessionKey::new(Some("sample".into()), Some("two\0three".into()), None);
        assert_ne!(current_path(&first), current_path(&second));
    }
}
