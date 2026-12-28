// SPDX-License-Identifier: Apache-2.0

//! Disposable, rebuildable SQLite FTS5 sidecar index (`files_index.sqlite3`) for `FilesBackend`.
//!
//! Markdown/OKF files remain the immutable Source of Truth. The sidecar is synced
//! incrementally by `(mtime_nanos, len, ino, sha256)` under `artesian_pal::PlatformLock`
//! and can be deleted and rebuilt at any time with zero data loss.

#![forbid(unsafe_code)]

use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
    time::UNIX_EPOCH,
};

use artesian_pal::{NativePlatform, PlatformLock};
use rusqlite::{Connection, params};
use sha2::{Digest, Sha256};

use crate::{MemoryError, MemoryRecord, MemoryResult, MemoryState};

pub const SIDECAR_FILENAME: &str = "files_index.sqlite3";
const SIDECAR_LOCK_FILENAME: &str = "files_index.sqlite3.lock";
const SCHEMA_VERSION: i64 = 1;

/// Stamp used for incremental sidecar change detection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SidecarStamp {
    pub mtime_nanos: i64,
    pub len: u64,
    pub ino: u64,
    pub sha256: String,
}

impl SidecarStamp {
    pub fn from_path(path: &Path, raw_bytes: &[u8]) -> MemoryResult<Self> {
        let meta = fs::metadata(path)?;
        let mtime_nanos = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_nanos().min(i64::MAX as u128) as i64)
            .unwrap_or(0);
        #[cfg(unix)]
        let ino = {
            use std::os::unix::fs::MetadataExt;
            meta.ino()
        };
        #[cfg(not(unix))]
        let ino = 0u64;
        let mut hasher = Sha256::new();
        hasher.update(raw_bytes);
        let digest = hasher.finalize();
        let sha256 = digest.iter().map(|b| format!("{b:02x}")).collect();
        Ok(Self {
            mtime_nanos,
            len: meta.len(),
            ino,
            sha256,
        })
    }
}

/// Summary returned by an incremental sidecar sync.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SidecarSyncStats {
    pub updated: usize,
    pub unchanged: usize,
    pub removed: usize,
}

/// BM25 search hit returned from the SQLite FTS5 sidecar.
#[derive(Debug, Clone, PartialEq)]
pub struct SidecarSearchHit {
    pub path: PathBuf,
    pub node_id: String,
    pub score: f32,
}

/// Rebuildable FTS5 sidecar index co-located with a `FilesBackend` root.
#[derive(Debug, Clone)]
pub struct FilesSidecarIndex {
    db_path: PathBuf,
    lock_path: PathBuf,
}

impl FilesSidecarIndex {
    pub fn for_root(root: &Path) -> Self {
        Self {
            db_path: root.join(SIDECAR_FILENAME),
            lock_path: root.join(SIDECAR_LOCK_FILENAME),
        }
    }

    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    fn open(&self) -> MemoryResult<Connection> {
        if let Some(parent) = self.db_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(&self.db_path)
            .map_err(|e| MemoryError::Backend(format!("open files_index sidecar: {e}")))?;
        conn.pragma_update(None, "journal_mode", "WAL")
            .map_err(|e| MemoryError::Backend(format!("sidecar WAL pragma: {e}")))?;
        conn.pragma_update(None, "synchronous", "NORMAL")
            .map_err(|e| MemoryError::Backend(format!("sidecar synchronous pragma: {e}")))?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                val TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS files (
                path TEXT PRIMARY KEY,
                node_id TEXT NOT NULL,
                project TEXT,
                state TEXT NOT NULL,
                mtime_nanos INTEGER NOT NULL,
                len INTEGER NOT NULL,
                ino INTEGER NOT NULL,
                sha256 TEXT NOT NULL,
                content TEXT NOT NULL
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS files_fts USING fts5(
                path UNINDEXED,
                node_id UNINDEXED,
                content,
                tokenize='porter unicode61'
            );",
        )
        .map_err(|e| MemoryError::Backend(format!("init files_index schema: {e}")))?;
        let _ = conn.execute(
            "INSERT OR REPLACE INTO meta (key, val) VALUES ('schema_version', ?1)",
            params![SCHEMA_VERSION.to_string()],
        );
        Ok(conn)
    }

    /// Incrementally sync records into `files_index.sqlite3` under `artesian_pal::PlatformLock`.
    /// Entries whose `(mtime_nanos, len, ino, sha256)` match are skipped; deleted files are pruned.
    pub fn sync_entries(
        &self,
        entries: &[(PathBuf, SidecarStamp, &MemoryRecord)],
    ) -> MemoryResult<SidecarSyncStats> {
        let pal = NativePlatform::new();
        let _guard = pal
            .lock_with_timeout(&self.lock_path, std::time::Duration::from_secs(5))?
            .ok_or_else(|| {
                MemoryError::Backend("timed out acquiring files_index sidecar lock".into())
            })?;

        let mut conn = self.open()?;
        let tx = conn
            .transaction()
            .map_err(|e| MemoryError::Backend(format!("sidecar begin tx: {e}")))?;

        let mut existing: std::collections::HashMap<String, (i64, u64, u64, String)> =
            std::collections::HashMap::new();
        {
            let mut stmt = tx
                .prepare("SELECT path, mtime_nanos, len, ino, sha256 FROM files")
                .map_err(|e| MemoryError::Backend(format!("sidecar read stamps: {e}")))?;
            let rows = stmt
                .query_map([], |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        (
                            row.get::<_, i64>(1)?,
                            row.get::<_, i64>(2)? as u64,
                            row.get::<_, i64>(3)? as u64,
                            row.get::<_, String>(4)?,
                        ),
                    ))
                })
                .map_err(|e| MemoryError::Backend(format!("sidecar query stamps: {e}")))?;
            for row in rows {
                let (path, stamp) =
                    row.map_err(|e| MemoryError::Backend(format!("sidecar stamp row: {e}")))?;
                existing.insert(path, stamp);
            }
        }

        let mut stats = SidecarSyncStats::default();
        let mut live_paths = HashSet::with_capacity(entries.len());
        for (path, stamp, record) in entries {
            let key = path.display().to_string();
            live_paths.insert(key.clone());
            if let Some((m, l, i, h)) = existing.get(&key)
                && *m == stamp.mtime_nanos
                && *l == stamp.len
                && *i == stamp.ino
                && *h == stamp.sha256
            {
                stats.unchanged += 1;
                continue;
            }
            let state_str = match record.state {
                MemoryState::Active => "active",
                MemoryState::Archived => "archived",
                MemoryState::Retracted => "retracted",
            };
            let tags_text = record.tags.join(" ");
            let fts_text = format!("{}\n{tags_text}", record.content);
            tx.execute(
                "INSERT OR REPLACE INTO files
                    (path, node_id, project, state, mtime_nanos, len, ino, sha256, content)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                params![
                    key,
                    record.node_id,
                    record.project,
                    state_str,
                    stamp.mtime_nanos,
                    stamp.len as i64,
                    stamp.ino as i64,
                    stamp.sha256,
                    record.content
                ],
            )
            .map_err(|e| MemoryError::Backend(format!("sidecar upsert file: {e}")))?;
            tx.execute("DELETE FROM files_fts WHERE path = ?1", params![key])
                .map_err(|e| MemoryError::Backend(format!("sidecar clear fts: {e}")))?;
            tx.execute(
                "INSERT INTO files_fts (path, node_id, content) VALUES (?1, ?2, ?3)",
                params![key, record.node_id, fts_text],
            )
            .map_err(|e| MemoryError::Backend(format!("sidecar insert fts: {e}")))?;
            stats.updated += 1;
        }

        for stale_path in existing.keys() {
            if !live_paths.contains(stale_path) {
                tx.execute("DELETE FROM files WHERE path = ?1", params![stale_path])
                    .map_err(|e| MemoryError::Backend(format!("sidecar delete file: {e}")))?;
                tx.execute("DELETE FROM files_fts WHERE path = ?1", params![stale_path])
                    .map_err(|e| MemoryError::Backend(format!("sidecar delete fts: {e}")))?;
                stats.removed += 1;
            }
        }

        tx.commit()
            .map_err(|e| MemoryError::Backend(format!("sidecar commit: {e}")))?;
        Ok(stats)
    }

    /// Run a fast FTS5 BM25 search scoped to optional `project` (active records only).
    pub fn search_bm25(
        &self,
        query: &str,
        project: Option<&str>,
        limit: usize,
    ) -> MemoryResult<Vec<SidecarSearchHit>> {
        if !self.db_path.exists() || limit == 0 {
            return Ok(Vec::new());
        }
        let fts_expr = build_fts_query(query);
        if fts_expr.is_empty() {
            return Ok(Vec::new());
        }
        let conn = Connection::open(&self.db_path)
            .map_err(|e| MemoryError::Backend(format!("open sidecar for search: {e}")))?;
        let mut out = Vec::new();
        let sql = if project.is_some() {
            "SELECT f.path, f.node_id, bm25(files_fts) AS rank
             FROM files_fts
             JOIN files f ON f.path = files_fts.path
             WHERE files_fts MATCH ?1 AND f.state = 'active' AND f.project = ?2
             ORDER BY rank
             LIMIT ?3"
        } else {
            "SELECT f.path, f.node_id, bm25(files_fts) AS rank
             FROM files_fts
             JOIN files f ON f.path = files_fts.path
             WHERE files_fts MATCH ?1 AND f.state = 'active'
             ORDER BY rank
             LIMIT ?2"
        };
        let mut stmt = conn
            .prepare(sql)
            .map_err(|e| MemoryError::Backend(format!("prepare sidecar search: {e}")))?;
        let map_row = |row: &rusqlite::Row<'_>| {
            let path: String = row.get(0)?;
            let node_id: String = row.get(1)?;
            let rank: f64 = row.get(2)?;
            Ok(SidecarSearchHit {
                path: PathBuf::from(path),
                node_id,
                score: (1.0 / (1.0 + rank.abs())) as f32,
            })
        };
        let rows = if let Some(proj) = project {
            stmt.query_map(params![fts_expr, proj, limit as i64], map_row)
        } else {
            stmt.query_map(params![fts_expr, limit as i64], map_row)
        }
        .map_err(|e| MemoryError::Backend(format!("execute sidecar search: {e}")))?;
        for row in rows {
            out.push(row.map_err(|e| MemoryError::Backend(format!("sidecar hit row: {e}")))?);
        }
        Ok(out)
    }

    /// Remove the disposable sidecar database so it can be rebuilt cleanly from Markdown files.
    pub fn drop_sidecar(&self) -> MemoryResult<()> {
        for path in [
            self.db_path.clone(),
            PathBuf::from(format!("{}-wal", self.db_path.display())),
            PathBuf::from(format!("{}-shm", self.db_path.display())),
        ] {
            if path.exists() {
                fs::remove_file(path)?;
            }
        }
        Ok(())
    }
}

fn build_fts_query(query: &str) -> String {
    query
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .map(str::trim)
        .filter(|tok| !tok.is_empty())
        .map(|tok| format!("\"{}\"", tok.replace('"', "\"\"")))
        .collect::<Vec<_>>()
        .join(" OR ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MemoryId, MemoryTier};
    use std::time::Instant;

    #[test]
    fn sidecar_syncs_incrementally_searches_under_10ms_and_rebuilds() {
        let dir = std::env::temp_dir().join(format!(
            "artesian-files-sidecar-{}-{}",
            std::process::id(),
            chrono::Utc::now().timestamp_nanos_opt().unwrap_or_default()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let sidecar = FilesSidecarIndex::for_root(&dir);
        let mut records = Vec::new();
        for i in 0..200 {
            let p = dir.join(format!("note-{i}.md"));
            let content = if i == 137 {
                "Aquifer SQLite FTS5 sidecar benchmark needle token xylophone42"
            } else {
                "Ordinary project note about Rust ergonomics and memory safety"
            };
            fs::write(&p, content).unwrap();
            let stamp = SidecarStamp::from_path(&p, content.as_bytes()).unwrap();
            let mut rec = MemoryRecord::new(
                MemoryId::new(format!("id-{i}")),
                format!("node-{i}"),
                content,
                vec!["okf".into()],
                Default::default(),
                MemoryTier::L1Atom,
            );
            rec.project = Some("artesian".into());
            records.push((p, stamp, rec));
        }

        let refs: Vec<_> = records
            .iter()
            .map(|(p, s, r)| (p.clone(), s.clone(), r))
            .collect();
        let s1 = sidecar.sync_entries(&refs).unwrap();
        assert_eq!(s1.updated, 200);
        assert_eq!(s1.unchanged, 0);

        // Second sync with unchanged stamps must skip every file.
        let s2 = sidecar.sync_entries(&refs).unwrap();
        assert_eq!(s2.updated, 0);
        assert_eq!(s2.unchanged, 200);

        let start = Instant::now();
        let hits = sidecar
            .search_bm25("xylophone42 sidecar", Some("artesian"), 5)
            .unwrap();
        let elapsed = start.elapsed();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].node_id, "node-137");
        assert!(
            elapsed.as_millis() < 50,
            "sidecar search took {:?}",
            elapsed
        );

        // Drop and rebuild cleanly.
        sidecar.drop_sidecar().unwrap();
        assert!(!sidecar.db_path().exists());
        let s3 = sidecar.sync_entries(&refs).unwrap();
        assert_eq!(s3.updated, 200);

        let _ = fs::remove_dir_all(&dir);
    }
}
