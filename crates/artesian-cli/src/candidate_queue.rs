// SPDX-License-Identifier: Apache-2.0

//! Scope-bound, secret-hardened JSONL candidate queue for hook-captured learnings.
//!
//! Hard rule: hooks NEVER auto-dump raw transcripts into Qdrant LTM. Salient
//! candidates land in `~/.artesian/candidates/<sha256(collection+"\0"+project+"\0"+boundary_id)[:16]>.jsonl`
//! (honoring `$ARTESIAN_STATS_DIR` then `$XDG_STATE_HOME`), with dir mode `0700`,
//! file mode `0600`, exclusive lockfile, atomic temp-write rename, fail-closed
//! secret dropping, ring/size/TTL caps (`200` entries, `512 KiB`, `14d`),
//! `(scope_hash, content_hash)` deduplication, and an idempotent drain cursor.

use std::{
    collections::HashSet,
    env,
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
};

use anyhow::{Context, Result};
use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::hook_filters::{SalienceKind, detect_salience, strip_host_prompt_wrappers};

pub(crate) const MAX_QUEUE_ENTRIES: usize = 200;
pub(crate) const MAX_QUEUE_BYTES: usize = 512 * 1024;
pub(crate) const QUEUE_TTL_DAYS: i64 = 14;
pub(crate) const MAX_CANDIDATE_CHARS: usize = 1500;

/// Scope tuple that isolates candidate queues across collections, projects, and boundaries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct QueueScope {
    pub(crate) collection: String,
    pub(crate) project: String,
    pub(crate) boundary_id: String,
}

impl QueueScope {
    pub(crate) fn new(
        collection: impl Into<String>,
        project: impl Into<String>,
        boundary_id: impl Into<String>,
    ) -> Self {
        Self {
            collection: collection.into(),
            project: project.into(),
            boundary_id: boundary_id.into(),
        }
    }

    /// First 16 lowercase hex chars of `sha256(collection + "\0" + project + "\0" + boundary_id)`.
    pub(crate) fn hash(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(self.collection.as_bytes());
        hasher.update([0u8]);
        hasher.update(self.project.as_bytes());
        hasher.update([0u8]);
        hasher.update(self.boundary_id.as_bytes());
        let digest = format!("{:x}", hasher.finalize());
        digest[..16].to_string()
    }
}

/// Persisted JSONL record in the scoped candidate queue.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct CandidateEntry {
    pub(crate) seq: u64,
    pub(crate) id: String,
    pub(crate) scope_hash: String,
    pub(crate) content_hash: String,
    pub(crate) collection: String,
    pub(crate) project: String,
    pub(crate) boundary_id: String,
    pub(crate) harness: String,
    pub(crate) event: String,
    pub(crate) kind: String,
    pub(crate) content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) session_id: Option<String>,
    pub(crate) created_at: DateTime<Utc>,
}

/// Outcome of attempting to enqueue a candidate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum EnqueueOutcome {
    Enqueued(Box<CandidateEntry>),
    Duplicate,
    DroppedSecret(String),
    DroppedNotSalient,
}

/// Resolve the base Artesian state directory:
/// `$ARTESIAN_STATS_DIR` -> `$XDG_STATE_HOME/artesian` -> `~/.artesian`.
pub(crate) fn resolve_queue_dir() -> Result<PathBuf> {
    if let Some(dir) = env::var_os("ARTESIAN_STATS_DIR")
        && !dir.is_empty()
    {
        return Ok(PathBuf::from(dir).join("candidates"));
    }
    if let Some(xdg) = env::var_os("XDG_STATE_HOME")
        && !xdg.is_empty()
    {
        return Ok(PathBuf::from(xdg).join("artesian").join("candidates"));
    }
    let home = env::var_os("HOME")
        .or_else(|| env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .context("could not resolve home directory for candidate queue")?;
    Ok(home.join(".artesian").join("candidates"))
}

pub(crate) fn queue_file_path(queue_dir: &Path, scope: &QueueScope) -> PathBuf {
    queue_dir.join(format!("{}.jsonl", scope.hash()))
}

fn lock_file_path(queue_dir: &Path, scope: &QueueScope) -> PathBuf {
    queue_dir.join(format!(".{}.lock", scope.hash()))
}

fn ensure_dir_0700(dir: &Path) -> Result<()> {
    if !dir.exists() {
        fs::create_dir_all(dir)
            .with_context(|| format!("create candidate queue dir {}", dir.display()))?;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(dir, fs::Permissions::from_mode(0o700))
            .with_context(|| format!("chmod 0700 {}", dir.display()))?;
    }
    Ok(())
}

fn set_file_0600(path: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o600))
            .with_context(|| format!("chmod 0600 {}", path.display()))?;
    }
    Ok(())
}

fn open_lock_file(queue_dir: &Path, scope: &QueueScope) -> Result<File> {
    ensure_dir_0700(queue_dir)?;
    let lock_path = lock_file_path(queue_dir, scope);
    let mut opts = OpenOptions::new();
    opts.create(true).read(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let file = opts
        .open(&lock_path)
        .with_context(|| format!("open queue lockfile {}", lock_path.display()))?;
    set_file_0600(&lock_path)?;
    fs2::FileExt::lock_exclusive(&file)
        .with_context(|| format!("acquire exclusive lock on {}", lock_path.display()))?;
    Ok(file)
}

fn write_file_atomic_0600(path: &Path, bytes: &[u8]) -> Result<()> {
    let dir = path
        .parent()
        .context("candidate queue file has no parent directory")?;
    ensure_dir_0700(dir)?;
    let tmp_name = format!(
        ".{}.{}.tmp",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("queue"),
        uuid_like_nonce()
    );
    let tmp_path = dir.join(tmp_name);
    let mut opts = OpenOptions::new();
    opts.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut tmp = opts
        .open(&tmp_path)
        .with_context(|| format!("create temp queue file {}", tmp_path.display()))?;
    if let Err(err) = tmp.write_all(bytes).and_then(|()| tmp.sync_all()) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err.into());
    }
    drop(tmp);
    set_file_0600(&tmp_path)?;
    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err.into());
    }
    set_file_0600(path)?;
    Ok(())
}

fn uuid_like_nonce() -> String {
    let mut hasher = Sha256::new();
    hasher.update(std::process::id().to_le_bytes());
    hasher.update(
        Utc::now()
            .timestamp_nanos_opt()
            .unwrap_or_default()
            .to_le_bytes(),
    );
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    hasher.update(n.to_le_bytes());
    format!("{:x}", hasher.finalize())[..12].to_string()
}

fn normalized_content_hash(content: &str) -> String {
    let normalized = content.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut hasher = Sha256::new();
    hasher.update(normalized.to_lowercase().as_bytes());
    format!("{:x}", hasher.finalize())[..32].to_string()
}

/// Detect definite or uncertain secrets before any candidate byte is persisted.
///
/// Returns `Some(reason)` when the ENTIRE candidate must be dropped (fail-closed).
pub(crate) fn detect_secret_or_uncertain(text: &str) -> Option<&'static str> {
    let lower = text.to_ascii_lowercase();

    // Private key blocks.
    if lower.contains("-----begin ") && lower.contains("private key-----") {
        return Some("private_key_block");
    }

    // URL with any embedded userinfo credentials (scheme://user:pass@host or scheme://token@host).
    if has_url_userinfo(text) {
        return Some("url_userinfo_credentials");
    }

    // Bearer / Basic authorization headers.
    if lower.contains("bearer ") || lower.contains("authorization: basic ") {
        return Some("auth_header");
    }

    // Sensitive key=value or key: value assignments.
    for line in text.lines() {
        let ll = line.to_ascii_lowercase();
        let has_key = [
            "password",
            "passwd",
            "api_key",
            "apikey",
            "api key",
            "client_secret",
            "access_key",
            "secret_key",
            "private_key",
            "auth_token",
            "access_token",
            "refresh_token",
            "x-api-key",
            "secret",
            "credential",
            "token",
        ]
        .iter()
        .any(|k| ll.contains(k));
        if has_key && (ll.contains('=') || ll.contains(':')) {
            // Check that there is a non-trivial value after `=` or `:`.
            let val = line
                .find('=')
                .or_else(|| line.find(':'))
                .map(|i| line[i + 1..].trim())
                .unwrap_or("");
            if !val.is_empty() && !matches!(val, "none" | "null" | "redacted" | "[redacted]") {
                return Some("secret_assignment");
            }
        }
    }

    // Token-level prefix and high-entropy checks.
    for raw_tok in text.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '"' | '\'' | ',' | ';' | '(' | ')' | '[' | ']' | '{' | '}'
            )
    }) {
        let tok = raw_tok.trim_matches(|c: char| matches!(c, '.' | '`' | '<' | '>'));
        if tok.is_empty() {
            continue;
        }
        if has_known_secret_prefix(tok) {
            return Some("known_secret_prefix");
        }
        if is_jwt_like(tok) {
            return Some("jwt_like_token");
        }
        if is_uncertain_high_entropy_token(tok) {
            return Some("uncertain_high_entropy_token");
        }
    }

    None
}

fn has_url_userinfo(text: &str) -> bool {
    let mut rest = text;
    while let Some(idx) = rest.find("://") {
        let before = &rest[..idx];
        let scheme_start = before
            .rfind(|c: char| !c.is_ascii_alphanumeric() && !matches!(c, '+' | '.' | '-'))
            .map_or(0, |i| {
                i + before[i..].chars().next().map_or(1, char::len_utf8)
            });
        let scheme = &before[scheme_start..];
        let valid_scheme = scheme
            .bytes()
            .next()
            .is_some_and(|b| b.is_ascii_alphabetic());
        let after = &rest[idx + 3..];
        if valid_scheme {
            let auth_end = after
                .find(|c: char| c.is_whitespace() || matches!(c, '/' | '?' | '#' | '"' | '\''))
                .unwrap_or(after.len());
            let authority = &after[..auth_end];
            if let Some(at) = authority.rfind('@')
                && !authority[..at].is_empty()
            {
                return true;
            }
        }
        rest = after;
    }
    false
}

fn has_known_secret_prefix(tok: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "sk-",
        "sk-ant-",
        "sk-proj-",
        "ghp_",
        "gho_",
        "ghu_",
        "ghs_",
        "ghr_",
        "github_pat_",
        "AKIA",
        "ASIA",
        "xoxb-",
        "xoxp-",
        "xoxa-",
        "xoxr-",
        "xoxs-",
        "AIza",
        "glpat-",
        "npm_",
        "pypi-",
        "hf_",
    ];
    PREFIXES
        .iter()
        .any(|p| tok.starts_with(p) && tok.len() >= p.len() + 8)
}

fn is_jwt_like(tok: &str) -> bool {
    if !tok.starts_with("eyJ") || tok.len() < 32 {
        return false;
    }
    tok.split('.').count() == 3
}

fn is_uncertain_high_entropy_token(tok: &str) -> bool {
    if tok.len() < 32 {
        return false;
    }
    // Skip ordinary file paths, URLs without userinfo, and snake/kebab identifiers.
    if tok.contains('/') && !tok.contains('+') && !tok.contains('=') {
        return false;
    }
    if tok.starts_with("http://") || tok.starts_with("https://") {
        return false;
    }
    if tok.contains('.')
        && tok
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
    {
        return false;
    }
    if !tok
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '+' | '/' | '='))
    {
        return false;
    }
    let has_upper = tok.chars().any(|c| c.is_ascii_uppercase());
    let has_lower = tok.chars().any(|c| c.is_ascii_lowercase());
    let has_digit = tok.chars().any(|c| c.is_ascii_digit());
    let is_long_hex = tok.len() >= 40 && tok.chars().all(|c| c.is_ascii_hexdigit());
    let distinct = tok.bytes().collect::<HashSet<_>>().len();
    // Require genuine mixed-class entropy (so plain English words/identifiers never trip).
    ((has_upper && has_lower && has_digit) || is_long_hex) && distinct >= 14
}

fn read_entries_unlocked(path: &Path) -> Vec<CandidateEntry> {
    let Ok(mut file) = File::open(path) else {
        return Vec::new();
    };
    let mut raw = String::new();
    if file.read_to_string(&mut raw).is_err() {
        return Vec::new();
    }
    raw.lines()
        .filter_map(|line| {
            let t = line.trim();
            if t.is_empty() {
                return None;
            }
            serde_json::from_str::<CandidateEntry>(t).ok()
        })
        .collect()
}

fn serialize_capped(entries: &mut Vec<CandidateEntry>, now: DateTime<Utc>) -> Vec<u8> {
    let cutoff = now - Duration::days(QUEUE_TTL_DAYS);
    entries.retain(|e| e.created_at >= cutoff);

    // Keep newest MAX_QUEUE_ENTRIES.
    if entries.len() > MAX_QUEUE_ENTRIES {
        let drop_count = entries.len() - MAX_QUEUE_ENTRIES;
        entries.drain(0..drop_count);
    }

    // Enforce MAX_QUEUE_BYTES by dropping oldest entries first.
    loop {
        let mut buf = Vec::new();
        for entry in entries.iter() {
            if let Ok(line) = serde_json::to_vec(entry) {
                buf.extend_from_slice(&line);
                buf.push(b'\n');
            }
        }
        if buf.len() <= MAX_QUEUE_BYTES || entries.is_empty() {
            return buf;
        }
        entries.remove(0);
    }
}

/// Enqueue a candidate if salient, secret-free (fail-closed), and non-duplicate within scope.
#[allow(clippy::too_many_arguments)]
pub(crate) fn enqueue_candidate(
    queue_dir: &Path,
    scope: &QueueScope,
    harness: &str,
    event: &str,
    raw_content: &str,
    session_id: Option<&str>,
    now: DateTime<Utc>,
    force_kind: Option<SalienceKind>,
) -> Result<EnqueueOutcome> {
    let cleaned = strip_host_prompt_wrappers(raw_content);
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return Ok(EnqueueOutcome::DroppedNotSalient);
    }
    // Fail-closed secret check must inspect the full untruncated input before slicing.
    if let Some(reason) = detect_secret_or_uncertain(trimmed) {
        return Ok(EnqueueOutcome::DroppedSecret(reason.to_string()));
    }
    let content: String = trimmed.chars().take(MAX_CANDIDATE_CHARS).collect();
    let kind = match force_kind {
        Some(k) => k,
        None => match detect_salience(&content) {
            Some(hit) => hit.kind,
            None => return Ok(EnqueueOutcome::DroppedNotSalient),
        },
    };

    let scope_hash = scope.hash();
    let content_hash = normalized_content_hash(&content);
    let path = queue_file_path(queue_dir, scope);

    let _lock = open_lock_file(queue_dir, scope)?;
    let mut entries = read_entries_unlocked(&path);
    let cutoff = now - Duration::days(QUEUE_TTL_DAYS);
    entries.retain(|e| e.created_at >= cutoff);

    if entries
        .iter()
        .any(|e| e.scope_hash == scope_hash && e.content_hash == content_hash)
    {
        return Ok(EnqueueOutcome::Duplicate);
    }

    let next_seq = entries
        .iter()
        .map(|e| e.seq)
        .max()
        .unwrap_or(0)
        .saturating_add(1);
    let entry = CandidateEntry {
        seq: next_seq,
        id: format!("cand-{scope_hash}-{next_seq}"),
        scope_hash,
        content_hash,
        collection: scope.collection.clone(),
        project: scope.project.clone(),
        boundary_id: scope.boundary_id.clone(),
        harness: harness.to_string(),
        event: event.to_string(),
        kind: kind.as_str().to_string(),
        content,
        session_id: session_id
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string),
        created_at: now,
    };
    entries.push(entry.clone());

    let serialized = serialize_capped(&mut entries, now);
    write_file_atomic_0600(&path, &serialized)?;
    Ok(EnqueueOutcome::Enqueued(Box::new(entry)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Clone, Default, Serialize, Deserialize)]
    struct DrainCursor {
        last_drained_seq: u64,
        updated_at: Option<DateTime<Utc>>,
    }

    fn cursor_file_path(queue_dir: &Path, scope: &QueueScope) -> PathBuf {
        queue_dir.join(format!("{}.cursor.json", scope.hash()))
    }

    /// Idempotently drain entries with `seq > last_drained_seq` for the given scope.
    fn drain_candidates(
        queue_dir: &Path,
        scope: &QueueScope,
        now: DateTime<Utc>,
    ) -> Result<Vec<CandidateEntry>> {
        let path = queue_file_path(queue_dir, scope);
        let cursor_path = cursor_file_path(queue_dir, scope);
        let _lock = open_lock_file(queue_dir, scope)?;

        let mut cursor: DrainCursor = fs::read_to_string(&cursor_path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();

        let cutoff = now - Duration::days(QUEUE_TTL_DAYS);
        let entries = read_entries_unlocked(&path);
        let drained: Vec<CandidateEntry> = entries
            .into_iter()
            .filter(|e| e.created_at >= cutoff && e.seq > cursor.last_drained_seq)
            .collect();

        if let Some(max_seq) = drained.iter().map(|e| e.seq).max() {
            cursor.last_drained_seq = max_seq;
            cursor.updated_at = Some(now);
            let bytes = serde_json::to_vec(&cursor)?;
            write_file_atomic_0600(&cursor_path, &bytes)?;
        }

        Ok(drained)
    }

    fn temp_dir(label: &str) -> PathBuf {
        let dir = env::temp_dir().join(format!(
            "artesian-cand-queue-{label}-{}-{}",
            std::process::id(),
            uuid_like_nonce()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn scope_hash_isolates_collection_project_and_boundary() {
        let s1 = QueueScope::new("col-a", "proj-1", "b1");
        let s2 = QueueScope::new("col-b", "proj-1", "b1");
        let s3 = QueueScope::new("col-a", "proj-2", "b1");
        let s4 = QueueScope::new("col-a", "proj-1", "b2");
        assert_eq!(s1.hash().len(), 16);
        assert_ne!(s1.hash(), s2.hash());
        assert_ne!(s1.hash(), s3.hash());
        assert_ne!(s1.hash(), s4.hash());
    }

    #[test]
    fn secret_redaction_fails_closed_and_drops_entire_candidate() {
        let dir = temp_dir("secrets");
        let qdir = dir.join("candidates");
        let scope = QueueScope::new("col", "proj", "b");
        let now = Utc::now();

        let bad_inputs = [
            "Decision: use key sk-1234567890abcdefghijklmnop for staging",
            "Decision: github token ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ123456",
            "Decision: aws AKIAIOSFODNN7EXAMPLE in env",
            "Decision: header Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.abcdef.ghijkl",
            "Decision: password = super_secret_value_123",
            "Decision: connect to https://admin:s3cr3t@db.internal:5432/app",
            "Decision: clone from https://shorttoken@github.com/org/repo.git",
            "Decision: push via https://x-access-token@example.internal/repo",
            "Decision: connect to https://:onlypass@db.internal/app",
            "Decision: connect to https://user@domain@example.com/api",
            "Decision: -----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAK\n-----END RSA PRIVATE KEY-----",
            "Decision: uncertain blob A9b8C7d6E5f4G3h2I1j0K9l8M7n6O5p4Q3r2",
        ];

        for bad in bad_inputs {
            let outcome = enqueue_candidate(
                &qdir,
                &scope,
                "claude-code",
                "stop",
                bad,
                Some("s1"),
                now,
                Some(SalienceKind::Decision),
            )
            .unwrap();
            assert!(
                matches!(outcome, EnqueueOutcome::DroppedSecret(_)),
                "must fail-closed drop secret candidate: {bad}"
            );
        }
        assert!(!queue_file_path(&qdir, &scope).exists());

        // P1 #16: secret/userinfo detection must run on the full untruncated input
        // so a URL userinfo `@` at char 1,501+ never bypasses detection and leaks the token.
        let prefix = "Decision: clone https://";
        let pad_len = MAX_CANDIDATE_CHARS - prefix.len();
        let long_token = "a".repeat(pad_len);
        let url_userinfo_past_cap = format!("{prefix}{long_token}@github.com/org/repo.git");
        assert_eq!(
            url_userinfo_past_cap.chars().nth(MAX_CANDIDATE_CHARS),
            Some('@')
        );
        let outcome = enqueue_candidate(
            &qdir,
            &scope,
            "claude-code",
            "stop",
            &url_userinfo_past_cap,
            Some("s1"),
            now,
            Some(SalienceKind::Decision),
        )
        .unwrap();
        assert!(
            matches!(outcome, EnqueueOutcome::DroppedSecret(_)),
            "must drop URL userinfo when @ falls past MAX_CANDIDATE_CHARS"
        );
        let late_token = format!(
            "Decision: {} sk-1234567890abcdefghijklmnop",
            "x".repeat(MAX_CANDIDATE_CHARS)
        );
        let late_outcome = enqueue_candidate(
            &qdir,
            &scope,
            "claude-code",
            "stop",
            &late_token,
            Some("s1"),
            now,
            Some(SalienceKind::Decision),
        )
        .unwrap();
        assert!(
            matches!(late_outcome, EnqueueOutcome::DroppedSecret(_)),
            "must drop known secret prefix appearing past MAX_CANDIDATE_CHARS"
        );
        assert!(!queue_file_path(&qdir, &scope).exists());

        // Plain URLs with `@` only in path/query or mailto addresses must not false-positive.
        for clean in [
            "Decision: reference https://github.com/org/repo for details.",
            "Decision: view profile at https://example.com/@alice/notes.",
            "Decision: query endpoint https://example.com/search?user=a@b.",
            "Decision: quote \"https://example.com\",\"contact@example.com\" in docs.",
        ] {
            assert_eq!(
                detect_secret_or_uncertain(clean),
                None,
                "clean URL text must not trigger secret drop: {clean}"
            );
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn queue_enforces_0700_dir_and_0600_file_permissions() {
        use std::os::unix::fs::PermissionsExt;

        let dir = temp_dir("perms");
        let qdir = dir.join("candidates");
        let scope = QueueScope::new("col", "proj", "b1");
        let res = enqueue_candidate(
            &qdir,
            &scope,
            "codex",
            "prompt-submit",
            "Decision: enforce strict 0600 mode on candidate queue files.",
            Some("sess-1"),
            Utc::now(),
            None,
        )
        .unwrap();
        assert!(matches!(res, EnqueueOutcome::Enqueued(_)));

        let dir_mode = fs::metadata(&qdir).unwrap().permissions().mode() & 0o777;
        let file_mode = fs::metadata(queue_file_path(&qdir, &scope))
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(dir_mode, 0o700, "queue dir must be 0700");
        assert_eq!(file_mode, 0o600, "queue file must be 0600");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn dedup_ring_cap_ttl_and_idempotent_drain_cursor() {
        let dir = temp_dir("caps");
        let qdir = dir.join("candidates");
        let scope = QueueScope::new("col", "proj", "b1");
        let now = Utc::now();

        // Duplicate content within same scope is dropped.
        let r1 = enqueue_candidate(
            &qdir,
            &scope,
            "claude",
            "stop",
            "Decision: keep ring cap at 200 entries.",
            Some("s1"),
            now,
            None,
        )
        .unwrap();
        assert!(matches!(r1, EnqueueOutcome::Enqueued(_)));
        let r2 = enqueue_candidate(
            &qdir,
            &scope,
            "claude",
            "stop",
            "Decision:   keep ring cap at 200 entries.",
            Some("s1"),
            now,
            None,
        )
        .unwrap();
        assert_eq!(r2, EnqueueOutcome::Duplicate);

        // Expired entry (15 days old) gets pruned on next write.
        let old = now - Duration::days(QUEUE_TTL_DAYS + 1);
        enqueue_candidate(
            &qdir,
            &scope,
            "claude",
            "stop",
            "Decision: ancient expired item should be purged.",
            Some("s1"),
            old,
            None,
        )
        .unwrap();

        // Fill past MAX_QUEUE_ENTRIES.
        for i in 0..(MAX_QUEUE_ENTRIES + 25) {
            enqueue_candidate(
                &qdir,
                &scope,
                "claude",
                "stop",
                &format!("Decision: item number {i} for ring cap verification."),
                Some("s1"),
                now,
                None,
            )
            .unwrap();
        }
        let entries = read_entries_unlocked(&queue_file_path(&qdir, &scope));
        assert_eq!(entries.len(), MAX_QUEUE_ENTRIES);
        assert!(
            entries
                .iter()
                .all(|e| !e.content.contains("ancient expired item"))
        );

        // Idempotent drain cursor.
        let first_drain = drain_candidates(&qdir, &scope, now).unwrap();
        assert_eq!(first_drain.len(), MAX_QUEUE_ENTRIES);
        let second_drain = drain_candidates(&qdir, &scope, now).unwrap();
        assert!(second_drain.is_empty());

        // New append after drain is yielded once.
        enqueue_candidate(
            &qdir,
            &scope,
            "claude",
            "stop",
            "Decision: post-drain fresh entry must appear exactly once.",
            Some("s2"),
            now,
            None,
        )
        .unwrap();
        let third_drain = drain_candidates(&qdir, &scope, now).unwrap();
        assert_eq!(third_drain.len(), 1);
        assert!(third_drain[0].content.contains("post-drain fresh entry"));
        assert!(drain_candidates(&qdir, &scope, now).unwrap().is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn concurrent_appends_preserve_all_entries_without_corruption() {
        let dir = temp_dir("concurrent");
        let qdir = dir.join("candidates");
        let scope = QueueScope::new("col", "proj", "b-conc");
        let now = Utc::now();

        let threads: Vec<_> = (0..8)
            .map(|t| {
                let qdir = qdir.clone();
                let scope = scope.clone();
                std::thread::spawn(move || {
                    for i in 0..10 {
                        let msg = format!("Decision: thread {t} item {i} captured cleanly.");
                        enqueue_candidate(
                            &qdir,
                            &scope,
                            "antigravity",
                            "stop",
                            &msg,
                            Some("s"),
                            now,
                            None,
                        )
                        .unwrap();
                    }
                })
            })
            .collect();
        for th in threads {
            th.join().unwrap();
        }
        let entries = read_entries_unlocked(&queue_file_path(&qdir, &scope));
        assert_eq!(entries.len(), 80);
        let ids: HashSet<_> = entries.iter().map(|e| e.seq).collect();
        assert_eq!(
            ids.len(),
            80,
            "every entry must have a unique monotonic seq"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
