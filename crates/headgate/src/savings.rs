// SPDX-License-Identifier: Apache-2.0

//! Token-savings statistics: how many tokens targeted recall saves vs loading the full
//! source records.
//!
//! ## Baseline assumption
//!
//! `baseline_tokens` is the sum of `count_tokens(record.content)` for every source record
//! that contributed a hit in the recall response.  The `returned_tokens` is the token count
//! of the actual response payload (possibly truncated or formatted differently).
//! `saved_tokens = max(0, baseline_tokens - returned_tokens)`.
//!
//! **Where savings come from by operation**
//!
//! | Operation | Baseline | Returned | Typical saving |
//! |-----------|---------|----------|----------------|
//! | `loop.recall` | full record content for each MMR-selected hit | 280-char truncated lines | significant when records are long |
//! | `memory.context` | full `index.md` content + full hit record content | truncated index slice + hit content | meaningful when index.md > `index_chars` limit |
//! | `memory.find` | full record content for returned hits | same (full content) | ~0 (no truncation) |
//! | `memory.session.resume` | resume packet tokens | same | ~0 (full packet returned) |
//!
//! This is a **conservative** baseline: it never counts the whole corpus, only the records
//! that were actually retrieved.  Cap is always `max(0, ...)` so saved_tokens is never
//! negative.

use std::{
    collections::HashMap,
    fs,
    io::{self, BufRead as _, BufReader, Read as _, Seek as _, SeekFrom, Write as _},
    path::{Path, PathBuf},
};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

const SAVINGS_LOG: &str = "token_savings.jsonl";
const SAVINGS_ROLLUP: &str = "token_savings.json";
pub const TELEMETRY_V2_LOG: &str = "telemetry_v2.jsonl";
pub const TELEMETRY_V2_ROLLUP: &str = "telemetry_v2.json";
const TELEMETRY_V2_SALT: &str = "telemetry_v2.salt";
const TELEMETRY_V2_LOCK: &str = "telemetry_v2.lock";
pub const TELEMETRY_V2_VERSION: u8 = 2;
const MAX_LATENCY_SAMPLES: usize = 4_096;

/// Environment variable that overrides the default statistics directory.
pub const ARTESIAN_STATS_DIR_ENV: &str = "ARTESIAN_STATS_DIR";
/// XDG state home environment variable checked when `ARTESIAN_STATS_DIR` is unset.
pub const XDG_STATE_HOME_ENV: &str = "XDG_STATE_HOME";

/// Resolve the statistics directory.
///
/// Precedence: `$ARTESIAN_STATS_DIR` → `$XDG_STATE_HOME/artesian` → `~/.artesian`.
pub fn stats_dir() -> PathBuf {
    if let Ok(dir) = std::env::var(ARTESIAN_STATS_DIR_ENV) {
        let trimmed = dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Ok(xdg) = std::env::var(XDG_STATE_HOME_ENV) {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join("artesian");
        }
    }
    #[allow(deprecated)]
    std::env::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".artesian")
}

/// One token-savings measurement appended as a JSON line to `token_savings.jsonl`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenSavingsEntry {
    /// UTC timestamp of the recall.
    pub ts: DateTime<Utc>,
    /// Operation name: `memory.find`, `memory.context`, `memory.session.resume`,
    /// `loop.recall`, etc.
    pub op: String,
    /// Memory collection label from the backend config.
    pub collection: String,
    /// Tokens in the slice actually returned to the agent.
    pub returned_tokens: usize,
    /// Tokens in the full source records the returned hits came from.
    pub baseline_tokens: usize,
    /// `max(0, baseline_tokens - returned_tokens)`.
    pub saved_tokens: usize,
    /// Optional agent/session identifier for per-session ROI accounting.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// Estimated per-judge prompt/completion tokens when the operation ran a judge.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub judge_costs: Vec<JudgeTokenCost>,
    /// Optional project label for per-project accounting.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    /// Optional operation latency in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latency_ms: Option<u64>,
    /// Optional baseline kind (e.g. `"scoped_candidates"`, `"snippet_truncation"`, `"index_truncation"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_kind: Option<String>,
}

impl TokenSavingsEntry {
    pub fn new(op: &str, collection: &str, returned_tokens: usize, baseline_tokens: usize) -> Self {
        Self::with_metadata(
            op,
            collection,
            returned_tokens,
            baseline_tokens,
            TokenSavingsMetadata::default(),
        )
    }

    pub fn with_metadata(
        op: &str,
        collection: &str,
        returned_tokens: usize,
        baseline_tokens: usize,
        metadata: TokenSavingsMetadata,
    ) -> Self {
        let saved_tokens = baseline_tokens.saturating_sub(returned_tokens);
        Self {
            ts: Utc::now(),
            op: op.to_owned(),
            collection: collection.to_owned(),
            returned_tokens,
            baseline_tokens,
            saved_tokens,
            session_id: metadata.session_id,
            judge_costs: metadata.judge_costs,
            project: metadata.project,
            latency_ms: metadata.latency_ms,
            baseline_kind: metadata.baseline_kind,
        }
    }
}

/// Optional metadata attached to a token-savings / telemetry entry.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TokenSavingsMetadata {
    pub session_id: Option<String>,
    pub judge_costs: Vec<JudgeTokenCost>,
    pub harness: Option<String>,
    pub hits: Option<usize>,
    pub corpus_baseline_tokens: Option<usize>,
    pub hook_latency_ms: Option<u64>,
    pub event_kind: Option<TelemetryEventKind>,
    pub project: Option<String>,
    pub latency_ms: Option<u64>,
    pub baseline_kind: Option<String>,
    pub embed_ms: Option<u64>,
    pub search_ms: Option<u64>,
    pub rerank_ms: Option<u64>,
    pub skip_reason: Option<SkipReason>,
}

impl TokenSavingsMetadata {
    pub fn session(session_id: impl Into<String>) -> Self {
        Self {
            session_id: Some(session_id.into()),
            ..Default::default()
        }
    }

    pub fn with_judge_costs(mut self, judge_costs: Vec<JudgeTokenCost>) -> Self {
        self.judge_costs = judge_costs;
        self
    }

    pub fn with_harness(mut self, harness: impl Into<String>) -> Self {
        self.harness = Some(harness.into());
        self
    }

    pub fn with_hits(mut self, hits: usize) -> Self {
        self.hits = Some(hits);
        self
    }

    #[deprecated(
        since = "0.8.6",
        note = "corpus_baseline_tokens is now populated from the telemetry baseline measurement"
    )]
    pub fn with_corpus_baseline_tokens(mut self, tokens: usize) -> Self {
        self.corpus_baseline_tokens = Some(tokens);
        self
    }

    pub fn with_hook_latency_ms(mut self, latency_ms: u64) -> Self {
        self.hook_latency_ms = Some(latency_ms);
        self
    }

    pub fn with_event_kind(mut self, kind: TelemetryEventKind) -> Self {
        self.event_kind = Some(kind);
        self
    }

    pub fn with_project(mut self, project: impl Into<String>) -> Self {
        let project = project.into();
        let trimmed = project.trim();
        if !trimmed.is_empty() {
            self.project = Some(trimmed.to_owned());
        }
        self
    }

    pub fn with_latency_ms(mut self, latency_ms: u64) -> Self {
        self.latency_ms = Some(latency_ms);
        self
    }

    pub fn with_baseline_kind(mut self, baseline_kind: impl Into<String>) -> Self {
        let baseline_kind = baseline_kind.into();
        let trimmed = baseline_kind.trim();
        if !trimmed.is_empty() {
            self.baseline_kind = Some(trimmed.to_owned());
        }
        self
    }

    pub fn with_embed_ms(mut self, embed_ms: u64) -> Self {
        self.embed_ms = Some(embed_ms);
        self
    }

    pub fn with_search_ms(mut self, search_ms: u64) -> Self {
        self.search_ms = Some(search_ms);
        self
    }

    pub fn with_rerank_ms(mut self, rerank_ms: u64) -> Self {
        self.rerank_ms = Some(rerank_ms);
        self
    }

    pub fn with_skip_reason(mut self, reason: SkipReason) -> Self {
        self.skip_reason = Some(reason);
        self
    }
}

/// Structured reason explaining why a hook or recall event skipped/fell back.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkipReason {
    Debounced,
    Subagent,
    TrivialAck,
    NoHits,
    NoRecalledMatch,
    FallbackEmptyBackend,
    Cooldown,
}

impl SkipReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Debounced => "debounced",
            Self::Subagent => "subagent",
            Self::TrivialAck => "trivial_ack",
            Self::NoHits => "no_hits",
            Self::NoRecalledMatch => "no_recalled_match",
            Self::FallbackEmptyBackend => "fallback_empty_backend",
            Self::Cooldown => "cooldown",
        }
    }
}

/// High-level event classification for `telemetry_v2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TelemetryEventKind {
    Read,
    Write,
    WriteRejectedQualify,
    MarkUsed,
    Hook,
    HookNoop,
    HookSkipped,
    HookError,
    HookTimeout,
}

fn classify_op(op: &str) -> TelemetryEventKind {
    match op {
        "memory.store" | "memory.revise" | "memory.retract" | "memory.link" | "memory.forget"
        | "memory.annotate" | "memory.feedback" | "memory.commit" | "memory.learn" => {
            TelemetryEventKind::Write
        }
        "qualify.reject" => TelemetryEventKind::WriteRejectedQualify,
        "memory.mark_used" => TelemetryEventKind::MarkUsed,
        "hook.noop" => TelemetryEventKind::HookNoop,
        "hook.skipped" => TelemetryEventKind::HookSkipped,
        "hook.error" => TelemetryEventKind::HookError,
        "hook.timeout" => TelemetryEventKind::HookTimeout,
        other if other.starts_with("hook.") => TelemetryEventKind::Hook,
        _ => TelemetryEventKind::Read,
    }
}

/// Normalize harness identifiers to canonical labels (`agy`, `claude-code`, `codex`, `pi`,
/// `openbot`, etc.) without leaking raw client version strings or PII.
pub fn normalize_harness_name(raw: Option<&str>) -> String {
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return "unknown".to_string();
    };
    let lower = raw.to_ascii_lowercase();
    if lower == "agy" || lower.contains("antigravity") {
        "agy".to_string()
    } else if lower.contains("claude") {
        "claude-code".to_string()
    } else if lower.contains("codex") {
        "codex".to_string()
    } else if lower == "pi" || lower.contains("piaduct") || lower.starts_with("pi-") {
        "pi".to_string()
    } else if lower.contains("openbot") {
        "openbot".to_string()
    } else if lower.contains("zed") {
        "zed".to_string()
    } else if lower.contains("cursor") {
        "cursor".to_string()
    } else {
        let sanitized: String = lower
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
            .take(32)
            .collect();
        if sanitized.is_empty() {
            "unknown".to_string()
        } else {
            sanitized
        }
    }
}

fn detect_harness_from<F, P>(get_env: F, has_non_empty_prefix: P) -> String
where
    F: Fn(&str) -> Option<String>,
    P: Fn(&str) -> bool,
{
    let non_empty = |key: &str| {
        get_env(key).and_then(|val| {
            let trimmed = val.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        })
    };
    if let Some(explicit) = non_empty("ARTESIAN_HARNESS") {
        return normalize_harness_name(Some(&explicit));
    }
    if non_empty("CODEX_THREAD_ID").is_some() {
        return "codex".to_string();
    }
    if non_empty("ANTIGRAVITY_LS_ADDRESS").is_some() {
        return "agy".to_string();
    }
    if non_empty("CLAUDE_PROJECT_DIR").is_some() {
        return "claude-code".to_string();
    }
    if non_empty("PI_SESSION_ID").is_some() {
        return "pi".to_string();
    }
    if has_non_empty_prefix("OPENBOT_") {
        return "openbot".to_string();
    }
    "unknown".to_string()
}

/// Detect the active harness from process environment variables.
///
/// Explicit `ARTESIAN_HARNESS` (trimmed, normalized, non-empty) always takes precedence
/// before sniffing harness-specific environment variables.
pub fn detect_harness() -> String {
    detect_harness_from(
        |key| std::env::var(key).ok(),
        |prefix| {
            std::env::vars_os().any(|(key, val)| {
                !val.is_empty() && key.to_str().is_some_and(|name| name.starts_with(prefix))
            })
        },
    )
}

/// Exact `recall_to_use_ratio = mark_used_calls / read_calls_with_hits`.
///
/// Returns `None` (serialized as JSON `null`, NOT `0.0`) when `read_calls_with_hits == 0`.
pub fn compute_recall_to_use_ratio(mark_used_calls: u64, read_calls_with_hits: u64) -> Option<f64> {
    if read_calls_with_hits == 0 {
        None
    } else {
        Some(mark_used_calls as f64 / read_calls_with_hits as f64)
    }
}

fn generate_local_salt() -> String {
    let mut bytes = [0u8; 32];
    if let Ok(mut file) = fs::File::open("/dev/urandom")
        && file.read_exact(&mut bytes).is_ok()
    {
        return hex_encode(&bytes);
    }
    let mut hasher = Sha256::new();
    hasher.update(Utc::now().timestamp_nanos_opt().unwrap_or(0).to_le_bytes());
    hasher.update(std::process::id().to_le_bytes());
    let random_state = std::collections::hash_map::RandomState::new();
    hasher.update(std::hash::BuildHasher::hash_one(&random_state, bytes).to_le_bytes());
    let digest = hasher.finalize();
    hex_encode(&digest)
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

fn load_or_create_salt(dir: &Path) -> Vec<u8> {
    let salt_path = dir.join(TELEMETRY_V2_SALT);
    if let Ok(existing) = fs::read_to_string(&salt_path) {
        let trimmed = existing.trim();
        if !trimmed.is_empty() {
            return trimmed.as_bytes().to_vec();
        }
    }
    let salt = generate_local_salt();
    if fs::create_dir_all(dir).is_ok() {
        let mut opts = fs::OpenOptions::new();
        opts.create_new(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            opts.mode(0o600);
        }
        if let Ok(mut file) = opts.open(&salt_path) {
            let _ = writeln!(file, "{salt}");
            return salt.into_bytes();
        }
        if let Ok(existing) = fs::read_to_string(&salt_path) {
            let trimmed = existing.trim();
            if !trimmed.is_empty() {
                return trimmed.as_bytes().to_vec();
            }
        }
    }
    salt.into_bytes()
}

fn hash_session_id_with_salt(salt: &[u8], session_id: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(salt);
    hasher.update(session_id.as_bytes());
    let digest = hasher.finalize();
    hex_encode(&digest[..8])
}

/// Hash a session identifier using the local salt in [`stats_dir`], returning 16 lowercase hex
/// chars (`sha256(local_salt || session_id)[:16]`). Never returns the raw session ID.
pub fn hash_session_id(session_id: &str) -> String {
    let trimmed = session_id.trim();
    let salt = load_or_create_salt(&stats_dir());
    hash_session_id_with_salt(&salt, trimmed)
}

pub(crate) fn hash_session_id_in_dir(dir: &Path, session_id: &str) -> String {
    let trimmed = session_id.trim();
    let salt = load_or_create_salt(dir);
    hash_session_id_with_salt(&salt, trimmed)
}

/// Privacy-safe append-only entry written to `telemetry_v2.jsonl`.
///
/// Contains ZERO raw session UUIDs, prompt bodies, query text, ticket contents, or PII.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TelemetryV2Entry {
    pub ts: DateTime<Utc>,
    pub op: String,
    pub kind: TelemetryEventKind,
    pub collection: String,
    pub harness: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_hash: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hits_count: Option<u64>,
    pub returned_tokens: u64,
    pub corpus_baseline_tokens: u64,
    pub saved_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hook_latency_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latency_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embed_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub search_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rerank_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skip_reason: Option<SkipReason>,
}

/// Per-harness aggregate inside `telemetry_v2.json`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct HarnessTelemetry {
    pub read_calls: u64,
    pub read_calls_with_hits: u64,
    pub write_calls: u64,
    pub write_rejected_qualify: u64,
    pub mark_used_calls: u64,
    pub hook_invocations: u64,
    #[serde(default)]
    pub hook_noop: u64,
    pub hook_skipped: u64,
    #[serde(default)]
    pub hook_errors: u64,
    #[serde(default)]
    pub hook_timeouts: u64,
    pub tokens_returned: u64,
    pub tokens_corpus_baseline: u64,
    pub tokens_saved_vs_baseline: u64,
    pub recall_to_use_ratio: Option<f64>,
}

/// Per-hashed-session aggregate inside `telemetry_v2.json`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SessionTelemetry {
    pub harness: String,
    pub read_calls: u64,
    pub read_calls_with_hits: u64,
    pub write_calls: u64,
    pub write_rejected_qualify: u64,
    pub mark_used_calls: u64,
    pub hook_invocations: u64,
    #[serde(default)]
    pub hook_noop: u64,
    pub hook_skipped: u64,
    #[serde(default)]
    pub hook_errors: u64,
    #[serde(default)]
    pub hook_timeouts: u64,
    pub tokens_returned: u64,
    pub tokens_corpus_baseline: u64,
    pub tokens_saved_vs_baseline: u64,
    pub recall_to_use_ratio: Option<f64>,
}

/// Compact rollup written to `telemetry_v2.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TelemetryV2Rollup {
    pub version: u8,
    pub read_calls: u64,
    pub read_calls_with_hits: u64,
    pub write_calls: u64,
    pub write_rejected_qualify: u64,
    pub mark_used_calls: u64,
    pub hook_invocations: u64,
    #[serde(default)]
    pub hook_noop: u64,
    pub hook_skipped: u64,
    #[serde(default)]
    pub hook_errors: u64,
    #[serde(default)]
    pub hook_timeouts: u64,
    pub hook_latency_ms_p50: Option<f64>,
    pub hook_latency_ms_p95: Option<f64>,
    pub tokens_returned: u64,
    pub tokens_corpus_baseline: u64,
    pub tokens_saved_vs_baseline: u64,
    /// Exact `mark_used_calls / read_calls_with_hits`, or JSON `null` when denominator is `0`.
    pub recall_to_use_ratio: Option<f64>,
    #[serde(default)]
    pub by_harness: std::collections::BTreeMap<String, HarnessTelemetry>,
    /// Partitioned strictly by salted 16-hex-char session hashes (never raw session UUIDs).
    #[serde(default)]
    pub by_session: std::collections::BTreeMap<String, SessionTelemetry>,
    #[serde(default)]
    pub by_op: std::collections::BTreeMap<String, u64>,
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub by_skip_reason: std::collections::BTreeMap<String, u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_ts: Option<DateTime<Utc>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_ts: Option<DateTime<Utc>>,
}

impl Default for TelemetryV2Rollup {
    fn default() -> Self {
        Self {
            version: TELEMETRY_V2_VERSION,
            read_calls: 0,
            read_calls_with_hits: 0,
            write_calls: 0,
            write_rejected_qualify: 0,
            mark_used_calls: 0,
            hook_invocations: 0,
            hook_noop: 0,
            hook_skipped: 0,
            hook_errors: 0,
            hook_timeouts: 0,
            hook_latency_ms_p50: None,
            hook_latency_ms_p95: None,
            tokens_returned: 0,
            tokens_corpus_baseline: 0,
            tokens_saved_vs_baseline: 0,
            recall_to_use_ratio: None,
            by_harness: std::collections::BTreeMap::new(),
            by_session: std::collections::BTreeMap::new(),
            by_op: std::collections::BTreeMap::new(),
            by_skip_reason: std::collections::BTreeMap::new(),
            first_ts: None,
            last_ts: None,
        }
    }
}

#[derive(Serialize, Deserialize)]
struct TelemetryV2Snapshot {
    #[serde(flatten)]
    rollup: TelemetryV2Rollup,
    #[serde(default)]
    log_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    hook_latency_samples: Vec<u64>,
}

/// Estimated token cost for one judge invocation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JudgeTokenCost {
    pub judge: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

impl JudgeTokenCost {
    pub fn new(judge: impl Into<String>, prompt_tokens: usize, completion_tokens: usize) -> Self {
        let total_tokens = prompt_tokens.saturating_add(completion_tokens);
        Self {
            judge: judge.into(),
            prompt_tokens,
            completion_tokens,
            total_tokens,
        }
    }
}

/// Per-operation totals inside the rollup.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpSavings {
    pub calls: u64,
    pub returned_total: u64,
    pub baseline_total: u64,
    pub saved_total: u64,
}

/// Per-judge token-cost totals inside the rollup.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct JudgeCostSavings {
    pub calls: u64,
    pub prompt_total: u64,
    pub completion_total: u64,
    pub total_tokens: u64,
}

/// Compact rollup written to `token_savings.json` and updated on every recall.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenSavingsRollup {
    pub calls: u64,
    pub returned_total: u64,
    pub baseline_total: u64,
    pub saved_total: u64,
    pub by_op: HashMap<String, OpSavings>,
    /// Token-savings totals partitioned by `session_id`, when entries provide one.
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub by_session: HashMap<String, OpSavings>,
    /// Estimated judge token cost across measured operations.
    #[serde(default)]
    pub judge_cost_total: u64,
    /// Estimated per-judge prompt/completion/total token cost.
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub by_judge: HashMap<String, JudgeCostSavings>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_ts: Option<DateTime<Utc>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_ts: Option<DateTime<Utc>>,
}

// ── Internal directory-aware helpers (also used by tests) ────────────────────────────────────

/// Write a savings entry to `dir`.  All I/O errors are silently swallowed — a stats failure
/// must never fail or slow a recall.
pub(crate) fn record_savings_to_dir(
    dir: &Path,
    op: &str,
    collection: &str,
    returned_tokens: usize,
    baseline_tokens: usize,
) {
    record_savings_to_dir_with_metadata(
        dir,
        op,
        collection,
        returned_tokens,
        baseline_tokens,
        TokenSavingsMetadata::default(),
    );
}

pub(crate) fn record_savings_to_dir_with_metadata(
    dir: &Path,
    op: &str,
    collection: &str,
    returned_tokens: usize,
    baseline_tokens: usize,
    metadata: TokenSavingsMetadata,
) {
    let ts = Utc::now();
    let v2_entry = build_telemetry_v2_entry(
        dir,
        ts,
        op,
        collection,
        returned_tokens,
        baseline_tokens,
        &metadata,
    );
    let legacy_entry = TokenSavingsEntry {
        ts,
        op: op.to_owned(),
        collection: collection.to_owned(),
        returned_tokens,
        baseline_tokens,
        saved_tokens: baseline_tokens.saturating_sub(returned_tokens),
        session_id: metadata.session_id,
        judge_costs: metadata.judge_costs,
        project: metadata.project,
        latency_ms: metadata.latency_ms,
        baseline_kind: metadata.baseline_kind,
    };
    let _ = try_write_savings(dir, &legacy_entry);
    let _ = try_write_telemetry_v2(dir, &v2_entry);
}

fn build_telemetry_v2_entry(
    dir: &Path,
    ts: DateTime<Utc>,
    op: &str,
    collection: &str,
    returned_tokens: usize,
    baseline_tokens: usize,
    metadata: &TokenSavingsMetadata,
) -> TelemetryV2Entry {
    let kind = metadata.event_kind.unwrap_or_else(|| classify_op(op));
    let session_hash = metadata
        .session_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|raw| hash_session_id_in_dir(dir, raw));
    let corpus_baseline = metadata.corpus_baseline_tokens.unwrap_or(baseline_tokens) as u64;
    let returned = returned_tokens as u64;
    let saved = corpus_baseline.saturating_sub(returned);
    let explicit_harness = metadata
        .harness
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let harness = match explicit_harness {
        Some(raw) => normalize_harness_name(Some(raw)),
        None => detect_harness(),
    };
    TelemetryV2Entry {
        ts,
        op: op.to_owned(),
        kind,
        collection: collection.to_owned(),
        harness,
        session_hash,
        hits_count: metadata.hits.map(|h| h as u64),
        returned_tokens: returned,
        corpus_baseline_tokens: corpus_baseline,
        saved_tokens: saved,
        hook_latency_ms: metadata.hook_latency_ms,
        project: metadata.project.clone(),
        latency_ms: metadata.latency_ms,
        baseline_kind: metadata.baseline_kind.clone(),
        embed_ms: metadata.embed_ms,
        search_ms: metadata.search_ms,
        rerank_ms: metadata.rerank_ms,
        skip_reason: metadata.skip_reason,
    }
}

fn percentile_ms(samples: &mut [u64], pct: f64) -> Option<f64> {
    if samples.is_empty() {
        return None;
    }
    samples.sort_unstable();
    let idx = ((samples.len() - 1) as f64 * pct).round() as usize;
    Some(samples[idx.min(samples.len() - 1)] as f64)
}

fn collect_recent_latencies(path: &Path) -> Vec<u64> {
    let Ok(file) = fs::File::open(path) else {
        return Vec::new();
    };
    let mut ring = std::collections::VecDeque::new();
    for line in BufReader::new(file).lines().map_while(Result::ok) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(entry) = serde_json::from_str::<TelemetryV2Entry>(trimmed) else {
            continue;
        };
        if let Some(ms) = entry.hook_latency_ms {
            if ring.len() == MAX_LATENCY_SAMPLES {
                ring.pop_front();
            }
            ring.push_back(ms);
        }
    }
    ring.into_iter().collect()
}

fn apply_v2_entry_to_rollup(rollup: &mut TelemetryV2Rollup, entry: &TelemetryV2Entry) {
    if rollup.first_ts.is_none() {
        rollup.first_ts = Some(entry.ts);
    }
    rollup.last_ts = Some(entry.ts);
    *rollup.by_op.entry(entry.op.clone()).or_insert(0) += 1;
    if let Some(reason) = entry.skip_reason {
        *rollup
            .by_skip_reason
            .entry(reason.as_str().to_owned())
            .or_insert(0) += 1;
    }

    let has_hits = entry.hits_count.is_some_and(|h| h > 0);
    match entry.kind {
        TelemetryEventKind::Read => {
            rollup.read_calls += 1;
            if has_hits {
                rollup.read_calls_with_hits += 1;
            }
        }
        TelemetryEventKind::Write => rollup.write_calls += 1,
        TelemetryEventKind::WriteRejectedQualify => rollup.write_rejected_qualify += 1,
        TelemetryEventKind::MarkUsed => rollup.mark_used_calls += 1,
        TelemetryEventKind::Hook => rollup.hook_invocations += 1,
        TelemetryEventKind::HookNoop => {
            rollup.hook_invocations += 1;
            rollup.hook_noop += 1;
        }
        TelemetryEventKind::HookSkipped => {
            rollup.hook_invocations += 1;
            rollup.hook_skipped += 1;
        }
        TelemetryEventKind::HookError => {
            rollup.hook_invocations += 1;
            rollup.hook_errors += 1;
        }
        TelemetryEventKind::HookTimeout => {
            rollup.hook_invocations += 1;
            rollup.hook_timeouts += 1;
        }
    }
    rollup.tokens_returned += entry.returned_tokens;
    rollup.tokens_corpus_baseline += entry.corpus_baseline_tokens;
    rollup.tokens_saved_vs_baseline += entry.saved_tokens;
    rollup.recall_to_use_ratio =
        compute_recall_to_use_ratio(rollup.mark_used_calls, rollup.read_calls_with_hits);

    let h = rollup.by_harness.entry(entry.harness.clone()).or_default();
    match entry.kind {
        TelemetryEventKind::Read => {
            h.read_calls += 1;
            if has_hits {
                h.read_calls_with_hits += 1;
            }
        }
        TelemetryEventKind::Write => h.write_calls += 1,
        TelemetryEventKind::WriteRejectedQualify => h.write_rejected_qualify += 1,
        TelemetryEventKind::MarkUsed => h.mark_used_calls += 1,
        TelemetryEventKind::Hook => h.hook_invocations += 1,
        TelemetryEventKind::HookNoop => {
            h.hook_invocations += 1;
            h.hook_noop += 1;
        }
        TelemetryEventKind::HookSkipped => {
            h.hook_invocations += 1;
            h.hook_skipped += 1;
        }
        TelemetryEventKind::HookError => {
            h.hook_invocations += 1;
            h.hook_errors += 1;
        }
        TelemetryEventKind::HookTimeout => {
            h.hook_invocations += 1;
            h.hook_timeouts += 1;
        }
    }
    h.tokens_returned += entry.returned_tokens;
    h.tokens_corpus_baseline += entry.corpus_baseline_tokens;
    h.tokens_saved_vs_baseline += entry.saved_tokens;
    h.recall_to_use_ratio = compute_recall_to_use_ratio(h.mark_used_calls, h.read_calls_with_hits);

    if let Some(ref session_hash) = entry.session_hash {
        let s = rollup.by_session.entry(session_hash.clone()).or_default();
        s.harness.clone_from(&entry.harness);
        match entry.kind {
            TelemetryEventKind::Read => {
                s.read_calls += 1;
                if has_hits {
                    s.read_calls_with_hits += 1;
                }
            }
            TelemetryEventKind::Write => s.write_calls += 1,
            TelemetryEventKind::WriteRejectedQualify => s.write_rejected_qualify += 1,
            TelemetryEventKind::MarkUsed => s.mark_used_calls += 1,
            TelemetryEventKind::Hook => s.hook_invocations += 1,
            TelemetryEventKind::HookNoop => {
                s.hook_invocations += 1;
                s.hook_noop += 1;
            }
            TelemetryEventKind::HookSkipped => {
                s.hook_invocations += 1;
                s.hook_skipped += 1;
            }
            TelemetryEventKind::HookError => {
                s.hook_invocations += 1;
                s.hook_errors += 1;
            }
            TelemetryEventKind::HookTimeout => {
                s.hook_invocations += 1;
                s.hook_timeouts += 1;
            }
        }
        s.tokens_returned += entry.returned_tokens;
        s.tokens_corpus_baseline += entry.corpus_baseline_tokens;
        s.tokens_saved_vs_baseline += entry.saved_tokens;
        s.recall_to_use_ratio =
            compute_recall_to_use_ratio(s.mark_used_calls, s.read_calls_with_hits);
    }
}

fn read_v2_snapshot(path: &Path) -> io::Result<TelemetryV2Snapshot> {
    let data = fs::read(path)?;
    serde_json::from_slice(&data).map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))
}

fn rebuild_v2_rollup(path: &Path) -> io::Result<(TelemetryV2Rollup, Vec<u64>)> {
    let mut rollup = TelemetryV2Rollup::default();
    let mut latencies = std::collections::VecDeque::new();
    for line in BufReader::new(fs::File::open(path)?).lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let entry: TelemetryV2Entry = serde_json::from_str(trimmed)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
        apply_v2_entry_to_rollup(&mut rollup, &entry);
        if let Some(ms) = entry.hook_latency_ms {
            if latencies.len() == MAX_LATENCY_SAMPLES {
                latencies.pop_front();
            }
            latencies.push_back(ms);
        }
    }
    let samples: Vec<u64> = latencies.into_iter().collect();
    let mut sorted = samples.clone();
    rollup.hook_latency_ms_p50 = percentile_ms(&mut sorted, 0.50);
    rollup.hook_latency_ms_p95 = percentile_ms(&mut sorted, 0.95);
    Ok((rollup, samples))
}

fn try_write_telemetry_v2(dir: &Path, entry: &TelemetryV2Entry) -> io::Result<()> {
    let mut line = serde_json::to_vec(entry)?;
    line.push(b'\n');
    fs::create_dir_all(dir)?;
    let lock = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(dir.join(TELEMETRY_V2_LOCK))?;
    fs2::FileExt::lock_exclusive(&lock)?;

    let log_path = dir.join(TELEMETRY_V2_LOG);
    let mut log = fs::OpenOptions::new()
        .read(true)
        .append(true)
        .create(true)
        .open(&log_path)?;
    let before = log.metadata()?.len();
    if before > 0 {
        let mut last_byte = [0];
        log.seek(SeekFrom::End(-1))?;
        log.read_exact(&mut last_byte)?;
        if last_byte[0] != b'\n' {
            line.insert(0, b'\n');
        }
    }
    log.write_all(&line)?;

    let rollup_path = dir.join(TELEMETRY_V2_ROLLUP);
    let (mut snapshot, hook_latency_samples) = match read_v2_snapshot(&rollup_path) {
        Ok(existing) if existing.log_bytes.is_none_or(|bytes| bytes >= before) => {
            let mut rollup = existing.rollup;
            let mut samples = existing.hook_latency_samples;
            apply_v2_entry_to_rollup(&mut rollup, entry);
            if let Some(ms) = entry.hook_latency_ms {
                if samples.is_empty()
                    && (rollup.hook_latency_ms_p50.is_some()
                        || rollup.hook_latency_ms_p95.is_some())
                {
                    // One-time migration for snapshots created before bounded samples were persisted.
                    samples = collect_recent_latencies(&log_path);
                } else {
                    if samples.len() >= MAX_LATENCY_SAMPLES {
                        let excess = samples.len() + 1 - MAX_LATENCY_SAMPLES;
                        samples.drain(..excess);
                    }
                    samples.push(ms);
                }
                let mut sorted = samples.clone();
                rollup.hook_latency_ms_p50 = percentile_ms(&mut sorted, 0.50);
                rollup.hook_latency_ms_p95 = percentile_ms(&mut sorted, 0.95);
            }
            (rollup, samples)
        }
        Ok(_) => rebuild_v2_rollup(&log_path)?,
        Err(e) if e.kind() == io::ErrorKind::NotFound => rebuild_v2_rollup(&log_path)?,
        Err(e) if e.kind() == io::ErrorKind::InvalidData && before > 0 => {
            rebuild_v2_rollup(&log_path)?
        }
        Err(e) => return Err(e),
    };
    snapshot.version = TELEMETRY_V2_VERSION;
    let mut temp = tempfile::NamedTempFile::new_in(dir)?;
    let encoded = serde_json::to_vec(&TelemetryV2Snapshot {
        rollup: snapshot,
        log_bytes: Some(before + line.len() as u64),
        hook_latency_samples,
    })?;
    temp.write_all(&encoded)?;
    temp.persist(&rollup_path)?;
    Ok(())
}

/// Record a privacy-safe `telemetry_v2` event directly (no legacy savings entry emitted).
pub fn record_telemetry_v2(
    op: &str,
    collection: &str,
    returned_tokens: usize,
    corpus_baseline_tokens: usize,
    metadata: TokenSavingsMetadata,
    track: bool,
) {
    if !track {
        return;
    }
    let dir = stats_dir();
    let entry = build_telemetry_v2_entry(
        &dir,
        Utc::now(),
        op,
        collection,
        returned_tokens,
        corpus_baseline_tokens,
        &metadata,
    );
    let _ = try_write_telemetry_v2(&dir, &entry);
}

/// Record one hook outcome (`Hook`, `HookNoop`, `HookSkipped`, `HookError`, or `HookTimeout`) directly in
/// `telemetry_v2.jsonl` and `telemetry_v2.json`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_hook_outcome_to_dir(
    dir: &Path,
    harness: &str,
    event: &str,
    project: Option<&str>,
    kind: TelemetryEventKind,
    injected: bool,
    latency_ms: u64,
    returned_tokens: usize,
) {
    let trimmed = event.trim();
    let op = if trimmed.is_empty() {
        match kind {
            TelemetryEventKind::HookNoop => "hook.noop".to_owned(),
            TelemetryEventKind::HookSkipped => "hook.skipped".to_owned(),
            TelemetryEventKind::HookError => "hook.error".to_owned(),
            TelemetryEventKind::HookTimeout => "hook.timeout".to_owned(),
            _ => "hook.invoke".to_owned(),
        }
    } else if trimmed.starts_with("hook.") {
        trimmed.to_owned()
    } else {
        format!("hook.{trimmed}")
    };
    let mut metadata = TokenSavingsMetadata::default()
        .with_harness(harness)
        .with_event_kind(kind)
        .with_hits(usize::from(injected))
        .with_hook_latency_ms(latency_ms)
        .with_latency_ms(latency_ms);
    if let Some(proj) = project {
        metadata = metadata.with_project(proj);
    }
    let entry =
        build_telemetry_v2_entry(dir, Utc::now(), &op, "hooks", returned_tokens, 0, &metadata);
    let _ = try_write_telemetry_v2(dir, &entry);
}

#[allow(clippy::too_many_arguments)]
pub fn record_hook_outcome(
    harness: &str,
    event: &str,
    project: Option<&str>,
    kind: TelemetryEventKind,
    injected: bool,
    latency_ms: u64,
    returned_tokens: usize,
) {
    record_hook_outcome_to_dir(
        &stats_dir(),
        harness,
        event,
        project,
        kind,
        injected,
        latency_ms,
        returned_tokens,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn record_hook_telemetry_with_tokens_to_dir(
    dir: &Path,
    harness: &str,
    event: &str,
    project: Option<&str>,
    injected: bool,
    skipped: bool,
    latency_ms: u64,
    returned_tokens: usize,
) {
    let kind = if skipped {
        TelemetryEventKind::HookSkipped
    } else {
        TelemetryEventKind::Hook
    };
    record_hook_outcome_to_dir(
        dir,
        harness,
        event,
        project,
        kind,
        injected,
        latency_ms,
        returned_tokens,
    );
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_hook_telemetry_to_dir(
    dir: &Path,
    harness: &str,
    event: &str,
    project: Option<&str>,
    injected: bool,
    skipped: bool,
    latency_ms: u64,
) {
    record_hook_telemetry_with_tokens_to_dir(
        dir, harness, event, project, injected, skipped, latency_ms, 0,
    );
}

/// Record one hook invocation with returned token cost directly in `telemetry_v2.jsonl` and
/// `telemetry_v2.json`.
///
/// Passes `baseline = 0` so hook token cost is logged in `tokens_returned` without inflating
/// `tokens_saved`. Best-effort: I/O errors are silently swallowed so telemetry never slows or
/// fails a hook.
#[allow(clippy::too_many_arguments)]
pub fn record_hook_telemetry_with_tokens(
    harness: &str,
    event: &str,
    project: Option<&str>,
    injected: bool,
    skipped: bool,
    latency_ms: u64,
    returned_tokens: usize,
) {
    record_hook_telemetry_with_tokens_to_dir(
        &stats_dir(),
        harness,
        event,
        project,
        injected,
        skipped,
        latency_ms,
        returned_tokens,
    );
}

/// Record one hook invocation directly in `telemetry_v2.jsonl` and `telemetry_v2.json`.
///
/// Best-effort: I/O errors are silently swallowed so telemetry never slows or fails a hook.
pub fn record_hook_telemetry(
    harness: &str,
    event: &str,
    project: Option<&str>,
    injected: bool,
    skipped: bool,
    latency_ms: u64,
) {
    record_hook_telemetry_with_tokens(harness, event, project, injected, skipped, latency_ms, 0);
}

pub(crate) fn record_mark_used_telemetry_to_dir(
    dir: &Path,
    harness: &str,
    op: &str,
    project: Option<&str>,
    count: usize,
) {
    let mut metadata = TokenSavingsMetadata::default()
        .with_harness(harness)
        .with_event_kind(TelemetryEventKind::MarkUsed)
        .with_hits(count);
    if let Some(proj) = project {
        metadata = metadata.with_project(proj);
    }
    let entry = build_telemetry_v2_entry(dir, Utc::now(), op, "hooks", 0, 0, &metadata);
    let _ = try_write_telemetry_v2(dir, &entry);
}

/// Record a `mark_used` telemetry event directly in `telemetry_v2.jsonl` and
/// `telemetry_v2.json` without inflating `tokens_saved`.
///
/// Best-effort: I/O errors are silently swallowed so telemetry never slows or fails a hook.
pub fn record_mark_used_telemetry(harness: &str, op: &str, project: Option<&str>, count: usize) {
    record_mark_used_telemetry_to_dir(&stats_dir(), harness, op, project, count);
}

/// Load the compacted `telemetry_v2.json` rollup from `dir`.
pub(crate) fn load_telemetry_v2_from_dir(dir: &Path) -> TelemetryV2Rollup {
    if let Ok(snapshot) = read_v2_snapshot(&dir.join(TELEMETRY_V2_ROLLUP))
        && snapshot
            .log_bytes
            .is_none_or(|bytes| match fs::metadata(dir.join(TELEMETRY_V2_LOG)) {
                Ok(log) => log.len() <= bytes,
                Err(e) => e.kind() == io::ErrorKind::NotFound,
            })
    {
        return snapshot.rollup;
    }
    rebuild_v2_rollup(&dir.join(TELEMETRY_V2_LOG))
        .map(|(rollup, _)| rollup)
        .unwrap_or_default()
}

/// Load the compacted `telemetry_v2.json` rollup from [`stats_dir`].
pub fn load_telemetry_v2_rollup() -> TelemetryV2Rollup {
    load_telemetry_v2_from_dir(&stats_dir())
}

fn try_write_savings(dir: &Path, entry: &TokenSavingsEntry) -> std::io::Result<()> {
    let mut line = serde_json::to_vec(entry)?;
    line.push(b'\n');
    fs::create_dir_all(dir)?;
    let lock = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(dir.join("token_savings.lock"))?;
    fs2::FileExt::lock_exclusive(&lock)?;

    let log_path = dir.join(SAVINGS_LOG);
    let mut log = fs::OpenOptions::new()
        .read(true)
        .append(true)
        .create(true)
        .open(&log_path)?;
    let before = log.metadata()?.len();
    if before > 0 {
        let mut last_byte = [0];
        log.seek(SeekFrom::End(-1))?;
        log.read_exact(&mut last_byte)?;
        if last_byte[0] != b'\n' {
            // Keep a partial historical line separate from the new measurement.
            line.insert(0, b'\n');
        }
    }
    log.write_all(&line)?;

    let rollup_path = dir.join(SAVINGS_ROLLUP);
    let snapshot = match read_snapshot(&rollup_path) {
        Ok(existing) if existing.log_bytes.is_none_or(|bytes| bytes >= before) => {
            let mut rollup = existing.rollup;
            apply_entry_to_rollup(&mut rollup, entry);
            rollup
        }
        Ok(_) => rebuild_rollup(&log_path)?,
        Err(e) if e.kind() == io::ErrorKind::NotFound => rebuild_rollup(&log_path)?,
        Err(e) if e.kind() == io::ErrorKind::InvalidData && before > 0 => {
            rebuild_rollup(&log_path)?
        }
        Err(e) => return Err(e),
    };
    let mut temp = tempfile::NamedTempFile::new_in(dir)?;
    let encoded = serde_json::to_vec_pretty(&SavingsSnapshot {
        rollup: snapshot,
        log_bytes: Some(before + line.len() as u64),
    })?;
    temp.write_all(&encoded)?;
    temp.persist(&rollup_path)?;
    Ok(())
}

#[derive(Serialize, Deserialize)]
struct SavingsSnapshot {
    #[serde(flatten)]
    rollup: TokenSavingsRollup,
    // Detect a crash between appending a measurement and publishing its rollup.
    #[serde(default)]
    log_bytes: Option<u64>,
}

fn read_snapshot(path: &Path) -> io::Result<SavingsSnapshot> {
    let data = fs::read(path)?;
    serde_json::from_slice(&data).map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))
}

fn rebuild_rollup(path: &Path) -> io::Result<TokenSavingsRollup> {
    let mut rollup = TokenSavingsRollup::default();
    for line in BufReader::new(fs::File::open(path)?).lines() {
        let line = line?;
        if !line.trim().is_empty() {
            apply_entry_to_rollup(&mut rollup, &serde_json::from_str(&line)?);
        }
    }
    Ok(rollup)
}

fn apply_entry_to_rollup(rollup: &mut TokenSavingsRollup, entry: &TokenSavingsEntry) {
    rollup.calls += 1;
    rollup.returned_total += entry.returned_tokens as u64;
    rollup.baseline_total += entry.baseline_tokens as u64;
    rollup.saved_total += entry.saved_tokens as u64;
    if rollup.first_ts.is_none() {
        rollup.first_ts = Some(entry.ts);
    }
    rollup.last_ts = Some(entry.ts);

    let op_entry = rollup.by_op.entry(entry.op.clone()).or_default();
    accumulate_savings(
        op_entry,
        entry.returned_tokens,
        entry.baseline_tokens,
        entry.saved_tokens,
    );

    if let Some(session_id) = entry
        .session_id
        .as_deref()
        .map(str::trim)
        .filter(|session_id| !session_id.is_empty())
    {
        let session_entry = rollup.by_session.entry(session_id.to_string()).or_default();
        accumulate_savings(
            session_entry,
            entry.returned_tokens,
            entry.baseline_tokens,
            entry.saved_tokens,
        );
    }

    for cost in &entry.judge_costs {
        rollup.judge_cost_total += cost.total_tokens as u64;
        let judge = rollup.by_judge.entry(cost.judge.clone()).or_default();
        judge.calls += 1;
        judge.prompt_total += cost.prompt_tokens as u64;
        judge.completion_total += cost.completion_tokens as u64;
        judge.total_tokens += cost.total_tokens as u64;
    }
}

fn accumulate_savings(
    savings: &mut OpSavings,
    returned_tokens: usize,
    baseline_tokens: usize,
    saved_tokens: usize,
) {
    savings.calls += 1;
    savings.returned_total += returned_tokens as u64;
    savings.baseline_total += baseline_tokens as u64;
    savings.saved_total += saved_tokens as u64;
}

/// Load the rollup from `dir`, re-aggregating from the JSONL log when `since` is set.
pub(crate) fn load_rollup_from_dir(dir: &Path, since: Option<DateTime<Utc>>) -> TokenSavingsRollup {
    if since.is_none()
        && let Ok(snapshot) = read_snapshot(&dir.join(SAVINGS_ROLLUP))
        && snapshot
            .log_bytes
            .is_none_or(|bytes| match fs::metadata(dir.join(SAVINGS_LOG)) {
                Ok(log) => log.len() <= bytes,
                Err(e) => e.kind() == io::ErrorKind::NotFound,
            })
    {
        return snapshot.rollup;
    }
    // Slow path: re-aggregate from the JSONL log for filtered queries.
    aggregate_from_log(&dir.join(SAVINGS_LOG), since, None)
}

fn aggregate_from_log(
    path: &Path,
    since: Option<DateTime<Utc>>,
    collection: Option<&str>,
) -> TokenSavingsRollup {
    let Ok(content) = fs::read_to_string(path) else {
        return TokenSavingsRollup::default();
    };
    let mut rollup = TokenSavingsRollup::default();
    for raw in content.lines() {
        let raw = raw.trim();
        if raw.is_empty() {
            continue;
        }
        let Ok(entry) = serde_json::from_str::<TokenSavingsEntry>(raw) else {
            continue;
        };
        if since.is_some_and(|since| entry.ts < since)
            || collection.is_some_and(|collection| entry.collection != collection)
        {
            continue;
        }
        apply_entry_to_rollup(&mut rollup, &entry);
    }
    rollup
}

// ── Public API ────────────────────────────────────────────────────────────────────────────────

/// Record one token-savings measurement.  Best-effort: any I/O error is silently swallowed
/// so stats failures never fail or slow a recall.
///
/// `track = false` (set via `config.memory.track_savings = false`) skips recording entirely.
/// The statistics directory is resolved by [`stats_dir`] (env `ARTESIAN_STATS_DIR` →
/// `~/.artesian`).
pub fn record_savings(
    op: &str,
    collection: &str,
    returned_tokens: usize,
    baseline_tokens: usize,
    track: bool,
) {
    if !track {
        return;
    }
    record_savings_to_dir(
        &stats_dir(),
        op,
        collection,
        returned_tokens,
        baseline_tokens,
    );
}

/// Record one token-savings measurement with optional session and judge-cost metadata.
pub fn record_savings_with_metadata(
    op: &str,
    collection: &str,
    returned_tokens: usize,
    baseline_tokens: usize,
    metadata: TokenSavingsMetadata,
    track: bool,
) {
    if !track {
        return;
    }
    record_savings_to_dir_with_metadata(
        &stats_dir(),
        op,
        collection,
        returned_tokens,
        baseline_tokens,
        metadata,
    );
}

/// Load the cumulative token-savings rollup from the configured statistics directory.
///
/// When `since` is `Some`, re-aggregates from the JSONL log to apply the time filter;
/// otherwise returns the precomputed compact rollup instantly.
pub fn load_savings_rollup(since: Option<DateTime<Utc>>) -> TokenSavingsRollup {
    load_rollup_from_dir(&stats_dir(), since)
}

/// Re-aggregate the log for one collection and an optional time window.
pub fn load_savings_rollup_for_collection(
    collection: &str,
    since: Option<DateTime<Utc>>,
) -> TokenSavingsRollup {
    aggregate_from_log(&stats_dir().join(SAVINGS_LOG), since, Some(collection))
}

// ── Tests ─────────────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn make_temp_dir() -> PathBuf {
        let mut path = std::env::temp_dir();
        // Include pid + a counter to isolate parallel test runs.
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        path.push(format!("artesian-savings-test-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create temp dir");
        path
    }

    #[test]
    fn entry_fields_correct() {
        let entry = TokenSavingsEntry::new("memory.find", "artesian-memory", 40, 200);
        assert_eq!(entry.op, "memory.find");
        assert_eq!(entry.collection, "artesian-memory");
        assert_eq!(entry.returned_tokens, 40);
        assert_eq!(entry.baseline_tokens, 200);
        assert_eq!(entry.saved_tokens, 160);
        assert!(entry.session_id.is_none());
        assert!(entry.judge_costs.is_empty());
        // Timestamp is recent (within 10 seconds).
        let age = Utc::now().signed_duration_since(entry.ts);
        assert!(age.num_seconds() < 10);
    }

    #[test]
    fn saved_tokens_saturates_at_zero() {
        let entry = TokenSavingsEntry::new("memory.find", "col", 500, 100);
        assert_eq!(
            entry.saved_tokens, 0,
            "returned > baseline must not underflow"
        );
    }

    #[test]
    fn rollup_aggregates_multiple_recalls() {
        let dir = make_temp_dir();

        record_savings_to_dir(&dir, "memory.find", "col", 30, 300);
        record_savings_to_dir(&dir, "memory.context", "col", 20, 80);

        let rollup = load_rollup_from_dir(&dir, None);
        assert_eq!(rollup.calls, 2);
        assert_eq!(rollup.returned_total, 50);
        assert_eq!(rollup.baseline_total, 380);
        assert_eq!(rollup.saved_total, 330, "270 + 60");

        let find_op = rollup
            .by_op
            .get("memory.find")
            .expect("memory.find in by_op");
        assert_eq!(find_op.calls, 1);
        assert_eq!(find_op.saved_total, 270);

        let ctx_op = rollup
            .by_op
            .get("memory.context")
            .expect("memory.context in by_op");
        assert_eq!(ctx_op.calls, 1);
        assert_eq!(ctx_op.saved_total, 60);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn savings_filter_matches_the_exact_collection_and_time_window() {
        let dir = make_temp_dir();
        let since = Utc::now();
        record_savings_to_dir(&dir, "memory.find", "reference", 30, 300);
        record_savings_to_dir(&dir, "memory.find", "reference-copy", 50, 100);
        let path = dir.join(SAVINGS_LOG);
        let rollup = aggregate_from_log(&path, Some(since), Some("reference"));
        assert_eq!(rollup.calls, 1);
        assert_eq!(rollup.returned_total, 30);
        assert_eq!(
            aggregate_from_log(
                &path,
                Some(since + chrono::Duration::days(1)),
                Some("reference")
            )
            .calls,
            0
        );
        assert_eq!(load_rollup_from_dir(&dir, None).calls, 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn simultaneous_processes_keep_every_measurement() {
        const CHILD_DIR: &str = "ARTESIAN_TEST_SAVINGS_CHILD_DIR";
        const WRITERS: u64 = 8;
        const ENTRIES: u64 = 16;
        if let Some(dir) = std::env::var_os(CHILD_DIR) {
            for _ in 0..ENTRIES {
                let entry = TokenSavingsEntry::new("memory.find", "test", 10, 20);
                try_write_savings(Path::new(&dir), &entry).unwrap();
            }
            return;
        }
        let dir = make_temp_dir();
        let exe = std::env::current_exe().unwrap();
        let children: Vec<_> = (0..WRITERS)
            .map(|_| {
                std::process::Command::new(&exe)
                    .args([
                        "--exact",
                        "savings::tests::simultaneous_processes_keep_every_measurement",
                    ])
                    .env(CHILD_DIR, &dir)
                    .stdout(std::process::Stdio::null())
                    .spawn()
                    .unwrap()
            })
            .collect();
        for mut child in children {
            assert!(child.wait().unwrap().success());
        }
        let lines = fs::read_to_string(dir.join(SAVINGS_LOG)).unwrap();
        for line in lines.lines() {
            serde_json::from_str::<TokenSavingsEntry>(line).unwrap();
        }
        assert_eq!(lines.lines().count() as u64, WRITERS * ENTRIES);
        let rollup = read_snapshot(&dir.join(SAVINGS_ROLLUP)).unwrap().rollup;
        assert_eq!(rollup.calls, WRITERS * ENTRIES);
        assert_eq!(rollup.saved_total, 10 * WRITERS * ENTRIES);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn repairs_stale_or_invalid_rollup_from_complete_history() {
        let dir = make_temp_dir();
        let entry = TokenSavingsEntry::new("memory.find", "test", 2, 10);
        try_write_savings(&dir, &entry).unwrap();
        let mut log = fs::OpenOptions::new()
            .append(true)
            .open(dir.join(SAVINGS_LOG))
            .unwrap();
        writeln!(log, "{}", serde_json::to_string(&entry).unwrap()).unwrap();
        assert_eq!(load_rollup_from_dir(&dir, None).calls, 2);
        try_write_savings(&dir, &entry).unwrap();
        assert_eq!(
            read_snapshot(&dir.join(SAVINGS_ROLLUP))
                .unwrap()
                .rollup
                .calls,
            3
        );
        fs::write(dir.join(SAVINGS_ROLLUP), b"{bad").unwrap();
        try_write_savings(&dir, &entry).unwrap();
        assert_eq!(
            read_snapshot(&dir.join(SAVINGS_ROLLUP))
                .unwrap()
                .rollup
                .calls,
            4
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn damaged_history_is_preserved_when_rollup_cannot_be_rebuilt() {
        let dir = make_temp_dir();
        fs::write(dir.join(SAVINGS_LOG), b"{incomplete").unwrap();
        fs::write(dir.join(SAVINGS_ROLLUP), b"{damaged").unwrap();
        let entry = TokenSavingsEntry::new("memory.find", "test", 1, 2);
        assert!(try_write_savings(&dir, &entry).is_err());
        assert_eq!(fs::read(dir.join(SAVINGS_ROLLUP)).unwrap(), b"{damaged");
        let log = fs::read_to_string(dir.join(SAVINGS_LOG)).unwrap();
        let (original, appended) = log.split_once('\n').unwrap();
        assert_eq!(original, "{incomplete");
        assert_eq!(
            serde_json::from_str::<TokenSavingsEntry>(appended)
                .unwrap()
                .op,
            "memory.find"
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn since_filter_excludes_older_entries() {
        let dir = make_temp_dir();

        // Manually write an old entry directly to the JSONL log.
        let old_entry = TokenSavingsEntry {
            ts: DateTime::parse_from_rfc3339("2024-01-01T00:00:00Z")
                .unwrap()
                .with_timezone(&Utc),
            op: "memory.find".to_owned(),
            collection: "col".to_owned(),
            returned_tokens: 10,
            baseline_tokens: 100,
            saved_tokens: 90,
            session_id: None,
            judge_costs: Vec::new(),
            project: None,
            latency_ms: None,
            baseline_kind: None,
        };
        let log_path = dir.join(SAVINGS_LOG);
        std::fs::write(
            &log_path,
            format!("{}\n", serde_json::to_string(&old_entry).unwrap()),
        )
        .unwrap();

        // Write a recent entry via the normal path.
        record_savings_to_dir(&dir, "loop.recall", "col", 5, 50);

        let since = DateTime::parse_from_rfc3339("2025-01-01T00:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let rollup = load_rollup_from_dir(&dir, Some(since));
        assert_eq!(rollup.calls, 1, "only the recent entry should be counted");
        assert_eq!(rollup.by_op.get("loop.recall").map(|o| o.calls), Some(1));
        assert!(
            !rollup.by_op.contains_key("memory.find"),
            "old entry excluded"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stats_write_failure_does_not_panic() {
        // Path underneath /dev/null cannot be a directory — write must fail silently.
        let bad_dir = PathBuf::from("/dev/null/artesian-savings-cannot-exist");
        // Must not panic or return an error.
        record_savings_to_dir(&bad_dir, "memory.find", "col", 10, 100);
    }

    #[test]
    fn json_shape_has_required_fields() {
        let rollup = TokenSavingsRollup {
            calls: 3,
            saved_total: 150,
            by_session: HashMap::new(),
            by_judge: HashMap::new(),
            by_op: [(
                "memory.find".to_owned(),
                OpSavings {
                    calls: 3,
                    saved_total: 150,
                    ..Default::default()
                },
            )]
            .into_iter()
            .collect(),
            ..Default::default()
        };
        let json = serde_json::to_string(&rollup).unwrap();
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert!(v.get("calls").is_some(), "calls field");
        assert!(v.get("saved_total").is_some(), "saved_total field");
        assert!(v.get("by_op").is_some(), "by_op field");
        assert!(
            v.get("judge_cost_total").is_some(),
            "judge_cost_total field"
        );
        assert!(v["by_op"]["memory.find"]["calls"].as_u64() == Some(3));
    }

    #[test]
    fn returns_empty_rollup_when_no_data() {
        let dir = make_temp_dir();
        let rollup = load_rollup_from_dir(&dir, None);
        assert_eq!(rollup.calls, 0);
        assert_eq!(rollup.saved_total, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rollup_tracks_session_and_judge_costs() {
        let dir = make_temp_dir();
        let metadata = TokenSavingsMetadata::session("session-a").with_judge_costs(vec![
            JudgeTokenCost::new("cheap", 11, 3),
            JudgeTokenCost::new("frontier", 17, 5),
        ]);

        record_savings_to_dir_with_metadata(&dir, "qualify.reject", "col", 0, 80, metadata);

        let rollup = load_rollup_from_dir(&dir, None);
        assert_eq!(rollup.saved_total, 80);
        assert_eq!(rollup.by_session["session-a"].saved_total, 80);
        assert_eq!(rollup.judge_cost_total, 36);
        assert_eq!(rollup.by_judge["cheap"].total_tokens, 14);
        assert_eq!(rollup.by_judge["frontier"].completion_total, 5);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn telemetry_v2_hashes_session_tracks_harness_and_ops_and_legacy_rollup() {
        let dir = make_temp_dir();
        let raw_session = "550e8400-e29b-41d4-a716-446655440000";

        // Read with 0 hits -> denominator stays 0, ratio must emit JSON null (not 0.0).
        record_savings_to_dir_with_metadata(
            &dir,
            "memory.find",
            "col",
            0,
            0,
            TokenSavingsMetadata::session(raw_session)
                .with_harness("Antigravity-Client")
                .with_hits(0),
        );
        let zero_json = fs::read_to_string(dir.join(TELEMETRY_V2_ROLLUP)).unwrap();
        assert!(!zero_json.contains(raw_session), "raw session leaked");
        let zero_val: serde_json::Value = serde_json::from_str(&zero_json).unwrap();
        assert!(
            zero_val["recall_to_use_ratio"].is_null(),
            "zero denominator must emit null, got {zero_val}"
        );
        assert!(zero_val.get("recall_to_use_ratio").is_some());

        // Read with hits, write, qualify.reject, mark_used, hook, hook.skipped.
        record_savings_to_dir_with_metadata(
            &dir,
            "memory.context",
            "col",
            40,
            160,
            TokenSavingsMetadata::session(raw_session)
                .with_harness("claude-desktop")
                .with_hits(3),
        );
        record_savings_to_dir_with_metadata(
            &dir,
            "memory.store",
            "col",
            0,
            0,
            TokenSavingsMetadata::session(raw_session).with_harness("codex"),
        );
        record_savings_to_dir_with_metadata(
            &dir,
            "qualify.reject",
            "col",
            0,
            90,
            TokenSavingsMetadata::session(raw_session).with_harness("pi"),
        );
        record_savings_to_dir_with_metadata(
            &dir,
            "memory.mark_used",
            "col",
            0,
            0,
            TokenSavingsMetadata::session(raw_session).with_harness("claude-code"),
        );
        record_savings_to_dir_with_metadata(
            &dir,
            "hook.prompt_submit",
            "col",
            20,
            80,
            TokenSavingsMetadata::session(raw_session)
                .with_harness("openbot")
                .with_hook_latency_ms(12),
        );
        record_savings_to_dir_with_metadata(
            &dir,
            "hook.skipped",
            "col",
            0,
            0,
            TokenSavingsMetadata::session(raw_session)
                .with_harness("openbot")
                .with_hook_latency_ms(2),
        );

        let rollup_json = fs::read_to_string(dir.join(TELEMETRY_V2_ROLLUP)).unwrap();
        let log_text = fs::read_to_string(dir.join(TELEMETRY_V2_LOG)).unwrap();
        assert!(!rollup_json.contains(raw_session), "raw session in rollup");
        assert!(!log_text.contains(raw_session), "raw session in log");
        for forbidden in ["query", "prompt", "content", "ticket", "email"] {
            assert!(
                !rollup_json.contains(&format!("\"{forbidden}\"")),
                "unexpected PII/body key {forbidden} in telemetry_v2.json"
            );
            assert!(
                !log_text.contains(&format!("\"{forbidden}\"")),
                "unexpected PII/body key {forbidden} in telemetry_v2.jsonl"
            );
        }

        let rollup = load_telemetry_v2_from_dir(&dir);
        assert_eq!(rollup.version, 2);
        assert_eq!(rollup.read_calls, 2);
        assert_eq!(rollup.read_calls_with_hits, 1);
        assert_eq!(rollup.write_calls, 1);
        assert_eq!(rollup.write_rejected_qualify, 1);
        assert_eq!(rollup.mark_used_calls, 1);
        assert_eq!(rollup.hook_invocations, 2);
        assert_eq!(rollup.hook_skipped, 1);
        assert_eq!(rollup.recall_to_use_ratio, Some(1.0));
        assert_eq!(rollup.tokens_returned, 60);
        assert_eq!(rollup.tokens_corpus_baseline, 330);
        assert_eq!(rollup.tokens_saved_vs_baseline, 270);
        assert!(rollup.hook_latency_ms_p50.is_some());
        assert!(rollup.hook_latency_ms_p95.is_some());

        // Hashed session key is 16 lowercase hex chars.
        assert_eq!(rollup.by_session.len(), 1);
        let (session_key, _) = rollup.by_session.iter().next().unwrap();
        assert_eq!(session_key.len(), 16);
        assert!(
            session_key
                .chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
        );

        // Harness normalization verified.
        assert_eq!(rollup.by_harness["agy"].read_calls, 1);
        assert_eq!(rollup.by_harness["agy"].recall_to_use_ratio, None);
        assert_eq!(rollup.by_harness["claude-code"].read_calls_with_hits, 1);
        assert_eq!(rollup.by_harness["claude-code"].mark_used_calls, 1);
        assert_eq!(rollup.by_harness["codex"].write_calls, 1);
        assert_eq!(rollup.by_harness["pi"].write_rejected_qualify, 1);
        assert_eq!(rollup.by_harness["openbot"].hook_invocations, 2);
        assert_eq!(rollup.by_harness["openbot"].hook_skipped, 1);

        // Legacy token_savings.json still updated.
        let legacy = load_rollup_from_dir(&dir, None);
        assert_eq!(legacy.calls, 7);
        assert_eq!(legacy.saved_total, 270);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn telemetry_v2_ratio_null_serialized_explicitly() {
        let rollup = TelemetryV2Rollup::default();
        let value = serde_json::to_value(&rollup).unwrap();
        assert!(value.get("recall_to_use_ratio").is_some());
        assert!(value["recall_to_use_ratio"].is_null());
        assert!(value["hook_latency_ms_p50"].is_null());
        assert!(value["hook_latency_ms_p95"].is_null());
    }

    #[test]
    fn harness_normalization_maps_known_clients() {
        assert_eq!(normalize_harness_name(Some("antigravity-client")), "agy");
        assert_eq!(normalize_harness_name(Some("AGY")), "agy");
        assert_eq!(normalize_harness_name(Some("claude-code")), "claude-code");
        assert_eq!(
            normalize_harness_name(Some("Claude Desktop")),
            "claude-code"
        );
        assert_eq!(normalize_harness_name(Some("codex")), "codex");
        assert_eq!(normalize_harness_name(Some("pi")), "pi");
        assert_eq!(normalize_harness_name(Some("piaduct")), "pi");
        assert_eq!(normalize_harness_name(Some("OpenBot")), "openbot");
        assert_eq!(normalize_harness_name(None), "unknown");
    }

    #[test]
    fn record_hook_telemetry_and_optional_fields_roundtrip() {
        let dir = make_temp_dir();
        record_savings_to_dir_with_metadata(
            &dir,
            "memory.find",
            "col",
            40,
            200,
            TokenSavingsMetadata::default()
                .with_project("artesian")
                .with_latency_ms(17)
                .with_baseline_kind("scoped_candidates"),
        );
        let savings_line = fs::read_to_string(dir.join(SAVINGS_LOG)).unwrap();
        let savings_json: serde_json::Value = serde_json::from_str(savings_line.trim()).unwrap();
        assert_eq!(savings_json["project"], "artesian");
        assert_eq!(savings_json["latency_ms"], 17);
        assert_eq!(savings_json["baseline_kind"], "scoped_candidates");

        // Legacy entries without optional fields deserialize cleanly.
        let legacy: TokenSavingsEntry = serde_json::from_str(
            r#"{"ts":"2026-01-01T00:00:00Z","op":"memory.find","collection":"col","returned_tokens":1,"baseline_tokens":2,"saved_tokens":1}"#,
        )
        .unwrap();
        assert_eq!(legacy.project, None);
        assert_eq!(legacy.latency_ms, None);
        assert_eq!(legacy.baseline_kind, None);

        record_hook_telemetry_to_dir(
            &dir,
            "Antigravity",
            "pre_invocation",
            Some("artesian"),
            true,
            false,
            9,
        );
        record_hook_telemetry_to_dir(
            &dir,
            "Antigravity",
            "pre_invocation",
            Some("artesian"),
            false,
            true,
            1,
        );
        let v2_lines = fs::read_to_string(dir.join(TELEMETRY_V2_LOG)).unwrap();
        let parsed: Vec<serde_json::Value> = v2_lines
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(parsed.len(), 3);
        assert_eq!(parsed[0]["project"], "artesian");
        assert_eq!(parsed[0]["latency_ms"], 17);
        assert_eq!(parsed[0]["baseline_kind"], "scoped_candidates");
        assert_eq!(parsed[1]["op"], "hook.pre_invocation");
        assert_eq!(parsed[1]["kind"], "hook");
        assert_eq!(parsed[1]["hits_count"], 1);
        assert_eq!(parsed[1]["hook_latency_ms"], 9);
        assert_eq!(parsed[2]["kind"], "hook_skipped");
        assert_eq!(parsed[2]["hits_count"], 0);
        assert_eq!(parsed[2]["hook_latency_ms"], 1);

        let rollup = load_telemetry_v2_from_dir(&dir);
        assert_eq!(rollup.hook_invocations, 2);
        assert_eq!(rollup.hook_skipped, 1);
        assert_eq!(rollup.by_harness["agy"].hook_invocations, 2);
        assert_eq!(rollup.by_harness["agy"].hook_skipped, 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn record_hook_telemetry_with_tokens_logs_returned_without_saving() {
        let dir = make_temp_dir();
        record_hook_telemetry_with_tokens_to_dir(
            &dir,
            "claude-code",
            "prompt-submit",
            Some("demo-project"),
            true,
            false,
            14,
            185,
        );
        let log_line = fs::read_to_string(dir.join(TELEMETRY_V2_LOG)).unwrap();
        let entry: serde_json::Value = serde_json::from_str(log_line.trim()).unwrap();
        assert_eq!(entry["op"], "hook.prompt-submit");
        assert_eq!(entry["kind"], "hook");
        assert_eq!(entry["project"], "demo-project");
        assert_eq!(entry["returned_tokens"], 185);
        assert_eq!(entry["corpus_baseline_tokens"], 0);
        assert_eq!(entry["saved_tokens"], 0);
        assert!(entry.get("embed_ms").is_none());
        assert!(entry.get("search_ms").is_none());
        assert!(entry.get("rerank_ms").is_none());

        let rollup = load_telemetry_v2_from_dir(&dir);
        assert_eq!(rollup.tokens_returned, 185);
        assert_eq!(rollup.tokens_corpus_baseline, 0);
        assert_eq!(rollup.tokens_saved_vs_baseline, 0);
        assert_eq!(rollup.hook_invocations, 1);
        assert_eq!(rollup.hook_skipped, 0);

        let meta = TokenSavingsMetadata::default()
            .with_harness("pi")
            .with_embed_ms(4)
            .with_search_ms(11)
            .with_rerank_ms(6);
        let timed = build_telemetry_v2_entry(&dir, Utc::now(), "memory.find", "col", 50, 50, &meta);
        let timed_json = serde_json::to_value(&timed).unwrap();
        assert_eq!(timed_json["embed_ms"], 4);
        assert_eq!(timed_json["search_ms"], 11);
        assert_eq!(timed_json["rerank_ms"], 6);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn record_mark_used_telemetry_tracks_without_inflating_savings() {
        let dir = make_temp_dir();
        record_mark_used_telemetry_to_dir(
            &dir,
            "claude-code",
            "memory.mark_used",
            Some("demo-project"),
            2,
        );
        let log_line = fs::read_to_string(dir.join(TELEMETRY_V2_LOG)).unwrap();
        let entry: serde_json::Value = serde_json::from_str(log_line.trim()).unwrap();
        assert_eq!(entry["kind"], "mark_used");
        assert_eq!(entry["op"], "memory.mark_used");
        assert_eq!(entry["project"], "demo-project");
        assert_eq!(entry["hits_count"], 2);
        assert_eq!(entry["saved_tokens"], 0);

        let rollup = load_telemetry_v2_from_dir(&dir);
        assert_eq!(rollup.mark_used_calls, 1);
        assert_eq!(rollup.tokens_saved_vs_baseline, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn detect_harness_prefers_artesian_harness_over_env_sniffing() {
        let overridden = detect_harness_from(
            |key| match key {
                "ARTESIAN_HARNESS" => Some("  PI  ".to_string()),
                "CODEX_THREAD_ID" => Some("thread-1".to_string()),
                "ANTIGRAVITY_LS_ADDRESS" => Some("127.0.0.1:9999".to_string()),
                "CLAUDE_PROJECT_DIR" => Some("/tmp/project".to_string()),
                _ => None,
            },
            |prefix| prefix == "OPENBOT_",
        );
        assert_eq!(overridden, "pi");

        let blank_override = detect_harness_from(
            |key| match key {
                "ARTESIAN_HARNESS" => Some("   ".to_string()),
                "CLAUDE_PROJECT_DIR" => Some("/tmp/project".to_string()),
                _ => None,
            },
            |_| false,
        );
        assert_eq!(blank_override, "claude-code");

        let custom = detect_harness_from(
            |key| match key {
                "ARTESIAN_HARNESS" => Some(" My-Tool ".to_string()),
                _ => None,
            },
            |_| false,
        );
        assert_eq!(custom, "my-tool");

        let pi_session = detect_harness_from(
            |key| match key {
                "PI_SESSION_ID" => Some("pi-123".to_string()),
                _ => None,
            },
            |_| false,
        );
        assert_eq!(pi_session, "pi");

        let openbot = detect_harness_from(|_| None, |prefix| prefix == "OPENBOT_");
        assert_eq!(openbot, "openbot");

        let fallback = detect_harness_from(|_| None, |_| false);
        assert_eq!(fallback, "unknown");
    }

    #[test]
    fn skip_reason_tracks_fallback_empty_backend_in_rollup() {
        let dir = std::env::temp_dir().join(format!(
            "artesian-skip-reason-{}-{}",
            std::process::id(),
            Utc::now().timestamp_nanos_opt().unwrap_or_default()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let meta = TokenSavingsMetadata::default()
            .with_harness("codex")
            .with_event_kind(TelemetryEventKind::HookSkipped)
            .with_skip_reason(SkipReason::FallbackEmptyBackend);
        let entry = build_telemetry_v2_entry(&dir, Utc::now(), "hook.start", "hooks", 0, 0, &meta);
        assert_eq!(entry.skip_reason, Some(SkipReason::FallbackEmptyBackend));
        let mut rollup = TelemetryV2Rollup::default();
        apply_v2_entry_to_rollup(&mut rollup, &entry);
        assert_eq!(
            rollup.by_skip_reason.get("fallback_empty_backend"),
            Some(&1)
        );
        assert_eq!(rollup.hook_skipped, 1);
        let _ = fs::remove_dir_all(&dir);
    }
}
