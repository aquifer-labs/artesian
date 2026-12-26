// SPDX-License-Identifier: Apache-2.0

//! Canonical `task_ref` grammar, 5-stage deterministic auto-parser, qualified `WorkItemKey`,
//! and final-parsed-URL validator (§1 & §5.1.1 of `spec_task_spine.md`).

use std::{collections::BTreeSet, fmt, str::FromStr, sync::LazyLock};

use percent_encoding::{AsciiSet, CONTROLS, utf8_percent_encode};
use regex::Regex;
use serde::{Deserialize, Serialize};
use url::{Host, Url};

use crate::{MemoryError, MemoryResult, graph::MAX_ENTITY_CHARS};

/// Node ID prefix for work-item nodes in the graph and Qdrant payload.
pub const WORK_ITEM_PREFIX: &str = "work_item:";

/// Legacy headrace node ID prefix (read-compatible only).
pub const LEGACY_TASK_PREFIX: &str = "task:";

/// Maximum Unicode scalar length of `work_item:<task_ref>` (matches `graph::MAX_ENTITY_CHARS`).
pub const MAX_WORK_ITEM_NODE_CHARS: usize = MAX_ENTITY_CHARS;

/// Maximum Unicode scalar length of `<task_ref>` itself (`128 - "work_item:".len()`).
pub const MAX_TASK_REF_CHARS: usize = MAX_WORK_ITEM_NODE_CHARS - WORK_ITEM_PREFIX.len();

/// Maximum byte size scanned per record by [`parse_task_refs`].
pub const MAX_PARSE_INPUT_BYTES: usize = 64 * 1024;

/// Built-in canonical tracker providers.
pub const BUILTIN_PROVIDERS: &[&str] = &[
    "jira", "asana", "notion", "linear", "trello", "gh", "gh-pr", "obs", "local",
];

/// Strict RFC 3986 unreserved set for path-segment substitution encoding.
const PATH_SEGMENT_ENCODE_SET: &AsciiSet = &CONTROLS
    .add(b' ')
    .add(b'"')
    .add(b'#')
    .add(b'%')
    .add(b'&')
    .add(b'/')
    .add(b'<')
    .add(b'>')
    .add(b'?')
    .add(b'@')
    .add(b'[')
    .add(b'\\')
    .add(b']')
    .add(b'^')
    .add(b'`')
    .add(b'{')
    .add(b'|')
    .add(b'}')
    .add(b':')
    .add(b'+')
    .add(b'=');

/// Strict query-value encoding set.
const QUERY_VALUE_ENCODE_SET: &AsciiSet = PATH_SEGMENT_ENCODE_SET;

static CUSTOM_PROVIDER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[a-z0-9]+(?:-[a-z0-9]+)*$").expect("valid provider regex"));
static TICKET_10_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[A-Z]{1,10}[A-Z0-9]*-\d{1,10}$").expect("valid ticket regex"));
static ASANA_KEY_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(?:[A-Z]{1,10}[A-Z0-9]*-\d{1,12}|\d{1,20})$").expect("valid asana regex")
});
static TRELLO_KEY_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[A-Z0-9_]{1,24}-\d{1,10}$").expect("valid trello regex"));
static GH_KEY_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^[a-z0-9-]{1,39}/[a-z0-9._-]{1,100}#\d{1,10}$").expect("valid gh regex")
});
static OBS_SEG_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[A-Za-z0-9._-]+$").expect("valid obs seg regex"));
static OBS_ANCHOR_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[A-Za-z0-9_-]+$").expect("valid obs anchor regex"));
static LOCAL_KEY_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^T-(\d{1,10})$").expect("valid local regex"));

// Auto-parser stage regexes (bounded, linear-time, no backtracking).
static EXPLICIT_PREFIX_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?:^|[\s(\[{,;])([A-Za-z0-9][A-Za-z0-9-]*:[^\s)\]},;<>'&]+)")
        .expect("stage1 regex")
});
static GH_PR_PHRASE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\bpr\s+([a-z0-9][a-z0-9-]{0,38}/[a-z0-9._-]{1,100}#\d{1,10})\b")
        .expect("gh pr phrase regex")
});
static GH_URL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)https://github\.com/([a-z0-9][a-z0-9-]{0,38})/([a-z0-9._-]{1,100})/(pull|issues)/(\d{1,10})",
    )
    .expect("gh url regex")
});
static GH_BARE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?:^|[\s(\[{,;])([A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9._-]{1,100}#\d{1,10})(?:$|[\s)\]},;])",
    )
    .expect("gh bare regex")
});
static OBS_WIKILINK_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\[\[([^\]|#\r\n]+)#([^\]|\r\n]+)(?:\|[^\]]*)?\]\]").expect("obs wikilink regex")
});
static OBS_BARE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?:^|[\s(\[{,;])([A-Za-z0-9._-]+/[A-Za-z0-9._/-]+#[A-Za-z0-9_-]+)(?:$|[\s)\]},;])")
        .expect("obs bare regex")
});
static LOCAL_BARE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(T-\d{1,10})\b").expect("local bare regex"));
static UNRESOLVED_BARE_KEY_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b([A-Z][A-Z0-9]{1,9}-\d{1,10})\b").expect("unresolved key regex")
});
static URL_TOKEN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"https://[^\s)\]},;<>']+").expect("url token regex"));

/// Qualified identity for a work item across collections and scopes.
///
/// Two projects can independently mint `local:T-001` or `obs:projects/foo#T-12`;
/// grouping, caches, inverse lookups, detail resolution, and DAG traversal MUST
/// key by this tuple rather than bare `task_ref`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct WorkItemKey {
    pub collection: String,
    pub resolved_scope: String,
    pub canonical_task_ref: String,
}

impl WorkItemKey {
    pub fn new(
        collection: impl Into<String>,
        resolved_scope: impl Into<String>,
        canonical_task_ref: impl Into<String>,
    ) -> MemoryResult<Self> {
        let collection = collection.into().trim().to_string();
        if collection.is_empty() {
            return Err(MemoryError::InvalidFile(
                "WorkItemKey.collection must not be empty".into(),
            ));
        }
        let resolved_scope = resolved_scope.into().trim().to_string();
        let parsed = TaskRef::parse(&canonical_task_ref.into())?;
        Ok(Self {
            collection,
            resolved_scope,
            canonical_task_ref: parsed.canonical,
        })
    }

    pub fn node_id(&self) -> String {
        format!("{WORK_ITEM_PREFIX}{}", self.canonical_task_ref)
    }
}

impl fmt::Display for WorkItemKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}::{}::{}",
            self.collection, self.resolved_scope, self.canonical_task_ref
        )
    }
}

/// Validated, normalized canonical `<provider>:<key>` task reference.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TaskRef {
    pub provider: String,
    pub key: String,
    pub canonical: String,
}

impl TaskRef {
    /// Parse and normalize an explicit `<provider>:<key>` string.
    pub fn parse(raw: &str) -> MemoryResult<Self> {
        if raw.chars().any(char::is_control) {
            return Err(MemoryError::InvalidFile(format!(
                "invalid task_ref {raw:?}: contains control character"
            )));
        }
        let trimmed = raw.trim();
        let (provider_raw, key_raw) = trimmed.split_once(':').ok_or_else(|| {
            MemoryError::InvalidFile(format!(
                "invalid task_ref {raw:?}: expected canonical <provider>:<key>"
            ))
        })?;
        Self::from_parts(provider_raw, key_raw)
    }

    /// Normalize and validate `(provider, key)`.
    pub fn from_parts(provider_raw: &str, key_raw: &str) -> MemoryResult<Self> {
        let provider = normalize_provider(provider_raw)?;
        let key = normalize_key(&provider, key_raw)?;
        let canonical = format!("{provider}:{key}");
        let node_len = WORK_ITEM_PREFIX.chars().count() + canonical.chars().count();
        if node_len > MAX_WORK_ITEM_NODE_CHARS {
            return Err(MemoryError::InvalidFile(format!(
                "task_ref {canonical:?} exceeds {MAX_TASK_REF_CHARS} Unicode scalars (work_item node_id would be {node_len} > {MAX_WORK_ITEM_NODE_CHARS})"
            )));
        }
        Ok(Self {
            provider,
            key,
            canonical,
        })
    }

    /// Graph `node_id` form (`work_item:<provider>:<key>`).
    pub fn node_id(&self) -> String {
        format!("{WORK_ITEM_PREFIX}{}", self.canonical)
    }

    /// Returns `(owner, repo, number)` for `gh` and `gh-pr` refs.
    pub fn github_parts(&self) -> Option<(&str, &str, &str)> {
        if !matches!(self.provider.as_str(), "gh" | "gh-pr") {
            return None;
        }
        let (owner_repo, number) = self.key.split_once('#')?;
        let (owner, repo) = owner_repo.split_once('/')?;
        Some((owner, repo, number))
    }

    /// Returns `(path, anchor)` for `obs` refs.
    pub fn obsidian_parts(&self) -> Option<(&str, &str)> {
        if self.provider != "obs" {
            return None;
        }
        self.key.split_once('#')
    }
}

impl fmt::Display for TaskRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.canonical)
    }
}

impl FromStr for TaskRef {
    type Err = MemoryError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

/// Validate a `work_item:<canonical task_ref>` graph endpoint and return its parsed [`TaskRef`].
pub fn validate_work_item_node_id(node_id: &str) -> MemoryResult<TaskRef> {
    let trimmed = node_id.trim();
    if trimmed.chars().count() > MAX_WORK_ITEM_NODE_CHARS {
        return Err(MemoryError::InvalidFile(format!(
            "work_item node_id {trimmed:?} exceeds {MAX_WORK_ITEM_NODE_CHARS} Unicode scalars"
        )));
    }
    let Some(rest) = trimmed.strip_prefix(WORK_ITEM_PREFIX) else {
        return Err(MemoryError::InvalidFile(format!(
            "expected work_item:<canonical task_ref> endpoint, got {trimmed:?}"
        )));
    };
    TaskRef::parse(rest)
}

/// Returns `true` if `endpoint` refers to a logical `work_item:` or legacy `task:` node
/// (case-insensitive prefix check, stripping any wrapping `node:` prefixes).
pub fn is_work_item_or_task_target(endpoint: &str) -> bool {
    let mut normalized = endpoint.trim().to_ascii_lowercase();
    while let Some(stripped) = normalized.strip_prefix("node:") {
        normalized = stripped.trim_start().to_string();
    }
    normalized.starts_with(WORK_ITEM_PREFIX) || normalized.starts_with(LEGACY_TASK_PREFIX)
}

fn normalize_provider(raw: &str) -> MemoryResult<String> {
    let provider = raw.trim().to_ascii_lowercase();
    if provider.is_empty() {
        return Err(MemoryError::InvalidFile(
            "task_ref provider must not be empty".into(),
        ));
    }
    if !CUSTOM_PROVIDER_RE.is_match(&provider) {
        return Err(MemoryError::InvalidFile(format!(
            "invalid task_ref provider {raw:?}"
        )));
    }
    Ok(provider)
}

fn reject_forbidden_chars(raw: &str, label: &str) -> MemoryResult<()> {
    for ch in raw.chars() {
        if ch.is_control()
            || ch.is_ascii_whitespace()
            || matches!(ch, '?' | '&' | '"' | '\'' | '\\')
        {
            return Err(MemoryError::InvalidFile(format!(
                "invalid {label} {raw:?}: contains forbidden character {ch:?}"
            )));
        }
    }
    Ok(())
}

fn normalize_key(provider: &str, raw: &str) -> MemoryResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(MemoryError::InvalidFile(format!(
            "task_ref key for provider {provider:?} must not be empty"
        )));
    }
    reject_forbidden_chars(trimmed, "task_ref key")?;

    match provider {
        "jira" | "notion" | "linear" => {
            let upper = trimmed.to_ascii_uppercase();
            if !TICKET_10_RE.is_match(&upper) {
                return Err(MemoryError::InvalidFile(format!(
                    "invalid {provider} task_ref key {raw:?}"
                )));
            }
            Ok(upper)
        }
        "asana" => {
            let upper = trimmed.to_ascii_uppercase();
            if !ASANA_KEY_RE.is_match(&upper) {
                return Err(MemoryError::InvalidFile(format!(
                    "invalid asana task_ref key {raw:?}"
                )));
            }
            Ok(upper)
        }
        "trello" => {
            let upper = trimmed.to_ascii_uppercase();
            if !TRELLO_KEY_RE.is_match(&upper) {
                return Err(MemoryError::InvalidFile(format!(
                    "invalid trello task_ref key {raw:?}"
                )));
            }
            Ok(upper)
        }
        "gh" | "gh-pr" => {
            let lower = trimmed.to_ascii_lowercase();
            if !GH_KEY_RE.is_match(&lower) {
                return Err(MemoryError::InvalidFile(format!(
                    "invalid {provider} task_ref key {raw:?}: expected owner/repo#number"
                )));
            }
            Ok(lower)
        }
        "obs" => normalize_obs_key(trimmed),
        "local" => {
            let upper = trimmed.to_ascii_uppercase();
            let caps = LOCAL_KEY_RE.captures(&upper).ok_or_else(|| {
                MemoryError::InvalidFile(format!(
                    "invalid local task_ref key {raw:?}: expected T-<digits>"
                ))
            })?;
            let digits = caps.get(1).expect("capture group 1").as_str();
            let stripped = digits.trim_start_matches('0');
            let num_str = if stripped.is_empty() { "0" } else { stripped };
            let padded = if num_str.len() < 3 {
                format!("{num_str:0>3}")
            } else {
                num_str.to_string()
            };
            Ok(format!("T-{padded}"))
        }
        _ => {
            // Custom provider: printable non-whitespace VCHAR already verified.
            if !trimmed.is_ascii() {
                return Err(MemoryError::InvalidFile(format!(
                    "invalid custom task_ref key {raw:?}: expected printable ASCII"
                )));
            }
            Ok(trimmed.to_string())
        }
    }
}

fn normalize_obs_key(raw: &str) -> MemoryResult<String> {
    if raw.starts_with('/') || raw.contains('\\') {
        return Err(MemoryError::InvalidFile(format!(
            "invalid obs task_ref key {raw:?}: leading '/' and '\\\\' are forbidden"
        )));
    }
    let (path_raw, anchor_raw) = raw.split_once('#').ok_or_else(|| {
        MemoryError::InvalidFile(format!(
            "invalid obs task_ref key {raw:?}: expected <path>#<anchor>"
        ))
    })?;
    let path_no_md = path_raw.strip_suffix(".md").unwrap_or(path_raw);
    if path_no_md.is_empty() {
        return Err(MemoryError::InvalidFile(format!(
            "invalid obs task_ref key {raw:?}: path must not be empty"
        )));
    }
    let mut segments = Vec::new();
    for seg in path_no_md.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." || !OBS_SEG_RE.is_match(seg) {
            return Err(MemoryError::InvalidFile(format!(
                "invalid obs path segment {seg:?} in {raw:?}"
            )));
        }
        segments.push(seg);
    }
    let anchor_trimmed = anchor_raw.trim();
    if anchor_trimmed.is_empty() || !OBS_ANCHOR_RE.is_match(anchor_trimmed) {
        return Err(MemoryError::InvalidFile(format!(
            "invalid obs anchor {anchor_raw:?} in {raw:?}"
        )));
    }
    let anchor = if LOCAL_KEY_RE.is_match(&anchor_trimmed.to_ascii_uppercase()) {
        anchor_trimmed.to_ascii_uppercase()
    } else {
        anchor_trimmed.to_string()
    };
    Ok(format!("{}#{anchor}", segments.join("/")))
}

/// Tracker pattern configuration passed into [`parse_task_refs`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrackerPatternRule {
    pub provider: String,
    pub key_patterns: Vec<String>,
    pub base_url: Option<String>,
}

/// Configuration for the 5-stage deterministic [`parse_task_refs`] pipeline.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParseTaskRefsConfig {
    pub active_tracker: Option<TrackerPatternRule>,
    pub secondary_trackers: Vec<TrackerPatternRule>,
    pub local_fallback: bool,
    pub allowed_origins: Vec<String>,
    pub allow_loopback_http: bool,
}

/// Result of running [`parse_task_refs`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParsedTaskRefs {
    pub refs: Vec<TaskRef>,
    pub primary_ref: Option<TaskRef>,
    pub secondary_refs: Vec<TaskRef>,
    /// Bare key-like tokens that matched no configured tracker and were NOT guessed.
    pub unresolved_tokens: Vec<String>,
}

/// Deterministic, non-LLM 5-stage task reference parser (§1.2).
///
/// Stage 1: Explicit canonical `<provider>:<key>` prefix.
/// Stage 2: GitHub (`gh-pr:`, PR/issue URLs, `PR owner/repo#N`, bare `owner/repo#N`),
///          Obsidian (`[[path#anchor]]`, `path#anchor`), and configured tracker `base_url` prefixes.
/// Stage 3: Active project `key_patterns`.
/// Stage 4: Declared `secondary_trackers` in order.
/// Stage 5: Bare `T-N` -> `local:T-NNN` when `local_fallback = true`; unmatched bare keys
///          are never guessed into a provider.
pub fn parse_task_refs(
    input: &str,
    config: &ParseTaskRefsConfig,
    explicit_task_id: Option<&str>,
) -> MemoryResult<ParsedTaskRefs> {
    let bounded = truncate_utf8_bytes(input, MAX_PARSE_INPUT_BYTES);
    let mut claimed = vec![false; bounded.len()];
    let mut ordered_refs: Vec<TaskRef> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();

    let push_ref = |r: TaskRef, out: &mut Vec<TaskRef>, seen: &mut BTreeSet<String>| {
        if seen.insert(r.canonical.clone()) {
            out.push(r);
        }
    };

    // Compile stage 3 & 4 patterns up front so invalid configs fail fast.
    let active_patterns = compile_rule_patterns(config.active_tracker.as_ref())?;
    let mut secondary_patterns = Vec::new();
    for rule in &config.secondary_trackers {
        secondary_patterns.push(compile_rule_patterns(Some(rule))?);
    }

    // Track explicit caller-provided task_id (always wins as primary_ref).
    let explicit_primary =
        if let Some(tid) = explicit_task_id.map(str::trim).filter(|s| !s.is_empty()) {
            if let Ok(parsed) = TaskRef::parse(tid) {
                Some(parsed)
            } else {
                resolve_bare_key_against_rules(
                    tid,
                    &active_patterns,
                    &secondary_patterns,
                    config.local_fallback,
                )
            }
        } else {
            None
        };

    // Stage 1: Explicit canonical prefixes.
    for caps in EXPLICIT_PREFIX_RE.captures_iter(bounded) {
        let m = caps.get(1).expect("group 1");
        let token = m.as_str().trim_end_matches(['.', ':', ',', ';']);
        if is_non_task_scheme(token) {
            continue;
        }
        if let Some((prov, _)) = token.split_once(':') {
            let prov_lower = prov.to_ascii_lowercase();
            // Restrict stage 1 auto-extraction to known providers or explicitly configured ones.
            let known = BUILTIN_PROVIDERS.contains(&prov_lower.as_str())
                || config
                    .active_tracker
                    .as_ref()
                    .is_some_and(|r| r.provider.eq_ignore_ascii_case(&prov_lower))
                || config
                    .secondary_trackers
                    .iter()
                    .any(|r| r.provider.eq_ignore_ascii_case(&prov_lower));
            if !known {
                continue;
            }
            if let Ok(parsed) = TaskRef::parse(token) {
                mark_claimed(&mut claimed, m.start(), m.start() + token.len());
                push_ref(parsed, &mut ordered_refs, &mut seen);
            }
        }
    }

    // Stage 2a: GitHub URLs (https://github.com/owner/repo/{pull|issues}/N).
    for caps in GH_URL_RE.captures_iter(bounded) {
        let full = caps.get(0).expect("group 0");
        if range_claimed(&claimed, full.start(), full.end()) {
            continue;
        }
        let owner = caps.get(1).unwrap().as_str();
        let repo = caps.get(2).unwrap().as_str();
        let kind = caps.get(3).unwrap().as_str();
        let num = caps.get(4).unwrap().as_str();
        let provider = if kind.eq_ignore_ascii_case("pull") {
            "gh-pr"
        } else {
            "gh"
        };
        if let Ok(parsed) = TaskRef::from_parts(provider, &format!("{owner}/{repo}#{num}")) {
            mark_claimed(&mut claimed, full.start(), full.end());
            push_ref(parsed, &mut ordered_refs, &mut seen);
        }
    }

    // Stage 2b: Configured tracker base_url prefixes (validated final URLs only).
    let mut base_url_rules: Vec<(&TrackerPatternRule, String)> = Vec::new();
    if let Some(ref rule) = config.active_tracker {
        if let Some(ref base) = rule.base_url {
            base_url_rules.push((rule, base.clone()));
        }
    }
    for rule in &config.secondary_trackers {
        if let Some(ref base) = rule.base_url {
            base_url_rules.push((rule, base.clone()));
        }
    }
    if !base_url_rules.is_empty() {
        for m in URL_TOKEN_RE.find_iter(bounded) {
            if range_claimed(&claimed, m.start(), m.end()) {
                continue;
            }
            let raw_url = m.as_str().trim_end_matches('.');
            for (rule, base) in &base_url_rules {
                let mut origins = config.allowed_origins.clone();
                if let Ok(base_origin) = origin_string(base) {
                    if !origins.contains(&base_origin) {
                        origins.push(base_origin);
                    }
                }
                let policy = UrlValidationPolicy {
                    allowed_origins: &origins,
                    allow_loopback_http: config.allow_loopback_http,
                    obsidian_vault: None,
                };
                if validate_external_url(raw_url, &policy).is_err() {
                    continue;
                }
                if let Some(suffix) = raw_url.strip_prefix(base.as_str()) {
                    let candidate = suffix
                        .split(&['?', '#'][..])
                        .next()
                        .unwrap_or(suffix)
                        .trim_matches('/');
                    if let Ok(parsed) = TaskRef::from_parts(&rule.provider, candidate) {
                        mark_claimed(&mut claimed, m.start(), m.start() + raw_url.len());
                        push_ref(parsed, &mut ordered_refs, &mut seen);
                        break;
                    }
                }
            }
        }
    }

    // Stage 2c: Explicit PR phrase ("PR owner/repo#456").
    for caps in GH_PR_PHRASE_RE.captures_iter(bounded) {
        let full = caps.get(0).unwrap();
        if range_claimed(&claimed, full.start(), full.end()) {
            continue;
        }
        let key = caps.get(1).unwrap().as_str();
        if let Ok(parsed) = TaskRef::from_parts("gh-pr", key) {
            mark_claimed(&mut claimed, full.start(), full.end());
            push_ref(parsed, &mut ordered_refs, &mut seen);
        }
    }

    // Stage 2d: Bare GitHub issue ("owner/repo#123").
    for caps in GH_BARE_RE.captures_iter(bounded) {
        let m = caps.get(1).unwrap();
        if range_claimed(&claimed, m.start(), m.end()) {
            continue;
        }
        if let Ok(parsed) = TaskRef::from_parts("gh", m.as_str()) {
            mark_claimed(&mut claimed, m.start(), m.end());
            push_ref(parsed, &mut ordered_refs, &mut seen);
        }
    }

    // Stage 2e: Obsidian wikilink ("[[projects/foo#T-12]]").
    for caps in OBS_WIKILINK_RE.captures_iter(bounded) {
        let full = caps.get(0).unwrap();
        if range_claimed(&claimed, full.start(), full.end()) {
            continue;
        }
        let path = caps.get(1).unwrap().as_str().trim();
        let anchor = caps.get(2).unwrap().as_str().trim();
        if let Ok(parsed) = TaskRef::from_parts("obs", &format!("{path}#{anchor}")) {
            mark_claimed(&mut claimed, full.start(), full.end());
            push_ref(parsed, &mut ordered_refs, &mut seen);
        }
    }

    // Stage 2f: Bare Obsidian path#anchor ("projects/foo#T-12").
    for caps in OBS_BARE_RE.captures_iter(bounded) {
        let m = caps.get(1).unwrap();
        if range_claimed(&claimed, m.start(), m.end()) {
            continue;
        }
        if let Ok(parsed) = TaskRef::from_parts("obs", m.as_str()) {
            mark_claimed(&mut claimed, m.start(), m.end());
            push_ref(parsed, &mut ordered_refs, &mut seen);
        }
    }

    // Stage 3: Active project key_patterns.
    for (provider, regex) in &active_patterns {
        for caps in regex.captures_iter(bounded) {
            let m = caps.get(1).unwrap();
            if range_claimed(&claimed, m.start(), m.end()) {
                continue;
            }
            if let Ok(parsed) = TaskRef::from_parts(provider, m.as_str()) {
                mark_claimed(&mut claimed, m.start(), m.end());
                push_ref(parsed, &mut ordered_refs, &mut seen);
            }
        }
    }

    // Stage 4: Secondary configured trackers in declared order.
    for group in &secondary_patterns {
        for (provider, regex) in group {
            for caps in regex.captures_iter(bounded) {
                let m = caps.get(1).unwrap();
                if range_claimed(&claimed, m.start(), m.end()) {
                    continue;
                }
                if let Ok(parsed) = TaskRef::from_parts(provider, m.as_str()) {
                    mark_claimed(&mut claimed, m.start(), m.end());
                    push_ref(parsed, &mut ordered_refs, &mut seen);
                }
            }
        }
    }

    // Stage 5: Bare T-N local fallback; unmatched bare keys are NOT guessed.
    if config.local_fallback {
        for caps in LOCAL_BARE_RE.captures_iter(bounded) {
            let m = caps.get(1).unwrap();
            if range_claimed(&claimed, m.start(), m.end()) {
                continue;
            }
            if let Ok(parsed) = TaskRef::from_parts("local", m.as_str()) {
                mark_claimed(&mut claimed, m.start(), m.end());
                push_ref(parsed, &mut ordered_refs, &mut seen);
            }
        }
    }

    let mut unresolved_tokens = Vec::new();
    let mut unresolved_seen = BTreeSet::new();
    for caps in UNRESOLVED_BARE_KEY_RE.captures_iter(bounded) {
        let m = caps.get(1).unwrap();
        if range_claimed(&claimed, m.start(), m.end()) {
            continue;
        }
        let token = m.as_str().to_string();
        if unresolved_seen.insert(token.clone()) {
            unresolved_tokens.push(token);
        }
    }

    let primary_ref = explicit_primary.or_else(|| ordered_refs.first().cloned());
    let mut refs = Vec::new();
    let mut final_seen = BTreeSet::new();
    if let Some(ref primary) = primary_ref {
        final_seen.insert(primary.canonical.clone());
        refs.push(primary.clone());
    }
    for item in ordered_refs {
        if final_seen.insert(item.canonical.clone()) {
            refs.push(item);
        }
    }
    let secondary_refs = if refs.len() > 1 {
        refs[1..].to_vec()
    } else {
        Vec::new()
    };

    Ok(ParsedTaskRefs {
        refs,
        primary_ref,
        secondary_refs,
        unresolved_tokens,
    })
}

fn compile_rule_patterns(rule: Option<&TrackerPatternRule>) -> MemoryResult<Vec<(String, Regex)>> {
    let Some(rule) = rule else {
        return Ok(Vec::new());
    };
    let provider = normalize_provider(&rule.provider)?;
    let mut out = Vec::with_capacity(rule.key_patterns.len());
    for raw in &rule.key_patterns {
        // Validate raw pattern syntax first.
        Regex::new(raw).map_err(|e| {
            MemoryError::InvalidFile(format!(
                "invalid tracker key_pattern {raw:?} for provider {provider:?}: {e}"
            ))
        })?;
        let core = raw.strip_prefix('^').unwrap_or(raw);
        let core = core.strip_suffix('$').unwrap_or(core);
        let bounded_pat = format!(r"(?:^|[^A-Za-z0-9_./-])({core})(?:$|[^A-Za-z0-9_./-])");
        let regex = Regex::new(&bounded_pat).map_err(|e| {
            MemoryError::InvalidFile(format!(
                "invalid anchored tracker key_pattern {raw:?} for provider {provider:?}: {e}"
            ))
        })?;
        out.push((provider.clone(), regex));
    }
    Ok(out)
}

fn resolve_bare_key_against_rules(
    bare: &str,
    active: &[(String, Regex)],
    secondary: &[Vec<(String, Regex)>],
    local_fallback: bool,
) -> Option<TaskRef> {
    for (provider, regex) in active {
        if regex
            .captures(bare)
            .and_then(|c| c.get(1))
            .is_some_and(|m| m.as_str() == bare)
        {
            return TaskRef::from_parts(provider, bare).ok();
        }
    }
    for group in secondary {
        for (provider, regex) in group {
            if regex
                .captures(bare)
                .and_then(|c| c.get(1))
                .is_some_and(|m| m.as_str() == bare)
            {
                return TaskRef::from_parts(provider, bare).ok();
            }
        }
    }
    if local_fallback && LOCAL_KEY_RE.is_match(&bare.to_ascii_uppercase()) {
        return TaskRef::from_parts("local", bare).ok();
    }
    None
}

fn is_non_task_scheme(token: &str) -> bool {
    let lower = token.to_ascii_lowercase();
    lower.starts_with("http:")
        || lower.starts_with("https:")
        || lower.starts_with("obsidian:")
        || lower.starts_with("javascript:")
        || lower.starts_with("data:")
        || lower.starts_with("file:")
        || lower.starts_with("ftp:")
        || lower.starts_with("mailto:")
        || lower.starts_with("work_item:")
        || lower.starts_with("task:")
        || lower.starts_with("node:")
        || lower.starts_with("doc:")
        || lower.starts_with("commit:")
        || lower.starts_with("sha256:")
}

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn range_claimed(claimed: &[bool], start: usize, end: usize) -> bool {
    claimed[start..end].iter().any(|c| *c)
}

fn mark_claimed(claimed: &mut [bool], start: usize, end: usize) {
    for c in &mut claimed[start..end] {
        *c = true;
    }
}

/// Policy for [`validate_external_url`] (§5.1.1).
#[derive(Debug, Clone, Default)]
pub struct UrlValidationPolicy<'a> {
    /// Exact allowed `(scheme, host, port)` origins for `https://` (and loopback `http://`).
    pub allowed_origins: &'a [String],
    /// Explicitly allow `http://127.0.0.1[:port]`, `http://localhost[:port]`, or
    /// `http://[::1][:port]` ONLY. Default `false`.
    pub allow_loopback_http: bool,
    /// Optional required Obsidian vault name for `obsidian://open`.
    pub obsidian_vault: Option<&'a str>,
}

/// Parse and validate a final deep-link URL against §5.1.1 rules.
///
/// Rejects:
/// - ASCII control characters (`\r`, `\n`, `\t`, `\0`, ...), backslashes `\`,
/// - raw or percent-encoded traversal (`..`, `%2e%2e`, `%2f..`, `..%2f`, `%5c`),
/// - userinfo / credentials (`user:pass@`),
/// - non-allowlisted schemes (`javascript:`, `data:`, `file://`, etc.),
/// - plaintext `http://` except loopback hosts when `allow_loopback_http == true`,
/// - any `https://` / `http://` origin not matching `allowed_origins[]` exactly on `(scheme, host, port)`,
/// - any `obsidian://` action other than `open` or query keys outside `{vault, file, heading}`.
pub fn validate_external_url(raw: &str, policy: &UrlValidationPolicy<'_>) -> MemoryResult<Url> {
    if raw.is_empty() {
        return Err(MemoryError::InvalidFile("URL must not be empty".into()));
    }
    if raw.chars().any(|ch| ch.is_control() || ch == '\\') {
        return Err(MemoryError::InvalidFile(format!(
            "URL {raw:?} contains forbidden control character or backslash"
        )));
    }
    let lower = raw.to_ascii_lowercase();
    if lower.contains("%2e%2e")
        || lower.contains("%2f..")
        || lower.contains("..%2f")
        || lower.contains("%5c")
        || lower.contains("%0d")
        || lower.contains("%0a")
        || lower.contains("%00")
    {
        return Err(MemoryError::InvalidFile(format!(
            "URL {raw:?} contains forbidden encoded traversal or control sequence"
        )));
    }

    let parsed = Url::parse(raw)
        .map_err(|e| MemoryError::InvalidFile(format!("invalid URL {raw:?}: {e}")))?;

    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(MemoryError::InvalidFile(format!(
            "URL {raw:?} must not contain userinfo/credentials"
        )));
    }

    match parsed.scheme() {
        "obsidian" => validate_obsidian_url(&parsed, raw, policy.obsidian_vault),
        "https" => {
            reject_path_traversal(&parsed, raw)?;
            validate_origin_allowlist(&parsed, raw, policy.allowed_origins)?;
            Ok(parsed)
        }
        "http" => {
            if !policy.allow_loopback_http {
                return Err(MemoryError::InvalidFile(format!(
                    "plaintext http:// URL {raw:?} is forbidden unless allow_loopback_http = true"
                )));
            }
            if !is_loopback_host(&parsed) {
                return Err(MemoryError::InvalidFile(format!(
                    "http:// URL {raw:?} is not a loopback host (127.0.0.1, localhost, [::1])"
                )));
            }
            reject_path_traversal(&parsed, raw)?;
            if !policy.allowed_origins.is_empty() {
                validate_origin_allowlist(&parsed, raw, policy.allowed_origins)?;
            }
            Ok(parsed)
        }
        other => Err(MemoryError::InvalidFile(format!(
            "URL scheme {other:?} in {raw:?} is forbidden; only https, obsidian://open, or loopback http (when opted in) are allowed"
        ))),
    }
}

fn validate_obsidian_url(
    parsed: &Url,
    raw: &str,
    required_vault: Option<&str>,
) -> MemoryResult<Url> {
    if parsed.host_str() != Some("open") {
        return Err(MemoryError::InvalidFile(format!(
            "obsidian URL {raw:?} must use action obsidian://open"
        )));
    }
    if parsed.port().is_some() {
        return Err(MemoryError::InvalidFile(format!(
            "obsidian URL {raw:?} must not specify a port"
        )));
    }
    let path = parsed.path();
    if !path.is_empty() && path != "/" {
        return Err(MemoryError::InvalidFile(format!(
            "obsidian URL {raw:?} must not carry a path component"
        )));
    }
    let mut seen_vault = None;
    for (k, v) in parsed.query_pairs() {
        match k.as_ref() {
            "vault" => {
                if v.is_empty() || v.contains("..") || v.contains('/') || v.contains('\\') {
                    return Err(MemoryError::InvalidFile(format!(
                        "obsidian URL {raw:?} has invalid vault parameter"
                    )));
                }
                seen_vault = Some(v.into_owned());
            }
            "file" => {
                if v.starts_with('/') || v.contains('\\') {
                    return Err(MemoryError::InvalidFile(format!(
                        "obsidian URL {raw:?} has invalid file parameter"
                    )));
                }
                if v.split('/').any(|seg| seg == "..") {
                    return Err(MemoryError::InvalidFile(format!(
                        "obsidian URL {raw:?} file parameter contains '..' traversal"
                    )));
                }
            }
            "heading" => {
                if v.chars().any(char::is_control) {
                    return Err(MemoryError::InvalidFile(format!(
                        "obsidian URL {raw:?} heading contains control character"
                    )));
                }
            }
            other => {
                return Err(MemoryError::InvalidFile(format!(
                    "obsidian URL {raw:?} contains disallowed query parameter {other:?}; allowed: vault, file, heading"
                )));
            }
        }
    }
    if let Some(req) = required_vault {
        if seen_vault.as_deref() != Some(req) {
            return Err(MemoryError::InvalidFile(format!(
                "obsidian URL {raw:?} vault does not match configured vault {req:?}"
            )));
        }
    }
    Ok(parsed.clone())
}

fn reject_path_traversal(parsed: &Url, raw: &str) -> MemoryResult<()> {
    if let Some(segments) = parsed.path_segments() {
        for seg in segments {
            let decoded = percent_encoding::percent_decode_str(seg).decode_utf8_lossy();
            if seg == ".." || decoded == ".." || decoded.contains("..") && decoded.contains('/') {
                return Err(MemoryError::InvalidFile(format!(
                    "URL {raw:?} contains path traversal segment"
                )));
            }
        }
    }
    Ok(())
}

fn is_loopback_host(parsed: &Url) -> bool {
    match parsed.host() {
        Some(Host::Domain(domain)) => domain.eq_ignore_ascii_case("localhost"),
        Some(Host::Ipv4(ip)) => ip.is_loopback(),
        Some(Host::Ipv6(ip)) => ip.is_loopback(),
        None => false,
    }
}

fn origin_string(raw: &str) -> MemoryResult<String> {
    let url = Url::parse(raw)
        .map_err(|e| MemoryError::InvalidFile(format!("invalid origin URL {raw:?}: {e}")))?;
    let host = url
        .host_str()
        .ok_or_else(|| MemoryError::InvalidFile(format!("origin URL {raw:?} missing host")))?;
    let port = url
        .port_or_known_default()
        .ok_or_else(|| MemoryError::InvalidFile(format!("origin URL {raw:?} missing port")))?;
    Ok(format!(
        "{}://{}:{port}",
        url.scheme().to_ascii_lowercase(),
        host.to_ascii_lowercase()
    ))
}

fn validate_origin_allowlist(
    parsed: &Url,
    raw: &str,
    allowed_origins: &[String],
) -> MemoryResult<()> {
    if allowed_origins.is_empty() {
        return Err(MemoryError::InvalidFile(format!(
            "URL {raw:?} rejected: allowed_origins is empty"
        )));
    }
    let host = parsed
        .host_str()
        .ok_or_else(|| MemoryError::InvalidFile(format!("URL {raw:?} missing host")))?
        .to_ascii_lowercase();
    let port = parsed
        .port_or_known_default()
        .ok_or_else(|| MemoryError::InvalidFile(format!("URL {raw:?} has unknown port")))?;
    let scheme = parsed.scheme().to_ascii_lowercase();

    for allowed in allowed_origins {
        let Ok(allowed_url) = Url::parse(allowed) else {
            continue;
        };
        let Some(a_host) = allowed_url.host_str() else {
            continue;
        };
        let Some(a_port) = allowed_url.port_or_known_default() else {
            continue;
        };
        if allowed_url.scheme().eq_ignore_ascii_case(&scheme)
            && a_host.eq_ignore_ascii_case(&host)
            && a_port == port
        {
            return Ok(());
        }
    }
    Err(MemoryError::InvalidFile(format!(
        "URL {raw:?} origin ({scheme}://{host}:{port}) is not in allowed_origins"
    )))
}

/// Strict RFC 3986 path-segment percent encoding for template substitutions.
pub fn encode_path_segment(value: &str) -> String {
    utf8_percent_encode(value, PATH_SEGMENT_ENCODE_SET).to_string()
}

/// Strict query-value percent encoding for template substitutions.
pub fn encode_query_value(value: &str) -> String {
    utf8_percent_encode(value, QUERY_VALUE_ENCODE_SET).to_string()
}

/// Interpolate a tracker URL template with strict substitution encoding and validate the
/// resulting final parsed URL per §5.1.1.
pub fn render_task_url(
    task_ref: &TaskRef,
    base_url: Option<&str>,
    url_template: Option<&str>,
    pr_url_template: Option<&str>,
    obsidian_base_url: Option<&str>,
    allowed_origins: &[String],
    allow_loopback_http: bool,
) -> MemoryResult<String> {
    if task_ref.provider == "obs" {
        let base = obsidian_base_url.ok_or_else(|| {
            MemoryError::InvalidFile("obsidian_base_url is required for obs: links".into())
        })?;
        let (path, anchor) = task_ref.obsidian_parts().ok_or_else(|| {
            MemoryError::InvalidFile(format!("invalid obs ref {}", task_ref.canonical))
        })?;
        let rendered = format!(
            "{base}{}&heading={}",
            encode_query_value(path),
            encode_query_value(anchor)
        );
        let policy = UrlValidationPolicy {
            allowed_origins,
            allow_loopback_http,
            obsidian_vault: None,
        };
        return validate_external_url(&rendered, &policy).map(|u| u.to_string());
    }

    let base = base_url.ok_or_else(|| {
        MemoryError::InvalidFile(format!(
            "base_url is required for {} links",
            task_ref.provider
        ))
    })?;
    let template = match task_ref.provider.as_str() {
        "gh-pr" => pr_url_template.unwrap_or("{base_url}{owner}/{repo}/pull/{number}"),
        "gh" => url_template.unwrap_or("{base_url}{owner}/{repo}/issues/{number}"),
        _ => url_template.unwrap_or("{base_url}{key}"),
    };

    let (owner, repo, number) = task_ref.github_parts().unwrap_or(("", "", ""));
    let in_query = template.contains('?');
    let encode_val = |v: &str| {
        if in_query {
            encode_query_value(v)
        } else {
            encode_path_segment(v)
        }
    };

    let rendered = template
        .replace("{base_url}", base)
        .replace("{key}", &encode_val(&task_ref.key))
        .replace("{owner}", &encode_path_segment(owner))
        .replace("{repo}", &encode_path_segment(repo))
        .replace("{number}", &encode_path_segment(number));

    let mut origins: Vec<String> = allowed_origins.to_vec();
    let base_origin = origin_string(base)?;
    if !origins
        .iter()
        .any(|o| origin_string(o).ok().as_deref() == Some(base_origin.as_str()))
    {
        origins.push(base_origin);
    }
    let policy = UrlValidationPolicy {
        allowed_origins: &origins,
        allow_loopback_http,
        obsidian_vault: None,
    };
    validate_external_url(&rendered, &policy).map(|u| u.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_nine_providers_and_normalizes_casing_and_padding() {
        let cases = [
            (
                "JIRA:okdwh-17540",
                "jira:OKDWH-17540",
                "work_item:jira:OKDWH-17540",
            ),
            (
                "asana:dpt-1234",
                "asana:DPT-1234",
                "work_item:asana:DPT-1234",
            ),
            (
                "notion:bot-123",
                "notion:BOT-123",
                "work_item:notion:BOT-123",
            ),
            (
                "notion:GRO-123",
                "notion:GRO-123",
                "work_item:notion:GRO-123",
            ),
            ("Linear:eng-42", "linear:ENG-42", "work_item:linear:ENG-42"),
            (
                "trello:board-19",
                "trello:BOARD-19",
                "work_item:trello:BOARD-19",
            ),
            (
                "GH:Owner/Repo#123",
                "gh:owner/repo#123",
                "work_item:gh:owner/repo#123",
            ),
            (
                "gh-pr:Owner/Repo#456",
                "gh-pr:owner/repo#456",
                "work_item:gh-pr:owner/repo#456",
            ),
            (
                "obs:projects/foo.md#t-12",
                "obs:projects/foo#T-12",
                "work_item:obs:projects/foo#T-12",
            ),
            ("local:t-1", "local:T-001", "work_item:local:T-001"),
            ("local:T-1024", "local:T-1024", "work_item:local:T-1024"),
            (
                "custom-sys:ITEM-7",
                "custom-sys:ITEM-7",
                "work_item:custom-sys:ITEM-7",
            ),
        ];
        for (raw, expected_canonical, expected_node) in cases {
            let parsed = TaskRef::parse(raw).unwrap_or_else(|e| panic!("{raw}: {e}"));
            assert_eq!(parsed.canonical, expected_canonical, "raw={raw}");
            assert_eq!(parsed.node_id(), expected_node, "raw={raw}");
        }
    }

    #[test]
    fn enforces_length_cap_and_rejects_traversal_and_forbidden_chars() {
        let max_key = format!("{}#t-1", "a".repeat(MAX_TASK_REF_CHARS - 8));
        assert!(TaskRef::from_parts("obs", &max_key).is_ok());
        let too_long_key = format!("{}#t-1", "a".repeat(MAX_TASK_REF_CHARS));
        assert!(TaskRef::from_parts("obs", &too_long_key).is_err());

        for bad in [
            "obs:../secret#T-1",
            "obs:/abs/path#T-1",
            "obs:foo\\bar#T-1",
            "jira:OKDWH-1?x=1",
            "jira:OKDWH 1",
            "jira:OKDWH-1\n",
            "local:bad",
        ] {
            assert!(TaskRef::parse(bad).is_err(), "expected error for {bad:?}");
        }
    }

    #[test]
    fn auto_parser_five_stages_and_no_guessing_of_ambiguous_bare_keys() {
        let cfg = ParseTaskRefsConfig {
            active_tracker: Some(TrackerPatternRule {
                provider: "jira".into(),
                key_patterns: vec!["^OKDWH-\\d+$".into()],
                base_url: Some("https://jira.oktech.example/browse/".into()),
            }),
            secondary_trackers: vec![TrackerPatternRule {
                provider: "notion".into(),
                key_patterns: vec!["^(BOT|GRO)-\\d+$".into()],
                base_url: None,
            }],
            local_fallback: true,
            allowed_origins: vec!["https://jira.oktech.example".into()],
            allow_loopback_http: false,
        };
        let text = "Working on OKDWH-17540 with BOT-123, PR owner/repo#456, issue owner/repo#123, \
                    [[projects/foo#T-12]], T-7, and unknown ABC-99. Explicit linear:ENG-42.";
        let parsed = parse_task_refs(text, &cfg, None).unwrap();
        let canonicals: Vec<&str> = parsed.refs.iter().map(|r| r.canonical.as_str()).collect();
        for expected in [
            "linear:ENG-42",
            "gh-pr:owner/repo#456",
            "gh:owner/repo#123",
            "obs:projects/foo#T-12",
            "jira:OKDWH-17540",
            "notion:BOT-123",
            "local:T-007",
        ] {
            assert!(
                canonicals.contains(&expected),
                "missing {expected} in {canonicals:?}"
            );
        }
        assert!(
            !canonicals.iter().any(|c| c.contains("ABC-99")),
            "ambiguous bare key ABC-99 must not be guessed: {canonicals:?}"
        );
        assert!(parsed.unresolved_tokens.contains(&"ABC-99".to_string()));

        // Caller explicit task_id always wins as primary_ref.
        let with_explicit =
            parse_task_refs("mentions OKDWH-17540", &cfg, Some("asana:DPT-99")).unwrap();
        assert_eq!(
            with_explicit
                .primary_ref
                .as_ref()
                .map(|r| r.canonical.as_str()),
            Some("asana:DPT-99")
        );
    }

    #[test]
    fn url_validator_blocks_attacks_and_gates_loopback_http() {
        let origins = vec!["https://jira.oktech.example".to_string()];
        let strict = UrlValidationPolicy {
            allowed_origins: &origins,
            allow_loopback_http: false,
            obsidian_vault: Some("notes"),
        };

        assert!(
            validate_external_url("https://jira.oktech.example/browse/OKDWH-1", &strict).is_ok()
        );
        assert!(
            validate_external_url(
                "obsidian://open?vault=notes&file=projects%2Ffoo&heading=T-12",
                &strict
            )
            .is_ok()
        );

        for attack in [
            "javascript:alert(1)",
            "file:///etc/passwd",
            "data:text/html,hi",
            "https://user:pass@jira.oktech.example/browse/OKDWH-1",
            "https://jira.oktech.example/browse/%2e%2e/admin",
            "https://jira.oktech.example/browse/OKDWH-1\r\nX-Injected: 1",
            "https://jira.oktech.example/browse\\OKDWH-1",
            "https://evil.example/browse/OKDWH-1",
            "obsidian://advanced-uri?vault=notes&eval=1",
            "obsidian://open?vault=notes&file=../secret",
            "obsidian://open?vault=notes&file=a&extra=1",
            "http://127.0.0.1:8080/browse/OKDWH-1",
            "http://evil.example/browse/OKDWH-1",
        ] {
            assert!(
                validate_external_url(attack, &strict).is_err(),
                "expected rejection for {attack:?}"
            );
        }

        // Loopback HTTP allowed strictly when allow_loopback_http = true.
        let loopback_origins = vec!["http://127.0.0.1:8080".to_string()];
        let loopback_off = UrlValidationPolicy {
            allowed_origins: &loopback_origins,
            allow_loopback_http: false,
            obsidian_vault: None,
        };
        let loopback_on = UrlValidationPolicy {
            allowed_origins: &loopback_origins,
            allow_loopback_http: true,
            obsidian_vault: None,
        };
        assert!(validate_external_url("http://127.0.0.1:8080/browse/T-1", &loopback_off).is_err());
        assert!(validate_external_url("http://127.0.0.1:8080/browse/T-1", &loopback_on).is_ok());
        assert!(
            validate_external_url("http://evil.example:8080/browse/T-1", &loopback_on).is_err()
        );
    }

    #[test]
    fn render_task_url_escapes_substitutions_and_validates_final_url() {
        let jira = TaskRef::parse("jira:OKDWH-17540").unwrap();
        let url = render_task_url(
            &jira,
            Some("https://jira.oktech.example/browse/"),
            None,
            None,
            None,
            &[],
            false,
        )
        .unwrap();
        assert_eq!(url, "https://jira.oktech.example/browse/OKDWH-17540");

        // Wrong host injected via template rejected.
        assert!(
            render_task_url(
                &jira,
                Some("https://jira.oktech.example/browse/"),
                Some("https://evil.example/{key}"),
                None,
                None,
                &[],
                false,
            )
            .is_err()
        );

        let obs = TaskRef::parse("obs:projects/foo#T-12").unwrap();
        let obs_url = render_task_url(
            &obs,
            None,
            None,
            None,
            Some("obsidian://open?vault=notes&file="),
            &[],
            false,
        )
        .unwrap();
        assert!(
            obs_url.starts_with("obsidian://open?vault=notes&file=projects%2Ffoo&heading=T-12")
        );
    }

    #[test]
    fn is_work_item_or_task_target_strips_node_wrappers() {
        assert!(is_work_item_or_task_target("work_item:jira:PROJ-1"));
        assert!(is_work_item_or_task_target("task:T-1"));
        assert!(is_work_item_or_task_target("node:work_item:jira:PROJ-1"));
        assert!(is_work_item_or_task_target("NODE:task:T-1"));
        assert!(is_work_item_or_task_target(
            "node:node:work_item:local:T-002"
        ));
        assert!(!is_work_item_or_task_target("node:regular-memory"));
        assert!(!is_work_item_or_task_target("commit:abc123"));
    }
}
