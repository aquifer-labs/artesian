// SPDX-License-Identifier: Apache-2.0

//! Deterministic noise filters and salience detection shared by harness hooks.
//!
//! Ports the proven Pi extension filters (`is_trivial_ack`, `is_non_anchor_prompt`,
//! `strip_host_prompt_wrappers`, `is_ephemeral_compaction_path`) plus a zero-LLM
//! salience detector for candidate queueing.

use std::collections::BTreeSet;
use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use aquifer::{MemoryRecord, MemoryState};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

pub(crate) const HOOK_STATE_TTL_SECS: i64 = 86_400;
pub(crate) const HOOK_STOP_TRANSCRIPT_TAIL_BYTES: u64 = 32_768;
pub(crate) const HOOK_STOP_NUDGE_REASON: &str = "High-signal decision/fix detected with no memory write. Briefly call memory_store or memory_revise now (or skip if nothing durable).";

const STOPWORDS: &[&str] = &[
    "the", "and", "for", "with", "that", "this", "from", "into", "when", "then", "than", "your",
    "have", "will", "must", "only", "also", "been", "were", "what", "which", "about", "after",
    "before", "using", "used", "use", "are", "was", "not", "but", "all", "can", "may", "should",
    "would", "could", "does", "did", "has", "had", "its", "our", "out", "over", "under", "each",
    "more", "most", "very", "just", "like", "make", "made", "need", "needs", "keep", "both",
];

const TRIVIAL_ACK_WORDS: &[&str] = &[
    "ok",
    "okay",
    "k",
    "kk",
    "yes",
    "yep",
    "yeah",
    "yea",
    "no",
    "nope",
    "sure",
    "done",
    "thx",
    "thanks",
    "ty",
    "ок",
    "окей",
    "оки",
    "да",
    "нет",
    "ага",
    "угу",
    "подтверждаю",
    "принято",
    "хорошо",
    "ясно",
    "понял",
    "поняла",
    "понятно",
    "спс",
    "спасибо",
    "готово",
    "+",
    "++",
];

const NON_ANCHOR_PREFIXES: &[&str] = &[
    "tidy-up: tidy your memory",
    "look around: find what is waiting on your owner",
    "[orca sent this automation run",
    "[orca: if you asked your owner a question",
    "[routine:",
    "[automation:",
];

/// Classification of a deterministic salience hit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum SalienceKind {
    Decision,
    Fix,
    Invariant,
    Rejected,
    Config,
    Gotcha,
}

impl SalienceKind {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Decision => "decision",
            Self::Fix => "fix",
            Self::Invariant => "invariant",
            Self::Rejected => "rejected",
            Self::Config => "config",
            Self::Gotcha => "gotcha",
        }
    }
}

/// Deterministic salience match extracted from a prompt or stop turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct SalienceHit {
    pub(crate) kind: SalienceKind,
    pub(crate) reasons: Vec<String>,
    pub(crate) score: u8,
}

fn is_emoji_only_ack(text: &str) -> bool {
    let mut has_emoji = false;
    for ch in text.chars() {
        if ch.is_whitespace() || ch.is_ascii_punctuation() {
            continue;
        }
        if ch.is_alphanumeric() {
            return false;
        }
        let code = ch as u32;
        if (0x2600..=0x27BF).contains(&code) || (0x1F000..=0x1FAFF).contains(&code) {
            has_emoji = true;
        }
    }
    has_emoji
}

/// True for brief confirmations/emoji reactions so anchors and candidate queues preserve real work.
pub(crate) fn is_trivial_ack(text: &str) -> bool {
    let clean = text.trim();
    if clean.is_empty() {
        return true;
    }
    if clean.chars().count() > 36 {
        return false;
    }
    if is_emoji_only_ack(clean) {
        return true;
    }
    let tokens: Vec<String> = clean
        .to_lowercase()
        .split(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | ':' | '!' | '?' | '.' | '…'))
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .collect();
    (1..=3).contains(&tokens.len())
        && tokens
            .iter()
            .all(|w| TRIVIAL_ACK_WORDS.contains(&w.as_str()))
}

/// True for host background/routine/watchdog envelopes and empty/ack noise.
pub(crate) fn is_non_anchor_prompt(raw: &str) -> bool {
    let clean = raw.trim();
    if clean.is_empty() {
        return true;
    }
    let lower = clean.to_lowercase();
    if matches!(lower.as_str(), "no_reply" | "heartbeat" | "ping") {
        return true;
    }
    if is_trivial_ack(clean) {
        return true;
    }
    if NON_ANCHOR_PREFIXES
        .iter()
        .any(|prefix| lower.starts_with(prefix))
    {
        return true;
    }
    // "[Orca: Item ... is In progress"
    if lower.starts_with("[orca: item ") {
        if let Some(bracket_end) = lower.find(']') {
            if lower[..bracket_end].contains(" in progress") {
                return true;
            }
        } else if lower.contains(" in progress") {
            return true;
        }
    }
    false
}

fn strip_prefix_until_bracket(s: &str, allowed_prefixes: &[&str]) -> Option<String> {
    let lower = s.to_lowercase();
    if !allowed_prefixes.iter().any(|p| lower.starts_with(p)) {
        return None;
    }
    let close = s.find(']')?;
    let mut rest = s[close + 1..].trim_start();
    // Optional inline `<<<...>>>` block right after a host header.
    if let Some(after_open) = rest.strip_prefix("<<<")
        && let Some(close_block) = after_open.find(">>>")
    {
        rest = after_open[close_block + 3..].trim_start();
    }
    Some(rest.to_string())
}

fn strip_context_carryover(s: &str) -> Option<String> {
    // Use ASCII lowercasing so byte offsets remain aligned with `s` on Unicode
    // case-expanding characters such as U+0130 ('İ').
    let lower = s.to_ascii_lowercase();
    if !lower.starts_with("[conversation context carried over from") {
        return None;
    }
    let marker = "[end of prior conversation context.";
    let start = lower.find(marker)?;
    let close_rel = s[start..].find(']')?;
    Some(s[start + close_rel + 1..].trim_start().to_string())
}

fn strip_orca_first_run(s: &str) -> Option<String> {
    let lower = s.to_lowercase();
    if !lower.starts_with("[orca: you are in your first run") {
        return None;
    }
    let close = s.find(']')?;
    let mut rest = s[close + 1..].trim_start();
    if rest.starts_with("## First run")
        && let Some(nl) = rest.find('\n')
    {
        rest = &rest[nl + 1..];
        while let Some(next) = rest.strip_prefix("- ") {
            if let Some(line_end) = next.find('\n') {
                rest = &next[line_end + 1..];
            } else {
                rest = "";
                break;
            }
        }
        rest = rest.trim_start();
    }
    Some(rest.to_string())
}

fn strip_file_change_notice(s: &str) -> Option<String> {
    // Use ASCII lowercasing so `close` from `s.find(']')` stays byte-aligned.
    let lower = s.to_ascii_lowercase();
    if !lower.starts_with("[your ") {
        return None;
    }
    let close = s.find(']')?;
    if !lower[..close].contains("changed outside this chat") {
        return None;
    }
    let mut rest = s[close + 1..].trim_start();
    loop {
        let matched = ["Added:\n", "Removed:\n", "Changed:\n", "Updated:\n"]
            .iter()
            .find_map(|lbl| rest.strip_prefix(lbl));
        if let Some(body) = matched
            && let Some(after_open) = body.strip_prefix("<<<")
            && let Some(end) = after_open.find(">>>")
        {
            rest = after_open[end + 3..].trim_start();
            continue;
        }
        let line_matched = ["New:", "Changed:", "Removed:", "Updated:"]
            .iter()
            .any(|lbl| rest.starts_with(lbl));
        if line_matched {
            rest = rest
                .find('\n')
                .map(|idx| rest[idx + 1..].trim_start())
                .unwrap_or("");
            continue;
        }
        break;
    }
    Some(rest.to_string())
}

fn strip_openbot_tag(s: &str) -> Option<String> {
    let rest = s.strip_prefix("<openbot_")?;
    let name_end = rest.find('>')?;
    let tag_suffix = &rest[..name_end];
    if tag_suffix.is_empty()
        || !tag_suffix
            .chars()
            .all(|c| c.is_ascii_lowercase() || c == '_')
    {
        return None;
    }
    let close_tag = format!("</openbot_{tag_suffix}>");
    let after_open = &rest[name_end + 1..];
    let close_idx = after_open.find(&close_tag)?;
    Some(
        after_open[close_idx + close_tag.len()..]
            .trim_start()
            .to_string(),
    )
}

fn strip_mail_header(s: &str) -> Option<String> {
    let trimmed_dashes = s.trim_start_matches(['─', '-']);
    let dash_count = s.chars().count() - trimmed_dashes.chars().count();
    if dash_count < 3 {
        return None;
    }
    let after_ws = trimmed_dashes.trim_start();
    if !after_ws.to_lowercase().starts_with("from:") {
        return None;
    }
    let first_nl = after_ws.find('\n')?;
    let mut rest = &after_ws[first_nl + 1..];
    let mut subject = String::new();
    let rest_trim = rest.trim_start_matches([' ', '\t']);
    if rest_trim
        .get(..8)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("subject:"))
    {
        let after_subj = &rest_trim[8..];
        if let Some(nl) = after_subj.find('\n') {
            subject = after_subj[..nl].trim().to_string();
            rest = &after_subj[nl + 1..];
        } else {
            subject = after_subj.trim().to_string();
            rest = "";
        }
    }
    let body = rest.trim_start();
    if !subject.is_empty() && !body.is_empty() {
        Some(format!("{subject} — {body}"))
    } else if !subject.is_empty() {
        Some(subject)
    } else {
        Some(body.to_string())
    }
}

/// Strip leading host-injected prompt wrappers and mail headers so anchors/candidates keep the real task.
pub(crate) fn strip_host_prompt_wrappers(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let mut out = trimmed.to_string();
    for sep in ["\n--- user reply ---\n", "\n--- current message ---\n"] {
        if let Some(idx) = out.rfind(sep) {
            out = out[idx + sep.len()..].trim_start().to_string();
        }
    }
    for _ in 0..16 {
        let next = strip_context_carryover(&out)
            .or_else(|| strip_orca_first_run(&out))
            .or_else(|| {
                strip_prefix_until_bracket(
                    &out,
                    &[
                        "[your soul.md was updated;",
                        "[orca sent this automation run",
                    ],
                )
            })
            .or_else(|| strip_file_change_notice(&out))
            .or_else(|| strip_prefix_until_bracket(&out, &["[orca:", "[host:", "[system:"]))
            .or_else(|| strip_openbot_tag(&out))
            .or_else(|| strip_mail_header(&out));
        match next {
            Some(stripped) if stripped != out => out = stripped.trim_start().to_string(),
            _ => break,
        }
    }
    let final_out = out.trim();
    if final_out.is_empty() {
        trimmed.to_string()
    } else {
        final_out.to_string()
    }
}

/// Deterministic zero-LLM salience detector for candidate queueing.
///
/// Returns `None` for trivial acks, host envelopes, very short snippets, or pure questions.
pub(crate) fn detect_salience(raw: &str) -> Option<SalienceHit> {
    if is_non_anchor_prompt(raw) {
        return None;
    }
    let cleaned = strip_host_prompt_wrappers(raw);
    let trimmed = cleaned.trim();
    if trimmed.chars().count() < 24 || is_trivial_ack(trimmed) {
        return None;
    }
    // Skip pure single-line questions without concrete statements.
    if !trimmed.contains('\n') && trimmed.ends_with('?') && !trimmed.contains('.') {
        return None;
    }
    let lower = trimmed.to_lowercase();
    let mut reasons = Vec::new();
    let mut best_kind: Option<SalienceKind> = None;
    let mut score: u8 = 0;

    let checks: &[(SalienceKind, u8, &str, &[&str])] = &[
        (
            SalienceKind::Invariant,
            3,
            "invariant",
            &[
                "invariant",
                "must never",
                "always use",
                "never use",
                "never dump",
                "fail closed",
                "fail-closed",
                "hard rule",
                "инвариант",
                "никогда не",
                "всегда используй",
            ],
        ),
        (
            SalienceKind::Decision,
            3,
            "decision",
            &[
                "decided to",
                "decision:",
                "we chose",
                "agreed to",
                "standardize on",
                "canonical format",
                "решили ",
                "решение:",
                "выбрали ",
            ],
        ),
        (
            SalienceKind::Fix,
            3,
            "verified_fix",
            &[
                "root cause",
                "fixed by",
                "fix was",
                "resolved by",
                "regression test",
                "verified fix",
                "причина:",
                "исправили через",
                "корневая причина",
            ],
        ),
        (
            SalienceKind::Rejected,
            2,
            "rejected_approach",
            &[
                "rejected ",
                "ruled out",
                "won't work",
                "did not work",
                "avoid using",
                "deprecated ",
                "отклонили",
                "не подходит",
            ],
        ),
        (
            SalienceKind::Gotcha,
            2,
            "gotcha",
            &[
                "gotcha",
                "workaround",
                "caveat",
                "watch out",
                "silently fails",
                "pitfall",
                "подводный камень",
                "обходной путь",
            ],
        ),
        (
            SalienceKind::Config,
            2,
            "concrete_config",
            &[
                "timeout =",
                "timeout=",
                "default_port",
                "port =",
                "port=",
                "threshold",
                "cap =",
                "max_entries",
                "ttl =",
                "0600",
                "0700",
            ],
        ),
    ];

    for (kind, weight, label, needles) in checks {
        if needles.iter().any(|needle| lower.contains(needle)) {
            reasons.push((*label).to_string());
            score = score.saturating_add(*weight);
            if best_kind.is_none() {
                best_kind = Some(*kind);
            }
        }
    }

    let kind = best_kind?;
    Some(SalienceHit {
        kind,
        reasons,
        score,
    })
}

/// Hint recorded for each memory injected into a hook turn so `Stop` can passively mark it used.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct RecalledHint {
    pub(crate) node_id: String,
    #[serde(default)]
    pub(crate) title_tokens: Vec<String>,
    #[serde(default)]
    pub(crate) used: bool,
}

/// Per-session hook state stored at `~/.artesian/hook-state/<session_hash>.json` (TTL 24h).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct HookSessionState {
    #[serde(default)]
    pub(crate) updated_at: i64,
    #[serde(default)]
    pub(crate) injected_node_ids: BTreeSet<String>,
    #[serde(default)]
    pub(crate) recalled_hints: Vec<RecalledHint>,
    #[serde(default)]
    pub(crate) nudge_emitted: bool,
}

impl HookSessionState {
    pub(crate) fn record_injected(&mut self, node_id: &str, content: &str) {
        let trimmed = node_id.trim();
        if trimmed.is_empty() {
            return;
        }
        if self.injected_node_ids.insert(trimmed.to_string()) {
            self.recalled_hints.push(RecalledHint {
                node_id: trimmed.to_string(),
                title_tokens: extract_title_tokens(content),
                used: false,
            });
        }
    }
}

pub(crate) fn hook_state_path(dir: &Path, session_id: &str) -> PathBuf {
    let mut hasher = Sha256::new();
    hasher.update(session_id.trim().as_bytes());
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(32);
    for byte in &digest[..16] {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    dir.join(format!("{hex}.json"))
}

pub(crate) fn load_hook_session_state(
    dir: &Path,
    session_id: &str,
    now_secs: i64,
) -> HookSessionState {
    let path = hook_state_path(dir, session_id);
    let Ok(text) = fs::read_to_string(&path) else {
        return HookSessionState {
            updated_at: now_secs,
            ..HookSessionState::default()
        };
    };
    let Ok(state) = serde_json::from_str::<HookSessionState>(&text) else {
        return HookSessionState {
            updated_at: now_secs,
            ..HookSessionState::default()
        };
    };
    if state.updated_at > 0 && now_secs.saturating_sub(state.updated_at) > HOOK_STATE_TTL_SECS {
        let _ = fs::remove_file(&path);
        return HookSessionState {
            updated_at: now_secs,
            ..HookSessionState::default()
        };
    }
    state
}

pub(crate) fn prune_stale_hook_state_files(dir: &Path, now_secs: i64) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if let Ok(modified) = meta.modified()
            && let Ok(elapsed) = modified.elapsed()
            && elapsed.as_secs() > HOOK_STATE_TTL_SECS as u64
        {
            let _ = fs::remove_file(&path);
            continue;
        }
        // Fallback for synthetic timestamps in tests where mtime is fresh.
        if let Ok(text) = fs::read_to_string(&path)
            && let Ok(state) = serde_json::from_str::<HookSessionState>(&text)
            && state.updated_at > 0
            && now_secs.saturating_sub(state.updated_at) > HOOK_STATE_TTL_SECS
        {
            let _ = fs::remove_file(&path);
        }
    }
}

pub(crate) fn save_hook_session_state(
    dir: &Path,
    session_id: &str,
    state: &mut HookSessionState,
    now_secs: i64,
) {
    if session_id.trim().is_empty() {
        return;
    }
    if fs::create_dir_all(dir).is_err() {
        return;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
    }
    prune_stale_hook_state_files(dir, now_secs);
    state.updated_at = now_secs;
    let Ok(bytes) = serde_json::to_vec(state) else {
        return;
    };
    let path = hook_state_path(dir, session_id);
    let tmp = dir.join(format!(
        ".{}.{}.tmp",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("state"),
        std::process::id()
    ));
    let mut opts = OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    if let Ok(mut file) = opts.open(&tmp)
        && file.write_all(&bytes).is_ok()
        && file.sync_all().is_ok()
    {
        let _ = fs::rename(&tmp, &path);
    } else {
        let _ = fs::remove_file(&tmp);
    }
}

/// Filter out retraction tombstones, raw session envelopes, and `_sessions` noise from hooks.
pub(crate) fn is_noise_memory_record(record: &MemoryRecord) -> bool {
    if record.state == MemoryState::Retracted
        || record.metadata.contains_key("retracted_node_id")
        || record.node_id.starts_with("retract:")
        || record.node_id.starts_with("session:")
        || record.tags.iter().any(|t| t == "artesian-session")
        || record.source.as_deref() == Some("artesian-session")
    {
        return true;
    }
    let trimmed = record.content.trim();
    trimmed.is_empty()
        || trimmed.starts_with("{\"key\":{\"user_id\":")
        || (trimmed.starts_with("Memory node:") && trimmed.contains("was retracted"))
}

/// Extract up to 8 distinctive lowercase anchor tokens from the leading line/title of a memory.
pub(crate) fn extract_title_tokens(content: &str) -> Vec<String> {
    let first_line = content
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("");
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for raw in first_line
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .take(32)
    {
        let tok = raw.trim_matches(|c| c == '-' || c == '_').to_lowercase();
        if tok.chars().count() < 4 || STOPWORDS.contains(&tok.as_str()) {
            continue;
        }
        if tok.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        if seen.insert(tok.clone()) {
            out.push(tok);
            if out.len() >= 8 {
                break;
            }
        }
    }
    out
}

/// Return unused `node_id`s explicitly cited OR matching distinctive anchor tokens in `assistant_text`.
pub(crate) fn match_recalled_hints(hints: &[RecalledHint], assistant_text: &str) -> Vec<String> {
    let lower = assistant_text.to_lowercase();
    if lower.trim().is_empty() {
        return Vec::new();
    }
    let text_tokens: BTreeSet<String> = lower
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .map(|s| s.trim_matches(|c| c == '-' || c == '_').to_string())
        .filter(|s| s.chars().count() >= 4)
        .collect();
    let mut matched = Vec::new();
    for hint in hints {
        if hint.used {
            continue;
        }
        let id_lower = hint.node_id.to_lowercase();
        let bare = id_lower.strip_prefix("node:").unwrap_or(&id_lower);
        let explicit_cite = (!id_lower.is_empty() && lower.contains(&id_lower))
            || (bare.len() >= 8 && lower.contains(bare));
        if explicit_cite {
            matched.push(hint.node_id.clone());
            continue;
        }
        if hint.title_tokens.len() >= 2 {
            let needed = if hint.title_tokens.len() >= 4 { 3 } else { 2 };
            let hits = hint
                .title_tokens
                .iter()
                .filter(|tok| text_tokens.contains(*tok))
                .count();
            if hits >= needed {
                matched.push(hint.node_id.clone());
            }
        }
    }
    matched
}

pub(crate) fn read_transcript_tail(path: &Path, max_bytes: u64) -> Option<String> {
    let mut file = fs::File::open(path).ok()?;
    let len = file.metadata().ok()?.len();
    let start = len.saturating_sub(max_bytes);
    file.seek(SeekFrom::Start(start)).ok()?;
    let mut buf = Vec::new();
    file.read_to_end(&mut buf).ok()?;
    Some(String::from_utf8_lossy(&buf).into_owned())
}

fn is_memory_write_tool_name(name: &str) -> bool {
    let lower = name.to_lowercase();
    lower.ends_with("memory_store")
        || lower.ends_with("memory_revise")
        || lower.ends_with("memory.store")
        || lower.ends_with("memory.revise")
}

fn collect_assistant_content(content: &Value, text_out: &mut Vec<String>, wrote: &mut bool) {
    if let Some(s) = content.as_str() {
        if !s.trim().is_empty() {
            text_out.push(s.to_string());
        }
        return;
    }
    let Some(blocks) = content.as_array() else {
        return;
    };
    for block in blocks {
        let kind = block.get("type").and_then(Value::as_str).unwrap_or("");
        if matches!(kind, "tool_use" | "function_call" | "tool_call") {
            if let Some(name) = block
                .get("name")
                .or_else(|| block.get("tool_name"))
                .and_then(Value::as_str)
                && is_memory_write_tool_name(name)
            {
                *wrote = true;
            }
            continue;
        }
        if matches!(kind, "" | "text" | "output_text")
            && let Some(t) = block.get("text").and_then(Value::as_str)
            && !t.trim().is_empty()
        {
            text_out.push(t.to_string());
        }
    }
}

/// Extract concatenated text from the latest assistant turn in a bounded JSONL transcript tail,
/// plus whether that turn invoked `memory_store` or `memory_revise`.
pub(crate) fn extract_assistant_turn_from_transcript_tail(tail: &str) -> (String, bool) {
    let mut text_parts = Vec::new();
    let mut has_memory_write = false;
    let mut seen_assistant = false;

    for line in tail.lines().rev() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(value) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        let role = value.get("role").and_then(Value::as_str).or_else(|| {
            value
                .get("message")
                .and_then(|m| m.get("role"))
                .and_then(Value::as_str)
        });
        let entry_type = value.get("type").and_then(Value::as_str);
        if role == Some("user") || matches!(entry_type, Some("user" | "userMessage")) {
            if seen_assistant {
                break;
            }
            continue;
        }
        let is_tool_event = matches!(entry_type, Some("tool_use" | "function_call" | "tool_call"));
        if is_tool_event {
            if let Some(name) = value
                .get("name")
                .or_else(|| value.get("tool_name"))
                .and_then(Value::as_str)
                && is_memory_write_tool_name(name)
            {
                has_memory_write = true;
            }
            seen_assistant = true;
            continue;
        }
        let is_assistant = role == Some("assistant")
            || matches!(entry_type, Some("assistant" | "assistantMessage"));
        if !is_assistant {
            continue;
        }
        seen_assistant = true;
        if let Some(calls) = value
            .get("toolCalls")
            .or_else(|| value.get("tool_calls"))
            .and_then(Value::as_array)
        {
            for call in calls {
                if let Some(name) = call
                    .get("name")
                    .or_else(|| call.get("function").and_then(|f| f.get("name")))
                    .and_then(Value::as_str)
                    && is_memory_write_tool_name(name)
                {
                    has_memory_write = true;
                }
            }
        }
        if let Some(content) = value
            .get("content")
            .or_else(|| value.get("message").and_then(|m| m.get("content")))
            .or_else(|| value.get("text"))
        {
            collect_assistant_content(content, &mut text_parts, &mut has_memory_write);
        }
    }
    text_parts.reverse();
    (text_parts.join("\n"), has_memory_write)
}

/// Guard for optional one-shot Stop write nudge (`stop_memory_nudge` / `ARTESIAN_STOP_MEMORY_NUDGE=1`).
pub(crate) fn should_emit_stop_memory_nudge(
    enabled: bool,
    continuation_active: Option<bool>,
    termination_reason: Option<&str>,
    has_salience: bool,
    has_memory_write: bool,
    nudge_emitted: bool,
) -> bool {
    enabled
        && !continuation_active.unwrap_or(false)
        && termination_reason == Some("NO_TOOL_CALL")
        && has_salience
        && !has_memory_write
        && !nudge_emitted
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPHEMERAL_PATH_MARKERS: &[&str] = &[
        "/tmp/",
        "/private/tmp/",
        "/var/folders/",
        "/chat-scratch/",
        "/agent-session-attachments/",
        "/piaduct/scratch/",
        "/artesian/anchors/",
        "/artesian/dreams/",
        "/.artesian/anchors/",
        "/.artesian/dreams/",
    ];

    const EPHEMERAL_PATH_PREFIXES: &[&str] = &[
        "tmp/",
        "chat-scratch/",
        "agent-session-attachments/",
        "piaduct/scratch/",
        "artesian/anchors/",
        "artesian/dreams/",
        ".artesian/anchors/",
        ".artesian/dreams/",
    ];

    fn is_ephemeral_compaction_path(file_path: &str) -> bool {
        let normalized = file_path.replace('\\', "/").trim().to_lowercase();
        if normalized.is_empty() {
            return true;
        }
        if normalized.ends_with(".tmp") || normalized.ends_with(".bak") {
            return true;
        }
        if EPHEMERAL_PATH_PREFIXES
            .iter()
            .any(|prefix| normalized.starts_with(prefix))
        {
            return true;
        }
        EPHEMERAL_PATH_MARKERS
            .iter()
            .any(|marker| normalized.contains(marker))
    }

    #[test]
    fn trivial_ack_matches_en_ru_and_emoji() {
        for ack in ["", "ok", "Yes!", "да", "ок, спасибо", "👍", "++", "done."] {
            assert!(is_trivial_ack(ack), "expected ack: {ack:?}");
        }
        for real in [
            "Fix the Qdrant alias swap race condition",
            "Decided to cap UserPromptSubmit recall at 350 tokens",
            "ok let us refactor the onboarding wizard now so it handles all five branches",
        ] {
            assert!(!is_trivial_ack(real), "expected non-ack: {real:?}");
        }
    }

    #[test]
    fn non_anchor_prompt_filters_host_envelopes() {
        assert!(is_non_anchor_prompt("NO_REPLY"));
        assert!(is_non_anchor_prompt("Tidy-up: tidy your memory"));
        assert!(is_non_anchor_prompt(
            "[Orca sent this automation run.] check status"
        ));
        assert!(is_non_anchor_prompt("[Orca: Item TASK-12 is In progress]"));
        assert!(is_non_anchor_prompt("[Routine: daily digest]"));
        assert!(!is_non_anchor_prompt(
            "Implement scoped candidate queue with 0600 permissions"
        ));
    }

    #[test]
    fn strip_host_prompt_wrappers_cleans_nested_envelopes() {
        let raw = "[Your SOUL.md was updated; re-read it]\n<openbot_ctx>meta</openbot_ctx>\n--- current message ---\n[Host: notice] Fix the splice parser";
        assert_eq!(strip_host_prompt_wrappers(raw), "Fix the splice parser");

        let mail = "─── From: bob@example.com ───\nSubject: Release gate\nPlease run cargo test";
        assert_eq!(
            strip_host_prompt_wrappers(mail),
            "Release gate — Please run cargo test"
        );
    }

    #[test]
    fn ephemeral_compaction_paths_detected() {
        assert!(is_ephemeral_compaction_path("/tmp/foo.txt"));
        assert!(is_ephemeral_compaction_path("/private/tmp/x.log"));
        assert!(is_ephemeral_compaction_path("/var/folders/ab/cd/file"));
        assert!(is_ephemeral_compaction_path("notes.bak"));
        assert!(is_ephemeral_compaction_path("draft.tmp"));
        assert!(is_ephemeral_compaction_path(
            "/home/u/.artesian/anchors/a.json"
        ));
        assert!(!is_ephemeral_compaction_path(
            "crates/artesian-cli/src/main.rs"
        ));
    }

    #[test]
    fn salience_detector_is_deterministic_and_skips_noise() {
        assert!(detect_salience("ok thanks").is_none());
        assert!(detect_salience("What is the current branch?").is_none());
        assert!(detect_salience("Tidy-up: tidy your memory now please").is_none());

        let hit = detect_salience("Decision: we chose JSONL with 0600 permissions for the queue.")
            .expect("salient decision");
        assert_eq!(hit.kind, SalienceKind::Decision);
        assert!(hit.score >= 3);

        let inv = detect_salience("Hard rule: never dump raw transcripts to Qdrant LTM.")
            .expect("salient invariant");
        assert_eq!(inv.kind, SalienceKind::Invariant);

        let fix =
            detect_salience("Root cause was missing frontmatter detection; fixed by scanner.")
                .expect("salient fix");
        assert_eq!(fix.kind, SalienceKind::Fix);
    }

    #[test]
    fn hook_session_state_persists_dedup_and_prunes_stale_files() {
        let dir = tempfile::tempdir().expect("tempdir");
        let now = 1_800_000_000i64;
        let stale_id = "stale-session";
        let mut stale = HookSessionState::default();
        stale.record_injected("node:old", "Old stale invariant record");
        save_hook_session_state(
            dir.path(),
            stale_id,
            &mut stale,
            now - HOOK_STATE_TTL_SECS - 5,
        );
        assert!(hook_state_path(dir.path(), stale_id).exists());

        let mut active = load_hook_session_state(dir.path(), "active-session", now);
        active.record_injected("node:abc12345", "Qdrant alias swap race fix");
        active.record_injected("node:abc12345", "Duplicate ignored");
        assert_eq!(active.injected_node_ids.len(), 1);
        assert_eq!(active.recalled_hints.len(), 1);
        save_hook_session_state(dir.path(), "active-session", &mut active, now);
        assert!(!hook_state_path(dir.path(), stale_id).exists());

        let reloaded = load_hook_session_state(dir.path(), "active-session", now + 10);
        assert!(reloaded.injected_node_ids.contains("node:abc12345"));
    }

    #[test]
    fn passive_stop_hint_matching_handles_citations_and_tokens() {
        let hints = vec![
            RecalledHint {
                node_id: "node:deadbeef1234".to_string(),
                title_tokens: extract_title_tokens("Unrelated header note"),
                used: false,
            },
            RecalledHint {
                node_id: "node:tokenmatch".to_string(),
                title_tokens: extract_title_tokens("Qdrant alias swap race mitigation"),
                used: false,
            },
            RecalledHint {
                node_id: "node:alreadyused".to_string(),
                title_tokens: extract_title_tokens("Qdrant alias swap race"),
                used: true,
            },
        ];
        let assistant =
            "Applied the Qdrant alias swap mitigation and cited deadbeef1234 in the summary.";
        let hits = match_recalled_hints(&hints, assistant);
        assert_eq!(hits, vec!["node:deadbeef1234", "node:tokenmatch"]);
    }

    #[test]
    fn noise_memory_record_filters_tombstones_and_session_envelopes() {
        let mut retracted = MemoryRecord::new(
            aquifer::MemoryId::new("r1"),
            "node:r1",
            "Valid text",
            vec![],
            std::collections::BTreeMap::new(),
            aquifer::MemoryTier::L1Atom,
        );
        retracted.state = MemoryState::Retracted;
        assert!(is_noise_memory_record(&retracted));

        let tombstone = MemoryRecord::new(
            aquifer::MemoryId::new("r2"),
            "retract:node:abc",
            "Memory node:abc was retracted.",
            vec![],
            std::collections::BTreeMap::new(),
            aquifer::MemoryTier::L1Atom,
        );
        assert!(is_noise_memory_record(&tombstone));

        let raw_session = MemoryRecord::new(
            aquifer::MemoryId::new("r3"),
            "node:r3",
            "{\"key\":{\"user_id\":\"u1\",\"session_id\":\"s1\"}}",
            vec![],
            std::collections::BTreeMap::new(),
            aquifer::MemoryTier::L1Atom,
        );
        assert!(is_noise_memory_record(&raw_session));

        let clean = MemoryRecord::new(
            aquifer::MemoryId::new("r4"),
            "node:r4",
            "Always run cargo test with CARGO_TARGET_DIR on t7_ssd.",
            vec!["invariant".to_string()],
            std::collections::BTreeMap::new(),
            aquifer::MemoryTier::L1Atom,
        );
        assert!(!is_noise_memory_record(&clean));
    }

    #[test]
    fn stop_nudge_guard_and_transcript_turn_extractor() {
        let tail = [
            r#"{"role":"user","content":"fix the bug"}"#,
            r#"{"role":"assistant","content":[{"type":"text","text":"Root cause was stale cache."},{"type":"tool_use","name":"artesian_artesian-memory_memory_store"}]}"#,
        ]
        .join("\n");
        let (text, wrote) = extract_assistant_turn_from_transcript_tail(&tail);
        assert!(text.contains("Root cause was stale cache."));
        assert!(wrote);

        assert!(should_emit_stop_memory_nudge(
            true,
            Some(false),
            Some("NO_TOOL_CALL"),
            true,
            false,
            false
        ));
        assert!(!should_emit_stop_memory_nudge(
            true,
            Some(true),
            Some("NO_TOOL_CALL"),
            true,
            false,
            false
        ));
        assert!(!should_emit_stop_memory_nudge(
            true,
            Some(false),
            Some("NO_TOOL_CALL"),
            true,
            true,
            false
        ));
        assert!(!should_emit_stop_memory_nudge(
            true,
            Some(false),
            Some("NO_TOOL_CALL"),
            true,
            false,
            true
        ));
        assert!(!should_emit_stop_memory_nudge(
            false,
            Some(false),
            Some("NO_TOOL_CALL"),
            true,
            false,
            false
        ));
        assert!(!should_emit_stop_memory_nudge(
            true,
            Some(false),
            Some("TOOL_CALL"),
            true,
            false,
            false
        ));
    }

    #[test]
    fn strip_context_carryover_and_file_notice_handle_unicode_case_expansion() {
        // CX-1 witness: U+0130 ('İ') is 2 UTF-8 bytes and lowercases to 3 bytes ("i\u{0307}").
        let carryover = "[conversation context carried over from İİ] x [end of prior conversation context. y] body";
        assert_eq!(strip_context_carryover(carryover).as_deref(), Some("body"));

        let file_notice = "[Your İİ changed outside this chat] real task";
        assert_eq!(
            strip_file_change_notice(file_notice).as_deref(),
            Some("real task")
        );
    }

    proptest::proptest! {
        #[test]
        fn hook_filters_never_panic_on_arbitrary_unicode(
            prefix in "[İıßﬁΩД中😀\\]\\[a-zA-Z0-9 ._-]{0,40}",
            body in "[İıßﬁΩД中😀\\]\\[a-zA-Z0-9 ._\n-]{0,80}",
        ) {
            let carryover = format!("[conversation context carried over from {prefix}] x [end of prior conversation context. {prefix}] {body}");
            let _ = strip_context_carryover(&carryover);

            let notice = format!("[Your {prefix} changed outside this chat] {body}");
            let _ = strip_file_change_notice(&notice);

            let combined = format!("{prefix}{body}");
            let _ = strip_host_prompt_wrappers(&combined);
            let _ = is_trivial_ack(&combined);
            let _ = is_non_anchor_prompt(&combined);
            let _ = detect_salience(&combined);
            let tokens = extract_title_tokens(&combined);
            let hint = RecalledHint {
                node_id: "node:abc12345".into(),
                title_tokens: tokens,
                used: false,
            };
            let _ = match_recalled_hints(&[hint], &combined);
        }
    }

    #[test]
    fn strip_mail_header_handles_multibyte_char_at_byte_8() {
        let input = "--- From: x\n1234567é";
        assert_eq!(strip_host_prompt_wrappers(input), "1234567é");
    }
}
