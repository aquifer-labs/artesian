// SPDX-License-Identifier: Apache-2.0

//! Deterministic guard for degraded / collapsed-whitespace memory text.

#![forbid(unsafe_code)]

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{MemoryError, MemoryResult};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum DegradedTextPolicy {
    Off,
    #[default]
    Warn,
    Reject,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextQualityFinding {
    pub reason: String,
    pub sample: String,
}

/// Classification of low-signal or polluted content rejected at write time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum HygieneKind {
    ProcessDump,
    RawLogDump,
    HeadingOnlyStub,
    ChatHeaderStub,
    FenceStub,
    SeparatorOnly,
    UnmatchedPromptRow,
    EnvContextWrapper,
    ChatFillerTurn,
    SeparatorOrEmptyBody,
}

impl HygieneKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ProcessDump => "process_dump",
            Self::RawLogDump => "raw_log_dump",
            Self::HeadingOnlyStub => "heading_only_stub",
            Self::ChatHeaderStub => "chat_header_stub",
            Self::FenceStub => "fence_stub",
            Self::SeparatorOnly => "separator_only",
            Self::UnmatchedPromptRow => "unmatched_prompt_row",
            Self::EnvContextWrapper => "env_context_wrapper",
            Self::ChatFillerTurn => "chat_filler_turn",
            Self::SeparatorOrEmptyBody => "separator_or_empty_body",
        }
    }
}

impl std::fmt::Display for HygieneKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Deterministic hygiene finding returned by [`inspect_memory_hygiene`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HygieneFinding {
    pub kind: HygieneKind,
    pub reason: String,
    pub sample: String,
}

/// Inspect candidate memory text for deterministic write-time pollution/stub patterns.
///
/// Short genuine prose facts in English, Russian, or other languages (for example
/// `"У Люды есть собака."` or `"Team uses Rust."`) pass with zero findings.
pub fn inspect_memory_hygiene(content: &str) -> Vec<HygieneFinding> {
    let mut findings = Vec::new();
    let trimmed = content.trim();

    if is_separator_only(trimmed) {
        findings.push(HygieneFinding {
            kind: HygieneKind::SeparatorOnly,
            reason: "content is empty or contains only whitespace/separator characters".to_string(),
            sample: sample_snippet(trimmed, 64),
        });
        return findings;
    }

    if let Some(sample) = detect_unmatched_prompt_row(trimmed) {
        findings.push(HygieneFinding {
            kind: HygieneKind::UnmatchedPromptRow,
            reason: "detected unmatched prompt history row or bare slash command".to_string(),
            sample,
        });
        return findings;
    }

    if let Some(sample) = detect_env_context_wrapper(trimmed) {
        findings.push(HygieneFinding {
            kind: HygieneKind::EnvContextWrapper,
            reason: "detected <environment_context> XML wrapper without substantive fact body"
                .to_string(),
            sample,
        });
        return findings;
    }

    if let Some(sample) = detect_process_dump(trimmed) {
        findings.push(HygieneFinding {
            kind: HygieneKind::ProcessDump,
            reason: "detected process table dump (ps/top output)".to_string(),
            sample,
        });
    }

    if let Some(sample) = detect_raw_log_dump(trimmed) {
        findings.push(HygieneFinding {
            kind: HygieneKind::RawLogDump,
            reason: "detected raw log dump (>= 4 timestamped log lines)".to_string(),
            sample,
        });
    }

    if let Some(sample) = detect_chat_header_stub(trimmed) {
        findings.push(HygieneFinding {
            kind: HygieneKind::ChatHeaderStub,
            reason: "detected chat transcript header stub without substantive body".to_string(),
            sample,
        });
    } else if let Some(sample) = detect_fence_stub(trimmed) {
        findings.push(HygieneFinding {
            kind: HygieneKind::FenceStub,
            reason: "detected heading or unclosed code fence stub without substantive body"
                .to_string(),
            sample,
        });
    } else if let Some(sample) = detect_heading_only_stub(trimmed) {
        findings.push(HygieneFinding {
            kind: HygieneKind::HeadingOnlyStub,
            reason: "detected standalone markdown heading with zero body text".to_string(),
            sample,
        });
    } else if let Some(sample) = detect_chat_filler_turn(trimmed) {
        findings.push(HygieneFinding {
            kind: HygieneKind::ChatFillerTurn,
            reason: "detected bare chat filler/acknowledgement turn".to_string(),
            sample,
        });
    } else if let Some(sample) = detect_separator_or_empty_body(trimmed) {
        findings.push(HygieneFinding {
            kind: HygieneKind::SeparatorOrEmptyBody,
            reason: "detected wrapper-only short body (<45 chars) without substantive content"
                .to_string(),
            sample,
        });
    }

    findings
}

/// Reject polluted/stub memory content unless the caller explicitly declares
/// `infer_mode == "verbatim"` with a non-empty `evidence_ref`.
pub fn enforce_memory_hygiene(
    content: &str,
    infer_mode_verbatim: bool,
    evidence_ref: Option<&str>,
) -> MemoryResult<()> {
    if infer_mode_verbatim && evidence_ref.is_some_and(|e| !e.trim().is_empty()) {
        return Ok(());
    }
    let findings = inspect_memory_hygiene(content);
    if findings.is_empty() {
        return Ok(());
    }
    let summary: Vec<String> = findings
        .iter()
        .map(|f| format!("{} ({}; sample: {:?})", f.kind.as_str(), f.reason, f.sample))
        .collect();
    Err(MemoryError::InvalidFile(format!(
        "memory hygiene rejected: {}; pass infer_mode=verbatim with non-empty evidence_ref to store raw verbatim excerpts",
        summary.join("; ")
    )))
}

fn is_separator_only(trimmed: &str) -> bool {
    if trimmed.is_empty() {
        return true;
    }
    !trimmed.chars().any(char::is_alphanumeric)
}

fn is_markdown_heading_line(line: &str) -> bool {
    let t = line.trim_start();
    let hashes = t.bytes().take_while(|b| *b == b'#').count();
    (1..=6).contains(&hashes)
        && t.as_bytes()
            .get(hashes)
            .is_some_and(|b| *b == b' ' || *b == b'\t')
}

fn is_fence_line(line: &str) -> Option<&str> {
    let t = line.trim_start();
    if t.starts_with("```") {
        Some("```")
    } else if t.starts_with("~~~") {
        Some("~~~")
    } else {
        None
    }
}

fn is_horizontal_rule_or_sep(line: &str) -> bool {
    let t = line.trim();
    t.is_empty() || !t.chars().any(char::is_alphanumeric)
}

fn strip_xml_tags(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_tag = false;
    for ch in input.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => {
                in_tag = false;
                out.push(' ');
            }
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out
}

fn detect_unmatched_prompt_row(trimmed: &str) -> Option<String> {
    let lower = trimmed.to_ascii_lowercase();
    if lower.contains("unmatched prompt history row") {
        return Some(sample_snippet(trimmed, 64));
    }
    let single = trimmed.trim();
    if !single.contains('\n') && single.len() <= 32 {
        let cmd = single.to_ascii_lowercase();
        if matches!(
            cmd.as_str(),
            "/status"
                | "/usage"
                | "/help"
                | "/clear"
                | "/exit"
                | "/quit"
                | "/model"
                | "/context"
                | "/compact"
                | "/cost"
                | "/doctor"
                | "/resume"
        ) {
            return Some(sample_snippet(single, 64));
        }
    }
    None
}

fn detect_env_context_wrapper(trimmed: &str) -> Option<String> {
    let lower = trimmed.to_ascii_lowercase();
    if !lower.contains("<environment_context") {
        return None;
    }
    let remainder = if let (Some(start), Some(end)) = (
        lower.find("<environment_context"),
        lower.rfind("</environment_context>"),
    ) {
        let end_after = end + "</environment_context>".len();
        if end_after <= trimmed.len() && start <= end {
            format!("{}{}", &trimmed[..start], &trimmed[end_after..])
        } else {
            String::new()
        }
    } else {
        strip_xml_tags(trimmed)
    };
    let alnum = remainder.chars().filter(|c| c.is_alphanumeric()).count();
    if alnum < 24 {
        Some(sample_snippet(trimmed, 64))
    } else {
        None
    }
}

fn detect_chat_filler_turn(trimmed: &str) -> Option<String> {
    let mut lines: Vec<&str> = trimmed
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !is_horizontal_rule_or_sep(l) && is_fence_line(l).is_none())
        .collect();
    if lines.is_empty() {
        return None;
    }
    if is_chat_header_line(lines[0]) {
        lines.remove(0);
    }
    if lines.is_empty() || lines.len() > 2 {
        return None;
    }
    let mut joined = lines.join(" ");
    let lower = joined.to_lowercase();
    for prefix in [
        "user:",
        "assistant:",
        "system:",
        "tool:",
        "human:",
        "bot:",
        "me:",
    ] {
        if let Some(rest) = lower.strip_prefix(prefix) {
            let offset = lower.len() - rest.len();
            if offset <= joined.len() {
                joined = joined[offset..].trim().to_string();
                break;
            }
        }
    }
    let normalized: String = joined
        .to_lowercase()
        .chars()
        .filter(|c| c.is_alphanumeric() || c.is_whitespace())
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if matches!(
        normalized.as_str(),
        "ok" | "okay"
            | "k"
            | "kk"
            | "yes"
            | "no"
            | "yep"
            | "yup"
            | "nope"
            | "sure"
            | "thanks"
            | "thank you"
            | "thank you so much"
            | "thx"
            | "ty"
            | "got it"
            | "sounds good"
            | "looks good"
            | "lgtm"
            | "done"
            | "continue"
            | "proceed"
            | "go ahead"
            | "hi"
            | "hello"
            | "hey"
            | "bye"
            | "good"
            | "great"
            | "nice"
            | "cool"
            | "understood"
            | "noted"
            | "please continue"
            | "carry on"
            | "ок"
            | "окей"
            | "да"
            | "нет"
            | "угу"
            | "ага"
            | "спасибо"
            | "понял"
            | "понятно"
            | "привет"
            | "пока"
            | "хорошо"
            | "ладно"
            | "продолжай"
            | "готово"
    ) {
        Some(sample_snippet(trimmed, 64))
    } else {
        None
    }
}

fn detect_separator_or_empty_body(trimmed: &str) -> Option<String> {
    if trimmed.chars().count() >= 45 {
        return None;
    }
    let has_wrapper = trimmed.contains("```")
        || trimmed.contains("~~~")
        || trimmed.contains("---")
        || trimmed.contains("===")
        || (trimmed.contains('<') && trimmed.contains('>'))
        || trimmed.lines().any(is_chat_header_line)
        || (trimmed.starts_with('[') && has_timestamp_token(trimmed));
    if !has_wrapper {
        return None;
    }
    let no_xml = strip_xml_tags(trimmed);
    let mut substantive_chars = 0usize;
    for line in no_xml.lines() {
        let t = line.trim();
        if t.is_empty()
            || is_fence_line(t).is_some()
            || is_chat_header_line(t)
            || is_horizontal_rule_or_sep(t)
        {
            continue;
        }
        let mut s = t.trim_start_matches('#').trim();
        if s.starts_with('[')
            && let Some((bracket, rest)) = s.split_once(']')
            && has_timestamp_token(bracket)
        {
            s = rest.trim();
        }
        substantive_chars += s.chars().filter(|c| c.is_alphanumeric()).count();
    }
    if substantive_chars < 12 {
        Some(sample_snippet(trimmed, 64))
    } else {
        None
    }
}

fn detect_process_dump(trimmed: &str) -> Option<String> {
    let mut numeric_ps_rows = 0usize;
    let mut first_row_sample: Option<String> = None;

    for line in trimmed.lines() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        let upper = l.to_ascii_uppercase();
        if upper.contains("PID PPID")
            || upper.contains("COMMAND PID")
            || (upper.contains("USER")
                && upper.contains("PID")
                && upper.contains("%CPU")
                && upper.contains("%MEM"))
        {
            return Some(sample_snippet(l, 64));
        }

        let tokens: Vec<&str> = l.split_whitespace().collect();
        if tokens.len() >= 4
            && (l.contains("kworker+")
                || l.contains("[kworker")
                || l.contains("systemd+")
                || tokens
                    .iter()
                    .any(|t| *t == "agetty" || t.ends_with("/agetty")))
        {
            return Some(sample_snippet(l, 64));
        }
        if l.contains("kworker+") || l.contains("systemd+") {
            let has_digit = tokens
                .iter()
                .any(|t| t.chars().all(|c| c.is_ascii_digit()) && !t.is_empty());
            if has_digit {
                return Some(sample_snippet(l, 64));
            }
        }
        if is_ps_numeric_row(&tokens) {
            numeric_ps_rows += 1;
            if first_row_sample.is_none() {
                first_row_sample = Some(sample_snippet(l, 64));
            }
        }
    }

    if numeric_ps_rows >= 2 {
        first_row_sample
    } else {
        None
    }
}

fn is_ps_numeric_row(tokens: &[&str]) -> bool {
    if tokens.len() < 5 {
        return false;
    }
    let is_pid = |t: &str| !t.is_empty() && t.chars().all(|c| c.is_ascii_digit());
    let is_pct = |t: &str| {
        if let Some((a, b)) = t.split_once('.') {
            !a.is_empty()
                && !b.is_empty()
                && a.chars().all(|c| c.is_ascii_digit())
                && b.chars().all(|c| c.is_ascii_digit())
        } else {
            false
        }
    };
    // Match `USER PID %CPU %MEM ...` or `PID PPID %CPU %MEM ...` or `USER PID PPID ...`.
    let pid_ppid = is_pid(tokens[0]) && is_pid(tokens[1]);
    let user_pid_pcts = is_pid(tokens[1]) && is_pct(tokens[2]) && is_pct(tokens[3]);
    let pid_ppid_pcts =
        is_pid(tokens[0]) && is_pid(tokens[1]) && (is_pct(tokens[2]) || is_pct(tokens[3]));
    let has_two_pcts = tokens.iter().take(6).filter(|t| is_pct(t)).count() >= 2;
    let has_two_pids = tokens.iter().take(4).filter(|t| is_pid(t)).count() >= 2;
    pid_ppid_pcts || user_pid_pcts || (pid_ppid && has_two_pcts) || (has_two_pids && has_two_pcts)
}

fn detect_raw_log_dump(trimmed: &str) -> Option<String> {
    let mut matched = 0usize;
    let mut first_sample: Option<String> = None;

    for line in trimmed.lines() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        if has_timestamp_token(l) && has_log_level_token(l) {
            matched += 1;
            if first_sample.is_none() {
                first_sample = Some(sample_snippet(l, 64));
            }
            if matched >= 4 {
                return first_sample;
            }
        }
    }
    None
}

fn has_timestamp_token(line: &str) -> bool {
    let bytes = line.as_bytes();
    // Look for HH:MM (e.g. 12:34 or 12:34:56) or YYYY-MM-DD.
    for i in 0..bytes.len() {
        if i + 5 <= bytes.len()
            && bytes[i].is_ascii_digit()
            && bytes[i + 1].is_ascii_digit()
            && bytes[i + 2] == b':'
            && bytes[i + 3].is_ascii_digit()
            && bytes[i + 4].is_ascii_digit()
        {
            let prev_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
            let next_ok = i + 5 == bytes.len()
                || !bytes[i + 5].is_ascii_alphanumeric()
                || bytes[i + 5] == b':'
                || bytes[i + 5] == b'.';
            if prev_ok && next_ok {
                return true;
            }
        }
        if i + 10 <= bytes.len()
            && bytes[i].is_ascii_digit()
            && bytes[i + 1].is_ascii_digit()
            && bytes[i + 2].is_ascii_digit()
            && bytes[i + 3].is_ascii_digit()
            && bytes[i + 4] == b'-'
            && bytes[i + 5].is_ascii_digit()
            && bytes[i + 6].is_ascii_digit()
            && bytes[i + 7] == b'-'
            && bytes[i + 8].is_ascii_digit()
            && bytes[i + 9].is_ascii_digit()
        {
            return true;
        }
    }
    false
}

fn has_log_level_token(line: &str) -> bool {
    for raw in line.split(|c: char| !c.is_ascii_alphanumeric()) {
        if raw.is_empty() {
            continue;
        }
        if matches!(
            raw,
            "INFO" | "WARN" | "WARNING" | "ERROR" | "DEBUG" | "TRACE" | "FATAL"
        ) {
            return true;
        }
        if raw.eq_ignore_ascii_case("accepted") || raw.eq_ignore_ascii_case("rejected") {
            return true;
        }
    }
    false
}

pub(crate) fn is_chat_header_line(line: &str) -> bool {
    let t = line.trim();
    if !t.starts_with('#') {
        return false;
    }
    let rest = t.trim_start_matches('#').trim();
    // Pattern 1: `[68] assistant 14:22` or `[1] user 09:05:11`
    if let Some(after_open) = rest.strip_prefix('[') {
        if let Some((num, after_close)) = after_open.split_once(']') {
            if !num.is_empty() && num.chars().all(|c| c.is_ascii_digit()) {
                let tail = after_close.trim();
                let mut parts = tail.split_whitespace();
                if let Some(role) = parts.next() {
                    let role_clean = role.trim_end_matches(':').to_ascii_lowercase();
                    if matches!(
                        role_clean.as_str(),
                        "user" | "assistant" | "system" | "tool"
                    ) {
                        return parts.next().is_none_or(has_timestamp_token) || tail.contains(':');
                    }
                }
            }
        }
    }
    // Pattern 2: `000001 User Timestamp: 2026-...`
    let mut parts = rest.split_whitespace();
    if let (Some(num), Some(role)) = (parts.next(), parts.next()) {
        if !num.is_empty() && num.chars().all(|c| c.is_ascii_digit()) {
            let role_clean = role.trim_end_matches(':').to_ascii_lowercase();
            if matches!(
                role_clean.as_str(),
                "user" | "assistant" | "system" | "tool"
            ) {
                let lower = rest.to_ascii_lowercase();
                if lower.contains("timestamp:") || has_timestamp_token(rest) {
                    return true;
                }
            }
        }
    }
    false
}

fn detect_chat_header_stub(trimmed: &str) -> Option<String> {
    let lines: Vec<&str> = trimmed.lines().collect();
    let first_non_empty_idx = lines.iter().position(|l| !l.trim().is_empty())?;
    let header = lines[first_non_empty_idx].trim();
    if !is_chat_header_line(header) {
        return None;
    }
    let body_chars: usize = lines[first_non_empty_idx + 1..]
        .iter()
        .filter(|l| !is_horizontal_rule_or_sep(l) && is_fence_line(l).is_none())
        .map(|l| l.trim().chars().filter(|c| !c.is_whitespace()).count())
        .sum();
    if body_chars < 20 {
        Some(sample_snippet(header, 64))
    } else {
        None
    }
}

fn detect_fence_stub(trimmed: &str) -> Option<String> {
    let non_empty: Vec<&str> = trimmed
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if non_empty.is_empty() {
        return None;
    }
    let mut idx = 0usize;
    let mut saw_heading = false;
    while idx < non_empty.len() && is_markdown_heading_line(non_empty[idx]) {
        saw_heading = true;
        idx += 1;
    }
    let opener_line = *non_empty.get(idx)?;
    let marker = is_fence_line(opener_line)?;
    let after = &non_empty[idx + 1..];
    // Closed fence is not an unclosed fence stub.
    if after.iter().any(|l| l.starts_with(marker)) {
        return None;
    }
    let body_chars: usize = after
        .iter()
        .filter(|l| !is_horizontal_rule_or_sep(l))
        .map(|l| l.chars().filter(|c| !c.is_whitespace()).count())
        .sum();
    if body_chars == 0 || (saw_heading && body_chars < 12) {
        Some(sample_snippet(non_empty[0], 64))
    } else {
        None
    }
}

fn detect_heading_only_stub(trimmed: &str) -> Option<String> {
    let non_empty: Vec<&str> = trimmed
        .lines()
        .map(str::trim)
        .filter(|l| !is_horizontal_rule_or_sep(l))
        .collect();
    if non_empty.len() != 1 || !is_markdown_heading_line(non_empty[0]) {
        return None;
    }
    let line = non_empty[0];
    let heading_text = line.trim_start_matches('#').trim();
    // Flattened single-line markdown chunks (e.g. `### Title 1. **Item**: ...`) carry real body
    // prose and must not be mistaken for empty heading-only stubs.
    let char_len = heading_text.chars().count();
    let word_count = heading_text.split_whitespace().count();
    let has_flattened_body = heading_text.contains(" - **")
        || heading_text.contains(" 1. ")
        || heading_text.contains(" 2. ")
        || heading_text.contains("**")
        || heading_text.contains("`: ")
        || heading_text.matches(". ").count() >= 2;
    if char_len > 140 || word_count > 16 || has_flattened_body {
        return None;
    }
    Some(sample_snippet(line, 64))
}

/// Inspect text for collapsed whitespace (for example words glued together after broken copy/paste).
///
/// Code fences, inline code, URLs, paths, hashes, and CJK text without ASCII word boundaries are
/// skipped to avoid false positives on normal technical or multilingual notes.
pub fn inspect_text_quality(content: &str) -> Vec<TextQualityFinding> {
    let cleaned = strip_code_segments(content);
    let mut findings = Vec::new();
    let mut long_glued_tokens = Vec::new();

    for raw_token in cleaned.split_whitespace() {
        let token = raw_token.trim_matches(is_prose_punctuation);
        if token.is_empty() || is_exempt_token(token) {
            continue;
        }
        let char_count = token.chars().count();
        let all_alpha_spaced_script = token.chars().all(is_spaced_script_alpha);
        if char_count >= 28 && all_alpha_spaced_script {
            long_glued_tokens.push(sample_snippet(token, 48));
        }
    }

    if long_glued_tokens.len() >= 2 {
        findings.push(TextQualityFinding {
            reason: format!(
                "detected {} unusually long glued word tokens (>= 28 chars without whitespace)",
                long_glued_tokens.len()
            ),
            sample: long_glued_tokens[0].clone(),
        });
    } else if long_glued_tokens.len() == 1 && looks_collapsed_mixed_case(&long_glued_tokens[0]) {
        findings.push(TextQualityFinding {
            reason: "detected collapsed multi-word token without whitespace".to_string(),
            sample: long_glued_tokens[0].clone(),
        });
    }

    // Check overall whitespace ratio on prose lines made mostly of spaced-script characters.
    let mut spaced_chars = 0usize;
    let mut whitespace_chars = 0usize;
    let mut total_prose_chars = 0usize;
    let mut digit_alpha_transitions = 0usize;

    for raw_token in cleaned.split_whitespace() {
        let token = raw_token.trim_matches(is_prose_punctuation);
        if token.is_empty() || is_exempt_token(token) {
            continue;
        }
        total_prose_chars += token.chars().count() + 1;
        whitespace_chars += 1;
        let mut prev_kind: Option<bool> = None; // true = alpha, false = digit
        for ch in token.chars() {
            if is_spaced_script_alpha(ch) {
                spaced_chars += 1;
                if prev_kind == Some(false) {
                    digit_alpha_transitions += 1;
                }
                prev_kind = Some(true);
            } else if ch.is_ascii_digit() {
                if prev_kind == Some(true) {
                    digit_alpha_transitions += 1;
                }
                prev_kind = Some(false);
            } else {
                prev_kind = None;
            }
        }
    }

    if total_prose_chars >= 60 && spaced_chars * 2 >= total_prose_chars {
        let ratio = whitespace_chars.saturating_sub(1) as f64 / total_prose_chars as f64;
        if ratio < 0.04 {
            findings.push(TextQualityFinding {
                reason: format!(
                    "abnormally low whitespace ratio ({ratio:.3}) for prose text ({total_prose_chars} chars)"
                ),
                sample: sample_snippet(cleaned.trim(), 64),
            });
        } else if digit_alpha_transitions >= 8 && ratio < 0.08 {
            findings.push(TextQualityFinding {
                reason: format!(
                    "repeated glued word/digit boundaries ({digit_alpha_transitions}) with low whitespace ratio ({ratio:.3})"
                ),
                sample: sample_snippet(cleaned.trim(), 64),
            });
        }
    }

    findings
}

/// Enforce `policy` on `content`. Returns formatted warnings in `Warn` mode and an error in
/// `Reject` mode.
pub fn enforce_text_quality(
    content: &str,
    policy: DegradedTextPolicy,
) -> MemoryResult<Vec<String>> {
    if policy == DegradedTextPolicy::Off {
        return Ok(Vec::new());
    }
    let findings = inspect_text_quality(content);
    if findings.is_empty() {
        return Ok(Vec::new());
    }
    let warnings: Vec<String> = findings
        .into_iter()
        .map(|f| format!("degraded text: {} (sample: {:?})", f.reason, f.sample))
        .collect();
    if policy == DegradedTextPolicy::Reject {
        return Err(MemoryError::InvalidFile(warnings.join("; ")));
    }
    Ok(warnings)
}

fn strip_code_segments(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_fence = false;
    for line in input.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }
        let mut in_inline = false;
        for ch in line.chars() {
            if ch == '`' {
                in_inline = !in_inline;
                out.push(' ');
            } else if !in_inline {
                out.push(ch);
            }
        }
        out.push(' ');
    }
    out
}

fn is_prose_punctuation(ch: char) -> bool {
    matches!(
        ch,
        '.' | ','
            | ';'
            | ':'
            | '!'
            | '?'
            | '\''
            | '"'
            | '('
            | ')'
            | '['
            | ']'
            | '{'
            | '}'
            | '<'
            | '>'
    )
}

fn is_exempt_token(token: &str) -> bool {
    let lower = token.to_ascii_lowercase();
    lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("file://")
        || lower.starts_with("ssh://")
        || token.contains('/')
        || token.contains('\\')
        || token.contains("::")
        || token.contains('_')
        || token.contains('-')
        || token.contains('.')
        || (token.len() >= 16 && token.chars().all(|c| c.is_ascii_hexdigit()))
}

fn is_spaced_script_alpha(ch: char) -> bool {
    ch.is_ascii_alphabetic() || ('\u{0400}'..='\u{04FF}').contains(&ch)
}

fn looks_collapsed_mixed_case(token: &str) -> bool {
    let mut transitions = 0usize;
    let mut prev_upper: Option<bool> = None;
    for ch in token.chars() {
        if !ch.is_alphabetic() {
            continue;
        }
        let upper = ch.is_uppercase();
        if prev_upper == Some(false) && upper {
            transitions += 1;
        }
        prev_upper = Some(upper);
    }
    transitions >= 3
}

fn sample_snippet(value: &str, max_chars: usize) -> String {
    let chars: Vec<char> = value.chars().collect();
    if chars.len() <= max_chars {
        value.to_string()
    } else {
        let mut s: String = chars.into_iter().take(max_chars).collect();
        s.push('…');
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_collapsed_whitespace_prose() {
        let bad = "ThisisalongcollapsedparagraphwheremanyEnglishwordsgotgluedtogetherwithoutanyspacesaftercopyingfromaPDFdocument";
        for variant in [
            bad.to_string(),
            format!("{bad}."),
            format!("{bad},"),
            format!("\"{bad}\""),
            format!("({bad})"),
        ] {
            let findings = inspect_text_quality(&variant);
            assert!(
                !findings.is_empty(),
                "expected degraded text finding for: {variant}"
            );
        }
        assert!(enforce_text_quality(bad, DegradedTextPolicy::Reject).is_err());
        assert!(
            !enforce_text_quality(bad, DegradedTextPolicy::Warn)
                .expect("warn")
                .is_empty()
        );
        assert!(
            enforce_text_quality(bad, DegradedTextPolicy::Off)
                .expect("off")
                .is_empty()
        );
    }

    #[test]
    fn allows_normal_english_russian_cjk_urls_paths_and_code() {
        let ok_notes = [
            "Keep the Qdrant server invariant on Mac Studio. See https://example.com/very/long/path/with/many/segments/without/spaces for details.",
            "Настроить маршрутизацию через локальный конфиг /Users/principalwater/Documents/homelab/core/inventory.yaml и проверить состояние.",
            "```rust\nlet verylongidentifierwithoutanyspacesinthiscodeblockexample = 42;\n```",
            "日本語のテキストは空白なしでも正常な文章として扱われます。システムの設定を確認して問題がなければ続行してください。",
            "Commit hash 0123456789abcdef0123456789abcdef0123456789abcdef and snake_case_identifier_that_is_very_long_indeed.",
        ];
        for note in ok_notes {
            assert!(
                inspect_text_quality(note).is_empty(),
                "false positive on: {note}"
            );
        }
    }

    #[test]
    fn hygiene_detects_all_pollution_kinds() {
        // ProcessDump
        let ps_header = "PID PPID USER %CPU %MEM CMD\n1 0 root 0.0 0.1 /sbin/init";
        assert!(
            inspect_memory_hygiene(ps_header)
                .iter()
                .any(|f| f.kind == HygieneKind::ProcessDump)
        );
        let ps_kworker = "root 42 2 0 0 0 0 [kworker+] 0.0 0.0";
        assert!(
            inspect_memory_hygiene(ps_kworker)
                .iter()
                .any(|f| f.kind == HygieneKind::ProcessDump)
        );
        let ps_agetty = "root 812 1 0 00:00 ? 00:00:00 /sbin/agetty --noclear tty1";
        assert!(
            inspect_memory_hygiene(ps_agetty)
                .iter()
                .any(|f| f.kind == HygieneKind::ProcessDump)
        );
        let ps_numeric = "root 101 0.1 0.5 1234 567 ? Ss 00:01 python\napp 202 1.2 2.4 8888 999 ? Sl 00:05 server";
        assert!(
            inspect_memory_hygiene(ps_numeric)
                .iter()
                .any(|f| f.kind == HygieneKind::ProcessDump)
        );

        // RawLogDump
        let logs = "2026-04-01T10:00:00Z INFO startup complete\n\
                    2026-04-01T10:00:01Z DEBUG loading config\n\
                    2026-04-01T10:00:02Z WARN retrying socket\n\
                    2026-04-01T10:00:03Z ERROR connection refused";
        assert!(
            inspect_memory_hygiene(logs)
                .iter()
                .any(|f| f.kind == HygieneKind::RawLogDump)
        );
        let filter_logs = "12:00:01 accepted item a\n12:00:02 rejected item b\n12:00:03 accepted item c\n12:00:04 rejected item d";
        assert!(
            inspect_memory_hygiene(filter_logs)
                .iter()
                .any(|f| f.kind == HygieneKind::RawLogDump)
        );

        // HeadingOnlyStub
        assert!(
            inspect_memory_hygiene("# Architecture Overview\n\n---\n")
                .iter()
                .any(|f| f.kind == HygieneKind::HeadingOnlyStub)
        );

        // ChatHeaderStub
        assert!(
            inspect_memory_hygiene("## [68] assistant 14:22\n\nok")
                .iter()
                .any(|f| f.kind == HygieneKind::ChatHeaderStub)
        );
        assert!(
            inspect_memory_hygiene("## 000001 User Timestamp: 2026-04-01T10:00:00Z\n")
                .iter()
                .any(|f| f.kind == HygieneKind::ChatHeaderStub)
        );

        // FenceStub
        assert!(
            inspect_memory_hygiene("## Example\n```rust\n")
                .iter()
                .any(|f| f.kind == HygieneKind::FenceStub)
        );
        assert!(
            inspect_memory_hygiene("~~~yaml\n")
                .iter()
                .any(|f| f.kind == HygieneKind::FenceStub)
        );

        // SeparatorOnly
        for sep in ["", "   \n\t ", "---", "=== *** ---", "..."] {
            assert!(
                inspect_memory_hygiene(sep)
                    .iter()
                    .any(|f| f.kind == HygieneKind::SeparatorOnly),
                "expected SeparatorOnly for {sep:?}"
            );
        }

        // Enforcement rejects unless verbatim + non-empty evidence_ref.
        assert!(enforce_memory_hygiene(ps_header, false, None).is_err());
        assert!(enforce_memory_hygiene(ps_header, true, None).is_err());
        assert!(enforce_memory_hygiene(ps_header, true, Some("   ")).is_err());
        assert!(enforce_memory_hygiene(ps_header, true, Some("doc:ps-snapshot-1")).is_ok());
    }

    #[test]
    fn hygiene_allows_short_genuine_russian_and_english_facts() {
        let valid_facts = [
            "У Люды есть собака.",
            "Мужа Люды зовут Влад.",
            "Люда вообще не переносит алкоголь.",
            "Team uses Rust.",
            "Qdrant stays on Mac Studio.",
            "## [1] user 09:00\nDecision: always preserve legacy wire compatibility for MemoryRecord and Relation.",
            "# Note\n```rust\nlet x = 1;\n```\nVerified invariant.",
            "2026-04-01T10:00:00Z INFO deployment finished cleanly without errors.",
            "### 5 Fixes & Divergence Upgrades in v1.3 1. **Sleep Reflection**: Step 1 runs read-only check and summarizes daily changes cleanly.",
            "### 1. Three-Contour Model - **Slow 3-Axis Vector**: warmth starts at 20 and evolves gradually across sessions.",
        ];
        for fact in valid_facts {
            let findings = inspect_memory_hygiene(fact);
            assert!(
                findings.is_empty(),
                "false positive on valid fact {fact:?}: {findings:?}"
            );
            assert!(enforce_memory_hygiene(fact, false, None).is_ok());
        }
    }

    #[test]
    fn hygiene_detects_new_noise_kinds_without_false_positives() {
        assert!(
            inspect_memory_hygiene("Unmatched prompt history row: /status")
                .iter()
                .any(|f| f.kind == HygieneKind::UnmatchedPromptRow)
        );
        assert!(
            inspect_memory_hygiene("/usage")
                .iter()
                .any(|f| f.kind == HygieneKind::UnmatchedPromptRow)
        );
        assert!(
            inspect_memory_hygiene(
                "<environment_context>\n  <cwd>/Users/me</cwd>\n  <shell>zsh</shell>\n</environment_context>"
            )
            .iter()
            .any(|f| f.kind == HygieneKind::EnvContextWrapper)
        );
        for filler in [
            "ok",
            "thanks!",
            "User: got it.",
            "assistant: sure",
            "спасибо",
        ] {
            assert!(
                inspect_memory_hygiene(filler)
                    .iter()
                    .any(|f| f.kind == HygieneKind::ChatFillerTurn),
                "expected ChatFillerTurn for {filler:?}"
            );
        }
        for short_wrap in ["---\n<div/>\n---", "[2026-12-12] ---", "<wrap>hi</wrap>"] {
            assert!(
                inspect_memory_hygiene(short_wrap)
                    .iter()
                    .any(|f| f.kind == HygieneKind::SeparatorOrEmptyBody),
                "expected SeparatorOrEmptyBody for {short_wrap:?}"
            );
        }
        for ok in [
            "Port 6333 is Qdrant REST.",
            "У Люды есть собака.",
            "Мужа Люды зовут Влад.",
            "Qdrant stays on Mac Studio.",
        ] {
            assert!(
                inspect_memory_hygiene(ok).is_empty(),
                "false positive: {ok}"
            );
        }
    }
}
