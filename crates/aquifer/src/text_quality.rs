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
}
