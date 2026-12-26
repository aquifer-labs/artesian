// SPDX-License-Identifier: Apache-2.0

//! Deterministic noise filters and salience detection shared by harness hooks.
//!
//! Ports the proven Pi extension filters (`is_trivial_ack`, `is_non_anchor_prompt`,
//! `strip_host_prompt_wrappers`, `is_ephemeral_compaction_path`) plus a zero-LLM
//! salience detector for candidate queueing.

use serde::{Deserialize, Serialize};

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

#[allow(dead_code)]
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

#[allow(dead_code)]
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
    if let Some(after_open) = rest.strip_prefix("<<<") {
        if let Some(close_block) = after_open.find(">>>") {
            rest = after_open[close_block + 3..].trim_start();
        }
    }
    Some(rest.to_string())
}

fn strip_context_carryover(s: &str) -> Option<String> {
    let lower = s.to_lowercase();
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
    if rest.starts_with("## First run") {
        if let Some(nl) = rest.find('\n') {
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
    }
    Some(rest.to_string())
}

fn strip_file_change_notice(s: &str) -> Option<String> {
    let lower = s.to_lowercase();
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
        if let Some(body) = matched {
            if let Some(after_open) = body.strip_prefix("<<<") {
                if let Some(end) = after_open.find(">>>") {
                    rest = after_open[end + 3..].trim_start();
                    continue;
                }
            }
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
    if rest_trim.len() >= 8 && rest_trim[..8].eq_ignore_ascii_case("subject:") {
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

/// True for throwaway scratch/temp/attachment paths that should not snowball across compactions.
#[allow(dead_code)]
pub(crate) fn is_ephemeral_compaction_path(file_path: &str) -> bool {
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
