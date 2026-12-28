// SPDX-License-Identifier: Apache-2.0

//! Profile-specific idempotent brownfield surgical splicing (`ONB-02`).
//!
//! Supported marker span:
//! `<!-- artesian:memory:begin v1 profile=<advisory|assisted|autonomous> -->`
//! ...
//! `<!-- artesian:memory:end -->`
//!
//! Deterministic placement:
//! 1. Replace an existing single clean marker span in place.
//! 2. Otherwise insert immediately after valid YAML frontmatter at byte 0.
//! 3. Otherwise insert at byte 0.
//!
//! Fails closed (returns `Err`, ZERO writes) on duplicate, unmatched, nested,
//! reversed, or malformed markers. First write creates `<file>.bak`.

use std::{
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail};
use clap::ValueEnum;

pub(crate) const MARKER_END_EXACT: &str = "<!-- artesian:memory:end -->";

pub(crate) const SUPPORTED_SPLICE_FILES: &[&str] = &[
    "AGENTS.md",
    "CLAUDE.md",
    "SOUL.md",
    "DESIGN.md",
    "MEMORY.md",
];

/// Autonomy profile controlling which directives are spliced into instruction files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum AutonomyProfile {
    /// Recall-only: ZERO write or Stop directives.
    Advisory,
    /// Recall plus suggest storing durable facts and ask before revising.
    Assisted,
    /// Full proactive memory loop with store/revise/Stop discipline.
    Autonomous,
}

impl AutonomyProfile {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Advisory => "advisory",
            Self::Assisted => "assisted",
            Self::Autonomous => "autonomous",
        }
    }
}

/// Planned splice result for one target file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SpliceOutcome {
    pub(crate) path: PathBuf,
    pub(crate) changed: bool,
    pub(crate) backup_path: Option<PathBuf>,
    pub(crate) diff: String,
    pub(crate) updated_content: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MarkerSpan {
    start: usize,
    end: usize,
}

/// Render the exact profile-specific marker block for a target filename.
pub(crate) fn render_splice_block(
    file_name: &str,
    profile: AutonomyProfile,
    project: &str,
) -> String {
    let is_memory_md = file_name.eq_ignore_ascii_case("MEMORY.md");
    let begin = format!(
        "<!-- artesian:memory:begin v1 profile={} -->",
        profile.as_str()
    );
    let body = if is_memory_md {
        match profile {
            AutonomyProfile::Advisory => format!(
                "## Artesian Memory View (Read-Only)\n\n\
This file is a thin compiled view and pointer into Artesian for project `{project}`.\n\
Use `memory.context` and `memory.find` (with `project=\"{project}\"`) to consult durable context."
            ),
            AutonomyProfile::Assisted => format!(
                "## Artesian Memory View (Pointer)\n\n\
This file is a thin compiled view and pointer into Artesian for project `{project}` — do not maintain a parallel hand-edited log here.\n\
Recall with `memory.context` / `memory.find` (always pass `project=\"{project}\"`); suggest `memory.store` or `memory.revise` for durable updates when appropriate."
            ),
            AutonomyProfile::Autonomous => format!(
                "## Artesian Memory View (Pointer)\n\n\
This file is a thin compiled view and pointer into Artesian for project `{project}` — never use it as the primary durable log.\n\
Query `memory.context` / `memory.find` with `project=\"{project}\"`; persist atomic durable facts via `memory.store` and update superseded nodes via `memory.revise`."
            ),
        }
    } else {
        match profile {
            AutonomyProfile::Advisory => format!(
                "## Artesian Memory (Advisory — Recall Only)\n\n\
- At the start of non-trivial work, call `memory.context` with `project=\"{project}\"` and `task_id` when available.\n\
- Use `memory.find` (with `project=\"{project}\"` and `latest_only=true`) for targeted lookups.\n\
- Skip recall on trivial acknowledgements, pure formatting edits, or already-injected context.\n\
- Keep recall scoped to `{project}`; never override the configured default collection."
            ),
            AutonomyProfile::Assisted => format!(
                "## Artesian Memory (Assisted)\n\n\
- At the start of non-trivial work, call `memory.context` with `project=\"{project}\"` and `task_id` when available.\n\
- Use `memory.find` (with `project=\"{project}\"` and `latest_only=true`) for targeted lookups.\n\
- When a durable decision, root cause, invariant, or rejected approach surfaces, suggest storing one atomic claim (`<=1,500` chars) with `memory.store` (`project=\"{project}\"`, `tags`, `task_id`).\n\
- Ask before calling `memory.revise` to replace an existing node; never store secrets or raw transcripts."
            ),
            AutonomyProfile::Autonomous => format!(
                "## Artesian Memory (Autonomous)\n\n\
- Start non-trivial tasks with `memory.context` (`project=\"{project}\"`, `task_id` when available) and targeted lookups via `memory.find` (`latest_only=true`, `include_history=false`).\n\
- Immediately after a durable learning (decision, invariant, verified fix, rejected approach, exact config/number), call `memory.store` with one atomic claim (`<=1,500` chars), `project=\"{project}\"`, `tags`, `task_id`, and optional v2 metadata (`concept_type` / `okf_type`, `state_key`, `memory_class`, `expires_at`, `event_start`, `event_end`, `event_precision`, `entity_refs`).\n\
- When an existing exact node is superseded or corrected, call `memory.revise` with `expected_generation_id`, stable `request_id`, `project=\"{project}\"`, and `task_id`.\n\
- Before Stop or handoff, ensure key durable facts are persisted; never store secrets or dump raw transcripts."
            ),
        }
    };
    format!("{begin}\n{body}\n{MARKER_END_EXACT}")
}

fn strip_prefix_ascii_ci<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    let head = s.get(..prefix.len())?;
    if head.eq_ignore_ascii_case(prefix) {
        Some(&s[prefix.len()..])
    } else {
        None
    }
}

/// Find the byte offset of the next HTML comment matching `(?i)<!--\s*artesian\s*:\s*memory`.
fn find_next_marker_like_comment(content: &str, start: usize) -> Option<usize> {
    let mut pos = start;
    while let Some(rel) = content[pos..].find("<!--") {
        let open = pos + rel;
        let after_open = &content[open + 4..];
        let s = after_open.trim_start_matches(char::is_whitespace);
        if let Some(s) = strip_prefix_ascii_ci(s, "artesian")
            && let Some(s) = strip_prefix_ascii_ci(s.trim_start_matches(char::is_whitespace), ":")
            && strip_prefix_ascii_ci(s.trim_start_matches(char::is_whitespace), "memory").is_some()
        {
            return Some(open);
        }
        pos = open + 4;
    }
    None
}

/// Parse and strictly validate Artesian markers in `content`.
///
/// Returns `Ok(None)` when no markers exist, `Ok(Some(span))` for a single clean
/// non-nested matched pair, or `Err` on any duplicate/unmatched/nested/malformed or
/// noncanonical marker-like HTML comment matching `(?i)<!--\s*artesian\s*:\s*memory`.
fn find_validated_marker_span(content: &str, path: &Path) -> Result<Option<MarkerSpan>> {
    #[derive(Debug)]
    enum Token {
        Begin(usize),
        End { end: usize },
    }

    let mut tokens = Vec::new();
    let mut cursor = 0;

    while let Some(open) = find_next_marker_like_comment(content, cursor) {
        let Some(close_rel) = content[open + 4..].find("-->") else {
            bail!(
                "malformed unclosed artesian memory marker in {}",
                path.display()
            );
        };
        let full_end = open + 4 + close_rel + 3;
        let tag = &content[open..full_end];
        if tag == MARKER_END_EXACT {
            tokens.push(Token::End { end: full_end });
        } else if is_canonical_begin_tag(tag) {
            tokens.push(Token::Begin(open));
        } else {
            bail!(
                "malformed or noncanonical artesian memory marker {tag:?} in {}; expected '<!-- artesian:memory:begin v1 profile=<advisory|assisted|autonomous> -->' or {MARKER_END_EXACT:?}",
                path.display()
            );
        }
        cursor = full_end;
    }

    if tokens.is_empty() {
        return Ok(None);
    }

    let mut begin_count = 0usize;
    let mut end_count = 0usize;
    let mut depth = 0isize;
    let mut span_start = None;
    let mut span_end = None;

    for tok in &tokens {
        match tok {
            Token::Begin(pos) => {
                begin_count += 1;
                depth += 1;
                if depth > 1 {
                    bail!("nested artesian memory markers in {}", path.display());
                }
                if span_start.is_none() {
                    span_start = Some(*pos);
                }
            }
            Token::End { end, .. } => {
                end_count += 1;
                depth -= 1;
                if depth < 0 {
                    bail!(
                        "unmatched or out-of-order artesian end marker in {}",
                        path.display()
                    );
                }
                span_end = Some(*end);
            }
        }
    }

    if begin_count != 1 || end_count != 1 {
        bail!(
            "duplicate or unmatched artesian memory markers in {} (begin={begin_count}, end={end_count})",
            path.display()
        );
    }
    if depth != 0 {
        bail!("unclosed artesian memory marker in {}", path.display());
    }

    Ok(Some(MarkerSpan {
        start: span_start.expect("validated begin"),
        end: span_end.expect("validated end"),
    }))
}

fn is_canonical_begin_tag(tag: &str) -> bool {
    [
        AutonomyProfile::Advisory,
        AutonomyProfile::Assisted,
        AutonomyProfile::Autonomous,
    ]
    .iter()
    .any(|p| tag == format!("<!-- artesian:memory:begin v1 profile={} -->", p.as_str()))
}

/// If `content` starts with valid YAML frontmatter (`---\n...\n---\n`), return the byte
/// offset immediately after the closing delimiter line (including its newline).
fn yaml_frontmatter_end(content: &str) -> Option<usize> {
    let first_line_end = if content.starts_with("---\r\n") {
        5
    } else if content.starts_with("---\n") {
        4
    } else {
        return None;
    };

    let mut pos = first_line_end;
    let mut saw_content = false;
    while pos < content.len() {
        let rest = &content[pos..];
        let (line, next_pos) = match rest.find('\n') {
            Some(rel) => (&rest[..rel], pos + rel + 1),
            None => (rest, content.len()),
        };
        let stripped = line.strip_suffix('\r').unwrap_or(line);
        if stripped == "---" || stripped == "..." {
            // Confirm body parses as YAML mapping (or empty mapping) before trusting as frontmatter.
            let body = &content[first_line_end..pos];
            if !saw_content || serde_yaml::from_str::<serde_yaml::Value>(body).is_ok() {
                return Some(next_pos);
            }
            return None;
        }
        if !stripped.trim().is_empty() {
            saw_content = true;
        }
        pos = next_pos;
    }
    None
}

/// Compute spliced content without mutating the filesystem.
pub(crate) fn compute_splice(
    path: &Path,
    existing: &str,
    profile: AutonomyProfile,
    project: &str,
) -> Result<String> {
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("AGENTS.md");
    let block = render_splice_block(file_name, profile, project);

    if let Some(span) = find_validated_marker_span(existing, path)? {
        let mut out = String::with_capacity(existing.len() + block.len());
        out.push_str(&existing[..span.start]);
        out.push_str(&block);
        out.push_str(&existing[span.end..]);
        return Ok(out);
    }

    if let Some(fm_end) = yaml_frontmatter_end(existing) {
        let (head, tail) = existing.split_at(fm_end);
        let sep_after = if tail.is_empty() || tail.starts_with('\n') || tail.starts_with("\r\n") {
            "\n"
        } else {
            "\n\n"
        };
        let mut out = String::with_capacity(existing.len() + block.len() + 8);
        out.push_str(head);
        out.push_str(&block);
        out.push_str(sep_after);
        out.push_str(tail);
        return Ok(out);
    }

    if existing.is_empty() {
        return Ok(format!("{block}\n"));
    }
    let sep = if existing.starts_with('\n') || existing.starts_with("\r\n") {
        "\n"
    } else {
        "\n\n"
    };
    Ok(format!("{block}{sep}{existing}"))
}

/// Build a compact unified diff between `old` and `new`.
pub(crate) fn unified_diff(path: &Path, old: &str, new: &str) -> String {
    if old == new {
        return String::new();
    }
    let old_lines: Vec<&str> = old.lines().collect();
    let new_lines: Vec<&str> = new.lines().collect();
    let mut prefix = 0;
    while prefix < old_lines.len()
        && prefix < new_lines.len()
        && old_lines[prefix] == new_lines[prefix]
    {
        prefix += 1;
    }
    let mut suffix = 0;
    while suffix < old_lines.len().saturating_sub(prefix)
        && suffix < new_lines.len().saturating_sub(prefix)
        && old_lines[old_lines.len() - 1 - suffix] == new_lines[new_lines.len() - 1 - suffix]
    {
        suffix += 1;
    }
    let old_end = old_lines.len() - suffix;
    let new_end = new_lines.len() - suffix;
    let ctx_before = prefix.saturating_sub(2);
    let ctx_after_old = (old_end + 2).min(old_lines.len());
    let ctx_after_new = (new_end + 2).min(new_lines.len());

    let label = path.display();
    let mut out = format!("--- a/{label}\n+++ b/{label}\n");
    out.push_str(&format!(
        "@@ -{},{} +{},{} @@\n",
        ctx_before + 1,
        ctx_after_old - ctx_before,
        ctx_before + 1,
        ctx_after_new - ctx_before
    ));
    for line in &old_lines[ctx_before..prefix] {
        out.push_str(&format!(" {line}\n"));
    }
    for line in &old_lines[prefix..old_end] {
        out.push_str(&format!("-{line}\n"));
    }
    for line in &new_lines[prefix..new_end] {
        out.push_str(&format!("+{line}\n"));
    }
    for line in &old_lines[old_end..ctx_after_old] {
        out.push_str(&format!(" {line}\n"));
    }
    out
}

/// Apply (or dry-run) surgical splices across all `targets` atomically:
/// validates every file first so a malformed marker in file N aborts with ZERO writes to files 1..N.
pub(crate) fn splice_files(
    targets: &[PathBuf],
    profile: AutonomyProfile,
    project: &str,
    dry_run: bool,
) -> Result<Vec<SpliceOutcome>> {
    let mut planned = Vec::with_capacity(targets.len());
    for path in targets {
        let existed = path.exists();
        let existing = if existed {
            fs::read_to_string(path)
                .with_context(|| format!("read splice target {}", path.display()))?
        } else {
            String::new()
        };
        let updated_content = compute_splice(path, &existing, profile, project)?;
        let changed = updated_content != existing;
        let diff = unified_diff(path, &existing, &updated_content);
        let bak_path = if existed && changed {
            let candidate = PathBuf::from(format!("{}.bak", path.display()));
            if !candidate.exists() {
                Some(candidate)
            } else {
                None
            }
        } else {
            None
        };
        planned.push((
            existed,
            existing,
            SpliceOutcome {
                path: path.clone(),
                changed,
                backup_path: bak_path,
                diff,
                updated_content,
            },
        ));
    }

    if dry_run {
        return Ok(planned.into_iter().map(|(_, _, out)| out).collect());
    }

    let mut results = Vec::with_capacity(planned.len());
    for (existed, existing, out) in planned {
        if out.changed {
            if let Some(parent) = out.path.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)?;
            }
            if existed && let Some(ref bak) = out.backup_path {
                fs::write(bak, existing.as_bytes())
                    .with_context(|| format!("write backup {}", bak.display()))?;
            }
            fs::write(&out.path, out.updated_content.as_bytes())
                .with_context(|| format!("write spliced file {}", out.path.display()))?;
        }
        results.push(out);
    }
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "artesian-splice-{label}-{}-{}",
            std::process::id(),
            chrono::Utc::now().timestamp_nanos_opt().unwrap_or_default()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn advisory_profile_contains_zero_write_or_stop_directives() {
        let forbidden = [
            "memory.store",
            "memory.revise",
            "memory store",
            "memory revise",
            "stop",
            "checkpoint",
            "write to memory",
            "store durable",
            "persist",
        ];
        for file in SUPPORTED_SPLICE_FILES {
            let block = render_splice_block(file, AutonomyProfile::Advisory, "demo");
            let lower = block.to_lowercase();
            for term in forbidden {
                assert!(
                    !lower.contains(term),
                    "advisory block for {file} must NOT contain {term:?}:\n{block}"
                );
            }
            assert!(block.contains("profile=advisory"));
        }
    }

    #[test]
    fn double_run_produces_zero_diff_and_preserves_yaml_frontmatter() {
        let dir = temp_dir("idempotent");
        let path = dir.join("CLAUDE.md");
        let initial = "---\ntitle: My Repo\ntags:\n  - rust\n---\n# Existing Heading\n\nKeep me.\n";
        fs::write(&path, initial).unwrap();

        let dry = splice_files(
            std::slice::from_ref(&path),
            AutonomyProfile::Assisted,
            "proj-x",
            true,
        )
        .unwrap();
        assert!(dry[0].changed);
        assert!(!dry[0].diff.is_empty());
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            initial,
            "dry-run must not mutate"
        );
        assert!(!PathBuf::from(format!("{}.bak", path.display())).exists());

        let first = splice_files(
            std::slice::from_ref(&path),
            AutonomyProfile::Assisted,
            "proj-x",
            false,
        )
        .unwrap();
        assert!(first[0].changed);
        let bak = PathBuf::from(format!("{}.bak", path.display()));
        assert!(bak.exists(), "first write creates .bak");
        assert_eq!(fs::read_to_string(&bak).unwrap(), initial);

        let after_first = fs::read_to_string(&path).unwrap();
        assert!(after_first.starts_with("---\ntitle: My Repo\ntags:\n  - rust\n---\n<!-- artesian:memory:begin v1 profile=assisted -->"));
        assert!(after_first.contains("# Existing Heading\n\nKeep me.\n"));

        // Second run: zero diff, .bak untouched.
        let second = splice_files(
            std::slice::from_ref(&path),
            AutonomyProfile::Assisted,
            "proj-x",
            false,
        )
        .unwrap();
        assert!(!second[0].changed);
        assert!(second[0].diff.is_empty());
        assert_eq!(fs::read_to_string(&path).unwrap(), after_first);
        assert_eq!(fs::read_to_string(&bak).unwrap(), initial);

        // Profile upgrade replaces exact span cleanly.
        let upgraded = splice_files(
            std::slice::from_ref(&path),
            AutonomyProfile::Autonomous,
            "proj-x",
            false,
        )
        .unwrap();
        assert!(upgraded[0].changed);
        let after_upgrade = fs::read_to_string(&path).unwrap();
        assert!(after_upgrade.contains("profile=autonomous"));
        assert!(!after_upgrade.contains("profile=assisted"));
        assert!(after_upgrade.contains("# Existing Heading\n\nKeep me.\n"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bad_markers_fail_closed_with_zero_writes() {
        let dir = temp_dir("failclosed");
        let good = dir.join("AGENTS.md");
        fs::write(&good, "# Clean file\n").unwrap();

        let bad_cases = [
            (
                "duplicate",
                "<!-- artesian:memory:begin v1 profile=advisory -->\na\n<!-- artesian:memory:end -->\n<!-- artesian:memory:begin v1 profile=advisory -->\nb\n<!-- artesian:memory:end -->\n",
            ),
            (
                "unmatched_begin",
                "<!-- artesian:memory:begin v1 profile=assisted -->\nno end here\n",
            ),
            ("unmatched_end", "# title\n<!-- artesian:memory:end -->\n"),
            (
                "nested",
                "<!-- artesian:memory:begin v1 profile=advisory -->\n<!-- artesian:memory:begin v1 profile=assisted -->\n<!-- artesian:memory:end -->\n<!-- artesian:memory:end -->\n",
            ),
            (
                "malformed_version",
                "<!-- artesian:memory:begin v99 profile=advisory -->\n<!-- artesian:memory:end -->\n",
            ),
            (
                "malformed_profile",
                "<!-- artesian:memory:begin v1 profile=rogue -->\n<!-- artesian:memory:end -->\n",
            ),
            (
                "unclosed_tag",
                "<!-- artesian:memory:begin v1 profile=advisory\n",
            ),
            (
                "reversed",
                "<!-- artesian:memory:end -->\n<!-- artesian:memory:begin v1 profile=advisory -->\n",
            ),
            (
                "no_leading_space_end_before_later_end",
                "<!-- artesian:memory:begin v1 profile=advisory -->\nold\n<!--artesian:memory:end -->\n# IMPORTANT USER CONTENT\n<!-- artesian:memory:end -->\n",
            ),
            (
                "no_leading_space_begin",
                "<!--artesian:memory:begin v1 profile=advisory -->\n<!-- artesian:memory:end -->\n",
            ),
            ("uppercase_marker", "<!-- ARTESIAN:MEMORY:END -->\n"),
            ("spaces_around_colon", "<!-- artesian : memory : end -->\n"),
            (
                "no_trailing_space_end",
                "<!-- artesian:memory:begin v1 profile=advisory -->\n<!-- artesian:memory:end-->\n",
            ),
            (
                "extra_inner_space_begin",
                "<!-- artesian:memory:begin  v1 profile=advisory -->\n<!-- artesian:memory:end -->\n",
            ),
            ("unknown_submarker", "<!-- artesian:memory:custom -->\n"),
            ("unclosed_bare_memory", "<!-- artesian:memory\n"),
            (
                "newline_after_comment_open",
                "<!--\nartesian:memory:end -->\n",
            ),
        ];

        for (label, content) in bad_cases {
            let bad = dir.join(format!("BAD_{label}.md"));
            fs::write(&bad, content).unwrap();
            let err = splice_files(
                &[good.clone(), bad.clone()],
                AutonomyProfile::Advisory,
                "proj",
                false,
            );
            assert!(err.is_err(), "expected fail-closed error for {label}");
            assert_eq!(
                fs::read_to_string(&good).unwrap(),
                "# Clean file\n",
                "sibling file must remain untouched on {label}"
            );
            assert_eq!(
                fs::read_to_string(&bad).unwrap(),
                content,
                "malformed file must remain untouched on {label}"
            );
            assert!(!PathBuf::from(format!("{}.bak", good.display())).exists());
            assert!(!PathBuf::from(format!("{}.bak", bad.display())).exists());
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn memory_md_is_thin_compiled_view_pointer() {
        let block = render_splice_block("MEMORY.md", AutonomyProfile::Autonomous, "proj-a");
        assert!(block.contains("thin compiled view and pointer"));
        assert!(block.contains("never use it as the primary durable log"));
    }
}
