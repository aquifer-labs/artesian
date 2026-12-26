// SPDX-License-Identifier: Apache-2.0

//! Consolidation/recharge pass — distills stored memory records into canonical QA claim units.
//!
//! ## Why
//!
//! As an agent loop accumulates memory, the same fact is often stored multiple times with slight
//! paraphrase variants ("we use Rust", "the team chose Rust", "Rust was selected"). These
//! near-duplicates waste tokens and can confuse retrieval. A consolidation pass:
//!
//! 1. Groups near-duplicate records by normalized Jaccard similarity.
//! 2. Distills each group into a canonical **QA claim unit**: a `question` (what is being
//!    asserted) and an `answer` (the canonical fact).
//! 3. Attaches **governance fields** (`scope`, `version`, `source`) — the `scope` field is
//!    the same [`crate::MemoryScope`] used by the Step-4 transactional isolation key, so
//!    consolidated claims are automatically scoped to the right operator/agent/run.
//!
//! ## Honesty note (Corrective-RAG / Graph-RAG)
//!
//! This is the "verify-then-consolidate" half of Corrective-RAG — the ACC qualify-gate already
//! implements the corrective half (drift/relevance/novelty check before admission). Graph-RAG
//! (relational memory via a `relational_map` CCS field) is a future direction and is not
//! implemented here.
//!
//! ## Usage
//!
//! ```no_run
//! # use aquifer::{MemoryRecord, consolidation::{consolidation_pass, ConsolidationOptions}};
//! # let records: Vec<MemoryRecord> = vec![];
//! let report = consolidation_pass(&records, &ConsolidationOptions::default());
//! println!("dedup removed {} records; footprint {} → {} tokens",
//!     report.dedup_removed, report.footprint_tokens_before, report.footprint_tokens_after);
//! ```

use std::collections::{BTreeMap, HashMap};

use crate::{MemoryRecord, MemoryScope, MemoryState, ResolvedScope};

/// Governance metadata attached to every consolidated claim.
///
/// `scope` is the [`MemoryScope`] isolation key — the same field the transactional
/// multi-writer substrate uses for per-scope isolation (Step 4). Consolidated claims inherit
/// the scope of their source records so they remain correctly isolated after consolidation.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct GovernanceFields {
    /// Per-scope isolation key — maps to [`MemoryScope`] from the transactional substrate.
    pub scope: Option<MemoryScope>,
    /// Monotonic version counter for this claim within its scope.
    pub version: u32,
    /// Comma-separated `node_id`s of the source records this claim was distilled from.
    pub source: String,
}

/// A canonical claim unit distilled from one or more near-duplicate source records.
///
/// Content is stored as `Q: {question}\nA: {answer}` — structured, human-readable, and
/// useful for both retrieval and agent consumption.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ConsolidationClaim {
    /// The topic / question this claim answers (extracted from the leading sentence).
    pub question: String,
    /// The canonical answer / fact (the rest of the content).
    pub answer: String,
    /// Governance metadata for isolation and audit.
    pub governance: GovernanceFields,
    /// Storage ID of the canonical source.
    pub canonical_id: String,
    /// Storage IDs of every source record consolidated into this claim.
    pub source_ids: Vec<String>,
    /// Full structured content (`Q: … \nA: …`) suitable for storing back via `StoreMemory`.
    pub content: String,
    /// Tags inherited from the most-recent source record.
    pub tags: Vec<String>,
}

impl ConsolidationClaim {
    /// Render as a `StoreMemory`-compatible content string.
    pub fn render(&self) -> String {
        self.content.clone()
    }
}

/// Options for the consolidation pass.
#[derive(Debug, Clone)]
pub struct ConsolidationOptions {
    /// Jaccard similarity threshold for grouping near-duplicates when `exact_only` is `false`.
    pub similarity_threshold: f32,
    /// When `true` (safe default per §6.1), auto-merge strictly exact verified duplicates
    /// inside identical ownership and visibility boundaries (never naive token/numeric subset matching).
    pub exact_only: bool,
    /// Override scope for all output claims (defaults to scope of source records).
    pub scope_override: Option<MemoryScope>,
    /// Label used as the `source` prefix in governance fields.
    pub source_label: String,
}

impl Default for ConsolidationOptions {
    fn default() -> Self {
        Self {
            similarity_threshold: 0.6,
            exact_only: true,
            scope_override: None,
            source_label: "consolidation-pass".to_string(),
        }
    }
}

/// Summary of a consolidation pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConsolidationReport {
    /// Number of input records.
    pub input_records: usize,
    /// Number of output canonical claim units (groups).
    pub output_claims: usize,
    /// Number of near-duplicate records removed (input_records - output_claims).
    pub dedup_removed: usize,
    /// Estimated token footprint before consolidation (chars / 4 approximation).
    pub footprint_tokens_before: usize,
    /// Estimated token footprint after consolidation.
    pub footprint_tokens_after: usize,
    /// The consolidated claim units.
    pub claims: Vec<ConsolidationClaim>,
}

/// Run the consolidation pass over `records`.
///
/// This function is deterministic and does not require an LLM. It groups near-duplicate
/// records by normalized Jaccard word-set similarity, then distills each group into one
/// canonical [`ConsolidationClaim`].
///
/// For LLM-powered semantic consolidation (optional), the caller can post-process the
/// `claims` by calling an LLM with each claim's `content` to rephrase or summarize.
pub fn consolidation_pass(
    records: &[MemoryRecord],
    options: &ConsolidationOptions,
) -> ConsolidationReport {
    let mut partitions = BTreeMap::<_, Vec<_>>::new();
    for record in records.iter().filter(|record| {
        record.is_memory_entity()
            && record.state == MemoryState::Active
            && !record.metadata.contains_key("needs_revalidation")
            && !is_excluded_from_consolidation(record)
    }) {
        let project = record.project.as_deref().unwrap_or_default();
        let Ok(scope) = ResolvedScope::for_project(project) else {
            continue;
        };
        let boundary = scope.as_ref().and_then(|scope| scope.boundary_id.clone());
        if let Some(scope) = &scope
            && (boundary.is_none() || record.user_id.as_deref() != Some(&scope.owner))
        {
            continue;
        }
        let collection = scope.map(|scope| scope.collection);
        let kind = record.record_kind.map(|kind| kind.as_str());
        partitions
            .entry((
                collection,
                record.user_id.as_deref(),
                boundary,
                kind,
                project,
                record.scope.map(|scope| scope.as_str()),
                &record.agent_id,
                &record.session_id,
                &record.task_id,
            ))
            .or_default()
            .push(record);
    }
    let input_records = partitions.values().map(Vec::len).sum::<usize>();
    let footprint_before = partitions
        .values()
        .flatten()
        .map(|r| r.content.len() / 4 + 1)
        .sum();
    let mut groups = Vec::new();
    for records in partitions.values_mut() {
        records.sort_by(|a, b| {
            b.created_at
                .cmp(&a.created_at)
                .then_with(|| a.id.cmp(&b.id))
        });
        let normalized: Vec<_> = records
            .iter()
            .map(|r| normalize_words(&r.content))
            .collect();
        let exact_keys: Vec<_> = records
            .iter()
            .map(|r| normalize_exact_content(&r.content))
            .collect();
        let qualifiers: Vec<_> = records.iter().map(|r| qualifiers(&r.content)).collect();
        let mut assigned = vec![false; records.len()];
        for (i, canonical) in records.iter().enumerate() {
            if assigned[i] {
                continue;
            }
            let mut group = vec![*canonical];
            for j in i + 1..records.len() {
                if assigned[j] {
                    continue;
                }
                let should_merge = if options.exact_only {
                    exact_keys[i] == exact_keys[j]
                } else {
                    qualifiers[i] == qualifiers[j]
                        && jaccard(&normalized[i], &normalized[j]) >= options.similarity_threshold
                };
                if should_merge {
                    group.push(records[j]);
                    assigned[j] = true;
                }
            }
            groups.push(group);
        }
    }

    let mut claims = Vec::with_capacity(groups.len());

    for (group_idx, group) in groups.iter().enumerate() {
        let canonical = group[0];
        let (question, answer) = split_qa(&canonical.content);
        let source_ids: Vec<_> = group.iter().map(|record| record.id.to_string()).collect();
        let scope = if canonical
            .project
            .as_deref()
            .is_some_and(|p| p.contains('/'))
        {
            canonical.scope
        } else {
            options.scope_override.or(canonical.scope)
        };
        let source_label = group
            .iter()
            .map(|record| record.node_id.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        let content = format!("Q: {question}\nA: {answer}");

        claims.push(ConsolidationClaim {
            question: question.clone(),
            answer: answer.clone(),
            governance: GovernanceFields {
                scope,
                version: (group_idx as u32) + 1,
                source: format!("{}: {}", options.source_label, source_label),
            },
            canonical_id: canonical.id.to_string(),
            source_ids,
            content,
            tags: canonical.tags.clone(),
        });
    }

    let footprint_after: usize = claims.iter().map(|c| c.content.len() / 4 + 1).sum();

    ConsolidationReport {
        input_records,
        output_claims: claims.len(),
        dedup_removed: input_records.saturating_sub(claims.len()),
        footprint_tokens_before: footprint_before,
        footprint_tokens_after: footprint_after,
        claims,
    }
}

fn is_excluded_from_consolidation(record: &MemoryRecord) -> bool {
    if record
        .metadata
        .get("immutable")
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("true"))
        || record
            .metadata
            .get("exclude_from_dream")
            .is_some_and(|v| v.trim().eq_ignore_ascii_case("true"))
    {
        return true;
    }
    crate::v2_ext::V2Ext::from_metadata(&record.metadata)
        .ok()
        .flatten()
        .is_some_and(|ext| ext.immutable == Some(true) || ext.exclude_from_dream == Some(true))
}

fn normalize_exact_content(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Auto-supersede guard (§6.1): requires exact scoped `state_key`, matching ownership/project,
/// matching `expected_head`, and monotonic temporal ordering (`new > old`).
pub fn can_auto_supersede(
    old: &MemoryRecord,
    new: &MemoryRecord,
    expected_head: Option<&str>,
) -> bool {
    if is_excluded_from_consolidation(old) || is_excluded_from_consolidation(new) {
        return false;
    }
    if old.project != new.project || old.user_id != new.user_id {
        return false;
    }
    let Some(old_key) = old
        .metadata
        .get(crate::v2_ext::STATE_KEY_METADATA_KEY)
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
    else {
        return false;
    };
    let Some(new_key) = new
        .metadata
        .get(crate::v2_ext::STATE_KEY_METADATA_KEY)
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
    else {
        return false;
    };
    if old_key != new_key {
        return false;
    }
    if expected_head != Some(old.id.as_str()) {
        return false;
    }
    new.created_at > old.created_at
}

// shortcut: recognize explicit numeric and polarity markers, upgrade with a validated entailment model.
fn qualifiers(text: &str) -> (Vec<&str>, Vec<String>) {
    let numbers = text
        .match_indices(|c: char| c.is_numeric() || matches!(c, '+' | '-' | '−'))
        .filter_map(|(start, c)| {
            let tail = &text[start + c.len()..];
            let length = tail
                .find(|c: char| {
                    !c.is_numeric() && !matches!(c, '.' | ',' | '/' | ':' | '-' | '%' | '+')
                })
                .unwrap_or(tail.len());
            let token = text[start..start + c.len() + length].trim_end_matches(['.', ',', ':']);
            token
                .chars()
                .any(|c| c.is_numeric())
                .then_some((start, token))
        })
        .scan(0, |end, (start, token)| {
            if start < *end {
                Some(None)
            } else {
                *end = start + token.len();
                Some(Some(token))
            }
        })
        .flatten()
        .collect();
    let polarity = text
        .split(|c: char| !c.is_alphabetic() && c != '\'' && c != '’')
        .map(|word| word.to_lowercase().replace('’', "'"))
        .filter(|word| {
            matches!(
                word.as_str(),
                "no" | "not"
                    | "never"
                    | "none"
                    | "without"
                    | "cannot"
                    | "deny"
                    | "denied"
                    | "disable"
                    | "disabled"
                    | "disallow"
                    | "forbid"
                    | "forbidden"
                    | "false"
                    | "не"
                    | "нет"
                    | "нельзя"
                    | "без"
                    | "никогда"
                    | "запрещено"
            ) || word.ends_with("n't")
        })
        .collect();
    (numbers, polarity)
}

fn normalize_words(text: &str) -> Vec<&str> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect()
}

fn jaccard(a: &[&str], b: &[&str]) -> f32 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    // Use word counts; normalize to lowercase for comparison.
    let mut counts: HashMap<String, (usize, usize)> = HashMap::new();
    for w in a {
        counts.entry(w.to_lowercase()).or_default().0 += 1;
    }
    for w in b {
        counts.entry(w.to_lowercase()).or_default().1 += 1;
    }
    let intersection: usize = counts.values().map(|(ca, cb)| ca.min(cb)).sum();
    let union: usize = counts.values().map(|(ca, cb)| ca.max(cb)).sum();
    if union == 0 {
        1.0
    } else {
        intersection as f32 / union as f32
    }
}

fn split_qa(content: &str) -> (String, String) {
    // If content already starts with "Q:" or "Question:", keep as-is.
    let trimmed = content.trim();
    if trimmed.starts_with("Q:") || trimmed.starts_with("Question:") {
        let parts: Vec<&str> = trimmed.splitn(2, '\n').collect();
        if parts.len() == 2 {
            return (
                parts[0].trim_start_matches("Q:").trim().to_string(),
                parts[1].trim().to_string(),
            );
        }
    }
    // Use the first sentence, or the first 80 characters if there is no terminator.
    let question_end = trimmed
        .find(['.', '?', '!'])
        .map(|i| i + 1)
        .unwrap_or_else(|| {
            trimmed
                .char_indices()
                .nth(80)
                .map_or(trimmed.len(), |(offset, _)| offset)
        });
    let question = trimmed[..question_end].trim().to_string();
    let answer = if question_end < trimmed.len() {
        trimmed[question_end..].trim().to_string()
    } else {
        trimmed.to_string()
    };
    (question, answer)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MemoryId, MemoryRecord, MemoryTier};
    use std::collections::BTreeMap;

    fn make_record(id: &str, content: &str) -> MemoryRecord {
        MemoryRecord::new(
            MemoryId::new(id),
            id,
            content,
            vec!["test".to_string()],
            BTreeMap::new(),
            MemoryTier::L1Atom,
        )
    }

    #[test]
    fn conflicting_facts_and_distinct_boundaries_stay_separate() {
        let baseline =
            "The service permits clients to export the data on 2026-03-10 at a threshold of 120.";
        let cases = [
            baseline.replace("permits", "does not permit"),
            baseline.replace("120", "-120"),
            baseline.replace("2026-03-10", "2026-03-11"),
        ];
        for conflict in cases {
            let records = [make_record("a", baseline), make_record("b", &conflict)];
            assert_eq!(
                consolidation_pass(&records, &Default::default()).output_claims,
                2
            );
        }
        let mut records = [
            make_record("a", baseline),
            make_record("b", baseline),
            make_record("c", baseline),
        ];
        for (record, (owner, namespace)) in records.iter_mut().zip([
            ("alice", "personal/alice/work/acme/project"),
            ("alice", "personal/alice/work/contoso/project"),
            ("bob", "personal/bob/work/acme/project"),
        ]) {
            record.user_id = Some(owner.into());
            record.project = Some(namespace.into());
        }
        assert_eq!(
            consolidation_pass(&records, &Default::default()).output_claims,
            3
        );
    }

    #[test]
    fn exact_duplicates_are_merged_into_one_claim() {
        let records = vec![
            make_record("a", "the team chose Rust for the core crates"),
            make_record("b", "the team chose Rust for the core crates"),
        ];
        let report = consolidation_pass(&records, &ConsolidationOptions::default());
        assert_eq!(report.input_records, 2);
        assert_eq!(report.output_claims, 1);
        assert_eq!(report.dedup_removed, 1);
    }

    #[test]
    fn near_duplicates_are_merged() {
        // Opt-in Jaccard mode (`exact_only: false`) still merges close paraphrases.
        let records = vec![
            make_record("a", "the team chose Rust for the core crate"),
            make_record("b", "the team chose Rust for the core crates"), // one word differs
            make_record("c", "Python is a scripting language with a GIL"), // distinct
        ];
        let report = consolidation_pass(
            &records,
            &ConsolidationOptions {
                exact_only: false,
                ..ConsolidationOptions::default()
            },
        );
        assert_eq!(report.input_records, 3);
        assert!(
            report.output_claims <= 2,
            "near-duplicates should merge into one claim"
        );
        assert!(
            report.dedup_removed >= 1,
            "should remove at least one near-duplicate"
        );
    }

    #[test]
    fn exact_only_default_never_merges_swapped_numeric_assignments() {
        let records = vec![
            make_record("a", "A=5 B=9"),
            make_record("b", "A=9 B=5"),
            make_record("c", "A=5 B=9"),
        ];
        let report = consolidation_pass(&records, &ConsolidationOptions::default());
        assert_eq!(
            report.output_claims, 2,
            "A=5 B=9 and A=9 B=5 must NOT merge"
        );
        assert_eq!(report.dedup_removed, 1, "only exact duplicate merges");
    }

    #[test]
    fn auto_supersede_requires_state_key_expected_head_and_monotonic_time() {
        let mut old = make_record("old", "mode=alpha");
        let mut new = make_record("new", "mode=beta");
        old.project = Some("proj".into());
        new.project = Some("proj".into());
        old.created_at = chrono::Utc::now() - chrono::Duration::hours(2);
        new.created_at = chrono::Utc::now() - chrono::Duration::hours(1);

        assert!(!can_auto_supersede(&old, &new, Some("old")));
        old.metadata
            .insert(crate::v2_ext::STATE_KEY_METADATA_KEY.into(), "mode".into());
        new.metadata
            .insert(crate::v2_ext::STATE_KEY_METADATA_KEY.into(), "mode".into());
        assert!(can_auto_supersede(&old, &new, Some("old")));
        assert!(!can_auto_supersede(&old, &new, Some("wrong")));
        assert!(!can_auto_supersede(&new, &old, Some("new")));
    }

    #[test]
    fn distinct_records_each_become_a_claim() {
        let records = vec![
            make_record("a", "chose Rust for performance"),
            make_record("b", "Python is the scripting layer"),
            make_record("c", "Postgres stores the relational data"),
        ];
        let report = consolidation_pass(&records, &ConsolidationOptions::default());
        assert_eq!(
            report.output_claims, 3,
            "all distinct records stay separate"
        );
        assert_eq!(report.dedup_removed, 0);
    }

    #[test]
    fn claim_content_has_qa_format() {
        let records = vec![make_record(
            "a",
            "the team chose Rust for the systems crate.",
        )];
        let report = consolidation_pass(&records, &ConsolidationOptions::default());
        assert_eq!(report.claims.len(), 1);
        assert!(
            report.claims[0].content.starts_with("Q:"),
            "claim content should start with Q:"
        );
    }

    #[test]
    fn claims_split_multilingual_text_at_character_boundaries() {
        let short =
            "本日の読書会では新しい本を紹介したあとで次回の日程と会場について全員で相談します";
        let russian =
            "Каждый вечер команда записывает наблюдения о погоде и проверяет общий журнал дня";
        let ascii =
            "The team marked the garden path with coloured stones before adding the last sign";
        let emoji =
            "The garden team checked every tree in the row before marking the first blossom 🌸";
        let long_question = format!("{ascii} near the gate?");
        assert_eq!(russian.chars().count(), 80);
        assert_eq!(ascii.len(), 80);
        assert_eq!(emoji.chars().count(), 80);
        for (text, question, answer) in [
            (short, short, short),
            (russian, russian, russian),
            (
                &format!("{russian} перед встречей 📖"),
                russian,
                "перед встречей 📖",
            ),
            (&format!("{emoji} by the gate"), emoji, "by the gate"),
            (&format!("{ascii} near the gate"), ascii, "near the gate"),
            (
                &format!("{long_question} Yes."),
                long_question.as_str(),
                "Yes.",
            ),
            (
                "Когда встреча? В субботу 🌱",
                "Когда встреча?",
                "В субботу 🌱",
            ),
            (
                "Q: Where did we meet?\n  図書館 📚",
                "Where did we meet?",
                "図書館 📚",
            ),
            ("", "", ""),
        ] {
            let record = make_record("note", text);
            let report = consolidation_pass(&[record], &ConsolidationOptions::default());
            let [claim] = report.claims.as_slice() else {
                panic!("expected a single claim");
            };
            assert_eq!(claim.question, question);
            assert_eq!(claim.answer, answer);
            assert_eq!(claim.content, format!("Q: {question}\nA: {answer}"));
        }
    }

    #[test]
    fn footprint_after_is_less_or_equal_before() {
        let records = vec![
            make_record("a", "the team chose Rust for the systems crate"),
            make_record("b", "the team chose Rust for the systems crate"),
            make_record("c", "the team chose Rust for the systems crate"),
        ];
        let report = consolidation_pass(&records, &ConsolidationOptions::default());
        assert!(report.footprint_tokens_after <= report.footprint_tokens_before);
    }

    #[test]
    fn governance_fields_inherit_scope_from_source() {
        let mut record = make_record("a", "chose Rust");
        record.scope = Some(MemoryScope::Session);
        let report = consolidation_pass(&[record], &ConsolidationOptions::default());
        assert_eq!(
            report.claims[0].governance.scope,
            Some(MemoryScope::Session)
        );
    }

    #[test]
    fn empty_input_returns_empty_report() {
        let report = consolidation_pass(&[], &ConsolidationOptions::default());
        assert_eq!(report.input_records, 0);
        assert_eq!(report.output_claims, 0);
        assert_eq!(report.claims.len(), 0);
    }
}
