// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeSet;

use aquifer::{MemoryRecord, MemoryState, RecordKind, StoreMemory};
use serde::{Deserialize, Serialize};

use crate::{ReasonCode, ccs::jaccard};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "UPPERCASE")]
pub enum MemoryTransition {
    Add,
    Supersede { target_id: String },
    Retire { target_id: String },
    Noop { existing_id: Option<String> },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransitionConfig {
    pub noop_threshold: f32,
    pub supersede_threshold: f32,
    pub require_evidence_for_record: bool,
}

impl Default for TransitionConfig {
    fn default() -> Self {
        Self {
            noop_threshold: 0.85,
            supersede_threshold: 0.55,
            require_evidence_for_record: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransitionDecision {
    pub transition: MemoryTransition,
    pub reason_code: ReasonCode,
    pub reason: String,
    pub similarity: f32,
}

/// Recommend a transition without mutating storage. The caller supplies existing records
/// in scope and is responsible for resolving an explicit target before applying a decision.
/// Equal similarity scores prefer the lexicographically smallest record ID.
pub fn evaluate_transition(
    candidate: &StoreMemory,
    existing: &[&MemoryRecord],
    config: &TransitionConfig,
) -> TransitionDecision {
    use MemoryTransition::{Add, Noop, Retire, Supersede};

    if config.require_evidence_for_record
        && let Err(error) = candidate.validate_record_semantics()
    {
        return TransitionDecision {
            transition: Noop { existing_id: None },
            reason_code: ReasonCode::GateRejected,
            reason: error.to_string(),
            similarity: 0.0,
        };
    }

    let (transition, reason_code, reason, similarity) = if let Some(target_id) =
        candidate.supersedes_id.clone()
    {
        if candidate
            .metadata
            .get("retire")
            .is_some_and(|v| v == "true")
            || candidate.content.trim().is_empty()
        {
            (
                Retire { target_id },
                ReasonCode::Qualified,
                "explicit retirement",
                0.0,
            )
        } else {
            (
                Supersede { target_id },
                ReasonCode::Qualified,
                "explicit replacement",
                0.0,
            )
        }
    } else {
        let candidate_tokens = tokens(&candidate.content);
        let best = existing
            .iter()
            .filter(|record| record.state == MemoryState::Active)
            .map(|&record| (record, jaccard(&candidate_tokens, &tokens(&record.content))))
            .max_by(|(left, a), (right, b)| a.total_cmp(b).then_with(|| right.id.cmp(&left.id)));
        match best {
            Some((record, similarity)) if similarity >= config.noop_threshold => (
                Noop {
                    existing_id: Some(record.id.to_string()),
                },
                ReasonCode::Redundant,
                "similar active record already exists",
                similarity,
            ),
            Some((record, similarity))
                if similarity >= config.supersede_threshold
                    && (candidate.record_kind == Some(RecordKind::State)
                        || candidate.content.trim().chars().count()
                            > record.content.trim().chars().count() + 20) =>
            {
                (
                    Supersede {
                        target_id: record.id.to_string(),
                    },
                    ReasonCode::Qualified,
                    "updated content matches an active record",
                    similarity,
                )
            }
            _ => (
                Add,
                ReasonCode::Qualified,
                "no active record to replace",
                best.map_or(0.0, |(_, score)| score),
            ),
        }
    };
    TransitionDecision {
        transition,
        reason_code,
        reason: reason.into(),
        similarity,
    }
}

fn tokens(content: &str) -> BTreeSet<String> {
    content
        .split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_lowercase)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use aquifer::{MemoryId, MemoryTier};

    fn record(id: &str, content: &str) -> MemoryRecord {
        MemoryRecord::new(
            MemoryId::new(id),
            id,
            content,
            vec![],
            Default::default(),
            MemoryTier::L1Atom,
        )
    }

    #[test]
    fn only_active_records_can_trigger_a_similarity_transition() {
        let mut archived = record("archived", "new detail");
        archived.state = MemoryState::Archived;
        let mut retracted = record("retracted", "new detail");
        retracted.state = MemoryState::Retracted;
        let other = record("other", "old memory");
        let decision = evaluate_transition(
            &StoreMemory::atom("new detail"),
            &[&archived, &retracted, &other],
            &TransitionConfig::default(),
        );
        assert_eq!(decision.transition, MemoryTransition::Add);
        assert_eq!(decision.reason_code, ReasonCode::Qualified);
        assert_eq!(
            serde_json::to_value(decision.transition).unwrap(),
            serde_json::json!({"action": "ADD"})
        );
    }

    #[test]
    fn explicit_target_takes_precedence_and_can_be_retired() {
        let mut candidate = StoreMemory::atom("matched text").with_supersedes_id("target");
        let existing = record("match", "matched text");
        let config = TransitionConfig::default();
        assert_eq!(
            evaluate_transition(&candidate, &[&existing], &config).transition,
            MemoryTransition::Supersede {
                target_id: "target".into()
            }
        );
        for (content, retire) in [("matched text", "true"), ("  \n", "false")] {
            candidate.content = content.into();
            candidate.metadata.insert("retire".into(), retire.into());
            assert_eq!(
                evaluate_transition(&candidate, &[], &config).transition,
                MemoryTransition::Retire {
                    target_id: "target".into()
                }
            );
        }
    }

    #[test]
    fn duplicate_wins_over_supersession_and_ties_are_stable() {
        let candidate = StoreMemory::atom("À new new status!").with_record_kind(RecordKind::State);
        let a = record("a", "à NEW status");
        let b = record("b", "status à new");
        let config = TransitionConfig::default();
        for existing in [[&a, &b], [&b, &a]] {
            let decision = evaluate_transition(&candidate, &existing, &config);
            assert_eq!(
                decision.transition,
                MemoryTransition::Noop {
                    existing_id: Some("a".into())
                }
            );
            assert_eq!(decision.reason_code, ReasonCode::Redundant);
            assert_eq!(decision.similarity, 1.0);
        }
    }

    #[test]
    fn intermediate_overlap_requires_state_or_substantial_growth() {
        let existing = record("old", "alpha beta gamma delta");
        let config = TransitionConfig::default();
        for (candidate, supersede) in [
            (
                StoreMemory::atom("alpha beta gamma delta epsilon")
                    .with_record_kind(RecordKind::History),
                false,
            ),
            (
                StoreMemory::atom("alpha beta gamma delta epsilon")
                    .with_record_kind(RecordKind::State),
                true,
            ),
            (
                StoreMemory::atom("alpha beta gamma delta additionalinformation"),
                true,
            ),
        ] {
            let decision = evaluate_transition(&candidate, &[&existing], &config);
            let expected = if supersede {
                MemoryTransition::Supersede {
                    target_id: "old".into(),
                }
            } else {
                MemoryTransition::Add
            };
            assert_eq!(decision.transition, expected);
            assert_eq!(decision.reason_code, ReasonCode::Qualified);
            assert_eq!(decision.similarity, 0.8);
        }
    }

    #[test]
    fn record_evidence_gate_runs_before_explicit_target_and_can_be_disabled() {
        let mut candidate = StoreMemory::atom("claim")
            .with_record_kind(RecordKind::Record)
            .with_supersedes_id("old");
        let config = TransitionConfig::default();
        for evidence_ref in [None, Some(" \t".into())] {
            candidate.evidence_ref = evidence_ref;
            let decision = evaluate_transition(&candidate, &[], &config);
            assert_eq!(
                decision.transition,
                MemoryTransition::Noop { existing_id: None }
            );
            assert_eq!(decision.reason_code, ReasonCode::GateRejected);
        }
        let relaxed = TransitionConfig {
            require_evidence_for_record: false,
            ..config
        };
        assert_eq!(
            evaluate_transition(&candidate, &[], &relaxed).reason_code,
            ReasonCode::Qualified
        );
        assert_eq!(
            evaluate_transition(&candidate.with_evidence_ref("ledger#7"), &[], &config).reason_code,
            ReasonCode::Qualified
        );
    }
}
