// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, BTreeSet};

use aquifer::{Session, SessionKey};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::{
    BundleError, QualifyRecord, ReasonCode, Resolution, SnapshotEntry, WorkingContextBundle,
};

const SESSION_POLICY_VERSION: u8 = 1;

/// Inputs to the deterministic working-state gate. The host resolves the scope and operation
/// identity before assessing a proposal. No limit is imposed when `max_tokens` is absent.
pub struct SessionAdmission<'a> {
    pub operation_ref: &'a str,
    pub actor: &'a str,
    pub branch: &'a str,
    pub expected_revision: Option<&'a str>,
    pub max_tokens: Option<usize>,
    pub required_entries: &'a BTreeSet<String>,
    pub decided_at: DateTime<Utc>,
}

/// An actual policy verdict. An admitted snapshot still needs to commit at the expected head
/// before the application exposes it to other readers.
#[derive(Debug)]
#[allow(clippy::large_enum_variant)]
pub enum SessionAssessment {
    Admitted(Session),
    Rejected(Box<SessionQualifyReceipt>),
}

/// An OCF qualify entry with the operation and policy metadata needed for replay and audit.
#[derive(Debug, Serialize, Deserialize)]
pub struct SessionQualifyReceipt {
    #[serde(flatten)]
    pub outcome: QualifyRecord,
    pub operation_ref: String,
    pub actor: String,
    pub branch: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected_revision: Option<String>,
    pub policy_version: u8,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub entry_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<usize>,
}

impl SessionAdmission<'_> {
    fn receipt(
        &self,
        reason: ReasonCode,
        position: Option<usize>,
        entry: Option<&SnapshotEntry>,
    ) -> SessionQualifyReceipt {
        let admitted = reason == ReasonCode::Qualified;
        let accepted = entry.filter(|_| admitted);
        let operation_ref = self.operation_ref.to_owned();
        let unit_ref = accepted
            .map(|entry| entry.unit_ref.as_ref().unwrap_or(&entry.id).clone())
            .unwrap_or_else(|| match position {
                Some(index) => format!("{operation_ref}:{index}"),
                None => operation_ref.clone(),
            });
        SessionQualifyReceipt {
            outcome: QualifyRecord {
                ts: self.decided_at,
                unit_ref,
                admitted,
                slot: accepted.map(|entry| entry.slot.clone()),
                score: accepted.map_or(0.0, |entry| entry.score),
                reason: Some(reason.as_str().to_owned()),
                audit: None,
                reason_code: reason,
            },
            operation_ref,
            actor: self.actor.to_owned(),
            branch: self.branch.to_owned(),
            expected_revision: self.expected_revision.map(str::to_owned),
            policy_version: SESSION_POLICY_VERSION,
            entry_id: accepted.map(|entry| entry.id.clone()),
            max_tokens: self.max_tokens,
        }
    }

    fn reject(&self, reason: ReasonCode) -> Result<SessionAssessment, BundleError> {
        Ok(SessionAssessment::Rejected(Box::new(
            self.receipt(reason, None, None),
        )))
    }

    /// Record a proposal that lost its expected revision before publication.
    pub fn stale_revision(&self) -> SessionQualifyReceipt {
        self.receipt(ReasonCode::StaleVersion, None, None)
    }

    /// Record a proposal that cannot advance a closed or archived session.
    pub fn session_closed(&self) -> SessionQualifyReceipt {
        self.receipt(ReasonCode::Other("session_closed".to_owned()), None, None)
    }

    /// Qualify a single lightweight entry before writing it to a session working set.
    pub fn assess_working_entry(&self, entry: &SnapshotEntry) -> SessionQualifyReceipt {
        let reason = entry_rejection(entry).unwrap_or_else(|| {
            if self.max_tokens.is_some_and(|budget| entry.tokens > budget) {
                ReasonCode::BudgetSaturated
            } else {
                ReasonCode::Qualified
            }
        });
        self.receipt(reason, None, Some(entry))
    }
}

/// Check a working snapshot without consulting search, clocks or a model. Missing an explicit
/// budget retains the legacy snapshot size. Required entries take priority under an explicit
/// budget, while the stored snapshot preserves the order and bytes of the admitted entries.
pub fn assess_session(
    mut bundle: WorkingContextBundle,
    key: &SessionKey,
    handed_off_from: Option<String>,
    admission: &SessionAdmission<'_>,
) -> Result<SessionAssessment, BundleError> {
    let total = bundle
        .snapshot
        .entries
        .iter()
        .try_fold(0usize, |total, entry| total.checked_add(entry.tokens));
    if total != Some(bundle.snapshot.token_count) {
        return admission.reject(ReasonCode::Other("invalid_token_accounting".to_owned()));
    }
    if bundle.validate().is_err() || !bundle.schema_issues().is_empty() {
        return admission.reject(ReasonCode::Other("invalid_session_schema".to_owned()));
    }

    if let Some(namespace) = &bundle.manifest.default_namespace
        && namespace.contains('/')
        && bundle.snapshot.entries.iter().any(|entry| {
            !entry
                .provenance
                .visible_in(Some(namespace), namespace, &key.user_id)
        })
    {
        return admission.reject(ReasonCode::Other("session_boundary_mismatch".into()));
    }
    let mut entries_by_slot = BTreeMap::new();
    let mut required_ids = BTreeSet::new();
    let mut required_tokens = 0;
    let mut duplicates = Vec::with_capacity(bundle.snapshot.entries.len());
    for entry in &bundle.snapshot.entries {
        if let Some(reason) = entry_rejection(entry) {
            return admission.reject(reason);
        }
        // Checkpoint recall can select one memory as both an invariant and a session fact.
        // Each declared slot is part of the addressed snapshot entry.
        let address = (entry.id.as_str(), entry.slot.as_str());
        let duplicate = match entries_by_slot.get(&address) {
            None => {
                entries_by_slot.insert(address, entry);
                if admission.required_entries.contains(&entry.id) {
                    required_ids.insert(entry.id.as_str());
                    required_tokens += entry.tokens;
                }
                false
            }
            Some(earlier) if same_entry(earlier, entry) => true,
            Some(_) => {
                return admission.reject(ReasonCode::Other("conflicting_session_entry".to_owned()));
            }
        };
        duplicates.push(duplicate);
    }
    if required_ids.len() != admission.required_entries.len() {
        return admission.reject(ReasonCode::Other("missing_required_entry".to_owned()));
    }
    if let Some(budget) = admission.max_tokens
        && required_tokens > budget
    {
        let mandatory: usize = bundle
            .snapshot
            .entries
            .iter()
            .zip(&duplicates)
            .filter(|(entry, duplicate)| {
                !**duplicate
                    && entry.unit_ref.is_none()
                    && admission.required_entries.contains(&entry.id)
            })
            .map(|(entry, _)| entry.tokens)
            .sum();
        let Some(mut remaining) = budget.checked_sub(mandatory) else {
            return admission.reject(ReasonCode::BudgetSaturated);
        };
        for (entry, duplicate) in bundle.snapshot.entries.iter_mut().zip(&duplicates) {
            if !duplicate
                && entry.unit_ref.is_some()
                && admission.required_entries.contains(&entry.id)
            {
                fit_entry(entry, remaining);
                remaining -= entry.tokens;
            }
        }
        required_tokens = budget - remaining;
    }
    let mut remaining = admission.max_tokens.map(|budget| budget - required_tokens);
    let mut receipts = std::mem::take(&mut bundle.qualify);
    let mut kept = Vec::with_capacity(bundle.snapshot.entries.len());
    for (index, (mut entry, duplicate)) in bundle
        .snapshot
        .entries
        .into_iter()
        .zip(duplicates)
        .enumerate()
    {
        let outcome = if duplicate {
            ReasonCode::Redundant
        } else if admission.required_entries.contains(&entry.id) {
            ReasonCode::Qualified
        } else if let Some(remaining) = remaining.as_mut() {
            fit_entry(&mut entry, *remaining);
            if let Some(next) = remaining.checked_sub(entry.tokens) {
                *remaining = next;
                ReasonCode::Qualified
            } else {
                ReasonCode::BudgetSaturated
            }
        } else {
            ReasonCode::Qualified
        };
        let receipt = admission.receipt(outcome, Some(index), Some(&entry));
        if receipt.outcome.admitted {
            kept.push(entry);
        }
        receipts.push(serde_json::to_value(receipt)?);
    }
    bundle.snapshot.token_count = kept.iter().map(|entry| entry.tokens).sum();
    bundle.snapshot.entries = kept;
    bundle.snapshot.budget_tokens = admission.max_tokens.unwrap_or(
        bundle
            .snapshot
            .budget_tokens
            .max(bundle.snapshot.token_count),
    );
    let session = bundle.to_ocf_session_with_receipts(
        key,
        handed_off_from,
        receipts,
        admission.decided_at,
    )?;
    Ok(SessionAssessment::Admitted(session))
}

fn fit_entry(entry: &mut SnapshotEntry, budget: usize) {
    if entry.tokens <= budget || entry.unit_ref.is_none() {
        return;
    }
    if entry.resolution == Resolution::Full && budget > 0 {
        let mut chars = budget.saturating_mul(4);
        while chars > 0 {
            let compressed: String = entry.content.chars().take(chars).collect();
            let tokens = crate::count_tokens(&compressed);
            if tokens <= budget && !compressed.trim().is_empty() {
                entry.content = compressed;
                entry.tokens = tokens;
                entry.resolution = Resolution::Compressed;
                return;
            }
            chars /= 2;
        }
    }
    entry.content.clear();
    entry.tokens = 0;
    entry.resolution = Resolution::Pointer;
}

fn entry_rejection(entry: &SnapshotEntry) -> Option<ReasonCode> {
    if entry.id.trim().is_empty() || !entry.score.is_finite() {
        return Some(ReasonCode::Other("invalid_session_entry".to_owned()));
    }
    if entry.resolution != Resolution::Pointer && entry.content.trim().is_empty() {
        return Some(ReasonCode::Other("empty_session_entry".to_owned()));
    }
    None
}

fn same_entry(left: &SnapshotEntry, right: &SnapshotEntry) -> bool {
    left.content == right.content
        && left.tokens == right.tokens
        && left.provenance == right.provenance
        && left.resolution == right.resolution
        && left.unit_ref == right.unit_ref
}

/// Apply the same OCF qualification on the backwards-compatible checkpoint API. It has no
/// caller-supplied operation identity or explicit policy limit. Legacy checkpoints remain readable.
pub fn qualify_legacy_checkpoint(
    bundle: WorkingContextBundle,
    key: &SessionKey,
    actor: &str,
) -> Result<Session, BundleError> {
    let decided_at = Utc::now();
    let operation = new_session_operation_id(decided_at);
    let policy = SessionAdmission {
        operation_ref: &operation,
        actor,
        branch: "main",
        expected_revision: None,
        max_tokens: None,
        required_entries: &BTreeSet::new(),
        decided_at,
    };
    match assess_session(bundle, key, Some(actor.to_owned()), &policy)? {
        SessionAssessment::Admitted(session) => Ok(session),
        SessionAssessment::Rejected(receipt) => Err(BundleError::Format(format!(
            "session checkpoint rejected: {}",
            receipt.outcome.reason_code.as_str()
        ))),
    }
}

/// Give a write without a caller request ID its own opaque operation ID for audit.
pub fn new_session_operation_id(decided_at: DateTime<Utc>) -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    format!(
        "legacy-{}-{}-{}",
        std::process::id(),
        decided_at.to_rfc3339(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::WorkingContextSnapshot;

    fn entry(id: &str, content: &str, tokens: usize) -> SnapshotEntry {
        SnapshotEntry {
            id: id.into(),
            provenance: Default::default(),
            slot: "task-state".into(),
            content: content.into(),
            tokens,
            score: 1.0,
            resolution: Resolution::Full,
            unit_ref: None,
            committed_at: DateTime::UNIX_EPOCH,
            last_access: None,
            access_count: 0,
        }
    }

    fn bundle(entries: Vec<SnapshotEntry>) -> WorkingContextBundle {
        let token_count = entries.iter().map(|entry| entry.tokens).sum();
        let mut bundle = WorkingContextBundle::new(
            WorkingContextSnapshot {
                schema: vec!["task-state".into()],
                budget_tokens: 4096,
                token_count,
                entries,
            },
            Vec::new(),
        );
        bundle.manifest.created_at = DateTime::UNIX_EPOCH;
        bundle
    }

    fn admission(required_entries: &BTreeSet<String>) -> SessionAdmission<'_> {
        SessionAdmission {
            operation_ref: "fixture-operation-1",
            actor: "fixture-owner",
            branch: "main",
            expected_revision: Some("fixture-previous-head"),
            max_tokens: None,
            required_entries,
            decided_at: DateTime::UNIX_EPOCH,
        }
    }

    #[test]
    fn explicit_limit_prioritizes_required_entries_and_retains_verbatim_packet() {
        let required = BTreeSet::from(["anchor-next".to_owned()]);
        let mut policy = admission(&required);
        policy.max_tokens = Some(8);
        let text = "Сверить café.\r\nСохранить   три пробела.";
        let proposed = bundle(vec![
            entry("distractor", "unadmitted payload", 6),
            entry("anchor-next", text, 7),
        ]);
        let result =
            assess_session(proposed, &SessionKey::default_session(), None, &policy).unwrap();
        let SessionAssessment::Admitted(session) = result else {
            panic!("expected admission");
        };
        assert_eq!(session.updated_at, DateTime::UNIX_EPOCH);
        assert_eq!(session.snapshot["entries"].as_array().unwrap().len(), 1);
        assert_eq!(session.snapshot["entries"][0]["content"], text);
        assert_eq!(session.snapshot["token_count"], 7);
        assert_eq!(session.qualify[0]["reason_code"], "budget_saturated");
        assert_eq!(session.qualify[0]["admitted"], false);
        assert!(session.qualify[0].get("entry_id").is_none());
        assert!(
            !session.qualify[0]
                .to_string()
                .contains("unadmitted payload")
        );
        assert_eq!(session.qualify[1]["reason_code"], "qualified");
        assert_eq!(session.qualify[1]["entry_id"], "anchor-next");
        assert_eq!(session.qualify[1]["operation_ref"], "fixture-operation-1");
        assert_eq!(session.qualify[1]["admitted"], true);
        let packet = WorkingContextBundle::resume_packet_from_session(&session).unwrap();
        assert_eq!(packet["snapshot"]["entries"][0]["content"], text);
    }

    #[test]
    fn default_policy_expands_legacy_display_budget_and_deduplicates_an_identity() {
        let ids = BTreeSet::new();
        let policy = admission(&ids);
        let long = entry("long", "preserve the existing working text", 5000);
        let proposed = bundle(vec![long.clone(), long]);
        let result =
            assess_session(proposed, &SessionKey::default_session(), None, &policy).unwrap();
        let SessionAssessment::Admitted(session) = result else {
            panic!("expected admission");
        };
        assert_eq!(session.snapshot["budget_tokens"], 5000);
        assert_eq!(session.snapshot["token_count"], 5000);
        assert_eq!(session.snapshot["entries"].as_array().unwrap().len(), 1);
        assert_eq!(session.qualify[1]["reason_code"], "redundant");
        assert_eq!(session.qualify[1]["admitted"], false);
    }

    #[test]
    fn rejected_proposal_has_an_audited_reason_and_no_snapshot_or_text() {
        let required = BTreeSet::from(["anchor-next".to_owned()]);
        let mut policy = admission(&required);
        policy.max_tokens = Some(2);
        let body = "sensitive synthetic candidate text";
        let proposed = bundle(vec![entry("anchor-next", body, 6)]);
        let result =
            assess_session(proposed, &SessionKey::default_session(), None, &policy).unwrap();
        let SessionAssessment::Rejected(receipt) = result else {
            panic!("expected budget rejection");
        };
        assert!(!receipt.outcome.admitted);
        assert_eq!(receipt.outcome.reason_code, ReasonCode::BudgetSaturated);
        assert!(!serde_json::to_string(&receipt).unwrap().contains(body));
        assert_eq!(
            receipt.expected_revision.as_deref(),
            Some("fixture-previous-head")
        );
    }

    #[test]
    fn one_source_can_fill_two_declared_roles_and_both_count_toward_budget() {
        let required = BTreeSet::from(["shared-entry".to_owned()]);
        let mut policy = admission(&required);
        let fact = entry("shared-entry", "preserve this synthetic evidence", 5);
        let constraint = SnapshotEntry {
            slot: "constraint".into(),
            ..fact.clone()
        };
        let mut proposed = bundle(vec![constraint, fact]);
        proposed.snapshot.schema.push("constraint".into());
        let key = SessionKey::default_session();
        policy.max_tokens = Some(10);
        let SessionAssessment::Admitted(session) =
            assess_session(proposed.clone(), &key, None, &policy).unwrap()
        else {
            panic!("expected both roles to survive admission");
        };
        assert_eq!(session.snapshot["entries"][0]["slot"], "constraint");
        assert_eq!(session.snapshot["entries"][1]["slot"], "task-state");
        assert_eq!(session.snapshot["token_count"], 10);

        policy.max_tokens = Some(9);
        let SessionAssessment::Rejected(receipt) =
            assess_session(proposed, &key, None, &policy).unwrap()
        else {
            panic!("the budget must account for both accepted roles");
        };
        assert_eq!(receipt.outcome.reason_code, ReasonCode::BudgetSaturated);
    }

    #[test]
    fn required_citable_entries_degrade_deterministically_under_budget() {
        let required = BTreeSet::from(["first".to_owned(), "second".to_owned()]);
        let mut policy = admission(&required);
        policy.max_tokens = Some(2);
        let mut first = entry(
            "first",
            "A large source with preserved evidence and supporting details",
            12,
        );
        first.unit_ref = Some("unit:first".into());
        let mut second = first.clone();
        second.id = "second".into();
        second.unit_ref = Some("unit:second".into());
        let SessionAssessment::Admitted(session) = assess_session(
            bundle(vec![first, second]),
            &SessionKey::default_session(),
            None,
            &policy,
        )
        .unwrap() else {
            panic!("entries can be recovered by their source refs")
        };
        assert_eq!(session.snapshot["entries"][0]["resolution"], "compressed");
        assert_eq!(session.snapshot["entries"][1]["resolution"], "pointer");
        assert_eq!(session.snapshot["entries"][1]["unit_ref"], "unit:second");
        assert!(session.snapshot["token_count"].as_u64().unwrap() <= 2);
    }

    #[test]
    fn matching_intents_produce_identical_sessions_given_a_frozen_clock() {
        let ids = BTreeSet::new();
        let policy = admission(&ids);
        let proposed = bundle(vec![entry("stable", "same synthetic context", 5)]);
        let key = SessionKey::default_session();
        let first =
            assess_session(proposed.clone(), &key, Some("producer".into()), &policy).unwrap();
        let second = assess_session(proposed, &key, Some("producer".into()), &policy).unwrap();
        let (SessionAssessment::Admitted(first), SessionAssessment::Admitted(second)) =
            (first, second)
        else {
            panic!("expected both identical input proposals to pass the same gate");
        };
        assert_eq!(first, second);
    }

    #[test]
    fn conflicting_identity_and_unknown_slot_get_distinct_content_free_reasons() {
        let ids = BTreeSet::new();
        let policy = admission(&ids);
        let key = SessionKey::default_session();
        let private_body = "private synthetic content kept outside audit";
        let bad_slot = SnapshotEntry {
            slot: "undefined-slot".into(),
            ..entry("proposal", private_body, 2)
        };
        for (proposed, reason) in [
            (bundle(vec![bad_slot]), "invalid_session_schema"),
            (
                bundle(vec![
                    entry("same", "older value", 2),
                    entry("same", private_body, 2),
                ]),
                "conflicting_session_entry",
            ),
        ] {
            let result = assess_session(proposed, &key, None, &policy).unwrap();
            let SessionAssessment::Rejected(receipt) = result else {
                panic!("expected rejection");
            };
            assert_eq!(receipt.outcome.reason_code.as_str(), reason);
            let json = serde_json::to_string(&receipt).unwrap();
            assert!(!json.contains(private_body));
            assert!(!json.contains("undefined-slot"));
        }
    }
}
