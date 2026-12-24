// SPDX-License-Identifier: Apache-2.0

use anyhow::{Result, bail};
use aquifer::revision::{self, PromotionEvidence, RevisionReceipt};
use aquifer::{MemoryBackend, MemoryId, SessionKey, StoreMemory};
use headgate::{ReasonCode, SessionQualifyReceipt, WorkingContextBundle};
use rmcp::schemars;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{
    PreparedCheckpoint, control_key, journal, parse_revision, prepared_generation,
    verify_checkpoint,
};

/// Explicitly promote one fact supported by an admitted checkpoint entry.
#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct SessionPromotionRequest {
    #[serde(default)]
    pub collection: Option<String>,
    pub user_id: Option<String>,
    pub session_id: Option<String>,
    pub task_id: Option<String>,
    pub branch: String,
    pub expected_checkpoint_revision: String,
    pub entry_id: String,
    pub slot: String,
    pub node_id: String,
    pub content: String,
    pub request_id: String,
    /// Omit for a new durable node. A replacement needs the exact current destination generation.
    pub expected_generation_id: Option<String>,
    pub reason: Option<String>,
}

/// The durable write receipt for the selected checkpoint evidence.
#[derive(Debug, Serialize, schemars::JsonSchema)]
pub struct SessionPromotionOutcome {
    pub request_id: String,
    pub node_id: String,
    pub generation_id: String,
    pub predecessor_id: Option<String>,
    pub checkpoint_revision: String,
    pub qualification_receipt: String,
}

#[derive(Debug)]
struct InvalidPromotion(&'static str);

impl std::fmt::Display for InvalidPromotion {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.0)
    }
}

impl std::error::Error for InvalidPromotion {}

pub(crate) fn promotion_rpc_error(error: anyhow::Error) -> rmcp::ErrorData {
    match error.downcast::<aquifer::MemoryError>() {
        Ok(error) => crate::revision_error(error),
        Err(error) if error.is::<InvalidPromotion>() => {
            rmcp::ErrorData::invalid_params(error.to_string(), None)
        }
        Err(error) => rmcp::ErrorData::internal_error(error.to_string(), None),
    }
}

fn evidence_id(domain: &str, value: &impl Serialize) -> Result<String> {
    let preimage = serde_json::to_vec(&(domain, value))?;
    Ok(format!("{:x}", Sha256::digest(preimage)))
}

fn outcome(receipt: RevisionReceipt, evidence: &PromotionEvidence) -> SessionPromotionOutcome {
    SessionPromotionOutcome {
        request_id: receipt.request_id,
        node_id: receipt.node.node_id,
        generation_id: receipt.generation_id.to_string(),
        predecessor_id: receipt.predecessor_id.map(|id| id.to_string()),
        checkpoint_revision: evidence.checkpoint_revision.clone(),
        qualification_receipt: evidence.qualification_receipt.clone(),
    }
}

/// Validate accepted session evidence and commit through the same revision authority as a
/// direct durable write. A completed retry uses immutable historical evidence before checking
/// whether the selected checkpoint is still the latest for new work.
pub async fn promote_session_entry(
    backend: &dyn MemoryBackend,
    project: &str,
    request: &SessionPromotionRequest,
) -> Result<SessionPromotionOutcome> {
    if [
        &request.request_id,
        &request.branch,
        &request.entry_id,
        &request.slot,
        &request.node_id,
        &request.content,
    ]
    .into_iter()
    .any(|field| field.trim().is_empty())
    {
        return Err(InvalidPromotion(
            "promotion requires a request ID, branch, entry, slot, durable node and curated text",
        )
        .into());
    }
    let session_key = SessionKey::new(
        request.user_id.clone(),
        request.session_id.clone(),
        request.task_id.clone(),
    );
    let key = control_key(project, &session_key, &request.branch);
    let journal = journal(backend)?;
    let expected = parse_revision(&request.expected_checkpoint_revision)
        .map_err(|_| InvalidPromotion("invalid source checkpoint revision"))?;
    let source = journal
        .accepted_generation(&key, &expected)
        .await?
        .ok_or(InvalidPromotion(
            "no admitted checkpoint at the selected revision",
        ))?;
    let PreparedCheckpoint::Admitted(checkpoint) =
        prepared_generation(&journal, &key, &source).await?
    else {
        return Err(InvalidPromotion(
            "promotion source revision does not contain an admitted checkpoint",
        )
        .into());
    };
    let checkpoint = verify_checkpoint(&key, source.request.recorded_at, checkpoint)?;
    let bundle = WorkingContextBundle::from_ocf_session(&checkpoint.session)?;
    let entry = bundle
        .snapshot
        .entries
        .iter()
        .find(|entry| {
            entry.id == request.entry_id
                && entry.slot == request.slot
                && !entry.content.trim().is_empty()
        })
        .ok_or(InvalidPromotion(
            "the selected checkpoint entry contains no admitted text",
        ))?;
    let unit_ref = entry.unit_ref.as_ref().unwrap_or(&entry.id);
    let receipt_value = checkpoint
        .session
        .qualify
        .iter()
        .find(|value| {
            value.get("entry_id").and_then(serde_json::Value::as_str) == Some(entry.id.as_str())
                && value.get("slot").and_then(serde_json::Value::as_str)
                    == Some(entry.slot.as_str())
                && value.get("unit_ref").and_then(serde_json::Value::as_str)
                    == Some(unit_ref.as_str())
                && value.get("admitted").and_then(serde_json::Value::as_bool) == Some(true)
        })
        .ok_or(InvalidPromotion(
            "no accepted qualification receipt for the selected checkpoint entry",
        ))?;
    let qualification: SessionQualifyReceipt = serde_json::from_value(receipt_value.clone())?;
    if qualification.branch != request.branch
        || qualification.outcome.reason_code != ReasonCode::Qualified
    {
        bail!("the qualification receipt does not match the admitted branch and entry");
    }
    let evidence = PromotionEvidence {
        checkpoint_id: evidence_id("artesian-session-checkpoint-key-v1", &key)?,
        checkpoint_revision: expected.as_str().to_owned(),
        qualification_receipt: evidence_id(
            "artesian-ocf-qualification-v1",
            &(&key, &expected, receipt_value),
        )?,
    };
    let mut body = StoreMemory::atom(&request.content);
    if entry.unit_ref.is_some() {
        body.relations.push(aquifer::Relation::new(
            &request.node_id,
            "derived_from",
            &entry.id,
            &request.node_id,
        ));
    }
    body.node_id = Some(request.node_id.clone());
    body.project = Some(project.to_owned());
    body.user_id = request.user_id.clone();
    body.source = Some("session-promotion".to_owned());
    if let Some(reason) = &request.reason {
        body.metadata
            .insert("promotion_reason".to_owned(), reason.clone());
    }
    let expected_generation = request.expected_generation_id.as_ref().map(MemoryId::new);
    if let Some(receipt) = revision::replay_promotion(
        backend,
        &body,
        &request.request_id,
        expected_generation.as_ref(),
        &evidence,
    )
    .await?
    {
        return Ok(outcome(receipt, &evidence));
    }
    let current = journal.head(&key).await?.ok_or(InvalidPromotion(
        "no admitted checkpoint on the selected branch",
    ))?;
    if current.id != expected {
        // A lifecycle change can preserve the same checkpoint while advancing the branch head.
        let current_checkpoint = match prepared_generation(&journal, &key, &current).await? {
            PreparedCheckpoint::Admitted(_) => current.id,
            PreparedCheckpoint::Transition(change) => change.checkpoint,
            PreparedCheckpoint::Rejected(_) => {
                bail!("the accepted branch head contains no checkpoint")
            }
        };
        if current_checkpoint != expected {
            return Err(InvalidPromotion("the source checkpoint is stale; select the latest admitted checkpoint for a new promotion").into());
        }
    }
    let receipt = revision::promote(
        backend,
        body,
        &request.request_id,
        expected_generation,
        evidence.clone(),
    )
    .await?;
    Ok(outcome(receipt, &evidence))
}
