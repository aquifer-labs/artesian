// SPDX-License-Identifier: Apache-2.0

mod promotion;
mod retention;

pub(crate) use promotion::promotion_rpc_error;
pub use promotion::{SessionPromotionOutcome, SessionPromotionRequest, promote_session_entry};

pub use retention::{
    SessionLifecycleAction, SessionLifecycleOutcome, SessionLifecycleRequest, SessionPhase,
    change_session_phase,
};

use std::collections::BTreeSet;

use anyhow::{Context, Result, bail};
use aquifer::control::{
    ControlGeneration, ControlJournal, ControlKey, ControlKind, ControlOutcome, ControlOwner,
    ControlRequest, GenerationId,
};
use aquifer::revision::{RevisionIntent, RevisionReceipt, SESSION_QUALIFICATION_METADATA_KEY};
use aquifer::{
    MemoryBackend, MemoryError, MemoryQuery, MemoryResult, MemoryScope, Session, SessionAnchor,
    SessionKey,
};
use chrono::Utc;
use headgate::{
    SessionAdmission, SessionAssessment, SessionQualifyReceipt, WorkingContextBundle,
    assess_session,
};
use rmcp::schemars;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    INVARIANT_TAG, SESSION_RECORD_TAG, SHARED_PROJECT, SessionCheckpointRequest,
    SessionSummaryPayload, build_session_bundle, prepare_checkpoint_anchor,
};

/// The explicit operation and expected predecessor for a governed checkpoint.
#[derive(Debug, Deserialize, Serialize, schemars::JsonSchema)]
pub struct WorkingSessionWrite {
    pub request_id: String,
    pub branch: String,
    /// Leave absent when creating a branch. Use the returned revision to advance it.
    pub expected_revision: Option<String>,
    /// An explicit admission budget. Its absence keeps the existing checkpoint size behavior.
    pub max_tokens: Option<usize>,
    /// A complete lightweight proposal. Its single entry becomes the current branch packet.
    pub entry: Option<WorkingSessionEntry>,
}

/// A direct working-state fact with a caller-selected stable entry ID.
#[derive(Debug, Deserialize, Serialize, schemars::JsonSchema)]
pub struct WorkingSessionEntry {
    pub id: String,
    pub content: String,
}

/// Durable outcome of a governed checkpoint operation.
#[derive(Debug, Serialize, schemars::JsonSchema)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum WorkingCheckpointOutcome {
    Admitted {
        revision: String,
        summary: SessionSummaryPayload,
        #[schemars(with = "headgate::ResumePacket")]
        packet: serde_json::Value,
    },
    Rejected {
        current_revision: Option<String>,
        qualification: serde_json::Value,
    },
}

#[derive(Serialize, Deserialize)]
struct Checkpoint {
    anchor: SessionAnchor,
    session: Session,
}

#[derive(Serialize, Deserialize)]
enum PreparedCheckpoint {
    Admitted(Checkpoint),
    Rejected(Rejection),
    Transition(retention::Transition),
}

#[derive(Serialize, Deserialize)]
struct Rejection {
    current_revision: Option<GenerationId>,
    qualification: SessionQualifyReceipt,
}

fn control_key(project: &str, session: &SessionKey, branch: &str) -> ControlKey {
    ControlKey {
        kind: ControlKind::SessionWorkingState,
        owner: ControlOwner {
            project: Some(project.to_owned()),
            user_id: Some(session.user_id.clone()),
            agent_id: None,
            session_id: Some(session.session_id.clone()),
            task_id: Some(session.task_id.clone()),
            scope: Some(MemoryScope::Session),
        },
        logical_key: branch.to_owned(),
    }
}

fn parse_revision(revision: &str) -> Result<GenerationId> {
    if revision.len() != 64
        || !revision
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    {
        bail!("invalid checkpoint revision");
    }
    Ok(serde_json::from_value(serde_json::Value::String(
        revision.to_owned(),
    ))?)
}

fn journal(backend: &dyn MemoryBackend) -> Result<ControlJournal> {
    backend
        .control_journal()
        .context("governed session state is unavailable on this backend")
}

async fn journal_for_write(backend: &dyn MemoryBackend) -> Result<ControlJournal> {
    backend
        .control_journal_for_write()
        .await?
        .context("governed session state is unavailable on this backend")
}

fn rejected(rejection: Rejection) -> Result<WorkingCheckpointOutcome> {
    Ok(WorkingCheckpointOutcome::Rejected {
        current_revision: rejection.current_revision.map(|id| id.as_str().to_owned()),
        qualification: serde_json::to_value(rejection.qualification)?,
    })
}

async fn prepared_generation(
    journal: &ControlJournal,
    key: &ControlKey,
    generation: &ControlGeneration,
) -> Result<PreparedCheckpoint> {
    Ok(serde_json::from_str(
        &journal.read_prepared(key, &generation.request).await?,
    )?)
}

fn verify_checkpoint(
    key: &ControlKey,
    recorded_at: Option<chrono::DateTime<Utc>>,
    checkpoint: Checkpoint,
) -> Result<Checkpoint> {
    if key.owner.user_id.as_deref() != Some(&checkpoint.session.key.user_id)
        || key.owner.session_id.as_deref() != Some(&checkpoint.session.key.session_id)
        || key.owner.task_id.as_deref() != Some(&checkpoint.session.key.task_id)
        || recorded_at != Some(checkpoint.session.updated_at)
    {
        bail!("accepted checkpoint does not match the stored revision");
    }
    Ok(checkpoint)
}

async fn read_checkpoint(
    journal: &ControlJournal,
    key: &ControlKey,
    generation: &ControlGeneration,
) -> Result<Checkpoint> {
    match prepared_generation(journal, key, generation).await? {
        PreparedCheckpoint::Admitted(checkpoint) => {
            verify_checkpoint(key, generation.request.recorded_at, checkpoint)
        }
        PreparedCheckpoint::Transition(transition)
            if transition.phase != SessionPhase::Archived =>
        {
            if generation.request.recorded_at != Some(transition.checkpoint_at) {
                bail!("invalid checkpoint lifecycle timestamp");
            }
            let origin = journal
                .accepted_generation(key, &transition.checkpoint)
                .await?
                .context("session lifecycle origin is not an accepted checkpoint")?;
            let PreparedCheckpoint::Admitted(checkpoint) =
                prepared_generation(journal, key, &origin).await?
            else {
                bail!("session lifecycle origin does not contain a checkpoint");
            };
            verify_checkpoint(key, generation.request.recorded_at, checkpoint)
        }
        PreparedCheckpoint::Transition(_) => {
            bail!("archived session must be restored or read by a prior revision")
        }
        PreparedCheckpoint::Rejected(_) => {
            bail!("accepted checkpoint points to a rejected proposal")
        }
    }
}

async fn admitted(
    journal: &ControlJournal,
    key: &ControlKey,
    generation: ControlGeneration,
) -> Result<WorkingCheckpointOutcome> {
    let Checkpoint { session, .. } = read_checkpoint(journal, key, &generation).await?;
    Ok(WorkingCheckpointOutcome::Admitted {
        revision: generation.id.as_str().to_owned(),
        summary: SessionSummaryPayload::from(aquifer::SessionSummary::from(&session)),
        packet: WorkingContextBundle::resume_packet_from_session(&session)?,
    })
}

async fn remember_rejection(
    journal: &ControlJournal,
    rejection_key: &ControlKey,
    request_id: &str,
    fingerprint: &str,
    rejection: Rejection,
) -> Result<WorkingCheckpointOutcome> {
    let text = serde_json::to_string(&rejection)?;
    let prepared = journal
        .prepare_once(rejection_key, request_id, fingerprint, &text)
        .await;
    if let Some((_, stored)) = journal
        .prepared_for_request(rejection_key, request_id, fingerprint)
        .await?
    {
        return rejected(serde_json::from_str(&stored)?);
    }
    prepared?;
    bail!("governed session rejection could not be verified")
}

/// Prepare and admit a checkpoint before publishing the branch head. The accepted receipt, rather
/// than a backend acknowledgement or a saved proposal, is the visibility boundary.
pub async fn governed_checkpoint(
    backend: &dyn MemoryBackend,
    project: &str,
    request: &SessionCheckpointRequest,
    write: &WorkingSessionWrite,
) -> Result<WorkingCheckpointOutcome> {
    if write.request_id.trim().is_empty() || write.branch.trim().is_empty() {
        bail!("governed checkpoint requires a request ID and branch")
    }
    let session_key = SessionKey::new(
        request.user_id.clone(),
        request.session_id.clone(),
        request.task_id.clone(),
    );
    let key = control_key(project, &session_key, &write.branch);
    let mut rejection_key = key.clone();
    rejection_key.kind = ControlKind::SessionWorkingRejection;
    let journal = journal(backend)?;
    let request_id = write.request_id.as_str();
    // The qualified key already includes the normalized owner and branch. Use the same
    // resolved arguments for CLI and MCP, including the default recall limit.
    let intent = (
        "session-checkpoint-v1",
        &write.expected_revision,
        write.max_tokens,
        &request.agent_id,
        &request.current_task,
        &request.next_step,
        &request.plan_pointer,
        &request.last_decisions,
        &request.goal,
        &request.last_failed_check,
        request.limit.unwrap_or(8),
    );
    let serialized_intent = if request.tags_all.is_empty() && request.tags_any.is_empty() {
        match &write.entry {
            None => serde_json::to_vec(&intent)?,
            Some(entry) => serde_json::to_vec(&(intent, entry))?,
        }
    } else {
        serde_json::to_vec(&(intent, &write.entry, &request.tags_all, &request.tags_any))?
    };
    let fingerprint = format!("{:x}", Sha256::digest(serialized_intent));
    if let Some(generation) = journal
        .accepted_request(&key, request_id, &fingerprint)
        .await?
    {
        return admitted(&journal, &key, generation).await;
    }
    if let Some((_, previous)) = journal
        .prepared_for_request(&rejection_key, request_id, &fingerprint)
        .await?
    {
        return rejected(serde_json::from_str(&previous)?);
    }
    let expected = write
        .expected_revision
        .as_deref()
        .map(parse_revision)
        .transpose()?;
    let required = BTreeSet::new();
    let policy = SessionAdmission {
        operation_ref: request_id,
        actor: &request.agent_id,
        branch: &write.branch,
        expected_revision: write.expected_revision.as_deref(),
        max_tokens: write.max_tokens,
        required_entries: &required,
        decided_at: Utc::now(),
    };
    let (reference, proposal) = if let Some((reference, body)) = journal
        .prepared_for_request(&key, request_id, &fingerprint)
        .await?
    {
        (reference, serde_json::from_str(&body)?)
    } else {
        let current = journal.head(&key).await?;
        let current_revision = current.as_ref().map(|value| &value.id);
        let proposal = if current_revision != expected.as_ref() {
            PreparedCheckpoint::Rejected(Rejection {
                current_revision: current_revision.cloned(),
                qualification: policy.stale_revision(),
            })
        } else {
            let previous = if let Some(generation) = &current {
                Some(prepared_generation(&journal, &key, generation).await?)
            } else {
                None
            };
            match previous {
                Some(PreparedCheckpoint::Transition(ref transition))
                    if transition.phase != SessionPhase::Open =>
                {
                    PreparedCheckpoint::Rejected(Rejection {
                        current_revision: current_revision.cloned(),
                        qualification: policy.session_closed(),
                    })
                }
                previous => {
                    let previous_anchor = match previous {
                        Some(PreparedCheckpoint::Admitted(checkpoint)) => Some(
                            verify_checkpoint(
                                &key,
                                current
                                    .as_ref()
                                    .and_then(|revision| revision.request.recorded_at),
                                checkpoint,
                            )?
                            .anchor,
                        ),
                        Some(PreparedCheckpoint::Transition(_)) => Some(
                            read_checkpoint(
                                &journal,
                                &key,
                                current
                                    .as_ref()
                                    .expect("only a current generation can contain a transition"),
                            )
                            .await?
                            .anchor,
                        ),
                        Some(PreparedCheckpoint::Rejected(_)) => {
                            bail!("accepted revision points to a rejected proposal")
                        }
                        None => None,
                    };
                    if let Some(entry) = &write.entry {
                        assess_direct_entry(
                            entry,
                            &session_key,
                            request,
                            previous_anchor,
                            &policy,
                            current_revision.cloned(),
                        )?
                    } else {
                        assess_checkpoint(
                            backend,
                            project,
                            &session_key,
                            request,
                            previous_anchor,
                            &policy,
                            current_revision.cloned(),
                        )
                        .await?
                    }
                }
            }
        };
        let text = serde_json::to_string(&proposal)?;
        match journal_for_write(backend)
            .await?
            .prepare_once(&key, request_id, &fingerprint, &text)
            .await
        {
            Ok(reference) => (reference, proposal),
            Err(error) => match journal
                .prepared_for_request(&key, request_id, &fingerprint)
                .await?
            {
                Some((reference, body)) => (reference, serde_json::from_str(&body)?),
                None => return Err(error.into()),
            },
        }
    };
    let checkpoint = match proposal {
        PreparedCheckpoint::Admitted(checkpoint) => checkpoint,
        PreparedCheckpoint::Rejected(rejection) => return rejected(rejection),
        PreparedCheckpoint::Transition(_) => {
            bail!("checkpoint operation resolves to a lifecycle transition")
        }
    };
    match journal
        .commit(
            &key,
            ControlRequest {
                expected,
                request_id: request_id.to_owned(),
                fingerprint: fingerprint.clone(),
                value_ref: reference.as_str().to_owned(),
                recorded_at: Some(checkpoint.session.updated_at),
                visible_until: None,
            },
        )
        .await?
    {
        ControlOutcome::Committed(generation) | ControlOutcome::Replayed(generation) => {
            admitted(&journal, &key, generation).await
        }
        ControlOutcome::Conflict { current } => {
            if let Some(generation) = journal
                .accepted_request(&key, request_id, &fingerprint)
                .await?
            {
                return admitted(&journal, &key, generation).await;
            }
            // A prepared proposal cannot publish after another writer advanced the branch.
            remember_rejection(
                &journal,
                &rejection_key,
                request_id,
                &fingerprint,
                Rejection {
                    current_revision: current,
                    qualification: policy.stale_revision(),
                },
            )
            .await
        }
    }
}

fn assess_direct_entry(
    proposal: &WorkingSessionEntry,
    session_key: &SessionKey,
    request: &SessionCheckpointRequest,
    previous_anchor: Option<SessionAnchor>,
    policy: &SessionAdmission<'_>,
    current_revision: Option<GenerationId>,
) -> Result<PreparedCheckpoint> {
    let mut entry = headgate::SnapshotEntry::now(&proposal.id, "fact", &proposal.content, 1.0);
    entry.committed_at = policy.decided_at;
    let mut bundle = build_session_bundle(None, &[], &[], None);
    bundle.manifest.created_at = policy.decided_at;
    bundle.snapshot.token_count = entry.tokens;
    bundle.snapshot.budget_tokens = bundle.snapshot.budget_tokens.max(entry.tokens);
    bundle.snapshot.entries.push(entry);
    let required = BTreeSet::from([proposal.id.clone()]);
    let policy = SessionAdmission {
        required_entries: &required,
        ..*policy
    };
    let anchor = prepare_checkpoint_anchor(previous_anchor, session_key, request);
    require_admission(
        bundle,
        session_key,
        request,
        anchor,
        &policy,
        current_revision,
    )
}

fn require_admission(
    bundle: WorkingContextBundle,
    key: &SessionKey,
    request: &SessionCheckpointRequest,
    anchor: SessionAnchor,
    policy: &SessionAdmission<'_>,
    current_revision: Option<GenerationId>,
) -> Result<PreparedCheckpoint> {
    Ok(
        match assess_session(bundle, key, Some(request.agent_id.clone()), policy)? {
            SessionAssessment::Admitted(session) => {
                PreparedCheckpoint::Admitted(Checkpoint { anchor, session })
            }
            SessionAssessment::Rejected(qualification) => PreparedCheckpoint::Rejected(Rejection {
                current_revision,
                qualification: *qualification,
            }),
        },
    )
}

async fn assess_checkpoint(
    backend: &dyn MemoryBackend,
    project: &str,
    session_key: &SessionKey,
    request: &SessionCheckpointRequest,
    previous_anchor: Option<SessionAnchor>,
    policy: &SessionAdmission<'_>,
    current_revision: Option<GenerationId>,
) -> Result<PreparedCheckpoint> {
    let anchor = prepare_checkpoint_anchor(previous_anchor, session_key, request);
    let query = request
        .goal
        .clone()
        .unwrap_or_else(|| format!("{} {}", anchor.current_task, anchor.next_step));
    let mut session_query = MemoryQuery::new(&query)
        .with_project(project)
        .with_limit(request.limit.unwrap_or(8));
    session_query.user_id = Some(session_key.user_id.clone());
    session_query.session_id = Some(session_key.session_id.clone());
    session_query.task_id = Some(session_key.task_id.clone());
    session_query.scope = Some(MemoryScope::Session);
    let mut invariant_query = MemoryQuery::new(&query)
        .with_project(project)
        .with_limit(crate::GOAL_INVARIANT_LIMIT);
    invariant_query.user_id = Some(session_key.user_id.clone());
    invariant_query.tags.push(INVARIANT_TAG.to_string());
    let session_hits: Vec<_> = backend
        .find(session_query)
        .await?
        .into_iter()
        .filter(|hit| {
            hit.record.project.as_deref().unwrap_or(SHARED_PROJECT) == project
                && !hit.record.tags.iter().any(|tag| tag == SESSION_RECORD_TAG)
        })
        .collect();
    let invariant_hits: Vec<_> = backend
        .find_goal_invariants(invariant_query)
        .await?
        .into_iter()
        .filter(|hit| hit.record.project.as_deref().unwrap_or(SHARED_PROJECT) == project)
        .collect();
    let mut bundle = build_session_bundle(
        Some(&anchor),
        &session_hits,
        &invariant_hits,
        request.last_failed_check.as_deref(),
    );
    if project.contains('/') {
        bundle.manifest.default_namespace = Some(project.to_owned());
    }
    bundle.manifest.created_at = policy.decided_at;
    let required = bundle
        .snapshot
        .entries
        .iter()
        .filter(|entry| entry.id.starts_with("anchor-"))
        .map(|entry| entry.id.clone())
        .collect();
    let proposal_policy = SessionAdmission {
        required_entries: &required,
        ..*policy
    };
    require_admission(
        bundle,
        session_key,
        request,
        anchor,
        &proposal_policy,
        current_revision,
    )
}

/// Qualify lighter session-scoped writes without changing their ordinary `memory.find` shape.
/// The backend persists the admitted decision with the same record as the working text.
pub fn qualify_session_store(mut memory: aquifer::StoreMemory) -> Result<aquifer::StoreMemory> {
    if memory.scope != Some(MemoryScope::Session) {
        return Ok(memory);
    }
    let decided_at = Utc::now();
    let operation = headgate::new_session_operation_id(decided_at);
    let unit_ref = memory.node_id.clone().unwrap_or_else(|| operation.clone());
    let mut entry =
        headgate::SnapshotEntry::now(&operation, "fact", std::mem::take(&mut memory.content), 1.0);
    entry.unit_ref = Some(unit_ref);
    entry.committed_at = decided_at;
    let key = SessionKey::new(
        memory.user_id.clone(),
        memory.session_id.clone(),
        memory.task_id.clone(),
    );
    let actor = memory.agent_id.as_deref().or(memory.author_id.as_deref());
    let receipt = session_entry_receipt(&entry, &operation, actor.unwrap_or(&key.user_id), None)?;
    memory.content = entry.content;
    memory
        .metadata
        .insert(SESSION_QUALIFICATION_METADATA_KEY.into(), receipt);
    Ok(memory)
}

/// Apply the same working entry admission when an explicit revision changes session text.
/// The revision journal retains the first receipt for an exact retry.
pub async fn revise_memory(
    backend: &dyn MemoryBackend,
    intent: RevisionIntent,
) -> MemoryResult<RevisionReceipt> {
    if intent.node.scope != Some(MemoryScope::Session) {
        return aquifer::revision::revise(backend, intent).await;
    }
    aquifer::revision::revise_qualified(backend, intent, |intent| {
        let content_id = format!("{:x}", Sha256::digest(intent.content.as_bytes()));
        let mut entry = headgate::SnapshotEntry::now(content_id, "fact", &intent.content, 1.0);
        entry.unit_ref = Some(intent.node.node_id.clone());
        let user = SessionKey::new(intent.node.user_id.clone(), None, None).user_id;
        let actor = intent.node.agent_id.as_deref().unwrap_or(&user);
        session_entry_receipt(
            &entry,
            &intent.request_id,
            actor,
            Some(intent.expected_generation_id.as_str()),
        )
    })
    .await
}

fn session_entry_receipt(
    entry: &headgate::SnapshotEntry,
    operation_ref: &str,
    actor: &str,
    expected_revision: Option<&str>,
) -> MemoryResult<String> {
    let policy = SessionAdmission {
        operation_ref,
        actor,
        branch: "main",
        expected_revision,
        max_tokens: None,
        required_entries: &BTreeSet::new(),
        decided_at: entry.committed_at,
    };
    let receipt = policy.assess_working_entry(entry);
    if !receipt.outcome.admitted {
        return Err(MemoryError::InvalidFile(format!(
            "session state rejected: {}",
            receipt.outcome.reason_code.as_str()
        )));
    }
    Ok(serde_json::to_string(&receipt)?)
}

/// Select an accepted checkpoint from one exact working-state branch.
#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct WorkingSessionRead {
    pub branch: String,
    pub revision: Option<String>,
}

/// Select the latest matching task in one working-state branch.
#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct WorkingSessionTaskRead {
    pub branch: String,
}

#[derive(Debug, Serialize, schemars::JsonSchema)]
pub struct WorkingSessionResume {
    pub revision: String,
    #[schemars(with = "headgate::ResumePacket")]
    pub packet: serde_json::Value,
}

#[derive(Debug, Serialize, schemars::JsonSchema)]
pub struct WorkingTaskResume {
    #[serde(flatten)]
    pub state: WorkingSessionResume,
    pub matched_task_id: String,
    pub matched_session_id: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub alternatives: Vec<String>,
}

/// Restore an accepted checkpoint by exact owner, branch and optional revision.
pub async fn governed_resume(
    backend: &dyn MemoryBackend,
    project: &str,
    session: &SessionKey,
    read: &WorkingSessionRead,
) -> Result<Option<WorkingSessionResume>> {
    governed_resume_at(backend, project, session, read, Utc::now()).await
}

fn ordinary_checkpoint_at(
    generation: &ControlGeneration,
    now: chrono::DateTime<Utc>,
) -> Option<chrono::DateTime<Utc>> {
    if generation
        .request
        .visible_until
        .is_some_and(|until| now >= until)
    {
        return None;
    }
    generation.request.recorded_at
}

async fn governed_resume_at(
    backend: &dyn MemoryBackend,
    project: &str,
    session: &SessionKey,
    read: &WorkingSessionRead,
    now: chrono::DateTime<Utc>,
) -> Result<Option<WorkingSessionResume>> {
    let key = control_key(project, session, &read.branch);
    let journal = journal(backend)?;
    let generation = match &read.revision {
        Some(revision) => {
            journal
                .accepted_generation(&key, &parse_revision(revision)?)
                .await?
        }
        None => journal.head(&key).await?,
    };
    let Some(generation) = generation.filter(|revision| {
        if read.revision.is_some() {
            revision.request.recorded_at.is_some()
        } else {
            ordinary_checkpoint_at(revision, now).is_some()
        }
    }) else {
        return Ok(None);
    };
    let checkpoint = read_checkpoint(&journal, &key, &generation).await?;
    Ok(Some(WorkingSessionResume {
        revision: generation.id.as_str().to_owned(),
        packet: WorkingContextBundle::resume_packet_from_session(&checkpoint.session)?,
    }))
}

/// Search accepted branch heads by case-insensitive task substring. Only the selected
/// checkpoint's OCF body is loaded. On the scoped API, an omitted user selects `default`.
pub async fn governed_resume_by_task(
    backend: &dyn MemoryBackend,
    project: &str,
    user_id: Option<String>,
    task_query: &str,
    read: &WorkingSessionTaskRead,
) -> Result<Option<WorkingTaskResume>> {
    governed_resume_by_task_at(backend, project, user_id, task_query, read, Utc::now()).await
}

async fn governed_resume_by_task_at(
    backend: &dyn MemoryBackend,
    project: &str,
    user_id: Option<String>,
    task_query: &str,
    read: &WorkingSessionTaskRead,
    now: chrono::DateTime<Utc>,
) -> Result<Option<WorkingTaskResume>> {
    use aquifer::control::{HeadSelection, HeadUsers};

    let user = SessionKey::new(user_id, None, None).user_id;
    let query = task_query.to_lowercase();
    let journal = journal(backend)?;
    let mut matches: Vec<_> = journal
        .list_heads(HeadSelection {
            kind: ControlKind::SessionWorkingState,
            project,
            scope: MemoryScope::Session,
            users: HeadUsers::Exact(Some(&user)),
        })
        .await?
        .into_iter()
        .filter_map(|(key, generation)| {
            if key.logical_key != read.branch
                || !key
                    .owner
                    .task_id
                    .as_deref()?
                    .to_lowercase()
                    .contains(&query)
            {
                return None;
            }
            let updated_at = ordinary_checkpoint_at(&generation, now)?;
            Some((updated_at, key, generation))
        })
        .collect();
    matches.sort_by(|left, right| {
        right
            .0
            .cmp(&left.0)
            .then_with(|| left.1.owner.session_id.cmp(&right.1.owner.session_id))
            .then_with(|| left.1.owner.task_id.cmp(&right.1.owner.task_id))
    });
    let mut matches = matches.into_iter();
    let Some((_, key, generation)) = matches.next() else {
        return Ok(None);
    };
    let checkpoint = read_checkpoint(&journal, &key, &generation).await?;
    let alternatives = matches
        .map(|(updated_at, key, _)| {
            let session_id = key.owner.session_id.unwrap_or_default();
            let task_id = key.owner.task_id.unwrap_or_default();
            format!(
                "{} / {} (updated {})",
                session_id,
                task_id,
                updated_at.to_rfc3339()
            )
        })
        .collect();
    Ok(Some(WorkingTaskResume {
        state: WorkingSessionResume {
            revision: generation.id.as_str().to_owned(),
            packet: WorkingContextBundle::resume_packet_from_session(&checkpoint.session)?,
        },
        matched_task_id: checkpoint.session.key.task_id,
        matched_session_id: checkpoint.session.key.session_id,
        alternatives,
    }))
}
