// SPDX-License-Identifier: Apache-2.0

use anyhow::{Context, Result, bail};
use chrono::{DateTime, TimeDelta, Utc};
use serde::{Deserialize, Serialize};

use super::{
    ControlOutcome, ControlRequest, GenerationId, MemoryBackend, PreparedCheckpoint, SessionKey,
    Sha256, control_key, journal, journal_for_write, parse_revision, prepared_generation,
};
use sha2::Digest;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionLifecycleAction {
    Close,
    Archive,
    Restore,
}

/// One operator lifecycle operation against an accepted branch revision.
pub struct SessionLifecycleRequest<'a> {
    pub branch: &'a str,
    pub request_id: &'a str,
    pub expected_revision: &'a str,
    pub action: SessionLifecycleAction,
    pub archive_after_seconds: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum SessionPhase {
    Open,
    Closed {
        archive_after: Option<DateTime<Utc>>,
    },
    Archived,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Transition {
    pub phase: SessionPhase,
    pub checkpoint: GenerationId,
    pub checkpoint_at: DateTime<Utc>,
}

#[derive(Debug, Serialize)]
pub struct SessionLifecycleOutcome {
    pub revision: String,
    pub checkpoint_revision: String,
    pub phase: SessionPhase,
}

fn next_phase(
    phase: SessionPhase,
    action: SessionLifecycleAction,
    archive_after_seconds: Option<i64>,
    now: DateTime<Utc>,
) -> Result<SessionPhase> {
    if archive_after_seconds.is_some() && action != SessionLifecycleAction::Close {
        bail!("an archive delay can only be configured when closing a session");
    }
    match (phase, action) {
        (SessionPhase::Open, SessionLifecycleAction::Close) => {
            let archive_after = archive_after_seconds
                .map(|seconds| {
                    if seconds < 0 {
                        bail!("an archive delay cannot be negative");
                    }
                    TimeDelta::try_seconds(seconds)
                        .and_then(|delay| now.checked_add_signed(delay))
                        .context("archive delay is out of range")
                })
                .transpose()?;
            Ok(SessionPhase::Closed { archive_after })
        }
        (
            SessionPhase::Closed {
                archive_after: Some(at),
            },
            SessionLifecycleAction::Archive,
        ) if now >= at => Ok(SessionPhase::Archived),
        (SessionPhase::Closed { .. }, SessionLifecycleAction::Archive) => {
            bail!("the closed session has no elapsed opt-in archive deadline")
        }
        (SessionPhase::Closed { .. } | SessionPhase::Archived, SessionLifecycleAction::Restore) => {
            Ok(SessionPhase::Open)
        }
        _ => bail!("lifecycle action does not apply to the current session phase"),
    }
}

fn outcome(revision: &GenerationId, transition: Transition) -> SessionLifecycleOutcome {
    SessionLifecycleOutcome {
        revision: revision.as_str().to_owned(),
        checkpoint_revision: transition.checkpoint.as_str().to_owned(),
        phase: transition.phase,
    }
}

/// Close, archive or restore a governed session without copying or deleting its admitted packet.
/// A configured closure deadline hides the packet from ordinary resume without mutating its head.
pub async fn change_session_phase(
    backend: &dyn MemoryBackend,
    project: &str,
    session: &SessionKey,
    request: &SessionLifecycleRequest<'_>,
) -> Result<SessionLifecycleOutcome> {
    let key = control_key(project, session, request.branch);
    let journal = journal(backend)?;
    let intent = (
        "session-lifecycle-v1",
        request.expected_revision,
        request.action,
        request.archive_after_seconds,
    );
    let fingerprint = format!("{:x}", Sha256::digest(serde_json::to_vec(&intent)?));
    if let Some(generation) = journal
        .accepted_request(&key, request.request_id, &fingerprint)
        .await?
    {
        let PreparedCheckpoint::Transition(change) =
            prepared_generation(&journal, &key, &generation).await?
        else {
            bail!("lifecycle operation resolves to an unrelated generation");
        };
        return Ok(outcome(&generation.id, change));
    }
    let expected = parse_revision(request.expected_revision)?;
    let (reference, transition) = if let Some((reference, body)) = journal
        .prepared_for_request(&key, request.request_id, &fingerprint)
        .await?
    {
        let PreparedCheckpoint::Transition(change) = serde_json::from_str(&body)? else {
            bail!("lifecycle operation resolves to an unrelated preparation");
        };
        (reference, change)
    } else {
        let before = journal
            .head(&key)
            .await?
            .context("no governed checkpoint on that branch")?;
        if before.id != expected {
            bail!(
                "lifecycle operation saw a newer revision; inspect the branch and retry with a new operation ID"
            );
        }
        let previous = match prepared_generation(&journal, &key, &before).await? {
            PreparedCheckpoint::Admitted(checkpoint) => Transition {
                phase: SessionPhase::Open,
                checkpoint: before.id,
                checkpoint_at: checkpoint.session.updated_at,
            },
            PreparedCheckpoint::Transition(change) => change,
            PreparedCheckpoint::Rejected(_) => {
                bail!("accepted revision points to a rejected proposal")
            }
        };
        let transition = Transition {
            phase: next_phase(
                previous.phase,
                request.action,
                request.archive_after_seconds,
                Utc::now(),
            )?,
            ..previous
        };
        let text = serde_json::to_string(&PreparedCheckpoint::Transition(transition.clone()))?;
        match journal_for_write(backend)
            .await?
            .prepare_once(&key, request.request_id, &fingerprint, &text)
            .await
        {
            Ok(reference) => (reference, transition),
            Err(error) => match journal
                .prepared_for_request(&key, request.request_id, &fingerprint)
                .await?
            {
                Some((reference, body)) => {
                    let PreparedCheckpoint::Transition(change) = serde_json::from_str(&body)?
                    else {
                        bail!("lifecycle operation resolves to an unrelated preparation");
                    };
                    (reference, change)
                }
                None => return Err(error.into()),
            },
        }
    };
    let archived = transition.phase == SessionPhase::Archived;
    let visible_until = match &transition.phase {
        SessionPhase::Closed { archive_after } => *archive_after,
        _ => None,
    };
    match journal
        .commit(
            &key,
            ControlRequest {
                expected: Some(expected),
                request_id: request.request_id.to_owned(),
                fingerprint: fingerprint.clone(),
                value_ref: reference.as_str().to_owned(),
                recorded_at: (!archived).then_some(transition.checkpoint_at),
                visible_until,
            },
        )
        .await?
    {
        ControlOutcome::Committed(generation) | ControlOutcome::Replayed(generation) => {
            Ok(outcome(&generation.id, transition))
        }
        ControlOutcome::Conflict { .. } => {
            if let Some(generation) = journal
                .accepted_request(&key, request.request_id, &fingerprint)
                .await?
            {
                let PreparedCheckpoint::Transition(change) =
                    prepared_generation(&journal, &key, &generation).await?
                else {
                    bail!("lifecycle operation resolves to an unrelated generation");
                };
                return Ok(outcome(&generation.id, change));
            }
            bail!(
                "lifecycle operation saw a newer revision; inspect the branch and retry with a new operation ID"
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SessionCheckpointRequest, WorkingCheckpointOutcome, WorkingSessionEntry};
    use artesian_test_support::TempDir;
    use serde_json::json;

    use super::super::{
        WorkingSessionRead, WorkingSessionTaskRead, WorkingSessionWrite, governed_checkpoint,
        governed_resume_at, governed_resume_by_task_at,
    };

    #[test]
    fn archive_requires_explicit_closure_and_an_elapsed_opt_in_delay() {
        let now = DateTime::UNIX_EPOCH + TimeDelta::seconds(11);
        assert!(
            next_phase(
                SessionPhase::Open,
                SessionLifecycleAction::Archive,
                None,
                now
            )
            .is_err()
        );
        let retained =
            next_phase(SessionPhase::Open, SessionLifecycleAction::Close, None, now).unwrap();
        assert!(
            next_phase(
                retained,
                SessionLifecycleAction::Archive,
                None,
                now + TimeDelta::days(365)
            )
            .is_err()
        );
        let expiring = next_phase(
            SessionPhase::Open,
            SessionLifecycleAction::Close,
            Some(10),
            now,
        )
        .unwrap();
        assert!(
            next_phase(
                expiring.clone(),
                SessionLifecycleAction::Archive,
                None,
                now + TimeDelta::seconds(9)
            )
            .is_err()
        );
        let archived = next_phase(
            expiring,
            SessionLifecycleAction::Archive,
            None,
            now + TimeDelta::seconds(10),
        )
        .unwrap();
        assert_eq!(archived, SessionPhase::Archived);
        assert_eq!(
            next_phase(archived, SessionLifecycleAction::Restore, None, now).unwrap(),
            SessionPhase::Open
        );
    }

    #[tokio::test]
    async fn elapsed_close_hides_current_reads_and_keeps_history_and_restore() {
        let directory = TempDir::new("session-visibility");
        let backend = aquifer::FilesBackend::new(directory.path());
        let project = "fixture-project";
        let branch = "fixture";
        let user = "fixture-owner";
        let task = "CLOCK-FIXTURE";
        let request: SessionCheckpointRequest = serde_json::from_value(json!({
            "agent_id": "fixture-producer", "user_id": user,
            "session_id": "fixture-session", "task_id": task,
        }))
        .unwrap();
        let key = SessionKey::new(
            request.user_id.clone(),
            request.session_id.clone(),
            request.task_id.clone(),
        );
        let WorkingCheckpointOutcome::Admitted {
            revision, packet, ..
        } = governed_checkpoint(
            &backend,
            project,
            &request,
            &WorkingSessionWrite {
                request_id: "create".into(),
                branch: branch.into(),
                expected_revision: None,
                max_tokens: None,
                entry: Some(WorkingSessionEntry {
                    id: "fixture-entry".into(),
                    content: "Keep the exact admitted packet.".into(),
                }),
            },
        )
        .await
        .unwrap()
        else {
            panic!("expected a committed checkpoint");
        };
        let mutate =
            |action, id, expected_revision, archive_after_seconds| SessionLifecycleRequest {
                branch,
                request_id: id,
                expected_revision,
                action,
                archive_after_seconds,
            };
        let closed = change_session_phase(
            &backend,
            project,
            &key,
            &mutate(SessionLifecycleAction::Close, "close", &revision, Some(0)),
        )
        .await
        .unwrap();
        let SessionPhase::Closed {
            archive_after: Some(deadline),
        } = closed.phase
        else {
            panic!("expected an opt-in archive deadline");
        };
        let current = WorkingSessionRead {
            branch: branch.into(),
            revision: None,
        };
        let historical = WorkingSessionRead {
            branch: branch.into(),
            revision: Some(revision.clone()),
        };
        let task_read = WorkingSessionTaskRead {
            branch: branch.into(),
        };
        let resolve_task = |at| {
            governed_resume_by_task_at(&backend, project, Some(user.into()), task, &task_read, at)
        };
        for (elapsed_millis, visible) in [(-1, true), (0, false), (1, false)] {
            let at = deadline + TimeDelta::milliseconds(elapsed_millis);
            assert_eq!(
                governed_resume_at(&backend, project, &key, &current, at)
                    .await
                    .unwrap()
                    .is_some(),
                visible
            );
            assert_eq!(resolve_task(at).await.unwrap().is_some(), visible);
            assert_eq!(
                governed_resume_at(&backend, project, &key, &historical, at)
                    .await
                    .unwrap()
                    .unwrap()
                    .packet,
                packet
            );
        }
        assert!(Utc::now() >= deadline);
        let restored = change_session_phase(
            &backend,
            project,
            &key,
            &mutate(
                SessionLifecycleAction::Restore,
                "restore",
                &closed.revision,
                None,
            ),
        )
        .await
        .unwrap();
        assert_eq!(restored.phase, SessionPhase::Open);
        let later = deadline + TimeDelta::days(365);
        assert_eq!(
            governed_resume_at(&backend, project, &key, &current, later)
                .await
                .unwrap()
                .unwrap()
                .packet,
            packet
        );
        assert_eq!(
            resolve_task(later).await.unwrap().unwrap().state.packet,
            packet
        );
        let retained = change_session_phase(
            &backend,
            project,
            &key,
            &mutate(
                SessionLifecycleAction::Close,
                "retain",
                &restored.revision,
                None,
            ),
        )
        .await
        .unwrap();
        assert_eq!(
            retained.phase,
            SessionPhase::Closed {
                archive_after: None
            }
        );
        assert_eq!(
            resolve_task(later).await.unwrap().unwrap().state.packet,
            packet
        );
    }
}
