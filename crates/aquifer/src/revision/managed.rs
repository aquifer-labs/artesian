// SPDX-License-Identifier: Apache-2.0

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use super::{
    GROUP, PHASE, PromotionEvidence, QualifiedNode, RevisionIntent, RevisionReceipt,
    SESSION_QUALIFICATION_METADATA_KEY, digest, invalid, is_staged,
};
use crate::{
    MemoryBackend, MemoryError, MemoryId, MemoryRecord, MemoryResult, MemoryState, StoreMemory,
    control::{ControlGeneration, ControlJournal, ControlKey, ControlOutcome, ControlRequest},
    stable_memory_id,
};

/// The separately selected history of one exact logical memory.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "kebab-case", tag = "kind")]
pub enum HistoryValue {
    Revision {
        generation_id: MemoryId,
        predecessor_id: Option<MemoryId>,
        recorded_at: Option<DateTime<Utc>>,
        body: Box<StoreMemory>,
        reason: Option<String>,
        evidence: Option<PromotionEvidence>,
    },
    Legacy {
        #[serde(default)]
        adopted_predecessor_id: Option<MemoryId>,
        records: Vec<MemoryRecord>,
    },
}

/// A monotone transition of a verified native projection row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectionChange {
    Activate,
    Retire,
    Retract,
}

impl ProjectionChange {
    pub(crate) fn apply(self, record: &mut MemoryRecord) -> bool {
        let staged = is_staged(record);
        let next = match self {
            Self::Activate if staged && record.state == MemoryState::Archived => {
                MemoryState::Active
            }
            Self::Retire if staged || record.state == MemoryState::Active => MemoryState::Archived,
            Self::Retract if staged || record.state != MemoryState::Retracted => {
                record.metadata.insert(
                    crate::v2_ext::LIFECYCLE_STATE_METADATA_KEY.into(),
                    crate::v2_ext::LifecycleState::Retracted.as_str().into(),
                );
                MemoryState::Retracted
            }
            _ => return false,
        };
        record.state = next;
        record.metadata.remove(PHASE);
        true
    }
}

#[cfg(feature = "vector")]
pub(crate) fn is_retracted_record_metadata(
    metadata: &std::collections::BTreeMap<String, String>,
) -> bool {
    metadata
        .get(crate::v2_ext::LIFECYCLE_STATE_METADATA_KEY)
        .is_some_and(|v| v == crate::v2_ext::LifecycleState::Retracted.as_str())
        || metadata.contains_key("retracted_at")
}

#[cfg(feature = "vector")]
pub(crate) struct LinkCommit {
    pub new_id: MemoryId,
    pub old_ids: Vec<MemoryId>,
    pub body: StoreMemory,
}

/// Commit a relation link mutation through the durable `ControlJournal` using CAS.
/// Returns the new generation ID, predecessor row IDs to retire, and frozen body.
#[cfg(feature = "vector")]
pub(crate) async fn commit_link_journal(
    journal: &ControlJournal,
    node: &QualifiedNode,
    head_record: &MemoryRecord,
    relation: &crate::Relation,
    linked_at: &str,
) -> MemoryResult<LinkCommit> {
    let key = node.control_key();
    for _ in 0..4 {
        let head = journal.head(&key).await?;
        let (mut body, before) = if let Some(head) = &head {
            let value = read_value(journal, &key, head).await?;
            if is_retracted_record_metadata(&value.body.metadata) {
                return Err(invalid("cannot link a retracted memory"));
            }
            (value.body, Predecessor::Managed(value.id))
        } else {
            (
                body_from_record(head_record),
                Predecessor::Legacy {
                    chosen: head_record.id.clone(),
                    retired: vec![head_record.id.clone()],
                },
            )
        };
        let old_ids = match &before {
            Predecessor::Managed(id) => vec![id.clone()],
            Predecessor::Legacy { retired, .. } => retired.clone(),
        };
        if body.relations.contains(relation) {
            return Ok(LinkCommit {
                new_id: before.id().clone(),
                old_ids: Vec::new(),
                body,
            });
        }
        if body.relations.len() >= crate::graph::MAX_RELATIONS_PER_RECORD {
            return Err(invalid(&format!(
                "node {:?} already has the maximum {} relations",
                node.node_id,
                crate::graph::MAX_RELATIONS_PER_RECORD
            )));
        }
        body.relations = crate::graph::normalize_relations(
            body.relations
                .iter()
                .cloned()
                .chain(std::iter::once(relation.clone())),
            &node.node_id,
        );
        body.metadata.insert("linked_at".into(), linked_at.into());
        body.metadata.remove(GROUP);
        body.metadata.remove(PHASE);
        let parent = before.id().clone();
        let version = body
            .metadata
            .get("artesian.ocf_version")
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(1)
            .saturating_add(1);
        body.metadata
            .insert("artesian.ocf_version".into(), version.to_string());
        body.metadata
            .insert(crate::okf::REVISION_PARENT_ID.into(), parent.to_string());
        let edge_hash = digest("memory-link-edge", &(&parent, relation))?;
        let request_id = format!("link:{}:{}", parent.as_str(), &edge_hash[..16]);
        let fingerprint = digest("link-intent", &(&key, &parent, relation))?;
        let id = projection_id(
            node,
            digest("memory-link-projection", &(&key, &request_id))?,
        )?;
        let value = RevisionValue {
            id: id.clone(),
            before: Some(before),
            body: body.clone(),
            reason: Some(format!("link {}", relation.predicate)),
            evidence: None,
        };
        let (reference, prepared) =
            prepare(journal, &key, &request_id, &fingerprint, &value).await?;
        let outcome = journal
            .commit(
                &key,
                ControlRequest {
                    expected: head.map(|h| h.id),
                    request_id,
                    fingerprint,
                    value_ref: reference,
                    recorded_at: prepared.body.created_at,
                    visible_until: None,
                },
            )
            .await?;
        if !matches!(outcome, ControlOutcome::Conflict { .. }) {
            return Ok(LinkCommit {
                new_id: prepared.id,
                old_ids,
                body: prepared.body,
            });
        }
    }
    Err(invalid(
        "link conflicted repeatedly with concurrent revisions; retry after refreshing head",
    ))
}

#[cfg(feature = "vector")]
pub(crate) struct CommittedHead {
    pub id: MemoryId,
    pub body: StoreMemory,
}

/// Read the current committed journal head if one exists and is not retracted.
#[cfg(feature = "vector")]
pub(crate) async fn read_committed_active_head(
    journal: &ControlJournal,
    node: &QualifiedNode,
) -> MemoryResult<Option<CommittedHead>> {
    let key = node.control_key();
    let Some(head) = journal.head(&key).await? else {
        return Ok(None);
    };
    let value = read_value(journal, &key, &head).await?;
    if is_retracted_record_metadata(&value.body.metadata) {
        return Ok(None);
    }
    Ok(Some(CommittedHead {
        id: value.id,
        body: value.body,
    }))
}

/// Commit a retraction mutation through the durable `ControlJournal` using CAS.
/// Returns the predecessor row IDs that must be transitioned to `MemoryState::Retracted`.
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "vector")]
pub(crate) async fn commit_retract_journal(
    journal: &ControlJournal,
    node: &QualifiedNode,
    sources: &[MemoryRecord],
    legacy_parent_body: Option<&MemoryRecord>,
    reason: Option<&str>,
    superseded_by: Option<&str>,
    supersede_relation: &crate::Relation,
    retracted_at: DateTime<Utc>,
) -> MemoryResult<Vec<MemoryId>> {
    let key = node.control_key();
    let first = sources
        .first()
        .ok_or_else(|| invalid("retract requires at least one source record"))?;
    for _ in 0..4 {
        let head = journal.head(&key).await?;
        let (mut body, before, affected_ids) = if let Some(head) = &head {
            let value = read_value(journal, &key, head).await?;
            if is_retracted_record_metadata(&value.body.metadata) {
                let ids: Vec<_> = sources.iter().map(|r| r.id.clone()).collect();
                return Ok(ids);
            }
            let mut ids = vec![value.id.clone()];
            for source in sources {
                if !ids.contains(&source.id) {
                    ids.push(source.id.clone());
                }
            }
            (value.body, Predecessor::Managed(value.id), ids)
        } else {
            let ids: Vec<_> = sources.iter().map(|r| r.id.clone()).collect();
            let full_legacy = legacy_parent_body.unwrap_or(first);
            (
                body_from_record(full_legacy),
                Predecessor::Legacy {
                    chosen: first.id.clone(),
                    retired: ids.clone(),
                },
                ids,
            )
        };
        body.metadata
            .insert("retracted_at".into(), retracted_at.to_rfc3339());
        body.metadata.insert(
            crate::v2_ext::LIFECYCLE_STATE_METADATA_KEY.into(),
            crate::v2_ext::LifecycleState::Retracted.as_str().into(),
        );
        if let Some(reason) = reason {
            body.metadata
                .insert("retracted_reason".into(), reason.into());
        }
        if let Some(target) = superseded_by {
            body.metadata.insert("superseded_by".into(), target.into());
        }
        body.relations = crate::graph::normalize_relations(
            body.relations
                .iter()
                .cloned()
                .chain(std::iter::once(supersede_relation.clone())),
            &node.node_id,
        );
        body.metadata.remove(GROUP);
        body.metadata.remove(PHASE);
        let parent = before.id().clone();
        let version = body
            .metadata
            .get("artesian.ocf_version")
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(1)
            .saturating_add(1);
        body.metadata
            .insert("artesian.ocf_version".into(), version.to_string());
        body.metadata
            .insert(crate::okf::REVISION_PARENT_ID.into(), parent.to_string());
        let request_id = format!("retract:{}", parent.as_str());
        let fingerprint = digest(
            "retract-intent",
            &(&key, &parent, reason, superseded_by, supersede_relation),
        )?;
        let id = projection_id(
            node,
            digest("memory-retract-projection", &(&key, &request_id))?,
        )?;
        let value = RevisionValue {
            id,
            before: Some(before),
            body,
            reason: reason.map(str::to_string),
            evidence: None,
        };
        let (reference, _) = prepare(journal, &key, &request_id, &fingerprint, &value).await?;
        let outcome = journal
            .commit(
                &key,
                ControlRequest {
                    expected: head.map(|h| h.id),
                    request_id,
                    fingerprint,
                    value_ref: reference,
                    recorded_at: Some(retracted_at),
                    visible_until: None,
                },
            )
            .await?;
        if !matches!(outcome, ControlOutcome::Conflict { .. }) {
            return Ok(affected_ids);
        }
    }
    Err(invalid(
        "retract conflicted repeatedly with concurrent revisions; retry after refreshing head",
    ))
}

/// Replay the latest accepted journal head for `node` into the projection store.
/// Never resurrects a retracted head as active.
#[cfg(all(test, feature = "vector"))]
pub(crate) async fn project_latest_for_node(
    backend: &dyn MemoryBackend,
    node: &QualifiedNode,
) -> MemoryResult<MemoryRecord> {
    let journal = required_journal(backend)?;
    let key = node.control_key();
    let current = journal
        .head(&key)
        .await?
        .ok_or_else(|| invalid("the accepted revision has no current head"))?;
    let value = read_value(&journal, &key, &current).await?;
    project(backend, node, &value).await
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RevisionValue {
    id: MemoryId,
    before: Option<Predecessor>,
    body: StoreMemory,
    reason: Option<String>,
    evidence: Option<PromotionEvidence>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
enum Predecessor {
    Managed(MemoryId),
    Legacy {
        chosen: MemoryId,
        retired: Vec<MemoryId>,
    },
}

impl Predecessor {
    fn id(&self) -> &MemoryId {
        match self {
            Self::Managed(id) => id,
            Self::Legacy { chosen, .. } => chosen,
        }
    }
}

/// Store through the canonical CLI or MCP writer. A different body for an
/// existing explicitly identified node requires an expected revision.
pub async fn store_canonical(
    backend: &dyn MemoryBackend,
    mut memory: StoreMemory,
) -> MemoryResult<MemoryRecord> {
    crate::scope::canonicalize_project(&mut memory.project, &mut memory.user_id)?;
    let Some(node) = QualifiedNode::from_store(&memory) else {
        return backend.store(memory).await;
    };
    if backend.control_journal().is_none() {
        return backend.store(memory).await;
    }
    memory.validate_confidence()?;
    memory.validate_record_semantics()?;
    if memory.content.trim().is_empty() {
        return Err(invalid("a canonical memory requires text"));
    }
    let journal = writable_journal(backend).await?;
    let key = node.control_key();
    loop {
        if let Some(head) = journal.head(&key).await? {
            let value = read_value(&journal, &key, &head).await?;
            if value.body.content != memory.content {
                return Err(revision_required(&value.id));
            }
            let generated_parent = value.before.as_ref().map(Predecessor::id);
            if initial_write_fingerprint(&value.body, generated_parent)?
                != initial_write_fingerprint(&memory, None)?
            {
                return Err(invalid(
                    "this generation already exists with different metadata",
                ));
            }
            return project(backend, &node, &value).await;
        }
        let legacy = current_legacy(backend, &node).await?;
        if let Some(first) = legacy.first() {
            return if backend.matches_legacy_revision(&memory, &legacy) {
                Ok(first.clone())
            } else {
                Err(revision_required(&first.id))
            };
        }
        let id = stable_memory_id(&memory);
        let request_id = format!("initial:{id}");
        let fingerprint = initial_write_fingerprint(&memory, None)?;
        let mut body = memory.clone();
        body.created_at.get_or_insert_with(Utc::now);
        let value = RevisionValue {
            id,
            before: None,
            body,
            reason: None,
            evidence: None,
        };
        let (reference, value) = prepare(&journal, &key, &request_id, &fingerprint, &value).await?;
        let result = journal
            .commit(
                &key,
                ControlRequest {
                    expected: None,
                    request_id,
                    fingerprint,
                    value_ref: reference,
                    recorded_at: value.body.created_at,
                    visible_until: None,
                },
            )
            .await?;
        if !matches!(result, ControlOutcome::Conflict { .. }) {
            return project(backend, &node, &value).await;
        }
    }
}

fn initial_write_fingerprint(
    memory: &StoreMemory,
    generated_parent: Option<&MemoryId>,
) -> MemoryResult<String> {
    let mut body = memory.clone();
    body.created_at = None;
    // Server-derived write provenance carries a fresh write_id/written_at per attempt.
    // An identical ordinary retry must keep the original accepted generation and provenance.
    body.metadata.remove(crate::PROVENANCE_METADATA_KEY);
    // The admission receipt records this attempt's server-generated operation and time.
    // An identical ordinary store must keep the original receipt.
    if body.scope == Some(crate::MemoryScope::Session) {
        body.metadata.remove(SESSION_QUALIFICATION_METADATA_KEY);
    }
    if let Some(parent) = generated_parent {
        body.metadata.remove(crate::okf::REVISION_PARENT_ID);
        body.metadata.remove("artesian.ocf_version");
        if body.supersedes_id.as_deref() == Some(parent.as_str()) {
            body.supersedes_id = None;
        }

        body.relations.retain(|edge| {
            !(edge.predicate == "revision_of"
                && body.node_id.as_deref() == Some(edge.subject.as_str())
                && body.node_id.as_deref() == Some(edge.source_node_id.as_str())
                && edge.object == parent.as_str())
        });
    }
    digest("initial-write", &body)
}

/// Accept an explicit edit only when its exact predecessor is still current.
pub async fn revise(
    backend: &dyn MemoryBackend,
    intent: RevisionIntent,
) -> MemoryResult<RevisionReceipt> {
    ordinary_revision(backend, intent, None).await
}

/// Qualify new replacement text only after checking for an exact prior request.
/// Exact replay preserves the first prepared qualification and generation.
pub async fn revise_qualified(
    backend: &dyn MemoryBackend,
    intent: RevisionIntent,
    qualify: impl FnOnce(&RevisionIntent) -> MemoryResult<String> + Send,
) -> MemoryResult<RevisionReceipt> {
    if intent.node.scope != Some(crate::MemoryScope::Session) {
        return Err(invalid("a qualified revision needs a session node"));
    }
    ordinary_revision(backend, intent, Some(Box::new(qualify))).await
}

type SessionQualification<'a> =
    Box<dyn FnOnce(&RevisionIntent) -> MemoryResult<String> + Send + 'a>;

async fn ordinary_revision(
    backend: &dyn MemoryBackend,
    intent: RevisionIntent,
    qualify: Option<SessionQualification<'_>>,
) -> MemoryResult<RevisionReceipt> {
    let request_id = format!("revision:{}", intent.request_id);
    let fingerprint = intent.fingerprint()?;
    revise_request(backend, intent, request_id, fingerprint, qualify).await
}

async fn revise_request(
    backend: &dyn MemoryBackend,
    mut intent: RevisionIntent,
    request_id: String,
    fingerprint: String,
    qualify: Option<SessionQualification<'_>>,
) -> MemoryResult<RevisionReceipt> {
    crate::scope::canonicalize_project(&mut intent.node.project, &mut intent.node.user_id)?;
    let key = intent.node.control_key();
    let journal = writable_journal(backend).await?;
    let requires_qualification = qualify.is_some();
    let replay = async || {
        let Some(accepted) = journal
            .accepted_request(&key, &request_id, &fingerprint)
            .await?
        else {
            return Ok::<_, MemoryError>(None);
        };
        let value = read_value(&journal, &key, &accepted).await?;
        if requires_qualification && !has_qualification(&value) {
            return Err(invalid(
                "the accepted session revision is missing its qualification receipt",
            ));
        }
        project_latest(backend, &journal, &intent.node, &key).await?;
        Ok(Some(receipt(&intent.node, &intent.request_id, &value)))
    };
    if let Some(accepted) = replay().await? {
        return Ok(accepted);
    }
    let head = journal.head(&key).await?;
    if let Some(guard) = intent.tag_guard.as_ref().filter(|guard| !guard.is_empty()) {
        let current_tags = if let Some(head) = &head {
            read_value(&journal, &key, head).await?.body.tags
        } else {
            let rows = active_legacy_records(backend, &intent.node).await?;
            let Some(chosen) = rows
                .iter()
                .find(|row| row.id == intent.expected_generation_id)
                .or_else(|| rows.first())
            else {
                return Err(invalid(
                    "tag guard mismatch: target node not found or does not satisfy the required tags",
                ));
            };
            chosen.tags.clone()
        };
        if !guard.matches(&current_tags) {
            return Err(invalid(
                "tag guard mismatch: target node not found or does not satisfy the required tags",
            ));
        }
    }
    let (mut body, before, needs_adoption) = if let Some(head) = &head {
        let value = read_value(&journal, &key, head).await?;
        if value.id != intent.expected_generation_id {
            return replay()
                .await?
                .ok_or_else(|| invalid("the expected generation is not the selected node's head"));
        }
        let current = project(backend, &intent.node, &value).await?;
        if current.state != MemoryState::Active {
            return replay()
                .await?
                .ok_or_else(|| invalid("only an active generation can be revised"));
        }
        (value.body, Predecessor::Managed(value.id), false)
    } else {
        let rows = active_legacy_records(backend, &intent.node).await?;
        if intent.preserve_content && rows.len() > 1 {
            return Err(invalid(
                "cannot preserve_content while adopting a multi-chunk legacy generation; supply full content to revise",
            ));
        }
        let needs_adoption = !is_one_legacy_generation(&rows);
        if !needs_adoption && rows.len() > 1 && rows[0].id != intent.expected_generation_id {
            return replay()
                .await?
                .ok_or_else(|| invalid("a legacy chunk family requires its first stored ID"));
        }
        let Some(chosen) = rows
            .iter()
            .find(|row| row.id == intent.expected_generation_id)
        else {
            return replay().await?.ok_or_else(|| {
                invalid("the expected legacy record is not active in this qualified node")
            });
        };
        (
            body_from_record(chosen),
            Predecessor::Legacy {
                chosen: chosen.id.clone(),
                retired: rows.iter().map(|record| record.id.clone()).collect(),
            },
            needs_adoption,
        )
    };
    let mut candidate = body.clone();
    apply_intent_updates(&mut candidate, &intent)?;
    candidate.validate_confidence()?;
    candidate.validate_record_semantics()?;
    let content_changed = !intent.preserve_content && body.content != candidate.content;
    let metadata_changed = candidate.tags != body.tags
        || candidate.metadata.get("heading") != body.metadata.get("heading")
        || candidate.confidence != body.confidence
        || candidate.record_kind != body.record_kind
        || candidate.evidence_ref != body.evidence_ref;
    if !content_changed && !metadata_changed && !needs_adoption {
        return Err(invalid(
            "a revision must provide different text or metadata updates",
        ));
    }
    let prepared = if requires_qualification {
        journal
            .prepared_for_request(&key, &request_id, &fingerprint)
            .await?
    } else {
        None
    };
    let (reference, value) = if let Some((id, frozen)) = prepared {
        (id.as_str().to_owned(), serde_json::from_str(&frozen)?)
    } else {
        if let Some(qualify) = qualify {
            let qualification = qualify(&intent)?;
            if qualification.trim().is_empty() {
                return Err(invalid("a qualified session revision needs a receipt"));
            }
            body.metadata
                .insert(SESSION_QUALIFICATION_METADATA_KEY.into(), qualification);
        } else if body.scope == Some(crate::MemoryScope::Session)
            && body
                .metadata
                .contains_key(SESSION_QUALIFICATION_METADATA_KEY)
        {
            return Err(invalid(
                "the replacement session text requires a new qualification receipt",
            ));
        }
        let id = projection_id(
            &intent.node,
            digest("memory-revision-projection", &(&key, &request_id))?,
        )?;
        let value = replacement_value(id, body, before, &intent)?;
        prepare(&journal, &key, &request_id, &fingerprint, &value).await?
    };
    if requires_qualification && !has_qualification(&value) {
        return Err(invalid(
            "the prepared session revision is missing its qualification receipt",
        ));
    }
    let result = journal
        .commit(
            &key,
            ControlRequest {
                expected: head.map(|head| head.id),
                request_id,
                fingerprint,
                value_ref: reference,
                recorded_at: value.body.created_at,
                visible_until: None,
            },
        )
        .await?;
    if matches!(result, ControlOutcome::Conflict { .. }) {
        return Err(invalid(
            "the memory acquired another revision; review the new head before revising",
        ));
    }
    project(backend, &intent.node, &value).await?;
    Ok(receipt(&intent.node, &intent.request_id, &value))
}

fn has_qualification(value: &RevisionValue) -> bool {
    value
        .body
        .metadata
        .get(SESSION_QUALIFICATION_METADATA_KEY)
        .is_some_and(|receipt| !receipt.trim().is_empty())
}

fn apply_intent_updates(body: &mut StoreMemory, intent: &RevisionIntent) -> MemoryResult<()> {
    if !intent.preserve_content {
        body.content.clone_from(&intent.content);
    }
    if let Some(replaced_tags) = &intent.tags {
        let mut next = Vec::new();
        for tag in replaced_tags {
            let trimmed = tag.trim();
            if !trimmed.is_empty() && !next.iter().any(|existing| existing == trimmed) {
                next.push(trimmed.to_string());
            }
        }
        body.tags = next;
    }
    if !intent.remove_tags.is_empty() {
        let removals: Vec<&str> = intent.remove_tags.iter().map(|tag| tag.trim()).collect();
        body.tags.retain(|tag| !removals.contains(&tag.as_str()));
    }
    for tag in &intent.add_tags {
        let trimmed = tag.trim();
        if !trimmed.is_empty() && !body.tags.iter().any(|existing| existing == trimmed) {
            body.tags.push(trimmed.to_string());
        }
    }
    if let Some(title) = &intent.title {
        let trimmed = title.trim();
        if trimmed.is_empty() {
            body.metadata.remove("heading");
        } else {
            body.metadata.insert("heading".into(), trimmed.to_string());
        }
    }
    if let Some(confidence) = intent.confidence {
        body.confidence = Some(confidence);
    }
    if let Some(record_kind) = intent.record_kind {
        body.record_kind = Some(record_kind);
    }
    if let Some(evidence_ref) = &intent.evidence_ref {
        let trimmed = evidence_ref.trim();
        body.evidence_ref = (!trimmed.is_empty()).then(|| trimmed.to_string());
    }
    body.validate_confidence()?;
    body.validate_record_semantics()?;
    Ok(())
}

fn projection_id(node: &QualifiedNode, logical_id: String) -> MemoryResult<MemoryId> {
    let scope = crate::ResolvedScope::for_project(node.project.as_deref().unwrap_or_default())?;
    Ok(MemoryId::new(match scope {
        Some(scope) => scope.point_digest(&logical_id)?,
        None => logical_id,
    }))
}

fn replacement_value(
    id: MemoryId,
    mut body: StoreMemory,
    before: Predecessor,
    intent: &RevisionIntent,
) -> MemoryResult<RevisionValue> {
    let was_chunked = body.metadata.contains_key("chunk_count")
        || body.metadata.contains_key("chunk_index")
        || body.metadata.contains_key("parent_node");
    body.created_at = Some(Utc::now());
    body.metadata.retain(|name, _| {
        !matches!(
            name.as_str(),
            GROUP | PHASE | "parent_node" | "chunk_index" | "chunk_count"
        ) && (!was_chunked || name.as_str() != "heading")
    });
    apply_intent_updates(&mut body, intent)?;
    crate::okf::rehome_previous_document(&mut body, &id);
    let parent = before.id();
    let version = body
        .metadata
        .get("artesian.ocf_version")
        .and_then(|value| value.parse::<u64>().ok())
        .unwrap_or(1)
        .checked_add(1)
        .ok_or_else(|| invalid("OCF entry version overflow"))?;
    body.metadata
        .insert("artesian.ocf_version".into(), version.to_string());
    body.supersedes_id = Some(parent.to_string());
    body.metadata.remove("needs_revalidation");
    body.metadata
        .insert(crate::okf::REVISION_PARENT_ID.into(), parent.to_string());
    body.relations.retain(|edge| {
        !(edge.predicate == "revision_of"
            && edge.subject == intent.node.node_id
            && edge.source_node_id == intent.node.node_id)
    });
    body.relations.push(crate::Relation::new(
        &intent.node.node_id,
        "revision_of",
        parent.as_str(),
        &intent.node.node_id,
    ));
    Ok(RevisionValue {
        id,
        before: Some(before),
        body,
        reason: intent.reason.clone(),
        evidence: intent.evidence.clone(),
    })
}

/// Recover a previously accepted promotion using its exact frozen body and evidence.
/// A caller can use an accepted historical source to resolve retries before checking
/// whether that source is still current for a new promotion.
pub async fn replay_promotion(
    backend: &dyn MemoryBackend,
    body: &StoreMemory,
    request_id: &str,
    expected_generation_id: Option<&MemoryId>,
    evidence: &PromotionEvidence,
) -> MemoryResult<Option<RevisionReceipt>> {
    let (node, fingerprint) =
        promotion_binding(body, request_id, expected_generation_id, evidence)?;
    let key = node.control_key();
    let journal = required_journal(backend)?;
    let operation = format!("promotion:{request_id}");
    let Some(accepted) = journal
        .accepted_request(&key, &operation, &fingerprint)
        .await?
    else {
        return Ok(None);
    };
    let value = read_value(&journal, &key, &accepted).await?;
    project_latest(backend, &journal, &node, &key).await?;
    Ok(Some(receipt(&node, request_id, &value)))
}

/// Promote a fact whose evidence was already verified by the governing caller.
/// An absent expected generation permits creation. An explicit expected
/// generation permits revision of exactly that current destination.
pub async fn promote(
    backend: &dyn MemoryBackend,
    mut body: StoreMemory,
    request_id: &str,
    expected_generation_id: Option<MemoryId>,
    evidence: PromotionEvidence,
) -> MemoryResult<RevisionReceipt> {
    let (node, fingerprint) = promotion_binding(
        &body,
        request_id,
        expected_generation_id.as_ref(),
        &evidence,
    )?;
    let operation = format!("promotion:{request_id}");
    if let Some(expected_generation_id) = expected_generation_id {
        return revise_request(
            backend,
            RevisionIntent {
                node,
                expected_generation_id,
                request_id: request_id.into(),
                content: body.content,
                preserve_content: false,
                reason: Some("promoted from accepted working state".into()),
                evidence: Some(evidence),
                tag_guard: None,
                tags: None,
                add_tags: Vec::new(),
                remove_tags: Vec::new(),
                title: None,
                confidence: None,
                record_kind: None,
                evidence_ref: None,
            },
            operation,
            fingerprint,
            None,
        )
        .await;
    }
    let journal = writable_journal(backend).await?;
    let key = node.control_key();
    if let Some(accepted) = journal
        .accepted_request(&key, &operation, &fingerprint)
        .await?
    {
        let value = read_value(&journal, &key, &accepted).await?;
        project_latest(backend, &journal, &node, &key).await?;
        return Ok(receipt(&node, request_id, &value));
    }
    if journal.head(&key).await?.is_some() || !current_legacy(backend, &node).await?.is_empty() {
        return replay_promotion(backend, &body, request_id, None, &evidence)
            .await?
            .ok_or_else(|| invalid("the promotion destination already has a current memory"));
    }
    body.created_at = Some(Utc::now());
    let value = RevisionValue {
        id: projection_id(
            &node,
            digest("memory-promotion-create", &(&key, &operation))?,
        )?,
        before: None,
        body,
        reason: Some("promoted from accepted working state".into()),
        evidence: Some(evidence),
    };
    let (reference, value) = prepare(&journal, &key, &operation, &fingerprint, &value).await?;
    let result = journal
        .commit(
            &key,
            ControlRequest {
                expected: None,
                request_id: operation,
                fingerprint,
                value_ref: reference,
                recorded_at: value.body.created_at,
                visible_until: None,
            },
        )
        .await?;
    if matches!(result, ControlOutcome::Conflict { .. }) {
        return Err(invalid(
            "the promotion destination acquired another current memory",
        ));
    }
    project(backend, &node, &value).await?;
    Ok(receipt(&node, request_id, &value))
}

fn promotion_binding(
    body: &StoreMemory,
    request_id: &str,
    expected: Option<&MemoryId>,
    evidence: &PromotionEvidence,
) -> MemoryResult<(QualifiedNode, String)> {
    let node = QualifiedNode::from_store(body)
        .ok_or_else(|| invalid("a promotion requires an exact destination node"))?;
    if request_id.trim().is_empty()
        || body.content.trim().is_empty()
        || expected.is_some_and(|id| id.as_str().trim().is_empty())
    {
        return Err(invalid(
            "a promotion requires a request ID and destination text",
        ));
    }
    evidence.validate()?;
    body.validate_confidence()?;
    body.validate_record_semantics()?;
    let mut frozen = body.clone();
    frozen.created_at = None;
    Ok((
        node,
        digest(
            "memory-promotion-intent",
            &(request_id, expected, evidence, frozen),
        )?,
    ))
}

async fn project_latest(
    backend: &dyn MemoryBackend,
    journal: &ControlJournal,
    node: &QualifiedNode,
    key: &ControlKey,
) -> MemoryResult<()> {
    let current = journal
        .head(key)
        .await?
        .ok_or_else(|| invalid("the accepted revision has no current head"))?;
    project(backend, node, &read_value(journal, key, &current).await?).await?;
    Ok(())
}

/// Return accepted history for exactly the selected logical node, newest first.
/// Legacy chunked history returns its retained fragments.
pub async fn history(
    backend: &dyn MemoryBackend,
    node: &QualifiedNode,
    limit: usize,
) -> MemoryResult<Vec<HistoryValue>> {
    history_guarded(backend, node, limit, None).await
}

/// Return accepted history for the selected node after verifying any fail-closed `tag_guard`.
pub async fn history_guarded(
    backend: &dyn MemoryBackend,
    node: &QualifiedNode,
    limit: usize,
    tag_guard: Option<&super::TagGuard>,
) -> MemoryResult<Vec<HistoryValue>> {
    let active_guard = tag_guard.filter(|guard| !guard.is_empty());
    if limit == 0 && active_guard.is_none() {
        return Ok(Vec::new());
    }
    let journal = required_journal(backend)?;
    let key = node.control_key();
    if let Some(guard) = active_guard {
        if let Some(head) = journal.head(&key).await? {
            let value = read_value(&journal, &key, &head).await?;
            if !guard.matches(&value.body.tags) {
                return Err(invalid(
                    "tag guard mismatch: target node not found or does not satisfy the required tags",
                ));
            }
        } else {
            let records = active_legacy_records(backend, node).await?;
            let Some(chosen) = records.first() else {
                return Err(invalid(
                    "tag guard mismatch: target node not found or does not satisfy the required tags",
                ));
            };
            if !guard.matches(&chosen.tags) {
                return Err(invalid(
                    "tag guard mismatch: target node not found or does not satisfy the required tags",
                ));
            }
        }
    }
    if limit == 0 {
        return Ok(Vec::new());
    }
    let accepted = journal.history(&key, limit).await?;
    if accepted.is_empty() {
        let records = active_legacy_records(backend, node).await?;
        return Ok((!records.is_empty())
            .then_some(HistoryValue::Legacy {
                adopted_predecessor_id: None,
                records,
            })
            .into_iter()
            .collect());
    }
    let mut values = Vec::new();
    let mut legacy = None;
    for generation in accepted {
        let value = read_value(&journal, &key, &generation).await?;
        let predecessor_id = value.before.as_ref().map(Predecessor::id).cloned();
        if let Some(Predecessor::Legacy { chosen, retired }) = value.before {
            legacy = Some((chosen, retired));
        }
        values.push(HistoryValue::Revision {
            generation_id: value.id,
            predecessor_id,
            recorded_at: generation.request.recorded_at,
            body: Box::new(value.body),
            reason: value.reason,
            evidence: value.evidence,
        });
    }
    if let Some((chosen, ids)) = legacy
        && values.len() < limit
    {
        let records = backend
            .revision_records(node.clone())
            .await?
            .into_iter()
            .filter(|record| ids.contains(&record.id))
            .collect();
        values.push(HistoryValue::Legacy {
            adopted_predecessor_id: Some(chosen),
            records,
        });
    }
    Ok(values)
}

fn required_journal(backend: &dyn MemoryBackend) -> MemoryResult<ControlJournal> {
    backend
        .control_journal()
        .ok_or_else(|| invalid("this backend does not support explicit revisions"))
}

async fn writable_journal(backend: &dyn MemoryBackend) -> MemoryResult<ControlJournal> {
    backend
        .control_journal_for_write()
        .await?
        .ok_or_else(|| invalid("this backend does not support explicit revisions"))
}

async fn prepare(
    journal: &ControlJournal,
    key: &ControlKey,
    request_id: &str,
    fingerprint: &str,
    value: &RevisionValue,
) -> MemoryResult<(String, RevisionValue)> {
    let read = || journal.prepared_for_request(key, request_id, fingerprint);
    if let Some((id, existing)) = read().await? {
        return Ok((id.as_str().to_owned(), serde_json::from_str(&existing)?));
    }
    let body = serde_json::to_string(value)?;
    match journal
        .prepare_once(key, request_id, fingerprint, &body)
        .await
    {
        Ok(id) => Ok((id.as_str().to_owned(), value.clone())),
        Err(error) => match read().await? {
            Some((id, existing)) => Ok((id.as_str().to_owned(), serde_json::from_str(&existing)?)),
            None => Err(error),
        },
    }
}

async fn read_value(
    journal: &ControlJournal,
    key: &ControlKey,
    generation: &ControlGeneration,
) -> MemoryResult<RevisionValue> {
    Ok(serde_json::from_str(
        &journal.read_prepared(key, &generation.request).await?,
    )?)
}

async fn project(
    backend: &dyn MemoryBackend,
    node: &QualifiedNode,
    value: &RevisionValue,
) -> MemoryResult<MemoryRecord> {
    #[cfg(feature = "vector")]
    if is_retracted_record_metadata(&value.body.metadata) {
        let mut ids = Vec::new();
        if let Some(previous) = &value.before {
            match previous {
                Predecessor::Legacy { retired, .. } => ids.extend(retired.iter().cloned()),
                Predecessor::Managed(id) => {
                    for record in backend.revision_records(node.clone()).await? {
                        if record
                            .metadata
                            .get(GROUP)
                            .is_some_and(|group| group == id.as_str())
                        {
                            ids.push(record.id);
                        }
                    }
                }
            }
        }
        let existing_records = backend.revision_records(node.clone()).await?;
        for record in &existing_records {
            if record.state == MemoryState::Active && !ids.contains(&record.id) {
                ids.push(record.id.clone());
            }
        }
        let sources = backend
            .transition_revision(node.clone(), ids, ProjectionChange::Retract)
            .await?;
        backend.invalidate_derivations(sources.clone()).await?;
        let mut representative = sources
            .into_iter()
            .next()
            .or_else(|| existing_records.into_iter().next())
            .ok_or_else(|| invalid("retracted revision projection has no readable record"))?;
        representative.state = MemoryState::Retracted;
        representative.metadata.insert(
            crate::v2_ext::LIFECYCLE_STATE_METADATA_KEY.into(),
            crate::v2_ext::LifecycleState::Retracted.as_str().into(),
        );
        representative.node_id = node.node_id.clone();
        representative.content.clone_from(&value.body.content);
        return Ok(representative);
    }
    let stage = backend
        .stage_revision(value.id.clone(), value.body.clone())
        .await?;
    if let Some(previous) = &value.before {
        let ids = match previous {
            Predecessor::Legacy { retired, .. } => retired.clone(),
            Predecessor::Managed(id) => backend
                .revision_records(node.clone())
                .await?
                .into_iter()
                .filter(|record| {
                    record
                        .metadata
                        .get(GROUP)
                        .is_some_and(|group| group == id.as_str())
                })
                .map(|record| record.id)
                .collect(),
        };
        let sources = backend
            .transition_revision(node.clone(), ids, ProjectionChange::Retire)
            .await?;
        backend.invalidate_derivations(sources).await?;
    }
    let ids = stage.iter().map(|record| record.id.clone()).collect();
    let mut records = backend
        .transition_revision(node.clone(), ids, ProjectionChange::Activate)
        .await?;
    records.sort_by_key(chunk_index);
    let mut representative = records
        .into_iter()
        .next()
        .ok_or_else(|| invalid("revision projection has no readable record"))?;
    representative.id = value.id.clone();
    representative.node_id = node.node_id.clone();
    representative.content.clone_from(&value.body.content);
    Ok(representative)
}

async fn current_legacy(
    backend: &dyn MemoryBackend,
    node: &QualifiedNode,
) -> MemoryResult<Vec<MemoryRecord>> {
    let rows = active_legacy_records(backend, node).await?;
    if !is_one_legacy_generation(&rows) {
        return Err(invalid(
            "active legacy memory generations are ambiguous or incomplete; read history and explicitly revise from a stored predecessor ID",
        ));
    }
    Ok(rows)
}

async fn active_legacy_records(
    backend: &dyn MemoryBackend,
    node: &QualifiedNode,
) -> MemoryResult<Vec<MemoryRecord>> {
    let mut rows: Vec<_> = backend
        .revision_records(node.clone())
        .await?
        .into_iter()
        .filter(|record| record.state == MemoryState::Active && !is_staged(record))
        .collect();
    rows.sort_by(|a, b| {
        chunk_index(a)
            .cmp(&chunk_index(b))
            .then_with(|| a.id.cmp(&b.id))
    });
    Ok(rows)
}

fn is_one_legacy_generation(rows: &[MemoryRecord]) -> bool {
    (rows.len() <= 1
        && rows
            .iter()
            .all(|row| !row.metadata.contains_key("chunk_count")))
        || rows.iter().enumerate().all(|(index, record)| {
            record
                .metadata
                .get("chunk_count")
                .and_then(|value| value.parse::<usize>().ok())
                == Some(rows.len())
                && record.created_at == rows[0].created_at
                && record
                    .metadata
                    .get("chunk_index")
                    .and_then(|value| value.parse::<usize>().ok())
                    == Some(index + 1)
        })
}

fn chunk_index(record: &MemoryRecord) -> usize {
    record
        .metadata
        .get("chunk_index")
        .and_then(|value| value.parse().ok())
        .unwrap_or_default()
}

fn body_from_record(record: &MemoryRecord) -> StoreMemory {
    StoreMemory {
        content: record.content.clone(),
        tags: record.tags.clone(),
        metadata: record.metadata.clone(),
        tier: record.tier,
        node_id: Some(
            record
                .metadata
                .get("parent_node")
                .unwrap_or(&record.node_id)
                .clone(),
        ),
        created_at: Some(record.created_at),
        scope: record.scope,
        agent_id: record.agent_id.clone(),
        session_id: record.session_id.clone(),
        task_id: record.task_id.clone(),
        user_id: record.user_id.clone(),
        project: record.project.clone(),
        source: record.source.clone(),
        author_id: record.author_id.clone(),
        confidence: record.confidence,
        record_kind: record.record_kind,
        evidence_ref: record.evidence_ref.clone(),
        supersedes_id: record.supersedes_id.clone(),
        relations: record.relations.clone(),
    }
}

fn receipt(node: &QualifiedNode, request_id: &str, value: &RevisionValue) -> RevisionReceipt {
    RevisionReceipt {
        request_id: request_id.into(),
        generation_id: value.id.clone(),
        predecessor_id: value.before.as_ref().map(Predecessor::id).cloned(),
        node: node.clone(),
    }
}

fn revision_required(current: &MemoryId) -> MemoryError {
    MemoryError::InvalidFile(format!(
        "this node already has different text; explicitly revise current generation {current}"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FilesBackend, MemoryQuery, OkfBackend};
    use artesian_test_support::TempDir;

    #[cfg(feature = "vector")]
    struct FixtureEmbedder;

    #[cfg(feature = "vector")]
    impl crate::TextEmbedder for FixtureEmbedder {
        fn embed_query(&self, _: &str) -> MemoryResult<Vec<f32>> {
            Ok(vec![1.0, 0.0, 0.0])
        }

        fn embed_passage(&self, _: &str) -> MemoryResult<Vec<f32>> {
            Ok(vec![1.0, 0.0, 0.0])
        }
    }

    #[cfg(feature = "vector")]
    fn configured<V: crate::VectorStore>(
        store: V,
        collection: &str,
    ) -> crate::VectorMemoryBackend<V> {
        let mut config = crate::VectorMemoryConfig::new(collection);
        config.dimensions = 3;
        config.embedding_model = "synthetic-explicit-revision".into();
        crate::VectorMemoryBackend::with_embedder(
            store,
            config,
            std::sync::Arc::new(FixtureEmbedder),
        )
        .unwrap()
    }

    fn write(content: &str, project: &str) -> StoreMemory {
        let mut memory = StoreMemory::atom(content);
        memory.node_id = Some("fixture-procedure".into());
        memory.project = Some(project.into());
        memory.user_id = Some("owner".into());
        memory
    }

    async fn contract(backend: &dyn MemoryBackend) {
        let initial = write("alpha retained original", "synthetic-project");
        let other = write("independent owner copy", "other-project");
        let node = QualifiedNode::from_store(&initial).unwrap();
        let first = store_canonical(backend, initial.clone()).await.unwrap();
        assert_eq!(
            store_canonical(backend, initial.clone()).await.unwrap().id,
            first.id
        );
        let outside = store_canonical(backend, other).await.unwrap();
        assert!(
            store_canonical(
                backend,
                write("implicit conflicting text", "synthetic-project")
            )
            .await
            .is_err()
        );
        let intent = RevisionIntent {
            node: node.clone(),
            expected_generation_id: first.id.clone(),
            request_id: "explicit-first".into(),
            content: "beta canonical replacement".into(),
            preserve_content: false,
            reason: Some("correct synthetic test procedure".into()),
            evidence: None,
            tag_guard: None,
            tags: None,
            add_tags: Vec::new(),
            remove_tags: Vec::new(),
            title: None,
            confidence: None,
            record_kind: None,
            evidence_ref: None,
        };
        let (first_writer, duplicate_writer) = tokio::join!(
            Box::pin(revise(backend, intent.clone())),
            Box::pin(revise(backend, intent.clone())),
        );
        let accepted = first_writer.unwrap();
        assert_eq!(duplicate_writer.unwrap(), accepted);
        assert_eq!(accepted.predecessor_id, Some(first.id.clone()));
        assert_ne!(accepted.generation_id, first.id);
        assert_eq!(revise(backend, intent.clone()).await.unwrap(), accepted);
        assert!(
            revise(
                backend,
                RevisionIntent {
                    request_id: "stale".into(),
                    ..intent.clone()
                }
            )
            .await
            .is_err()
        );
        assert!(
            revise(
                backend,
                RevisionIntent {
                    content: "changed request binding".into(),
                    ..intent.clone()
                }
            )
            .await
            .is_err()
        );

        let mut node_query = MemoryQuery::new("").with_limit(10);
        node_query.node_id = Some(node.node_id.clone());
        node_query.project.clone_from(&node.project);
        node_query.user_id.clone_from(&node.user_id);
        let hits = backend.find(node_query).await.unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].record.id, accepted.generation_id);
        assert_eq!(hits[0].record.content, intent.content);
        assert_eq!(
            hits[0].record.metadata[crate::okf::REVISION_PARENT_ID],
            first.id.as_str()
        );
        assert_eq!(
            store_canonical(backend, write(&intent.content, "synthetic-project"))
                .await
                .unwrap()
                .id,
            accepted.generation_id
        );
        let mut caller_metadata = write(&intent.content, "synthetic-project");
        caller_metadata
            .metadata
            .insert(crate::okf::REVISION_PARENT_ID.into(), first.id.to_string());
        assert!(store_canonical(backend, caller_metadata).await.is_err());
        assert!(store_canonical(backend, initial).await.is_err());
        assert_eq!(
            backend
                .get_node(outside.id.as_str())
                .await
                .unwrap()
                .unwrap()
                .content,
            "independent owner copy"
        );
        let records = backend.revision_records(node.clone()).await.unwrap();
        assert_eq!(
            records
                .iter()
                .filter(|record| record.state == MemoryState::Active)
                .count(),
            1
        );
        assert_eq!(
            records
                .iter()
                .find(|record| record.id == first.id)
                .unwrap()
                .state,
            MemoryState::Archived
        );
        let history = history(backend, &node, 10).await.unwrap();
        assert!(
            matches!(history.as_slice(), [HistoryValue::Revision { body: newest, .. }, HistoryValue::Revision { body: oldest, .. }]
            if newest.content == "beta canonical replacement" && oldest.content == "alpha retained original")
        );

        let (one, two) = tokio::join!(
            Box::pin(revise(
                backend,
                RevisionIntent {
                    expected_generation_id: accepted.generation_id.clone(),
                    request_id: "concurrent-a".into(),
                    content: "concurrent candidate A".into(),
                    ..intent.clone()
                }
            )),
            Box::pin(revise(
                backend,
                RevisionIntent {
                    expected_generation_id: accepted.generation_id.clone(),
                    request_id: "concurrent-b".into(),
                    content: "concurrent candidate B".into(),
                    ..intent.clone()
                }
            )),
        );
        assert_ne!(one.is_ok(), two.is_ok());
        assert_eq!(revise(backend, intent).await.unwrap(), accepted);
        let records = backend.revision_records(node.clone()).await.unwrap();
        assert_eq!(
            records
                .iter()
                .filter(|record| record.state == MemoryState::Active)
                .count(),
            1
        );
        assert_eq!(history_shape(backend, &node).await, 3);
    }

    async fn history_shape(backend: &dyn MemoryBackend, node: &QualifiedNode) -> usize {
        super::history(backend, node, 10).await.unwrap().len()
    }

    #[tokio::test]
    async fn files_and_okf_preserve_exact_revision_history_and_head() {
        let files = TempDir::new("governed-revision-files");
        contract(&FilesBackend::new(files.path())).await;
        let okf = TempDir::new("governed-revision-okf");
        contract(&OkfBackend::new(okf.path())).await;
    }

    #[tokio::test]
    async fn ordinary_session_retry_keeps_first_qualification_and_checks_caller_metadata() {
        let files = TempDir::new("ordinary-session-qualification");
        let backend = FilesBackend::new(files.path());
        let mut original = write("Qualified fixture fact.", "synthetic-session");
        original.scope = Some(crate::MemoryScope::Session);
        original.session_id = Some("fixture-session".into());
        original.tags = vec!["original-tag".into()];
        original.metadata.insert(
            SESSION_QUALIFICATION_METADATA_KEY.into(),
            "original server receipt".into(),
        );
        let node = QualifiedNode::from_store(&original).unwrap();
        let stored = store_canonical(&backend, original.clone()).await.unwrap();
        let mut retry = original;
        retry.metadata.insert(
            SESSION_QUALIFICATION_METADATA_KEY.into(),
            "new server receipt".into(),
        );
        let repeated = store_canonical(&backend, retry.clone()).await.unwrap();
        assert_eq!(stored.id, repeated.id);
        assert_eq!(
            repeated.metadata[SESSION_QUALIFICATION_METADATA_KEY],
            "original server receipt"
        );
        retry.tags.push("changed-tag".into());
        assert!(store_canonical(&backend, retry).await.is_err());

        let edit = RevisionIntent {
            node: node.clone(),
            expected_generation_id: stored.id,
            request_id: "qualified-session-revision".into(),
            content: "Replacement session fact, separately qualified.".into(),
            preserve_content: false,
            reason: None,
            evidence: None,
            tag_guard: None,
            tags: None,
            add_tags: Vec::new(),
            remove_tags: Vec::new(),
            title: None,
            confidence: None,
            record_kind: None,
            evidence_ref: None,
        };
        assert!(revise(&backend, edit.clone()).await.is_err());
        let accepted =
            revise_qualified(&backend, edit.clone(), |_| Ok("replacement receipt".into()))
                .await
                .unwrap();
        assert_eq!(
            revise_qualified(&backend, edit.clone(), |_| panic!(
                "accepted retry requalified"
            ))
            .await
            .unwrap(),
            accepted
        );
        assert_eq!(revise(&backend, edit.clone()).await.unwrap(), accepted);
        let versions = history(&backend, &node, 10).await.unwrap();
        let [
            HistoryValue::Revision { body: latest, .. },
            HistoryValue::Revision { body: prior, .. },
        ] = versions.as_slice()
        else {
            panic!("two accepted revisions expected")
        };
        assert_eq!(
            latest.metadata[SESSION_QUALIFICATION_METADATA_KEY],
            "replacement receipt"
        );
        assert_eq!(
            prior.metadata[SESSION_QUALIFICATION_METADATA_KEY],
            "original server receipt"
        );

        let prepared_edit = RevisionIntent {
            expected_generation_id: accepted.generation_id.clone(),
            request_id: "prepared-session-revision".into(),
            content: "Text prepared before interruption.".into(),
            ..edit
        };
        let journal = required_journal(&backend).unwrap();
        let key = node.control_key();
        let request = "revision:prepared-session-revision";
        let mut prepared_body = latest.as_ref().clone();
        prepared_body.metadata.insert(
            SESSION_QUALIFICATION_METADATA_KEY.into(),
            "frozen preparation receipt".into(),
        );
        let value = replacement_value(
            MemoryId::new(digest("memory-revision-projection", &(&key, request)).unwrap()),
            prepared_body,
            Predecessor::Managed(accepted.generation_id),
            &prepared_edit,
        )
        .unwrap();
        prepare(
            &journal,
            &key,
            request,
            &prepared_edit.fingerprint().unwrap(),
            &value,
        )
        .await
        .unwrap();
        let resumed = revise_qualified(&backend, prepared_edit, |_| {
            panic!("prepared retry requalified")
        })
        .await
        .unwrap();
        assert_eq!(resumed.generation_id, value.id);
        let current = backend.get_node(value.id.as_str()).await.unwrap().unwrap();
        assert_eq!(
            current.metadata[SESSION_QUALIFICATION_METADATA_KEY],
            "frozen preparation receipt"
        );
    }

    #[tokio::test]
    async fn explicit_legacy_adoption_archives_siblings_and_preserves_the_chosen_predecessor() {
        let root = TempDir::new("governed-adopt-legacy");
        let backend = FilesBackend::new(root.path());
        let a = write("First older version", "synthetic-project")
            .with_record_kind(crate::RecordKind::Record)
            .with_evidence_ref("first#1")
            .with_supersedes_id("before-first");
        let b = write("Second older version", "synthetic-project")
            .with_record_kind(crate::RecordKind::Record)
            .with_evidence_ref("second#1")
            .with_supersedes_id("before-second");
        let outside = backend
            .store(write("Another owner stays active", "outside"))
            .await
            .unwrap();
        let node = QualifiedNode::from_store(&a).unwrap();
        let first = backend.store(a.clone()).await.unwrap();
        let second = backend.store(b.clone()).await.unwrap();
        assert!(store_canonical(&backend, a.clone()).await.is_err());
        let initial_history = history(&backend, &node, 10).await.unwrap();
        assert!(
            matches!(initial_history.as_slice(), [HistoryValue::Legacy { adopted_predecessor_id: None, records }] if records.len() == 2)
        );
        let propose =
            |predecessor: &MemoryId, body: &StoreMemory, request_id: &str| RevisionIntent {
                node: node.clone(),
                expected_generation_id: predecessor.clone(),
                request_id: request_id.into(),
                content: body.content.clone(),
                preserve_content: false,
                reason: None,
                evidence: None,
                tag_guard: None,
                tags: None,
                add_tags: Vec::new(),
                remove_tags: Vec::new(),
                title: None,
                confidence: None,
                record_kind: None,
                evidence_ref: None,
            };
        assert!(
            revise(&backend, propose(&outside.id, &a, "foreign"))
                .await
                .is_err()
        );
        let (one, two) = tokio::join!(
            revise(&backend, propose(&first.id, &a, "choose-first")),
            revise(&backend, propose(&second.id, &b, "choose-second")),
        );
        assert_ne!(one.is_ok(), two.is_ok());
        let accepted = one.or(two).unwrap();
        assert_ne!(accepted.generation_id, first.id);
        assert_ne!(accepted.generation_id, second.id);
        let history = history(&backend, &node, 10).await.unwrap();
        assert!(matches!(history.as_slice(), [HistoryValue::Revision { .. },
            HistoryValue::Legacy { adopted_predecessor_id, records }]
            if adopted_predecessor_id == &accepted.predecessor_id
                && records.len() == 2 && records.iter().all(|row| row.state == MemoryState::Archived)));
        let mut query = MemoryQuery::new("").with_limit(10);
        query.node_id = Some(node.node_id.clone());
        query.user_id.clone_from(&node.user_id);
        query.project.clone_from(&node.project);
        let hits = backend.find(query).await.unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].record.id, accepted.generation_id);
        let predecessor = if accepted.predecessor_id.as_ref() == Some(&first.id) {
            first
        } else {
            second
        };
        assert_eq!(hits[0].record.record_kind, predecessor.record_kind);
        assert_eq!(hits[0].record.evidence_ref, predecessor.evidence_ref);
        assert_eq!(
            hits[0].record.supersedes_id.as_deref(),
            Some(predecessor.id.as_str())
        );
        assert_eq!(
            backend
                .get_node(outside.id.as_str())
                .await
                .unwrap()
                .unwrap()
                .state,
            MemoryState::Active
        );
    }

    #[tokio::test]
    async fn governed_promotion_replays_after_source_progress_and_binds_the_original_intent() {
        let root = TempDir::new("governed-promotion-replay");
        let backend = FilesBackend::new(root.path());
        let journal = backend.control_journal().unwrap();
        let source_key = ControlKey {
            kind: crate::control::ControlKind::SessionWorkingState,
            owner: crate::control::ControlOwner {
                project: Some("synthetic-project".into()),
                scope: Some(crate::MemoryScope::Session),
                ..Default::default()
            },
            logical_key: "fixture-checkpoint".into(),
        };
        let source_write = |request: &str, expected| ControlRequest {
            expected,
            request_id: request.into(),
            fingerprint: format!("digest-{request}"),
            value_ref: format!("fixture-{request}"),
            recorded_at: None,
            visible_until: None,
        };
        let ControlOutcome::Committed(source) = journal
            .commit(&source_key, source_write("source-a", None))
            .await
            .unwrap()
        else {
            panic!("fixture source did not commit");
        };
        let evidence = PromotionEvidence {
            checkpoint_id: source_key.logical_key.clone(),
            checkpoint_revision: source.id.as_str().into(),
            qualification_receipt: "fixture-admission-a".into(),
        };
        let body = write("First admitted fixture fact.", "synthetic-project");
        assert!(
            replay_promotion(&backend, &body, "promotion-a", None, &evidence)
                .await
                .unwrap()
                .is_none()
        );
        let (first, duplicate) = tokio::join!(
            promote(
                &backend,
                body.clone(),
                "promotion-a",
                None,
                evidence.clone()
            ),
            promote(
                &backend,
                body.clone(),
                "promotion-a",
                None,
                evidence.clone()
            ),
        );
        let first = first.unwrap();
        assert_eq!(duplicate.unwrap(), first);

        let ControlOutcome::Committed(advanced) = journal
            .commit(&source_key, source_write("source-b", Some(source.id)))
            .await
            .unwrap()
        else {
            panic!("fixture source did not advance")
        };
        assert_ne!(advanced.id.as_str(), evidence.checkpoint_revision);
        assert_eq!(
            replay_promotion(&backend, &body, "promotion-a", None, &evidence)
                .await
                .unwrap(),
            Some(first.clone())
        );
        let mut changed = body.clone();
        changed.tags.push("changed-intent".into());
        assert!(
            replay_promotion(&backend, &changed, "promotion-a", None, &evidence)
                .await
                .is_err()
        );
        changed.content = "Different destination text.".into();
        assert!(
            promote(
                &backend,
                changed.clone(),
                "promotion-a",
                None,
                evidence.clone()
            )
            .await
            .is_err()
        );
        let next_evidence = PromotionEvidence {
            checkpoint_revision: advanced.id.as_str().into(),
            qualification_receipt: "fixture-admission-b".into(),
            ..evidence.clone()
        };
        assert!(
            replay_promotion(&backend, &body, "promotion-a", None, &next_evidence)
                .await
                .is_err()
        );
        let latest = promote(
            &backend,
            changed,
            "promotion-b",
            Some(first.generation_id.clone()),
            next_evidence,
        )
        .await
        .unwrap();
        assert_eq!(latest.predecessor_id, Some(first.generation_id.clone()));
        assert_eq!(
            replay_promotion(&backend, &body, "promotion-a", None, &evidence)
                .await
                .unwrap(),
            Some(first)
        );
        assert_eq!(
            backend
                .get_node("fixture-procedure")
                .await
                .unwrap()
                .unwrap()
                .id,
            latest.generation_id
        );
    }

    #[cfg(feature = "qdrant-edge")]
    #[tokio::test]
    async fn qdrant_edge_preserves_exact_revision_history_and_head() {
        let tmp = TempDir::new("governed-revision-edge");
        let store =
            crate::QdrantEdgeVectorStore::new(crate::QdrantEdgeVectorStoreConfig::new(tmp.path()));
        let backend = configured(store, "fixture");
        let initial = write("previously absent", "synthetic-project");
        assert!(
            super::history(&backend, &QualifiedNode::from_store(&initial).unwrap(), 10)
                .await
                .unwrap()
                .is_empty()
        );
        contract(&backend).await;
    }

    #[cfg(feature = "sqlite-vec")]
    #[tokio::test]
    async fn sqlite_preserves_exact_revision_history_and_head() {
        let tmp = TempDir::new("governed-revision-sqlite");
        let store = crate::SqliteVecVectorStore::open(crate::SqliteVecVectorStoreConfig::new(
            tmp.join("synthetic.sqlite3"),
        ))
        .unwrap();
        let backend = configured(store, "fixture");
        let initial = write("previously absent", "synthetic-project");
        assert!(
            super::history(&backend, &QualifiedNode::from_store(&initial).unwrap(), 10)
                .await
                .unwrap()
                .is_empty()
        );
        contract(&backend).await;
    }

    #[cfg(feature = "qdrant")]
    #[tokio::test]
    #[ignore = "requires QDRANT_URL pointing to a disposable server"]
    async fn live_qdrant_explicit_revisions_preserve_latest_and_history() {
        use crate::{VectorCollectionAdmin, VectorStore};
        let mut config = crate::QdrantVectorStoreConfig::new(std::env::var("QDRANT_URL").unwrap());
        config.rest_url = std::env::var("QDRANT_REST_URL").ok();
        config.api_key = std::env::var("QDRANT_API_KEY").ok();
        let store = crate::QdrantVectorStore::connect(config).unwrap();
        let collection = format!(
            "artesian_revision_{}_{}",
            std::process::id(),
            Utc::now().timestamp_micros()
        );
        let backend = configured(&store, &collection);
        let initial = write("previously absent", "synthetic-project");
        assert!(
            super::history(&backend, &QualifiedNode::from_store(&initial).unwrap(), 10)
                .await
                .unwrap()
                .is_empty()
        );
        assert!(!store.client().collection_exists(&collection).await.unwrap());
        contract(&backend).await;

        let mut first_body =
            StoreMemory::atom("Fixture paragraph alpha stays stable.\n\n".repeat(300));
        first_body.node_id = Some("long-revision".into());
        first_body.project = Some("synthetic-project".into());
        let source = store_canonical(&backend, first_body.clone()).await.unwrap();
        let node = QualifiedNode::from_store(&first_body).unwrap();
        let before = backend.revision_records(node.clone()).await.unwrap();
        assert!(before.len() > 1);
        let mut after_body = first_body.content;
        after_body.push_str("Latest terminal sentence beta.\n");
        let updated = revise(
            &backend,
            RevisionIntent {
                node: node.clone(),
                expected_generation_id: source.id.clone(),
                request_id: "long-checkpoint".into(),
                content: after_body.clone(),
                preserve_content: false,
                reason: None,
                evidence: None,
                tag_guard: None,
                tags: None,
                add_tags: Vec::new(),
                remove_tags: Vec::new(),
                title: None,
                confidence: None,
                record_kind: None,
                evidence_ref: None,
            },
        )
        .await
        .unwrap();
        let rows = backend.revision_records(node.clone()).await.unwrap();
        assert!(rows.iter().all(|row| !row.metadata.contains_key(PHASE)));
        let active: Vec<_> = rows
            .iter()
            .filter(|row| row.state == MemoryState::Active)
            .collect();
        assert!(active.len() > 1);
        assert!(
            active
                .iter()
                .all(|row| row.metadata[GROUP] == updated.generation_id.as_str())
        );
        assert!(
            before
                .iter()
                .all(|old| !active.iter().any(|row| row.id == old.id))
        );
        assert!(
            matches!(super::history(&backend, &node, 10).await.unwrap().first(),
            Some(HistoryValue::Revision { body, .. }) if body.content == after_body)
        );

        let mut pending = StoreMemory::atom("Staged text must stay unavailable.");
        pending.node_id = Some(node.node_id.clone());
        pending.project = node.project.clone();
        let generation = MemoryId::new(node.node_id.clone());
        backend
            .stage_revision(generation.clone(), pending)
            .await
            .unwrap();
        let mut staged = store
            .get(&collection, generation.as_str())
            .await
            .unwrap()
            .unwrap();
        staged.vector = vec![1.0, 0.0, 0.0];
        staged.payload["state"] = serde_json::json!("active");
        store.upsert(&collection, vec![staged]).await.unwrap();
        let current = backend.get_node(&node.node_id).await.unwrap().unwrap();
        assert_eq!(current.metadata[GROUP], updated.generation_id.as_str());
        assert!(!current.content.contains("Staged text"));
        let mut query = MemoryQuery::new("").with_limit(10);
        query.node_id = Some(node.node_id.clone());
        query.project = node.project.clone();
        let hits = backend.find(query).await.unwrap();
        assert!(!hits.is_empty());
        assert!(
            hits.iter()
                .all(|hit| hit.record.metadata[GROUP] == updated.generation_id.as_str())
        );
        let unattached = write("Unaccepted legacy shadow.", "fresh-project");
        let unattached_node = QualifiedNode::from_store(&unattached).unwrap();
        let unattached_id = MemoryId::new("unaccepted-fresh-shadow");
        backend
            .stage_revision(unattached_id.clone(), unattached)
            .await
            .unwrap();
        let mut shadow = store
            .get(&collection, unattached_id.as_str())
            .await
            .unwrap()
            .unwrap();
        shadow.vector = vec![1.0, 0.0, 0.0];
        shadow.payload["state"] = serde_json::json!("active");
        store.upsert(&collection, vec![shadow]).await.unwrap();
        assert!(
            backend
                .get_node(unattached_id.as_str())
                .await
                .unwrap()
                .is_none()
        );
        assert!(
            super::history(&backend, &unattached_node, 10)
                .await
                .unwrap()
                .is_empty()
        );

        let legacy = write(
            &"An older complete procedure written in multiple chunks.\n\n".repeat(300),
            "legacy-chunks",
        );
        let legacy_node = QualifiedNode::from_store(&legacy).unwrap();
        let lead = backend.store(legacy).await.unwrap();
        let legacy_rows = active_legacy_records(&backend, &legacy_node).await.unwrap();
        assert!(legacy_rows.len() > 1);
        assert_eq!(legacy_rows[0].id, lead.id);
        let edit = RevisionIntent {
            node: legacy_node,
            expected_generation_id: legacy_rows[1].id.clone(),
            request_id: "complete-chunk-family".into(),
            content: "Keep one complete revised procedure.".into(),
            preserve_content: false,
            reason: None,
            evidence: None,
            tag_guard: None,
            tags: None,
            add_tags: Vec::new(),
            remove_tags: Vec::new(),
            title: None,
            confidence: None,
            record_kind: None,
            evidence_ref: None,
        };
        assert!(revise(&backend, edit.clone()).await.is_err());
        let revised = revise(
            &backend,
            RevisionIntent {
                expected_generation_id: lead.id.clone(),
                ..edit
            },
        )
        .await
        .unwrap();
        assert_eq!(revised.predecessor_id, Some(lead.id));
        store.delete_collection(&collection).await.unwrap();
    }

    #[cfg(feature = "pgvector")]
    #[tokio::test]
    #[ignore = "requires PGVECTOR_URL pointing to a disposable server"]
    async fn live_pgvector_explicit_revisions_preserve_latest_and_history() {
        let store = crate::PgVectorStore::connect(&std::env::var("PGVECTOR_URL").unwrap())
            .await
            .unwrap();
        let collection = format!(
            "rev_{}_{}",
            std::process::id(),
            Utc::now().timestamp_millis()
        );
        let backend = configured(store, &collection);
        let value = write("previously absent", "synthetic-project");
        assert!(
            super::history(&backend, &QualifiedNode::from_store(&value).unwrap(), 10)
                .await
                .unwrap()
                .is_empty()
        );
        contract(&backend).await;
    }

    #[tokio::test]
    async fn tag_guard_and_metadata_only_revision_contract() {
        let root = TempDir::new("governed-tag-guard");
        let backend = FilesBackend::new(root.path());
        let mut initial =
            StoreMemory::atom("Fixture card body").with_record_kind(crate::RecordKind::State);
        initial.node_id = Some("fixture:card".into());
        initial.project = Some("tenant-proj".into());
        initial.user_id = Some("user-1".into());
        initial.tags = vec!["ring:private".into(), "owner:user-1".into(), "stale".into()];
        let first = store_canonical(&backend, initial.clone()).await.unwrap();
        let node = QualifiedNode::from_store(&initial).unwrap();

        let wrong_guard = super::super::TagGuard {
            tags_all: vec!["ring:private".into(), "owner:other".into()],
            tags_any: Vec::new(),
        };
        let err = history_guarded(&backend, &node, 10, Some(&wrong_guard))
            .await
            .expect_err("wrong tag guard must fail history");
        assert!(err.to_string().contains("tag guard mismatch"));

        let missing_node = QualifiedNode {
            node_id: "fixture:absent".into(),
            ..node.clone()
        };
        let missing_err = history_guarded(&backend, &missing_node, 10, Some(&wrong_guard))
            .await
            .expect_err("missing node with tag guard must fail uniformly");
        assert!(missing_err.to_string().contains("tag guard mismatch"));

        let ok_guard = super::super::TagGuard {
            tags_all: vec!["ring:private".into(), "owner:user-1".into()],
            tags_any: Vec::new(),
        };
        assert_eq!(
            history_guarded(&backend, &node, 10, Some(&ok_guard))
                .await
                .unwrap()
                .len(),
            1
        );

        let wrong_revise = revise(
            &backend,
            RevisionIntent {
                node: node.clone(),
                expected_generation_id: MemoryId::new("bogus"),
                request_id: "blocked".into(),
                content: "Hacked body".into(),
                preserve_content: false,
                reason: None,
                evidence: None,
                tag_guard: Some(wrong_guard),
                tags: None,
                add_tags: Vec::new(),
                remove_tags: Vec::new(),
                title: None,
                confidence: None,
                record_kind: None,
                evidence_ref: None,
            },
        )
        .await
        .expect_err("tag guard must run fail-closed before head generation error");
        assert!(wrong_revise.to_string().contains("tag guard mismatch"));

        let invalid_record = revise(
            &backend,
            RevisionIntent {
                node: node.clone(),
                expected_generation_id: first.id.clone(),
                request_id: "invalid-record".into(),
                content: String::new(),
                preserve_content: true,
                reason: None,
                evidence: None,
                tag_guard: Some(ok_guard.clone()),
                tags: None,
                add_tags: Vec::new(),
                remove_tags: Vec::new(),
                title: None,
                confidence: None,
                record_kind: Some(crate::RecordKind::Record),
                evidence_ref: None,
            },
        )
        .await
        .expect_err("record_kind=record without evidence_ref must be rejected");
        assert!(!invalid_record.to_string().is_empty());

        let meta_receipt = revise(
            &backend,
            RevisionIntent {
                node: node.clone(),
                expected_generation_id: first.id.clone(),
                request_id: "meta-only-v2".into(),
                content: String::new(),
                preserve_content: true,
                reason: Some("refresh tags and confidence".into()),
                evidence: None,
                tag_guard: Some(ok_guard.clone()),
                tags: None,
                add_tags: vec!["verified".into()],
                remove_tags: vec!["stale".into()],
                title: Some("Profile Card".into()),
                confidence: Some(0.95),
                record_kind: Some(crate::RecordKind::Record),
                evidence_ref: Some("session:s-1".into()),
            },
        )
        .await
        .expect("metadata-only revision with valid tag guard must succeed");

        let updated = backend
            .get_node("fixture:card")
            .await
            .unwrap()
            .expect("updated record present");
        assert_eq!(updated.content, "Fixture card body");
        assert_eq!(
            updated.tags,
            vec!["ring:private", "owner:user-1", "verified"]
        );
        assert_eq!(
            updated.metadata.get("heading").map(String::as_str),
            Some("Profile Card")
        );
        assert_eq!(updated.confidence, Some(0.95));
        assert_eq!(updated.record_kind, Some(crate::RecordKind::Record));
        assert_eq!(updated.evidence_ref.as_deref(), Some("session:s-1"));
        assert_eq!(
            updated.metadata.get(GROUP).map(String::as_str),
            Some(meta_receipt.generation_id.as_str())
        );
    }

    #[test]
    fn frozen_canonical_write_fingerprints_and_projection_bytes() {
        let mut memory = StoreMemory::atom("frozen canonical body");
        memory.node_id = Some("fixture:frozen".into());
        memory.project = Some("fixture-project".into());
        memory.user_id = Some("owner".into());
        memory.tags = vec!["alpha".into(), "beta".into()];
        memory.relations = vec![crate::Relation::new(
            "fixture:frozen",
            "extends",
            "node:base",
            "fixture:frozen",
        )];

        let initial_fp = initial_write_fingerprint(&memory, None).unwrap();
        let parent_id = MemoryId::new("parent-gen-1");
        let mut with_parent = memory.clone();
        with_parent
            .metadata
            .insert(crate::okf::REVISION_PARENT_ID.into(), parent_id.to_string());
        with_parent
            .metadata
            .insert("artesian.ocf_version".into(), "2".into());
        with_parent.supersedes_id = Some(parent_id.to_string());
        with_parent.relations.push(crate::Relation::new(
            "fixture:frozen",
            "revision_of",
            parent_id.as_str(),
            "fixture:frozen",
        ));
        let initial_parent_fp = initial_write_fingerprint(&with_parent, Some(&parent_id)).unwrap();

        let intent = RevisionIntent {
            node: QualifiedNode::from_store(&memory).unwrap(),
            expected_generation_id: MemoryId::new("gen-1"),
            request_id: "req-frozen".into(),
            content: "frozen replacement body".into(),
            preserve_content: false,
            reason: Some("frozen test".into()),
            evidence: None,
            tag_guard: None,
            tags: None,
            add_tags: Vec::new(),
            remove_tags: Vec::new(),
            title: None,
            confidence: None,
            record_kind: None,
            evidence_ref: None,
        };
        let intent_fp = intent.fingerprint().unwrap();
        let relation_json = serde_json::to_string(&memory.relations[0]).unwrap();
        let mut record = MemoryRecord::new(
            MemoryId::new("frozen-id"),
            "fixture:frozen",
            "frozen canonical body",
            vec!["alpha".into(), "beta".into()],
            Default::default(),
            crate::MemoryTier::L1Atom,
        );
        record.created_at = chrono::DateTime::parse_from_rfc3339("2025-01-01T00:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        record.project = Some("fixture-project".into());
        record.user_id = Some("owner".into());
        record.relations = memory.relations.clone();
        let record_json = serde_json::to_string(&record).unwrap();

        assert_eq!(
            initial_fp, initial_parent_fp,
            "generated parent fields must strip identically"
        );
        assert_eq!(
            initial_fp, "def1681e2120a389c7d75f35ac08baec1b3bcff644482b6850f8ea093379f5ba",
            "StoreMemory initial_write_fingerprint must stay byte-identical for legacy records"
        );
        assert_eq!(
            intent_fp, "7cae720c5b49c9acfe1f6b0762c6020aec0d6f27944e478c8f0bd19e956de247",
            "RevisionIntent fingerprint must stay byte-identical for legacy records"
        );
        assert_eq!(
            relation_json,
            r#"{"subject":"fixture:frozen","predicate":"extends","object":"node:base","source_node_id":"fixture:frozen"}"#,
            "Relation 4-field wire JSON must stay byte-identical"
        );
        assert_eq!(
            record_json,
            r#"{"id":"frozen-id","node_id":"fixture:frozen","content":"frozen canonical body","tags":["alpha","beta"],"metadata":{},"tier":"l1-atom","created_at":"2025-01-01T00:00:00Z","scope":null,"agent_id":null,"session_id":null,"task_id":null,"user_id":"owner","project":"fixture-project","relations":[{"subject":"fixture:frozen","predicate":"extends","object":"node:base","source_node_id":"fixture:frozen"}],"access_count":0,"useful_count":0,"state":"active"}"#,
            "MemoryRecord JSON without v2 projections must stay byte-identical"
        );
    }

    #[tokio::test]
    async fn managed_revision_preserves_original_okf_document_and_extensions() {
        let dir = TempDir::new("managed-revision-okf-preserve");
        let path = dir.join("policies/retention.md");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let original_doc = concat!(
            "---\n",
            "type: Attested Computation\n",
            "title: Retention policy\n",
            "status: stable\n",
            "generated: {by: 'team:data', at: '2025-01-01T00:00:00Z'}\n",
            "verified:\n",
            "  - {by: 'human:alice', at: '2025-01-02T00:00:00Z', x-review: 'approved'}\n",
            "sources:\n",
            "  - {resource: 'https://example.org/spec', x-origin: 'primary'}\n",
            "executor: {resource: 'https://example.org/exec', x-runner: 'local'}\n",
            "attester: {resource: 'https://example.org/att', x-mode: 'none'}\n",
            "x-team: {tier: 2}\n",
            "---\n",
            "Retain records for 30 days.\n"
        );
        std::fs::write(&path, original_doc).unwrap();
        let backend = OkfBackend::new(dir.path());
        let initial = backend
            .find(MemoryQuery::new("Retain records"))
            .await
            .unwrap()
            .remove(0)
            .record;
        let node = QualifiedNode {
            node_id: initial.node_id.clone(),
            project: initial.project.clone(),
            user_id: initial.user_id.clone(),
            agent_id: initial.agent_id.clone(),
            session_id: initial.session_id.clone(),
            task_id: initial.task_id.clone(),
            scope: initial.scope,
        };
        let receipt = revise(
            &backend,
            RevisionIntent {
                node,
                expected_generation_id: initial.id.clone(),
                request_id: "preserve-okf-extensions".into(),
                content: "Retain records for 90 days.\n".into(),
                reason: Some("policy update".into()),
                evidence: None,
                tags: None,
                add_tags: Vec::new(),
                remove_tags: Vec::new(),
                preserve_content: false,
                tag_guard: None,
                title: None,
                confidence: None,
                record_kind: None,
                evidence_ref: None,
            },
        )
        .await
        .unwrap();
        let revised = backend
            .get_node(receipt.generation_id.as_str())
            .await
            .unwrap()
            .expect("revised OKF record should exist");
        assert_eq!(revised.content, "Retain records for 90 days.\n");
        assert!(
            revised.metadata.contains_key("artesian.okf.original.v1"),
            "managed revision must not detach original OKF document metadata"
        );
        assert_eq!(
            revised.metadata.get("okf_type").map(String::as_str),
            Some("Attested Computation")
        );
        // Prior human verification must not vouch for the modified body.
        assert_eq!(
            crate::okf_context(&revised, true).unwrap().trust,
            "unverified"
        );
        // On-disk revision file must sit beside the original and retain nested x-* extensions.
        let mut found_revision_file = None;
        for entry in std::fs::read_dir(dir.join("policies")).unwrap() {
            let entry = entry.unwrap();
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with("revision-") && name.ends_with(".md") {
                found_revision_file = Some(std::fs::read_to_string(entry.path()).unwrap());
            }
        }
        let text = found_revision_file.expect("rehomed revision markdown file must exist");
        assert!(text.contains("x-team:"));
        assert!(text.contains("x-review: approved"));
        assert!(text.contains("x-artesian-prior-verified:"));
        assert!(text.contains("x-origin: primary"));
        assert!(text.contains("x-runner: local"));
        assert!(text.contains("x-mode: none"));
        let archived_original = std::fs::read_to_string(&path).unwrap();
        assert!(archived_original.contains("status: deprecated"));
        assert!(archived_original.contains("state: archived"));
        assert!(archived_original.contains("x-team:"));
        assert!(archived_original.contains("x-review: approved"));
        assert!(archived_original.contains("x-origin: primary"));
        assert!(archived_original.contains("x-runner: local"));
        assert!(archived_original.contains("x-mode: none"));
        assert!(archived_original.contains("Retain records for 30 days."));
    }
}
