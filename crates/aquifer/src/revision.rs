// SPDX-License-Identifier: Apache-2.0

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    MemoryError, MemoryId, MemoryRecord, MemoryResult, MemoryScope, StoreMemory,
    control::{ControlKey, ControlKind, ControlOwner},
};

mod managed;
#[cfg(all(test, feature = "vector"))]
pub(crate) use managed::project_latest_for_node;
pub use managed::{
    HistoryValue, ProjectionChange, history, history_guarded, promote, replay_promotion, revise,
    revise_qualified, store_canonical,
};
#[cfg(feature = "vector")]
pub(crate) use managed::{commit_link_journal, commit_retract_journal, read_committed_active_head};

pub(crate) const GROUP: &str = "artesian_revision_group";
pub(crate) const PHASE: &str = "artesian_revision_phase";
pub(crate) const STAGED: &str = "staged";

/// Metadata holding the server-generated admission receipt for a session memory.
pub const SESSION_QUALIFICATION_METADATA_KEY: &str = "artesian_session_qualification";

#[cfg(feature = "vector")]
pub(crate) fn state_name(state: crate::MemoryState) -> &'static str {
    match state {
        crate::MemoryState::Active => "active",
        crate::MemoryState::Archived => "archived",
        crate::MemoryState::Retracted => "retracted",
    }
}

pub(crate) fn is_staged(record: &MemoryRecord) -> bool {
    record
        .metadata
        .get(PHASE)
        .is_some_and(|phase| phase == STAGED)
}

#[cfg(feature = "vector")]
pub(crate) fn projection_point_id(generation: &MemoryId, index: usize) -> MemoryResult<MemoryId> {
    Ok(MemoryId::new(digest(
        "memory-revision-chunk",
        &(generation, index),
    )?))
}

pub(crate) fn stage_record(id: MemoryId, mut body: StoreMemory) -> MemoryResult<MemoryRecord> {
    body.metadata.insert(GROUP.into(), id.to_string());
    body.metadata.insert(PHASE.into(), STAGED.into());
    let mut record = crate::okf::as_record(body, id, None)?;
    record.state = crate::MemoryState::Archived;
    Ok(record)
}

pub(crate) fn validate_projection(
    node: &QualifiedNode,
    generation: &MemoryId,
    record: &MemoryRecord,
) -> MemoryResult<()> {
    if node.matches(record)
        && record
            .metadata
            .get(GROUP)
            .is_some_and(|group| group == generation.as_str())
    {
        Ok(())
    } else {
        Err(invalid("revision projection ID belongs to another memory"))
    }
}

/// Exact storage namespace of a logical memory. Absent ownership fields are literal.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QualifiedNode {
    pub node_id: String,
    pub project: Option<String>,
    pub scope: Option<MemoryScope>,
    pub agent_id: Option<String>,
    pub session_id: Option<String>,
    pub task_id: Option<String>,
    pub user_id: Option<String>,
}

impl QualifiedNode {
    /// Resolve an ordinary store's explicit logical identity.
    pub fn from_store(memory: &StoreMemory) -> Option<Self> {
        Some(Self {
            node_id: memory.node_id.clone()?,
            project: memory.project.clone(),
            scope: memory.scope,
            agent_id: memory.agent_id.clone(),
            session_id: memory.session_id.clone(),
            task_id: memory.task_id.clone(),
            user_id: memory.user_id.clone(),
        })
    }

    /// Match exact stored ownership. Ordinary recall may use a broader project union.
    pub fn matches(&self, record: &MemoryRecord) -> bool {
        let matches_node = self.node_id == record.node_id
            || record.metadata.get("parent_node") == Some(&self.node_id);
        matches_node && self.matches_owner(record)
    }

    pub(crate) fn matches_owner(&self, record: &MemoryRecord) -> bool {
        self.project == record.project
            && self.scope == record.scope
            && self.agent_id == record.agent_id
            && self.session_id == record.session_id
            && self.task_id == record.task_id
            && self.user_id == record.user_id
    }

    pub fn from_record(record: &MemoryRecord) -> Self {
        Self {
            node_id: record.node_id.clone(),
            project: record.project.clone(),
            scope: record.scope,
            agent_id: record.agent_id.clone(),
            session_id: record.session_id.clone(),
            task_id: record.task_id.clone(),
            user_id: record.user_id.clone(),
        }
    }

    fn control_key(&self) -> ControlKey {
        ControlKey {
            kind: ControlKind::MemoryRevision,
            owner: ControlOwner {
                project: self.project.clone(),
                scope: self.scope,
                agent_id: self.agent_id.clone(),
                session_id: self.session_id.clone(),
                task_id: self.task_id.clone(),
                user_id: self.user_id.clone(),
            },
            logical_key: self.node_id.clone(),
        }
    }
}

pub(crate) fn affected_claims(
    candidates: &[MemoryRecord],
    sources: &[MemoryRecord],
) -> Vec<MemoryRecord> {
    use std::collections::{BTreeMap, BTreeSet, VecDeque};

    type ChunkFamilyKey<'a> = (
        Option<&'a str>,
        Option<&'a str>,
        Option<&'a str>,
        Option<&'a str>,
        Option<&'a str>,
        Option<&'a str>,
        Option<&'a str>,
        &'a str,
    );
    fn chunk_family_key(rec: &MemoryRecord) -> Option<ChunkFamilyKey<'_>> {
        let parent = rec.metadata.get("parent_node")?.as_str();
        Some((
            rec.project.as_deref(),
            rec.user_id.as_deref(),
            rec.scope.map(|s| s.as_str()),
            rec.agent_id.as_deref(),
            rec.session_id.as_deref(),
            rec.task_id.as_deref(),
            rec.metadata.get(GROUP).map(String::as_str),
            parent,
        ))
    }

    let mut families: BTreeMap<ChunkFamilyKey<'_>, Vec<&MemoryRecord>> = BTreeMap::new();
    for record in candidates {
        if record.state == crate::MemoryState::Active
            && let Some(key) = chunk_family_key(record)
        {
            families.entry(key).or_default().push(record);
        }
    }

    type ClaimKey<'a> = (
        &'a str,
        &'a str,
        Option<&'a str>,
        Option<&'a str>,
        Option<&'a str>,
        Option<&'a str>,
        Option<&'a str>,
        Option<&'a str>,
    );
    fn claim_key(rec: &MemoryRecord) -> ClaimKey<'_> {
        (
            rec.id.as_str(),
            rec.node_id.as_str(),
            rec.project.as_deref(),
            rec.user_id.as_deref(),
            rec.scope.map(|s| s.as_str()),
            rec.agent_id.as_deref(),
            rec.session_id.as_deref(),
            rec.task_id.as_deref(),
        )
    }

    let source_keys: BTreeSet<_> = sources.iter().map(claim_key).collect();
    let mut pending: VecDeque<&MemoryRecord> = sources.iter().collect();
    let mut visited: BTreeSet<ClaimKey<'_>> = sources.iter().map(claim_key).collect();
    let mut changed: BTreeSet<ClaimKey<'_>> = BTreeSet::new();

    while let Some(source) = pending.pop_front() {
        let source_parent = source.metadata.get("parent_node").map(String::as_str);
        let source_parent_bare =
            source_parent.map(|parent| parent.strip_prefix("node:").unwrap_or(parent));
        let source_parent_prefixed = source_parent.map(|parent| {
            if parent.starts_with("node:") {
                parent.to_string()
            } else {
                format!("node:{parent}")
            }
        });
        let matches_source = |candidate: &str| {
            candidate == source.id.as_str()
                || candidate == source.node_id
                || source_parent.is_some_and(|parent| candidate == parent)
                || source_parent_bare.is_some_and(|parent| candidate == parent)
                || source_parent_prefixed
                    .as_deref()
                    .is_some_and(|parent| candidate == parent)
        };
        for record in candidates {
            let same_namespace = record.project == source.project
                || record.project.as_deref().is_some_and(|project| {
                    project.contains('/') && crate::scope::matches_project(source, project)
                });
            let rec_key = claim_key(record);
            if record.user_id != source.user_id
                || !same_namespace
                || source_keys.contains(&rec_key)
                || record.state != crate::MemoryState::Active
            {
                continue;
            }
            if record.relations.iter().any(|edge| {
                edge.predicate == "derived_from"
                    && (matches_source(&edge.object)
                        || crate::graph::direct_target_candidates(&edge.object)
                            .iter()
                            .any(|cand| matches_source(cand)))
            }) {
                changed.insert(rec_key);
                if visited.insert(rec_key) {
                    pending.push_back(record);
                }
                if let Some(key) = chunk_family_key(record)
                    && let Some(siblings) = families.get(&key)
                {
                    for sibling in siblings {
                        let sib_key = claim_key(sibling);
                        if !source_keys.contains(&sib_key) {
                            changed.insert(sib_key);
                            if visited.insert(sib_key) {
                                pending.push_back(sibling);
                            }
                        }
                    }
                }
            }
        }
    }
    candidates
        .iter()
        .filter(|record| {
            let key = claim_key(record);
            changed.contains(&key)
                && !source_keys.contains(&key)
                && !record.metadata.contains_key("needs_revalidation")
        })
        .cloned()
        .map(|mut record| {
            record
                .metadata
                .insert("needs_revalidation".into(), "true".into());
            record
        })
        .collect()
}

/// References to the accepted working-state revision and its qualification receipt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromotionEvidence {
    pub checkpoint_id: String,
    pub checkpoint_revision: String,
    pub qualification_receipt: String,
}

impl PromotionEvidence {
    fn validate(&self) -> MemoryResult<()> {
        if [
            &self.checkpoint_id,
            &self.checkpoint_revision,
            &self.qualification_receipt,
        ]
        .into_iter()
        .any(|value| value.trim().is_empty())
        {
            return Err(invalid(
                "promotion requires an accepted checkpoint and qualification receipt",
            ));
        }
        Ok(())
    }
}
/// Fail-closed tag guard checked against a node's active head before returning or mutating it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TagGuard {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags_all: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags_any: Vec<String>,
}

impl TagGuard {
    pub fn is_empty(&self) -> bool {
        self.tags_all.is_empty() && self.tags_any.is_empty()
    }

    pub fn matches(&self, node_tags: &[String]) -> bool {
        self.tags_all
            .iter()
            .all(|required| node_tags.iter().any(|tag| tag == required))
            && (self.tags_any.is_empty()
                || self
                    .tags_any
                    .iter()
                    .any(|required| node_tags.iter().any(|tag| tag == required)))
    }
}

/// A conditional revision of an existing long-term memory.
///
/// Intentionally does not implement `Eq` because `confidence: Option<f32>` can hold `NaN`
/// before validation in `fingerprint()`.
#[allow(clippy::derive_partial_eq_without_eq)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RevisionIntent {
    pub node: QualifiedNode,
    pub expected_generation_id: MemoryId,
    pub request_id: String,
    pub content: String,
    #[serde(default)]
    pub preserve_content: bool,
    pub reason: Option<String>,
    pub evidence: Option<PromotionEvidence>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tag_guard: Option<TagGuard>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tags: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub add_tags: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub remove_tags: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub record_kind: Option<crate::RecordKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence_ref: Option<String>,
}

/// Stable response for an accepted revision or an idempotent retry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RevisionReceipt {
    pub request_id: String,
    pub generation_id: MemoryId,
    pub predecessor_id: Option<MemoryId>,
    pub node: QualifiedNode,
}

impl RevisionIntent {
    pub(crate) fn has_metadata_update(&self) -> bool {
        self.tags.is_some()
            || !self.add_tags.is_empty()
            || !self.remove_tags.is_empty()
            || self.title.is_some()
            || self.confidence.is_some()
            || self.record_kind.is_some()
            || self.evidence_ref.is_some()
    }

    pub(crate) fn request_key(&self) -> MemoryResult<String> {
        if self.node.node_id.trim().is_empty() || self.request_id.trim().is_empty() {
            return Err(invalid("revision requires a node ID and a request ID"));
        }
        digest("revision-request", &(&self.node, &self.request_id))
    }

    pub(crate) fn fingerprint(&self) -> MemoryResult<String> {
        self.request_key()?;
        let missing_content = !self.preserve_content && self.content.trim().is_empty();
        let metadata_only_without_updates = self.preserve_content && !self.has_metadata_update();
        if self.expected_generation_id.as_str().trim().is_empty()
            || missing_content
            || metadata_only_without_updates
        {
            return Err(invalid(
                "revision requires an expected generation and replacement text or metadata updates",
            ));
        }
        if let Some(confidence) = self.confidence
            && (!(0.0..=1.0).contains(&confidence) || !confidence.is_finite())
        {
            return Err(MemoryError::InvalidConfidence(confidence));
        }
        if let Some(evidence) = &self.evidence {
            evidence.validate()?;
        }
        digest("revision-intent", self)
    }

    #[cfg(test)]
    fn next_generation(&self, current: &MemoryRecord) -> MemoryResult<RevisionReceipt> {
        if !self.node.matches(current) || self.expected_generation_id != current.id {
            return Err(invalid(
                "the expected generation is not the selected node's head",
            ));
        }
        if current.state != crate::MemoryState::Active {
            return Err(invalid("only an active generation can be revised"));
        }
        self.fingerprint()?;
        let changed = self.content != current.content;
        let generation_id = if changed {
            let id = digest(
                "memory-generation",
                &(&self.node, &self.expected_generation_id, &self.content),
            )?;
            MemoryId::new(id)
        } else {
            current.id.clone()
        };
        Ok(RevisionReceipt {
            request_id: self.request_id.clone(),
            generation_id,
            predecessor_id: changed.then(|| current.id.clone()),
            node: self.node.clone(),
        })
    }
}

fn digest<T: Serialize>(domain: &str, value: &T) -> MemoryResult<String> {
    let mut hash = Sha256::new();
    hash.update(b"artesian:revision:v1\0");
    hash.update(domain);
    hash.update(b"\0");
    hash.update(serde_json::to_vec(value)?);
    Ok(format!("{:x}", hash.finalize()))
}

fn invalid(message: &str) -> MemoryError {
    MemoryError::InvalidFile(message.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MemoryTier, Relation};
    use std::collections::BTreeMap;

    #[test]
    fn a_revision_keeps_request_identity_separate_from_generation_identity() {
        let mut current = MemoryRecord::new(
            MemoryId::new("old"),
            "procedure",
            "First body",
            Vec::new(),
            Default::default(),
            MemoryTier::L1Atom,
        );
        current.project = Some("fixture".into());
        let mut stored = StoreMemory::atom("Next body");
        stored.project = current.project.clone();
        stored.node_id = Some(current.node_id.clone());
        let node = QualifiedNode::from_store(&stored).unwrap();
        let mut intent = RevisionIntent {
            node,
            expected_generation_id: current.id.clone(),
            request_id: "request".into(),
            content: stored.content,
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
        let request = intent.request_key().unwrap();
        let fingerprint = intent.fingerprint().unwrap();
        let next = intent.next_generation(&current).unwrap();
        assert_eq!(next, intent.next_generation(&current).unwrap());
        assert_eq!(next.predecessor_id, Some(current.id.clone()));
        assert_ne!(next.generation_id, current.id);

        intent.content = current.content.clone();
        assert_eq!(intent.request_key().unwrap(), request);
        assert_ne!(intent.fingerprint().unwrap(), fingerprint);
        assert_eq!(
            intent.next_generation(&current).unwrap().generation_id,
            current.id
        );

        current.project = Some("shared".into());
        assert!(intent.next_generation(&current).is_err());
        assert_ne!(
            intent.node.control_key(),
            QualifiedNode {
                project: current.project.clone(),
                ..intent.node.clone()
            }
            .control_key()
        );
    }

    #[test]
    fn affected_claims_matches_canonical_node_prefixed_edges() {
        // CX-8 witness: derived_from targeting "node:<node_id>" must trigger transitive revalidation.
        let mut source = MemoryRecord::new(
            MemoryId::new("src-uuid"),
            "src-node",
            "Base fact",
            Vec::new(),
            Default::default(),
            MemoryTier::L1Atom,
        );
        source.project = Some("proj-a".into());
        source.user_id = Some("alice".into());

        let mut claim1 = MemoryRecord::new(
            MemoryId::new("c1-uuid"),
            "c1-node",
            "Claim derived from source",
            Vec::new(),
            Default::default(),
            MemoryTier::L1Atom,
        );
        claim1.project = Some("proj-a".into());
        claim1.user_id = Some("alice".into());
        claim1.relations.push(crate::Relation::new(
            "node:c1-node",
            "derived_from",
            "node:src-node",
            "node:c1-node",
        ));

        let mut claim2 = MemoryRecord::new(
            MemoryId::new("c2-uuid"),
            "c2-node",
            "Transitive claim",
            Vec::new(),
            Default::default(),
            MemoryTier::L1Atom,
        );
        claim2.project = Some("proj-a".into());
        claim2.user_id = Some("alice".into());
        claim2.relations.push(crate::Relation::new(
            "node:c2-node",
            "derived_from",
            "node:c1-node",
            "node:c2-node",
        ));

        let affected = affected_claims(&[claim1, claim2], &[source]);
        let mut ids: Vec<_> = affected.iter().map(|r| r.id.as_str()).collect();
        ids.sort();
        assert_eq!(ids, vec!["c1-uuid", "c2-uuid"]);
        assert!(
            affected
                .iter()
                .all(|r| r.metadata.get("needs_revalidation").map(String::as_str) == Some("true"))
        );
    }

    #[test]
    fn revision_intent_rejects_non_finite_confidence_and_has_no_unsound_eq() {
        // CX-9 witness: RevisionIntent with NaN confidence must be rejected by fingerprint().
        let intent = RevisionIntent {
            node: QualifiedNode {
                node_id: "n1".into(),
                project: Some("p".into()),
                scope: None,
                agent_id: None,
                session_id: None,
                task_id: None,
                user_id: None,
            },
            expected_generation_id: MemoryId::new("g1"),
            request_id: "r1".into(),
            content: "updated".into(),
            preserve_content: false,
            reason: None,
            evidence: None,
            tag_guard: None,
            tags: None,
            add_tags: Vec::new(),
            remove_tags: Vec::new(),
            title: None,
            confidence: Some(f32::NAN),
            record_kind: None,
            evidence_ref: None,
        };
        assert!(intent.fingerprint().is_err());
        assert_ne!(intent, intent);
    }

    #[test]
    fn affected_claims_matches_chunked_source_parent_node() {
        let mut chunk = crate::MemoryRecord::new(
            MemoryId::new("doc#chunk-1-id"),
            "doc#chunk-1",
            "chunk body",
            Vec::new(),
            std::collections::BTreeMap::from([("parent_node".into(), "node:doc".into())]),
            crate::MemoryTier::L1Atom,
        );
        chunk.project = Some("proj".into());

        let mut claim_prefixed = crate::MemoryRecord::new(
            MemoryId::new("claim-prefixed"),
            "node:claim-prefixed",
            "derived claim prefixed",
            Vec::new(),
            std::collections::BTreeMap::new(),
            crate::MemoryTier::L1Atom,
        );
        claim_prefixed.project = Some("proj".into());
        claim_prefixed.relations.push(crate::Relation::new(
            "node:claim-prefixed",
            "derived_from",
            "node:doc",
            "node:claim-prefixed",
        ));

        let mut claim_bare = crate::MemoryRecord::new(
            MemoryId::new("claim-bare"),
            "node:claim-bare",
            "derived claim bare",
            Vec::new(),
            std::collections::BTreeMap::new(),
            crate::MemoryTier::L1Atom,
        );
        claim_bare.project = Some("proj".into());
        claim_bare.relations.push(crate::Relation::new(
            "node:claim-bare",
            "derived_from",
            "doc",
            "node:claim-bare",
        ));

        let affected = affected_claims(&[claim_prefixed, claim_bare], &[chunk]);
        assert_eq!(affected.len(), 2);
        assert!(
            affected
                .iter()
                .all(|r| r.metadata.get("needs_revalidation").map(String::as_str) == Some("true"))
        );
    }

    #[test]
    fn m9_partial_invalidation_propagates_to_sibling_and_transitive_without_crossing_generation() {
        let mut src = MemoryRecord::new(
            MemoryId::new("src"),
            "node:src",
            "source",
            vec![],
            BTreeMap::new(),
            MemoryTier::L1Atom,
        );
        src.project = Some("proj".into());

        // Chunk 1 already marked needs_revalidation; chunk 2 is unmarked and has no relations.
        let mut c1 = MemoryRecord::new(
            MemoryId::new("c1"),
            "node:derived#chunk-1",
            "part 1",
            vec![],
            BTreeMap::from([
                ("parent_node".into(), "node:derived".into()),
                (GROUP.into(), "gen-1".into()),
                ("needs_revalidation".into(), "true".into()),
            ]),
            MemoryTier::L1Atom,
        );
        c1.project = Some("proj".into());
        c1.relations.push(Relation::new(
            "node:derived",
            "derived_from",
            "node:src",
            "node:derived",
        ));

        let mut c2 = MemoryRecord::new(
            MemoryId::new("c2"),
            "node:derived#chunk-2",
            "part 2",
            vec![],
            BTreeMap::from([
                ("parent_node".into(), "node:derived".into()),
                (GROUP.into(), "gen-1".into()),
            ]),
            MemoryTier::L1Atom,
        );
        c2.project = Some("proj".into());

        // Different revision group must NOT be invalidated.
        let mut other_gen = MemoryRecord::new(
            MemoryId::new("other"),
            "node:derived#chunk-2",
            "other gen",
            vec![],
            BTreeMap::from([
                ("parent_node".into(), "node:derived".into()),
                (GROUP.into(), "gen-2".into()),
            ]),
            MemoryTier::L1Atom,
        );
        other_gen.project = Some("proj".into());

        // Downstream record derived specifically from chunk 2.
        let mut downstream = MemoryRecord::new(
            MemoryId::new("down"),
            "node:down",
            "derived from c2",
            vec![],
            BTreeMap::new(),
            MemoryTier::L1Atom,
        );
        downstream.project = Some("proj".into());
        downstream.relations.push(Relation::new(
            "node:down",
            "derived_from",
            "node:derived#chunk-2",
            "node:down",
        ));

        let affected = affected_claims(&[c1, c2, other_gen, downstream], &[src]);
        let ids: std::collections::BTreeSet<_> = affected.iter().map(|r| r.id.as_str()).collect();
        assert_eq!(ids, std::collections::BTreeSet::from(["c2", "down"]));
    }
}
