// SPDX-License-Identifier: Apache-2.0

use std::{collections::HashMap, path::Path};

use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::{
    COMPAT_POINT_ID, Filter, MemoryError, MemoryId, MemoryRecord, MemoryResult, MemoryScope,
    MemoryState, MemoryTier, VectorStore,
    backfill::{collect_memory_paths, parse_memory_path},
    identity::stable_memory_id,
    vector_memory::{storage_chunk_identity, storage_chunks},
};

/// Read-only comparison of the selected source's projected points with a live collection.
#[derive(Debug, Default, PartialEq, Eq, Serialize)]
pub struct HeadwaterCoverage {
    pub files_scanned: usize,
    pub parse_failures: usize,
    pub rejected_source_records: usize,
    pub conflicting_source_points: usize,
    pub projected_points: usize,
    pub live_points: usize,
    pub matching_points: usize,
    pub source_only_points: usize,
    pub backend_only_points: usize,
    pub mismatched_payloads: usize,
    pub unreadable_backend_points: usize,
}

impl HeadwaterCoverage {
    /// State of the point comparison, without certifying a backup or snapshot.
    pub fn status(&self) -> &'static str {
        if self.parse_failures != 0
            || self.rejected_source_records != 0
            || self.conflicting_source_points != 0
            || self.unreadable_backend_points != 0
            || (self.projected_points == 0 && self.live_points == 0)
        {
            "unverified"
        } else if self.source_only_points != 0
            || self.backend_only_points != 0
            || self.mismatched_payloads != 0
        {
            "partial"
        } else {
            "complete"
        }
    }
}

#[derive(Serialize)]
struct Evidence<'a> {
    node_id: &'a str,
    content: &'a str,
    tags: &'a [String],
    tier: MemoryTier,
    scope: Option<MemoryScope>,
    identities: [Option<&'a str>; 6],
    state: MemoryState,
}

impl Evidence<'_> {
    fn digest(&self) -> MemoryResult<[u8; 32]> {
        Ok(Sha256::digest(serde_json::to_vec(self)?).into())
    }
}

/// Check which live record points the current headwater write path would recreate.
///
/// The comparison covers record IDs, text, tags, identity fields and lifecycle state.
/// It does not retrieve vectors, create a collection or certify full snapshot fidelity.
pub async fn check_headwater_coverage(
    source: &Path,
    store: &dyn VectorStore,
    collection: &str,
) -> MemoryResult<HeadwaterCoverage> {
    if !source.is_dir() {
        return Err(MemoryError::InvalidFile(format!(
            "headwater source directory is unavailable: {}",
            source.display()
        )));
    }
    let mut report = HeadwaterCoverage::default();
    let mut expected = HashMap::<MemoryId, [u8; 32]>::new();
    for path in collect_memory_paths(source)? {
        report.files_scanned += 1;
        let Ok(memories) = parse_memory_path(&path) else {
            report.parse_failures += 1;
            continue;
        };
        for memory in memories {
            if memory.validate_confidence().is_err() {
                report.rejected_source_records += 1;
                continue;
            }
            let base_id = stable_memory_id(&memory);
            let base_node = memory
                .node_id
                .clone()
                .unwrap_or_else(|| format!("node:{base_id}"));
            let chunks = storage_chunks(&memory);
            let single = chunks.len() == 1;
            for chunk in chunks {
                let (id, node_id) =
                    storage_chunk_identity(&memory, &base_id, &base_node, &chunk, single);
                let digest = Evidence {
                    node_id: &node_id,
                    content: &chunk.content,
                    tags: &memory.tags,
                    tier: memory.tier,
                    scope: memory.scope,
                    identities: [
                        memory.agent_id.as_deref(),
                        memory.session_id.as_deref(),
                        memory.task_id.as_deref(),
                        memory.user_id.as_deref(),
                        memory.project.as_deref(),
                        memory.author_id.as_deref(),
                    ],
                    state: MemoryState::Active,
                }
                .digest()?;
                if expected
                    .insert(id, digest)
                    .is_some_and(|earlier| earlier != digest)
                {
                    report.conflicting_source_points += 1;
                }
            }
        }
    }
    report.projected_points = expected.len();
    store
        .visit_payloads(collection, Filter::default(), &mut |point| {
            // Legacy or strict-mode collections need no payload index for this check.
            if point.id == COMPAT_POINT_ID
                && point.payload["node_id"].as_str() == Some(COMPAT_POINT_ID)
                && point
                    .payload
                    .get("kind")
                    .is_none_or(|kind| kind.as_str() == Some("artesian.compat"))
            {
                return Ok(());
            }
            report.live_points += 1;
            let Ok(record) = serde_json::from_value::<MemoryRecord>(point.payload) else {
                report.unreadable_backend_points += 1;
                return Ok(());
            };
            let Some(expected_digest) = expected.remove(&record.id) else {
                report.backend_only_points += 1;
                return Ok(());
            };
            let actual = Evidence {
                node_id: &record.node_id,
                content: &record.content,
                tags: &record.tags,
                tier: record.tier,
                scope: record.scope,
                identities: [
                    record.agent_id.as_deref(),
                    record.session_id.as_deref(),
                    record.task_id.as_deref(),
                    record.user_id.as_deref(),
                    record.project.as_deref(),
                    record.author_id.as_deref(),
                ],
                state: record.state,
            }
            .digest()?;
            if actual == expected_digest {
                report.matching_points += 1;
            } else {
                report.mismatched_payloads += 1;
            }
            Ok(())
        })
        .await?;
    report.source_only_points = expected.len();
    Ok(report)
}
