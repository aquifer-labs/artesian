// SPDX-License-Identifier: Apache-2.0

use sha2::{Digest, Sha256};

use crate::{MemoryId, MemoryRecord, MemoryScope, MemoryTier, StoreMemory};

pub fn stable_memory_id(memory: &StoreMemory) -> MemoryId {
    stable_memory_id_for(memory, &memory.content, memory.node_id.as_deref())
}

pub(crate) fn stable_memory_id_for(
    memory: &StoreMemory,
    content: &str,
    node_id: Option<&str>,
) -> MemoryId {
    stable_id(
        content,
        memory.tier,
        node_id,
        memory.scope,
        [
            memory.agent_id.as_deref(),
            memory.session_id.as_deref(),
            memory.task_id.as_deref(),
            memory.user_id.as_deref(),
            memory.project.as_deref(),
            memory.author_id.as_deref(),
        ],
    )
}

pub(crate) fn stable_record_id(record: &MemoryRecord) -> MemoryId {
    stable_id(
        &record.content,
        record.tier,
        Some(&record.node_id),
        record.scope,
        [
            record.agent_id.as_deref(),
            record.session_id.as_deref(),
            record.task_id.as_deref(),
            record.user_id.as_deref(),
            record.project.as_deref(),
            record.author_id.as_deref(),
        ],
    )
}

fn stable_id(
    content: &str,
    tier: MemoryTier,
    node_id: Option<&str>,
    scope: Option<MemoryScope>,
    identities: [Option<&str>; 6],
) -> MemoryId {
    let mut hasher = Sha256::new();
    hasher.update(content.as_bytes());
    hasher.update(format!("{tier:?}").as_bytes());
    if let Some(node_id) = node_id {
        hasher.update(node_id.as_bytes());
    }
    if let Some(scope) = scope {
        hasher.update(scope.as_str().as_bytes());
    }
    for value in identities.into_iter().flatten() {
        hasher.update(value.as_bytes());
    }
    let logical_id = format!("{:x}", hasher.finalize());
    let digest = identities[4]
        .and_then(|project| crate::ResolvedScope::parse(project).ok())
        .and_then(|scope| scope.point_digest(&logical_id).ok());
    MemoryId::new(digest.unwrap_or(logical_id))
}

#[cfg(any(feature = "qdrant", feature = "qdrant-edge"))]
pub(crate) fn qdrant_point_id(memory_id: &str) -> String {
    let hex = if memory_id.len() >= 32
        && memory_id
            .chars()
            .all(|character| character.is_ascii_hexdigit())
    {
        memory_id.to_string()
    } else {
        format!("{:x}", Sha256::digest(memory_id.as_bytes()))
    };
    format!(
        "{}-{}-{}-{}-{}",
        &hex[0..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..32]
    )
}
