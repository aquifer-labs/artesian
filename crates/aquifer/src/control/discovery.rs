// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use super::{
    ControlGeneration, ControlJournal, ControlKey, ControlKind, GenerationId, checked_json, digest,
    invalid, parse,
};
use crate::{MemoryResult, MemoryScope};

/// User criterion chosen by the authorized caller before discovery.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeadUsers<'a> {
    /// Require exactly this user, including the absence of a user.
    Exact(Option<&'a str>),
    /// Preserve an existing authorized project-wide discovery contract.
    AuthorizedProjectWide,
}

/// Read-only discovery across the session and task keys of an exact project/scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeadSelection<'a> {
    pub kind: ControlKind,
    pub project: &'a str,
    pub scope: MemoryScope,
    pub users: HeadUsers<'a>,
}

#[derive(Serialize, Deserialize)]
pub(super) struct HeadPointer {
    pub(super) key: ControlKey,
    pub(super) generation: GenerationId,
}

#[derive(Serialize)]
struct HeadPointerRef<'a> {
    key: &'a ControlKey,
    generation: &'a GenerationId,
}

pub(super) fn head_bytes(key: &ControlKey, generation: &GenerationId) -> MemoryResult<String> {
    checked_json(&HeadPointerRef { key, generation })
}

pub(super) fn read_head_pointer(address: &str, text: &str) -> MemoryResult<HeadPointer> {
    let head: HeadPointer = parse(text)?;
    head.generation.validate()?;
    if head.key.head_address()? != address {
        return Err(invalid("control head does not match its stored address"));
    }
    Ok(head)
}

pub(super) fn head_namespace(
    kind: ControlKind,
    project: Option<&str>,
    scope: Option<MemoryScope>,
) -> MemoryResult<String> {
    digest("head-namespace", &(kind, project, scope))
}

impl ControlJournal {
    /// List actual accepted heads and their qualified keys. Discovery reads only
    /// head metadata and never reconstructs the underlying checkpoint contents.
    pub async fn list_heads(
        &self,
        selection: HeadSelection<'_>,
    ) -> MemoryResult<Vec<(ControlKey, ControlGeneration)>> {
        if selection.project.trim().is_empty() {
            return Err(invalid("control discovery requires an exact project"));
        }
        let namespace = head_namespace(
            selection.kind,
            Some(selection.project),
            Some(selection.scope),
        )?;
        let addresses = self.storage.list_head_addresses(&namespace).await?;
        let mut seen = BTreeSet::new();
        let mut result = Vec::new();
        for address in addresses {
            if !seen.insert(address.clone()) {
                continue;
            }
            let Some(text) = self.storage.read(&address).await? else {
                continue;
            };
            let head = read_head_pointer(&address, &text)?;
            if head.key.kind != selection.kind
                || head.key.owner.project.as_deref() != Some(selection.project)
                || head.key.owner.scope != Some(selection.scope)
            {
                return Err(invalid("control discovery found another namespace"));
            }
            if matches!(selection.users, HeadUsers::Exact(user) if head.key.owner.user_id.as_deref() != user)
            {
                continue;
            }
            let generation = self.generation(&head.key, &head.generation).await?;
            result.push((head.key, generation));
        }
        if !result.is_empty() {
            self.storage.confirm_durable().await?;
        }
        Ok(result)
    }
}
