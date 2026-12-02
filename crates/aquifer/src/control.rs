// SPDX-License-Identifier: Apache-2.0

//! Durable compare-and-swap for accepted application state.

use std::{collections::BTreeSet, sync::Arc};

use futures_util::future::BoxFuture;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{MemoryError, MemoryResult, MemoryScope};

pub(crate) const MAX_CONTROL_BYTES: usize = 256 * 1024;
pub(crate) const MAX_STORED_CONTROL_BYTES: usize = MAX_CONTROL_BYTES + 65;
pub(crate) const CONTROL_KIND: &str = "artesian.control.v1";
pub(crate) const CONTROL_ID_PREFIX: &str = "artesian-control-v1:";

/// Independent authorities sharing the same storage transport.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ControlKind {
    MemoryRevision,
    SessionWorkingState,
}

/// Ownership is matched exactly. An omitted key is distinct from a populated key.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ControlOwner {
    pub project: Option<String>,
    pub user_id: Option<String>,
    pub agent_id: Option<String>,
    pub session_id: Option<String>,
    pub task_id: Option<String>,
    pub scope: Option<MemoryScope>,
}

/// Address of one controlled head inside an exact namespace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ControlKey {
    pub kind: ControlKind,
    pub owner: ControlOwner,
    pub logical_key: String,
}

/// Opaque identity of an immutable generation.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct GenerationId(String);

impl GenerationId {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// One explicit update. The domain owns the immutable value and its evidence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ControlRequest {
    pub expected: Option<GenerationId>,
    pub request_id: String,
    pub fingerprint: String,
    pub value_ref: String,
}

/// A durable accepted receipt. Its predecessor and request binding cannot change.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ControlGeneration {
    pub id: GenerationId,
    pub request: ControlRequest,
}

/// Verified outcome of an explicitly controlled update. Concurrent retries that
/// prove the same generation carry the same receipt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ControlOutcome {
    Committed(ControlGeneration),
    Replayed(ControlGeneration),
    Conflict { current: Option<GenerationId> },
}

pub(crate) enum WriteAck {
    Received,
    #[cfg(any(feature = "pgvector", feature = "qdrant", test))]
    Indeterminate(MemoryError),
}

impl WriteAck {
    fn resolve(self) -> MemoryResult<()> {
        match self {
            Self::Received => Ok(()),
            #[cfg(any(feature = "pgvector", feature = "qdrant", test))]
            Self::Indeterminate(error) => Err(error),
        }
    }
}

/// Storage primitive used by the control journal. A mutation acknowledgement does
/// not prove its condition matched. Implementations must make insert-if-absent
/// and exact-value replacement atomic for a single qualified address. A failed
/// local sync is an error. Only uncertain remote acknowledgements are reconciled
/// by a subsequent read.
pub(crate) trait ControlStorage: Send + Sync {
    fn read<'a>(&'a self, address: &'a str) -> BoxFuture<'a, MemoryResult<Option<String>>>;

    fn compare_exchange<'a>(
        &'a self,
        address: &'a str,
        expected: Option<&'a str>,
        replacement: &'a str,
    ) -> BoxFuture<'a, MemoryResult<WriteAck>>;

    fn confirm_durable(&self) -> BoxFuture<'_, MemoryResult<()>> {
        Box::pin(async { Ok(()) })
    }
}

struct CheckedStorage<S>(S);

impl<S: ControlStorage> ControlStorage for CheckedStorage<S> {
    fn read<'a>(&'a self, address: &'a str) -> BoxFuture<'a, MemoryResult<Option<String>>> {
        Box::pin(async move { self.0.read(address).await?.map(unseal).transpose() })
    }

    fn compare_exchange<'a>(
        &'a self,
        address: &'a str,
        expected: Option<&'a str>,
        replacement: &'a str,
    ) -> BoxFuture<'a, MemoryResult<WriteAck>> {
        Box::pin(async move {
            let expected = expected.map(seal).transpose()?;
            let replacement = seal(replacement)?;
            self.0
                .compare_exchange(address, expected.as_deref(), &replacement)
                .await
        })
    }

    fn confirm_durable(&self) -> BoxFuture<'_, MemoryResult<()>> {
        self.0.confirm_durable()
    }
}

/// Control state belongs to a configured storage backend and its collection/root.
#[derive(Clone)]
pub struct ControlJournal {
    storage: Arc<dyn ControlStorage>,
}

impl ControlJournal {
    pub(crate) fn new(storage: impl ControlStorage + 'static) -> Self {
        Self {
            storage: Arc::new(CheckedStorage(storage)),
        }
    }

    /// Create a journal handle for a file-backed memory root.
    pub fn files(root: impl Into<std::path::PathBuf>) -> Self {
        Self::new(crate::okf::control_file::FileControlStorage::new(root))
    }

    /// Read the accepted head and its durable receipt, without creating state.
    pub async fn head(&self, key: &ControlKey) -> MemoryResult<Option<ControlGeneration>> {
        let address = key.head_address()?;
        let Some(id) = self.read_head(&address).await? else {
            return Ok(None);
        };
        let generation = self.generation(key, &id).await?;
        self.storage.confirm_durable().await?;
        Ok(Some(generation))
    }

    /// Insert the immutable candidate and promote it from its expected head.
    ///
    /// Receipt proof follows committed predecessors even if a concurrent writer
    /// advanced the head again before the RPC returned.
    pub async fn commit(
        &self,
        key: &ControlKey,
        request: ControlRequest,
    ) -> MemoryResult<ControlOutcome> {
        let head_address = key.head_address()?;
        request.validate()?;
        let id = key.generation_id(&request.request_id)?;
        let address = key.generation_address(&id)?;
        let desired = ControlGeneration {
            id: id.clone(),
            request,
        };
        let text = checked_json(&desired)?;
        let staged = self.storage.read(&address).await?;
        if staged.as_deref().is_some_and(|existing| existing != text) {
            return Err(invalid(
                "control request ID was reused with a different intent",
            ));
        }
        let before = self.read_head(&head_address).await?;
        if self.accepted(key, before.clone(), &desired).await? {
            if staged.is_none() && self.generation(key, &id).await? != desired {
                return Err(invalid(
                    "accepted control request was reused with a different intent",
                ));
            }
            self.storage.confirm_durable().await?;
            return Ok(ControlOutcome::Replayed(desired));
        }
        if before != desired.request.expected {
            return Ok(ControlOutcome::Conflict { current: before });
        }
        if staged.is_none() {
            let ack = self.storage.compare_exchange(&address, None, &text).await?;
            let observed = self.storage.read(&address).await?;
            match observed.as_deref() {
                Some(value) if value == text => (),
                Some(_) => {
                    return Err(invalid(
                        "control request ID was reused with a different intent",
                    ));
                }
                None => {
                    ack.resolve()?;
                    return Err(invalid("immutable control generation was not observed"));
                }
            }
        }

        let expected = before.as_ref().map(checked_json).transpose()?;
        let replacement = checked_json(&id)?;
        let ack = self
            .storage
            .compare_exchange(&head_address, expected.as_deref(), &replacement)
            .await?;
        let after = self.read_head(&head_address).await?;
        if self.accepted(key, after.clone(), &desired).await? {
            return Ok(ControlOutcome::Committed(desired));
        }
        ack.resolve()?;
        if after == before {
            return Err(invalid("conditional head promotion was not observed"));
        }
        Ok(ControlOutcome::Conflict { current: after })
    }

    async fn read_head(&self, address: &str) -> MemoryResult<Option<GenerationId>> {
        self.storage
            .read(address)
            .await?
            .as_deref()
            .map(parse)
            .transpose()
    }

    async fn generation(
        &self,
        key: &ControlKey,
        id: &GenerationId,
    ) -> MemoryResult<ControlGeneration> {
        let address = key.generation_address(id)?;
        let text = self
            .storage
            .read(&address)
            .await?
            .ok_or_else(|| invalid("accepted control generation is missing"))?;
        let found: ControlGeneration = parse(&text)?;
        if found.id != *id || key.generation_id(&found.request.request_id)? != *id {
            return Err(invalid(
                "control generation identity does not match storage",
            ));
        }
        found.request.validate()?;
        Ok(found)
    }

    async fn accepted(
        &self,
        key: &ControlKey,
        mut cursor: Option<GenerationId>,
        desired: &ControlGeneration,
    ) -> MemoryResult<bool> {
        let mut visited = BTreeSet::new();
        while let Some(id) = cursor {
            if id == desired.id {
                return Ok(true);
            }
            if Some(&id) == desired.request.expected.as_ref() {
                return Ok(false);
            }
            if !visited.insert(id.clone()) {
                return Err(invalid("control generation history contains a cycle"));
            }
            cursor = self.generation(key, &id).await?.request.expected;
        }
        Ok(false)
    }
}

impl ControlRequest {
    fn validate(&self) -> MemoryResult<()> {
        if [&self.request_id, &self.fingerprint, &self.value_ref]
            .into_iter()
            .any(|value| value.trim().is_empty())
        {
            return Err(invalid(
                "control update requires a request ID, a fingerprint and a value reference",
            ));
        }
        if let Some(expected) = &self.expected {
            expected.validate()?;
        }
        Ok(())
    }
}

impl GenerationId {
    fn validate(&self) -> MemoryResult<()> {
        if self.0.len() == 64
            && self
                .0
                .bytes()
                .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
        {
            Ok(())
        } else {
            Err(invalid("invalid control generation ID"))
        }
    }
}

impl ControlKey {
    fn head_address(&self) -> MemoryResult<String> {
        if self.logical_key.trim().is_empty() {
            return Err(invalid("control update requires a logical key"));
        }
        Ok(format!("{CONTROL_ID_PREFIX}{}", digest("head", self)?))
    }

    fn generation_id(&self, request_id: &str) -> MemoryResult<GenerationId> {
        Ok(GenerationId(digest("generation-id", &(self, request_id))?))
    }

    fn generation_address(&self, id: &GenerationId) -> MemoryResult<String> {
        id.validate()?;
        Ok(format!(
            "{CONTROL_ID_PREFIX}{}",
            digest("generation-address", &(self, id))?
        ))
    }
}

fn digest(domain: &str, value: &impl Serialize) -> MemoryResult<String> {
    let mut hash = Sha256::new();
    hash.update(CONTROL_KIND);
    hash.update(b"\0");
    hash.update(domain);
    hash.update(b"\0");
    hash.update(checked_json(value)?);
    Ok(format!("{:x}", hash.finalize()))
}

fn checked_json(value: &impl Serialize) -> MemoryResult<String> {
    let text = serde_json::to_string(value)?;
    if text.len() > MAX_CONTROL_BYTES {
        return Err(invalid("control document exceeds its size limit"));
    }
    Ok(text)
}

pub(crate) fn checksum(value: &str) -> String {
    format!("{:x}", Sha256::digest(value.as_bytes()))
}

fn seal(text: &str) -> MemoryResult<String> {
    if text.len() > MAX_CONTROL_BYTES {
        return Err(invalid("control document exceeds its size limit"));
    }
    Ok(format!("{}\n{text}", checksum(text)))
}

fn unseal(wire: String) -> MemoryResult<String> {
    let (expected, text) = wire
        .split_once('\n')
        .ok_or_else(|| invalid("control document is missing an integrity checksum"))?;
    if text.len() > MAX_CONTROL_BYTES || expected != checksum(text) {
        return Err(invalid(
            "control document integrity checksum does not match",
        ));
    }
    Ok(text.to_owned())
}

fn parse<T: serde::de::DeserializeOwned>(text: &str) -> MemoryResult<T> {
    if text.len() > MAX_CONTROL_BYTES {
        return Err(invalid("control document exceeds its size limit"));
    }
    Ok(serde_json::from_str(text)?)
}

fn invalid(message: &str) -> MemoryError {
    MemoryError::InvalidFile(message.into())
}

#[cfg(test)]
mod tests;
