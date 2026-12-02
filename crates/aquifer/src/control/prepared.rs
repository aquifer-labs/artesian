// SPDX-License-Identifier: Apache-2.0

use super::{
    CONTROL_ID_PREFIX, ControlJournal, ControlKey, ControlRequest, checked_json, digest, invalid,
    parse,
};
use crate::MemoryResult;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

// Keep even worst-case JSON escaping within one control row's storage budget.
const CHUNK_BYTES: usize = 32 * 1024;
const MIN_FULL_CHUNK_BYTES: usize = CHUNK_BYTES - 3;
const CONFLICT: &str = "control request ID was reused with a different prepared value";

/// Opaque reference to a private, prepared UTF-8 value. Its contents are bound to
/// the same qualified key, request ID and fingerprint as the caller's receipt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedValueRef(String);

impl PreparedValueRef {
    pub fn as_str(&self) -> &str {
        &self.0
    }

    fn for_request(key: &ControlKey, request_id: &str) -> MemoryResult<Self> {
        key.validate()?;
        if request_id.trim().is_empty() {
            return Err(invalid("preparing control state requires a request ID"));
        }
        Ok(Self(digest("prepare", &(key, request_id))?))
    }

    fn manifest_address(&self) -> MemoryResult<String> {
        Ok(format!(
            "{CONTROL_ID_PREFIX}{}",
            digest("prepare-manifest", &self.0)?
        ))
    }

    fn chunk_address(&self, content_hash: &str, index: u64) -> MemoryResult<String> {
        Ok(format!(
            "{CONTROL_ID_PREFIX}{}",
            digest("prepare-chunk", &(&self.0, content_hash, index))?
        ))
    }
}

#[derive(Serialize, Deserialize)]
struct Manifest {
    fingerprint: String,
    hash: String,
    bytes: u64,
    chunks: u64,
}

impl Manifest {
    fn validate(&self) -> MemoryResult<()> {
        if self.chunks == 0 && self.bytes == 0 {
            return Ok(());
        }
        if self.chunks == 0
            || self.chunks > self.bytes.div_ceil(MIN_FULL_CHUNK_BYTES as u64)
            || self.chunks < self.bytes.div_ceil(CHUNK_BYTES as u64)
        {
            return Err(invalid("invalid prepared control value manifest"));
        }
        Ok(())
    }
}

fn chunks(mut content: &str) -> impl Iterator<Item = &str> {
    std::iter::from_fn(move || {
        if content.is_empty() {
            return None;
        }
        let mut end = content.len().min(CHUNK_BYTES);
        while !content.is_char_boundary(end) {
            end -= 1;
        }
        let (chunk, tail) = content.split_at(end);
        content = tail;
        Some(chunk)
    })
}

impl ControlJournal {
    /// Stage a value privately before attempting its domain's head CAS. The
    /// immutable manifest is published only after every chunk has been verified.
    /// An interrupted attempt without a manifest can be regenerated with the
    /// same request. Preparation alone does not accept the domain update.
    pub async fn prepare_once(
        &self,
        key: &ControlKey,
        request_id: &str,
        fingerprint: &str,
        content: &str,
    ) -> MemoryResult<PreparedValueRef> {
        if fingerprint.trim().is_empty() {
            return Err(invalid("preparing control state requires a fingerprint"));
        }
        let reference = PreparedValueRef::for_request(key, request_id)?;
        let manifest = Manifest {
            fingerprint: fingerprint.to_owned(),
            hash: format!("{:x}", Sha256::digest(content)),
            bytes: content.len() as u64,
            chunks: chunks(content).count() as u64,
        };
        let text = checked_json(&manifest)?;
        let address = reference.manifest_address()?;
        if let Some(existing) = self.storage.read(&address).await? {
            if existing != text {
                return Err(invalid(CONFLICT));
            }
            self.storage.confirm_durable().await?;
            return Ok(reference);
        }
        for (index, chunk) in chunks(content).enumerate() {
            let address = reference.chunk_address(&manifest.hash, index as u64)?;
            self.insert_once(&address, &checked_json(&chunk)?, CONFLICT)
                .await?;
        }
        self.insert_once(&address, &text, CONFLICT).await?;
        Ok(reference)
    }

    /// Resolve a prepared value for the caller's qualified receipt. Callers must
    /// establish that the receipt is accepted before exposing it as domain state.
    pub async fn read_prepared(
        &self,
        key: &ControlKey,
        request: &ControlRequest,
    ) -> MemoryResult<String> {
        let reference = PreparedValueRef::for_request(key, &request.request_id)?;
        if request.value_ref != reference.as_str() {
            return Err(invalid("prepared control value belongs to another request"));
        }
        self.read_if_ready(&reference, &request.fingerprint)
            .await?
            .ok_or_else(|| invalid("prepared control value is incomplete"))
    }

    /// Recover a prior preparation for the same request before reading live
    /// domain state. The result is a private candidate, which can still lose CAS.
    pub async fn prepared_for_request(
        &self,
        key: &ControlKey,
        request_id: &str,
        fingerprint: &str,
    ) -> MemoryResult<Option<(PreparedValueRef, String)>> {
        let reference = PreparedValueRef::for_request(key, request_id)?;
        Ok(self
            .read_if_ready(&reference, fingerprint)
            .await?
            .map(|body| (reference, body)))
    }

    async fn read_if_ready(
        &self,
        reference: &PreparedValueRef,
        fingerprint: &str,
    ) -> MemoryResult<Option<String>> {
        let address = reference.manifest_address()?;
        let Some(text) = self.storage.read(&address).await? else {
            return Ok(None);
        };
        let manifest: Manifest = parse(&text)?;
        manifest.validate()?;
        if fingerprint != manifest.fingerprint {
            return Err(invalid(CONFLICT));
        }
        let mut output = String::new();
        for index in 0..manifest.chunks {
            let address = reference.chunk_address(&manifest.hash, index)?;
            let raw = self
                .storage
                .read(&address)
                .await?
                .ok_or_else(|| invalid("prepared control value chunk is missing"))?;
            let chunk: String = parse(&raw)?;
            if chunk.is_empty()
                || chunk.len() > CHUNK_BYTES
                || (index + 1 < manifest.chunks && chunk.len() < MIN_FULL_CHUNK_BYTES)
                || (output.len() as u64).saturating_add(chunk.len() as u64) > manifest.bytes
            {
                return Err(invalid("invalid prepared control value chunk"));
            }
            output.push_str(&chunk);
        }
        if output.len() as u64 != manifest.bytes
            || format!("{:x}", Sha256::digest(&output)) != manifest.hash
        {
            return Err(invalid("prepared control value digest does not match"));
        }
        self.storage.confirm_durable().await?;
        Ok(Some(output))
    }
}

#[cfg(test)]
mod tests {
    use artesian_test_support::TempDir;

    use super::*;
    use crate::control::{ControlKind, ControlOwner};

    #[tokio::test]
    async fn interrupted_preparation_can_be_regenerated_before_manifest_is_bound() {
        let temp = TempDir::new("durable-control-prepared-fault");
        let journal = ControlJournal::files(temp.path());
        let key = ControlKey {
            kind: ControlKind::SessionWorkingState,
            owner: ControlOwner::default(),
            logical_key: "fixture".into(),
        };
        let body = format!("{}über", "a".repeat(CHUNK_BYTES - 1));
        let reference = PreparedValueRef::for_request(&key, "request-a").unwrap();
        let part = reference
            .chunk_address(&format!("{:x}", Sha256::digest(&body)), 1)
            .unwrap();
        let file = format!("{}.json", part.strip_prefix(CONTROL_ID_PREFIX).unwrap());
        let blocked = temp.join(".artesian-control-v1").join(file);
        std::fs::create_dir_all(&blocked).unwrap();
        let request = ControlRequest {
            expected: None,
            request_id: "request-a".into(),
            fingerprint: "intent-a".into(),
            value_ref: reference.as_str().into(),
            recorded_at: None,
            visible_until: None,
        };
        assert!(
            journal
                .prepare_once(&key, "request-a", "intent-a", &body)
                .await
                .is_err()
        );
        assert!(journal.head(&key).await.unwrap().is_none());
        assert!(journal.read_prepared(&key, &request).await.is_err());
        assert!(
            journal
                .prepared_for_request(&key, "request-a", "intent-a")
                .await
                .unwrap()
                .is_none()
        );
        let reopened = ControlJournal::files(temp.path());
        let recovered = "a new deterministic result from the next attempt";
        assert_eq!(
            reopened
                .prepare_once(&key, "request-a", "intent-a", recovered)
                .await
                .unwrap(),
            reference,
        );
        assert_eq!(
            reopened.read_prepared(&key, &request).await.unwrap(),
            recovered
        );
        assert!(
            reopened
                .prepare_once(&key, "request-a", "intent-a", &body)
                .await
                .unwrap_err()
                .to_string()
                .contains(CONFLICT)
        );
    }
}
