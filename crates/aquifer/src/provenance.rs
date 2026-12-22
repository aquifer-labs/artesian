// SPDX-License-Identifier: Apache-2.0

//! Server-side writer provenance stamped onto memory mutations.

#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    sync::atomic::{AtomicU64, Ordering},
};

use chrono::Utc;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const PROVENANCE_METADATA_KEY: &str = "provenance";

static WRITE_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WriteProvenance {
    pub artesian_version: String,
    pub entrypoint: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_version: Option<String>,
    pub write_id: String,
    pub written_at: String,
}

impl WriteProvenance {
    pub fn new(
        entrypoint: impl Into<String>,
        client_name: Option<String>,
        client_version: Option<String>,
    ) -> Self {
        let entrypoint = entrypoint.into();
        let now = Utc::now();
        let write_id = new_write_id(&entrypoint, now.timestamp_nanos_opt().unwrap_or_default());
        Self {
            artesian_version: env!("CARGO_PKG_VERSION").to_string(),
            entrypoint,
            client_name: client_name.filter(|value| !value.trim().is_empty()),
            client_version: client_version.filter(|value| !value.trim().is_empty()),
            write_id,
            written_at: now.to_rfc3339(),
        }
    }
}

/// Stamp server-derived provenance into `metadata["provenance"]` as compact JSON.
///
/// Always replaces any caller-supplied `"provenance"` key so writers cannot spoof origin.
pub fn stamp_provenance(metadata: &mut BTreeMap<String, String>, provenance: WriteProvenance) {
    if let Ok(encoded) = serde_json::to_string(&provenance) {
        metadata.insert(PROVENANCE_METADATA_KEY.to_string(), encoded);
    }
}

fn new_write_id(entrypoint: &str, nanos: i64) -> String {
    let seq = WRITE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut hasher = Sha256::new();
    hasher.update(entrypoint.as_bytes());
    hasher.update(nanos.to_le_bytes());
    hasher.update(std::process::id().to_le_bytes());
    hasher.update(seq.to_le_bytes());
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(24);
    for byte in &digest[..12] {
        use std::fmt::Write as _;
        let _ = write!(hex, "{byte:02x}");
    }
    hex
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stamp_provenance_replaces_spoofed_value_without_clobbering_user_keys() {
        let mut metadata = BTreeMap::from([
            ("ticket".to_string(), "ART-58".to_string()),
            (
                "provenance".to_string(),
                "{\"client\":\"fake\"}".to_string(),
            ),
        ]);
        let p1 = WriteProvenance::new(
            "mcp:memory.store",
            Some("claude-code".into()),
            Some("2.0.0".into()),
        );
        stamp_provenance(&mut metadata, p1.clone());
        assert_eq!(metadata.get("ticket").map(String::as_str), Some("ART-58"));
        let decoded: WriteProvenance =
            serde_json::from_str(metadata.get(PROVENANCE_METADATA_KEY).expect("present"))
                .expect("valid json");
        assert_eq!(decoded.entrypoint, "mcp:memory.store");
        assert_eq!(decoded.client_name.as_deref(), Some("claude-code"));
        assert_eq!(decoded.client_version.as_deref(), Some("2.0.0"));

        let p2 = WriteProvenance::new("mcp:memory.store", None, None);
        assert_ne!(p1.write_id, p2.write_id);
    }
}
