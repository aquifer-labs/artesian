// SPDX-License-Identifier: Apache-2.0

//! Shared Qdrant REST, checkpoint, and control/compat point helpers used by
//! `compile_corpus` and `migrate_v2`.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use anyhow::{Context, Result, bail};
pub(crate) use aquifer::COMPAT_POINT_ID;
use aquifer::constants::{ENTITY_KIND_COMPAT, ENTITY_KIND_CONTROL};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub(crate) const CONTROL_KIND: &str = "artesian.control.v1";
pub(crate) const CONTROL_ID_PREFIX: &str = "artesian-control-v1:";
pub(crate) const COMPAT_KIND: &str = "artesian.compat";
pub(crate) const COMPAT_KIND_V1: &str = "artesian.compat.v1";

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct CheckpointState {
    pub(crate) offsets: BTreeMap<String, Value>,
}

pub(crate) fn non_empty_str(val: Option<&Value>) -> Option<&str> {
    val.and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

pub(crate) fn is_compat_point(
    id: &str,
    kind: Option<&str>,
    entity_kind: Option<&str>,
    node_id: Option<&str>,
) -> bool {
    id == COMPAT_POINT_ID
        || id.starts_with(COMPAT_POINT_ID)
        || node_id == Some(COMPAT_POINT_ID)
        || node_id.is_some_and(|n| n.starts_with(COMPAT_POINT_ID))
        || kind == Some(COMPAT_KIND)
        || kind == Some(COMPAT_KIND_V1)
        || entity_kind == Some(ENTITY_KIND_COMPAT)
}

pub(crate) fn is_control_point(
    id: &str,
    kind: Option<&str>,
    entity_kind: Option<&str>,
    node_id: Option<&str>,
) -> bool {
    kind == Some(CONTROL_KIND)
        || entity_kind == Some(ENTITY_KIND_CONTROL)
        || id.starts_with(CONTROL_ID_PREFIX)
        || node_id.is_some_and(|n| n.starts_with(CONTROL_ID_PREFIX))
}

pub(crate) fn apply_auth(
    req: reqwest::RequestBuilder,
    api_key: Option<&str>,
) -> reqwest::RequestBuilder {
    match api_key {
        Some(key) if !key.is_empty() => req.header("api-key", key),
        _ => req,
    }
}

pub(crate) fn load_checkpoint(path: Option<&Path>) -> Result<CheckpointState> {
    let Some(path) = path else {
        return Ok(CheckpointState::default());
    };
    if !path.exists() {
        return Ok(CheckpointState::default());
    }
    let raw = fs::read_to_string(path)
        .with_context(|| format!("failed to read checkpoint file {}", path.display()))?;
    serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse checkpoint file {}", path.display()))
}

pub(crate) fn sync_parent_dir(dir: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        let target = if dir.as_os_str().is_empty() {
            Path::new(".")
        } else {
            dir
        };
        let handle = fs::File::open(target)?;
        handle.sync_all()?;
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
    }
    Ok(())
}

pub(crate) fn save_checkpoint(path: Option<&Path>, state: &CheckpointState) -> Result<()> {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let Some(path) = path else {
        return Ok(());
    };
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    if let Some(p) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(p)?;
    }
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("checkpoint");
    let raw = serde_json::to_string_pretty(state)?;
    let mut opened = None;
    for _ in 0..1024 {
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let candidate = parent.join(format!(".{file_name}.{}.{seq}.tmp", std::process::id()));
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => {
                opened = Some((candidate, file));
                break;
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(err).with_context(|| {
                    format!(
                        "failed to create checkpoint temp file {}",
                        candidate.display()
                    )
                });
            }
        }
    }
    let (tmp, mut file) = opened
        .with_context(|| format!("failed to allocate unique temp file for {}", path.display()))?;
    if let Err(err) = (|| -> std::io::Result<()> {
        use std::io::Write;
        file.write_all(raw.as_bytes())?;
        file.sync_all()
    })() {
        drop(file);
        let _ = fs::remove_file(&tmp);
        return Err(err)
            .with_context(|| format!("failed to write checkpoint file {}", tmp.display()));
    }
    drop(file);
    if let Err(err) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(err)
            .with_context(|| format!("failed to replace checkpoint file {}", path.display()));
    }
    sync_parent_dir(parent)
        .with_context(|| format!("failed to sync checkpoint directory {}", parent.display()))?;
    Ok(())
}

pub(crate) fn is_valid_qdrant_uuid(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() != 36 {
        return false;
    }
    bytes.iter().enumerate().all(|(idx, b)| match idx {
        8 | 13 | 18 | 23 => *b == b'-',
        _ => b.is_ascii_hexdigit(),
    })
}

pub(crate) fn scroll_cursor_key(offset: &Value) -> String {
    match offset {
        Value::String(s) => format!("s:{s}"),
        Value::Number(n) => format!("n:{n}"),
        other => other.to_string(),
    }
}

pub(crate) fn parse_scroll_response(
    scroll_url: &str,
    data: &Value,
    prev_offset: Option<&Value>,
) -> Result<(Vec<Value>, Option<Value>)> {
    let result = data
        .get("result")
        .and_then(Value::as_object)
        .with_context(|| {
            format!("Qdrant scroll response at {scroll_url} missing /result object")
        })?;
    let points = result
        .get("points")
        .and_then(Value::as_array)
        .with_context(|| {
            format!("Qdrant scroll response at {scroll_url} missing /result/points array")
        })?
        .clone();
    for (idx, pt) in points.iter().enumerate() {
        let obj = pt.as_object().with_context(|| {
            format!("Qdrant scroll response at {scroll_url} has non-object point at index {idx}")
        })?;
        match obj.get("id") {
            Some(Value::String(s)) if is_valid_qdrant_uuid(s) => {}
            Some(Value::Number(n)) if n.is_u64() => {}
            other => {
                bail!(
                    "Qdrant scroll response at {scroll_url} has invalid point id at index {idx}: {other:?}"
                );
            }
        }
        if !obj.get("payload").is_some_and(Value::is_object) {
            bail!(
                "Qdrant scroll response at {scroll_url} is missing object payload at index {idx}"
            );
        }
    }
    let next_offset = match result.get("next_page_offset") {
        None => {
            bail!(
                "Qdrant scroll response at {scroll_url} missing explicit next_page_offset (expected null, UUID string, or integer point ID)"
            );
        }
        Some(Value::Null) => None,
        Some(Value::String(s)) if is_valid_qdrant_uuid(s) => Some(Value::String(s.clone())),
        Some(Value::Number(n)) if n.is_u64() => Some(Value::Number(n.clone())),
        Some(other) => {
            bail!("Qdrant scroll response at {scroll_url} has invalid next_page_offset: {other}");
        }
    };
    if points.is_empty()
        && let Some(ref next) = next_offset
    {
        bail!(
            "Qdrant scroll response at {scroll_url} returned empty page with non-null next_page_offset: {next}"
        );
    }
    if let (Some(prev), Some(next)) = (prev_offset, next_offset.as_ref())
        && prev == next
    {
        bail!("Qdrant scroll at {scroll_url} returned non-advancing next_page_offset: {next}");
    }
    Ok((points, next_offset))
}

pub(crate) async fn scroll_points_page(
    client: &Client,
    scroll_url: &str,
    api_key: Option<&str>,
    batch_size: usize,
    with_vector: bool,
    offset: Option<&Value>,
) -> Result<(Vec<Value>, Option<Value>)> {
    let mut body = json!({
        "limit": batch_size,
        "with_payload": true,
        "with_vector": with_vector,
    });
    if let Some(off) = offset {
        body["offset"] = off.clone();
    }
    let resp = apply_auth(client.post(scroll_url).json(&body), api_key)
        .send()
        .await
        .with_context(|| format!("POST {scroll_url} failed"))?;
    let status = resp.status();
    let data: Value = resp
        .json()
        .await
        .with_context(|| format!("invalid JSON from POST {scroll_url}"))?;
    if !status.is_success() {
        bail!("Qdrant scroll failed ({status}) at {scroll_url}: {data}");
    }
    parse_scroll_response(scroll_url, &data, offset)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn save_checkpoint_does_not_overwrite_predictable_tmp_file() {
        let dir = artesian_test_support::TempDir::new("qdrant-ops-ckpt");
        let ckpt = dir.path().join("progress.json");
        let sentinel = dir.path().join("progress.tmp");
        fs::write(&sentinel, "do-not-touch").unwrap();

        let state = CheckpointState::default();
        save_checkpoint(Some(&ckpt), &state).unwrap();

        assert_eq!(fs::read_to_string(&sentinel).unwrap(), "do-not-touch");
        assert!(ckpt.exists());
    }

    #[test]
    fn parse_scroll_response_rejects_malformed_schema_and_non_advancing_offset() {
        let url = "http://localhost:6333/collections/test/points/scroll";
        // Missing /result object.
        assert!(parse_scroll_response(url, &json!({}), None).is_err());
        // Missing /result/points array.
        assert!(parse_scroll_response(url, &json!({"result": {}}), None).is_err());
        // Wrongly typed /result/points.
        assert!(parse_scroll_response(url, &json!({"result": {"points": {}}}), None).is_err());
        // Invalid next_page_offset type.
        assert!(
            parse_scroll_response(
                url,
                &json!({"result": {"points": [], "next_page_offset": true}}),
                None
            )
            .is_err()
        );
        // Empty string next_page_offset rejected.
        assert!(
            parse_scroll_response(
                url,
                &json!({"result": {"points": [], "next_page_offset": ""}}),
                None
            )
            .is_err()
        );
        // Non-advancing offset rejected.
        let prev = json!("00000000-0000-0000-0000-000000000001");
        assert!(
            parse_scroll_response(
                url,
                &json!({"result": {"points": [], "next_page_offset": "00000000-0000-0000-0000-000000000001"}}),
                Some(&prev)
            )
            .is_err()
        );
        // Valid page with integer offset advances cleanly.
        let (pts, next) = parse_scroll_response(
            url,
            &json!({"result": {"points": [{"id": 1, "payload": {}}], "next_page_offset": 42}}),
            Some(&json!(1)),
        )
        .unwrap();
        assert_eq!(pts.len(), 1);
        assert_eq!(next, Some(json!(42)));
        // Valid final page with explicit null offset terminates cleanly.
        let (pts, next) = parse_scroll_response(
            url,
            &json!({"result": {"points": [], "next_page_offset": null}}),
            Some(&json!(42)),
        )
        .unwrap();
        assert!(pts.is_empty());
        assert_eq!(next, None);
        // Valid UUID string ID and cursor accepted.
        let uuid_a = "11111111-2222-3333-4444-555555555555";
        let uuid_b = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee";
        let (pts, next) = parse_scroll_response(
            url,
            &json!({"result": {"points": [{"id": uuid_a, "payload": {"k": "v"}}], "next_page_offset": uuid_b}}),
            None,
        )
        .unwrap();
        assert_eq!(pts.len(), 1);
        assert_eq!(next, Some(json!(uuid_b)));
        // Omitted next_page_offset must be rejected (never treated as completion).
        assert!(
            parse_scroll_response(
                url,
                &json!({"result": {"points": [{"id": 1, "payload": {}}]}}),
                None
            )
            .is_err()
        );
        // Negative or floating-point next_page_offset rejected.
        assert!(
            parse_scroll_response(
                url,
                &json!({"result": {"points": [{"id": 1, "payload": {}}], "next_page_offset": -1}}),
                None
            )
            .is_err()
        );
        assert!(
            parse_scroll_response(
                url,
                &json!({"result": {"points": [{"id": 1, "payload": {}}], "next_page_offset": 1.5}}),
                None
            )
            .is_err()
        );
        // Non-UUID string ID and non-UUID string cursor rejected.
        assert!(
            parse_scroll_response(
                url,
                &json!({"result": {"points": [{"id": "not-a-uuid", "payload": {}}], "next_page_offset": null}}),
                None
            )
            .is_err()
        );
        assert!(
            parse_scroll_response(
                url,
                &json!({"result": {"points": [{"id": 1, "payload": {}}], "next_page_offset": "cursor-2"}}),
                None
            )
            .is_err()
        );
        // Empty page with non-null next_page_offset is contradictory and rejected.
        assert!(
            parse_scroll_response(
                url,
                &json!({"result": {"points": [], "next_page_offset": uuid_b}}),
                None
            )
            .is_err()
        );
        // Non-object point, missing/invalid id, and omitted/null/non-object payload rejected.
        assert!(
            parse_scroll_response(
                url,
                &json!({"result": {"points": ["bad"], "next_page_offset": null}}),
                None
            )
            .is_err()
        );
        assert!(
            parse_scroll_response(
                url,
                &json!({"result": {"points": [{"payload": {}}], "next_page_offset": null}}),
                None
            )
            .is_err()
        );
        assert!(
            parse_scroll_response(
                url,
                &json!({"result": {"points": [{"id": 1}], "next_page_offset": null}}),
                None
            )
            .is_err()
        );
        assert!(
            parse_scroll_response(
                url,
                &json!({"result": {"points": [{"id": 1, "payload": null}], "next_page_offset": null}}),
                None
            )
            .is_err()
        );
        assert!(
            parse_scroll_response(
                url,
                &json!({"result": {"points": [{"id": 1, "payload": "bad"}], "next_page_offset": null}}),
                None
            )
            .is_err()
        );
        // Cursor keys distinguish string "42" from integer 42.
        assert_ne!(
            scroll_cursor_key(&json!("42")),
            scroll_cursor_key(&json!(42))
        );
    }
}
