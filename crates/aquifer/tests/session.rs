// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use aquifer::{FilesBackend, Session, SessionKey, SessionListFilter, SessionStore};
use artesian_test_support::TempDir;
use serde_json::json;

fn session_record(key: SessionKey, handed_off_from: &str, content: &str) -> Session {
    Session::new(
        key.clone(),
        json!({
            "ocf_version": "0.1",
            "agent_id": handed_off_from,
            "session": {
                "user_id": key.user_id,
                "session_id": key.session_id,
                "task_id": key.task_id,
                "handed_off_from": handed_off_from,
            },
            "created": "2026-06-22T00:00:00Z",
            "unit_source": "inline",
            "unit_refs": [],
        }),
        json!({
            "ocf_version": "0.1",
            "slots": [{"name": "task-state"}],
            "budget_tokens": 4096,
            "eviction": "lowest-score",
        }),
        json!({
            "budget_tokens": 4096,
            "token_count": 1,
            "saturation": 0.0,
            "entries": [{
                "id": "anchor-task",
                "slot": "task-state",
                "content": content,
                "tokens": 1,
                "score": 1.0,
                "resolution": "full",
                "committed_at": "2026-06-22T00:00:00Z",
            }],
        }),
        Vec::new(),
    )
}

#[tokio::test]
async fn sessions_are_loaded_by_exact_user_session_task_tuple() {
    let tempdir = TempDir::new("session-store");
    let store = SessionStore::new(Arc::new(FilesBackend::new(tempdir.path())));
    let key_a = SessionKey::new(
        Some("user-a".to_string()),
        Some("session-1".to_string()),
        Some("task-1".to_string()),
    );
    let key_b = SessionKey::new(
        Some("user-b".to_string()),
        Some("session-1".to_string()),
        Some("task-1".to_string()),
    );

    store
        .store(session_record(key_a.clone(), "codex", "state for user a"))
        .await
        .expect("session A should store");
    store
        .store(session_record(key_b.clone(), "claude", "state for user b"))
        .await
        .expect("session B should store");

    let loaded_a = store
        .load(&key_a)
        .await
        .expect("session A should load")
        .expect("session A should exist");
    let loaded_b = store
        .load(&key_b)
        .await
        .expect("session B should load")
        .expect("session B should exist");

    assert_eq!(
        loaded_a.snapshot["entries"][0]["content"],
        "state for user a"
    );
    assert_eq!(
        loaded_b.snapshot["entries"][0]["content"],
        "state for user b"
    );

    let summaries = store
        .list(SessionListFilter {
            namespace: None,
            user_id: Some("user-a".to_string()),
            ..SessionListFilter::default()
        })
        .await
        .expect("sessions should list");
    assert_eq!(summaries.len(), 1);
    assert_eq!(summaries[0].key, key_a);
}

#[tokio::test]
async fn default_session_key_round_trips_when_identity_is_unset() {
    let tempdir = TempDir::new("session-default");
    let store = SessionStore::new(Arc::new(FilesBackend::new(tempdir.path())));
    let key = SessionKey::new(None, None, None);

    store
        .store(session_record(
            key.clone(),
            "codex",
            "default session state",
        ))
        .await
        .expect("default session should store");

    let loaded = store
        .load(&key)
        .await
        .expect("default session should load")
        .expect("default session should exist");
    assert_eq!(loaded.key, key);
    assert_eq!(
        loaded.snapshot["entries"][0]["content"],
        "default session state"
    );
}

#[tokio::test]
async fn session_key_prevents_nul_collision_and_reads_legacy_checkpoint() {
    use aquifer::{
        MemoryBackend, MemoryScope, MemoryTier, SESSION_RECORD_SOURCE, SESSION_RECORD_TAG,
        StoreMemory,
    };
    use sha2::{Digest, Sha256};
    use std::collections::BTreeMap;

    let key_a = SessionKey::new(Some("a\0b".into()), Some("c".into()), Some("d".into()));
    let key_b = SessionKey::new(Some("a".into()), Some("b\0c".into()), Some("d".into()));
    assert_ne!(key_a.node_id(), key_b.node_id());

    let tempdir = TempDir::new("session-legacy-and-nul");
    let backend = Arc::new(FilesBackend::new(tempdir.path()));
    let store = SessionStore::new(backend.clone());

    assert!(
        store
            .store(session_record(key_a, "codex", "nul rejected"))
            .await
            .is_err(),
        "new writes must reject NUL bytes in session key components"
    );

    // Seed a pre-upgrade checkpoint using the old NUL-delimited SHA256 node_id.
    let key = SessionKey::new(
        Some("alice".into()),
        Some("sess-legacy".into()),
        Some("task-legacy".into()),
    );
    let mut hasher = Sha256::new();
    hasher.update(key.user_id.as_bytes());
    hasher.update([0]);
    hasher.update(key.session_id.as_bytes());
    hasher.update([0]);
    hasher.update(key.task_id.as_bytes());
    let legacy_node_id = format!("session:{:x}", hasher.finalize());
    assert_ne!(legacy_node_id, key.node_id());

    let session = session_record(key.clone(), "claude-code", "legacy checkpoint");
    backend
        .store(StoreMemory {
            content: serde_json::to_string(&session).unwrap(),
            tags: vec![SESSION_RECORD_TAG.to_string()],
            metadata: BTreeMap::from([
                ("record_type".to_string(), SESSION_RECORD_TAG.to_string()),
                ("session_format".to_string(), "ocf-json".to_string()),
            ]),
            tier: MemoryTier::L2Scenario,
            node_id: Some(legacy_node_id.clone()),
            created_at: Some(session.updated_at),
            scope: Some(MemoryScope::Session),
            agent_id: None,
            session_id: Some(key.session_id.clone()),
            task_id: Some(key.task_id.clone()),
            user_id: Some(key.user_id.clone()),
            project: None,
            source: Some(SESSION_RECORD_SOURCE.to_string()),
            author_id: None,
            confidence: Some(1.0),
            record_kind: None,
            evidence_ref: None,
            supersedes_id: None,
            relations: Vec::new(),
        })
        .await
        .unwrap();

    let loaded = store
        .load(&key)
        .await
        .expect("legacy load ok")
        .expect("legacy checkpoint should load");
    assert_eq!(loaded.key, key);
    assert_eq!(
        loaded.snapshot["entries"][0]["content"],
        "legacy checkpoint"
    );

    let listed = store
        .list_with_node_ids(SessionListFilter::default())
        .await
        .expect("legacy list ok");
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].0.key, key);
    let legacy_id = legacy_node_id;
    assert_eq!(
        listed[0].1.as_str(),
        legacy_id.as_str(),
        "list_with_node_ids() must preserve the loaded legacy checkpoint node_id"
    );
    let (loaded_with_id, actual_node_id) = store
        .load_with_node_id(&key)
        .await
        .expect("legacy load_with_node_id ok")
        .expect("legacy checkpoint should load");
    assert_eq!(loaded_with_id.key, key);
    assert_eq!(actual_node_id, legacy_id);
    assert_ne!(actual_node_id, key.node_id());
}
