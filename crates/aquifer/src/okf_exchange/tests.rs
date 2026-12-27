// SPDX-License-Identifier: Apache-2.0

use super::*;
use serde_json::json;

fn legacy(id: &str) -> Value {
    json!({"id":id,"node_id":"shared-node","content":"Memory fixture.","tags":["test"],"metadata":{},"tier":"l1-atom","created_at":"2024-01-02T03:04:05Z"})
}

#[test]
fn legacy_payload_and_noncanonical_point_ids_roundtrip_without_losing_metadata() {
    let address = Address::Number(74);
    let mut payload = legacy("legacy");
    payload["foreign"] = json!({"nested":[null,true,7]});
    payload["metadata"][TRANSPORT] = json!("occupied by user");
    let record = decode(&address, payload.clone()).unwrap();
    assert_eq!(record.state, MemoryState::Active);
    assert!(record.author_id.is_none());
    assert_eq!(record.access_count, 0);
    let incoming = Incoming::new(record.clone()).unwrap();
    assert_eq!(incoming.address, address);
    let restored = incoming.payload().unwrap();
    for (k, v) in payload.as_object().unwrap() {
        assert_eq!(restored.get(k), Some(v), "{k}");
    }
    assert_eq!(decode(&address, restored).unwrap(), record);
    let mut malformed = payload;
    malformed.as_object_mut().unwrap().remove("tier");
    assert!(decode(&address, malformed).is_err());
}

#[test]
fn same_node_and_distinct_memory_ids_are_separate_native_records() {
    let a = decode(&Address::canonical("one"), legacy("one")).unwrap();
    let b = decode(&Address::canonical("two"), legacy("two")).unwrap();
    assert_eq!(a.node_id, b.node_id);
    assert_ne!(a.id, b.id);
    assert_ne!(
        Incoming::new(a).unwrap().address,
        Incoming::new(b).unwrap().address
    );
}

#[test]
fn revisions_identify_the_selected_predecessor_when_logical_nodes_repeat() {
    let revision_of = |id| {
        let parent = decode(&Address::canonical(id), legacy(id)).unwrap();
        let base = Incoming::new(parent).unwrap();
        let revision = make_revision(&base).unwrap();
        assert_eq!(revision.record.metadata[crate::okf::REVISION_PARENT_ID], id);
        assert!(
            revision
                .record
                .relations
                .iter()
                .any(|r| r.predicate == "revision_of"
                    && r.subject == revision.record.node_id
                    && r.object == base.record.node_id)
        );
        revision
    };
    let one = revision_of("one");
    let two = revision_of("two");
    assert_ne!(one.record.id, two.record.id);
    assert_eq!(one.record.id, revision_of("one").record.id);
    let next = make_revision(&one).unwrap();
    assert_eq!(
        next.record.metadata[crate::okf::REVISION_PARENT_ID],
        one.record.id.as_str()
    );
}

#[test]
fn curation_excludes_history_chunks_and_private_scopes() {
    let mut r = decode(&Address::canonical("one"), legacy("one")).unwrap();
    assert_eq!(curated_skip(&r), None);
    for tier in [MemoryTier::L2Scenario, MemoryTier::L3Project] {
        r.tier = tier;
        assert_eq!(curated_skip(&r), None);
    }
    r.tier = MemoryTier::L0Raw;
    assert_eq!(curated_skip(&r), Some("raw"));
    r.tier = MemoryTier::L1Atom;
    for state in [MemoryState::Archived, MemoryState::Retracted] {
        r.state = state;
        assert_eq!(curated_skip(&r), Some("lifecycle"));
    }
    r.state = MemoryState::Active;
    for scope in [MemoryScope::Agent, MemoryScope::Session, MemoryScope::Task] {
        r.scope = Some(scope);
        assert_eq!(curated_skip(&r), Some("scope"));
    }
    r.scope = Some(MemoryScope::Shared);
    assert_eq!(curated_skip(&r), None);
    r.metadata.insert("chunk_count".into(), "3".into());
    r.metadata.insert("chunk_index".into(), "0".into());
    assert_eq!(curated_skip(&r), Some("chunk"));
}

#[test]
fn project_assignment_requires_a_handwritten_concept() {
    let a = decode(&Address::canonical("one"), legacy("one")).unwrap();
    assert!(import_scope(a.clone(), Some("a")).is_none());
    assert_eq!(import_scope(a.clone(), None).unwrap(), a);
    let mut native = a;
    native.project = Some("original".into());
    assert!(import_scope(native.clone(), Some("other")).is_none());
    assert_eq!(
        import_scope(native.clone(), Some("original")).unwrap(),
        native
    );
    let dir = artesian_test_support::TempDir::new("okf-manual-project");
    std::fs::write(
        dir.path().join("memo.md"),
        "---\ntype: Concept\n---\nA handwritten idea.\n",
    )
    .unwrap();
    let raw = OkfBackend::new(dir.path()).records().unwrap().remove(0);
    assert!(crate::okf::is_manual_concept(&raw));
    let a = import_scope(raw.clone(), Some("a")).unwrap();
    let b = import_scope(raw.clone(), Some("b")).unwrap();
    assert_ne!(a.id, b.id);
    assert_eq!(a, import_scope(raw, Some("a")).unwrap());
}

#[test]
fn compatibility_sentinel_is_checked_and_insert_only_requires_server_support() {
    let id = Address::canonical(COMPAT_POINT_ID);
    let mut payload = serde_json::to_value(CollectionCompat::current()).unwrap();
    payload["kind"] = json!("artesian.compat");
    assert_eq!(
        service_compat("fixture", &id, &payload).unwrap(),
        Some(CollectionCompat::current())
    );
    payload["kind"] = json!("unrelated");
    assert!(service_compat("fixture", &id, &payload).is_err());
    assert!(Incoming::new(serde_json::from_value(legacy(COMPAT_POINT_ID)).unwrap()).is_err());
    assert!(supports_insert_only("1.17.0"));
    assert!(supports_insert_only("1.18.0"));
    assert!(!supports_insert_only("1.16.8"));
    assert!(!supports_insert_only("1.17.0-rc.1"));
    assert!(!supports_insert_only("1.17"));
    assert!(supports_insert_only("1.18.0+build"));
    assert!(!supports_insert_only("unknown"));
}

#[tokio::test]
#[ignore = "requires an isolated Qdrant 1.17+ and a cached E5 model"]
async fn disposable_qdrant_pages_conflicts_and_round_trip() {
    use crate::{MemoryBackend, QdrantVectorStoreConfig, VectorCollection};
    use artesian_test_support::TempDir;
    let grpc =
        std::env::var("ARTESIAN_OKF_TEST_GRPC_URL").expect("disposable, explicit gRPC endpoint");
    let rest =
        std::env::var("ARTESIAN_OKF_TEST_REST_URL").expect("disposable, explicit REST endpoint");
    for url in [&grpc, &rest] {
        let port = url
            .strip_prefix("http://127.0.0.1:")
            .and_then(|v| v.parse::<u16>().ok())
            .expect("loopback test endpoint");
        assert!(![6333, 6334].contains(&port));
    }
    let mut config = QdrantVectorStoreConfig::new(grpc);
    config.rest_url = Some(rest);
    config.api_key = Some(std::env::var("ARTESIAN_OKF_TEST_KEY").expect("test-only API key"));
    let store = QdrantVectorStore::connect(config).unwrap();
    let source = format!("okf_exchange_{}_source", std::process::id());
    let target = format!("okf_exchange_{}_target", std::process::id());
    for c in [&source, &target] {
        assert!(!store.client().collection_exists(c).await.unwrap());
    }
    // Exercise an unnamed legacy source and a newly created named target.
    store
        .client()
        .create_collection(
            qdrant_client::qdrant::CreateCollectionBuilder::new(&source).vectors_config(
                qdrant_client::qdrant::VectorParamsBuilder::new(
                    CollectionCompat::current().dimensions as u64,
                    qdrant_client::qdrant::Distance::Cosine,
                ),
            ),
        )
        .await
        .unwrap();
    prepare_target(&store, &source, &CollectionCompat::current())
        .await
        .unwrap();
    let mut points = Vec::new();
    let vector = vec![0.0; CollectionCompat::current().dimensions];
    for i in 1..=PAGE + 1 {
        let mut p = legacy(&format!("row-{i}"));
        p["project"] = json!("selected");
        p["extra"] = json!({"nested":[false,7]});
        points.push(point(&Address::Number(i as u64), vector.clone(), p).unwrap());
    }
    for (i, key, value) in [
        (200, "state", json!("retracted")),
        (201, "tier", json!("l0-raw")),
        (202, "scope", json!("agent")),
        (
            203,
            "metadata",
            json!({"chunk_count":"3","chunk_index":"0"}),
        ),
        (204, "project", json!("shared")),
    ] {
        let mut p = legacy(&format!("row-{i}"));
        p["project"] = json!("selected");
        p[key] = value;
        points.push(point(&Address::Number(i), vector.clone(), p).unwrap());
    }
    insert_only(&store, &source, points).await.unwrap();
    // A recall of a legacy numeric-ID point may update only access telemetry. A stale hit
    // must not roll the point back, even when submitted with a later wall clock timestamp.
    let raw = || {
        store.client().get_points(
            GetPointsBuilder::new(&source, vec![1u64.into()])
                .with_payload(true)
                .with_vectors(true),
        )
    };
    let before = raw().await.unwrap().result.remove(0);
    let initial = json_from_payload(before.payload).unwrap();
    let old = decode(&Address::Number(1), initial.clone()).unwrap();
    let hit = crate::SearchHit::keyword(old, 1.0);
    let now = chrono::Utc::now();
    store
        .record_access(&source, std::slice::from_ref(&hit), now)
        .await
        .unwrap();
    store
        .record_access(
            &source,
            std::slice::from_ref(&hit),
            now + chrono::Duration::minutes(1),
        )
        .await
        .unwrap();
    let after = raw().await.unwrap().result.remove(0);
    assert_eq!(before.vectors, after.vectors);
    let mut updated = json_from_payload(after.payload).unwrap();
    let props = updated.as_object_mut().unwrap();
    assert_eq!(props.remove("access_count"), Some(json!(1)));
    assert_eq!(props.remove("last_access"), Some(json!(now)));
    assert_eq!(initial, updated);
    let temp = TempDir::new("okf-live");
    let curated = OkfBackend::new(temp.path().join("curated"));
    let ex = export_qdrant_okf(&store, &source, &curated, Some("selected"), false, false)
        .await
        .unwrap();
    assert_eq!((ex.written, ex.skipped), (PAGE + 1, 5));
    for key in ["service", "raw", "scope", "lifecycle", "chunk"] {
        assert_eq!(ex.skipped_by_reason[key], 1);
    }
    assert_eq!(
        export_qdrant_okf(&store, &source, &curated, Some("selected"), false, false)
            .await
            .unwrap()
            .unchanged,
        PAGE + 1
    );
    let history = OkfBackend::new(temp.path().join("history"));
    let full = export_qdrant_okf(&store, &source, &history, Some("selected"), true, true)
        .await
        .unwrap();
    assert_eq!((full.written, full.skipped), (PAGE + 5, 1));
    assert!(!temp.path().join("history").exists());
    let mut examples = curated.records().unwrap();
    examples.truncate(2);
    assert_eq!(examples[0].node_id, examples[1].node_id);
    assert_ne!(examples[0].id, examples[1].id);
    examples[0].last_access = Some(examples[0].created_at);
    examples[0].access_count = 31;
    examples[0].useful_count = 2;
    examples[0].state = MemoryState::Archived;
    let mini = OkfBackend::new(temp.path().join("mini"));
    mini.write_records(&examples, false).unwrap();
    assert_eq!(
        import_qdrant_okf(&store, &target, &mini, Some("selected"), true)
            .await
            .unwrap()
            .written,
        2
    );
    assert!(!store.client().collection_exists(&target).await.unwrap());
    assert_eq!(
        import_qdrant_okf(&store, &target, &mini, Some("selected"), false)
            .await
            .unwrap()
            .written,
        2
    );
    assert_eq!(
        import_qdrant_okf(&store, &target, &mini, Some("selected"), false)
            .await
            .unwrap()
            .unchanged,
        2
    );
    let restored = OkfBackend::new(temp.path().join("restored"));
    assert_eq!(
        export_qdrant_okf(&store, &target, &restored, None, true, false)
            .await
            .unwrap()
            .written,
        2
    );
    let again = restored.records().unwrap();
    assert_eq!(again, mini.records().unwrap());
    let mut changed = examples[0].clone();
    changed.content = "A conflicting edit.".into();
    let extra = decode(&Address::canonical("new"), legacy("new")).unwrap();
    let collision = OkfBackend::new(temp.path().join("collision"));
    collision
        .write_records(&[changed.clone(), extra], false)
        .unwrap();
    let conflict = import_qdrant_okf(&store, &target, &collision, None, false)
        .await
        .unwrap();
    assert_eq!(
        (conflict.written, conflict.conflicts),
        (0, vec![changed.id.to_string()])
    );
    assert_eq!(
        export_qdrant_okf(&store, &target, &restored, None, true, false)
            .await
            .unwrap()
            .unchanged,
        2
    );
    // Revisions are additive, explicitly scoped and repeatable, including a metadata-only edit.
    let mut edited = examples[0].clone();
    edited.tags.push("editorial-change".into());
    let revision_bundle = OkfBackend::new(temp.path().join("revision-input"));
    revision_bundle
        .write_records(&[edited.clone()], false)
        .unwrap();
    let selected = vec![edited.id.to_string()];
    let original_id = edited.id.to_string();
    assert!(
        import_qdrant_okf_with_revisions(
            &store,
            &target,
            &revision_bundle,
            None,
            false,
            &["unknown-record".into()]
        )
        .await
        .is_err()
    );
    let blocked = import_qdrant_okf(&store, &target, &revision_bundle, None, false)
        .await
        .unwrap();
    assert_eq!(blocked.conflicts, selected);
    assert_eq!(blocked.written, 0);
    let plan =
        import_qdrant_okf_with_revisions(&store, &target, &revision_bundle, None, true, &selected)
            .await
            .unwrap();
    assert_eq!(plan.written, 1);
    let new_id = plan.revisions[&original_id].clone();
    assert_ne!(new_id, original_id);
    assert!(store.get(&target, &new_id).await.unwrap().is_none());
    let saved =
        import_qdrant_okf_with_revisions(&store, &target, &revision_bundle, None, false, &selected)
            .await
            .unwrap();
    assert_eq!(saved.written, 1);
    assert_eq!(saved.revisions, plan.revisions);
    let repeat =
        import_qdrant_okf_with_revisions(&store, &target, &revision_bundle, None, false, &selected)
            .await
            .unwrap();
    assert_eq!((repeat.written, repeat.unchanged), (0, 1));
    assert_eq!(repeat.revisions, plan.revisions);
    let mut foreign = edited.clone();
    foreign.project = Some("different-owner".into());
    let unsafe_bundle = OkfBackend::new(temp.path().join("foreign-owner"));
    unsafe_bundle.write_records(&[foreign], false).unwrap();
    let refused =
        import_qdrant_okf_with_revisions(&store, &target, &unsafe_bundle, None, false, &selected)
            .await
            .unwrap();
    assert_eq!(refused.conflicts, selected);
    assert!(refused.revisions.is_empty());
    let archive = OkfBackend::new(temp.path().join("archive"));
    assert_eq!(
        export_qdrant_okf(&store, &target, &archive, None, true, false)
            .await
            .unwrap()
            .written,
        3
    );
    let archive_records = archive.records().unwrap();
    let original = archive_records.iter().find(|r| r.id == edited.id).unwrap();
    let revision = archive_records
        .iter()
        .find(|r| r.id.as_str() == new_id)
        .unwrap();
    assert_eq!(original.tags, examples[0].tags);
    assert_eq!(revision.tags, edited.tags);
    assert_eq!(
        revision.metadata[crate::okf::REVISION_PARENT_ID],
        original_id
    );
    assert_ne!(original.node_id, revision.node_id);
    let parents = archive.neighbors(revision.id.as_str(), 1).await.unwrap();
    assert_eq!(
        parents.iter().map(|p| &p.id).collect::<Vec<_>>(),
        [&original.id]
    );
    assert!(
        revision
            .relations
            .iter()
            .any(|r| r.predicate == "revision_of"
                && r.object == original.node_id
                && r.subject == revision.node_id)
    );
    let fresh = format!("okf_exchange_{}_revision_copy", std::process::id());
    assert_eq!(
        import_qdrant_okf(&store, &fresh, &archive, None, false)
            .await
            .unwrap()
            .written,
        3
    );
    assert_eq!(
        import_qdrant_okf(&store, &fresh, &archive, None, false)
            .await
            .unwrap()
            .unchanged,
        3
    );
    let mut left = decode(&Address::canonical("race"), legacy("race")).unwrap();
    let mut right = left.clone();
    left.content = "Candidate A".into();
    right.content = "Candidate B".into();
    let a = OkfBackend::new(temp.path().join("race-a"));
    a.write_records(&[left], false).unwrap();
    let b = OkfBackend::new(temp.path().join("race-b"));
    b.write_records(&[right], false).unwrap();
    let (a, b) = tokio::join!(
        import_qdrant_okf(&store, &target, &a, None, false),
        import_qdrant_okf(&store, &target, &b, None, false)
    );
    let (a, b) = (a.unwrap(), b.unwrap());
    assert_eq!(a.written + b.written, 1);
    assert_eq!(a.conflicts.len() + b.conflicts.len(), 1);
    let stored = store.get(&target, "race").await.unwrap().unwrap();
    assert_eq!(
        stored.payload["content"],
        if a.written == 1 {
            "Candidate A"
        } else {
            "Candidate B"
        }
    );
    let malformed = point(
        &Address::Number(2000),
        vector,
        json!({"project":"selected","id":"unreadable"}),
    )
    .unwrap();
    insert_only(&store, &source, vec![malformed]).await.unwrap();
    let rejected = OkfBackend::new(temp.path().join("rejected"));
    assert!(
        export_qdrant_okf(&store, &source, &rejected, None, true, false)
            .await
            .is_err()
    );
    assert!(!temp.path().join("rejected").exists());
    let wrong = format!("okf_exchange_{}_wrong", std::process::id());
    store
        .ensure_collection(VectorCollection {
            name: wrong.clone(),
            dimensions: 2,
            distance: crate::Distance::Cosine,
            quantization: Default::default(),
        })
        .await
        .unwrap();
    assert!(
        import_qdrant_okf(&store, &wrong, &mini, None, false)
            .await
            .is_err()
    );
}

#[test]
fn import_keeps_newer_destination_telemetry_and_detects_conflicting_content() {
    let source = decode(&Address::canonical("one"), legacy("one")).unwrap();
    let mut remote = source.clone();
    remote.access_count = 5;
    remote.useful_count = 1;
    remote.last_access = Some(remote.created_at);
    assert!(represented_by(&source, remote.clone()).unwrap());
    assert!(represented_by(&remote, source.clone()).unwrap());
    remote.content.push_str("Unrelated correction.");
    assert!(!represented_by(&source, remote).unwrap());
}

#[test]
fn scoped_record_with_extension_fields_preserves_identity_on_roundtrip() {
    let scope = crate::ResolvedScope::parse("memories/owner/personal/project").unwrap();
    let boundary = scope.boundary_id.clone().expect("boundary");
    let id = scope.point_digest("logical-ext-1").unwrap();
    let address = Address::canonical(&id);
    let payload = json!({
        "id": id,
        "node_id": "node:ext-1",
        "content": "Scoped memory with extension fields.",
        "tags": ["schema"],
        "metadata": {
            TRANSPORT: "user-owned-transport-value"
        },
        "tier": "l1-atom",
        "created_at": "2025-02-03T04:05:06Z",
        "project": scope.namespace_path,
        "user_id": scope.owner,
        "entity_kind": "memory",
        "namespace_path": scope.namespace_path,
        "boundary_id": boundary,
        "tenant_partition": boundary,
        "point_digest": id,
        "okf_type": "decision",
        "lifecycle_state": "active",
        "entity_refs": ["Qdrant", "Artesian"],
        "v2_future_field": {"nested": [1, true, "ok"]}
    });

    let exported = decode(&address, payload.clone()).expect("decode scoped with extensions");
    assert!(
        exported.metadata.contains_key(TRANSPORT),
        "extension fields must populate transport envelope"
    );
    let incoming = Incoming::new(exported.clone()).expect("reimport with transport envelope");
    assert_eq!(incoming.address, address);
    let restored = incoming.payload().expect("restored payload");
    for field in [
        "namespace_path",
        "boundary_id",
        "tenant_partition",
        "point_digest",
        "okf_type",
        "lifecycle_state",
        "entity_refs",
        "v2_future_field",
    ] {
        assert_eq!(
            restored.get(field),
            payload.get(field),
            "field {field} must survive scoped transport round-trip"
        );
    }
    assert_eq!(
        restored["metadata"][TRANSPORT],
        "user-owned-transport-value"
    );
    assert_eq!(decode(&address, restored).expect("re-decode"), exported);
}

#[test]
fn access_cas_nonce_is_stripped_from_transport_and_import() {
    let record = MemoryRecord::new(
        MemoryId::new("cas-nonce-1"),
        "node:cas-nonce-1",
        "transport hygiene check",
        vec![],
        BTreeMap::new(),
        MemoryTier::L1Atom,
    );
    let address = Address::canonical(record.id.as_str());
    let mut payload = serde_json::to_value(&record).unwrap();
    payload["_access_cas_nonce"] = serde_json::json!("1234-0-1");

    let decoded = decode(&address, payload).expect("decode");
    assert!(
        !decoded.metadata.contains_key(TRANSPORT),
        "transport metadata must not be created solely for _access_cas_nonce"
    );

    let mut with_nonce = record.clone();
    with_nonce.metadata.insert(
        TRANSPORT.into(),
        serde_json::json!({
            "extra": {
                "_access_cas_nonce": "9999-1-2",
                "custom_keep": "yes"
            }
        })
        .to_string(),
    );
    let incoming = Incoming::new(with_nonce).expect("incoming");
    let restored = incoming.payload().expect("payload");
    assert!(restored.get("_access_cas_nonce").is_none());
    assert_eq!(
        restored.get("custom_keep").and_then(|v| v.as_str()),
        Some("yes")
    );

    // Nonce-only transport envelope must drop the TRANSPORT key entirely on Incoming::new.
    let mut nonce_only = record.clone();
    nonce_only.metadata.insert(
        TRANSPORT.into(),
        serde_json::json!({
            "extra": {
                "_access_cas_nonce": "old"
            }
        })
        .to_string(),
    );
    let incoming_nonce_only = Incoming::new(nonce_only).expect("nonce-only incoming must succeed");
    assert!(!incoming_nonce_only.record.metadata.contains_key(TRANSPORT));
    assert!(incoming_nonce_only.transport.is_none());

    // Already-empty transport envelope must also normalize away cleanly.
    let mut empty_env = record;
    empty_env.metadata.insert(TRANSPORT.into(), "{}".into());
    let incoming_empty = Incoming::new(empty_env).expect("empty transport envelope must succeed");
    assert!(!incoming_empty.record.metadata.contains_key(TRANSPORT));
    assert!(incoming_empty.transport.is_none());
}
