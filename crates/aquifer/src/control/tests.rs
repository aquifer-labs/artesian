// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::BTreeMap,
    sync::{
        Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

use artesian_test_support::TempDir;
use futures_util::FutureExt;

use super::*;
#[cfg(any(feature = "sqlite-vec", feature = "qdrant", feature = "pgvector"))]
use crate::VectorStore;
use crate::{FilesBackend, MemoryBackend, OkfBackend};

fn key(kind: ControlKind) -> ControlKey {
    ControlKey {
        kind,
        owner: ControlOwner {
            project: Some("example".into()),
            user_id: Some("owner".into()),
            ..ControlOwner::default()
        },
        logical_key: "checkpoint".into(),
    }
}

fn request(id: &str, expected: Option<GenerationId>) -> ControlRequest {
    ControlRequest {
        expected,
        request_id: id.into(),
        fingerprint: format!("digest-{id}"),
        value_ref: format!("snapshot-{id}"),
        recorded_at: None,
        visible_until: None,
    }
}

async fn journal_contract(one: &ControlJournal, two: &ControlJournal) {
    let node = key(ControlKind::MemoryRevision);
    assert!(one.head(&node).await.unwrap().is_none());
    let create = request("first", None);
    let first = match one.commit(&node, create.clone()).await.unwrap() {
        ControlOutcome::Committed(receipt) => receipt,
        outcome => panic!("initial commit failed: {outcome:?}"),
    };
    let update_a = request("second-a", Some(first.id.clone()));
    let update_b = request("second-b", Some(first.id.clone()));
    let (a, b) = tokio::join!(one.commit(&node, update_a), two.commit(&node, update_b));
    let final_head = one.head(&node).await.unwrap().unwrap();
    assert_eq!(two.head(&node).await.unwrap(), Some(final_head.clone()));
    match (a.unwrap(), b.unwrap()) {
        (ControlOutcome::Committed(accepted), ControlOutcome::Conflict { current })
        | (ControlOutcome::Conflict { current }, ControlOutcome::Committed(accepted)) => {
            assert_eq!(current, Some(final_head.id.clone()));
            assert_eq!(accepted, final_head);
        }
        outcomes => panic!("exactly one update must win: {outcomes:?}"),
    }
    assert_eq!(
        two.commit(&node, create.clone()).await.unwrap(),
        ControlOutcome::Replayed(first.clone())
    );
    assert_eq!(
        two.accepted_generation(&node, &first.id).await.unwrap(),
        Some(first.clone())
    );
    assert_eq!(
        two.accepted_request(&node, "first", "digest-first")
            .await
            .unwrap(),
        Some(first.clone())
    );
    assert_eq!(
        two.history(&node, 5).await.unwrap(),
        [final_head.clone(), first]
    );
    let loser = if final_head.request.request_id == "second-a" {
        "second-b"
    } else {
        "second-a"
    };
    assert!(
        two.accepted_generation(&node, &node.generation_id(loser).unwrap())
            .await
            .unwrap()
            .is_none()
    );
    assert!(
        one.commit(
            &node,
            ControlRequest {
                value_ref: "different".into(),
                ..create
            }
        )
        .await
        .is_err()
    );
    let working = key(ControlKind::SessionWorkingState);
    assert!(one.head(&working).await.unwrap().is_none());
    let same_request = request("first", None);
    let (a, b) = tokio::join!(
        one.commit(&working, same_request.clone()),
        two.commit(&working, same_request)
    );
    let accepted = one.head(&working).await.unwrap().unwrap();
    for outcome in [a.unwrap(), b.unwrap()] {
        match outcome {
            ControlOutcome::Committed(receipt) | ControlOutcome::Replayed(receipt) => {
                assert_eq!(receipt, accepted)
            }
            outcome => panic!("a same-request retry must return its receipt: {outcome:?}"),
        }
    }
    let other = ControlKey {
        owner: ControlOwner {
            user_id: None,
            ..node.owner.clone()
        },
        ..node
    };
    assert!(one.head(&other).await.unwrap().is_none());
}

async fn prepared_contract(one: &ControlJournal, two: &ControlJournal) {
    let node = ControlKey {
        logical_key: "prepared-checkpoint".into(),
        owner: ControlOwner {
            scope: Some(crate::MemoryScope::Session),
            ..key(ControlKind::SessionWorkingState).owner
        },
        ..key(ControlKind::SessionWorkingState)
    };
    let content = "🧪notes\0\n".repeat(26_000);
    assert!(content.len() > MAX_CONTROL_BYTES);
    let reference = one
        .prepare_once(&node, "request-a", "intent-a", &content)
        .await
        .unwrap();
    assert!(one.head(&node).await.unwrap().is_none());
    assert_eq!(
        two.prepared_for_request(&node, "request-a", "intent-a")
            .await
            .unwrap(),
        Some((reference.clone(), content.clone()))
    );
    let selection = HeadSelection {
        kind: ControlKind::SessionWorkingState,
        project: "example",
        scope: crate::MemoryScope::Session,
        users: HeadUsers::Exact(Some("owner")),
    };
    assert!(two.list_heads(selection).await.unwrap().is_empty());
    assert_eq!(
        two.prepare_once(&node, "request-a", "intent-a", &content)
            .await
            .unwrap(),
        reference,
    );
    assert!(
        two.prepare_once(&node, "request-a", "intent-a", "changed body")
            .await
            .is_err()
    );
    let request = ControlRequest {
        expected: None,
        request_id: "request-a".into(),
        fingerprint: "intent-a".into(),
        value_ref: reference.as_str().into(),
        recorded_at: Some(chrono::DateTime::from_timestamp(1_730_000_000, 0).unwrap()),
        visible_until: None,
    };
    let other = ControlKey {
        owner: ControlOwner {
            user_id: Some("different-person".into()),
            ..node.owner.clone()
        },
        ..node.clone()
    };
    assert!(two.read_prepared(&other, &request).await.is_err());
    assert!(
        two.read_prepared(
            &node,
            &ControlRequest {
                fingerprint: "different-intent".into(),
                ..request.clone()
            }
        )
        .await
        .is_err()
    );
    one.commit(&node, request).await.unwrap();
    let accepted = two.head(&node).await.unwrap().unwrap();
    assert_eq!(
        two.list_heads(selection).await.unwrap(),
        [(node.clone(), accepted.clone())]
    );
    assert_eq!(
        two.read_prepared(&node, &accepted.request).await.unwrap(),
        content,
    );
}

async fn discovery_contract(one: &ControlJournal, two: &ControlJournal) {
    let selection = HeadSelection {
        kind: ControlKind::SessionWorkingState,
        project: "discovery-demo",
        scope: crate::MemoryScope::Session,
        users: HeadUsers::Exact(Some("owner")),
    };
    for (name, project, user, scope, kind) in [
        (
            "one",
            "discovery-demo",
            Some("owner"),
            crate::MemoryScope::Session,
            selection.kind,
        ),
        (
            "two",
            "discovery-demo",
            Some("another"),
            crate::MemoryScope::Session,
            selection.kind,
        ),
        (
            "guest",
            "discovery-demo",
            None,
            crate::MemoryScope::Session,
            selection.kind,
        ),
        (
            "wrong-project",
            "elsewhere",
            Some("owner"),
            crate::MemoryScope::Session,
            selection.kind,
        ),
        (
            "wrong-scope",
            "discovery-demo",
            Some("owner"),
            crate::MemoryScope::Task,
            selection.kind,
        ),
        (
            "private-reject",
            "discovery-demo",
            Some("owner"),
            crate::MemoryScope::Session,
            ControlKind::SessionWorkingRejection,
        ),
    ] {
        let key = ControlKey {
            kind,
            owner: ControlOwner {
                project: Some(project.into()),
                user_id: user.map(str::to_owned),
                scope: Some(scope),
                agent_id: Some(format!("agent-{name}")),
                session_id: Some(format!("session-{name}")),
                task_id: Some("common-task".into()),
            },
            logical_key: name.into(),
        };
        one.commit(&key, request("initial", None)).await.unwrap();
    }
    let names = |heads: Vec<(ControlKey, ControlGeneration)>| {
        heads
            .into_iter()
            .map(|(key, _)| key.logical_key)
            .collect::<BTreeSet<_>>()
    };
    let exact = two.list_heads(selection).await.unwrap();
    assert_eq!(names(exact), BTreeSet::from(["one".into()]));
    let exact_unowned = two
        .list_heads(HeadSelection {
            users: HeadUsers::Exact(None),
            ..selection
        })
        .await
        .unwrap();
    assert_eq!(names(exact_unowned), BTreeSet::from(["guest".into()]));
    let authorized = two
        .list_heads(HeadSelection {
            users: HeadUsers::AuthorizedProjectWide,
            ..selection
        })
        .await
        .unwrap();
    assert_eq!(
        names(authorized),
        BTreeSet::from(["guest".into(), "one".into(), "two".into()]),
    );
}

#[tokio::test]
async fn file_journal_is_durable_and_invisible_to_native_memory_readers() {
    let temp = TempDir::new("durable-control-file");
    let files = FilesBackend::new(temp.path());
    let okf = OkfBackend::new(temp.path());
    let one = files.control_journal().unwrap();
    let two = okf.control_journal().unwrap();
    assert!(
        one.head(&key(ControlKind::MemoryRevision))
            .await
            .unwrap()
            .is_none()
    );
    assert_eq!(std::fs::read_dir(temp.path()).unwrap().count(), 0);
    journal_contract(&one, &two).await;
    prepared_contract(&one, &two).await;
    discovery_contract(&one, &two).await;
    let reopened = FilesBackend::new(temp.path()).control_journal().unwrap();
    assert_eq!(
        reopened
            .head(&key(ControlKind::MemoryRevision))
            .await
            .unwrap(),
        one.head(&key(ControlKind::MemoryRevision)).await.unwrap()
    );
    let query = crate::MemoryQuery::new("");
    assert!(files.find(query.clone()).await.unwrap().is_empty());
    assert!(okf.find(query).await.unwrap().is_empty());
}

#[derive(Default)]
struct AdvanceAfterCommit {
    rows: Mutex<BTreeMap<String, String>>,
    // Simulates another writer winning immediately after the first CAS.
    next: Mutex<Option<(String, String, String, String)>>,
    unsynced_head: Option<(String, Arc<AtomicBool>)>,
}

impl ControlStorage for AdvanceAfterCommit {
    fn list_head_addresses<'a>(
        &'a self,
        namespace: &'a str,
    ) -> BoxFuture<'a, MemoryResult<Vec<String>>> {
        async move {
            let prefix = format!("{CONTROL_ID_PREFIX}{namespace}-");
            Ok(self
                .rows
                .lock()
                .unwrap()
                .keys()
                .filter(|address| address.starts_with(&prefix))
                .cloned()
                .collect())
        }
        .boxed()
    }

    fn read<'a>(&'a self, address: &'a str) -> BoxFuture<'a, MemoryResult<Option<String>>> {
        async move { Ok(self.rows.lock().unwrap().get(address).cloned()) }.boxed()
    }

    fn compare_exchange<'a>(
        &'a self,
        address: &'a str,
        expected: Option<&'a str>,
        replacement: &'a str,
    ) -> BoxFuture<'a, MemoryResult<WriteAck>> {
        async move {
            let mut rows = self.rows.lock().unwrap();
            if rows.get(address).map(String::as_str) == expected {
                rows.insert(address.into(), replacement.into());
                if self.unsynced_head.as_ref().is_some_and(|(head, failing)| {
                    head == address && failing.load(Ordering::SeqCst)
                }) {
                    return Err(MemoryError::Backend("local sync failed".into()));
                }
                let mut next = self.next.lock().unwrap();
                if next.as_ref().is_some_and(|(head, ..)| head == address) {
                    let (head, next_id, next_address, next_generation) = next.take().unwrap();
                    rows.insert(next_address, next_generation);
                    rows.insert(head, next_id);
                    return Ok(WriteAck::Indeterminate(MemoryError::Backend(
                        "acknowledgement was lost".into(),
                    )));
                }
            }
            Ok(WriteAck::Received)
        }
        .boxed()
    }

    fn confirm_durable(&self) -> BoxFuture<'_, MemoryResult<()>> {
        async move {
            if self
                .unsynced_head
                .as_ref()
                .is_some_and(|(_, failing)| failing.load(Ordering::SeqCst))
            {
                return Err(MemoryError::Backend("local sync failed".into()));
            }
            Ok(())
        }
        .boxed()
    }
}

#[tokio::test]
async fn immutable_ancestry_proves_an_acknowledged_generation_after_head_advances() {
    let node = key(ControlKind::MemoryRevision);
    let first = request("first", None);
    let first_id = node.generation_id(&first.request_id).unwrap();
    let next = request("next", Some(first_id.clone()));
    let next_id = node.generation_id(&next.request_id).unwrap();
    let next_row = ControlGeneration {
        id: next_id.clone(),
        request: next,
    };
    let store = AdvanceAfterCommit {
        next: Mutex::new(Some((
            node.head_address().unwrap(),
            seal(&discovery::head_bytes(&node, &next_id).unwrap()).unwrap(),
            node.generation_address(&next_id).unwrap(),
            seal(&checked_json(&next_row).unwrap()).unwrap(),
        ))),
        ..AdvanceAfterCommit::default()
    };
    let journal = ControlJournal::new(store);
    let ControlOutcome::Committed(receipt) = journal.commit(&node, first.clone()).await.unwrap()
    else {
        panic!("expected ancestry to confirm the successful CAS");
    };
    assert_eq!(receipt.id, first_id);
    assert_eq!(journal.head(&node).await.unwrap(), Some(next_row));
    assert_eq!(
        journal.commit(&node, first).await.unwrap(),
        ControlOutcome::Replayed(receipt)
    );
}

#[tokio::test]
async fn visible_local_write_with_failed_sync_has_no_receipt_until_confirmed() {
    let node = key(ControlKind::MemoryRevision);
    let fault = Arc::new(AtomicBool::new(true));
    let journal = ControlJournal::new(AdvanceAfterCommit {
        unsynced_head: Some((node.head_address().unwrap(), Arc::clone(&fault))),
        ..Default::default()
    });
    let write = request("first", None);
    assert!(journal.commit(&node, write.clone()).await.is_err());
    assert!(journal.head(&node).await.is_err());
    assert!(journal.commit(&node, write.clone()).await.is_err());
    fault.store(false, Ordering::SeqCst);
    assert!(matches!(
        journal.commit(&node, write).await.unwrap(),
        ControlOutcome::Replayed(_)
    ));
}

#[tokio::test]
async fn native_read_rejects_modified_receipt_body() {
    let root = TempDir::new("durable-control-checksum");
    let journal = ControlJournal::files(root.path());
    let key = key(ControlKind::MemoryRevision);
    let write = request("first", None);
    journal.commit(&key, write).await.unwrap();
    let receipt = journal.head(&key).await.unwrap().unwrap();
    let address = key.generation_address(&receipt.id).unwrap();
    let file = format!("{}.json", address.strip_prefix(CONTROL_ID_PREFIX).unwrap());
    let file = root.join(".artesian-control-v1").join(file);
    let text = std::fs::read_to_string(&file).unwrap();
    assert!(text.contains("snapshot-first"));
    std::fs::write(&file, text.replace("snapshot-first", "changed-first")).unwrap();
    assert!(
        journal
            .head(&key)
            .await
            .unwrap_err()
            .to_string()
            .contains("checksum")
    );
}

#[cfg(feature = "sqlite-vec")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sqlite_control_is_isolated_across_connections_and_collections() {
    use crate::{SqliteVecVectorStore, SqliteVecVectorStoreConfig};

    let tmp = TempDir::new("durable-control-sqlite");
    let config = SqliteVecVectorStoreConfig::new(tmp.join("synthetic.sqlite3"));
    let store = SqliteVecVectorStore::open(config.clone()).unwrap();
    let another = SqliteVecVectorStore::open(config).unwrap();
    journal_contract(
        &store.control_journal("active").unwrap(),
        &another.control_journal("active").unwrap(),
    )
    .await;
    prepared_contract(
        &store.control_journal("active").unwrap(),
        &another.control_journal("active").unwrap(),
    )
    .await;
    discovery_contract(
        &store.control_journal("active").unwrap(),
        &another.control_journal("active").unwrap(),
    )
    .await;
    assert!(
        another
            .control_journal("unrelated")
            .unwrap()
            .head(&key(ControlKind::MemoryRevision))
            .await
            .unwrap()
            .is_none()
    );
}

#[cfg(feature = "qdrant")]
#[tokio::test]
#[ignore = "requires QDRANT_URL pointing to a disposable server"]
async fn live_qdrant_control_arbitrates_across_clients() {
    use crate::{
        Distance, Filter, MemoryId, MemoryRecord, MemoryTier, QdrantVectorStore,
        QdrantVectorStoreConfig, TextEmbedder, VectorCollection, VectorCollectionAdmin,
        VectorMemoryBackend, VectorMemoryConfig, VectorPoint, VectorSearch, VectorSearchSource,
        okf_exchange::export_qdrant_okf,
    };
    struct FixtureEmbedder;
    impl TextEmbedder for FixtureEmbedder {
        fn embed_query(&self, _: &str) -> MemoryResult<Vec<f32>> {
            Ok(vec![1.0, 0.0, 0.0])
        }

        fn embed_passage(&self, _: &str) -> MemoryResult<Vec<f32>> {
            Ok(vec![1.0, 0.0, 0.0])
        }
    }
    let mut config = QdrantVectorStoreConfig::new(std::env::var("QDRANT_URL").unwrap());
    config.rest_url = std::env::var("QDRANT_REST_URL").ok();
    config.api_key = std::env::var("QDRANT_API_KEY").ok();
    let one = QdrantVectorStore::connect(config.clone()).unwrap();
    let two = QdrantVectorStore::connect(config).unwrap();
    let collection = format!(
        "artesian_control_{}_{}",
        std::process::id(),
        chrono::Utc::now().timestamp_micros()
    );
    let untouched = format!("{collection}_first_write");
    let mut memory_config = VectorMemoryConfig::new(&untouched);
    memory_config.dimensions = 3;
    memory_config.embedding_model = "synthetic-control-fixture".into();
    let backend =
        VectorMemoryBackend::with_embedder(&one, memory_config, Arc::new(FixtureEmbedder)).unwrap();
    let journal = backend.control_journal().unwrap();
    let mut start = key(ControlKind::SessionWorkingState);
    start.owner.scope = Some(crate::MemoryScope::Session);
    let selection = HeadSelection {
        kind: ControlKind::SessionWorkingState,
        project: "example",
        scope: crate::MemoryScope::Session,
        users: HeadUsers::Exact(Some("owner")),
    };
    assert!(journal.head(&start).await.unwrap().is_none());
    assert!(journal.list_heads(selection).await.unwrap().is_empty());
    assert!(!one.client().collection_exists(&untouched).await.unwrap());
    let writable = backend.control_journal_for_write().await.unwrap().unwrap();
    assert!(matches!(
        writable
            .commit(&start, request("first", None))
            .await
            .unwrap(),
        ControlOutcome::Committed(_),
    ));
    assert_eq!(journal.list_heads(selection).await.unwrap().len(), 1);
    one.delete_collection(&untouched).await.unwrap();

    one.ensure_collection(VectorCollection {
        name: collection.clone(),
        dimensions: 3,
        distance: Distance::Cosine,
        quantization: Default::default(),
    })
    .await
    .unwrap();
    journal_contract(
        &one.control_journal(&collection).unwrap(),
        &two.control_journal(&collection).unwrap(),
    )
    .await;
    prepared_contract(
        &one.control_journal(&collection).unwrap(),
        &two.control_journal(&collection).unwrap(),
    )
    .await;

    let journal = one.control_journal(&collection).unwrap();
    let mut node = key(ControlKind::MemoryRevision);
    assert!(
        one.get(&collection, &node.head_address().unwrap())
            .await
            .unwrap()
            .is_none()
    );
    // More hidden rows than a blank top-1 candidate page. The all-ones ordinary ID sorts last.
    for index in 0..6 {
        node.logical_key = format!("fixture-{index}");
        journal.commit(&node, request("first", None)).await.unwrap();
    }
    let damaged = node.head_address().unwrap();
    one.upsert(
        &collection,
        vec![VectorPoint {
            id: damaged.clone(),
            vector: vec![0.0, 1.0, 0.0],
            payload: serde_json::json!({
                "id": damaged,
                "node_id": damaged,
                "kind": CONTROL_KIND,
                "control_checksum": "damaged",
                "control_value": "private",
                "content": "damaged private payload",
            }),
        }],
    )
    .await
    .unwrap();
    assert!(journal.head(&node).await.is_err());
    assert!(one.get(&collection, &damaged).await.unwrap().is_none());
    let ordinary_id = "ffffffffffffffffffffffffffffffff";
    let mut memory = MemoryRecord::new(
        MemoryId::new(ordinary_id),
        "notes",
        "Keep this ordinary memory visible.",
        vec![],
        BTreeMap::new(),
        MemoryTier::L2Scenario,
    );
    memory.project = Some("example".into());
    let mut payload = serde_json::to_value(memory).unwrap();
    // The marker kind alone has no authority over an ordinary record.
    payload["kind"] = serde_json::json!(CONTROL_KIND);
    one.upsert(
        &collection,
        vec![VectorPoint {
            id: ordinary_id.into(),
            vector: vec![1.0, 0.0, 0.0],
            payload,
        }],
    )
    .await
    .unwrap();
    assert!(one.get(&collection, ordinary_id).await.unwrap().is_some());
    let hits = one
        .search(
            &collection,
            VectorSearch {
                vector: None,
                text: None,
                filter: Filter::default(),
                limit: 1,
                source: VectorSearchSource::Keyword,
            },
        )
        .await
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].point.id, ordinary_id);
    let dense = one
        .search(
            &collection,
            VectorSearch {
                vector: Some(vec![0.0, 1.0, 0.0]),
                text: None,
                filter: Filter::default(),
                limit: 2,
                source: VectorSearchSource::Vector,
            },
        )
        .await
        .unwrap();
    assert_eq!(dense.len(), 1);
    assert_eq!(dense[0].point.id, ordinary_id);
    assert_eq!(
        one.distinct_payload_values(&collection, "kind")
            .await
            .unwrap(),
        [CONTROL_KIND]
    );
    assert!(
        one.distinct_payload_values(&collection, "control_value")
            .await
            .unwrap()
            .is_empty()
    );
    let mut visited = Vec::new();
    one.visit_payloads(&collection, Filter::default(), &mut |point| {
        visited.push(point.id);
        Ok(())
    })
    .await
    .unwrap();
    assert_eq!(visited, [ordinary_id]);
    let temp = TempDir::new("durable-control-export");
    let report = export_qdrant_okf(
        &one,
        &collection,
        &OkfBackend::new(temp.path()),
        None,
        true,
        true,
    )
    .await
    .unwrap();
    assert_eq!(report.written, 1);
    assert!(report.skipped_by_reason["service"] > 10);
    use qdrant_client::qdrant::{StrictModeConfigBuilder, UpdateCollectionBuilder};
    one.client()
        .update_collection(
            UpdateCollectionBuilder::new(&collection).strict_mode_config(
                StrictModeConfigBuilder::default()
                    .enabled(true)
                    .unindexed_filtering_retrieve(false),
            ),
        )
        .await
        .unwrap();
    discovery_contract(
        &one.control_journal(&collection).unwrap(),
        &two.control_journal(&collection).unwrap(),
    )
    .await;
    one.delete_collection(&collection).await.unwrap();
}

#[cfg(feature = "pgvector")]
#[tokio::test]
#[ignore = "requires PGVECTOR_URL pointing to a disposable server"]
async fn live_pgvector_control_arbitrates_across_connections() {
    let url = std::env::var("PGVECTOR_URL").unwrap();
    let one = crate::PgVectorStore::connect(&url).await.unwrap();
    let two = crate::PgVectorStore::connect(&url).await.unwrap();
    let collection = format!(
        "artesian_control_{}_{}",
        std::process::id(),
        chrono::Utc::now().timestamp_micros()
    );
    journal_contract(
        &one.control_journal(&collection).unwrap(),
        &two.control_journal(&collection).unwrap(),
    )
    .await;
    prepared_contract(
        &one.control_journal(&collection).unwrap(),
        &two.control_journal(&collection).unwrap(),
    )
    .await;
    discovery_contract(
        &one.control_journal(&collection).unwrap(),
        &two.control_journal(&collection).unwrap(),
    )
    .await;
}
