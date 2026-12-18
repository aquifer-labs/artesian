// SPDX-License-Identifier: Apache-2.0

#[cfg(feature = "sqlite-vec")]
use std::collections::BTreeMap;
use std::sync::Arc;

#[cfg(any(feature = "qdrant", feature = "sqlite-vec"))]
use aquifer::SessionKey;
use aquifer::{FilesBackend, MemoryBackend, MemoryResult};
#[cfg(feature = "sqlite-vec")]
use aquifer::{
    MemoryScope, MemoryTier, SESSION_RECORD_SOURCE, SESSION_RECORD_TAG, SessionAnchor, StoreMemory,
};
#[cfg(any(feature = "qdrant", feature = "qdrant-edge", feature = "sqlite-vec"))]
use aquifer::{TextEmbedder, VectorMemoryBackend, VectorMemoryConfig, VectorStore};
#[cfg(feature = "sqlite-vec")]
use artesian_mcp::build_session_bundle_for_cli;
use artesian_mcp::{
    MemoryServer, SessionCheckpointRequest, SessionResumeByTaskRequest, SessionResumeRequest,
};
use artesian_test_support::TempDir;
#[cfg(feature = "sqlite-vec")]
use chrono::{DateTime, Utc};
use rmcp::handler::server::wrapper::Parameters;

const TASK: &str = "TASK-17 Packet fidelity";
const SESSION: &str = "handoff";

#[cfg(any(feature = "qdrant", feature = "qdrant-edge", feature = "sqlite-vec"))]
struct TestEmbedder;

#[cfg(any(feature = "qdrant", feature = "qdrant-edge", feature = "sqlite-vec"))]
impl TextEmbedder for TestEmbedder {
    fn embed_query(&self, _: &str) -> MemoryResult<Vec<f32>> {
        Ok(vec![1.0, 0.0])
    }

    fn embed_passage(&self, _: &str) -> MemoryResult<Vec<f32>> {
        Ok(vec![0.0, 1.0])
    }
}

#[cfg(any(feature = "qdrant", feature = "qdrant-edge", feature = "sqlite-vec"))]
fn vector_backend(store: impl VectorStore + 'static, collection: &str) -> Arc<dyn MemoryBackend> {
    let mut config = VectorMemoryConfig::new(collection);
    config.dimensions = 2;
    Arc::new(VectorMemoryBackend::with_embedder(store, config, Arc::new(TestEmbedder)).unwrap())
}

#[cfg(feature = "sqlite-vec")]
fn sqlite_backend(dir: &TempDir) -> Arc<dyn MemoryBackend> {
    use aquifer::{SqliteVecVectorStore, SqliteVecVectorStoreConfig};
    let store = SqliteVecVectorStore::open(SqliteVecVectorStoreConfig::new(dir.join("memory.db")))
        .expect("open fixture database");
    vector_backend(store, "fixture")
}

async fn checkpoint_and_resume(open: impl Fn() -> Arc<dyn MemoryBackend>) {
    let producer = MemoryServer::with_backend(open());
    let content = "Проверка.  中文 café 👩‍💻\n\n  paragraph: \"keep the punctuation and spaces\"\n"
        .repeat(185)
        + "tail 記録.";
    let checkpoint = producer
        .memory_session_checkpoint(Parameters(SessionCheckpointRequest {
            collection: None,
            agent_id: "producer".to_owned(),
            current_task: Some(content.clone()),
            goal: None,
            last_decisions: Some(vec!["Keep the packet.  Verify its tail.".to_string()]),
            last_failed_check: Some("last check: λ 🧪".to_owned()),
            limit: Some(0),
            next_step: Some("Continue independently.".to_owned()),
            plan_pointer: None,
            session_id: Some(SESSION.to_owned()),
            task_id: Some(TASK.to_owned()),
            user_id: None,
            tags_all: Vec::new(),
            tags_any: Vec::new(),
        }))
        .await
        .expect("checkpoint should return the full packet")
        .0;
    assert_eq!(checkpoint.packet["goal"], content);
    drop(producer);

    let consumer = MemoryServer::with_backend(open());
    let exact = consumer
        .memory_session_resume(Parameters(SessionResumeRequest {
            collection: None,
            user_id: None,
            session_id: Some(SESSION.to_owned()),
            task_id: Some(TASK.to_owned()),
        }))
        .await
        .expect("exact resume should return a complete checkpoint from the reopened backend")
        .0;
    assert_eq!(exact.packet, checkpoint.packet);

    let fuzzy = consumer
        .memory_session_resume_by_task(Parameters(SessionResumeByTaskRequest {
            collection: None,
            task_query: "task-17 packet".to_owned(),
            user_id: Some("default".to_owned()),
        }))
        .await
        .expect("task resume should return a complete checkpoint from the reopened backend")
        .0;
    assert_eq!(fuzzy.packet, checkpoint.packet);
    assert_eq!(fuzzy.matched_task_id, TASK);
    assert_eq!(fuzzy.matched_session_id, SESSION);
}

#[tokio::test]
async fn long_session_checkpoint_roundtrips_across_backends() {
    let dir = TempDir::new("long-session-resume");
    checkpoint_and_resume(|| Arc::new(FilesBackend::new(dir.join("files")))).await;
    #[cfg(feature = "sqlite-vec")]
    checkpoint_and_resume(|| sqlite_backend(&dir)).await;
    #[cfg(feature = "qdrant-edge")]
    checkpoint_and_resume(|| {
        use aquifer::{QdrantEdgeVectorStore, QdrantEdgeVectorStoreConfig};
        vector_backend(
            QdrantEdgeVectorStore::new(QdrantEdgeVectorStoreConfig::new(dir.join("edge"))),
            "fixture",
        )
    })
    .await;
}

#[cfg(feature = "sqlite-vec")]
async fn store_legacy(
    backend: &dyn MemoryBackend,
    user: &str,
    session_id: &str,
    task: &str,
    goal: &str,
    (updated_day, stored_day): (u32, u32),
) {
    let key = SessionKey::new(
        Some(user.to_owned()),
        Some(session_id.to_owned()),
        Some(task.to_owned()),
    );
    let node_id = key.node_id();
    let anchor = SessionAnchor::new(goal, "read the fixture");
    let mut session = build_session_bundle_for_cli(Some(&anchor), &[], &[], None)
        .to_ocf_session(&key, Some("legacy".to_owned()))
        .unwrap();
    let timestamp = |day| {
        format!("2020-01-{day:02}T00:00:00Z")
            .parse::<DateTime<Utc>>()
            .unwrap()
    };
    session.updated_at = timestamp(updated_day);
    backend
        .store(StoreMemory {
            content: serde_json::to_string(&session).unwrap(),
            tags: vec![SESSION_RECORD_TAG.to_owned()],
            metadata: BTreeMap::from([("record_type".to_owned(), SESSION_RECORD_TAG.to_owned())]),
            tier: MemoryTier::L2Scenario,
            node_id: Some(node_id),
            created_at: Some(timestamp(stored_day)),
            scope: Some(MemoryScope::Session),
            agent_id: None,
            session_id: Some(key.session_id),
            task_id: Some(key.task_id),
            user_id: Some(key.user_id),
            project: None,
            source: Some(SESSION_RECORD_SOURCE.to_owned()),
            author_id: None,
            confidence: Some(1.0),
            record_kind: None,
            evidence_ref: None,
            supersedes_id: None,
            relations: Vec::new(),
        })
        .await
        .expect("store fixture using the legacy format");
}

#[cfg(feature = "sqlite-vec")]
#[tokio::test]
async fn session_lookup_selects_before_decoding_legacy_revisions() {
    let dir = TempDir::new("legacy-session-resume");
    let writer = sqlite_backend(&dir);
    let fragmented = "before.  many spaces and punctuation. ".repeat(120);
    store_legacy(
        writer.as_ref(),
        "default",
        "primary",
        "ORCHID",
        "intact",
        (4, 4),
    )
    .await;
    store_legacy(
        writer.as_ref(),
        "default",
        "alternative",
        "ORCHID review",
        "alternative",
        (2, 8),
    )
    .await;
    store_legacy(
        writer.as_ref(),
        "default",
        "unrelated",
        "PC-9",
        &fragmented,
        (5, 5),
    )
    .await;
    store_legacy(
        writer.as_ref(),
        "other",
        "peer",
        "ORCHID",
        "different user",
        (7, 7),
    )
    .await;
    let consumer = MemoryServer::with_backend(sqlite_backend(&dir));
    let exact = || {
        Parameters(SessionResumeRequest {
            collection: None,
            user_id: None,
            session_id: Some("primary".to_owned()),
            task_id: Some("ORCHID".to_owned()),
        })
    };
    let by_task = || {
        Parameters(SessionResumeByTaskRequest {
            collection: None,
            user_id: Some("default".to_owned()),
            task_query: "OrChiD".to_owned(),
        })
    };
    let exact_packet = consumer
        .memory_session_resume(exact())
        .await
        .unwrap()
        .0
        .packet;
    assert_eq!(exact_packet["goal"], "intact");
    let matched = consumer
        .memory_session_resume_by_task(by_task())
        .await
        .unwrap()
        .0;
    assert_eq!(matched.packet, exact_packet);
    assert_eq!(matched.matched_session_id, "primary");
    assert_eq!(matched.alternatives.len(), 1);
    assert!(matched.alternatives[0].starts_with("alternative / ORCHID review (updated 2020-01-02"));

    // Both routes should identify the now-selected damaged revision. An older
    // intact revision under the same key is not a successful restoration.
    store_legacy(
        writer.as_ref(),
        "default",
        "primary",
        "ORCHID",
        &fragmented,
        (6, 6),
    )
    .await;
    for error in [
        consumer
            .memory_session_resume(exact())
            .await
            .map(|_| ())
            .unwrap_err(),
        consumer
            .memory_session_resume_by_task(by_task())
            .await
            .map(|_| ())
            .unwrap_err(),
    ] {
        assert_eq!(error.code.0, -32603);
        assert!(
            error.message.contains("session_id=primary task_id=ORCHID"),
            "{error:?}"
        );
        assert!(error.message.contains("legacy search chunks"), "{error:?}");
    }

    // Whitespace alone could make a legacy packet exceed the chunking threshold,
    // then collapse to a single valid JSON record with altered field contents.
    let sparse_goal = format!("markerleft{}markerright", " ".repeat(2_123));
    store_legacy(
        writer.as_ref(),
        "default",
        "sparse",
        "SPARSE-LEGACY",
        &sparse_goal,
        (8, 8),
    )
    .await;
    let sparse = SessionKey::new(None, Some("sparse".into()), Some("SPARSE-LEGACY".into()));
    let stored = writer.get_node(&sparse.node_id()).await.unwrap().unwrap();
    assert!(!stored.metadata.contains_key("parent_node"));
    assert!(stored.content.contains("markerleft markerright"));
    assert!(serde_json::from_str::<aquifer::Session>(&stored.content).is_ok());
    for error in [
        consumer
            .memory_session_resume(Parameters(SessionResumeRequest {
                collection: None,
                user_id: None,
                session_id: Some(sparse.session_id),
                task_id: Some(sparse.task_id),
            }))
            .await
            .map(|_| ())
            .unwrap_err(),
        consumer
            .memory_session_resume_by_task(Parameters(SessionResumeByTaskRequest {
                collection: None,
                user_id: Some("default".into()),
                task_query: "SPARSE-LEGACY".into(),
            }))
            .await
            .map(|_| ())
            .unwrap_err(),
    ] {
        assert_eq!(error.code.0, -32603);
        assert!(
            error
                .message
                .contains("session_id=sparse task_id=SPARSE-LEGACY"),
            "{error:?}"
        );
        assert!(error.message.contains("original ID"), "{error:?}");
    }
}

#[cfg(feature = "qdrant")]
#[tokio::test]
#[ignore = "requires QDRANT_URL pointing to a disposable server"]
async fn live_qdrant_long_session_checkpoint_roundtrips() {
    use aquifer::{
        Distance, QdrantVectorStore, QdrantVectorStoreConfig, VectorCollection,
        VectorCollectionAdmin, VectorPoint,
    };

    let mut config = QdrantVectorStoreConfig::new(
        std::env::var("QDRANT_URL").expect("QDRANT_URL must point to a disposable server"),
    );
    config.rest_url = std::env::var("QDRANT_REST_URL").ok();
    config.api_key = std::env::var("QDRANT_API_KEY").ok();
    let collection = format!(
        "issue17-author-{}",
        chrono::Utc::now().timestamp_nanos_opt().unwrap()
    );
    let store = QdrantVectorStore::connect(config.clone()).unwrap();
    store
        .ensure_collection(VectorCollection {
            name: collection.clone(),
            dimensions: 2,
            distance: Distance::Cosine,
            quantization: Default::default(),
        })
        .await
        .unwrap();

    // Older rows in the same lane occupy the first two scroll pages. They must
    // not obscure or poison the newer complete checkpoint.
    let key = SessionKey::new(None, Some(SESSION.to_owned()), Some(TASK.to_owned()));
    let node_id = key.node_id();
    let older = (0..256)
        .map(|ordinal| {
            let id = format!("{ordinal:032x}");
            VectorPoint {
                id: id.clone(),
                vector: vec![0.0, 1.0],
                payload: serde_json::json!({
                    "id": id,
                    "node_id": node_id,
                    "scope": "session",
                    "user_id": key.user_id,
                    "session_id": key.session_id,
                    "task_id": key.task_id,
                    "created_at": "2021-01-01T00:00:00Z",
                    "source": "artesian-session",
                    "tags": ["artesian-session"],
                    "content": "15",
                    "tier": "l2-scenario",
                    "metadata": {"record_type": "artesian-session"}
                }),
            }
        })
        .collect();
    store.upsert(&collection, older).await.unwrap();
    checkpoint_and_resume(|| {
        vector_backend(
            QdrantVectorStore::connect(config.clone()).unwrap(),
            &collection,
        )
    })
    .await;
    store.delete_collection(&collection).await.unwrap();
}
