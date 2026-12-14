// SPDX-License-Identifier: Apache-2.0

use aquifer::{
    Distance, Filter, FilterCondition, FilterValue, MemoryState, PayloadIndex,
    QdrantEdgeVectorStore, QdrantEdgeVectorStoreConfig, RangeFilter, VectorCollection, VectorPoint,
    VectorQuantization, VectorSearch, VectorSearchSource, VectorStore,
};
use artesian_test_support::TempDir;
use serde_json::{Value, json};

const COLLECTION: &str = "fixture-notes";

fn collection(name: &str) -> VectorCollection {
    VectorCollection {
        name: name.into(),
        dimensions: 2,
        distance: Distance::Cosine,
        quantization: VectorQuantization::Float32,
    }
}

fn open(root: &TempDir) -> QdrantEdgeVectorStore {
    QdrantEdgeVectorStore::new(QdrantEdgeVectorStoreConfig::new(root.path()))
}

fn point(id: &str, vector: [f32; 2], payload: Value) -> VectorPoint {
    VectorPoint {
        id: id.into(),
        vector: vector.to_vec(),
        payload,
    }
}

async fn search(
    store: &QdrantEdgeVectorStore,
    source: VectorSearchSource,
    filter: Filter,
    limit: usize,
) -> Vec<String> {
    store
        .search(
            COLLECTION,
            VectorSearch {
                vector: Some(vec![1.0, 0.0]),
                text: Some("CANARY match".into()),
                source,
                filter,
                limit,
            },
        )
        .await
        .unwrap()
        .into_iter()
        .map(|hit| hit.point.id)
        .collect()
}

#[tokio::test]
async fn roundtrip_search_scroll_delete_and_reload() {
    let root = TempDir::new("qdrant-edge-roundtrip");
    let store = open(&root);
    assert!(!store.collection_present(COLLECTION).await.unwrap());
    assert_eq!(
        store.collection_vector_size(COLLECTION).await.unwrap(),
        None
    );
    assert!(store.list_collections().await.unwrap().is_empty());
    store
        .ensure_collection(collection(COLLECTION))
        .await
        .unwrap();
    store
        .ensure_collection(collection(COLLECTION))
        .await
        .unwrap();
    store.ensure_collection(collection("other")).await.unwrap();
    std::fs::create_dir(root.join("not-a-shard")).unwrap();
    for field in [
        "content",
        "project",
        "created_at",
        "updated_at",
        "committed_at",
        "tokens",
        "token_count",
    ] {
        for _ in 0..2 {
            store
                .ensure_payload_index(
                    COLLECTION,
                    PayloadIndex {
                        field: field.into(),
                    },
                )
                .await
                .unwrap();
        }
    }
    assert!(store.collection_present(COLLECTION).await.unwrap());
    assert_eq!(
        store.collection_vector_size(COLLECTION).await.unwrap(),
        Some(2)
    );
    assert_eq!(
        store.list_collections().await.unwrap(),
        [COLLECTION, "other"]
    );
    store
        .upsert(
            COLLECTION,
            vec![
                point("dense", [1.0, 0.0], json!({"content":"unrelated"})),
                point(
                    "memory/keyword",
                    [0.0, 1.0],
                    json!({"id":"stale", "content":"A canary matches", "project":"demo"}),
                ),
            ],
        )
        .await
        .unwrap();
    assert_eq!(
        search(&store, VectorSearchSource::Vector, Filter::default(), 1).await,
        ["dense"]
    );
    assert_eq!(
        search(&store, VectorSearchSource::Keyword, Filter::default(), 1).await,
        ["memory/keyword"]
    );
    assert_eq!(store.count(COLLECTION, Filter::default()).await.unwrap(), 2);
    assert_eq!(store.count("other", Filter::default()).await.unwrap(), 0);
    let (page, next) = store
        .scroll(COLLECTION, Filter::default(), 1, None)
        .await
        .unwrap();
    let (tail, end) = store
        .scroll(COLLECTION, Filter::default(), 1, Some(next.unwrap()))
        .await
        .unwrap();
    assert_eq!(page.len(), 1);
    assert_eq!(tail.len(), 1);
    assert_ne!(page[0].id, tail[0].id);
    assert!(end.is_none());
    assert_eq!(
        store
            .distinct_payload_values(COLLECTION, "project")
            .await
            .unwrap(),
        ["demo"]
    );
    drop(store);

    let store = open(&root);
    assert_eq!(
        search(&store, VectorSearchSource::Vector, Filter::default(), 1).await,
        ["dense"]
    );
    let legacy = store
        .get(COLLECTION, "memory/keyword")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(legacy.vector, [0.0, 1.0]);
    assert_eq!(legacy.id, "memory/keyword");
    assert_eq!(legacy.payload["id"], legacy.id);
    for field in ["record_kind", "evidence_ref", "supersedes_id"] {
        assert!(legacy.payload.get(field).is_none());
    }
    assert_eq!(
        search(&store, VectorSearchSource::Keyword, Filter::default(), 1).await,
        [legacy.id]
    );
    store.delete(COLLECTION, &["dense".into()]).await.unwrap();
    drop(store);
    let store = open(&root);
    assert!(store.get(COLLECTION, "dense").await.unwrap().is_none());
    assert_eq!(store.count(COLLECTION, Filter::default()).await.unwrap(), 1);
}

#[tokio::test]
async fn dense_and_keyword_share_scope_kind_and_lifecycle_filters() {
    let root = TempDir::new("qdrant-edge-filters");
    let store = open(&root);
    store
        .ensure_collection(collection(COLLECTION))
        .await
        .unwrap();
    let mut points = Vec::new();
    for (id, project, kind, state, tokens) in [
        ("owned", Some("demo"), "state", "active", 5),
        ("shared", Some("shared"), "state", "active", 6),
        ("foreign", Some("foreign"), "state", "active", 6),
        ("legacy-scope", None, "state", "active", 7),
        ("archived", Some("demo"), "state", "archived", 5),
        ("retracted", Some("demo"), "state", "retracted", 6),
        ("history", Some("demo"), "history", "active", 5),
        ("record", Some("demo"), "record", "active", 5),
        ("range-miss", Some("demo"), "state", "active", 8),
    ] {
        points.push(point(
            id,
            [1.0, 0.0],
            json!({
                "project": project, "record_kind": kind, "state": state, "tokens": tokens,
                "content": "canary match", "tags": ["test"], "score": 1.25,
            }),
        ));
    }
    store.upsert(COLLECTION, points).await.unwrap();
    let mut filter = Filter::project_union("demo");
    filter.must_eq("record_kind", "state");
    filter.must_eq("tags", "test");
    filter.must.push(FilterCondition::Range(RangeFilter {
        field: "tokens".into(),
        gte: Some(5.0),
        lt: Some(8.0),
        gt: None,
        lte: None,
    }));
    filter.must.push(FilterCondition::In {
        field: "score".into(),
        values: vec![FilterValue::Number(1.25), FilterValue::Bool(true)],
    });
    filter.must_not.push(FilterCondition::In {
        field: "state".into(),
        values: vec![
            FilterValue::String("archived".into()),
            FilterValue::String("retracted".into()),
        ],
    });
    for source in [VectorSearchSource::Vector, VectorSearchSource::Keyword] {
        let mut ids = search(&store, source, filter.clone(), 20).await;
        ids.sort_unstable();
        assert_eq!(ids, ["legacy-scope", "owned", "shared"]);
        assert_eq!(search(&store, source, filter.clone(), 3).await.len(), 3);
    }
    assert_eq!(store.count(COLLECTION, filter).await.unwrap(), 3);

    let missing = Filter {
        must: vec![FilterCondition::Exists {
            field: "project".into(),
        }],
        ..Default::default()
    };
    assert_eq!(
        search(&store, VectorSearchSource::Vector, missing, 20).await,
        ["legacy-scope"]
    );
    for kind in ["history", "record"] {
        let mut filter = Filter::project_union("demo");
        filter.must_eq("record_kind", kind);
        assert_eq!(
            search(&store, VectorSearchSource::Keyword, filter, 20).await,
            [kind]
        );
    }
}

#[tokio::test]
async fn insert_only_and_compare_state_do_not_replace_existing_revision_data() {
    let root = TempDir::new("qdrant-edge-revision");
    let store = open(&root);
    store
        .ensure_collection(collection(COLLECTION))
        .await
        .unwrap();
    let original = point(
        "revision",
        [1.0, 0.0],
        json!({"content":"original", "metadata":{"artesian_revision_phase":"staged"}}),
    );
    let duplicate = point("revision", [0.0, 1.0], json!({"content":"duplicate"}));
    let new = point("new-revision", [0.0, 1.0], json!({"content":"new"}));
    store.upsert(COLLECTION, vec![original]).await.unwrap();
    store
        .insert_revision_points(COLLECTION, vec![duplicate, new])
        .await
        .unwrap();
    assert!(
        store
            .get(COLLECTION, "new-revision")
            .await
            .unwrap()
            .is_some()
    );
    store
        .compare_revision_state(
            COLLECTION,
            "revision",
            MemoryState::Active,
            false,
            json!({"state":"retracted"}),
        )
        .await
        .unwrap();
    let staged = store.get(COLLECTION, "revision").await.unwrap().unwrap();
    assert!(staged.payload.get("state").is_none());
    assert_eq!(staged.payload["content"], "original");
    assert_eq!(staged.vector, [1.0, 0.0]);
    store
        .compare_revision_state(
            COLLECTION,
            "revision",
            MemoryState::Active,
            true,
            json!({"state":"archived","metadata":{}}),
        )
        .await
        .unwrap();
    store
        .compare_revision_state(
            COLLECTION,
            "revision",
            MemoryState::Active,
            false,
            json!({"state":"retracted"}),
        )
        .await
        .unwrap();
    tokio::try_join!(
        store.record_revision_usefulness(COLLECTION, "revision"),
        store.record_revision_usefulness(COLLECTION, "revision")
    )
    .unwrap();
    let archived = store.get(COLLECTION, "revision").await.unwrap().unwrap();
    assert_eq!(archived.payload["state"], "archived");
    assert_eq!(archived.payload["useful_count"], 2);
    assert_eq!(archived.payload["content"], "original");
}

#[tokio::test]
async fn collection_names_cannot_escape_the_shard_root() {
    let root = TempDir::new("qdrant-edge-paths");
    let store = open(&root);
    for name in ["", ".", "..", "a/escape", "a\\escape", "a..b"] {
        assert!(
            store.ensure_collection(collection(name)).await.is_err(),
            "{name:?}"
        );
        assert!(store.collection_present(name).await.is_err(), "{name:?}");
    }
    assert!(store.list_collections().await.unwrap().is_empty());
}
