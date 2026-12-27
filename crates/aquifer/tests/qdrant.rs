// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "qdrant")]

use std::{collections::BTreeMap, env, sync::Arc};

use aquifer::{
    Distance, Filter, FilterCondition, FilterValue, MemoryBackend, MemoryQuery, MemoryResult,
    MemoryTier, PINNED_FASTEMBED_DIMENSIONS, PINNED_FASTEMBED_MODEL, PayloadIndex, QdrantEndpoints,
    QdrantVectorStore, QdrantVectorStoreConfig, RrfOptions, StoreMemory, TextEmbedder,
    VectorCollection, VectorCollectionAdmin, VectorMemoryBackend, VectorMemoryConfig, VectorPoint,
    VectorSearch, VectorSearchSource, VectorStore, preflight_qdrant,
};
use chrono::Utc;
use qdrant_client::qdrant::{
    CreateFieldIndexCollectionBuilder, FieldType, StrictModeConfigBuilder, UpdateCollectionBuilder,
};

#[test]
fn qdrant_vector_backend_pins_fastembed_model_and_dimensions() {
    let config = QdrantVectorStoreConfig::new("http://127.0.0.1:6334");

    assert_eq!(config.url, "http://127.0.0.1:6334");
    assert_eq!(config.rest_url, None);
    assert_eq!(PINNED_FASTEMBED_MODEL, "intfloat/multilingual-e5-small");
    assert_eq!(PINNED_FASTEMBED_DIMENSIONS, 384);
}

#[test]
fn qdrant_endpoint_normalization_accepts_single_rest_url() {
    let endpoints = QdrantVectorStoreConfig::new("http://127.0.0.1:6333")
        .endpoints()
        .expect("REST URL should derive gRPC sibling");
    assert_eq!(
        endpoints,
        QdrantEndpoints {
            grpc_url: "http://127.0.0.1:6334".to_string(),
            rest_url: "http://127.0.0.1:6333".to_string(),
        }
    );
}

#[test]
fn qdrant_endpoint_normalization_names_custom_port_error() {
    let error = QdrantVectorStoreConfig::new("http://127.0.0.1:7444")
        .endpoints()
        .expect_err("custom single port should be actionable");
    assert!(
        error
            .to_string()
            .contains("pass --qdrant-rest-url explicitly")
    );
}

#[tokio::test]
async fn qdrant_preflight_reports_actionable_custom_port_error_without_network() {
    let error = preflight_qdrant(QdrantVectorStoreConfig::new("http://127.0.0.1:7444"))
        .await
        .expect_err("custom single port should fail before probing network");
    assert!(
        error
            .to_string()
            .contains("pass --qdrant-rest-url explicitly")
    );
}

// Keep dense ranking deterministic without loading an embedding model in CI.
struct KeywordFixtureEmbedder;

impl TextEmbedder for KeywordFixtureEmbedder {
    fn embed_query(&self, _: &str) -> MemoryResult<Vec<f32>> {
        Ok(vec![1.0, 0.0])
    }

    fn embed_passage(&self, _: &str) -> MemoryResult<Vec<f32>> {
        Ok(vec![0.0, 1.0])
    }
}

#[tokio::test]
#[ignore = "requires an isolated Qdrant with admin and read-only fixture credentials"]
async fn live_qdrant_doctor_checks_access_without_writes() {
    let mut config = QdrantVectorStoreConfig::new(env::var("QDRANT_URL").unwrap());
    config.rest_url = Some(env::var("QDRANT_REST_URL").unwrap());
    config.api_key = Some(env::var("QDRANT_API_KEY").unwrap());
    let admin = QdrantVectorStore::connect(config.clone()).unwrap();
    let collection = format!("artesian_test_doctor_{}", Utc::now().timestamp_millis());
    let missing = aquifer::preflight_qdrant_collection(config.clone(), &collection)
        .await
        .unwrap();
    assert!(missing.endpoints.is_ok());
    assert!(!missing.collection_exists.unwrap());
    admin
        .ensure_collection(VectorCollection {
            name: collection.clone(),
            dimensions: 2,
            distance: Distance::Cosine,
            quantization: Default::default(),
        })
        .await
        .unwrap();

    let mut read_only = config.clone();
    read_only.api_key = Some(env::var("QDRANT_READ_ONLY_API_KEY").unwrap());
    let valid = aquifer::preflight_qdrant_collection(read_only.clone(), &collection)
        .await
        .unwrap();
    assert!(valid.endpoints.is_ok());
    assert!(valid.collection_exists.unwrap());
    let backend = VectorMemoryBackend::with_embedder(
        QdrantVectorStore::connect(read_only).unwrap(),
        VectorMemoryConfig {
            dimensions: 2,
            ..VectorMemoryConfig::new(collection.as_str())
        },
        Arc::new(KeywordFixtureEmbedder),
    )
    .unwrap();
    assert_eq!(
        backend
            .probe_existing_vectors("readiness probe")
            .await
            .unwrap(),
        (false, false)
    );
    assert!(
        admin
            .get(&collection, aquifer::COMPAT_POINT_ID)
            .await
            .unwrap()
            .is_none()
    );

    admin
        .upsert(
            &collection,
            vec![VectorPoint {
                id: "00000000000000000000000000000001".into(),
                vector: vec![1.0, 0.0],
                payload: serde_json::json!({
                    "id": "00000000000000000000000000000001",
                    "node_id": "fixture:legacy-entry",
                    "content": "An existing entry without embedding metadata",
                    "tags": [],
                    "metadata": {},
                    "tier": "l0-raw",
                    "created_at": Utc::now(),
                }),
            }],
        )
        .await
        .unwrap();
    assert_eq!(
        backend
            .probe_existing_vectors("readiness probe")
            .await
            .unwrap(),
        (true, false)
    );
    assert!(
        admin
            .get(&collection, aquifer::COMPAT_POINT_ID)
            .await
            .unwrap()
            .is_none()
    );

    let backend = backend.with_read_only_retrieval();
    let hits = backend
        .find(MemoryQuery::new("existing entry"))
        .await
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].record.access_count, 0);
    assert!(hits[0].record.last_access.is_none());
    assert!(
        admin
            .get(&collection, aquifer::COMPAT_POINT_ID)
            .await
            .unwrap()
            .is_none()
    );
    let saved = admin
        .get(&collection, "00000000000000000000000000000001")
        .await
        .unwrap()
        .unwrap();
    assert!(saved.payload.get("access_count").is_none());
    assert!(saved.payload.get("last_access").is_none());

    let actual_collection = admin
        .client()
        .collection_info(&collection)
        .await
        .unwrap()
        .result
        .unwrap();
    assert!(actual_collection.payload_schema.is_empty());

    config.api_key = Some("wrong-doctor-fixture-key".into());
    let invalid = aquifer::preflight_qdrant_collection(config, &collection)
        .await
        .unwrap();
    assert!(invalid.endpoints.is_ok());
    let access_error = invalid.collection_exists.unwrap_err().to_string();
    assert!(
        access_error.contains("Qdrant gRPC CollectionExists"),
        "{access_error}"
    );
    assert!(
        access_error.contains("Unauthenticated (16)"),
        "{access_error}"
    );
}

#[tokio::test]
#[ignore = "requires a disposable local Qdrant instance via ARTESIAN_TEST_QDRANT_URL"]
async fn live_qdrant_distinct_payload_values_preserve_scalar_projects() {
    let (url, rest_url, api_key) = if let Ok(url) = env::var("ARTESIAN_TEST_QDRANT_URL") {
        (
            url,
            env::var("ARTESIAN_TEST_QDRANT_REST_URL").ok(),
            env::var("ARTESIAN_TEST_QDRANT_API_KEY").ok(),
        )
    } else {
        (
            env::var("QDRANT_URL")
                .expect("ARTESIAN_TEST_QDRANT_URL must point to a disposable Qdrant instance"),
            env::var("QDRANT_REST_URL").ok(),
            env::var("QDRANT_API_KEY").ok(),
        )
    };
    let mut config = QdrantVectorStoreConfig::new(url);
    config.rest_url = rest_url;
    config.api_key = api_key;
    let store = QdrantVectorStore::connect(config).expect("connect to Qdrant");
    let collection = format!("artesian_test_projects_{}", Utc::now().timestamp_millis());
    let backend = VectorMemoryBackend::with_embedder(
        &store,
        VectorMemoryConfig {
            dimensions: 2,
            ..VectorMemoryConfig::new(&collection)
        },
        Arc::new(KeywordFixtureEmbedder),
    )
    .unwrap();
    assert!(backend.projects().await.unwrap().is_empty());
    assert!(!store.collection_present(&collection).await.unwrap());

    store
        .ensure_collection(VectorCollection {
            name: collection.clone(),
            dimensions: 2,
            distance: Distance::Cosine,
            quantization: Default::default(),
        })
        .await
        .unwrap();

    let uuid_project = "01234567-89ab-4def-8123-456789abcdef";
    store
        .upsert(
            &collection,
            ["zeta", "", "alpha", "zeta"]
                .into_iter()
                .enumerate()
                .map(|(index, project)| VectorPoint {
                    id: format!("project-{index}"),
                    vector: vec![1.0, 0.0],
                    payload: serde_json::json!({
                        "project": project,
                        "typed_project": if index == 0 { uuid_project } else { "plain-project" },
                    }),
                })
                .collect(),
        )
        .await
        .unwrap();

    store
        .client()
        .update_collection(
            UpdateCollectionBuilder::new(&collection).strict_mode_config(
                StrictModeConfigBuilder::default()
                    .enabled(true)
                    .max_query_limit(2),
            ),
        )
        .await
        .unwrap();
    let expected = ["", "alpha", "zeta"];
    assert_eq!(
        backend
            .projects()
            .await
            .expect("unindexed fallback must paginate within the strict query limit"),
        expected,
    );

    store
        .client()
        .update_collection(
            UpdateCollectionBuilder::new(&collection)
                .strict_mode_config(StrictModeConfigBuilder::default().enabled(false)),
        )
        .await
        .unwrap();
    store
        .ensure_payload_index(
            &collection,
            PayloadIndex {
                field: "project".to_owned(),
            },
        )
        .await
        .unwrap();
    assert_eq!(
        store
            .distinct_payload_values(&collection, "project")
            .await
            .unwrap(),
        expected,
    );

    let control_id =
        "artesian-control-v1:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    store
        .upsert(
            &collection,
            [
                ("array", serde_json::json!({"project": ["array-only"]})),
                ("number", serde_json::json!({"project": 42})),
                (
                    "__artesian_compat",
                    serde_json::json!({"id": "__artesian_compat", "kind": "artesian.compat"}),
                ),
                (
                    control_id,
                    serde_json::json!({
                        "kind": "artesian.control.v1",
                        "id": control_id,
                        "node_id": control_id,
                        "project": "control-only",
                    }),
                ),
            ]
            .into_iter()
            .map(|(id, payload)| VectorPoint {
                id: id.to_owned(),
                vector: vec![1.0, 0.0],
                payload,
            })
            .collect(),
        )
        .await
        .unwrap();
    assert_eq!(
        store
            .distinct_payload_values(&collection, "project")
            .await
            .unwrap(),
        expected,
    );
    store
        .client()
        .create_field_index(
            CreateFieldIndexCollectionBuilder::new(&collection, "typed_project", FieldType::Uuid)
                .wait(true),
        )
        .await
        .unwrap();
    assert_eq!(
        store
            .distinct_payload_values(&collection, "typed_project")
            .await
            .unwrap(),
        [uuid_project, "plain-project"],
    );
    store.delete_collection(&collection).await.unwrap();
}

#[tokio::test]
#[ignore = "requires a local Qdrant instance and QDRANT_URL"]
async fn live_qdrant_keyword_search_ranks_late_matches() {
    let url = env::var("QDRANT_URL").expect("QDRANT_URL must point to a disposable database");
    let mut config = QdrantVectorStoreConfig::new(url);
    config.rest_url = env::var("QDRANT_REST_URL").ok();
    config.api_key = env::var("QDRANT_API_KEY").ok();
    let store = QdrantVectorStore::connect(config).expect("connect to Qdrant");
    let collection = format!("artesian_test_keywords_{}", Utc::now().timestamp_millis());
    store
        .ensure_collection(VectorCollection {
            name: collection.clone(),
            dimensions: 2,
            distance: Distance::Cosine,
            quantization: Default::default(),
        })
        .await
        .expect("create the fixture collection");

    let timestamp = Utc::now();
    let points = (0..515)
        .map(|index| {
            let id = format!("{index:032x}");
            let (node, content) = match index {
                0 => ("first", "lantern"),
                1 => ("a-dense", "coastal beacon"),
                2 => ("earlier", "путевой ФОНАРЬ CAFÉteria"),
                400 => ("z-late", "preLANTERNpost путевой ФОНАРЬ CAFÉteria"),
                405 => ("other-tie", "lantern ФОНАРЬ café"),
                510 => ("archived", "archivium lantern ФОНАРЬ café"),
                511 => ("outside-project", "lantern ФОНАРЬ café compass"),
                _ => ("filler", "filler"),
            };
            let mut payload = serde_json::json!({
                "id": id,
                "node_id": format!("fixture:{node}"),
                "content": content,
                "project": if index == 511 { "elsewhere" } else { "keyword-test" },
                "tags": if index <= 2 { vec!["early"] } else { vec!["late"] },
                "created_at": timestamp,
                "metadata": {},
                "tier": "l1-atom",
                "ordinal": index,
            });
            if index == 510 {
                payload["state"] = "archived".into();
            }
            VectorPoint {
                id,
                vector: if index == 1 {
                    vec![1.0, 0.0]
                } else {
                    vec![0.0, 1.0]
                },
                payload,
            }
        })
        .collect();
    store
        .upsert(&collection, points)
        .await
        .expect("store the ordered fixture points");

    let text = "lantern фонарь café compass";
    let search = VectorSearch {
        vector: None,
        text: Some(text.to_string()),
        filter: Filter::project_union("keyword-test"),
        limit: 3,
        source: VectorSearchSource::Keyword,
    };
    let hits = store
        .search(&collection, search.clone())
        .await
        .expect("search all pages");
    assert_eq!(
        hits.iter()
            .map(|hit| (hit.point.payload["node_id"].as_str().unwrap(), hit.score))
            .collect::<Vec<_>>(),
        vec![
            ("fixture:z-late", 3.0),
            ("fixture:other-tie", 3.0),
            ("fixture:archived", 3.0)
        ],
        "late lexical hits keep substring term scores and point-ID order across pages"
    );

    let mut full_match = search.clone();
    full_match.text = Some("lantern фонарь café".to_string());
    full_match.limit = 2;
    assert_eq!(
        store
            .search(&collection, full_match)
            .await
            .expect("rank full matches"),
        hits[..2],
        "provable full matches produce the same top-k as an exhaustive search"
    );

    let mut short = search.clone();
    short.text = Some("te te".to_string());
    short.limit = 1;
    let hits = store
        .search(&collection, short)
        .await
        .expect("rank short duplicate terms");
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].point.payload["node_id"], "fixture:first");
    assert_eq!(hits[0].score, 2.0);

    let mut residual = search.clone();
    residual.filter.should = vec![
        FilterCondition::Eq {
            field: "ordinal".to_string(),
            value: FilterValue::Number(400.0),
        },
        FilterCondition::Eq {
            field: "tags".to_string(),
            value: FilterValue::String("missing-tag".to_string()),
        },
    ];
    let hits = store
        .search(&collection, residual)
        .await
        .expect("rank the residual disjunction");
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].point.payload["node_id"], "fixture:z-late");

    let mut browse = search.clone();
    browse.text = None;
    browse.limit = 1;
    let hits = store.search(&collection, browse).await.expect("browse");
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].point.payload["node_id"], "fixture:first");
    assert_eq!(hits[0].score, 1.0);

    let mut filtered = search.clone();
    filtered.filter.must_eq("tags", "early");
    filtered.text = Some("фонарь café".to_string());
    let hits = store
        .search(&collection, filtered.clone())
        .await
        .expect("rank the early tagged records");
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].point.payload["node_id"], "fixture:earlier");
    assert_eq!(hits[0].score, 2.0);

    filtered.text = Some("compass".to_string());
    assert!(
        store
            .search(&collection, filtered.clone())
            .await
            .expect("keyword miss")
            .is_empty()
    );
    let missing = format!("{collection}_missing");
    assert!(store.search(&missing, filtered.clone()).await.is_err());
    filtered.limit = 0;
    assert!(
        store
            .search(&missing, filtered)
            .await
            .expect("zero limit needs no collection")
            .is_empty()
    );

    let dense = store
        .search(
            &collection,
            VectorSearch {
                vector: Some(vec![1.0, 0.0]),
                text: None,
                limit: 1,
                source: VectorSearchSource::Vector,
                ..search.clone()
            },
        )
        .await
        .expect("query the independent dense lane");
    assert_eq!(dense.len(), 1);
    assert_eq!(dense[0].point.payload["node_id"], "fixture:a-dense");

    let mut config = VectorMemoryConfig::new(collection.clone()).with_track_access(false);
    config.dimensions = 2;
    let backend =
        VectorMemoryBackend::with_embedder(&store, config, Arc::new(KeywordFixtureEmbedder))
            .expect("build a backend with controlled embeddings");
    let query = MemoryQuery::new(text)
        .with_project("keyword-test")
        .with_limit(1);
    let hits = backend
        .find(query.clone())
        .await
        .expect("hybrid keyword and dense recall");
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].record.node_id, "fixture:z-late");
    let overlap = MemoryQuery {
        text: "фонарь café beacon".to_string(),
        ..query.clone()
    };
    let hits = backend
        .hybrid_rrf(
            overlap.clone().with_limit(4),
            overlap,
            RrfOptions {
                limit: 1,
                ..RrfOptions::default()
            },
        )
        .await
        .expect("fuse the dense leader's lower-ranked lexical hit");
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].record.node_id, "fixture:a-dense");
    assert!(hits[0].score > 1.0 / 61.0, "a strict fused-score lead wins");

    let hits = backend
        .find(MemoryQuery {
            text: "lantern archivium".to_string(),
            ..query.clone()
        })
        .await
        .expect("rank eligible lexical matches");
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].record.node_id, "fixture:first");
    let hits = backend
        .find(MemoryQuery {
            text: "lantern archivium".to_string(),
            include_archived: true,
            ..query
        })
        .await
        .expect("rank explicitly included archived records");
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].record.node_id, "fixture:archived");

    store
        .ensure_payload_index(
            &collection,
            PayloadIndex {
                field: "content".to_string(),
            },
        )
        .await
        .expect("add a native content index with different tokenization");
    store
        .client()
        .update_collection(
            UpdateCollectionBuilder::new(&collection).strict_mode_config(
                StrictModeConfigBuilder::default()
                    .enabled(true)
                    .max_query_limit(64),
            ),
        )
        .await
        .expect("enforce a smaller scroll limit for the indexed collection");
    let mut late = store
        .get(&collection, &format!("{:032x}", 400))
        .await
        .expect("retrieve the late point")
        .expect("late point exists");
    late.vector = vec![0.0, 1.0];
    late.payload["content"] = "preUPDATEpost".into();
    store
        .upsert(&collection, vec![late])
        .await
        .expect("update the fixture point");
    let hits = store
        .search(
            &collection,
            VectorSearch {
                text: Some("update".to_string()),
                ..search
            },
        )
        .await
        .expect("find the updated substring on an indexed collection");
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].point.payload["node_id"], "fixture:z-late");

    store
        .delete_collection(&collection)
        .await
        .expect("remove fixture collection");
}

#[tokio::test]
#[ignore = "requires a local Qdrant instance and QDRANT_URL"]
async fn live_qdrant_filters_any_and_all_tags_before_ranking() {
    let mut config =
        QdrantVectorStoreConfig::new(env::var("QDRANT_URL").expect("disposable Qdrant URL"));
    config.rest_url = env::var("QDRANT_REST_URL").ok();
    config.api_key = env::var("QDRANT_API_KEY").ok();
    let store = QdrantVectorStore::connect(config).expect("connect to Qdrant");
    let collection = format!("artesian_tags_{}", Utc::now().timestamp_millis());
    let backend = VectorMemoryBackend::with_embedder(
        store,
        VectorMemoryConfig {
            dimensions: 2,
            entity_linking: true,
            episode_context_window: 4,
            ..VectorMemoryConfig::new(collection.clone())
        },
        Arc::new(KeywordFixtureEmbedder),
    )
    .expect("create fixed-embedding backend");
    for (node, project, owner, tags, content) in [
        (
            "other-color",
            "demo",
            "editor",
            ["current", "service:blue"],
            "credential credential credential",
        ),
        (
            "previous",
            "demo",
            "editor",
            ["previous", "service:green"],
            "credential credential credential",
        ),
        (
            "other-project",
            "other",
            "editor",
            ["current", "service:green"],
            "credential credential credential",
        ),
        (
            "other-owner",
            "demo",
            "other",
            ["current", "service:green"],
            "credential credential credential",
        ),
        (
            "prefix",
            "demo",
            "editor",
            ["current", "service:greenish"],
            "credential credential credential",
        ),
        (
            "case",
            "demo",
            "editor",
            ["current", "service:Green"],
            "credential credential credential",
        ),
        (
            "retired",
            "demo",
            "editor",
            ["current", "service:green"],
            "CREDENTIAL credential credential",
        ),
        (
            "wanted",
            "demo",
            "editor",
            ["current", "service:green"],
            "credential policy",
        ),
    ] {
        let mut memory = StoreMemory::atom(content);
        memory.node_id = Some(node.to_owned());
        memory.project = Some(project.to_owned());
        memory.user_id = Some(owner.to_owned());
        memory.tags = tags.map(str::to_owned).into();
        let record = backend.store(memory).await.expect("store tag fixture");
        if node == "retired" {
            let mut point = backend
                .vector_store()
                .get(&collection, record.id.as_str())
                .await
                .expect("load retired fixture")
                .expect("fixture exists");
            point.vector = vec![0.0, 1.0]; // The fixture passage embedding.
            point.payload["state"] = serde_json::json!("archived");
            backend
                .vector_store()
                .upsert(&collection, vec![point])
                .await
                .expect("archive fixture");
        }
    }
    let mut query = MemoryQuery::new("credential")
        .with_project("demo")
        .with_limit(1)
        .with_tags(
            vec!["current".into()],
            vec!["service:green".into(), "service:violet".into()],
        );
    query.user_id = Some("editor".into());
    let hits = backend
        .find(query.clone())
        .await
        .expect("filter tags inside Qdrant");
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].record.node_id, "wanted");

    let mut cached = query.clone().with_limit(10);
    cached.text = "CREDENTIAL".into();
    let hits = backend
        .find(cached)
        .await
        .expect("tagged recall with the warmed entity index");
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].record.node_id, "wanted");

    let mut neighbor = StoreMemory::atom("credential credential with CREDENTIAL and the same tags");
    neighbor.node_id = Some("neighbor".into());
    neighbor.project = Some("demo".into());
    neighbor.user_id = Some("editor".into());
    neighbor.tags = vec!["current".into(), "service:green".into()];
    backend
        .store(neighbor)
        .await
        .expect("store a scoped neighbor");
    query.text = "CREDENTIAL".into();
    query.node_id = Some("wanted".into());
    let hits = backend
        .find(query)
        .await
        .expect("find the exact tagged node");
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].record.node_id, "wanted");
    backend
        .vector_store()
        .delete_collection(&collection)
        .await
        .expect("clean up fixture");
}

#[tokio::test]
#[ignore = "requires a local Qdrant instance and QDRANT_URL"]
async fn live_qdrant_vector_backend_satisfies_memory_contract() {
    let Ok(url) = env::var("QDRANT_URL") else {
        eprintln!("QDRANT_URL is not set; skipping live Qdrant test");
        return;
    };
    let mut config = QdrantVectorStoreConfig::new(url);
    config.rest_url = env::var("QDRANT_REST_URL").ok();
    config.api_key = env::var("QDRANT_API_KEY").ok();
    let collection = format!("artesian_test_{}", Utc::now().timestamp_millis());
    let store = QdrantVectorStore::connect(config).expect("Qdrant store should connect");
    let backend = VectorMemoryBackend::new(store, VectorMemoryConfig::new(collection.clone()))
        .expect("backend should construct");

    let stored = backend
        .store(StoreMemory {
            content: "Qdrant stores durable multilingual context".to_string(),
            tags: vec!["qdrant".to_string()],
            metadata: BTreeMap::new(),
            tier: MemoryTier::L1Atom,
            node_id: Some("node:qdrant".to_string()),
            created_at: None,
            scope: None,
            agent_id: None,
            session_id: None,
            task_id: None,
            user_id: None,
            project: None,
            source: None,
            author_id: None,
            confidence: None,
            record_kind: None,
            evidence_ref: None,
            supersedes_id: None,
            relations: Vec::new(),
        })
        .await
        .expect("store should succeed");
    backend
        .store(StoreMemory {
            content: "hybrid vector keyword retrieval".to_string(),
            tags: Vec::new(),
            metadata: BTreeMap::new(),
            tier: MemoryTier::L1Atom,
            node_id: Some("node:qdrant-rrf".to_string()),
            created_at: None,
            scope: None,
            agent_id: None,
            session_id: None,
            task_id: None,
            user_id: None,
            project: None,
            source: None,
            author_id: None,
            confidence: None,
            record_kind: None,
            evidence_ref: None,
            supersedes_id: None,
            relations: Vec::new(),
        })
        .await
        .expect("second store should succeed");

    let mut find_query = MemoryQuery::new("durable context").with_limit(5);
    find_query.track_access = Some(false);
    let found = backend.find(find_query).await.expect("find should succeed");
    let drill_down = backend
        .get_node("node:qdrant")
        .await
        .expect("get_node should succeed");
    let hybrid = backend
        .hybrid_rrf(
            MemoryQuery::new("hybrid").with_limit(5),
            MemoryQuery::new("retrieval").with_limit(5),
            RrfOptions {
                limit: 5,
                ..RrfOptions::default()
            },
        )
        .await
        .expect("hybrid should succeed");

    assert!(
        found.iter().any(|hit| hit.record.node_id == "node:qdrant"),
        "find should return Qdrant record, got {found:?}"
    );
    assert_eq!(drill_down, Some(stored));
    assert!(
        hybrid
            .iter()
            .any(|hit| hit.record.node_id == "node:qdrant-rrf"),
        "hybrid should return Qdrant RRF record, got {hybrid:?}"
    );

    backend
        .vector_store()
        .delete_collection(&collection)
        .await
        .expect("cleanup test collection");
}

/// Live small-to-big on Qdrant: a multi-chunk document must expand to its bounded
/// parent-section window (same-parent hits deduped to one, node_id = parent) and be
/// reconstructable via `get_node`. This exercises the filter-only sibling lookup that
/// the empty-text fix repaired on Qdrant.
#[tokio::test]
#[ignore = "requires a local Qdrant instance and QDRANT_URL"]
async fn live_qdrant_small_to_big_expands_and_reconstructs() {
    let Ok(url) = env::var("QDRANT_URL") else {
        eprintln!("QDRANT_URL is not set; skipping live Qdrant test");
        return;
    };
    let mut config = QdrantVectorStoreConfig::new(url);
    config.rest_url = env::var("QDRANT_REST_URL").ok();
    config.api_key = env::var("QDRANT_API_KEY").ok();
    let collection = format!("artesian_test_s2b_{}", Utc::now().timestamp_millis());
    let store = QdrantVectorStore::connect(config).expect("Qdrant store should connect");
    let backend = VectorMemoryBackend::new(store, VectorMemoryConfig::new(collection.clone()))
        .expect("backend should construct");

    let marker = "qdrant-kumquat-marker-nine";
    let big = format!(
        "{}\n\nthe key fact is {marker}\n\n{}",
        "alpha beta gamma. ".repeat(2_000),
        "delta epsilon zeta. ".repeat(2_000),
    );
    backend
        .store(StoreMemory {
            content: big,
            tags: vec!["big".to_string()],
            metadata: BTreeMap::new(),
            tier: MemoryTier::L1Atom,
            node_id: Some("node:s2b#chunk-42".to_string()),
            created_at: None,
            scope: None,
            agent_id: None,
            session_id: None,
            task_id: None,
            user_id: None,
            project: None,
            source: None,
            author_id: None,
            confidence: None,
            record_kind: None,
            evidence_ref: None,
            supersedes_id: None,
            relations: Vec::new(),
        })
        .await
        .expect("store should succeed");

    let hits = backend
        .find(MemoryQuery::new("the key fact qdrant-kumquat-marker-nine").with_limit(5))
        .await
        .expect("find should succeed");
    let marker_hit = hits
        .iter()
        .find(|hit| hit.record.content.contains(marker))
        .expect("the marker chunk must be retrieved");
    assert_eq!(marker_hit.record.node_id, "node:s2b#chunk-42");
    assert!(
        marker_hit.record.content.chars().count() > 1_600,
        "small-to-big must expand the matched chunk on Qdrant; got {} chars",
        marker_hit.record.content.chars().count()
    );
    assert_eq!(
        hits.iter()
            .filter(|hit| hit.record.node_id == marker_hit.record.node_id)
            .count(),
        1,
        "same-parent hits must dedup to one expanded hit"
    );

    let mut lookup = MemoryQuery::new("").with_limit(1);
    lookup.node_id = Some(marker_hit.record.node_id.clone());
    let found = backend
        .find(lookup)
        .await
        .expect("parent lookup should succeed");
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].record.node_id, marker_hit.record.node_id);
    assert!(found[0].record.content.chars().count() > 1_600);

    let full = backend
        .get_node(&marker_hit.record.node_id)
        .await
        .expect("get_node should succeed")
        .expect("parent node should reconstruct from chunks");
    assert!(
        full.content.chars().count() > 50_000,
        "drill-down must reconstruct the full document; got {} chars",
        full.content.chars().count()
    );
    assert!(full.content.contains(marker));

    backend
        .vector_store()
        .delete_collection(&collection)
        .await
        .expect("cleanup test collection");
}

#[tokio::test]
#[ignore = "requires a local Qdrant instance and QDRANT_URL"]
async fn live_qdrant_collections_isolate_two_projects() {
    let Ok(url) = env::var("QDRANT_URL") else {
        eprintln!("QDRANT_URL is not set; skipping live Qdrant isolation test");
        return;
    };
    let collection_suffix = Utc::now().timestamp_millis();
    let mut config_a = QdrantVectorStoreConfig::new(url.clone());
    config_a.rest_url = env::var("QDRANT_REST_URL").ok();
    config_a.api_key = env::var("QDRANT_API_KEY").ok();
    let mut config_b = QdrantVectorStoreConfig::new(url);
    config_b.rest_url = env::var("QDRANT_REST_URL").ok();
    config_b.api_key = env::var("QDRANT_API_KEY").ok();
    let project_a = VectorMemoryBackend::new(
        QdrantVectorStore::connect(config_a).expect("project A Qdrant should connect"),
        VectorMemoryConfig::new(format!("artesian_project_a_{collection_suffix}")),
    )
    .expect("project A backend should construct");
    let project_b = VectorMemoryBackend::new(
        QdrantVectorStore::connect(config_b).expect("project B Qdrant should connect"),
        VectorMemoryConfig::new(format!("artesian_project_b_{collection_suffix}")),
    )
    .expect("project B backend should construct");

    project_a
        .store(StoreMemory {
            content: "same phrase isolated to qdrant project alpha".to_string(),
            tags: Vec::new(),
            metadata: BTreeMap::new(),
            tier: MemoryTier::L1Atom,
            node_id: Some("node:qdrant-project-a".to_string()),
            created_at: None,
            scope: None,
            agent_id: None,
            session_id: None,
            task_id: None,
            user_id: Some("user-a".to_string()),
            project: None,
            source: None,
            author_id: None,
            confidence: None,
            record_kind: None,
            evidence_ref: None,
            supersedes_id: None,
            relations: Vec::new(),
        })
        .await
        .expect("project A store should succeed");
    project_b
        .store(StoreMemory {
            content: "same phrase isolated to qdrant project beta".to_string(),
            tags: Vec::new(),
            metadata: BTreeMap::new(),
            tier: MemoryTier::L1Atom,
            node_id: Some("node:qdrant-project-b".to_string()),
            created_at: None,
            scope: None,
            agent_id: None,
            session_id: None,
            task_id: None,
            user_id: Some("user-b".to_string()),
            project: None,
            source: None,
            author_id: None,
            confidence: None,
            record_kind: None,
            evidence_ref: None,
            supersedes_id: None,
            relations: Vec::new(),
        })
        .await
        .expect("project B store should succeed");

    let hits_a = project_a
        .find(MemoryQuery::new("same phrase isolated").with_limit(10))
        .await
        .expect("project A find should succeed");
    let hits_b = project_b
        .find(MemoryQuery::new("same phrase isolated").with_limit(10))
        .await
        .expect("project B find should succeed");

    assert_eq!(hits_a.len(), 1);
    assert_eq!(hits_a[0].record.node_id, "node:qdrant-project-a");
    assert_eq!(hits_b.len(), 1);
    assert_eq!(hits_b[0].record.node_id, "node:qdrant-project-b");

    project_a
        .vector_store()
        .delete_collection(&format!("artesian_project_a_{collection_suffix}"))
        .await
        .expect("cleanup project A collection");
    project_b
        .vector_store()
        .delete_collection(&format!("artesian_project_b_{collection_suffix}"))
        .await
        .expect("cleanup project B collection");
}

#[tokio::test]
#[ignore = "requires a local Qdrant instance and QDRANT_URL"]
async fn live_qdrant_project_union_prevents_cross_project_leaks() {
    let Ok(url) = env::var("QDRANT_URL") else {
        eprintln!("QDRANT_URL is not set; skipping live Qdrant test");
        return;
    };
    let mut config = QdrantVectorStoreConfig::new(url);
    config.rest_url = env::var("QDRANT_REST_URL").ok();
    config.api_key = env::var("QDRANT_API_KEY").ok();
    let collection = format!("artesian_project_union_{}", Utc::now().timestamp_millis());
    let backend = VectorMemoryBackend::new(
        QdrantVectorStore::connect(config).expect("Qdrant store should connect"),
        VectorMemoryConfig::new(collection.clone()),
    )
    .expect("backend should construct");

    for (node, project) in [
        ("node:qdrant-project-a", Some("A")),
        ("node:qdrant-project-shared", Some("shared")),
        ("node:qdrant-project-b", Some("B")),
        ("node:qdrant-project-untagged", None),
    ] {
        let mut memory = StoreMemory::atom(format!("qdrant partition sentinel {node}"));
        memory.node_id = Some(node.to_string());
        memory.project = project.map(str::to_string);
        backend.store(memory).await.expect("store should succeed");
    }

    let mut query_a = MemoryQuery::new("qdrant partition sentinel").with_limit(10);
    query_a.project = Some("A".to_string());
    let nodes_a = backend
        .find(query_a)
        .await
        .expect("project A recall")
        .into_iter()
        .map(|hit| hit.record.node_id)
        .collect::<Vec<_>>();
    assert!(
        nodes_a.contains(&"node:qdrant-project-a".to_string()),
        "{nodes_a:?}"
    );
    assert!(
        nodes_a.contains(&"node:qdrant-project-shared".to_string()),
        "{nodes_a:?}"
    );
    assert!(
        nodes_a.contains(&"node:qdrant-project-untagged".to_string()),
        "{nodes_a:?}"
    );
    assert!(
        !nodes_a.contains(&"node:qdrant-project-b".to_string()),
        "cross-project leak into A recall: {nodes_a:?}"
    );

    let mut query_b = MemoryQuery::new("qdrant partition sentinel").with_limit(10);
    query_b.project = Some("B".to_string());
    let nodes_b = backend
        .find(query_b)
        .await
        .expect("project B recall")
        .into_iter()
        .map(|hit| hit.record.node_id)
        .collect::<Vec<_>>();
    assert!(
        !nodes_b.contains(&"node:qdrant-project-a".to_string()),
        "cross-project leak into B recall: {nodes_b:?}"
    );

    let default_nodes = backend
        .find(MemoryQuery::new("qdrant partition sentinel").with_limit(10))
        .await
        .expect("default recall")
        .into_iter()
        .map(|hit| hit.record.node_id)
        .collect::<Vec<_>>();
    assert!(
        !default_nodes.contains(&"node:qdrant-project-a".to_string())
            && !default_nodes.contains(&"node:qdrant-project-b".to_string()),
        "unset project fell back to whole-collection recall: {default_nodes:?}"
    );

    let projects = backend.projects().await.expect("project discovery");
    assert!(projects.contains(&"A".to_string()), "{projects:?}");
    assert!(projects.contains(&"B".to_string()), "{projects:?}");
    assert!(projects.contains(&"shared".to_string()), "{projects:?}");

    backend
        .vector_store()
        .delete_collection(&collection)
        .await
        .expect("cleanup project union collection");
}

#[tokio::test]
#[ignore = "requires a disposable Qdrant 1.19 endpoint"]
async fn live_qdrant_scoped_hybrid_and_evidence_projection() {
    struct DenseFixture;
    impl TextEmbedder for DenseFixture {
        fn embed_query(&self, _: &str) -> MemoryResult<Vec<f32>> {
            let mut vector = vec![0.0; 384];
            vector[0] = 1.0;
            Ok(vector)
        }
        fn embed_passage(&self, text: &str) -> MemoryResult<Vec<f32>> {
            self.embed_query(text)
        }
    }
    use sha2::{Digest, Sha256};
    let mut config = QdrantVectorStoreConfig::new(env::var("QDRANT_URL").unwrap());
    config.rest_url = env::var("QDRANT_REST_URL").ok();
    config.api_key = env::var("QDRANT_API_KEY").ok();
    let store = QdrantVectorStore::connect(config).unwrap();
    let collection = "artesian_scoped_hybrid_fixture";
    let backend = VectorMemoryBackend::with_embedder(
        &store,
        VectorMemoryConfig::new(collection),
        Arc::new(DenseFixture),
    )
    .unwrap();
    let scope =
        aquifer::ResolvedScope::parse("artesian_scoped_hybrid_fixture/alice/work/acme/projA")
            .unwrap();
    let text = "Scoped fixture проверки";
    for project in [
        scope.namespace_path.as_str(),
        "artesian_scoped_hybrid_fixture/alice/work/acme",
        "artesian_scoped_hybrid_fixture/alice/work/acme/projB",
        "artesian_scoped_hybrid_fixture/alice/work/contoso/general",
        "artesian_scoped_hybrid_fixture/bob/work/acme/general",
        "shared",
    ] {
        let mut memory = StoreMemory::atom(text);
        memory.project = Some(project.into());
        backend.store(memory).await.unwrap();
    }

    let pointer = aquifer::EvidencePointer {
        boundary_id: scope.boundary_id.clone().unwrap(),
        namespace_path: scope.namespace_path.clone(),
        tenant: Some("alice".into()),
        domain: Some("work/acme".into()),
        catalog: Some(collection.into()),
        doc_id: "doc".into(),
        chunk_id: "chunk".into(),
        sha256: format!("{:x}", Sha256::digest(b"document")),
        text_sha256: format!("{:x}", Sha256::digest(text.as_bytes())),
        page: Some(1),
        generation: 1,
        state: aquifer::MemoryState::Active,
    };
    store
        .index_evidence(
            collection,
            &scope,
            &pointer,
            DenseFixture.embed_query(text).unwrap(),
            text,
        )
        .await
        .unwrap();
    assert_eq!(
        store
            .search_evidence(
                collection,
                &scope,
                DenseFixture.embed_query(text).unwrap(),
                10
            )
            .await
            .unwrap(),
        [pointer]
    );
    let hits = backend
        .find(
            MemoryQuery::new(text)
                .with_project(&scope.namespace_path)
                .with_limit(10),
        )
        .await
        .unwrap();
    let paths = hits
        .iter()
        .map(|hit| hit.record.project.as_deref().unwrap())
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(paths, scope.readable_namespaces().collect());
    let info = store
        .client()
        .collection_info(collection)
        .await
        .unwrap()
        .result
        .unwrap();
    assert!(matches!(
        info.config
            .unwrap()
            .params
            .unwrap()
            .vectors_config
            .unwrap()
            .config,
        Some(qdrant_client::qdrant::vectors_config::Config::ParamsMap(_))
    ));
    assert!(info.payload_schema.contains_key("tenant_partition"));
    store.client().delete_collection(collection).await.unwrap();
}

#[tokio::test]
#[ignore = "requires live Qdrant via ARTESIAN_TEST_QDRANT_URL (and optional ARTESIAN_TEST_QDRANT_REST_URL / ARTESIAN_TEST_QDRANT_API_KEY)"]
async fn live_qdrant_concurrent_record_access_increments_both() {
    use aquifer::{
        MemoryId, MemoryRecord, MemoryTier, QdrantVectorStore, QdrantVectorStoreConfig, SearchHit,
        SearchSource, VectorCollection, VectorPoint, VectorStore,
    };
    use chrono::Utc;
    use std::collections::BTreeMap;

    let (url, rest_url, api_key) = if let Ok(url) = env::var("ARTESIAN_TEST_QDRANT_URL") {
        (
            url,
            env::var("ARTESIAN_TEST_QDRANT_REST_URL").ok(),
            env::var("ARTESIAN_TEST_QDRANT_API_KEY").ok(),
        )
    } else {
        (
            env::var("QDRANT_URL")
                .expect("ARTESIAN_TEST_QDRANT_URL must point to a disposable Qdrant instance"),
            env::var("QDRANT_REST_URL").ok(),
            env::var("QDRANT_API_KEY").ok(),
        )
    };
    let mut config = QdrantVectorStoreConfig::new(url);
    config.rest_url = rest_url;
    config.api_key = api_key;
    let store_a = QdrantVectorStore::connect(config.clone()).unwrap();
    let store_b = QdrantVectorStore::connect(config).unwrap();
    let collection = format!("artesian_m3_{}", Utc::now().timestamp_nanos_opt().unwrap());
    store_a
        .ensure_collection(VectorCollection {
            name: collection.clone(),
            dimensions: 3,
            distance: aquifer::Distance::Cosine,
            quantization: Default::default(),
        })
        .await
        .unwrap();

    let mut rec = MemoryRecord::new(
        MemoryId::new("m3-cas-test-id"),
        "node:m3-cas",
        "concurrent access test",
        vec![],
        BTreeMap::new(),
        MemoryTier::L1Atom,
    );
    rec.access_count = 7;
    rec.last_access = Some(Utc::now() - chrono::Duration::seconds(60));
    let initial = rec.access_count;
    store_a
        .upsert(
            &collection,
            vec![VectorPoint {
                id: rec.id.to_string(),
                vector: vec![1.0, 0.0, 0.0],
                payload: serde_json::to_value(&rec).unwrap(),
            }],
        )
        .await
        .unwrap();

    // Both callers pass the exact same stale hit snapshot concurrently.
    let stale_hit = SearchHit {
        record: rec.clone(),
        score: 1.0,
        source: SearchSource::Vector,
        telemetry: Default::default(),
    };
    let at = Utc::now();
    let (res_a, res_b) = tokio::join!(
        store_a.record_access(&collection, std::slice::from_ref(&stale_hit), at),
        store_b.record_access(&collection, std::slice::from_ref(&stale_hit), at),
    );
    res_a.unwrap();
    res_b.unwrap();

    let after = store_a
        .get(&collection, rec.id.as_str())
        .await
        .unwrap()
        .expect("point must remain present");
    let count = after.payload["access_count"].as_u64().unwrap() as u32;
    store_a
        .client()
        .delete_collection(&collection)
        .await
        .unwrap();
    assert_eq!(count, initial + 2);
}
