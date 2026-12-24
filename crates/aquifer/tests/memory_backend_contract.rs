// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

use aquifer::{
    DEFAULT_GRAPH_HOPS, FilesBackend, MemoryBackend, MemoryError, MemoryId, MemoryQuery,
    MemoryRecord, MemoryResult, MemoryScope, MemoryState, MemoryTier, OkfBackend, RecordKind,
    Relation, RrfOptions, SearchHit, StoreMemory,
};
#[cfg(feature = "sqlite-vec")]
use aquifer::{
    SqliteVecVectorStore, TextEmbedder, VectorMemoryBackend, VectorMemoryConfig, VectorStore,
    expand_hits_with_neighbors,
};
use artesian_test_support::TempDir;
use futures_util::{FutureExt, future::BoxFuture};

#[derive(Debug, Default)]
struct MockMemoryBackend {
    records: Arc<Mutex<Vec<MemoryRecord>>>,
}

impl MemoryBackend for MockMemoryBackend {
    fn find(&self, query: MemoryQuery) -> BoxFuture<'_, MemoryResult<Vec<SearchHit>>> {
        let records = Arc::clone(&self.records);
        async move {
            let needle = query.text.to_ascii_lowercase();
            let hits = records
                .lock()
                .expect("records lock should not be poisoned")
                .iter()
                .filter(|record| {
                    record.content.to_ascii_lowercase().contains(&needle)
                        && query
                            .node_id
                            .as_ref()
                            .is_none_or(|node_id| record.node_id == *node_id)
                        && query.scope.is_none_or(|scope| record.scope == Some(scope))
                        && query
                            .agent_id
                            .as_ref()
                            .is_none_or(|agent_id| record.agent_id.as_ref() == Some(agent_id))
                        && query
                            .session_id
                            .as_ref()
                            .is_none_or(|session_id| record.session_id.as_ref() == Some(session_id))
                        && query
                            .task_id
                            .as_ref()
                            .is_none_or(|task_id| record.task_id.as_ref() == Some(task_id))
                        && query
                            .user_id
                            .as_ref()
                            .is_none_or(|user_id| record.user_id.as_ref() == Some(user_id))
                })
                .cloned()
                .map(|record| SearchHit::keyword(record, 1.0))
                .collect();
            Ok(hits)
        }
        .boxed()
    }

    fn store(&self, memory: StoreMemory) -> BoxFuture<'_, MemoryResult<MemoryRecord>> {
        let records = Arc::clone(&self.records);
        async move {
            memory.validate_confidence()?;
            let mut records = records.lock().expect("records lock should not be poisoned");
            if let Some(existing) = records.iter().find(|record| {
                record.content == memory.content
                    && record.node_id == memory.node_id.as_deref().unwrap_or("node:contract")
                    && record.scope == memory.scope
                    && record.agent_id == memory.agent_id
                    && record.session_id == memory.session_id
                    && record.task_id == memory.task_id
                    && record.user_id == memory.user_id
                    && record.source == memory.source
                    && record.author_id == memory.author_id
                    && record.confidence == memory.confidence
            }) {
                return Ok(existing.clone());
            }
            let id = MemoryId::new(format!("memory-{}", records.len() + 1));
            let mut record = MemoryRecord::new(
                id,
                memory
                    .node_id
                    .unwrap_or_else(|| "node:contract".to_string()),
                memory.content,
                memory.tags,
                memory.metadata,
                memory.tier,
            );
            record.scope = memory.scope;
            record.agent_id = memory.agent_id;
            record.session_id = memory.session_id;
            record.task_id = memory.task_id;
            record.user_id = memory.user_id;
            record.author_id = memory.author_id;
            record.source = memory.source;
            record.confidence = memory.confidence;
            record.relations = memory.relations;
            records.push(record.clone());
            Ok(record)
        }
        .boxed()
    }

    fn get_node(&self, node_id: &str) -> BoxFuture<'_, MemoryResult<Option<MemoryRecord>>> {
        let records = Arc::clone(&self.records);
        let node_id = node_id.to_string();
        async move {
            Ok(records
                .lock()
                .expect("records lock should not be poisoned")
                .iter()
                .find(|record| record.node_id == node_id)
                .cloned())
        }
        .boxed()
    }
}

#[tokio::test]
async fn mock_backend_satisfies_memory_contract() {
    assert_backend_contract(&MockMemoryBackend::default()).await;
}

#[tokio::test]
async fn files_backend_satisfies_memory_contract() {
    let tempdir = TempDir::new("files-contract");
    assert_backend_contract(&FilesBackend::new(tempdir.path())).await;
}

#[cfg(feature = "sqlite-vec")]
#[tokio::test]
async fn sqlite_vec_backend_satisfies_memory_contract() {
    let store = SqliteVecVectorStore::in_memory().expect("sqlite-vec store should open");
    let backend = VectorMemoryBackend::with_embedder(
        store,
        VectorMemoryConfig {
            collection: "contract".to_string(),
            dimensions: TEST_DIMENSIONS,
            ..VectorMemoryConfig::new("contract")
        },
        Arc::new(TestEmbedder),
    )
    .expect("backend should construct");

    assert_backend_contract(&backend).await;
}

#[tokio::test]
async fn file_backends_preserve_and_filter_record_layers() {
    let files = TempDir::new("files-record-layers");
    let okf = TempDir::new("okf-record-layers");
    assert_record_layers(&FilesBackend::new(files.path())).await;
    assert_record_layers(&OkfBackend::new(okf.path())).await;
}

#[cfg(feature = "sqlite-vec")]
#[tokio::test]
async fn vector_backend_preserves_record_layers_through_bulk_store_and_parent_lookup() {
    let store = SqliteVecVectorStore::in_memory().unwrap();
    let config = VectorMemoryConfig {
        dimensions: TEST_DIMENSIONS,
        ..VectorMemoryConfig::new("record-layers")
    };
    let backend =
        VectorMemoryBackend::with_embedder(store, config, Arc::new(TestEmbedder)).unwrap();
    assert_record_layers(&backend).await;

    let mut memory = StoreMemory::atom("Long transcript for reconstruction. ".repeat(300))
        .with_record_kind(RecordKind::Record)
        .with_evidence_ref("transcript#12")
        .with_supersedes_id("old-transcript");
    memory.node_id = Some("transcript".into());
    let report = backend.bulk_store(vec![memory.clone()], 4).await;
    assert!(report.failures.is_empty(), "{:?}", report.failures);
    assert!(report.stored > 1);
    let parent = backend.get_node("transcript").await.unwrap().unwrap();
    assert_eq!(parent.metadata["reconstructed"], "true");
    assert_eq!(parent.record_kind, memory.record_kind);
    assert_eq!(parent.evidence_ref, memory.evidence_ref);
    assert_eq!(parent.supersedes_id, memory.supersedes_id);
    let mut query = MemoryQuery::new("").with_record_kind(RecordKind::Record);
    query.node_id = Some("transcript".into());
    let hits = backend.find(query).await.unwrap();
    assert!(!hits.is_empty());
    assert!(
        hits.iter()
            .all(|hit| hit.record.record_kind == parent.record_kind
                && hit.record.evidence_ref == parent.evidence_ref
                && hit.record.supersedes_id == parent.supersedes_id)
    );
}

async fn assert_record_layers(backend: &dyn MemoryBackend) {
    let legacy = backend
        .store(StoreMemory::atom("common legacy"))
        .await
        .unwrap();
    backend
        .store(StoreMemory::atom("common state").with_record_kind(RecordKind::State))
        .await
        .unwrap();
    let previous = backend
        .store(StoreMemory::atom("common history").with_record_kind(RecordKind::History))
        .await
        .unwrap();
    let candidate = StoreMemory::atom("common artifact")
        .with_record_kind(RecordKind::Record)
        .with_supersedes_id(previous.id.as_str());
    assert!(matches!(
        backend.store(candidate.clone()).await,
        Err(MemoryError::MissingEvidenceRef)
    ));
    let stored = backend
        .store(candidate.with_evidence_ref("ledger#7"))
        .await
        .unwrap();

    let query = MemoryQuery::new("common");
    let all = backend.find(query.clone()).await.unwrap();
    assert_eq!(all.len(), 4);
    assert!(
        all.iter()
            .any(|hit| hit.record.id == legacy.id && hit.record.record_kind.is_none())
    );
    let filtered = backend
        .find(query.with_record_kind(RecordKind::Record))
        .await
        .unwrap();
    assert_eq!(filtered.len(), 1);
    let recalled = &filtered[0].record;
    assert_eq!(recalled.id, stored.id);
    assert_eq!(recalled.record_kind, Some(RecordKind::Record));
    assert_eq!(recalled.evidence_ref.as_deref(), Some("ledger#7"));
    assert_eq!(
        recalled.supersedes_id.as_deref(),
        Some(previous.id.as_str())
    );
}

#[cfg(feature = "sqlite-vec")]
#[tokio::test]
async fn read_only_sqlite_recall_does_not_provision_or_update_records() {
    let dir = TempDir::new("sqlite-read-only");
    let path = dir.join("memory.db");
    let store_config = aquifer::SqliteVecVectorStoreConfig::new(&path);
    assert!(SqliteVecVectorStore::open_read_only(store_config.clone()).is_err());
    assert!(!path.exists());

    let config = VectorMemoryConfig {
        dimensions: TEST_DIMENSIONS,
        ..VectorMemoryConfig::new("reference")
    };
    let writable = VectorMemoryBackend::with_embedder(
        SqliteVecVectorStore::open(store_config.clone()).unwrap(),
        config.clone(),
        Arc::new(TestEmbedder),
    )
    .unwrap();
    let record = writable
        .store(StoreMemory::atom("reference checklist"))
        .await
        .unwrap();
    let read_only = VectorMemoryBackend::with_embedder(
        SqliteVecVectorStore::open_read_only(store_config).unwrap(),
        config,
        Arc::new(TestEmbedder),
    )
    .unwrap()
    .with_read_only_retrieval();
    let hits = read_only.find(MemoryQuery::new("checklist")).await.unwrap();
    assert_eq!(hits[0].record.id, record.id);
    let unchanged = writable.get_node(&record.node_id).await.unwrap().unwrap();
    assert_eq!(unchanged.access_count, 0);
    assert!(unchanged.last_access.is_none());
}

async fn assert_entity_relation_graph<B: MemoryBackend>(backend: &B) {
    backend
        .store(StoreMemory {
            node_id: Some("node:worker".to_string()),
            relations: vec![Relation::new("CacheWorker", "owns", "RetryPolicy", "")],
            ..StoreMemory::atom("Cache worker owns retry policy")
        })
        .await
        .expect("store worker memory");
    backend
        .store(StoreMemory {
            node_id: Some("node:policy".to_string()),
            relations: vec![Relation::new(
                "RetryPolicy",
                "uses",
                "ExponentialBackoff",
                "",
            )],
            ..StoreMemory::atom("Retry policy uses exponential backoff")
        })
        .await
        .expect("store policy memory");
    backend
        .store(StoreMemory {
            node_id: Some("node:unrelated".to_string()),
            ..StoreMemory::atom("Unrelated deployment window")
        })
        .await
        .expect("store unrelated memory");

    let by_entity = backend
        .by_entity("RetryPolicy")
        .await
        .expect("by_entity should succeed");
    let by_entity_nodes = by_entity
        .iter()
        .map(|record| record.node_id.as_str())
        .collect::<Vec<_>>();
    assert!(
        by_entity_nodes.contains(&"node:worker"),
        "{by_entity_nodes:?}"
    );
    assert!(
        by_entity_nodes.contains(&"node:policy"),
        "{by_entity_nodes:?}"
    );
    assert!(
        !by_entity_nodes.contains(&"node:unrelated"),
        "{by_entity_nodes:?}"
    );

    let neighbors = backend
        .neighbors("node:worker", DEFAULT_GRAPH_HOPS)
        .await
        .expect("neighbors should succeed");
    let neighbor_nodes = neighbors
        .iter()
        .map(|record| record.node_id.as_str())
        .collect::<Vec<_>>();
    assert!(
        neighbor_nodes.contains(&"node:policy"),
        "{neighbor_nodes:?}"
    );
    assert!(
        !neighbor_nodes.contains(&"node:worker"),
        "{neighbor_nodes:?}"
    );
}

#[tokio::test]
async fn files_backend_returns_relation_neighbors() {
    let tempdir = TempDir::new("files-relations");
    assert_entity_relation_graph(&FilesBackend::new(tempdir.path())).await;
}

#[cfg(feature = "sqlite-vec")]
#[tokio::test]
async fn sqlite_vec_backend_returns_relation_neighbors() {
    let store = SqliteVecVectorStore::in_memory().expect("sqlite-vec store should open");
    let backend = VectorMemoryBackend::with_embedder(
        store,
        VectorMemoryConfig {
            collection: "relations".to_string(),
            dimensions: TEST_DIMENSIONS,
            ..VectorMemoryConfig::new("relations")
        },
        Arc::new(TestEmbedder),
    )
    .expect("backend should construct");
    assert_entity_relation_graph(&backend).await;
}

#[cfg(feature = "sqlite-vec")]
#[tokio::test]
async fn relation_expansion_is_opt_in() {
    let store = SqliteVecVectorStore::in_memory().expect("sqlite-vec store should open");
    let backend = VectorMemoryBackend::with_embedder(
        store,
        VectorMemoryConfig {
            collection: "expand-relations".to_string(),
            dimensions: TEST_DIMENSIONS,
            ..VectorMemoryConfig::new("expand-relations")
        },
        Arc::new(TestEmbedder),
    )
    .expect("backend should construct");

    backend
        .store(StoreMemory {
            node_id: Some("node:anchor".to_string()),
            relations: vec![Relation::new("AnchorMemory", "links", "SharedEntity", "")],
            ..StoreMemory::atom("needle anchor memory")
        })
        .await
        .expect("store anchor");
    backend
        .store(StoreMemory {
            node_id: Some("node:neighbor".to_string()),
            relations: vec![Relation::new(
                "SharedEntity",
                "explains",
                "NeighborFact",
                "",
            )],
            ..StoreMemory::atom("neighbor fact without the query token")
        })
        .await
        .expect("store neighbor");

    let query = MemoryQuery::new("needle").with_limit(1);
    let default_hits = backend
        .find(query.clone())
        .await
        .expect("default find should succeed");
    let repeated_default_hits = backend
        .find(query)
        .await
        .expect("second default find should succeed");
    assert_eq!(
        serde_json::to_value(&default_hits).expect("hits should serialize"),
        serde_json::to_value(&repeated_default_hits).expect("hits should serialize"),
        "default retrieval must be unchanged without expansion"
    );
    assert_eq!(default_hits.len(), 1);
    assert_eq!(default_hits[0].record.node_id, "node:anchor");

    let expanded = expand_hits_with_neighbors(&backend, default_hits, DEFAULT_GRAPH_HOPS)
        .await
        .expect("expansion should succeed");
    let expanded_nodes = expanded
        .iter()
        .map(|hit| hit.record.node_id.as_str())
        .collect::<Vec<_>>();
    assert_eq!(expanded_nodes[0], "node:anchor");
    assert!(
        expanded_nodes.contains(&"node:neighbor"),
        "{expanded_nodes:?}"
    );
}

/// A tag filter is an explicit selection (e.g. always-inject project invariants), so a
/// tag-filtered find must return the tagged record regardless of query relevance and exclude
/// untagged records — uniformly across the lexical (files) and vector (sqlite-vec) backends.
async fn assert_tag_filter_always_injects<B: MemoryBackend>(backend: &B) {
    let invariant = StoreMemory {
        content: "never delete the production database".to_string(),
        tags: vec!["invariant".to_string()],
        node_id: Some("node:inv".to_string()),
        ..StoreMemory::atom("")
    };
    let plain = StoreMemory {
        content: "deployments run nightly".to_string(),
        node_id: Some("node:plain".to_string()),
        ..StoreMemory::atom("")
    };
    backend.store(invariant).await.expect("store invariant");
    backend.store(plain).await.expect("store plain");

    // Query text deliberately shares no token with the invariant.
    let mut query = MemoryQuery::new("zzz unrelated query token").with_limit(5);
    query.tags = vec!["invariant".to_string()];
    let hits = backend.find(query).await.expect("tag find should succeed");
    assert!(
        hits.iter()
            .any(|hit| hit.record.content.contains("production database")),
        "tag-filtered find must always return the tagged record regardless of relevance, got {hits:?}"
    );
    assert!(
        !hits
            .iter()
            .any(|hit| hit.record.content.contains("nightly")),
        "tag filter must exclude untagged records, got {hits:?}"
    );
}

#[tokio::test]
async fn files_backend_tag_filter_always_injects() {
    let tempdir = TempDir::new("files-tag-inject");
    assert_tag_filter_always_injects(&FilesBackend::new(tempdir.path())).await;
}

#[cfg(feature = "sqlite-vec")]
#[tokio::test]
async fn sqlite_vec_backend_tag_filter_always_injects() {
    let store = SqliteVecVectorStore::in_memory().expect("sqlite-vec store should open");
    let backend = VectorMemoryBackend::with_embedder(
        store,
        VectorMemoryConfig {
            collection: "tag-inject".to_string(),
            dimensions: TEST_DIMENSIONS,
            ..VectorMemoryConfig::new("tag-inject")
        },
        Arc::new(TestEmbedder),
    )
    .expect("backend should construct");
    assert_tag_filter_always_injects(&backend).await;
}

#[tokio::test]
async fn files_backend_round_trips_source_and_confidence() {
    let tempdir = TempDir::new("files-provenance");
    assert_provenance_round_trip(&FilesBackend::new(tempdir.path())).await;
}

#[cfg(feature = "sqlite-vec")]
#[tokio::test]
async fn sqlite_vec_backend_round_trips_source_and_confidence() {
    let store = SqliteVecVectorStore::in_memory().expect("sqlite-vec store should open");
    let backend = VectorMemoryBackend::with_embedder(
        store,
        VectorMemoryConfig {
            collection: "provenance".to_string(),
            dimensions: TEST_DIMENSIONS,
            ..VectorMemoryConfig::new("provenance")
        },
        Arc::new(TestEmbedder),
    )
    .expect("backend should construct");
    assert_provenance_round_trip(&backend).await;
}

#[tokio::test]
async fn files_backend_marks_used_and_retracts() {
    let tempdir = TempDir::new("files-utility-retract");
    assert_mark_used_and_retract(&FilesBackend::new(tempdir.path())).await;
}

#[cfg(feature = "sqlite-vec")]
#[tokio::test]
async fn sqlite_vec_backend_marks_used_and_retracts() {
    let store = SqliteVecVectorStore::in_memory().expect("sqlite-vec store should open");
    let backend = VectorMemoryBackend::with_embedder(
        store,
        VectorMemoryConfig {
            collection: "utility-retract".to_string(),
            dimensions: TEST_DIMENSIONS,
            ..VectorMemoryConfig::new("utility-retract")
        },
        Arc::new(TestEmbedder),
    )
    .expect("backend should construct");
    assert_mark_used_and_retract(&backend).await;
}

#[tokio::test]
async fn files_backend_surfaces_session_distance() {
    let tempdir = TempDir::new("files-session-distance");
    assert_session_distance(&FilesBackend::new(tempdir.path())).await;
}

#[cfg(feature = "sqlite-vec")]
#[tokio::test]
async fn sqlite_vec_backend_surfaces_session_distance() {
    let store = SqliteVecVectorStore::in_memory().expect("sqlite-vec store should open");
    let backend = VectorMemoryBackend::with_embedder(
        store,
        VectorMemoryConfig {
            collection: "session-distance".to_string(),
            dimensions: TEST_DIMENSIONS,
            ..VectorMemoryConfig::new("session-distance")
        },
        Arc::new(TestEmbedder),
    )
    .expect("backend should construct");
    assert_session_distance(&backend).await;
}

#[tokio::test]
async fn files_backend_project_union_prevents_cross_project_leaks() {
    let tempdir = TempDir::new("files-project-union");
    assert_project_union_recall(&FilesBackend::new(tempdir.path())).await;
}

#[cfg(feature = "sqlite-vec")]
#[tokio::test]
async fn sqlite_vec_backend_project_union_prevents_cross_project_leaks() {
    let store = SqliteVecVectorStore::in_memory().expect("sqlite-vec store should open");
    let backend = VectorMemoryBackend::with_embedder(
        store,
        VectorMemoryConfig {
            collection: "project-union".to_string(),
            dimensions: TEST_DIMENSIONS,
            ..VectorMemoryConfig::new("project-union")
        },
        Arc::new(TestEmbedder),
    )
    .expect("backend should construct");
    assert_project_union_recall(&backend).await;
}

#[tokio::test]
async fn files_backend_applies_tag_filters_before_limit() {
    let tempdir = TempDir::new("files-tag-filters");
    assert_tagged_recall(&FilesBackend::new(tempdir.path())).await;
}

#[cfg(feature = "sqlite-vec")]
#[tokio::test]
async fn sqlite_backend_applies_tag_filters_before_limit() {
    let store = SqliteVecVectorStore::in_memory().expect("sqlite-vec store should open");
    let backend = VectorMemoryBackend::with_embedder(
        store,
        VectorMemoryConfig {
            dimensions: TEST_DIMENSIONS,
            ..VectorMemoryConfig::new("tag-filters")
        },
        Arc::new(TestEmbedder),
    )
    .expect("backend should construct");
    assert_tagged_recall(&backend).await;
}

async fn assert_tagged_recall(backend: &impl MemoryBackend) {
    for (node, project, owner, tags) in [
        (
            "node:wrong-color",
            "demo",
            "editor",
            &["archived", "blue", "checked"][..],
        ),
        (
            "node:missing-all",
            "demo",
            "editor",
            &["green", "checked"][..],
        ),
        (
            "node:prefix",
            "demo",
            "editor",
            &["archived", "greenish", "checked"][..],
        ),
        (
            "node:case",
            "demo",
            "editor",
            &["archived", "Green", "checked"][..],
        ),
        (
            "node:other-project",
            "other",
            "editor",
            &["archived", "green", "checked"][..],
        ),
        (
            "node:other-owner",
            "demo",
            "other",
            &["archived", "green", "checked"][..],
        ),
        (
            "node:expected",
            "demo",
            "editor",
            &["archived", "violet", "checked"][..],
        ),
    ] {
        let mut memory = StoreMemory::atom(format!("tag fixture ordering {node}"));
        memory.node_id = Some(node.to_owned());
        memory.project = Some(project.to_owned());
        memory.user_id = Some(owner.to_owned());
        memory.tags = tags.iter().map(|tag| (*tag).to_owned()).collect();
        backend.store(memory).await.expect("store tag fixture");
    }

    for text in ["", "tag fixture ordering"] {
        let mut query = MemoryQuery::new(text)
            .with_project("demo")
            .with_limit(1)
            .with_tags(
                vec!["archived".into(), "checked".into()],
                vec!["green".into(), "violet".into()],
            );
        query.user_id = Some("editor".to_owned());
        let hits = backend.find(query).await.expect("tagged recall succeeds");
        assert_eq!(hit_nodes(&hits), ["node:expected"], "query {text:?}");
    }
}

async fn assert_project_union_recall<B: MemoryBackend>(backend: &B) {
    for (node, project) in [
        ("node:project-a", Some("A")),
        ("node:project-shared", Some("shared")),
        ("node:project-b", Some("B")),
        ("node:project-untagged", None),
    ] {
        let mut memory = StoreMemory::atom(format!("partition sentinel {node}"));
        memory.node_id = Some(node.to_string());
        memory.project = project.map(str::to_string);
        backend.store(memory).await.expect("project store succeeds");
    }

    let mut query_a = MemoryQuery::new("partition sentinel").with_limit(10);
    query_a.project = Some("A".to_string());
    let hits_a = backend.find(query_a).await.expect("project A recall");
    let nodes_a = hit_nodes(&hits_a);
    assert!(
        nodes_a.contains(&"node:project-a".to_string()),
        "{nodes_a:?}"
    );
    assert!(
        nodes_a.contains(&"node:project-shared".to_string()),
        "{nodes_a:?}"
    );
    assert!(
        nodes_a.contains(&"node:project-untagged".to_string()),
        "{nodes_a:?}"
    );
    assert!(
        !nodes_a.contains(&"node:project-b".to_string()),
        "cross-project leak into A recall: {nodes_a:?}"
    );

    let mut query_b = MemoryQuery::new("partition sentinel").with_limit(10);
    query_b.project = Some("B".to_string());
    let hits_b = backend.find(query_b).await.expect("project B recall");
    let nodes_b = hit_nodes(&hits_b);
    assert!(
        nodes_b.contains(&"node:project-b".to_string()),
        "{nodes_b:?}"
    );
    assert!(
        !nodes_b.contains(&"node:project-a".to_string()),
        "cross-project leak into B recall: {nodes_b:?}"
    );

    let default_hits = backend
        .find(MemoryQuery::new("partition sentinel").with_limit(10))
        .await
        .expect("default project recall");
    let default_nodes = hit_nodes(&default_hits);
    assert!(
        default_nodes.contains(&"node:project-shared".to_string()),
        "{default_nodes:?}"
    );
    assert!(
        default_nodes.contains(&"node:project-untagged".to_string()),
        "{default_nodes:?}"
    );
    assert!(
        !default_nodes.contains(&"node:project-a".to_string())
            && !default_nodes.contains(&"node:project-b".to_string()),
        "unset project fell back to whole-collection recall: {default_nodes:?}"
    );

    let projects = backend.projects().await.expect("project discovery");
    assert!(projects.contains(&"A".to_string()), "{projects:?}");
    assert!(projects.contains(&"B".to_string()), "{projects:?}");
    assert!(projects.contains(&"shared".to_string()), "{projects:?}");
}

fn hit_nodes(hits: &[SearchHit]) -> Vec<String> {
    hits.iter().map(|hit| hit.record.node_id.clone()).collect()
}

async fn assert_provenance_round_trip<B: MemoryBackend>(backend: &B) {
    let stored = backend
        .store(StoreMemory {
            content: "provenance round trip memory".to_string(),
            tags: vec!["provenance".to_string()],
            metadata: BTreeMap::new(),
            tier: MemoryTier::L1Atom,
            node_id: Some("node:provenance".to_string()),
            created_at: None,
            scope: Some(MemoryScope::Agent),
            agent_id: None,
            session_id: None,
            task_id: None,
            user_id: Some("user:operator".to_string()),
            project: None,
            source: Some("docs/provenance.md".to_string()),
            author_id: Some("agent:writer".to_string()),
            confidence: Some(0.82),
            record_kind: None,
            evidence_ref: None,
            supersedes_id: None,
            relations: Vec::new(),
        })
        .await
        .expect("store should succeed");
    assert_eq!(stored.source.as_deref(), Some("docs/provenance.md"));
    assert_eq!(stored.author_id.as_deref(), Some("agent:writer"));
    assert_eq!(stored.user_id.as_deref(), Some("user:operator"));
    assert_eq!(stored.scope, Some(MemoryScope::Agent));
    assert_eq!(stored.confidence, Some(0.82));

    let hit = backend
        .find(MemoryQuery::new("provenance").with_limit(3))
        .await
        .expect("find should succeed")
        .into_iter()
        .find(|hit| hit.record.node_id == "node:provenance")
        .expect("provenance record should be found");
    assert_eq!(hit.record.source.as_deref(), Some("docs/provenance.md"));
    assert_eq!(hit.record.author_id.as_deref(), Some("agent:writer"));
    assert_eq!(hit.record.user_id.as_deref(), Some("user:operator"));
    assert_eq!(hit.record.scope, Some(MemoryScope::Agent));
    assert_eq!(hit.record.confidence, Some(0.82));

    let drill_down = backend
        .get_node("node:provenance")
        .await
        .expect("get_node should succeed")
        .expect("node should exist");
    assert_eq!(drill_down.source.as_deref(), Some("docs/provenance.md"));
    assert_eq!(drill_down.author_id.as_deref(), Some("agent:writer"));
    assert_eq!(drill_down.user_id.as_deref(), Some("user:operator"));
    assert_eq!(drill_down.scope, Some(MemoryScope::Agent));
    assert_eq!(drill_down.confidence, Some(0.82));
}

async fn assert_mark_used_and_retract<B: MemoryBackend>(backend: &B) {
    backend
        .store(StoreMemory {
            content: "critical architecture decision".to_string(),
            node_id: Some("node:decision".to_string()),
            author_id: Some("agent:author".to_string()),
            ..StoreMemory::atom("")
        })
        .await
        .expect("store should succeed");

    let used = backend
        .mark_used("node:decision")
        .await
        .expect("mark_used should succeed")
        .expect("record should exist");
    assert_eq!(used.useful_count, 1);

    let report = backend
        .retract("node:decision")
        .await
        .expect("retract should succeed")
        .expect("record should exist");
    assert_eq!(report.retracted.state, MemoryState::Retracted);
    assert_eq!(report.supersede.source.as_deref(), Some("artesian.retract"));
    assert!(
        report
            .supersede
            .relations
            .iter()
            .any(|relation| relation.predicate == "superseded_by")
    );

    let default_hits = backend
        .find(MemoryQuery::new("critical architecture").with_limit(10))
        .await
        .expect("default find should succeed");
    assert!(
        !default_hits
            .iter()
            .any(|hit| hit.record.node_id == "node:decision"),
        "retracted records must be excluded from default recall: {default_hits:?}"
    );

    let mut query = MemoryQuery::new("critical architecture").with_limit(10);
    query.include_archived = true;
    let include_retracted = backend
        .find(query)
        .await
        .expect("include archived/retracted should succeed");
    assert!(
        include_retracted
            .iter()
            .any(|hit| hit.record.state == MemoryState::Retracted),
        "include_archived should surface retracted records: {include_retracted:?}"
    );
}

async fn assert_session_distance<B: MemoryBackend>(backend: &B) {
    for (node, session, days_ago) in [
        ("node:older", "session-a", 3),
        ("node:middle", "session-b", 2),
        ("node:current", "session-c", 1),
    ] {
        backend
            .store(StoreMemory {
                content: "session distance sentinel".to_string(),
                node_id: Some(node.to_string()),
                created_at: Some(chrono::Utc::now() - chrono::Duration::days(days_ago)),
                session_id: Some(session.to_string()),
                ..StoreMemory::atom("")
            })
            .await
            .expect("store should succeed");
    }

    let hits = backend
        .find(MemoryQuery::new("session distance sentinel").with_limit(10))
        .await
        .expect("find should succeed");
    let older = hits
        .iter()
        .find(|hit| hit.record.node_id == "node:older")
        .expect("older session hit should be present");
    assert_eq!(older.telemetry.session_distance, Some(2));
    let current = hits
        .iter()
        .find(|hit| hit.record.node_id == "node:current")
        .expect("current session hit should be present");
    assert_eq!(current.telemetry.session_distance, Some(0));
}

#[tokio::test]
async fn default_graph_methods_are_empty_for_non_indexing_backends() {
    let backend = MockMemoryBackend::default();

    assert!(
        backend
            .neighbors("node:any", 1)
            .await
            .expect("neighbors should succeed")
            .is_empty()
    );
    assert!(
        backend
            .by_entity("AnyEntity")
            .await
            .expect("by_entity should succeed")
            .is_empty()
    );
}

#[cfg(feature = "sqlite-vec")]
#[tokio::test]
async fn vector_collections_isolate_two_projects_on_one_store() {
    let store = SqliteVecVectorStore::in_memory().expect("sqlite-vec store should open");
    let project_a = VectorMemoryBackend::with_embedder(
        store.clone(),
        VectorMemoryConfig {
            collection: "project-a".to_string(),
            dimensions: TEST_DIMENSIONS,
            ..VectorMemoryConfig::new("project-a")
        },
        Arc::new(TestEmbedder),
    )
    .expect("project A backend should construct");
    let project_b = VectorMemoryBackend::with_embedder(
        store,
        VectorMemoryConfig {
            collection: "project-b".to_string(),
            dimensions: TEST_DIMENSIONS,
            ..VectorMemoryConfig::new("project-b")
        },
        Arc::new(TestEmbedder),
    )
    .expect("project B backend should construct");

    project_a
        .store(StoreMemory {
            content: "shared query term belongs to project alpha".to_string(),
            tags: Vec::new(),
            metadata: BTreeMap::new(),
            tier: MemoryTier::L1Atom,
            node_id: Some("node:project-a".to_string()),
            created_at: None,
            scope: Some(MemoryScope::Shared),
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
            content: "shared query term belongs to project beta".to_string(),
            tags: Vec::new(),
            metadata: BTreeMap::new(),
            tier: MemoryTier::L1Atom,
            node_id: Some("node:project-b".to_string()),
            created_at: None,
            scope: Some(MemoryScope::Shared),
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
        .find(MemoryQuery::new("shared query term").with_limit(10))
        .await
        .expect("project A find should succeed");
    let hits_b = project_b
        .find(MemoryQuery::new("shared query term").with_limit(10))
        .await
        .expect("project B find should succeed");

    assert_eq!(hits_a.len(), 1);
    assert_eq!(hits_a[0].record.node_id, "node:project-a");
    assert_eq!(hits_b.len(), 1);
    assert_eq!(hits_b[0].record.node_id, "node:project-b");
}

async fn assert_backend_contract<B: MemoryBackend>(backend: &B) {
    let stored = backend
        .store(StoreMemory {
            content: "Artesian stores durable context".to_string(),
            tags: vec!["contract".to_string()],
            metadata: BTreeMap::new(),
            tier: MemoryTier::L1Atom,
            node_id: Some("node:test".to_string()),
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
            content: "hybrid retrieval".to_string(),
            tags: Vec::new(),
            metadata: BTreeMap::new(),
            tier: MemoryTier::L1Atom,
            node_id: Some("node:rrf".to_string()),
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

    let found = backend
        .find(MemoryQuery::new("durable").with_limit(5))
        .await
        .expect("find should succeed");
    let drill_down = backend
        .get_node("node:test")
        .await
        .expect("get_node should succeed");
    let hits = backend
        .hybrid_rrf(
            MemoryQuery::new("hybrid").with_limit(5),
            MemoryQuery::new("retrieval").with_limit(5),
            RrfOptions {
                limit: 5,
                ..RrfOptions::default()
            },
        )
        .await
        .expect("hybrid search should succeed");

    assert!(
        found.iter().any(|hit| hit.record.node_id == "node:test"),
        "find should return the durable memory, got {found:?}"
    );
    assert_eq!(drill_down, Some(stored));
    assert!(
        hits.iter().any(|hit| hit.record.node_id == "node:rrf"),
        "hybrid RRF should return the retrieval memory, got {hits:?}"
    );

    backend
        .store(StoreMemory {
            content: "tenant isolated context".to_string(),
            tags: Vec::new(),
            metadata: BTreeMap::new(),
            tier: MemoryTier::L1Atom,
            node_id: Some("node:tenant-a".to_string()),
            created_at: None,
            scope: Some(MemoryScope::Task),
            agent_id: None,
            session_id: None,
            task_id: Some("task-a".to_string()),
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
        .expect("tenant store should succeed");
    backend
        .store(StoreMemory {
            content: "tenant isolated context".to_string(),
            tags: Vec::new(),
            metadata: BTreeMap::new(),
            tier: MemoryTier::L1Atom,
            node_id: Some("node:tenant-b".to_string()),
            created_at: None,
            scope: Some(MemoryScope::Task),
            agent_id: None,
            session_id: None,
            task_id: Some("task-b".to_string()),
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
        .expect("tenant store should succeed");
    let mut tenant_query = MemoryQuery::new("isolated").with_limit(10);
    tenant_query.scope = Some(MemoryScope::Task);
    tenant_query.task_id = Some("task-a".to_string());
    let tenant_hits = backend
        .find(tenant_query)
        .await
        .expect("tenant find should succeed");
    assert_eq!(tenant_hits.len(), 1);
    assert_eq!(tenant_hits[0].record.node_id, "node:tenant-a");
}

#[cfg(feature = "sqlite-vec")]
const TEST_DIMENSIONS: usize = 8;

#[cfg(feature = "sqlite-vec")]
struct TestEmbedder;

#[cfg(feature = "sqlite-vec")]
impl TextEmbedder for TestEmbedder {
    fn embed_query(&self, text: &str) -> MemoryResult<Vec<f32>> {
        Ok(test_embedding(text))
    }

    fn embed_passage(&self, text: &str) -> MemoryResult<Vec<f32>> {
        Ok(test_embedding(text))
    }
}

#[cfg(feature = "sqlite-vec")]
fn test_embedding(text: &str) -> Vec<f32> {
    let mut vector = vec![0.0; TEST_DIMENSIONS];
    for token in text.split_whitespace() {
        let index = token.bytes().fold(0usize, |hash, byte| {
            hash.wrapping_mul(31).wrapping_add(byte as usize)
        }) % TEST_DIMENSIONS;
        vector[index] += 1.0;
    }
    let magnitude = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
    if magnitude > 0.0 {
        for value in &mut vector {
            *value /= magnitude;
        }
    }
    vector
}

#[cfg(feature = "sqlite-vec")]
#[tokio::test]
async fn large_content_is_chunked_so_recall_stays_bounded() {
    let store = SqliteVecVectorStore::in_memory().expect("sqlite-vec store should open");
    let backend = VectorMemoryBackend::with_embedder(
        store,
        VectorMemoryConfig {
            collection: "chunking".to_string(),
            dimensions: TEST_DIMENSIONS,
            ..VectorMemoryConfig::new("chunking")
        },
        Arc::new(TestEmbedder),
    )
    .expect("backend should construct");

    // A large document with a unique marker buried in the middle.
    let marker = "plum-pudding-seven";
    let big = format!(
        "{}\n\nthe decisive answer is {marker}\n\n{}",
        "alpha beta gamma. ".repeat(2_000),
        "delta epsilon zeta. ".repeat(2_000),
    );
    assert!(
        big.chars().count() > 50_000,
        "test needs a genuinely large record"
    );
    let first_chunk = backend
        .store(StoreMemory {
            content: big,
            tags: vec!["big".to_string()],
            metadata: Default::default(),
            tier: MemoryTier::L1Atom,
            node_id: None,
            created_at: None,
            scope: Some(MemoryScope::Task),
            agent_id: None,
            session_id: None,
            task_id: Some("chunking-task".to_string()),
            user_id: Some("chunking-user".to_string()),
            project: Some("chunking-project".to_string()),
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

    let mut query = MemoryQuery::new("decisive plum-pudding-seven")
        .with_limit(5)
        .with_project("chunking-project");
    query.scope = Some(MemoryScope::Task);
    query.task_id = Some("chunking-task".to_string());
    query.user_id = Some("chunking-user".to_string());
    query.tags.push("big".to_string());
    let hits = backend
        .find(query.clone())
        .await
        .expect("find should succeed");

    assert!(!hits.is_empty(), "a chunk should be retrieved");
    // Bounded: small-to-big expansion stays within the (adaptive) budget ceiling,
    // never anywhere near the whole-document size.
    let ceiling = VectorMemoryConfig::new("chunking").parent_context_max_chars;
    for hit in &hits {
        assert!(
            hit.record.content.chars().count() <= ceiling,
            "recall must be bounded by parent_context_max_chars ({ceiling}), got {} chars",
            hit.record.content.chars().count()
        );
    }
    // Relevant: the buried marker survives in the retrieved window (not lost to truncation).
    let marker_hit = hits
        .iter()
        .find(|hit| hit.record.content.contains(marker))
        .expect("the relevant passage must be retrieved");
    // Coherent (small-to-big): the matched chunk was expanded with its surrounding
    // parent-section context, so the window is larger than a single ~1600-char chunk.
    assert!(
        marker_hit.record.content.chars().count() > 1_600,
        "small-to-big should expand the matched chunk with neighbouring context, got {} chars",
        marker_hit.record.content.chars().count()
    );
    // Single source: same-parent chunk hits collapse into one expanded hit whose
    // node_id is the parent (drill-down target for the full document).
    let parent = &marker_hit.record.node_id;
    assert_eq!(hits.len(), 1, "same-parent hits must dedup");
    assert_eq!(parent, &first_chunk.metadata["parent_node"]);
    assert_ne!(parent, &first_chunk.node_id);

    let mut decoy = StoreMemory::atom(&query.text);
    decoy.tags.clone_from(&query.tags);
    decoy.scope = query.scope;
    decoy.project.clone_from(&query.project);
    decoy.user_id.clone_from(&query.user_id);
    decoy.task_id.clone_from(&query.task_id);
    let decoy = backend.store(decoy).await.expect("store a stronger match");
    let strongest = backend
        .find(query.clone().with_limit(1))
        .await
        .expect("unfiltered top hit");
    assert_eq!(strongest[0].record.node_id, decoy.node_id);

    let mut lookup = query.with_limit(1);
    lookup.node_id = Some(parent.clone());
    let ranked = backend.find(lookup.clone()).await.expect("ranked lookup");
    assert_eq!(ranked.len(), 1);
    assert_eq!(&ranked[0].record.node_id, parent);
    assert!(ranked[0].record.content.contains(marker));

    lookup.text.clear();
    let found = backend
        .find(lookup.clone())
        .await
        .expect("lookup by the returned parent ID should succeed");
    assert_eq!(found.len(), 1);
    assert_eq!(&found[0].record.node_id, parent);
    assert!(found[0].record.content.chars().count() > 1_600);
    assert!(found[0].record.content.chars().count() <= ceiling);

    let mut child_lookup = lookup.clone();
    child_lookup.node_id = Some(first_chunk.node_id.clone());
    let found = backend
        .find(child_lookup)
        .await
        .expect("lookup by a stored chunk ID should succeed");
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].record.id, first_chunk.id);
    assert_eq!(&found[0].record.node_id, parent);

    for (field, wrong_value) in [
        ("project", "unrelated-project"),
        ("scope", "session"),
        ("user", "unrelated-user"),
        ("task", "unrelated-task"),
        ("tag", "unrelated-tag"),
    ] {
        let mut outside = lookup.clone();
        match field {
            "project" => outside.project = Some(wrong_value.to_string()),
            "scope" => outside.scope = Some(MemoryScope::Session),
            "user" => outside.user_id = Some(wrong_value.to_string()),
            "task" => outside.task_id = Some(wrong_value.to_string()),
            "tag" => outside.tags = vec![wrong_value.to_string()],
            _ => unreachable!(),
        }
        assert!(
            backend
                .find(outside)
                .await
                .expect("scoped lookup")
                .is_empty(),
            "{field} must constrain parent lookup"
        );
    }

    // Drill-down: get_node on the parent reconstructs the full source document.
    let full = backend
        .get_node(parent)
        .await
        .expect("get_node should succeed")
        .expect("parent node should reconstruct from chunks");
    assert!(
        full.content.chars().count() > 50_000,
        "drill-down must return the complete source, got {} chars",
        full.content.chars().count()
    );
    assert!(
        full.content.contains(marker),
        "reconstructed document must contain the buried marker"
    );

    let archived = backend
        .store(StoreMemory::atom(
            "# Previous\narchived-sibling-sentinel\n\n# Current\nactive-anchor-sentinel",
        ))
        .await
        .expect("store the lifecycle fixture");
    let mut point = backend
        .vector_store()
        .get("chunking", archived.id.as_str())
        .await
        .expect("get the first chunk")
        .expect("the stored chunk exists");
    point.vector = test_embedding(&archived.content);
    point.payload["state"] = serde_json::json!("archived");
    backend
        .vector_store()
        .upsert("chunking", vec![point])
        .await
        .expect("archive the sibling");

    let mut lookup = MemoryQuery::new("active-anchor-sentinel").with_limit(1);
    lookup.node_id = Some(archived.metadata["parent_node"].clone());
    let active = backend.find(lookup.clone()).await.expect("active recall");
    assert_eq!(active.len(), 1);
    assert!(active[0].record.content.contains("active-anchor-sentinel"));
    assert!(
        !active[0]
            .record
            .content
            .contains("archived-sibling-sentinel")
    );

    lookup.include_archived = true;
    let all = backend
        .find(lookup)
        .await
        .expect("recall including archived");
    assert_eq!(all.len(), 1);
    assert!(all[0].record.content.contains("archived-sibling-sentinel"));
}

/// Small-to-big must be a no-op for single-chunk records: every stored document is
/// small enough to be one chunk, so retrieval returns the records verbatim (same
/// node_id, same content, no expansion). This guards the invariant that the
/// scaling benchmark — built from small single-chunk documents — is unchanged by
/// small-to-big / adaptive budgeting.
#[cfg(feature = "sqlite-vec")]
#[tokio::test]
async fn single_chunk_records_are_unaffected_by_small_to_big() {
    let store = SqliteVecVectorStore::in_memory().expect("sqlite-vec store should open");
    let backend = VectorMemoryBackend::with_embedder(
        store,
        VectorMemoryConfig {
            collection: "small".to_string(),
            dimensions: TEST_DIMENSIONS,
            ..VectorMemoryConfig::new("small")
        },
        Arc::new(TestEmbedder),
    )
    .expect("backend should construct");

    let docs = [
        ("node:a", "alpha caching ttl is ninety seconds"),
        (
            "node:b#chunk-1",
            "beta auth tokens expire in fifteen minutes",
        ),
        ("node:c", "gamma payment retries are idempotent by key"),
    ];
    for (node, body) in docs {
        backend
            .store(StoreMemory {
                content: body.to_string(),
                tags: vec![],
                metadata: Default::default(),
                tier: MemoryTier::L1Atom,
                node_id: Some(node.to_string()),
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
    }

    let hits = backend
        .find(MemoryQuery::new("auth tokens expire").with_limit(5))
        .await
        .expect("find should succeed");

    assert!(!hits.is_empty(), "a record should be retrieved");
    for hit in &hits {
        // No chunking happened, so no expansion markers and the content is verbatim.
        assert!(
            !hit.record.metadata.contains_key("parent_node"),
            "single-chunk records must not carry chunk metadata"
        );
        assert!(
            !hit.record.metadata.contains_key("expanded_from_chunk"),
            "single-chunk records must not be expanded"
        );
        let original = docs
            .iter()
            .find(|(node, _)| *node == hit.record.node_id)
            .map(|(_, body)| *body)
            .expect("hit must map to a stored doc");
        assert_eq!(
            hit.record.content, original,
            "single-chunk content must be returned verbatim"
        );
    }

    let mut lookup = MemoryQuery::new("").with_limit(1);
    lookup.node_id = Some(docs[1].0.to_string());
    let found = backend.find(lookup.clone()).await.expect("exact lookup");
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].record.node_id, docs[1].0);
    assert_eq!(found[0].record.content, docs[1].1);

    lookup.node_id = Some("node:b".to_string());
    assert!(backend.find(lookup).await.expect("unknown node").is_empty());
}

/// Small-to-big must find a parent's sibling chunks regardless of where they sit in the
/// collection. Storing many unrelated docs first pushes the multi-chunk document's chunks
/// to high row positions; a scan that only looked at the first rows would miss them and
/// silently skip expansion. The indexed sibling lookup must still return the full window.
#[cfg(feature = "sqlite-vec")]
#[tokio::test]
async fn small_to_big_finds_siblings_beyond_the_scan_window() {
    let store = SqliteVecVectorStore::in_memory().expect("sqlite-vec store should open");
    let backend = VectorMemoryBackend::with_embedder(
        store,
        VectorMemoryConfig {
            collection: "scale".to_string(),
            dimensions: TEST_DIMENSIONS,
            ..VectorMemoryConfig::new("scale")
        },
        Arc::new(TestEmbedder),
    )
    .expect("backend should construct");

    for i in 0..60 {
        backend
            .store(StoreMemory {
                node_id: Some(format!("node:filler-{i}")),
                ..StoreMemory::atom(format!("unrelated filler note number {i} about widgets"))
            })
            .await
            .expect("store filler");
    }

    let marker = "kumquat-marker-nine";
    let big = format!(
        "{}\n\nthe key fact is {marker}\n\n{}",
        "alpha beta gamma. ".repeat(2_000),
        "delta epsilon zeta. ".repeat(2_000),
    );
    backend
        .store(StoreMemory {
            node_id: Some("node:late".to_string()),
            ..StoreMemory::atom(big)
        })
        .await
        .expect("store the late multi-chunk doc");

    let hits = backend
        .find(MemoryQuery::new("the key fact kumquat-marker-nine").with_limit(5))
        .await
        .expect("find should succeed");

    let marker_hit = hits
        .iter()
        .find(|hit| hit.record.content.contains(marker))
        .expect("the late document's marker must be retrieved");
    assert_eq!(marker_hit.record.node_id, "node:late");
    // Siblings were located despite the parent being stored after 60 other documents:
    // the window expanded past a single ~1600-char chunk.
    assert!(
        marker_hit.record.content.chars().count() > 1_600,
        "siblings must be found regardless of table position; got {} chars",
        marker_hit.record.content.chars().count()
    );
}

#[tokio::test]
async fn protected_file_scope_reads_only_the_requested_leaf_and_its_general_namespace() {
    let dir = artesian_test_support::TempDir::new("protected-file-scope");
    let backend = FilesBackend::new(dir.path());
    for project in [
        "personal/alice/work/acme/projA",
        "personal/alice/work/acme",
        "personal/alice/work/acme/projB",
        "personal/alice/work/other/general",
        "personal/bob/work/acme/general",
        "personal/alice",
        "shared",
    ] {
        let mut memory = StoreMemory::atom(format!("fixture {project}"));
        memory.project = Some(project.into());
        backend.store(memory).await.unwrap();
    }
    let mut invalid = StoreMemory::atom("fixture");
    invalid.project = Some("personal/alice/work/acme".into());
    invalid.user_id = Some("bob".into());
    assert!(backend.store(invalid).await.is_err());
    let mut evidence = StoreMemory::atom("fixture external evidence");
    evidence.project = Some("personal/alice/work/acme".into());
    evidence
        .metadata
        .insert("entity_kind".into(), "evidence_chunk".into());
    backend.store(evidence).await.unwrap();
    let hits = backend
        .find(MemoryQuery::new("fixture").with_project("personal/alice/work/acme/projA"))
        .await
        .unwrap();
    let mut paths: Vec<_> = hits
        .iter()
        .map(|hit| hit.record.project.as_deref().unwrap())
        .collect();
    paths.sort_unstable();
    assert_eq!(
        paths,
        [
            "personal/alice/work/acme/general",
            "personal/alice/work/acme/projA"
        ]
    );
}

#[tokio::test]
async fn retract_invalidates_transitive_claims_in_the_same_namespace() {
    let dir = artesian_test_support::TempDir::new("claim-correction");
    let backend = FilesBackend::new(dir.path());
    let mut source = StoreMemory::atom("policy north");
    source.node_id = Some("source".into());
    source.project = Some("personal/alice/work/acme".into());
    let source = backend.store(source).await.unwrap();
    let mut parent_id = source.id.to_string();
    for (node, project) in [
        ("direct", "personal/alice/work/acme/project"),
        ("transitive", "personal/alice/work/acme/project"),
        ("other", "personal/alice/work/contoso/project"),
    ] {
        let mut claim = StoreMemory::atom("derived fixture");
        claim.node_id = Some(node.into());
        claim.project = Some(project.into());
        claim.relations.push(aquifer::Relation::new(
            node,
            "derived_from",
            &parent_id,
            node,
        ));
        parent_id = backend.store(claim).await.unwrap().id.to_string();
    }
    backend.retract(source.id.as_str()).await.unwrap().unwrap();
    let hits = backend
        .find(MemoryQuery::new("fixture").with_project("personal/alice/work/acme/project"))
        .await
        .unwrap();
    assert!(hits.is_empty());
    let other = backend
        .find(MemoryQuery::new("fixture").with_project("personal/alice/work/contoso/project"))
        .await
        .unwrap();
    assert_eq!(other.len(), 1);
    let retained = backend.get_node("direct").await.unwrap().unwrap();
    assert_eq!(
        retained
            .metadata
            .get("needs_revalidation")
            .map(String::as_str),
        Some("true")
    );
}
