// SPDX-License-Identifier: Apache-2.0

use std::{
    fs,
    process::{Command, Stdio},
    sync::Arc,
    time::{Duration, Instant},
};

use aquifer::{FilesBackend, MemoryBackend, MemoryQuery};
#[cfg(any(feature = "sqlite-vec", feature = "qdrant"))]
use aquifer::{MemoryResult, TextEmbedder, VectorMemoryBackend, VectorMemoryConfig};
use artesian_core::{AgentBinding, AgentCatalog, AgentCatalogEntry, AgentModel, Mode, Role};
use artesian_mcp::{
    AnchorSetRequest, AnswerRequest, BindRequest, CommitRequest, DelegateRequest, FindRequest,
    LearnRequest, LoopRequest, MemoryServer, QualifyRequest, RelationRequest,
    SessionCheckpointRequest, SessionResumeByTaskRequest, SessionResumeRequest, SkillProcedureStep,
    SkillReplayRequest, SkillsRequest, StoreRequest, TeamCreateRequest, TeamMessageKindRequest,
    TeamMessageRequest, TeamRunRequest, TeamRunTaskRequest, TeamSpawnRequest, TeamStatusRequest,
    TeamTaskAddRequest, TeamTaskAwaitRequest, TeamTaskClaimRequest, TeamTaskCompleteRequest,
    ToolsFindRequest,
};
use artesian_test_support::TempDir;
use flume::{AgentRoutingProfile, ROUTING_TRACE_TAG, RoutingConfig};
use rmcp::handler::server::wrapper::Parameters;
use tokio_util::sync::CancellationToken;

type TestProgressCallback = Arc<dyn Fn(f64, Option<f64>, Option<String>) + Send + Sync>;

#[tokio::test]
async fn explicit_memory_revision_keeps_latest_recall_and_separate_history() {
    use serde_json::json;
    let dir = TempDir::new("memory-mcp-explicit-revision");
    let server = MemoryServer::new(dir.path());
    let original = json!({
        "node_id": "fixture",
        "project": "revision-test",
        "user_id": "editor",
        "content": "Original synthetic safety checklist",
    });
    let stored = server
        .memory_store(Parameters(
            serde_json::from_value(original.clone()).unwrap(),
        ))
        .await
        .unwrap()
        .0;
    let mut implicit = original.clone();
    implicit["content"] = json!("An unapproved replacement");
    assert!(
        server
            .memory_store(Parameters(serde_json::from_value(implicit).unwrap()))
            .await
            .is_err()
    );

    let action = json!({
        "node_id": "fixture",
        "project": "revision-test",
        "user_id": "editor",
        "expected_generation_id": stored.id,
        "request_id": "checklist-v2",
        "content": "Verified synthetic safety checklist",
    });
    let updated = server
        .memory_revise(Parameters(serde_json::from_value(action.clone()).unwrap()))
        .await
        .unwrap()
        .0;
    let replay = server
        .memory_revise(Parameters(serde_json::from_value(action).unwrap()))
        .await
        .unwrap()
        .0;
    assert_eq!(updated.generation_id, replay.generation_id);

    let recall = server
        .memory_find(Parameters(
            serde_json::from_value(json!({
                "node_id": "fixture", "project": "revision-test", "user_id": "editor", "query": "",
            }))
            .unwrap(),
        ))
        .await
        .unwrap()
        .0;
    assert_eq!(recall.hits.len(), 1);
    assert_eq!(recall.hits[0].id, updated.generation_id);
    let history = server
        .memory_history(Parameters(
            serde_json::from_value(json!({
                "node_id": "fixture", "project": "revision-test", "user_id": "editor",
            }))
            .unwrap(),
        ))
        .await
        .unwrap()
        .0;
    assert_eq!(history.versions.len(), 2);
    assert_eq!(
        history.versions[0]["body"]["content"],
        "Verified synthetic safety checklist"
    );
    assert_eq!(history.versions[1]["body"]["content"], original["content"]);
}

#[tokio::test]
async fn files_context_requires_goal_evidence_for_invariants() {
    let dir = TempDir::new("files-goal-evidence");
    check_context_goal_evidence(MemoryServer::new(dir.path())).await;
}

#[cfg(feature = "sqlite-vec")]
#[tokio::test]
async fn sqlite_context_requires_goal_evidence_for_invariants() {
    use aquifer::SqliteVecVectorStore;
    let store = SqliteVecVectorStore::in_memory().unwrap();
    let mut config = VectorMemoryConfig::new("goal_fixture").with_track_access(false);
    config.dimensions = TEST_DIMENSIONS;
    let backend = VectorMemoryBackend::with_embedder(store, config, Arc::new(TestEmbedder))
        .expect("construct disposable SQLite backend");
    check_context_goal_evidence(MemoryServer::with_backend(Arc::new(backend))).await;
}

#[cfg(feature = "qdrant")]
#[tokio::test]
#[ignore = "requires QDRANT_URL pointing to a disposable server"]
async fn live_qdrant_context_requires_goal_evidence_for_invariants() {
    use aquifer::{QdrantVectorStore, QdrantVectorStoreConfig};

    let mut store_config = QdrantVectorStoreConfig::new(
        std::env::var("QDRANT_URL").expect("QDRANT_URL must point to a disposable server"),
    );
    store_config.rest_url = std::env::var("QDRANT_REST_URL").ok();
    store_config.api_key = std::env::var("QDRANT_API_KEY").ok();
    let store = QdrantVectorStore::connect(store_config).unwrap();
    let collection = format!(
        "issue56-{}",
        chrono::Utc::now().timestamp_nanos_opt().unwrap()
    );
    let mut config = VectorMemoryConfig::new(collection).with_track_access(false);
    config.dimensions = TEST_DIMENSIONS;
    let backend = VectorMemoryBackend::with_embedder(store, config, Arc::new(TestEmbedder))
        .expect("construct disposable Qdrant backend");
    check_context_goal_evidence(MemoryServer::with_backend(Arc::new(backend))).await;
}

async fn check_context_goal_evidence(server: MemoryServer) {
    use serde_json::json;

    for (node_id, content, tag, project, user_id) in [
        (
            "match",
            "Check qdrant_rest_url before restart.",
            "invariant",
            "demo",
            "editor-a",
        ),
        (
            "unrelated",
            "Fold origami in the main pipeline.",
            "invariant",
            "demo",
            "editor-a",
        ),
        (
            "database",
            "Rotate database credentials with two reviewers.",
            "invariant",
            "demo",
            "editor-a",
        ),
        (
            "generic-database",
            "Run database schema maintenance at midnight.",
            "invariant",
            "demo",
            "editor-a",
        ),
        (
            "russian",
            "Перезапуск клиента оформляют в журнале.",
            "invariant",
            "demo",
            "editor-a",
        ),
        (
            "ordinary",
            "Check qdrant_rest_url.",
            "note",
            "demo",
            "editor-a",
        ),
        (
            "other-project",
            "Check qdrant_rest_url.",
            "invariant",
            "outside",
            "editor-a",
        ),
        (
            "other-user",
            "Check qdrant_rest_url.",
            "invariant",
            "demo",
            "editor-b",
        ),
    ] {
        let request = serde_json::from_value(json!({
            "node_id": node_id, "content": content, "tags": [tag],
            "project": project, "user_id": user_id
        }))
        .unwrap();
        server.memory_store(Parameters(request)).await.unwrap();
    }
    // Substring hits that were stronger than the exact word could fill the entire old window.
    for ordinal in 0..12 {
        let request = serde_json::from_value(json!({
            "node_id": format!("checksum-{ordinal}"),
            "content": format!("Check {ordinal}: log qdrant_rest_url_checksum before duplicating qdrant_rest_url_checksum."),
            "tags": ["invariant"], "project": "demo", "user_id": "editor-a"
        }))
        .unwrap();
        server.memory_store(Parameters(request)).await.unwrap();
    }

    let query = json!({"query":"origami", "project":"demo", "user_id":"editor-a"});
    let plain = server
        .memory_context(Parameters(serde_json::from_value(query.clone()).unwrap()))
        .await
        .unwrap()
        .0;
    let ordinary_hits = serde_json::to_value(&plain.hits).unwrap();
    assert!(!plain.hits.is_empty());
    assert!(plain.invariants.is_empty());
    for (goal, expected) in [
        ("QDRANT_REST_URL, in the", &["match"][..]),
        ("configure the QDRANT_REST_URL", &["match"][..]),
        ("rotate database credentials", &["database"][..]),
        ("database database credentials", &["database"][..]),
        ("ПЕРЕЗАПУСК клиента", &["russian"][..]),
        ("repair satellite antennas in polar orbit", &[][..]),
        ("in the and", &[][..]),
        ("   ", &[][..]),
    ] {
        let mut query = query.clone();
        query["goal"] = json!(goal);
        let got = server
            .memory_context(Parameters(serde_json::from_value(query).unwrap()))
            .await
            .unwrap()
            .0;
        let nodes: Vec<_> = got
            .invariants
            .iter()
            .map(|hit| hit.node_id.as_str())
            .collect();
        assert_eq!(nodes, expected, "goal: {goal}");
        assert_eq!(serde_json::to_value(&got.hits).unwrap(), ordinary_hits);
    }
}

#[tokio::test]
async fn okf_context_keeps_goal_invariants_in_the_requested_user_scope() {
    let dir = TempDir::new("okf-goal");
    let server = MemoryServer::with_backend(Arc::new(aquifer::OkfBackend::new(dir.path())));
    for editor in ["editor-a", "editor-b"] {
        let row = serde_json::from_value(serde_json::json!({
            "content": format!("review manual for {editor}"), "user_id": editor,
            "project": "demo", "tags": ["invariant"]
        }))
        .unwrap();
        server.memory_store(Parameters(row)).await.unwrap();
    }
    let request = serde_json::from_value(serde_json::json!({
        "query": "review", "goal": "manual", "user_id": "editor-a", "project": "demo"
    }))
    .unwrap();
    let result = server.memory_context(Parameters(request)).await.unwrap().0;
    for hits in [result.hits, result.invariants] {
        assert_eq!(hits.len(), 1);
        assert!(hits[0].content.ends_with("editor-a"));
    }
}

#[tokio::test]
async fn context_tag_filters_keep_the_invariant_requirement() {
    let dir = TempDir::new("okf-context-tags");
    let server = MemoryServer::with_backend(Arc::new(aquifer::OkfBackend::new(dir.path())));
    for (node, tags) in [
        ("wanted", vec!["invariant", "current", "service:green"]),
        ("ordinary", vec!["current", "service:green"]),
        (
            "other-service",
            vec!["invariant", "current", "service:blue"],
        ),
        ("older", vec!["invariant", "previous", "service:green"]),
    ] {
        let row = serde_json::from_value(serde_json::json!({
            "content": format!("rotate credentials according to {node}"),
            "node_id": node,
            "project": "tag-demo",
            "tags": tags
        }))
        .unwrap();
        server.memory_store(Parameters(row)).await.unwrap();
    }
    let request = serde_json::from_value(serde_json::json!({
        "query": "credentials", "goal": "rotate credentials", "project": "tag-demo",
        "tags_all": ["current"], "tags_any": ["service:green", "service:violet"]
    }))
    .unwrap();
    let result = server.memory_context(Parameters(request)).await.unwrap().0;
    let mut matching: Vec<_> = result.hits.iter().map(|hit| hit.node_id.as_str()).collect();
    matching.sort_unstable();
    assert_eq!(matching, ["ordinary", "wanted"]);
    assert_eq!(result.invariants.len(), 1);
    assert_eq!(result.invariants[0].node_id, "wanted");
}

#[tokio::test]
async fn memory_tools_validate_and_round_trip_record_layers() {
    use rmcp::model::ErrorCode;
    use serde_json::{from_value, json, to_value};

    let tempdir = TempDir::new("mcp-record-layers");
    let server = MemoryServer::new(tempdir.path());
    let mut record = json!({
        "content": "fixture artifact", "node_id": "fixture-artifact",
        "record_kind": "record", "supersedes_id": "old-id"
    });
    for evidence in [None, Some(json!("  \t"))] {
        if let Some(evidence) = evidence {
            record["evidence_ref"] = evidence;
        }
        let error = server
            .memory_store(Parameters(from_value(record.clone()).unwrap()))
            .await
            .err()
            .expect("record without usable evidence must be rejected");
        assert_eq!(error.code, ErrorCode::INVALID_PARAMS);
        assert!(error.message.contains("evidence_ref"));
    }
    record["evidence_ref"] = json!("ledger#7");
    let stored = server
        .memory_store(Parameters(from_value(record).unwrap()))
        .await
        .unwrap()
        .0;
    server
        .memory_store(Parameters(
            from_value(json!({"content": "fixture legacy"})).unwrap(),
        ))
        .await
        .unwrap();
    assert!(
        from_value::<FindRequest>(json!({"query": "fixture", "record_kind": "unknown"})).is_err()
    );
    assert!(
        from_value::<StoreRequest>(json!({"content": "fixture", "record_kind": "unknown"}))
            .is_err()
    );

    let filtered = server
        .memory_find(Parameters(
            from_value(json!({"query": "fixture", "record_kind": "record"})).unwrap(),
        ))
        .await
        .unwrap()
        .0;
    assert_eq!(filtered.hits.len(), 1);
    assert_eq!(filtered.hits[0].id, stored.id);
    let hit = to_value(&filtered.hits[0]).unwrap();
    assert_eq!(hit["record_kind"], "record");
    assert_eq!(hit["evidence_ref"], "ledger#7");
    assert_eq!(hit["supersedes_id"], "old-id");

    let all = server
        .memory_find(Parameters(from_value(json!({"query": "fixture"})).unwrap()))
        .await
        .unwrap()
        .0;
    assert_eq!(all.hits.len(), 2);
    let legacy = to_value(all.hits.iter().find(|hit| hit.id != stored.id).unwrap()).unwrap();
    for key in ["record_kind", "evidence_ref", "supersedes_id"] {
        assert!(legacy.get(key).is_none());
    }
}

#[tokio::test]
async fn memory_tools_store_and_find_with_files_backend() {
    let tempdir = TempDir::new("mcp");
    let server = MemoryServer::new(tempdir.path());

    let stored = server
        .memory_store(Parameters(StoreRequest {
            collection: None,
            concept_type: None,
            title: None,
            content: "MCP memory tool round trip".to_string(),
            tags: Some(vec!["mcp".to_string()]),
            node_id: Some("node:mcp".to_string()),
            relations: None,
            source: Some("mcp-test".to_string()),
            author_id: None,
            confidence: Some(0.9),
            record_kind: None,
            evidence_ref: None,
            supersedes_id: None,
            scope: None,
            agent_id: None,
            session_id: None,
            task_id: None,
            user_id: None,
            project: None,
            infer_mode: None,
            auto_enrich: None,
            used_ids: None,

            state_key: None,
            memory_class: None,
            expires_at: None,
            event_start: None,
            event_end: None,
            event_precision: None,
            entity_refs: None,
        }))
        .await
        .expect("store should succeed")
        .0;

    let found = server
        .memory_find(Parameters(FindRequest {
            mode: None,
            record_kind: None,
            collection: None,
            tags_all: Vec::new(),
            tags_any: Vec::new(),
            query: Some("round".to_string()),
            limit: Some(5),
            node_id: Some("node:mcp".to_string()),
            node_ids: None,
            sort_by: None,
            include_archived: None,
            include_retracted: None,
            track_access: None,
            with_annotations: None,
            compact: None,
            max_chars: None,
            used_ids: None,
            expand: None,
            scope: None,
            agent_id: None,
            session_id: None,
            task_id: None,
            user_id: None,
            project: None,

            latest_only: None,
            include_history: None,
        }))
        .await
        .expect("find should succeed")
        .0;

    assert_eq!(stored.node_id, "node:mcp");
    assert_eq!(found.hits.len(), 1);
    assert_eq!(found.hits[0].node_id, "node:mcp");
    assert_eq!(found.hits[0].content, "MCP memory tool round trip");
    assert_eq!(found.hits[0].source.as_deref(), Some("mcp-test"));
    assert_eq!(found.hits[0].confidence, Some(0.9));

    let answer = server
        .memory_answer(Parameters(AnswerRequest {
            mode: None,
            collection: None,
            question: "What round trip does MCP remember?".to_string(),
            limit: Some(1),
        }))
        .await
        .expect("answer should succeed")
        .0;
    assert!(answer.extractive);
    assert_eq!(answer.sources, vec!["node:mcp"]);
    assert!(answer.answer.contains("[node:mcp]"));
    assert!(answer.answer.contains("MCP memory tool round trip"));
}

#[tokio::test]
async fn memory_find_reports_project_scope_and_projects_tool_lists_values() {
    let tempdir = TempDir::new("mcp-projects");
    let server = MemoryServer::new(tempdir.path());

    for (node, project) in [
        ("node:mcp-project-a", "A"),
        ("node:mcp-project-shared", "shared"),
        ("node:mcp-project-b", "B"),
    ] {
        server
            .memory_store(Parameters(StoreRequest {
                collection: None,
                concept_type: None,
                title: None,
                content: format!("mcp partition sentinel {node}"),
                tags: None,
                node_id: Some(node.to_string()),
                relations: None,
                source: None,
                author_id: None,
                confidence: None,
                record_kind: None,
                evidence_ref: None,
                supersedes_id: None,
                scope: None,
                agent_id: None,
                session_id: None,
                task_id: None,
                user_id: None,
                project: Some(project.to_string()),
                infer_mode: None,
                auto_enrich: None,
                used_ids: None,

                state_key: None,
                memory_class: None,
                expires_at: None,
                event_start: None,
                event_end: None,
                event_precision: None,
                entity_refs: None,
            }))
            .await
            .expect("store should succeed");
    }

    let found = server
        .memory_find(Parameters(FindRequest {
            mode: None,
            record_kind: None,
            collection: None,
            tags_all: Vec::new(),
            tags_any: Vec::new(),
            query: Some("mcp partition sentinel".to_string()),
            limit: Some(10),
            node_id: None,
            node_ids: None,
            sort_by: None,
            include_archived: None,
            include_retracted: None,
            track_access: None,
            with_annotations: None,
            compact: None,
            max_chars: None,
            used_ids: None,
            expand: None,
            scope: None,
            agent_id: None,
            session_id: None,
            task_id: None,
            user_id: None,
            project: Some("A".to_string()),

            latest_only: None,
            include_history: None,
        }))
        .await
        .expect("find should succeed")
        .0;
    let nodes = found
        .hits
        .iter()
        .map(|hit| hit.node_id.as_str())
        .collect::<Vec<_>>();

    assert!(nodes.contains(&"node:mcp-project-a"), "{nodes:?}");
    assert!(nodes.contains(&"node:mcp-project-shared"), "{nodes:?}");
    assert!(!nodes.contains(&"node:mcp-project-b"), "{nodes:?}");
    assert_eq!(found.scope_applied.project, "A");
    assert_eq!(found.scope_applied.union, vec!["A", "shared", "(untagged)"]);

    let projects = server
        .memory_projects()
        .await
        .expect("projects should succeed")
        .0
        .projects;
    assert!(projects.contains(&"A".to_string()), "{projects:?}");
    assert!(projects.contains(&"B".to_string()), "{projects:?}");
    assert!(projects.contains(&"shared".to_string()), "{projects:?}");
}

#[tokio::test]
async fn memory_find_expand_includes_relation_neighbor() {
    let tempdir = TempDir::new("mcp-expand");
    let server = MemoryServer::new(tempdir.path());

    server
        .memory_store(Parameters(StoreRequest {
            collection: None,
            concept_type: None,
            title: None,
            content: "needle relation anchor".to_string(),
            tags: None,
            node_id: Some("node:anchor".to_string()),
            relations: Some(vec![RelationRequest {
                subject: "AnchorMemory".to_string(),
                predicate: "complements".to_string(),
                object: "SharedEntity".to_string(),
                source_node_id: None,
            }]),
            source: None,
            author_id: None,
            confidence: None,
            record_kind: None,
            evidence_ref: None,
            supersedes_id: None,
            scope: None,
            agent_id: None,
            session_id: None,
            task_id: None,
            user_id: None,
            project: None,
            infer_mode: None,
            auto_enrich: None,
            used_ids: None,

            state_key: None,
            memory_class: None,
            expires_at: None,
            event_start: None,
            event_end: None,
            event_precision: None,
            entity_refs: None,
        }))
        .await
        .expect("store anchor should succeed");
    server
        .memory_store(Parameters(StoreRequest {
            collection: None,
            concept_type: None,
            title: None,
            content: "connected neighbor fact".to_string(),
            tags: None,
            node_id: Some("node:neighbor".to_string()),
            relations: Some(vec![RelationRequest {
                subject: "SharedEntity".to_string(),
                predicate: "extends".to_string(),
                object: "NeighborFact".to_string(),
                source_node_id: None,
            }]),
            source: None,
            author_id: None,
            confidence: None,
            record_kind: None,
            evidence_ref: None,
            supersedes_id: None,
            scope: None,
            agent_id: None,
            session_id: None,
            task_id: None,
            user_id: None,
            project: None,
            infer_mode: None,
            auto_enrich: None,
            used_ids: None,

            state_key: None,
            memory_class: None,
            expires_at: None,
            event_start: None,
            event_end: None,
            event_precision: None,
            entity_refs: None,
        }))
        .await
        .expect("store neighbor should succeed");

    let default_find = server
        .memory_find(Parameters(FindRequest {
            mode: None,
            record_kind: None,
            collection: None,
            tags_all: Vec::new(),
            tags_any: Vec::new(),
            query: Some("needle".to_string()),
            limit: Some(1),
            node_id: None,
            node_ids: None,
            sort_by: None,
            include_archived: None,
            include_retracted: None,
            track_access: None,
            with_annotations: None,
            compact: None,
            max_chars: None,
            used_ids: None,
            expand: None,
            scope: None,
            agent_id: None,
            session_id: None,
            task_id: None,
            user_id: None,
            project: None,

            latest_only: None,
            include_history: None,
        }))
        .await
        .expect("default find should succeed")
        .0;
    assert_eq!(default_find.hits.len(), 1);
    assert_eq!(default_find.hits[0].node_id, "node:anchor");

    let capped_find = server
        .memory_find(Parameters(FindRequest {
            mode: None,
            record_kind: None,
            collection: None,
            tags_all: Vec::new(),
            tags_any: Vec::new(),
            query: Some("needle".to_string()),
            limit: Some(1),
            node_id: None,
            node_ids: None,
            sort_by: None,
            include_archived: None,
            include_retracted: None,
            track_access: None,
            with_annotations: None,
            compact: None,
            max_chars: None,
            used_ids: None,
            expand: Some(true),
            scope: None,
            agent_id: None,
            session_id: None,
            task_id: None,
            user_id: None,
            project: None,

            latest_only: None,
            include_history: None,
        }))
        .await
        .expect("capped expanded find should succeed")
        .0;
    assert_eq!(capped_find.hits.len(), 1);
    assert_eq!(capped_find.hits[0].node_id, "node:anchor");

    let expanded_find = server
        .memory_find(Parameters(FindRequest {
            mode: None,
            record_kind: None,
            collection: None,
            tags_all: Vec::new(),
            tags_any: Vec::new(),
            query: Some("needle".to_string()),
            limit: Some(2),
            node_id: None,
            node_ids: None,
            sort_by: None,
            include_archived: None,
            include_retracted: None,
            track_access: None,
            with_annotations: None,
            compact: None,
            max_chars: None,
            used_ids: None,
            expand: Some(true),
            scope: None,
            agent_id: None,
            session_id: None,
            task_id: None,
            user_id: None,
            project: None,

            latest_only: None,
            include_history: None,
        }))
        .await
        .expect("expanded find should succeed")
        .0;
    let nodes = expanded_find
        .hits
        .iter()
        .map(|hit| hit.node_id.as_str())
        .collect::<Vec<_>>();
    assert_eq!(nodes, vec!["node:anchor", "node:neighbor"]);
    assert!(expanded_find.hits[1].score > 0.0);
    assert!(expanded_find.hits[1].score < expanded_find.hits[0].score);
}

#[tokio::test]
async fn memory_commit_runs_acc_cycle_with_files_backend() {
    let tempdir = TempDir::new("mcp-commit");
    let server = MemoryServer::new(tempdir.path());

    for content in [
        "the team chose Rust for the core crates",
        "deployments run nightly on kubernetes",
    ] {
        server
            .memory_store(Parameters(StoreRequest {
                collection: None,
                concept_type: None,
                title: None,
                content: content.to_string(),
                tags: None,
                node_id: None,
                relations: None,
                source: None,
                author_id: None,
                confidence: None,
                record_kind: None,
                evidence_ref: None,
                supersedes_id: None,
                scope: None,
                agent_id: None,
                session_id: None,
                task_id: None,
                user_id: None,
                project: None,
                infer_mode: None,
                auto_enrich: None,
                used_ids: None,

                state_key: None,
                memory_class: None,
                expires_at: None,
                event_start: None,
                event_end: None,
                event_precision: None,
                entity_refs: None,
            }))
            .await
            .expect("store should succeed");
    }

    let response = server
        .memory_commit(Parameters(CommitRequest {
            collection: None,
            query: "rust deployment".to_string(),
            budget_tokens: Some(256),
            recall_limit: None,
            min_score: None,
        }))
        .await
        .expect("commit should succeed")
        .0;

    assert!(response.candidates >= 2);
    assert!(response.admitted >= 1);
    assert!(response.footprint_tokens <= response.budget_tokens);
    assert!(
        response.committed_context.contains("Rust")
            || response.committed_context.contains("deployment"),
        "{}",
        response.committed_context
    );
}

#[tokio::test]
async fn memory_qualify_returns_audited_admit_and_reject_decisions() {
    let tempdir = TempDir::new("mcp-qualify");
    let server = MemoryServer::new(tempdir.path());

    server
        .memory_store(Parameters(StoreRequest {
            collection: None,
            concept_type: None,
            title: None,
            content: "the team chose Rust for the core crates".to_string(),
            tags: None,
            node_id: None,
            relations: None,
            source: None,
            author_id: None,
            confidence: None,
            record_kind: None,
            evidence_ref: None,
            supersedes_id: None,
            scope: None,
            agent_id: None,
            session_id: None,
            task_id: None,
            user_id: None,
            project: None,
            infer_mode: None,
            auto_enrich: None,
            used_ids: None,

            state_key: None,
            memory_class: None,
            expires_at: None,
            event_start: None,
            event_end: None,
            event_precision: None,
            entity_refs: None,
        }))
        .await
        .expect("store should succeed");

    let admitted = server
        .memory_qualify(Parameters(QualifyRequest {
            collection: None,
            candidate: "the deployment gate checks freshness".to_string(),
            goal: Some("deployment gate".to_string()),
        }))
        .await
        .expect("qualify admit should succeed")
        .0;
    assert!(admitted.admitted, "{admitted:?}");
    assert!(admitted.signals.len() >= 2);
    assert!((0.0..=1.0).contains(&admitted.agreement));
    assert!(admitted.chance_corrected_agreement.is_some());
    assert!((0.0..=1.0).contains(&admitted.confidence));

    let rejected = server
        .memory_qualify(Parameters(QualifyRequest {
            collection: None,
            candidate: "the team chose Rust for the core crates".to_string(),
            goal: None,
        }))
        .await
        .expect("qualify reject should succeed")
        .0;
    assert!(!rejected.admitted, "{rejected:?}");
    assert!(rejected.reason.contains("redundant"));
    assert!(
        rejected
            .signals
            .iter()
            .any(|signal| signal.name == "novelty" && !signal.passed)
    );
}

#[tokio::test]
async fn memory_anchor_tools_round_trip_with_files_backend() {
    let tempdir = TempDir::new("mcp-anchor");
    let server = MemoryServer::new(tempdir.path());

    server
        .memory_anchor_set(Parameters(AnchorSetRequest {
            collection: None,
            current_task: "implement anchor tools".to_string(),
            plan_pointer: Some("docs/self-repair.md#anchor".to_string()),
            last_decisions: Some(vec!["append-only log".to_string()]),
            next_step: "verify MCP round trip".to_string(),
        }))
        .await
        .expect("anchor set should succeed");
    let response = server
        .memory_anchor_get()
        .await
        .expect("anchor get should succeed")
        .0;

    let anchor = response.anchor.expect("anchor should exist");
    assert_eq!(anchor.current_task, "implement anchor tools");
    assert_eq!(anchor.next_step, "verify MCP round trip");
    assert_eq!(anchor.last_decisions, vec!["append-only log"]);
}

#[tokio::test]
async fn memory_session_checkpoint_and_resume_are_cross_agent() {
    let tempdir = TempDir::new("mcp-session");
    let server = MemoryServer::new(tempdir.path());

    server
        .memory_store(Parameters(StoreRequest {
            collection: None,
            concept_type: None,
            title: None,
            content: "session scoped implementation detail".to_string(),
            tags: None,
            node_id: Some("node:session-detail".to_string()),
            relations: None,
            source: None,
            author_id: None,
            confidence: None,
            record_kind: None,
            evidence_ref: None,
            supersedes_id: None,
            scope: Some(artesian_mcp::ScopeRequest::Session),
            agent_id: Some("codex".to_string()),
            session_id: Some("session-a".to_string()),
            task_id: Some("task-a".to_string()),
            user_id: Some("user-a".to_string()),
            project: None,
            infer_mode: None,
            auto_enrich: None,
            used_ids: None,

            state_key: None,
            memory_class: None,
            expires_at: None,
            event_start: None,
            event_end: None,
            event_precision: None,
            entity_refs: None,
        }))
        .await
        .expect("session memory should store");

    let checkpoint = server
        .memory_session_checkpoint(Parameters(SessionCheckpointRequest {
            collection: None,
            agent_id: "codex".to_string(),
            session_id: Some("session-a".to_string()),
            user_id: Some("user-a".to_string()),
            task_id: Some("task-a".to_string()),
            current_task: Some("continue item 7".to_string()),
            next_step: Some("run handoff tests".to_string()),
            plan_pointer: None,
            last_decisions: Some(vec!["agent_id is producer metadata".to_string()]),
            goal: Some("implementation detail".to_string()),
            last_failed_check: Some("clippy failed before handoff".to_string()),
            limit: Some(5),
            tags_all: Vec::new(),
            tags_any: Vec::new(),
        }))
        .await
        .expect("checkpoint should succeed")
        .0;

    assert_eq!(checkpoint.summary.handed_off_from.as_deref(), Some("codex"));
    assert_eq!(checkpoint.packet["session"]["handed_off_from"], "codex");

    let resumed = server
        .memory_session_resume(Parameters(SessionResumeRequest {
            collection: None,
            session_id: Some("session-a".to_string()),
            user_id: Some("user-a".to_string()),
            task_id: Some("task-a".to_string()),
        }))
        .await
        .expect("resume should succeed")
        .0;
    let state = resumed.packet["restored_working_state"]
        .as_str()
        .expect("state should be text");
    assert!(state.contains("continue item 7"), "{state}");
    assert!(
        state.contains("session scoped implementation detail"),
        "{state}"
    );
    assert_eq!(
        resumed.packet["last_failed_check"],
        "clippy failed before handoff"
    );
}

#[tokio::test]
async fn memory_session_resume_does_not_cross_read_other_users() {
    let tempdir = TempDir::new("mcp-session-isolation");
    let server = MemoryServer::new(tempdir.path());

    for (user, content) in [
        ("user-a", "state that belongs to user a"),
        ("user-b", "state that belongs to user b"),
    ] {
        server
            .memory_session_checkpoint(Parameters(SessionCheckpointRequest {
                collection: None,
                agent_id: "codex".to_string(),
                session_id: Some("same-session".to_string()),
                user_id: Some(user.to_string()),
                task_id: Some("same-task".to_string()),
                current_task: Some(content.to_string()),
                next_step: Some("continue".to_string()),
                plan_pointer: None,
                last_decisions: None,
                goal: None,
                last_failed_check: None,
                limit: Some(5),
                tags_all: Vec::new(),
                tags_any: Vec::new(),
            }))
            .await
            .expect("checkpoint should succeed");
    }

    let resumed = server
        .memory_session_resume(Parameters(SessionResumeRequest {
            collection: None,
            session_id: Some("same-session".to_string()),
            user_id: Some("user-a".to_string()),
            task_id: Some("same-task".to_string()),
        }))
        .await
        .expect("resume should succeed")
        .0;
    let state = resumed.packet["restored_working_state"]
        .as_str()
        .expect("state should be text");
    assert!(state.contains("state that belongs to user a"), "{state}");
    assert!(!state.contains("state that belongs to user b"), "{state}");
}

#[tokio::test]
async fn memory_session_default_key_round_trips_when_identity_is_unset() {
    let tempdir = TempDir::new("mcp-session-default");
    let server = MemoryServer::new(tempdir.path());

    server
        .memory_session_checkpoint(Parameters(SessionCheckpointRequest {
            collection: None,
            agent_id: "codex".to_string(),
            session_id: None,
            user_id: None,
            task_id: None,
            current_task: Some("default session task".to_string()),
            next_step: Some("resume default session".to_string()),
            plan_pointer: None,
            last_decisions: None,
            goal: None,
            last_failed_check: None,
            limit: Some(5),
            tags_all: Vec::new(),
            tags_any: Vec::new(),
        }))
        .await
        .expect("default checkpoint should succeed");

    let resumed = server
        .memory_session_resume(Parameters(SessionResumeRequest {
            collection: None,
            session_id: None,
            user_id: None,
            task_id: None,
        }))
        .await
        .expect("default resume should succeed")
        .0;
    assert!(
        resumed.packet["restored_working_state"]
            .as_str()
            .expect("state should be text")
            .contains("default session task")
    );
}

#[tokio::test]
async fn tools_find_is_opt_in_and_reports_token_delta() {
    let tempdir = TempDir::new("mcp-tools-find");
    let disabled = MemoryServer::new(tempdir.path());
    assert!(
        disabled
            .tools_find(Parameters(ToolsFindRequest {
                task: "resume from anchor and search memory".to_string(),
                limit: Some(2),
            }))
            .await
            .is_err(),
        "router should be disabled by default"
    );

    let enabled = MemoryServer::new(tempdir.path()).with_router_enabled(true);
    let response = enabled
        .tools_find(Parameters(ToolsFindRequest {
            task: "resume from anchor and search memory".to_string(),
            limit: Some(2),
        }))
        .await
        .expect("tools.find should run when enabled")
        .0;

    assert!(!response.tools.is_empty());
    assert!(response.prompt_tokens_delta > 0);
    assert!(
        response
            .tools
            .iter()
            .any(|tool| tool.name == "memory.anchor.get" || tool.name == "memory.find")
    );
}

#[tokio::test]
async fn orchestration_tools_are_mode_gated_and_agents_list_reflects_catalog() {
    let tempdir = TempDir::new("mcp-orchestration-tools");
    let memory = MemoryServer::new(tempdir.path());
    let memory_tools = memory.visible_tool_names();
    assert!(memory_tools.contains(&"memory.find".to_string()));
    assert!(!memory_tools.contains(&"agents.list".to_string()));
    assert!(!memory_tools.contains(&"orchestrate.delegate".to_string()));
    assert!(!memory_tools.contains(&"team.create".to_string()));
    assert!(!memory_tools.contains(&"team.task.await".to_string()));

    let catalog = AgentCatalog {
        generated_at: Some("test".to_string()),
        agents: vec![AgentCatalogEntry {
            agent: "codex".to_string(),
            command: Some("sh".to_string()),
            reachable: true,
            unreachable_reason: None,
            last_checked: Some("test".to_string()),
            models: vec![AgentModel {
                id: "gpt-5.5".to_string(),
                reachable: true,
                source: "test".to_string(),
            }],
        }],
        roles: Vec::new(),
    };
    let orchestrate = MemoryServer::new(tempdir.path())
        .with_mode(Mode::Orchestrate)
        .with_catalog(catalog.clone());
    let tools = orchestrate.visible_tool_names();
    assert!(tools.contains(&"agents.list".to_string()));
    assert!(tools.contains(&"orchestrate.delegate".to_string()));
    assert!(tools.contains(&"team.create".to_string()));
    assert!(tools.contains(&"team.task.await".to_string()));
    assert!(tools.contains(&"team.cleanup".to_string()));
    let response = orchestrate
        .agents_list()
        .await
        .expect("agents.list should run")
        .0;
    assert_eq!(response.catalog, catalog);
}

#[tokio::test]
async fn agents_list_surfaces_role_definitions() {
    let tempdir = TempDir::new("mcp-team-definitions");
    let definitions = tempdir.join(".agent").join("agents");
    fs::create_dir_all(&definitions).expect("definition dir should exist");
    fs::write(
        definitions.join("worker.md"),
        "---\nname: security-reviewer\nkind: worker\ndescription: Reviews security-sensitive changes.\nagent: sh\n---\nSecurity prompt.\n",
    )
    .expect("definition should write");
    let server = MemoryServer::new(tempdir.join("memory"))
        .with_mode(Mode::Orchestrate)
        .with_repo_root(tempdir.path())
        .with_bindings(vec![AgentBinding {
            role: Role::Worker,
            agent: "sh".to_string(),
            model: None,
            command: Some("sh".to_string()),
            args: Vec::new(),
            timeout_seconds: Some(5),
        }]);

    let response = server
        .agents_list()
        .await
        .expect("agents.list should run")
        .0;

    assert!(
        response
            .catalog
            .roles
            .iter()
            .any(|role| role.name == "security-reviewer" && role.kind == Role::Worker)
    );
}

#[tokio::test]
async fn orchestrate_bind_rejects_unavailable_model() {
    let tempdir = TempDir::new("mcp-bind-unavailable");
    let server = MemoryServer::new(tempdir.path()).with_mode(Mode::Orchestrate);

    let result = server
        .orchestrate_bind(Parameters(BindRequest {
            role: "worker".to_string(),
            agent: "codex".to_string(),
            model: "not-a-codex-model".to_string(),
            command: Some("sh".to_string()),
            args: None,
            timeout_seconds: None,
            capabilities: None,
            cost_weight: None,
            perf_estimate: None,
            read_only_auditor: None,
            frontier: None,
        }))
        .await;
    let Err(error) = result else {
        panic!("unknown model should fail early");
    };

    assert!(error.to_string().contains("not-a-codex-model"));
}

#[tokio::test]
async fn orchestrate_bind_uses_cached_catalog_models() {
    let tempdir = TempDir::new("mcp-bind-catalog");
    let catalog = AgentCatalog {
        generated_at: Some("test".to_string()),
        agents: vec![AgentCatalogEntry {
            agent: "custom-agent".to_string(),
            command: Some("sh".to_string()),
            reachable: true,
            unreachable_reason: None,
            last_checked: Some("test".to_string()),
            models: vec![AgentModel {
                id: "provider-only-model".to_string(),
                reachable: true,
                source: "provider-api".to_string(),
            }],
        }],
        roles: Vec::new(),
    };
    let server = MemoryServer::new(tempdir.path())
        .with_mode(Mode::Orchestrate)
        .with_catalog(catalog);

    let response = server
        .orchestrate_bind(Parameters(BindRequest {
            role: "worker".to_string(),
            agent: "custom-agent".to_string(),
            model: "provider-only-model".to_string(),
            command: Some("sh".to_string()),
            args: None,
            timeout_seconds: None,
            capabilities: None,
            cost_weight: None,
            perf_estimate: None,
            read_only_auditor: None,
            frontier: None,
        }))
        .await
        .expect("cached catalog model should bind")
        .0;

    assert_eq!(response.binding.agent, "custom-agent");
    assert_eq!(
        response.binding.model.as_deref(),
        Some("provider-only-model")
    );
}

#[tokio::test]
#[cfg(unix)]
async fn orchestrate_delegate_timeout_uses_supervised_cleanup() {
    let tempdir = TempDir::new("mcp-delegate-timeout");
    let parent_pid_file = tempdir.join("worker.pid");
    let child_pid_file = tempdir.join("grandchild.pid");
    let script = format!(
        "echo $$ > \"{}\"; sleep 30 & echo $! > \"{}\"; wait",
        parent_pid_file.display(),
        child_pid_file.display()
    );
    let server = MemoryServer::new(tempdir.join("memory"))
        .with_mode(Mode::Orchestrate)
        .with_task_root(tempdir.join("tasks"))
        .with_repo_root(tempdir.path())
        .with_process_registry_dir(tempdir.join("spawns"))
        .with_bindings(vec![AgentBinding {
            role: Role::Worker,
            agent: "codex".to_string(),
            model: Some("gpt-5.5".to_string()),
            command: Some("sh".to_string()),
            args: vec!["-c".to_string(), script],
            timeout_seconds: Some(1),
        }]);

    let result = server
        .orchestrate_delegate_inner(
            DelegateRequest {
                role: "worker".to_string(),
                task: "Keep a child process alive until timeout".to_string(),
                required_capabilities: None,
                max_output_chars: None,
            },
            CancellationToken::new(),
        )
        .await;
    let Err(error) = result else {
        panic!("delegation should time out");
    };

    assert!(error.to_string().contains("timed out"));
    assert_pid_gone(read_pid(&parent_pid_file));
    assert_pid_gone(read_pid(&child_pid_file));
}

#[tokio::test]
#[cfg(unix)]
async fn orchestrate_delegate_error_redacts_process_secrets() {
    let tempdir = TempDir::new("mcp-delegate-secret-error");
    let secret = "sk-mcp-delegation-secret-123456";
    let script = format!("printf 'api_key={secret}\\n' 1>&2; exit 9");
    let server = MemoryServer::new(tempdir.join("memory"))
        .with_mode(Mode::Orchestrate)
        .with_task_root(tempdir.join("tasks"))
        .with_repo_root(tempdir.path())
        .with_process_registry_dir(tempdir.join("spawns"))
        .with_bindings(vec![AgentBinding {
            role: Role::Worker,
            agent: "codex".to_string(),
            model: Some("gpt-5.5".to_string()),
            command: Some("sh".to_string()),
            args: vec!["-c".to_string(), script],
            timeout_seconds: Some(5),
        }]);

    let result = server
        .orchestrate_delegate_inner(
            DelegateRequest {
                role: "worker".to_string(),
                task: "Fail with a secret-bearing stderr".to_string(),
                required_capabilities: None,
                max_output_chars: None,
            },
            CancellationToken::new(),
        )
        .await;
    let Err(error) = result else {
        panic!("delegation should fail");
    };
    let text = error.to_string();

    assert!(!text.contains(secret));
    assert!(text.contains("[REDACTED]"));
}

/// Deterministic regression for the OS-timing flake: a worker that exits without reading
/// its prompt closes the stdin read end, so writing the prompt hits a broken pipe. A prompt
/// larger than the OS pipe buffer forces that path on every platform. Delegation must still
/// capture and redact the worker's stderr rather than aborting with a bare pipe error.
#[tokio::test]
#[cfg(unix)]
async fn orchestrate_delegate_tolerates_unread_stdin_and_redacts() {
    let tempdir = TempDir::new("mcp-delegate-broken-stdin");
    let secret = "sk-mcp-unread-stdin-secret-7890";
    let script = format!("printf 'api_key={secret}\\n' 1>&2; exit 9");
    let server = MemoryServer::new(tempdir.join("memory"))
        .with_mode(Mode::Orchestrate)
        .with_task_root(tempdir.join("tasks"))
        .with_repo_root(tempdir.path())
        .with_process_registry_dir(tempdir.join("spawns"))
        .with_bindings(vec![AgentBinding {
            role: Role::Worker,
            agent: "codex".to_string(),
            model: Some("gpt-5.5".to_string()),
            command: Some("sh".to_string()),
            args: vec!["-c".to_string(), script],
            timeout_seconds: Some(5),
        }]);

    // Larger than any OS pipe buffer (64 KiB on Linux), so the prompt write blocks and then
    // breaks when the worker exits unread — exercising the broken-pipe path deterministically.
    let big_task = "x".repeat(256 * 1024);
    let result = server
        .orchestrate_delegate_inner(
            DelegateRequest {
                role: "worker".to_string(),
                task: big_task,
                required_capabilities: None,
                max_output_chars: None,
            },
            CancellationToken::new(),
        )
        .await;
    let Err(error) = result else {
        panic!("delegation should fail");
    };
    let text = error.to_string();

    assert!(!text.contains(secret), "raw secret must not leak: {text}");
    assert!(
        text.contains("[REDACTED]"),
        "worker stderr must be captured and redacted, got: {text}"
    );
}

#[tokio::test]
async fn orchestrate_delegate_truncates_success_output_to_cap() {
    let tempdir = TempDir::new("mcp-delegate-truncate");
    let server = MemoryServer::new(tempdir.join("memory"))
        .with_mode(Mode::Orchestrate)
        .with_task_root(tempdir.join("tasks"))
        .with_repo_root(tempdir.path())
        .with_process_registry_dir(tempdir.join("spawns"))
        .with_bindings(vec![AgentBinding {
            role: Role::Worker,
            agent: "codex".to_string(),
            model: Some("gpt-5.5".to_string()),
            command: Some("sh".to_string()),
            args: vec![
                "-c".to_string(),
                "printf 'abcdefghijklmnopqrstuvwxyz\\n'".to_string(),
            ],
            timeout_seconds: Some(5),
        }]);

    let response = server
        .orchestrate_delegate_inner(
            DelegateRequest {
                role: "worker".to_string(),
                task: "Return long output".to_string(),
                required_capabilities: None,
                max_output_chars: Some(10),
            },
            CancellationToken::new(),
        )
        .await
        .expect("delegation should succeed")
        .0;

    assert_eq!(response.status, "done");
    assert_eq!(response.result.as_deref(), Some("abcdefghij"));
    assert!(response.result_truncated);
}

#[tokio::test]
async fn team_lifecycle_uses_definitions_plan_gate_and_cleanup() {
    let tempdir = TempDir::new("mcp-team-lifecycle");
    write_team_definitions(tempdir.path());
    let server = MemoryServer::new(tempdir.join("memory"))
        .with_mode(Mode::Orchestrate)
        .with_task_root(tempdir.join("tasks"))
        .with_repo_root(tempdir.path())
        .with_process_registry_dir(tempdir.join("spawns"))
        .with_bindings(team_bindings(
            "printf 'worker-result\\n'",
            "printf 'judge-ok\\n'",
        ));

    server
        .team_create(Parameters(TeamCreateRequest {
            id: Some("team".to_string()),
            name: "Test Team".to_string(),
            max_teammates: Some(3),
            plan_approval_required: Some(true),
            plan_approval_roles: None,
        }))
        .await
        .expect("team should create");
    server
        .team_spawn(Parameters(TeamSpawnRequest {
            team_id: "team".to_string(),
            definition: "worker-a".to_string(),
        }))
        .await
        .expect("worker should spawn");
    server
        .team_spawn(Parameters(TeamSpawnRequest {
            team_id: "team".to_string(),
            definition: "judge-a".to_string(),
        }))
        .await
        .expect("judge should spawn");
    let task = server
        .team_task_add(Parameters(TeamTaskAddRequest {
            team_id: "team".to_string(),
            title: "Run team task".to_string(),
            description: Some("Exercise Flume lifecycle".to_string()),
            definition: Some("worker-a".to_string()),
            blockers: None,
        }))
        .await
        .expect("task should add")
        .0;

    let blocked_claim = server
        .team_task_claim(Parameters(TeamTaskClaimRequest {
            team_id: "team".to_string(),
            task_id: Some(task.task_id.clone()),
            teammate: "worker-a".to_string(),
        }))
        .await;
    assert!(
        blocked_claim.is_err(),
        "plan gate should block before review"
    );

    server
        .team_message_inner(
            TeamMessageRequest {
                team_id: "team".to_string(),
                from: "judge-a".to_string(),
                to: Some("worker-a".to_string()),
                kind: TeamMessageKindRequest::Review,
                content: "Plan approved".to_string(),
                task_id: Some(task.task_id.clone()),
                approved: Some(true),
                execute: Some(false),
                resume_packet: None,
            },
            CancellationToken::new(),
        )
        .await
        .expect("review should approve plan");
    let claimed = server
        .team_task_claim(Parameters(TeamTaskClaimRequest {
            team_id: "team".to_string(),
            task_id: Some(task.task_id.clone()),
            teammate: "worker-a".to_string(),
        }))
        .await
        .expect("approved task should claim")
        .0;
    assert!(claimed.task.is_some());
    let message = server
        .team_message_inner(
            TeamMessageRequest {
                team_id: "team".to_string(),
                from: "worker-a".to_string(),
                to: Some("worker-a".to_string()),
                kind: TeamMessageKindRequest::Ask,
                content: "Execute the task".to_string(),
                task_id: Some(task.task_id.clone()),
                approved: None,
                execute: Some(true),
                resume_packet: None,
            },
            CancellationToken::new(),
        )
        .await
        .expect("worker message should execute")
        .0;
    assert_eq!(
        message.response.as_deref().map(str::trim),
        Some("worker-result")
    );
    let completed = server
        .team_task_complete(Parameters(TeamTaskCompleteRequest {
            team_id: "team".to_string(),
            task_id: task.task_id,
            reviewer: "judge-a".to_string(),
            approved: true,
        }))
        .await
        .expect("judge should complete")
        .0;
    assert_eq!(completed.status, "done");
    let cleaned = server
        .team_cleanup(Parameters(TeamStatusRequest {
            team_id: "team".to_string(),
        }))
        .await
        .expect("cleanup should run")
        .0;
    assert_eq!(cleaned.team["status"], "cleaned-up");
    assert!(
        artesian_process_agent::ProcessSupervisor::new(tempdir.join("spawns"))
            .entries()
            .expect("registry should read")
            .is_empty(),
        "team cleanup should leave no tracked process groups"
    );
}

#[tokio::test]
async fn team_task_await_returns_completed_task_and_progress() {
    use std::sync::atomic::{AtomicU32, Ordering};

    let tempdir = TempDir::new("mcp-team-await-complete");
    let server = await_test_server(&tempdir);
    create_await_test_team(&server).await;
    let task_id = add_await_test_task(&server, "Await completion", "completed by test").await;

    let completer = server.clone();
    let completed_task_id = task_id.clone();
    let complete_handle = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(120)).await;
        completer
            .team_task_complete(Parameters(TeamTaskCompleteRequest {
                team_id: "team".to_string(),
                task_id: completed_task_id,
                reviewer: "master".to_string(),
                approved: true,
            }))
            .await
            .expect("task should complete");
    });

    let event_count = Arc::new(AtomicU32::new(0));
    let ec = Arc::clone(&event_count);
    let on_progress: Option<TestProgressCallback> = Some(Arc::new(
        move |_p: f64, _t: Option<f64>, _m: Option<String>| {
            ec.fetch_add(1, Ordering::Relaxed);
        },
    ));

    let response = server
        .team_task_await_inner(
            TeamTaskAwaitRequest {
                team_id: "team".to_string(),
                task_id: Some(task_id.clone()),
                task_ids: Vec::new(),
                timeout_secs: Some(5),
                poll_interval_ms: Some(50),
                max_output_chars: None,
            },
            CancellationToken::new(),
            on_progress,
        )
        .await
        .expect("await should complete")
        .0;

    complete_handle.await.expect("completer task should join");
    assert_eq!(response.outcome, "completed");
    assert_eq!(response.task_ids, vec![task_id]);
    assert_eq!(response.tasks.len(), 1);
    assert_eq!(response.tasks[0]["status"], "done");
    assert_eq!(response.tasks[0]["description"], "completed by test");
    assert!(
        event_count.load(Ordering::Relaxed) >= 1,
        "progress callback should fire while waiting"
    );
}

#[tokio::test]
async fn team_task_await_cancels_promptly() {
    let tempdir = TempDir::new("mcp-team-await-cancel");
    let server = await_test_server(&tempdir);
    create_await_test_team(&server).await;
    let task_id = add_await_test_task(&server, "Await cancellation", "left pending").await;
    let ct = CancellationToken::new();
    let cancel = ct.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(80)).await;
        cancel.cancel();
    });

    let started = Instant::now();
    let result = server
        .team_task_await_inner(
            TeamTaskAwaitRequest {
                team_id: "team".to_string(),
                task_id: Some(task_id),
                task_ids: Vec::new(),
                timeout_secs: Some(30),
                poll_interval_ms: Some(50),
                max_output_chars: None,
            },
            ct,
            None,
        )
        .await;

    assert!(result.is_err(), "cancelled wait should return an MCP error");
    assert!(
        started.elapsed() < Duration::from_secs(1),
        "cancelled wait should not linger"
    );
}

#[tokio::test]
async fn team_task_await_timeout_returns_current_task_state() {
    let tempdir = TempDir::new("mcp-team-await-timeout");
    let server = await_test_server(&tempdir);
    create_await_test_team(&server).await;
    let task_id = add_await_test_task(&server, "Await timeout", "not complete").await;

    let response = server
        .team_task_await_inner(
            TeamTaskAwaitRequest {
                team_id: "team".to_string(),
                task_id: Some(task_id),
                task_ids: Vec::new(),
                timeout_secs: Some(0),
                poll_interval_ms: Some(50),
                max_output_chars: None,
            },
            CancellationToken::new(),
            None,
        )
        .await
        .expect("timeout should be a normal await response")
        .0;

    assert_eq!(response.outcome, "timeout");
    assert_eq!(response.tasks.len(), 1);
    assert_eq!(response.tasks[0]["status"], "todo");
    assert_eq!(response.tasks[0]["description"], "not complete");
}

#[tokio::test]
async fn team_task_await_truncates_long_returned_task_description() {
    let tempdir = TempDir::new("mcp-team-await-truncate");
    let server = await_test_server(&tempdir);
    create_await_test_team(&server).await;
    let long_description = format!("{} tail", "x".repeat(80));
    let task_id = add_await_test_task(&server, "Await truncate", &long_description).await;
    server
        .team_task_complete(Parameters(TeamTaskCompleteRequest {
            team_id: "team".to_string(),
            task_id: task_id.clone(),
            reviewer: "master".to_string(),
            approved: true,
        }))
        .await
        .expect("task should complete");

    let response = server
        .team_task_await_inner(
            TeamTaskAwaitRequest {
                team_id: "team".to_string(),
                task_id: Some(task_id),
                task_ids: Vec::new(),
                timeout_secs: Some(5),
                poll_interval_ms: Some(50),
                max_output_chars: Some(12),
            },
            CancellationToken::new(),
            None,
        )
        .await
        .expect("await should complete")
        .0;

    assert_eq!(response.outcome, "completed");
    assert!(response.tasks_truncated);
    assert_eq!(
        response.tasks[0]["description"]
            .as_str()
            .expect("description should be a string")
            .chars()
            .count(),
        12
    );
    assert_eq!(response.tasks[0]["description_truncated"], true);
}

#[tokio::test]
async fn team_run_blocks_returns_all_results_and_emits_progress() {
    use std::sync::atomic::{AtomicU32, Ordering};

    let tempdir = TempDir::new("mcp-team-run");
    write_team_definitions(tempdir.path());
    let server = MemoryServer::new(tempdir.join("memory"))
        .with_mode(Mode::Orchestrate)
        .with_task_root(tempdir.join("tasks"))
        .with_repo_root(tempdir.path())
        .with_process_registry_dir(tempdir.join("spawns"))
        .with_bindings(team_bindings(
            "sleep 0.15; printf 'worker-result\\n'",
            "printf 'judge-ok\\n'",
        ));

    let event_count = Arc::new(AtomicU32::new(0));
    let ec = Arc::clone(&event_count);
    let on_progress: Option<TestProgressCallback> = Some(Arc::new(
        move |_p: f64, _t: Option<f64>, _m: Option<String>| {
            ec.fetch_add(1, Ordering::Relaxed);
        },
    ));

    let started = Instant::now();
    let response = server
        .team_run_inner(
            TeamRunRequest {
                team_id: Some("team".to_string()),
                team_name: Some("Atomic Team".to_string()),
                tasks: vec![
                    TeamRunTaskRequest {
                        instruction: "First worker task".to_string(),
                        title: None,
                        role: Some("worker-a".to_string()),
                        agent: None,
                        required_capabilities: None,
                    },
                    TeamRunTaskRequest {
                        instruction: "Second worker task".to_string(),
                        title: None,
                        role: Some("worker-a".to_string()),
                        agent: None,
                        required_capabilities: None,
                    },
                ],
                timeout_secs: Some(5),
                poll_interval_ms: Some(50),
                max_output_chars: Some(100),
            },
            CancellationToken::new(),
            on_progress,
        )
        .await
        .expect("team.run should complete")
        .0;

    assert!(
        started.elapsed() >= Duration::from_millis(120),
        "team.run should block until workers finish"
    );
    assert_eq!(response.outcome, "completed");
    assert_eq!(response.await_outcome, "completed");
    assert_eq!(response.results.len(), 2);
    assert!(
        response
            .results
            .iter()
            .all(|result| result.status == "done")
    );
    assert!(response.results.iter().all(|result| {
        result
            .output
            .as_deref()
            .is_some_and(|output| output == "worker-result")
    }));
    assert!(
        event_count.load(Ordering::Relaxed) >= 1,
        "progress callback should fire while team.run waits"
    );
}

#[tokio::test]
async fn team_run_truncates_long_worker_output_to_cap() {
    let tempdir = TempDir::new("mcp-team-run-truncate");
    write_team_definitions(tempdir.path());
    let server = MemoryServer::new(tempdir.join("memory"))
        .with_mode(Mode::Orchestrate)
        .with_task_root(tempdir.join("tasks"))
        .with_repo_root(tempdir.path())
        .with_process_registry_dir(tempdir.join("spawns"))
        .with_bindings(team_bindings(
            "printf 'abcdefghijklmnopqrstuvwxyz\\n'",
            "printf 'judge-ok\\n'",
        ));

    let response = server
        .team_run_inner(
            TeamRunRequest {
                team_id: Some("team".to_string()),
                team_name: None,
                tasks: vec![TeamRunTaskRequest {
                    instruction: "Return long output".to_string(),
                    title: None,
                    role: Some("worker-a".to_string()),
                    agent: None,
                    required_capabilities: None,
                }],
                timeout_secs: Some(5),
                poll_interval_ms: Some(50),
                max_output_chars: Some(8),
            },
            CancellationToken::new(),
            None,
        )
        .await
        .expect("team.run should complete")
        .0;

    assert_eq!(response.outcome, "completed");
    assert_eq!(response.results.len(), 1);
    assert_eq!(response.results[0].output.as_deref(), Some("abcdefgh"));
    assert!(response.results[0].output_truncated);
    assert_eq!(response.results[0].envelope.status, "done");
    assert_eq!(response.results[0].envelope.summary, "abcdefgh");
    assert_eq!(response.results[0].envelope.artifacts.len(), 1);
    assert!(response.results[0].envelope.token_count >= 1);
}

#[tokio::test]
async fn team_run_capability_filter_excludes_non_matching_agent() {
    let tempdir = TempDir::new("mcp-routing-capability");
    let server = routing_test_server(
        &tempdir,
        routing_bindings(
            "printf 'cheap-code\\n'",
            "printf 'strong-code\\n'",
            "printf 'math-only\\n'",
        ),
        routing_config(),
    );

    let response = server
        .team_run_inner(
            TeamRunRequest {
                team_id: Some("team".to_string()),
                team_name: None,
                tasks: vec![TeamRunTaskRequest {
                    instruction: "Implement parser and update tests then report results"
                        .to_string(),
                    title: None,
                    role: None,
                    agent: None,
                    required_capabilities: Some(vec!["reason".to_string()]),
                }],
                timeout_secs: Some(5),
                poll_interval_ms: Some(50),
                max_output_chars: Some(100),
            },
            CancellationToken::new(),
            None,
        )
        .await
        .expect("capable worker should run")
        .0;

    assert_eq!(response.outcome, "completed");
    assert_eq!(response.results[0].agent, "strong-sh");
    assert_eq!(response.results[0].output.as_deref(), Some("strong-code"));
}

#[tokio::test]
async fn team_run_difficulty_gate_routes_trivial_direct_and_hard_frontier() {
    let tempdir = TempDir::new("mcp-routing-difficulty");
    let touched = tempdir.join("worker-ran");
    let server = routing_test_server(
        &tempdir,
        routing_bindings(
            &format!("touch '{}'; printf 'cheap\\n'", touched.display()),
            "printf 'frontier\\n'",
            "printf 'math\\n'",
        ),
        routing_config(),
    );

    let response = server
        .team_run_inner(
            TeamRunRequest {
                team_id: Some("team".to_string()),
                team_name: None,
                tasks: vec![
                    TeamRunTaskRequest {
                        instruction: "Say ok".to_string(),
                        title: None,
                        role: None,
                        agent: None,
                        required_capabilities: None,
                    },
                    TeamRunTaskRequest {
                        instruction:
                            "Production security migration: update auth, verify rollout, and summarize risk"
                                .to_string(),
                        title: None,
                        role: None,
                        agent: None,
                        required_capabilities: Some(vec!["code".to_string()]),
                    },
                ],
                timeout_secs: Some(5),
                poll_interval_ms: Some(50),
                max_output_chars: Some(200),
            },
            CancellationToken::new(),
            None,
        )
        .await
        .expect("routing run should complete")
        .0;

    assert_eq!(response.outcome, "completed");
    assert_eq!(response.results[0].status, "master-direct");
    assert_eq!(response.results[0].agent, "master");
    assert!(
        !touched.exists(),
        "trivial task should not spawn cheap worker"
    );
    assert_eq!(response.results[1].agent, "strong-sh");
    assert_eq!(response.results[1].output.as_deref(), Some("frontier"));
}

#[tokio::test]
async fn routing_trace_is_written_and_knn_biases_next_similar_task() {
    let tempdir = TempDir::new("mcp-routing-trace");
    write_routing_definitions(tempdir.path());
    let backend = Arc::new(FilesBackend::new(tempdir.join("memory")));
    let server = MemoryServer::with_backend(backend.clone())
        .with_mode(Mode::Orchestrate)
        .with_task_root(tempdir.join("tasks"))
        .with_repo_root(tempdir.path())
        .with_process_registry_dir(tempdir.join("spawns"))
        .with_bindings(routing_bindings(
            "printf 'cheap\\n'",
            "printf 'strong\\n'",
            "printf 'math\\n'",
        ))
        .with_routing_config(routing_config());
    let first_task = "Refactor module and update tests then summarize routing trace bias";

    let first = server
        .team_run_inner(
            TeamRunRequest {
                team_id: Some("team-a".to_string()),
                team_name: None,
                tasks: vec![TeamRunTaskRequest {
                    instruction: first_task.to_string(),
                    title: None,
                    role: None,
                    agent: Some("strong-sh".to_string()),
                    required_capabilities: Some(vec!["code".to_string()]),
                }],
                timeout_secs: Some(5),
                poll_interval_ms: Some(50),
                max_output_chars: Some(100),
            },
            CancellationToken::new(),
            None,
        )
        .await
        .expect("first routed task should run")
        .0;
    assert_eq!(first.results[0].agent, "strong-sh");

    let mut query = MemoryQuery::new(first_task).with_limit(10);
    query.tags = vec![ROUTING_TRACE_TAG.to_string()];
    let traces = backend
        .find(query)
        .await
        .expect("routing trace should query");
    assert_eq!(traces.len(), 1);
    assert_eq!(
        traces[0]
            .record
            .metadata
            .get("chosen_agent")
            .map(String::as_str),
        Some("strong-sh")
    );
    assert_eq!(
        traces[0]
            .record
            .metadata
            .get("verify_outcome")
            .map(String::as_str),
        Some("pass")
    );

    let second = server
        .team_run_inner(
            TeamRunRequest {
                team_id: Some("team-b".to_string()),
                team_name: None,
                tasks: vec![TeamRunTaskRequest {
                    instruction:
                        "Refactor module and update tests then summarize routing trace bias again"
                            .to_string(),
                    title: None,
                    role: None,
                    agent: None,
                    required_capabilities: Some(vec!["code".to_string()]),
                }],
                timeout_secs: Some(5),
                poll_interval_ms: Some(50),
                max_output_chars: Some(100),
            },
            CancellationToken::new(),
            None,
        )
        .await
        .expect("second routed task should run")
        .0;

    assert_eq!(second.results[0].agent, "strong-sh");
    assert_eq!(second.results[0].output.as_deref(), Some("strong"));
}

#[tokio::test]
async fn team_run_without_routing_config_keeps_legacy_worker_dispatch() {
    let tempdir = TempDir::new("mcp-routing-backcompat");
    write_team_definitions(tempdir.path());
    let server = MemoryServer::new(tempdir.join("memory"))
        .with_mode(Mode::Orchestrate)
        .with_task_root(tempdir.join("tasks"))
        .with_repo_root(tempdir.path())
        .with_process_registry_dir(tempdir.join("spawns"))
        .with_bindings(team_bindings(
            "printf 'worker-result\\n'",
            "printf 'judge-ok\\n'",
        ));

    let response = server
        .team_run_inner(
            TeamRunRequest {
                team_id: Some("team".to_string()),
                team_name: None,
                tasks: vec![TeamRunTaskRequest {
                    instruction: "Say ok".to_string(),
                    title: None,
                    role: Some("worker-a".to_string()),
                    agent: None,
                    required_capabilities: None,
                }],
                timeout_secs: Some(5),
                poll_interval_ms: Some(50),
                max_output_chars: Some(100),
            },
            CancellationToken::new(),
            None,
        )
        .await
        .expect("legacy dispatch should complete")
        .0;

    assert_eq!(response.results[0].status, "done");
    assert_eq!(response.results[0].agent, "worker-sh");
    assert_eq!(response.results[0].output.as_deref(), Some("worker-result"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[cfg(unix)]
async fn team_run_cancellation_aborts_promptly_and_reaps_workers() {
    let tempdir = TempDir::new("mcp-team-run-cancel");
    write_team_definitions(tempdir.path());
    let parent_pid_file = tempdir.join("worker.pid");
    let child_pid_file = tempdir.join("grandchild.pid");
    let script = format!(
        "echo $$ > \"{}\"; sleep 30 & echo $! > \"{}\"; wait",
        parent_pid_file.display(),
        child_pid_file.display()
    );
    let server = MemoryServer::new(tempdir.join("memory"))
        .with_mode(Mode::Orchestrate)
        .with_task_root(tempdir.join("tasks"))
        .with_repo_root(tempdir.path())
        .with_process_registry_dir(tempdir.join("spawns"))
        .with_bindings(team_bindings(&script, "printf 'judge-ok\\n'"));
    let ct = CancellationToken::new();
    let cancel = ct.clone();
    let trigger_parent = parent_pid_file.clone();
    let trigger_child = child_pid_file.clone();
    std::thread::spawn(move || {
        let _ = read_pid(&trigger_parent);
        let _ = read_pid(&trigger_child);
        cancel.cancel();
    });

    let started = Instant::now();
    let result = server
        .team_run_inner(
            TeamRunRequest {
                team_id: Some("team".to_string()),
                team_name: None,
                tasks: vec![TeamRunTaskRequest {
                    instruction: "Run until cancelled".to_string(),
                    title: None,
                    role: Some("worker-a".to_string()),
                    agent: None,
                    required_capabilities: None,
                }],
                timeout_secs: Some(30),
                poll_interval_ms: Some(50),
                max_output_chars: Some(100),
            },
            ct,
            None,
        )
        .await;

    assert!(result.is_err(), "cancelled team.run should return an error");
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "team.run cancellation should not wait for worker timeout"
    );
    assert_pid_gone(read_pid(&parent_pid_file));
    assert_pid_gone(read_pid(&child_pid_file));
}

#[tokio::test]
async fn team_status_remains_non_blocking_snapshot() {
    let tempdir = TempDir::new("mcp-team-status-nonblocking");
    let server = await_test_server(&tempdir);
    create_await_test_team(&server).await;
    let _task_id = add_await_test_task(&server, "Pending task", "status should not wait").await;

    let response = tokio::time::timeout(
        Duration::from_millis(100),
        server.team_status(Parameters(TeamStatusRequest {
            team_id: "team".to_string(),
        })),
    )
    .await
    .expect("team.status should return without waiting")
    .expect("team.status should succeed")
    .0;

    assert_eq!(response.team["id"], "team");
}

#[tokio::test]
async fn team_message_redacts_success_output_and_event_log() {
    let tempdir = TempDir::new("mcp-team-secret");
    write_team_definitions(tempdir.path());
    let secret = "sk-team-mcp-secret-123456";
    let server = MemoryServer::new(tempdir.join("memory"))
        .with_mode(Mode::Orchestrate)
        .with_task_root(tempdir.join("tasks"))
        .with_repo_root(tempdir.path())
        .with_process_registry_dir(tempdir.join("spawns"))
        .with_bindings(team_bindings(
            &format!("printf 'api_key={secret}\\n'"),
            "printf 'judge-ok\\n'",
        ));
    server
        .team_create(Parameters(TeamCreateRequest {
            id: Some("team".to_string()),
            name: "Test Team".to_string(),
            max_teammates: None,
            plan_approval_required: Some(false),
            plan_approval_roles: None,
        }))
        .await
        .expect("team should create");
    server
        .team_spawn(Parameters(TeamSpawnRequest {
            team_id: "team".to_string(),
            definition: "worker-a".to_string(),
        }))
        .await
        .expect("worker should spawn");

    let response = server
        .team_message_inner(
            TeamMessageRequest {
                team_id: "team".to_string(),
                from: "worker-a".to_string(),
                to: Some("worker-a".to_string()),
                kind: TeamMessageKindRequest::Ask,
                content: format!("use token={secret}"),
                task_id: None,
                approved: None,
                execute: Some(true),
                resume_packet: None,
            },
            CancellationToken::new(),
        )
        .await
        .expect("message should execute")
        .0;
    let status = server
        .team_status(Parameters(TeamStatusRequest {
            team_id: "team".to_string(),
        }))
        .await
        .expect("status should run")
        .0;
    let text = serde_json::to_string(&serde_json::json!({
        "response": response,
        "status": status,
    }))
    .expect("json should encode");

    assert!(!text.contains(secret));
    assert!(text.contains("[REDACTED]"));
}

#[cfg(feature = "sqlite-vec")]
#[tokio::test]
async fn memory_tools_store_and_find_with_sqlite_vec_backend() {
    use aquifer::SqliteVecVectorStore;
    let store = SqliteVecVectorStore::in_memory().expect("sqlite-vec should open");
    let backend = VectorMemoryBackend::with_embedder(
        store,
        VectorMemoryConfig {
            collection: "mcp_sqlite".to_string(),
            dimensions: TEST_DIMENSIONS,
            ..VectorMemoryConfig::new("mcp_sqlite")
        },
        Arc::new(TestEmbedder),
    )
    .expect("backend should construct");
    let server = MemoryServer::with_backend(Arc::new(backend));

    server
        .memory_store(Parameters(StoreRequest {
            collection: None,
            concept_type: None,
            title: None,
            content: "MCP sqlite vector memory round trip".to_string(),
            tags: Some(vec!["mcp".to_string()]),
            node_id: Some("node:mcp-sqlite".to_string()),
            relations: None,
            source: None,
            author_id: None,
            confidence: None,
            record_kind: None,
            evidence_ref: None,
            supersedes_id: None,
            scope: None,
            agent_id: None,
            session_id: None,
            task_id: None,
            user_id: None,
            project: None,
            infer_mode: None,
            auto_enrich: None,
            used_ids: None,

            state_key: None,
            memory_class: None,
            expires_at: None,
            event_start: None,
            event_end: None,
            event_precision: None,
            entity_refs: None,
        }))
        .await
        .expect("store should succeed");

    let found = server
        .memory_find(Parameters(FindRequest {
            mode: None,
            record_kind: None,
            collection: None,
            tags_all: Vec::new(),
            tags_any: Vec::new(),
            query: Some("vector".to_string()),
            limit: Some(5),
            node_id: Some("node:mcp-sqlite".to_string()),
            node_ids: None,
            sort_by: None,
            include_archived: None,
            include_retracted: None,
            track_access: None,
            with_annotations: None,
            compact: None,
            max_chars: None,
            used_ids: None,
            expand: None,
            scope: None,
            agent_id: None,
            session_id: None,
            task_id: None,
            user_id: None,
            project: None,

            latest_only: None,
            include_history: None,
        }))
        .await
        .expect("find should succeed")
        .0;

    assert_eq!(found.hits.len(), 1);
    assert_eq!(found.hits[0].node_id, "node:mcp-sqlite");
}

fn await_test_server(tempdir: &TempDir) -> MemoryServer {
    MemoryServer::new(tempdir.join("memory"))
        .with_mode(Mode::Orchestrate)
        .with_task_root(tempdir.join("tasks"))
        .with_repo_root(tempdir.path())
        .with_process_registry_dir(tempdir.join("spawns"))
        .with_bindings(Vec::new())
}

async fn create_await_test_team(server: &MemoryServer) {
    server
        .team_create(Parameters(TeamCreateRequest {
            id: Some("team".to_string()),
            name: "Await Test Team".to_string(),
            max_teammates: Some(1),
            plan_approval_required: Some(false),
            plan_approval_roles: None,
        }))
        .await
        .expect("team should create");
}

async fn add_await_test_task(server: &MemoryServer, title: &str, description: &str) -> String {
    server
        .team_task_add(Parameters(TeamTaskAddRequest {
            team_id: "team".to_string(),
            title: title.to_string(),
            description: Some(description.to_string()),
            definition: None,
            blockers: None,
        }))
        .await
        .expect("task should add")
        .0
        .task_id
}

fn write_team_definitions(root: &std::path::Path) {
    let definitions = root.join(".agent").join("agents");
    fs::create_dir_all(&definitions).expect("definition dir should exist");
    fs::write(
        definitions.join("worker-a.md"),
        "---\nname: worker-a\nkind: worker\ndescription: Executes bounded team tasks.\nagent: worker-sh\n---\nWorker prompt.\n",
    )
    .expect("worker definition should write");
    fs::write(
        definitions.join("judge-a.md"),
        "---\nname: judge-a\nkind: judge\ndescription: Reviews team task results.\nagent: judge-sh\n---\nJudge prompt.\n",
    )
    .expect("judge definition should write");
}

fn write_routing_definitions(root: &std::path::Path) {
    let definitions = root.join(".agent").join("agents");
    fs::create_dir_all(&definitions).expect("definition dir should exist");
    for (file, name, agent) in [
        ("cheap-code.md", "cheap-code", "cheap-sh"),
        ("strong-code.md", "strong-code", "strong-sh"),
        ("math-worker.md", "math-worker", "math-sh"),
    ] {
        fs::write(
            definitions.join(file),
            format!(
                "---\nname: {name}\nkind: worker\ndescription: Routing test worker.\nagent: {agent}\n---\nRouting prompt.\n"
            ),
        )
        .expect("routing definition should write");
    }
}

fn team_bindings(worker_script: &str, judge_script: &str) -> Vec<AgentBinding> {
    vec![
        AgentBinding {
            role: Role::Worker,
            agent: "worker-sh".to_string(),
            model: None,
            command: Some("sh".to_string()),
            args: vec!["-c".to_string(), worker_script.to_string()],
            timeout_seconds: Some(2),
        },
        AgentBinding {
            role: Role::Judge,
            agent: "judge-sh".to_string(),
            model: None,
            command: Some("sh".to_string()),
            args: vec!["-c".to_string(), judge_script.to_string()],
            timeout_seconds: Some(2),
        },
    ]
}

fn routing_bindings(
    cheap_script: &str,
    strong_script: &str,
    math_script: &str,
) -> Vec<AgentBinding> {
    vec![
        routing_binding("cheap-sh", cheap_script),
        routing_binding("strong-sh", strong_script),
        routing_binding("math-sh", math_script),
    ]
}

fn routing_binding(agent: &str, script: &str) -> AgentBinding {
    AgentBinding {
        role: Role::Worker,
        agent: agent.to_string(),
        model: None,
        command: Some("sh".to_string()),
        args: vec!["-c".to_string(), script.to_string()],
        timeout_seconds: Some(5),
    }
}

fn routing_config() -> RoutingConfig {
    RoutingConfig {
        profiles: vec![
            AgentRoutingProfile {
                role: Role::Worker,
                agent: "cheap-sh".to_string(),
                model: None,
                capabilities: vec!["code".to_string()],
                cost_weight: Some(1.0),
                perf_estimate: Some(0.7),
                read_only_auditor: false,
                frontier: false,
            },
            AgentRoutingProfile {
                role: Role::Worker,
                agent: "strong-sh".to_string(),
                model: None,
                capabilities: vec!["code".to_string(), "reason".to_string()],
                cost_weight: Some(2.0),
                perf_estimate: Some(0.95),
                read_only_auditor: false,
                frontier: true,
            },
            AgentRoutingProfile {
                role: Role::Worker,
                agent: "math-sh".to_string(),
                model: None,
                capabilities: vec!["math".to_string()],
                cost_weight: Some(0.5),
                perf_estimate: Some(0.6),
                read_only_auditor: false,
                frontier: false,
            },
        ],
        cost_epsilon: 0.1,
        trace_limit: 100,
    }
}

fn routing_test_server(
    tempdir: &TempDir,
    bindings: Vec<AgentBinding>,
    routing: RoutingConfig,
) -> MemoryServer {
    write_routing_definitions(tempdir.path());
    MemoryServer::new(tempdir.join("memory"))
        .with_mode(Mode::Orchestrate)
        .with_task_root(tempdir.join("tasks"))
        .with_repo_root(tempdir.path())
        .with_process_registry_dir(tempdir.join("spawns"))
        .with_bindings(bindings)
        .with_routing_config(routing)
}

#[cfg(any(feature = "sqlite-vec", feature = "qdrant"))]
const TEST_DIMENSIONS: usize = 8;

#[cfg(any(feature = "sqlite-vec", feature = "qdrant"))]
struct TestEmbedder;

#[cfg(any(feature = "sqlite-vec", feature = "qdrant"))]
impl TextEmbedder for TestEmbedder {
    fn embed_query(&self, text: &str) -> MemoryResult<Vec<f32>> {
        Ok(test_embedding(text))
    }

    fn embed_passage(&self, text: &str) -> MemoryResult<Vec<f32>> {
        Ok(test_embedding(text))
    }
}

#[cfg(any(feature = "sqlite-vec", feature = "qdrant"))]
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

#[cfg(unix)]
fn read_pid(path: &std::path::Path) -> u32 {
    let deadline = Instant::now() + Duration::from_secs(15);
    while Instant::now() < deadline {
        if let Ok(contents) = fs::read_to_string(path)
            && let Ok(pid) = contents.trim().parse::<u32>()
        {
            return pid;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let contents = fs::read_to_string(path).unwrap_or_default();
    panic!("parse {}: {contents:?}", path.display());
}

#[cfg(unix)]
fn assert_pid_gone(pid: u32) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if !pid_alive(pid) {
            return;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    panic!("pid {pid} survived delegated timeout cleanup");
}

#[cfg(unix)]
fn pid_alive(pid: u32) -> bool {
    Command::new("kill")
        .arg("-0")
        .arg(pid.to_string())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

/// `orchestrate.loop` is mode-gated (requires orchestrate or full) and, when goal holds
/// immediately, returns outcome="success" with 0 turns without running the worker.
/// Uses `orchestrate_loop_inner` so the test does not need to construct a `Peer<RoleServer>`.
#[tokio::test]
async fn orchestrate_loop_is_mode_gated_and_succeeds_when_goal_holds_immediately() {
    let tempdir = TempDir::new("mcp-loop");

    // Memory mode: tool must be refused.
    let server_mem = MemoryServer::new(tempdir.path()).with_mode(artesian_core::Mode::Memory);
    let result = server_mem
        .orchestrate_loop_inner(
            LoopRequest {
                goal: "true".to_string(),
                worker: None,
                max_turns: None,
                max_wall_secs: None,
                no_learn: Some(true),
                max_remediation_attempts: None,
            },
            CancellationToken::new(),
            None,
        )
        .await;
    assert!(
        result.is_err(),
        "orchestrate.loop must be gated in memory mode"
    );
    let err = result.err().expect("expected error from mode gate");
    assert!(
        err.message.contains("orchestration") || err.message.contains("mode"),
        "error should mention orchestration gate: {}",
        err.message
    );

    // Orchestrate mode: `true` exits 0 immediately — goal already holds, 0 turns.
    let server_orch = MemoryServer::new(tempdir.path()).with_mode(artesian_core::Mode::Orchestrate);
    let response = server_orch
        .orchestrate_loop_inner(
            LoopRequest {
                goal: "true".to_string(),
                worker: None,
                max_turns: Some(5),
                max_wall_secs: None,
                no_learn: Some(true),
                max_remediation_attempts: None,
            },
            CancellationToken::new(),
            None,
        )
        .await
        .expect("orchestrate.loop should succeed when goal holds immediately")
        .0;
    assert_eq!(response.outcome, "success");
    assert_eq!(response.turns, 0);
    assert!(!response.run_log_path.is_empty());
}

/// `orchestrate.loop` runs to max-turns when the goal never holds.
/// Uses `orchestrate_loop_inner` so the test does not need a `Peer<RoleServer>`.
#[tokio::test]
async fn orchestrate_loop_reaches_max_turns_when_goal_never_holds() {
    let tempdir = TempDir::new("mcp-loop-max-turns");
    let server = MemoryServer::new(tempdir.path()).with_mode(artesian_core::Mode::Orchestrate);

    let quota = flume::quota::QuotaLoopConfig {
        reader: flume::quota::QuotaReadOptions {
            codex_home: Some(tempdir.path().join("no-codex")),
            claude_roots: Vec::new(),
        },
        ..flume::quota::QuotaLoopConfig::default()
    };
    let response = server
        .orchestrate_loop_inner_with_quota(
            LoopRequest {
                goal: "false".to_string(),
                worker: Some("true".to_string()),
                max_turns: Some(2),
                max_wall_secs: None,
                no_learn: Some(true),
                max_remediation_attempts: Some(0), // disable escalation so max-turns fires
            },
            CancellationToken::new(),
            None,
            quota,
        )
        .await
        .expect("orchestrate.loop should return a report even on max-turns")
        .0;

    assert_eq!(response.outcome, "max-turns");
    assert_eq!(response.turns, 2);
    assert!(
        response.run_log_path.ends_with(".jsonl"),
        "run_log_path should be a .jsonl file: {}",
        response.run_log_path
    );
}

/// `orchestrate_loop_inner` forwards the `on_progress` callback into `run_loop_core`.
/// This exercises that a client providing a progressToken would receive notifications.
#[tokio::test]
#[allow(clippy::type_complexity)]
async fn orchestrate_loop_inner_emits_progress_events() {
    use std::sync::atomic::{AtomicU32, Ordering};

    let tempdir = TempDir::new("mcp-loop-progress");
    let server = MemoryServer::new(tempdir.path()).with_mode(artesian_core::Mode::Orchestrate);

    let event_count = Arc::new(AtomicU32::new(0));
    let ec = Arc::clone(&event_count);
    // Use the concrete type so we do not need to import the flume crate directly.
    #[allow(clippy::type_complexity)]
    let on_progress: Option<Arc<dyn Fn(f64, Option<f64>, Option<String>) + Send + Sync>> = Some(
        Arc::new(move |_p: f64, _t: Option<f64>, _m: Option<String>| {
            ec.fetch_add(1, Ordering::Relaxed);
        }),
    );

    // `true` exits 0 immediately — goal already held, so 0 turns — but the initial verify
    // may or may not call on_progress depending on implementation. Use `false` + 1 turn
    // to guarantee at least one turn-start event.
    let quota = flume::quota::QuotaLoopConfig {
        reader: flume::quota::QuotaReadOptions {
            codex_home: Some(tempdir.path().join("no-codex")),
            claude_roots: Vec::new(),
        },
        ..flume::quota::QuotaLoopConfig::default()
    };
    let response = server
        .orchestrate_loop_inner_with_quota(
            LoopRequest {
                goal: "false".to_string(),
                worker: Some("true".to_string()),
                max_turns: Some(1),
                max_wall_secs: None,
                no_learn: Some(true),
                max_remediation_attempts: Some(0),
            },
            CancellationToken::new(),
            on_progress,
            quota,
        )
        .await
        .expect("should return a report")
        .0;

    assert_eq!(response.outcome, "max-turns");
    let count = event_count.load(Ordering::Relaxed);
    assert!(
        count >= 1,
        "expected at least 1 progress event (turn-start); got {count}"
    );
}

/// A pre-cancelled token stops the loop before any turn runs.
#[tokio::test]
async fn orchestrate_loop_inner_cancel_stops_loop() {
    let tempdir = TempDir::new("mcp-loop-cancel");
    let server = MemoryServer::new(tempdir.path()).with_mode(artesian_core::Mode::Orchestrate);

    let ct = CancellationToken::new();
    ct.cancel(); // already fired

    let response = server
        .orchestrate_loop_inner(
            LoopRequest {
                goal: "false".to_string(),
                worker: Some("sleep 60".to_string()),
                max_turns: Some(10),
                max_wall_secs: None,
                no_learn: Some(true),
                max_remediation_attempts: Some(0),
            },
            ct,
            None,
        )
        .await
        .expect("inner should return a report even when cancelled")
        .0;

    assert_eq!(
        response.outcome, "cancelled",
        "pre-cancelled token must yield outcome 'cancelled'"
    );
    assert_eq!(
        response.turns, 0,
        "no turns should run when already cancelled"
    );
}

// ── OCF cross-agent session continuity (end-to-end) ──────────────────────────────────────────

/// Full OCF cross-agent flow:
///
/// 1. Codex checkpoints a keyed session (user=u1, session=s1, task="DPT-4477 add dag_id/run_id")
///    with current_task, next_step, last_failed_check, and a session-scoped memory record.
/// 2. Claude resumes by task query "DPT-4477" via `memory.session.resume_by_task`.
/// 3. Assert the packet restores current_task/next_step/last_failed_check and the relevant memory.
/// 4. Assert `handed_off_from == "codex"` (proving the cross-agent identity is preserved).
/// 5. Non-matching query returns an error (clean miss).
/// 6. Exact-id handoff (`memory.session.resume`) still works.
#[tokio::test]
async fn ocf_cross_agent_session_continuity_end_to_end() {
    let tempdir = TempDir::new("mcp-ocf-e2e");
    let server = MemoryServer::new(tempdir.path());

    // Store a session-scoped memory that the resumed agent should see.
    server
        .memory_store(Parameters(StoreRequest {
            collection: None,
            concept_type: None,
            title: None,
            content: "dag_id and run_id must be propagated via XCom".to_string(),
            tags: Some(vec!["airflow".to_string(), "design".to_string()]),
            node_id: Some("node:dpt-4477-xcom".to_string()),
            relations: None,
            source: Some("DPT-4477".to_string()),
            author_id: None,
            confidence: Some(1.0),
            record_kind: None,
            evidence_ref: None,
            supersedes_id: None,
            scope: Some(artesian_mcp::ScopeRequest::Session),
            agent_id: Some("codex".to_string()),
            session_id: Some("s1".to_string()),
            task_id: Some("DPT-4477 add dag_id/run_id".to_string()),
            user_id: Some("u1".to_string()),
            project: None,
            infer_mode: None,
            auto_enrich: None,
            used_ids: None,

            state_key: None,
            memory_class: None,
            expires_at: None,
            event_start: None,
            event_end: None,
            event_precision: None,
            entity_refs: None,
        }))
        .await
        .expect("session-scoped memory should store");

    // Store a second memory so we can confirm relevance recall.
    server
        .memory_store(Parameters(StoreRequest {
            collection: None,
            concept_type: None,
            title: None,
            content: "backfill runs must not re-trigger the downstream sensor".to_string(),
            tags: Some(vec!["invariant".to_string()]),
            node_id: Some("node:dpt-4477-inv".to_string()),
            relations: None,
            source: Some("DPT-4477".to_string()),
            author_id: None,
            confidence: Some(1.0),
            record_kind: None,
            evidence_ref: None,
            supersedes_id: None,
            scope: None,
            agent_id: None,
            session_id: None,
            task_id: None,
            user_id: None,
            project: None,
            infer_mode: None,
            auto_enrich: None,
            used_ids: None,

            state_key: None,
            memory_class: None,
            expires_at: None,
            event_start: None,
            event_end: None,
            event_precision: None,
            entity_refs: None,
        }))
        .await
        .expect("invariant memory should store");

    // Codex checkpoints the keyed session.
    let checkpoint = server
        .memory_session_checkpoint(Parameters(SessionCheckpointRequest {
            collection: None,
            agent_id: "codex".to_string(),
            user_id: Some("u1".to_string()),
            session_id: Some("s1".to_string()),
            task_id: Some("DPT-4477 add dag_id/run_id".to_string()),
            current_task: Some("DPT-4477 add dag_id/run_id to Airflow operator".to_string()),
            next_step: Some("wire XCom push in execute() and add unit test".to_string()),
            plan_pointer: Some("docs/plan.md#step-3".to_string()),
            last_decisions: Some(vec![
                "use XCom over env vars for testability".to_string(),
                "scope to task-scope memory to avoid session bleed".to_string(),
            ]),
            goal: Some("DPT-4477 dag_id run_id XCom".to_string()),
            last_failed_check: Some(
                "mypy: Argument 1 to XCom.set has incompatible type".to_string(),
            ),
            limit: Some(8),
            tags_all: Vec::new(),
            tags_any: Vec::new(),
        }))
        .await
        .expect("codex checkpoint should succeed")
        .0;

    // Verify the checkpoint itself records the producer.
    assert_eq!(
        checkpoint.summary.handed_off_from.as_deref(),
        Some("codex"),
        "checkpoint summary should record codex as producer"
    );
    assert_eq!(
        checkpoint.packet["session"]["handed_off_from"], "codex",
        "checkpoint packet session block should record codex"
    );

    // Claude resumes by task query "DPT-4477" — no session_id needed.
    let resumed = server
        .memory_session_resume_by_task(Parameters(SessionResumeByTaskRequest {
            collection: None,
            task_query: "DPT-4477".to_string(),
            user_id: Some("u1".to_string()),
        }))
        .await
        .expect("resume_by_task should match DPT-4477")
        .0;

    // The matched session should be the one Codex checkpointed.
    assert!(
        resumed.matched_task_id.contains("DPT-4477"),
        "matched_task_id should contain DPT-4477, got: {}",
        resumed.matched_task_id
    );

    // Cross-agent identity: handed_off_from == "codex".
    assert_eq!(
        resumed.packet["session"]["handed_off_from"], "codex",
        "resumed packet should show handed_off_from=codex (cross-agent proof)"
    );

    // The working state should contain current_task and next_step.
    let state = resumed.packet["restored_working_state"]
        .as_str()
        .expect("restored_working_state should be a string");
    assert!(
        state.contains("DPT-4477 add dag_id/run_id to Airflow operator"),
        "current_task missing from restored state: {state}"
    );
    assert!(
        state.contains("wire XCom push in execute()"),
        "next_step missing from restored state: {state}"
    );

    // last_failed_check must survive the handoff.
    assert_eq!(
        resumed.packet["last_failed_check"], "mypy: Argument 1 to XCom.set has incompatible type",
        "last_failed_check should survive the handoff"
    );

    // The session-scoped memory (stored by codex) must appear in the restored state.
    assert!(
        state.contains("dag_id and run_id must be propagated via XCom"),
        "session-scoped memory should appear in restored state: {state}"
    );

    // Non-matching query must return an error (clean miss).
    let miss = server
        .memory_session_resume_by_task(Parameters(SessionResumeByTaskRequest {
            collection: None,
            task_query: "NONEXISTENT-9999".to_string(),
            user_id: Some("u1".to_string()),
        }))
        .await;
    assert!(
        miss.is_err(),
        "non-matching query should return an error, not a session"
    );

    // Exact-id handoff via the original memory.session.resume must still work.
    let exact_resumed = server
        .memory_session_resume(Parameters(SessionResumeRequest {
            collection: None,
            session_id: Some("s1".to_string()),
            user_id: Some("u1".to_string()),
            task_id: Some("DPT-4477 add dag_id/run_id".to_string()),
        }))
        .await
        .expect("exact-id resume should succeed")
        .0;
    assert_eq!(
        exact_resumed.packet["session"]["handed_off_from"], "codex",
        "exact-id resume should also show handed_off_from=codex"
    );
    let exact_state = exact_resumed.packet["restored_working_state"]
        .as_str()
        .expect("exact resume state should be a string");
    assert!(
        exact_state.contains("DPT-4477 add dag_id/run_id to Airflow operator"),
        "exact-id resume should restore current_task: {exact_state}"
    );
}

/// Governed skill-memory: `memory.learn` + `memory.skills`.
///
/// Verifies:
/// - `memory.learn` commits a skill record tagged `skill` with the right title, content,
///   and provenance (`source`).
/// - `memory.skills` lists all skills with title, access_count, source, last_access.
/// - Re-learning the same title+content is idempotent (same node_id, no duplicate).
/// - A learned skill is retrievable via `memory.find` (confirms tag + content indexing).
/// - `memory.skills` with `by_usage=true` orders skills by access_count descending
///   after the fire-and-forget access write settles.
#[tokio::test]
async fn memory_learn_and_skills_list() {
    let tempdir = TempDir::new("mcp-learn");
    let server = MemoryServer::new(tempdir.path());

    // ── learn AlphaSkill ────────────────────────────────────────────────────
    let alpha = server
        .memory_learn(Parameters(LearnRequest {
            collection: None,
            title: "AlphaSkill".to_string(),
            content: "Use alpha pattern for optimal throughput".to_string(),
            sources: Some(vec!["docs/alpha.md".to_string()]),
            tags: Some(vec!["performance".to_string()]),
            procedure: None,
        }))
        .await
        .expect("learn AlphaSkill should succeed")
        .0;

    assert!(
        alpha.node_id.starts_with("skill:"),
        "node_id should have skill: prefix; got {}",
        alpha.node_id
    );

    // ── idempotency: same title+content → same node_id, no duplicate ────────
    let alpha_again = server
        .memory_learn(Parameters(LearnRequest {
            collection: None,
            title: "AlphaSkill".to_string(),
            content: "Use alpha pattern for optimal throughput".to_string(),
            sources: Some(vec!["docs/alpha.md".to_string()]),
            tags: Some(vec!["performance".to_string()]),
            procedure: None,
        }))
        .await
        .expect("re-learn should succeed")
        .0;

    assert_eq!(
        alpha.node_id, alpha_again.node_id,
        "re-learning identical title+content must return the same node_id"
    );

    // ── learn BetaSkill (no sources → falls back to artesian-learn) ─────────
    let _beta = server
        .memory_learn(Parameters(LearnRequest {
            collection: None,
            title: "BetaSkill".to_string(),
            content: "Use beta pattern for low latency".to_string(),
            sources: None,
            tags: None,
            procedure: None,
        }))
        .await
        .expect("learn BetaSkill should succeed")
        .0;

    // ── skills list: both skills appear with expected fields ─────────────────
    let skills = server
        .memory_skills(Parameters(SkillsRequest {
            collection: None,
            limit: Some(10),
            by_usage: Some(false),
        }))
        .await
        .expect("memory.skills should succeed")
        .0;

    assert_eq!(
        skills.skills.len(),
        2,
        "should list exactly 2 skills; got {:?}",
        skills
            .skills
            .iter()
            .map(|s| s.node_id.as_str())
            .collect::<Vec<_>>()
    );

    let alpha_hit = skills
        .skills
        .iter()
        .find(|s| s.title.as_deref() == Some("AlphaSkill"))
        .expect("AlphaSkill should appear in skills list");
    assert_eq!(
        alpha_hit.source.as_deref(),
        Some("docs/alpha.md"),
        "AlphaSkill provenance should be docs/alpha.md"
    );
    assert!(
        alpha_hit.content.contains("alpha pattern"),
        "AlphaSkill content should include body text"
    );
    assert!(
        alpha_hit.content.starts_with("# AlphaSkill"),
        "AlphaSkill content should start with title heading"
    );

    let beta_hit = skills
        .skills
        .iter()
        .find(|s| s.title.as_deref() == Some("BetaSkill"))
        .expect("BetaSkill should appear in skills list");
    assert_eq!(
        beta_hit.source.as_deref(),
        Some("artesian-learn"),
        "BetaSkill with no sources should fall back to artesian-learn"
    );

    // ── skill retrieval: AlphaSkill is reachable via memory.find ───────────
    // Pin to AlphaSkill's node_id so the query is exact and BetaSkill is excluded.
    let found = server
        .memory_find(Parameters(FindRequest {
            mode: None,
            record_kind: None,
            collection: None,
            tags_all: Vec::new(),
            tags_any: Vec::new(),
            query: Some("alpha pattern".to_string()),
            limit: Some(5),
            node_id: Some(alpha.node_id.clone()),
            node_ids: None,
            sort_by: None,
            include_archived: None,
            include_retracted: None,
            track_access: None,
            with_annotations: None,
            compact: None,
            max_chars: None,
            used_ids: None,
            expand: None,
            scope: None,
            agent_id: None,
            session_id: None,
            task_id: None,
            user_id: None,
            project: None,

            latest_only: None,
            include_history: None,
        }))
        .await
        .expect("find should succeed")
        .0;

    assert!(
        found.hits.iter().any(|h| h.node_id == alpha.node_id),
        "AlphaSkill should be retrievable via memory.find with its node_id; got hits: {:?}",
        found
            .hits
            .iter()
            .map(|h| h.node_id.as_str())
            .collect::<Vec<_>>()
    );

    // ── skills list: both skills appear with expected fields ─────────────────
    let skills = server
        .memory_skills(Parameters(SkillsRequest {
            collection: None,
            limit: Some(10),
            by_usage: Some(false),
        }))
        .await
        .expect("memory.skills should succeed")
        .0;

    assert_eq!(
        skills.skills.len(),
        2,
        "should list exactly 2 skills; got {:?}",
        skills
            .skills
            .iter()
            .map(|s| s.node_id.as_str())
            .collect::<Vec<_>>()
    );

    let alpha_hit = skills
        .skills
        .iter()
        .find(|s| s.title.as_deref() == Some("AlphaSkill"))
        .expect("AlphaSkill should appear in skills list");
    assert_eq!(
        alpha_hit.source.as_deref(),
        Some("docs/alpha.md"),
        "AlphaSkill provenance should be docs/alpha.md"
    );
    assert!(
        alpha_hit.content.contains("alpha pattern"),
        "AlphaSkill content should include body text"
    );
    assert!(
        alpha_hit.content.starts_with("# AlphaSkill"),
        "AlphaSkill content should start with title heading"
    );

    let beta_hit = skills
        .skills
        .iter()
        .find(|s| s.title.as_deref() == Some("BetaSkill"))
        .expect("BetaSkill should appear in skills list");
    assert_eq!(
        beta_hit.source.as_deref(),
        Some("artesian-learn"),
        "BetaSkill with no sources should fall back to artesian-learn"
    );

    // ── memory.skills by_usage=true: flag accepted, both skills returned ─────
    // Fire-and-forget access_count writes from find calls above are ephemeral within
    // an integration test (the spawned tokio tasks may not settle before the next call).
    // The access_count sort contract is tested in aquifer/tests/access_tracking.rs where
    // the backend is driven directly. Here we only verify the flag is wired end-to-end.
    let skills_by_usage = server
        .memory_skills(Parameters(SkillsRequest {
            collection: None,
            limit: Some(10),
            by_usage: Some(true),
        }))
        .await
        .expect("memory.skills by_usage should succeed")
        .0;

    assert_eq!(
        skills_by_usage.skills.len(),
        2,
        "by_usage list should contain both skills"
    );
    assert!(
        skills_by_usage
            .skills
            .iter()
            .any(|s| s.title.as_deref() == Some("AlphaSkill")),
        "by_usage list should include AlphaSkill"
    );
    assert!(
        skills_by_usage
            .skills
            .iter()
            .any(|s| s.title.as_deref() == Some("BetaSkill")),
        "by_usage list should include BetaSkill"
    );
    // All returned skills carry the usage field (even when zero).
    for skill in &skills_by_usage.skills {
        let _ = skill.access_count; // field must be present (u32, always serialized)
    }
}

#[tokio::test]
async fn memory_skill_replay_previews_and_refuses_execution_by_default() {
    let tempdir = TempDir::new("mcp-skill-replay");
    let mut config = artesian_core::ArtesianConfig::memory_files(
        tempdir.path().display().to_string(),
        Vec::new(),
    )
    .memory;
    config.track_savings = false;
    let server = MemoryServer::from_config(&config).expect("server should open");

    server
        .memory_learn(Parameters(LearnRequest {
            collection: None,
            title: "ReplaySkill".to_string(),
            content: "Replay this guarded procedure".to_string(),
            sources: None,
            tags: None,
            procedure: Some(vec![SkillProcedureStep {
                run: "echo mcp-replayed".to_string(),
                guard: Some("true".to_string()),
            }]),
        }))
        .await
        .expect("learn should succeed");

    let skills = server
        .memory_skills(Parameters(SkillsRequest {
            collection: None,
            limit: Some(10),
            by_usage: Some(false),
        }))
        .await
        .expect("skills should succeed")
        .0;
    let replay_skill = skills
        .skills
        .iter()
        .find(|skill| skill.title.as_deref() == Some("ReplaySkill"))
        .expect("ReplaySkill should be listed");
    assert_eq!(
        replay_skill.procedure.as_ref().map(Vec::len),
        Some(1),
        "procedure should be visible in memory.skills"
    );

    let dry_run = server
        .memory_skill_replay(Parameters(SkillReplayRequest {
            collection: None,
            title: "ReplaySkill".to_string(),
            execute: None,
        }))
        .await
        .expect("dry-run replay should succeed")
        .0;
    assert_eq!(dry_run.status, "dry-run");
    assert_eq!(dry_run.steps[0].guard_status, "not-run");
    assert_eq!(dry_run.steps[0].run_status, "not-run");

    let Err(error) = server
        .memory_skill_replay(Parameters(SkillReplayRequest {
            collection: None,
            title: "ReplaySkill".to_string(),
            execute: Some(true),
        }))
        .await
    else {
        panic!("MCP execution is disabled by default");
    };
    assert!(error.message.contains("execute=false to preview"));
}

#[tokio::test]
async fn isolation_policy_enforced_fail_closed_across_tools() {
    use serde_json::json;

    let tempdir = TempDir::new("mcp-isolation-policy");
    let config = artesian_core::ArtesianConfig::from_toml(&format!(
        r#"
mode = "memory"
agents = []
[memory]
backend = "files"
root = "{}"
collection = "tenant-store"
project = "agent-x"
require_user_id = true
require_tags_prefix = ["ring:", "owner:"]
"#,
        tempdir.path().display()
    ))
    .expect("parse isolated config");
    let server = MemoryServer::new(tempdir.path()).with_runtime_config(&config);

    // Missing user_id fails closed across recall, write, history, revise, tags, context, checkpoint.
    assert!(
        server
            .memory_store(Parameters(
                serde_json::from_value(json!({
                    "node_id": "card:1",
                    "content": "isolated body",
                    "tags": ["ring:private", "owner:user-1"]
                }))
                .unwrap(),
            ))
            .await
            .is_err()
    );
    assert!(
        server
            .memory_find(Parameters(
                serde_json::from_value(json!({
                    "tags_all": ["ring:private", "owner:user-1"]
                }))
                .unwrap(),
            ))
            .await
            .is_err()
    );
    assert!(
        server
            .memory_context(Parameters(
                serde_json::from_value(json!({
                    "query": "isolated",
                    "tags_all": ["ring:private", "owner:user-1"]
                }))
                .unwrap(),
            ))
            .await
            .is_err()
    );
    assert!(
        server
            .memory_tags(Parameters(serde_json::from_value(json!({})).unwrap(),))
            .await
            .is_err()
    );
    assert!(
        server
            .memory_history(Parameters(
                serde_json::from_value(json!({
                    "node_id": "card:1",
                    "tags_all": ["ring:private", "owner:user-1"]
                }))
                .unwrap(),
            ))
            .await
            .is_err()
    );
    assert!(
        server
            .memory_session_checkpoint(Parameters(
                serde_json::from_value(json!({
                    "agent_id": "worker-a",
                    "tags_all": ["ring:private", "owner:user-1"]
                }))
                .unwrap(),
            ))
            .await
            .is_err()
    );

    // Providing user_id without required tag prefix fails closed on find/store/history/revise.
    assert!(
        server
            .memory_store(Parameters(
                serde_json::from_value(json!({
                    "node_id": "card:1",
                    "user_id": "user-1",
                    "content": "isolated body",
                    "tags": ["ring:private"]
                }))
                .unwrap(),
            ))
            .await
            .is_err()
    );
    assert!(
        server
            .memory_find(Parameters(
                serde_json::from_value(json!({
                    "user_id": "user-1",
                    "node_id": "card:1",
                    "tags_all": ["ring:private"]
                }))
                .unwrap(),
            ))
            .await
            .is_err()
    );

    // Properly scoped call with user_id + required prefixes succeeds.
    let stored = server
        .memory_store(Parameters(
            serde_json::from_value(json!({
                "node_id": "card:1",
                "user_id": "user-1",
                "content": "isolated body",
                "tags": ["ring:private", "owner:user-1"]
            }))
            .unwrap(),
        ))
        .await
        .expect("store with valid isolation should succeed")
        .0;
    assert_eq!(stored.node_id, "card:1");

    // Attempting to strip a required prefix tag in memory.revise fails closed.
    let strip_err = server
        .memory_revise(Parameters(
            serde_json::from_value(json!({
                "node_id": "card:1",
                "user_id": "user-1",
                "tags_all": ["ring:private", "owner:user-1"],
                "expected_generation_id": stored.id,
                "request_id": "strip-prefix",
                "remove_tags": ["owner:user-1"]
            }))
            .unwrap(),
        ))
        .await
        .err()
        .expect("stripping required tag prefix must fail closed");
    assert!(
        strip_err
            .message
            .contains("forbids removing required tag prefix")
    );
}

#[tokio::test]
async fn memory_find_filter_only_batch_and_compact_history_revise_flow() {
    use serde_json::json;

    let tempdir = TempDir::new("mcp-efficiency-flow");
    let server = MemoryServer::new(tempdir.path());

    for (node_id, content, tag) in [
        ("card:one", "Alpha identity card", "day:2026-12-17"),
        ("card:two", "Beta phenotype card", "day:2026-12-18"),
    ] {
        server
            .memory_store(Parameters(
                serde_json::from_value(json!({
                    "node_id": node_id,
                    "project": "agent-space",
                    "user_id": "owner-a",
                    "content": content,
                    "tags": ["ring:private", tag]
                }))
                .unwrap(),
            ))
            .await
            .unwrap();
    }

    // Filter-only memory.find without `query` + batch `node_ids` + FindHit generation_id/ownership.
    let batch = server
        .memory_find(Parameters(
            serde_json::from_value(json!({
                "project": "agent-space",
                "user_id": "owner-a",
                "node_ids": ["card:one", "card:two"],
                "tags_all": ["ring:private"],
                "sort_by": "created-desc"
            }))
            .unwrap(),
        ))
        .await
        .expect("filter-only batch find should succeed")
        .0;
    assert_eq!(batch.hits.len(), 2);
    let one = batch
        .hits
        .iter()
        .find(|hit| hit.node_id == "card:one")
        .expect("card:one hit");
    assert_eq!(one.generation_id, one.id);
    assert_eq!(one.ownership.project.as_deref(), Some("agent-space"));
    assert_eq!(one.ownership.user_id.as_deref(), Some("owner-a"));
    assert!(!one.created_at.is_empty());

    // Revise using FindHit.generation_id directly (no extra memory.history round-trip) + metadata update + tags_all guard.
    let revised = server
        .memory_revise(Parameters(
            serde_json::from_value(json!({
                "node_id": "card:one",
                "project": "agent-space",
                "user_id": "owner-a",
                "tags_all": ["ring:private"],
                "expected_generation_id": one.generation_id,
                "request_id": "update-tags-and-body",
                "content": "Alpha identity card v2",
                "add_tags": ["pinned"],
                "title": "Alpha Card"
            }))
            .unwrap(),
        ))
        .await
        .expect("revise using FindHit.generation_id should succeed")
        .0;

    // Compact history omits body content while preserving generation_id & tags.
    let compact = server
        .memory_history(Parameters(
            serde_json::from_value(json!({
                "node_id": "card:one",
                "project": "agent-space",
                "user_id": "owner-a",
                "tags_all": ["ring:private"],
                "compact": true
            }))
            .unwrap(),
        ))
        .await
        .expect("compact history with matching guard should succeed")
        .0;
    assert_eq!(compact.versions.len(), 2);
    assert_eq!(compact.versions[0]["generation_id"], revised.generation_id);
    assert!(compact.versions[0]["body"].get("content").is_none());

    // Second find returns the new generation_id matching revised.generation_id.
    let after = server
        .memory_find(Parameters(
            serde_json::from_value(json!({
                "project": "agent-space",
                "user_id": "owner-a",
                "node_id": "card:one",
                "tags_all": ["ring:private"]
            }))
            .unwrap(),
        ))
        .await
        .unwrap()
        .0;
    assert_eq!(after.hits.len(), 1);
    assert_eq!(after.hits[0].generation_id, revised.generation_id);
}

#[tokio::test]
async fn memory_find_excludes_session_checkpoints_by_default() {
    let tempdir = TempDir::new("mcp-find-excludes-sessions");
    let server = MemoryServer::new(tempdir.path());

    server
        .memory_store(Parameters(StoreRequest {
            collection: None,
            concept_type: None,
            title: None,
            content: "Cloud benchmark query precedent uses SELECT grant".to_string(),
            tags: Some(vec!["precedent".to_string()]),
            node_id: Some("node:bench-precedent".to_string()),
            relations: None,
            source: None,
            author_id: None,
            confidence: None,
            record_kind: None,
            evidence_ref: None,
            supersedes_id: None,
            scope: None,
            agent_id: None,
            session_id: None,
            task_id: None,
            user_id: None,
            project: Some("demo-analytics".to_string()),
            infer_mode: None,
            auto_enrich: None,
            used_ids: None,

            state_key: None,
            memory_class: None,
            expires_at: None,
            event_start: None,
            event_end: None,
            event_precision: None,
            entity_refs: None,
        }))
        .await
        .expect("durable fact should store");

    server
        .memory_session_checkpoint(Parameters(SessionCheckpointRequest {
            collection: None,
            agent_id: "pi:coordinator".to_string(),
            session_id: Some("sess-bench".to_string()),
            user_id: Some("default".to_string()),
            task_id: Some("default".to_string()),
            current_task: Some("Cloud benchmark query precedent uses SELECT grant".to_string()),
            next_step: Some("Wait for benchmark receipt".to_string()),
            plan_pointer: None,
            last_decisions: None,
            goal: None,
            last_failed_check: None,
            limit: Some(5),
            tags_all: Vec::new(),
            tags_any: Vec::new(),
        }))
        .await
        .expect("session checkpoint should store");

    // Default memory.find must exclude artesian-session checkpoints.
    let default_hits = server
        .memory_find(Parameters(
            serde_json::from_value(serde_json::json!({
                "query": "Cloud benchmark query precedent",
                "project": "demo-analytics",
                "limit": 5
            }))
            .unwrap(),
        ))
        .await
        .expect("default find should succeed")
        .0
        .hits;
    assert!(
        default_hits
            .iter()
            .any(|h| h.node_id == "node:bench-precedent"),
        "expected durable node hit"
    );
    assert!(
        default_hits
            .iter()
            .all(|h| !h.node_id.starts_with("session:")),
        "default find must exclude session checkpoints, got: {:?}",
        default_hits.iter().map(|h| &h.node_id).collect::<Vec<_>>()
    );

    // Explicit scope=session still returns the checkpoint.
    let by_scope = server
        .memory_find(Parameters(
            serde_json::from_value(serde_json::json!({
                "query": "Cloud benchmark query precedent",
                "scope": "session",
                "limit": 5
            }))
            .unwrap(),
        ))
        .await
        .expect("session-scoped find should succeed")
        .0
        .hits;
    assert!(
        by_scope.iter().any(|h| h.node_id.starts_with("session:")),
        "scope=session must return session checkpoint"
    );

    // Explicit tags_all=["artesian-session"] still returns the checkpoint.
    let by_tag = server
        .memory_find(Parameters(
            serde_json::from_value(serde_json::json!({
                "query": "Cloud benchmark query precedent",
                "tags_all": ["artesian-session"],
                "limit": 5
            }))
            .unwrap(),
        ))
        .await
        .expect("tag-scoped find should succeed")
        .0
        .hits;
    assert!(
        by_tag.iter().any(|h| h.node_id.starts_with("session:")),
        "tags_all=artesian-session must return session checkpoint"
    );
}

#[tokio::test]
async fn v06_lifecycle_link_guards_timeline_and_provenance_work() {
    let dir = std::env::temp_dir().join(format!(
        "artesian-v06-lifecycle-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("mkdir");
    let server = MemoryServer::new(&dir);

    let first = server
        .memory_store(Parameters(
            serde_json::from_value(serde_json::json!({
                "content": "Primary architectural invariant for Mac Studio Qdrant server mode.",
                "node_id": "inv-qdrant",
                "tags": ["invariant", "infra"]
            }))
            .unwrap(),
        ))
        .await
        .expect("store invariant")
        .0;
    assert_eq!(first.node_id, "inv-qdrant");

    // Provenance must be stamped server-side even without initialize clientInfo.
    let raw_node = server
        .memory_find(Parameters(
            serde_json::from_value(serde_json::json!({
                "node_id": "inv-qdrant",
                "track_access": false
            }))
            .unwrap(),
        ))
        .await
        .expect("ro find")
        .0;
    assert_eq!(raw_node.hits.len(), 1);
    assert!(raw_node.hits[0].content.contains("Qdrant server mode"));

    let second = server
        .memory_store(Parameters(
            serde_json::from_value(serde_json::json!({
                "content": "Follow-up operational note linked to the Qdrant server invariant.",
                "node_id": "ops-note",
                "tags": ["ops"]
            }))
            .unwrap(),
        ))
        .await
        .expect("store note")
        .0;
    assert_eq!(second.node_id, "ops-note");

    // Degraded text warning surfaces on store.
    let degraded = server
        .memory_store(Parameters(
            serde_json::from_value(serde_json::json!({
                "content": "ThisisalongcollapsedparagraphwheremanyEnglishwordsgotgluedtogetherwithoutanyspacesaftercopyingfromaPDFdocument",
                "node_id": "bad-text"
            }))
            .unwrap(),
        ))
        .await
        .expect("warn mode still stores")
        .0;
    assert!(!degraded.warnings.is_empty());

    // Direct record-to-record link.
    let linked = server
        .memory_link(Parameters(
            serde_json::from_value(serde_json::json!({
                "from_node_id": "ops-note",
                "predicate": "extends",
                "to_node_id": "inv-qdrant"
            }))
            .unwrap(),
        ))
        .await
        .expect("link")
        .0;
    assert_eq!(linked.node_id, "ops-note");
    assert!(!linked.relations.is_empty());

    // mark_used increments useful_count.
    let used = server
        .memory_mark_used(Parameters(
            serde_json::from_value(serde_json::json!({
                "node_id": "ops-note"
            }))
            .unwrap(),
        ))
        .await
        .expect("mark_used")
        .0;
    assert!(used.useful_count >= 1);

    // timeline returns chronological entries without failing on empty text.
    let timeline = server
        .memory_timeline(Parameters(
            serde_json::from_value(serde_json::json!({
                "limit": 10
            }))
            .unwrap(),
        ))
        .await
        .expect("timeline")
        .0;
    assert!(timeline.hits.len() >= 2);

    // upkeep status is read-only and reports configured state.
    let upkeep = server
        .memory_upkeep_status(Parameters(Default::default()))
        .await
        .expect("upkeep status")
        .0;
    assert!(!upkeep.enabled);

    // Invariant guard blocks unconfirmed retract.
    assert!(
        server
            .memory_retract(Parameters(
                serde_json::from_value(serde_json::json!({
                    "node_id": "inv-qdrant",
                    "reason": "test guard"
                }))
                .unwrap(),
            ))
            .await
            .is_err()
    );

    // Confirmed retract succeeds and hides node from default find unless include_retracted=true.
    let retracted = server
        .memory_retract(Parameters(
            serde_json::from_value(serde_json::json!({
                "node_id": "inv-qdrant",
                "reason": "superseded in test",
                "confirm": true
            }))
            .unwrap(),
        ))
        .await
        .expect("confirmed retract")
        .0;
    assert_eq!(retracted.state, "retracted");

    let hidden = server
        .memory_find(Parameters(
            serde_json::from_value(serde_json::json!({
                "query": "Qdrant server mode",
                "track_access": false
            }))
            .unwrap(),
        ))
        .await
        .expect("default find")
        .0;
    assert!(!hidden.hits.iter().any(|h| h.node_id == "inv-qdrant"));

    let visible = server
        .memory_find(Parameters(
            serde_json::from_value(serde_json::json!({
                "query": "Qdrant server mode",
                "include_retracted": true,
                "track_access": false
            }))
            .unwrap(),
        ))
        .await
        .expect("include_retracted find")
        .0;
    assert!(visible.hits.iter().any(|h| h.node_id == "inv-qdrant"));

    // Forget is disabled by default (`allow_forget = false`).
    assert!(
        server
            .memory_forget(Parameters(
                serde_json::from_value(serde_json::json!({
                    "node_id": "bad-text",
                    "reason": "cleanup",
                    "confirm": true
                }))
                .unwrap(),
            ))
            .await
            .is_err()
    );

    // With allow_forget explicitly enabled, unconfirmed forget still fails and confirmed succeeds.
    let toml = format!(
        "mode = \"memory\"\nagents = []\n[memory]\nbackend = \"files\"\nroot = {:?}\ncollection = \"test\"\n[memory.guards]\nallow_forget = true\n",
        dir.display().to_string()
    );
    let cfg = artesian_core::ArtesianConfig::from_toml(&toml)
        .expect("parse cfg")
        .memory;
    let forget_server = MemoryServer::with_backend(Arc::new(
        FilesBackend::new(&dir).with_eviction_log_path(dir.join("eviction.jsonl")),
    ))
    .with_guards(cfg.guards);
    assert!(
        forget_server
            .memory_forget(Parameters(
                serde_json::from_value(serde_json::json!({
                    "node_id": "bad-text",
                    "reason": "cleanup"
                }))
                .unwrap(),
            ))
            .await
            .is_err()
    );
    // Revision-managed nodes created by memory.store cannot be hard-forgotten yet (Astra P0 #2).
    let managed_err = forget_server
        .memory_forget(Parameters(
            serde_json::from_value(serde_json::json!({
                "node_id": "bad-text",
                "reason": "cleanup",
                "confirm": true
            }))
            .unwrap(),
        ))
        .await
        .err()
        .expect("managed forget must be rejected");
    assert!(managed_err.message.contains("memory.retract"));

    // An unmanaged legacy record stored directly on the FilesBackend can be forgotten cleanly.
    let mut legacy = aquifer::StoreMemory::atom("Legacy unmanaged record for forget test.");
    legacy.node_id = Some("legacy-forget".to_string());
    FilesBackend::new(&dir)
        .store(legacy)
        .await
        .expect("store legacy");
    let forgot = forget_server
        .memory_forget(Parameters(
            serde_json::from_value(serde_json::json!({
                "node_id": "legacy-forget",
                "reason": "cleanup",
                "confirm": true
            }))
            .unwrap(),
        ))
        .await
        .expect("confirmed forget on unmanaged node")
        .0;
    assert_eq!(forgot.deleted_points, 1);

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn v06_mcp_tenant_isolation_and_timeline_bounds() {
    let dir = TempDir::new("v06-tenant-isolation");
    let toml = format!(
        "mode = \"memory\"\nagents = []\n[memory]\nbackend = \"files\"\nroot = {:?}\ncollection = \"test\"\nrequire_user_id = true\nrequire_tags_prefix = [\"tenant:\"]\n[memory.guards]\nallow_forget = true\n",
        dir.path().display().to_string()
    );
    let cfg = artesian_core::ArtesianConfig::from_toml(&toml)
        .expect("parse cfg")
        .memory;
    let server = MemoryServer::from_config(&cfg).expect("isolated server");

    // Store two distinct nodes owned by tenant alice vs tenant bob.
    server
        .memory_store(Parameters(
            serde_json::from_value(serde_json::json!({
                "content": "Alice private preference note.",
                "node_id": "alice-note",
                "user_id": "alice",
                "tags": ["tenant:alice"]
            }))
            .unwrap(),
        ))
        .await
        .expect("store alice");
    server
        .memory_store(Parameters(
            serde_json::from_value(serde_json::json!({
                "content": "Bob private preference note.",
                "node_id": "bob-note",
                "user_id": "bob",
                "tags": ["tenant:bob"]
            }))
            .unwrap(),
        ))
        .await
        .expect("store bob");

    // Missing user_id is rejected on every new tool.
    assert!(
        server
            .memory_timeline(Parameters(
                serde_json::from_value(serde_json::json!({})).unwrap()
            ))
            .await
            .is_err()
    );
    assert!(
        server
            .memory_mark_used(Parameters(
                serde_json::from_value(serde_json::json!({ "node_id": "alice-note" })).unwrap()
            ))
            .await
            .is_err()
    );
    assert!(
        server
            .memory_retract(Parameters(
                serde_json::from_value(serde_json::json!({ "node_id": "alice-note" })).unwrap()
            ))
            .await
            .is_err()
    );
    assert!(
        server
            .memory_forget(Parameters(
                serde_json::from_value(serde_json::json!({
                    "node_id": "alice-note",
                    "reason": "test",
                    "confirm": true
                }))
                .unwrap()
            ))
            .await
            .is_err()
    );
    assert!(
        server
            .memory_link(Parameters(
                serde_json::from_value(serde_json::json!({
                    "from_node_id": "alice-note",
                    "predicate": "corroborates",
                    "to_node_id": "bob-note"
                }))
                .unwrap()
            ))
            .await
            .is_err()
    );

    // Cross-tenant mutations are rejected even when caller supplies their own user_id.
    assert!(
        server
            .memory_forget(Parameters(
                serde_json::from_value(serde_json::json!({
                    "node_id": "bob-note",
                    "user_id": "alice",
                    "reason": "cross-tenant",
                    "confirm": true
                }))
                .unwrap()
            ))
            .await
            .is_err()
    );
    assert!(
        server
            .memory_link(Parameters(
                serde_json::from_value(serde_json::json!({
                    "from_node_id": "alice-note",
                    "predicate": "corroborates",
                    "to_node_id": "bob-note",
                    "user_id": "alice"
                }))
                .unwrap()
            ))
            .await
            .is_err()
    );

    // Inverted timeline window is rejected.
    assert!(
        server
            .memory_timeline(Parameters(
                serde_json::from_value(serde_json::json!({
                    "user_id": "alice",
                    "since": "2026-12-20T00:00:00Z",
                    "until": "2026-12-01T00:00:00Z"
                }))
                .unwrap()
            ))
            .await
            .is_err()
    );

    // Valid scoped timeline sees only alice's note.
    let tl = server
        .memory_timeline(Parameters(
            serde_json::from_value(serde_json::json!({
                "user_id": "alice",
                "limit": 10
            }))
            .unwrap(),
        ))
        .await
        .expect("alice timeline")
        .0;
    assert_eq!(tl.hits.len(), 1);
    assert_eq!(tl.hits[0].node_id, "alice-note");
}

#[test]
fn piggyback_used_ids_compact_find_and_attribution_update_telemetry_v2() {
    use std::io::{BufRead, BufReader, Write};
    use std::process::{Command, Stdio};

    let temp = TempDir::new("mcp-piggyback-telemetry");
    let stats_dir = temp.join("stats");
    let mut child = Command::new(env!("CARGO_BIN_EXE_artesian-mcp"))
        .current_dir(temp.path())
        .env("ARTESIAN_STATS_DIR", &stats_dir)
        .env("ARTESIAN_MCP_LOG", temp.join("mcp.log"))
        .env_remove("ARTESIAN_HARNESS")
        .env_remove("ARTESIAN_AGENT_ID")
        .env_remove("ARTESIAN_AUTHOR_ID")
        .env_remove("ORCA_BOT_NAME")
        .env("CODEX_THREAD_ID", "thread-test-123")
        .env("USER", "tester")
        .args([
            "--plugin-memory",
            "--plugin-toolset",
            "core",
            "--root",
            "memory",
            "--project",
            "proj-alpha",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn artesian-mcp");

    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());
    let mut next_id = 0u64;
    // Omit client name to verify CODEX_THREAD_ID fallback populates harness & agent_id.
    let mut send = |method: &str, params: serde_json::Value| -> serde_json::Value {
        next_id += 1;
        let req = serde_json::json!({
            "jsonrpc": "2.0",
            "id": next_id,
            "method": method,
            "params": params,
        });
        writeln!(stdin, "{req}").unwrap();
        stdin.flush().unwrap();
        let mut line = String::new();
        stdout.read_line(&mut line).unwrap();
        serde_json::from_str(&line).expect("jsonrpc response")
    };
    send(
        "initialize",
        serde_json::json!({
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": { "name": "", "version": "0.1" }
        }),
    );
    drop(send);
    writeln!(
        stdin,
        "{}",
        serde_json::json!({"jsonrpc": "2.0", "method": "notifications/initialized"})
    )
    .unwrap();
    stdin.flush().unwrap();

    let mut call_tool = |name: &str, args: serde_json::Value| -> serde_json::Value {
        next_id += 1;
        let req = serde_json::json!({
            "jsonrpc": "2.0",
            "id": next_id,
            "method": "tools/call",
            "params": { "name": name, "arguments": args },
        });
        writeln!(stdin, "{req}").unwrap();
        stdin.flush().unwrap();
        let mut line = String::new();
        stdout.read_line(&mut line).unwrap();
        let resp: serde_json::Value = serde_json::from_str(&line).expect("jsonrpc response");
        assert!(resp.get("error").is_none(), "{name} error: {resp}");
        let result = &resp["result"];
        assert_ne!(
            result["isError"].as_bool(),
            Some(true),
            "{name} tool error: {result}"
        );
        let text = result["content"][0]["text"].as_str().unwrap();
        serde_json::from_str(text).expect("tool json payload")
    };

    // 1. Store seed node with long content; verify agent_id/author_id inferred.
    let long_body = "Durable architecture decision: ".repeat(16) + "keep core toolset at 8 tools.";
    let stored = call_tool(
        "memory.store",
        serde_json::json!({
            "node_id": "node:seed-used",
            "content": long_body,
            "project": "proj-alpha",
        }),
    );
    assert_eq!(stored["node_id"], "node:seed-used");

    // 2. Store second node piggybacking used_ids (incl. a missing id that must not fail).
    call_tool(
        "memory.store",
        serde_json::json!({
            "node_id": "node:other",
            "content": "Second durable decision for proj-alpha.",
            "project": "proj-alpha",
            "used_ids": ["node:seed-used", "node:does-not-exist"],
        }),
    );

    // 3. Find with compact=true, max_chars=80, and piggyback used_ids.
    let found = call_tool(
        "memory.find",
        serde_json::json!({
            "node_id": "node:seed-used",
            "project": "proj-alpha",
            "max_chars": 80,
            "used_ids": ["node:seed-used"],
        }),
    );
    let hit = &found["hits"][0];
    assert_eq!(hit["author_id"], "tester");
    assert_eq!(hit["ownership"]["agent_id"], "codex");
    assert!(hit["content"].as_str().unwrap().ends_with('…'));
    assert!(hit["content"].as_str().unwrap().chars().count() <= 80);
    // useful_count returned by find #3 reflects store #2's increment; find #3's piggyback runs after recall.
    assert_eq!(hit["useful_count"].as_u64(), Some(1), "{hit}");

    // 4. Context piggybacking used_ids increments useful_count to 3.
    call_tool(
        "memory.context",
        serde_json::json!({
            "query": "core toolset",
            "project": "proj-alpha",
            "used_ids": ["node:seed-used"],
        }),
    );

    let before_revise = call_tool(
        "memory.find",
        serde_json::json!({
            "node_id": "node:seed-used",
            "project": "proj-alpha",
            "track_access": false,
        }),
    );
    assert_eq!(before_revise["hits"][0]["useful_count"].as_u64(), Some(3));

    // 5. Revise piggybacking used_ids records a 4th mark_used call on the new generation.
    call_tool(
        "memory.revise",
        serde_json::json!({
            "node_id": "node:seed-used",
            "project": "proj-alpha",
            "expected_generation_id": hit["generation_id"],
            "request_id": "rev-used-1",
            "title": "Updated decision",
            "used_ids": ["node:seed-used"],
        }),
    );

    let after = call_tool(
        "memory.find",
        serde_json::json!({
            "node_id": "node:seed-used",
            "project": "proj-alpha",
            "track_access": false,
        }),
    );
    assert!(after["hits"][0]["useful_count"].as_u64().unwrap() >= 1);

    drop(stdin);
    let status = child.wait().expect("wait artesian-mcp");
    assert!(status.success(), "exit status: {status}");

    let v2_summary: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(stats_dir.join("telemetry_v2.json")).unwrap())
            .unwrap();
    assert_eq!(
        v2_summary["mark_used_calls"].as_u64(),
        Some(4),
        "{v2_summary}"
    );

    let v2_lines: Vec<serde_json::Value> = fs::read_to_string(stats_dir.join("telemetry_v2.jsonl"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let compact_find = v2_lines
        .iter()
        .find(|row| row["op"] == "memory.find" && row["baseline_kind"] == "snippet_truncation")
        .expect("snippet_truncation row");
    assert_eq!(compact_find["project"], "proj-alpha");
    assert_eq!(compact_find["harness"], "codex");
    assert!(compact_find["latency_ms"].is_u64());
    assert!(
        compact_find["corpus_baseline_tokens"].as_u64().unwrap()
            > compact_find["returned_tokens"].as_u64().unwrap(),
        "{compact_find}"
    );
    assert!(
        compact_find["saved_tokens"].as_u64().unwrap() > 0,
        "{compact_find}"
    );
}
