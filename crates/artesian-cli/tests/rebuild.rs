// SPDX-License-Identifier: Apache-2.0

use std::{
    fs,
    path::Path,
    process::{Command, Output},
};

use artesian_test_support::TempDir;

fn rebuild(root: &Path, config: &Path, source: &Path, check: bool) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_artesian"));
    command
        .current_dir(root)
        .env("HOME", root)
        .env("ARTESIAN_HOME", root)
        .args(["memory", "rebuild", "--config"])
        .arg(config)
        .arg("--from")
        .arg(source);
    if check {
        command.arg("--check-coverage");
    }
    command.output().unwrap()
}

#[test]
fn coverage_check_requires_live_qdrant() {
    let dir = TempDir::new("rebuild-coverage-cli");
    let config = dir.join("artesian.toml");
    fs::write(
        &config,
        "mode = \"memory\"\nagents = []\n[memory]\nbackend = \"files\"\nroot = \"memory\"\n",
    )
    .unwrap();
    let output = rebuild(dir.path(), &config, dir.path(), true);
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("--check-coverage requires a configured Qdrant collection")
    );
}

#[cfg(feature = "qdrant")]
#[tokio::test]
#[ignore = "requires QDRANT_URL pointing to a disposable server"]
async fn live_qdrant_rebuild_reports_headwater_coverage_without_writes() {
    use std::sync::Arc;

    use aquifer::{
        Distance, MemoryBackend, MemoryResult, QdrantVectorStore, QdrantVectorStoreConfig,
        StoreMemory, TextEmbedder, VectorCollection, VectorMemoryBackend, VectorMemoryConfig,
        VectorStore, sync_headwater_directory,
    };

    struct FixtureEmbedder;

    impl TextEmbedder for FixtureEmbedder {
        fn embed_query(&self, _: &str) -> MemoryResult<Vec<f32>> {
            Ok(vec![1.0, 0.0])
        }

        fn embed_passage(&self, text: &str) -> MemoryResult<Vec<f32>> {
            self.embed_query(text)
        }
    }

    let dir = TempDir::new("rebuild-qdrant");
    let source = dir.join("headwater");
    fs::create_dir(&source).unwrap();
    let source_record = source.join("record.json");
    let mut memory = StoreMemory::atom(
        "Record synthetic gauge readings on each maintenance shift. ".repeat(110),
    );
    memory.project = Some("fixture".into());
    memory.user_id = Some("fixture-user".into());
    memory.node_id = Some("node:from-headwater".into());
    fs::write(&source_record, serde_json::to_vec(&memory).unwrap()).unwrap();

    let grpc = std::env::var("QDRANT_URL").expect("point QDRANT_URL to a disposable server");
    let rest = std::env::var("QDRANT_REST_URL").unwrap();
    let mut store_config = QdrantVectorStoreConfig::new(grpc.clone());
    store_config.rest_url = Some(rest.clone());
    store_config.api_key = std::env::var("QDRANT_API_KEY").ok();
    let store = QdrantVectorStore::connect(store_config).unwrap();
    let collection = format!(
        "issue57-{}",
        chrono::Utc::now().timestamp_nanos_opt().unwrap()
    );
    let mut memory_config = VectorMemoryConfig::new(collection.clone());
    memory_config.dimensions = 2;
    let backend =
        VectorMemoryBackend::with_embedder(store, memory_config, Arc::new(FixtureEmbedder))
            .unwrap();
    sync_headwater_directory(&source, &backend).await.unwrap();

    let config = dir.join("artesian.toml");
    let write_config = |collection: &str| {
        fs::write(
            &config,
            format!(
                "mode = \"memory\"\nagents = []\n[memory]\nbackend = \"qdrant\"\nroot = \"memory\"\ncollection = \"{collection}\"\nproject = \"fixture\"\nqdrant_url = \"{grpc}\"\nqdrant_rest_url = \"{rest}\"\n"
            ),
        )
        .unwrap();
    };
    write_config(&collection);

    let compare = |expected: &str| {
        let output = rebuild(dir.path(), &config, &source, true);
        assert_eq!(
            output.status.success(),
            expected == "complete",
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let result: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(result["status"], expected);
        result["coverage"].clone()
    };

    let complete = compare("complete");
    let points = complete["matching_points"].as_u64().unwrap();
    assert!(points > 1, "the one headwater record must span chunks");
    assert_eq!(complete["files_scanned"], 1);
    assert_eq!(complete["live_points"], points);

    let mut backend_only = StoreMemory::atom("Synthetic note only present in the backend.");
    backend_only.node_id = Some("node:only-in-qdrant".into());
    backend_only.project = Some("fixture-other-project".into());
    let backend_only = backend.store(backend_only).await.unwrap();
    let partial = compare("partial");
    assert_eq!(partial["matching_points"], points);
    assert_eq!(partial["backend_only_points"], 1);

    memory.tags.push("changed-tag".into());
    fs::write(&source_record, serde_json::to_vec(&memory).unwrap()).unwrap();
    assert_eq!(compare("partial")["mismatched_payloads"], points);

    memory.content = "A rewritten source record with a different stored ID.".into();
    fs::write(&source_record, serde_json::to_vec(&memory).unwrap()).unwrap();
    let rewritten = compare("partial");
    assert_eq!(rewritten["source_only_points"], 1);
    assert_eq!(rewritten["backend_only_points"], points + 1);

    fs::write(source.join("malformed.json"), "{").unwrap();
    assert_eq!(compare("unverified")["parse_failures"], 1);

    let missing_source = rebuild(dir.path(), &config, &dir.join("missing-source"), true);
    assert!(!missing_source.status.success());
    assert!(
        String::from_utf8_lossy(&missing_source.stderr).contains("source directory is unavailable")
    );

    let empty_source = dir.join("empty");
    fs::create_dir(&empty_source).unwrap();
    let ordinary = rebuild(dir.path(), &config, &empty_source, false);
    assert!(ordinary.status.success());
    assert!(String::from_utf8_lossy(&ordinary.stderr).contains("Qdrant-only memories"));
    let still_live = backend
        .get_node(backend_only.id.as_str())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(still_live, backend_only);

    let missing_collection = format!("missing-{collection}");
    write_config(&missing_collection);
    for _ in 0..2 {
        let missing = rebuild(dir.path(), &config, &source, true);
        assert!(!missing.status.success());
        assert!(
            missing.stdout.is_empty(),
            "the original collection must stay absent"
        );
        assert!(
            String::from_utf8_lossy(&missing.stderr).contains("could not check headwater coverage")
        );
    }
    assert!(
        !backend
            .vector_store()
            .client()
            .collection_exists(&missing_collection)
            .await
            .unwrap()
    );

    let empty_collection = format!("empty-{collection}");
    backend
        .vector_store()
        .ensure_collection(VectorCollection {
            name: empty_collection.clone(),
            dimensions: 2,
            distance: Distance::Cosine,
            quantization: Default::default(),
        })
        .await
        .unwrap();
    write_config(&empty_collection);
    let empty = rebuild(dir.path(), &config, &empty_source, true);
    assert!(!empty.status.success());
    let result: serde_json::Value = serde_json::from_slice(&empty.stdout).unwrap();
    assert_eq!(result["status"], "unverified");
    assert_eq!(result["coverage"]["live_points"], 0);
    assert_eq!(result["coverage"]["projected_points"], 0);
}
