// SPDX-License-Identifier: Apache-2.0

use std::{fs, path::Path, process::Command};

use artesian_test_support::TempDir;

fn cli(cwd: &Path, args: &[&str]) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_artesian"))
        .current_dir(cwd)
        .env("ARTESIAN_STATS_DIR", cwd.join("stats"))
        .args(args)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

#[test]
fn cli_previews_and_publishes_an_approved_okf_projection() {
    let temp = TempDir::new("approved-okf-cli");
    let dir = temp.path();
    fs::create_dir(dir.join("handbook")).unwrap();
    let stored = cli(
        dir,
        &[
            "memory",
            "store",
            "Private preparatory notes for checking a release.",
            "--backend",
            "okf",
            "--root",
            "source",
            "--project",
            "release-team",
        ],
    );
    let id = stored
        .split_whitespace()
        .find_map(|part| part.strip_prefix("id="))
        .unwrap();
    let digest = cli(
        dir,
        &[
            "memory",
            "publication-source",
            id,
            "--source",
            "source",
            "--project",
            "release-team",
        ],
    );
    let manifest = format!(
        "project = 'release-team'\n[[concepts]]\nsource_id = '{id}'\nsource_digest = '{}'\n\
         path = 'check-release.md'\ntype = 'Runbook'\ntitle = 'Check a release'\n\
         body = 'Read the published checksums.'\nsources = [{{ resource = 'https://example.com/releases' }}]\n",
        digest.trim(),
    );
    fs::write(dir.join("approvals.toml"), manifest).unwrap();
    let args = [
        "memory",
        "publish-okf",
        "handbook",
        "--source",
        "source",
        "--manifest",
        "approvals.toml",
        "--state-dir",
        "publish-state",
    ];
    let preview = cli(dir, &[args.as_slice(), &["--dry-run"]].concat());
    assert!(preview.contains("\"action\": \"create\""));
    assert!(!dir.join("publish-state").exists());
    assert!(fs::read_dir(dir.join("handbook")).unwrap().next().is_none());
    assert_eq!(cli(dir, &args), preview);
    let page = fs::read_to_string(dir.join("handbook/check-release.md")).unwrap();
    assert!(page.contains("Read the published checksums."));
    assert!(!page.contains(id) && !page.contains("Private preparatory notes"));
    assert!(cli(dir, &args).contains("\"action\": \"unchanged\""));
}

#[cfg(feature = "qdrant")]
#[tokio::test]
#[ignore = "requires QDRANT_URL pointing to a disposable server"]
async fn live_qdrant_delivery_can_feed_approved_publication() {
    use aquifer::{
        MemoryBackend, MemoryResult, QdrantVectorStore, QdrantVectorStoreConfig, StoreMemory,
        TextEmbedder, VectorCollectionAdmin, VectorMemoryBackend, VectorMemoryConfig,
    };
    use std::sync::Arc;

    struct Embedder;
    impl TextEmbedder for Embedder {
        fn embed_query(&self, _: &str) -> MemoryResult<Vec<f32>> {
            Ok(vec![1.0, 0.0, 0.0])
        }
        fn embed_passage(&self, text: &str) -> MemoryResult<Vec<f32>> {
            self.embed_query(text)
        }
    }

    let tmp = TempDir::new("delivery-approved-publication");
    let root = tmp.path();
    fs::create_dir(root.join("stage")).unwrap();
    fs::create_dir(root.join("handbook")).unwrap();
    fs::write(
        root.join("handbook/editor.md"),
        "An unrelated editorial note.\n",
    )
    .unwrap();
    let mut qdrant = QdrantVectorStoreConfig::new(std::env::var("QDRANT_URL").unwrap());
    qdrant.rest_url = std::env::var("QDRANT_REST_URL").ok();
    let collection = format!(
        "artesian_publication_{}_{}",
        std::process::id(),
        chrono::Utc::now().timestamp_micros()
    );
    fs::write(
        root.join("artesian.toml"),
        format!(
            r#"
mode = "memory"
agents = []
[memory]
backend = "qdrant"
root = "unused"
project = "fixture-team"
collection = "{collection}"
qdrant_url = "{}"
qdrant_rest_url = "{}"
"#,
            qdrant.url,
            qdrant.rest_url.as_deref().unwrap()
        ),
    )
    .unwrap();
    let store = QdrantVectorStore::connect(qdrant).unwrap();
    let backend = VectorMemoryBackend::with_embedder(
        &store,
        VectorMemoryConfig {
            dimensions: 3,
            embedding_model: "publication-fixture".into(),
            ..VectorMemoryConfig::new(&collection)
        },
        Arc::new(Embedder),
    )
    .unwrap();
    let deliver = [
        "memory",
        "deliver-okf",
        "stage",
        "--state-dir",
        "delivery-receipts",
        "--project",
        "fixture-team",
    ];
    let publish = [
        "memory",
        "publish-okf",
        "handbook",
        "--source",
        "stage",
        "--state-dir",
        "publication-receipts",
        "--manifest",
        "approved.toml",
    ];
    let digest = |id| {
        cli(
            root,
            &[
                "memory",
                "publication-source",
                id,
                "--source",
                "stage",
                "--project",
                "fixture-team",
            ],
        )
    };
    let approve = |id, source_digest: &str, body| {
        fs::write(
            root.join("approved.toml"),
            format!(
                r#"
project = "fixture-team"
[[concepts]]
source_id = {id:?}
source_digest = {:?}
path = "runbooks/release.md"
type = "Runbook"
title = "Release checks"
body = {body:?}
sources = [{{ resource = "https://example.com/release-policy" }}]
"#,
                source_digest.trim()
            ),
        )
        .unwrap();
    };
    let mut original = StoreMemory::atom("Private short fixture source.");
    original.project = Some("fixture-team".into());
    original.node_id = Some("release-fixture".into());
    let original = backend.store(original).await.unwrap();
    cli(root, &deliver);
    approve(
        original.id.as_str(),
        &digest(original.id.as_str()),
        "Check the published release manifest.",
    );
    cli(root, &publish);
    let page = root.join("handbook/runbooks/release.md");
    assert!(
        fs::read_to_string(&page)
            .unwrap()
            .contains("Check the published release manifest.")
    );

    let mut revised =
        StoreMemory::atom("Private multi-paragraph source.\n\nSecond synthetic paragraph.");
    revised.project = original.project.clone();
    revised.node_id = Some(original.node_id.clone());
    revised.metadata.insert(
        "artesian.okf.revision_parent_id".into(),
        original.id.to_string(),
    );
    let revised = backend.store(revised).await.unwrap();
    cli(root, &deliver);
    approve(
        revised.id.as_str(),
        &digest(revised.id.as_str()),
        "Check the manifest.\n\nThen record the result.",
    );
    cli(root, &publish);
    let published = fs::read_to_string(&page).unwrap();
    assert!(published.contains("Check the manifest.\n\nThen record the result."));
    assert!(
        !published.contains(revised.id.as_str()) && !published.contains("Private multi-paragraph")
    );

    backend.retract(revised.id.as_str()).await.unwrap().unwrap();
    cli(root, &deliver);
    let rejected = Command::new(env!("CARGO_BIN_EXE_artesian"))
        .current_dir(root)
        .args([
            "memory",
            "publication-source",
            revised.id.as_str(),
            "--source",
            "stage",
            "--project",
            "fixture-team",
        ])
        .output()
        .unwrap();
    assert!(!rejected.status.success());
    assert_eq!(fs::read_to_string(&page).unwrap(), published);
    fs::write(
        root.join("approved.toml"),
        "project = \"fixture-team\"\nwithdraw = [\"runbooks/release.md\"]\n",
    )
    .unwrap();
    cli(root, &publish);
    assert!(!page.exists());
    assert!(
        !fs::read_to_string(root.join("handbook/index.md"))
            .unwrap()
            .contains("runbooks/release.md")
    );
    assert_eq!(
        fs::read_to_string(root.join("handbook/editor.md")).unwrap(),
        "An unrelated editorial note.\n"
    );
    store.delete_collection(&collection).await.unwrap();
}

#[test]
fn cli_stores_typed_and_linked_concepts_and_reads_handwritten_edits() {
    let tmp = TempDir::new("okf-cli");
    let dir = tmp.path();
    fs::create_dir(dir.join("bundle")).unwrap();
    fs::write(
        dir.join("artesian.toml"),
        r#"mode = "memory"
agents = []
[memory]
backend = "okf"
root = "bundle"
project = "test"
track_savings = false
"#,
    )
    .unwrap();
    cli(
        dir,
        &[
            "memory",
            "store",
            "Verify charts with the checklist.",
            "--node-id",
            "checklist",
            "--concept-type",
            "Runbook",
            "--title",
            "Chart checklist",
        ],
    );
    cli(
        dir,
        &[
            "memory",
            "store",
            "Vermilion charts follow a documented decision.",
            "--node-id",
            "decision",
            "--concept-type",
            "Decision",
            "--tag",
            "charts",
            "--relation",
            r#"{"subject":"decision","predicate":"uses","object":"checklist"}"#,
        ],
    );
    cli(
        dir,
        &[
            "memory",
            "store",
            "otherprojectsecret charts",
            "--project",
            "elsewhere",
            "--node-id",
            "decision",
        ],
    );
    let docs: Vec<String> = fs::read_dir(dir.join("bundle/concepts"))
        .unwrap()
        .map(|e| fs::read_to_string(e.unwrap().path()).unwrap())
        .collect();
    assert_eq!(docs.len(), 3);
    assert!(
        docs.iter()
            .any(|d| d.contains("type: Runbook") && d.contains("title: Chart checklist"))
    );
    assert!(
        docs.iter()
            .any(|d| d.contains("type: Decision") && d.contains("[uses](/concepts/"))
    );
    let plain = cli(dir, &["memory", "find", "vermilion"]);
    assert!(!plain.contains("Verify charts with the checklist."));
    let expanded = cli(dir, &["memory", "find", "vermilion", "--expand"]);
    assert!(expanded.contains("Verify charts with the checklist."));
    assert!(!expanded.contains("otherprojectsecret"));
    let generic = cli(
        dir,
        &[
            "memory",
            "find",
            "otherprojectsecret",
            "--project",
            "elsewhere",
        ],
    );
    assert!(generic.contains(r#""concept_type":"Memory""#));
    assert!(generic.contains(r#""trust":"unverified""#));
    let manual = dir.join("bundle/handbook.md");
    fs::write(
        &manual,
        "---\ntype: Unregistered Type\n---\nFirst cobalt answer",
    )
    .unwrap();
    assert!(cli(dir, &["memory", "find", "cobalt"]).contains("First cobalt answer"));
    fs::write(
        manual,
        "---\ntype: Unregistered Type\nverified: {by: 'human:editor', at: '2026-01-02T00:00:00Z'}\nstale_after: someday\n---\nSecond cobalt answer",
    )
    .unwrap();
    let edited = cli(dir, &["memory", "find", "cobalt"]);
    assert!(edited.contains("Second cobalt answer"));
    assert!(edited.contains(r#""trust":"human-reviewed""#));
    assert!(edited.contains(r#""freshness":"malformed""#));
    let ctx = cli(dir, &["memory", "context", "charts", "--expand"]);
    assert!(ctx.contains("checklist"));
    assert!(!ctx.contains("otherprojectsecret"));
}

#[cfg(unix)]
#[test]
fn stdio_discovery_probe_falls_back_to_initialize_on_the_same_process() {
    let temp = artesian_test_support::TempDir::new("mcp-discovery-fallback");
    for plugin in [false, true] {
        let mut server = Mcp::start(temp.path(), plugin);
        if plugin {
            server.call("ping", serde_json::json!({}));
        }
        let discovery = server.request("server/discover", serde_json::json!({}));
        assert_eq!(discovery["error"]["code"], -32601);

        server.initialize();
        let listing = server.call("tools/list", serde_json::json!({}));
        let tools = listing["tools"].as_array().unwrap();
        assert!(tools.iter().any(|tool| tool["name"] == "memory.find"));
        assert!(tools.iter().any(|tool| tool["name"] == "memory.store"));
        if plugin {
            assert_eq!(tools.len(), 2);
        } else {
            assert!(tools.iter().any(|tool| tool["name"] == "memory.context"));
        }
    }
}

#[cfg(unix)]
struct Mcp {
    child: std::process::Child,
    input: Option<std::process::ChildStdin>,
    output: std::io::BufReader<std::process::ChildStdout>,
    next_id: u32,
}

#[cfg(unix)]
impl Mcp {
    fn new(root: &Path, plugin: bool) -> Self {
        let mut server = Self::start(root, plugin);
        server.initialize();
        server
    }

    fn start(root: &Path, plugin: bool) -> Self {
        use std::{io::BufReader, os::unix::fs::symlink, process::Stdio};

        let executable = root.join("artesian-mcp");
        if !executable.exists() {
            symlink(env!("CARGO_BIN_EXE_artesian"), &executable).unwrap();
        }
        let mut command = Command::new(executable);
        if plugin {
            command.arg("--plugin-memory");
        }
        let mut child = command
            .current_dir(root)
            .env("ARTESIAN_STATS_DIR", root.join("stats"))
            .env("ARTESIAN_MCP_LOG", root.join("mcp.log"))
            .args(["--backend", "okf", "--root", "bundle", "--project", "demo"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let input = child.stdin.take();
        let output = BufReader::new(child.stdout.take().unwrap());
        Self {
            child,
            input,
            output,
            next_id: 1,
        }
    }

    fn initialize(&mut self) {
        self.call(
            "initialize",
            serde_json::json!({"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"okf-test","version":"1"}}),
        );
        self.send(serde_json::json!({"jsonrpc":"2.0","method":"notifications/initialized"}));
    }

    fn send(&mut self, msg: serde_json::Value) {
        use std::io::Write;
        let input = self.input.as_mut().unwrap();
        writeln!(input, "{msg}").unwrap();
        input.flush().unwrap();
    }

    fn request(&mut self, method: &str, params: serde_json::Value) -> serde_json::Value {
        use serde_json::{Value, json};
        use std::io::BufRead;

        let id = self.next_id;
        self.next_id += 1;
        self.send(json!({"jsonrpc":"2.0","id":id,"method":method,"params":params}));
        loop {
            let mut line = String::new();
            assert_ne!(
                self.output.read_line(&mut line).unwrap(),
                0,
                "premature MCP EOF while awaiting {method}"
            );
            let reply: Value = serde_json::from_str(&line).unwrap();
            if reply["id"] == id {
                return reply;
            }
        }
    }

    fn call(&mut self, method: &str, params: serde_json::Value) -> serde_json::Value {
        let reply = self.request(method, params);
        assert!(reply.get("error").is_none(), "{reply}");
        assert_ne!(reply["result"]["isError"], true, "{reply}");
        reply["result"].clone()
    }

    fn tool(&mut self, name: &str, arguments: serde_json::Value) -> serde_json::Value {
        self.call(
            "tools/call",
            serde_json::json!({ "name": name, "arguments": arguments }),
        )
    }
}

#[cfg(unix)]
impl Drop for Mcp {
    fn drop(&mut self) {
        drop(self.input.take());
        let status = self.child.wait();
        if !std::thread::panicking() {
            assert!(status.unwrap().success());
        }
    }
}

#[test]
#[cfg(unix)]
fn plugin_mcp_writes_native_okf_and_reloads_manual_edits() {
    use serde_json::json;

    let temp = TempDir::new("okf-mcp");
    let root = temp.path();
    let mut mcp = Mcp::new(root, true);
    let list = mcp.call("tools/list", json!({}));
    let store = list["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "memory.store")
        .unwrap();
    assert!(
        store["inputSchema"]["properties"]
            .get("concept_type")
            .is_some()
    );
    mcp.tool(
        "memory.store",
        json!({"node_id":"emerald-test","concept_type":"Decision","title":"Review","content":"Emerald test assertion","project":"demo"}),
    );
    let concepts = root.join("bundle/concepts");
    let path = fs::read_dir(concepts)
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let doc = fs::read_to_string(&path).unwrap();
    assert!(doc.contains("type: Decision"));
    fs::write(
        &path,
        doc.replace("Emerald test assertion", "Corrected emerald assertion"),
    )
    .unwrap();
    let found = mcp.tool("memory.find", json!({"query":"emerald","project":"demo"}));
    assert!(found.to_string().contains("Corrected emerald assertion"));
    assert!(found.to_string().contains("unverified"));
}

#[test]
#[cfg(unix)]
fn cli_and_mcp_report_the_same_scoped_tag_counts() {
    use serde_json::{Value, json};
    let tmp = TempDir::new("okf-tag-counts");
    let mut mcp = Mcp::new(tmp.path(), false);
    for (node, project, owner, tags) in [
        ("demo", "demo", "reader", vec!["blue", "green", "green"]),
        ("shared", "shared", "reader", vec!["green"]),
        ("outside", "outside", "reader", vec!["outside"]),
        ("other-owner", "demo", "other", vec!["other-owner"]),
    ] {
        mcp.tool(
            "memory.store",
            json!({
                "node_id":node,
                "content":format!("Stored tag fixture for {node}"),
                "project":project,
                "user_id":owner,
                "tags":tags,
            }),
        );
    }
    let response = mcp.tool("memory.tags", json!({"project":"demo", "user_id":"reader"}));
    let payload = &response["structuredContent"];
    assert_eq!(
        payload["tags"],
        json!([{"tag":"blue","count":1},{"tag":"green","count":2}])
    );
    assert_eq!(payload["scope_applied"]["project"], "demo");
    assert_eq!(payload["scope_applied"]["user_id"], "reader");
    let cli_count: Value = serde_json::from_str(&cli(
        tmp.path(),
        &[
            "memory",
            "tags",
            "--backend",
            "okf",
            "--root",
            "bundle",
            "--project",
            "demo",
            "--user-id",
            "reader",
        ],
    ))
    .unwrap();
    assert_eq!(&cli_count, payload);
}

#[test]
#[cfg(unix)]
fn mcp_advertises_session_packet_fields_and_optional_useful_count() {
    use serde_json::{Value, json};

    fn definition<'a>(root: &'a Value, property: &'a Value) -> &'a Value {
        if let Some(reference) = property["$ref"].as_str() {
            root.pointer(reference.strip_prefix('#').unwrap()).unwrap()
        } else {
            property
        }
    }

    let temp = TempDir::new("mcp-output-schema");
    let mut mcp = Mcp::new(temp.path(), false);
    let listing = mcp.call("tools/list", json!({}));
    let tools = listing["tools"].as_array().unwrap();
    let output_schema =
        |name| &tools.iter().find(|tool| tool["name"] == name).unwrap()["outputSchema"];
    for name in [
        "memory.session.checkpoint",
        "memory.session.resume",
        "memory.session.resume_by_task",
    ] {
        let root = output_schema(name);
        let packet = definition(root, &root["properties"]["packet"]);
        assert_eq!(packet["type"], "object", "{name}: {packet}");
        let properties = &packet["properties"];
        assert_eq!(properties["restored_working_state"]["type"], "string");
        assert_eq!(properties["invariants"]["type"], "array");
        let snapshot = definition(root, &properties["snapshot"]);
        assert_eq!(snapshot["properties"]["budget_tokens"]["type"], "integer");
        let entry = definition(root, &snapshot["properties"]["entries"]["items"]);
        assert_eq!(entry["properties"]["committed_at"]["format"], "date-time");
    }

    let find = output_schema("memory.find");
    let hit = definition(find, &find["properties"]["hits"]["items"]);
    assert_eq!(hit["properties"]["useful_count"]["type"], "integer");
    assert!(
        !hit["required"]
            .as_array()
            .unwrap()
            .contains(&json!("useful_count"))
    );
    mcp.tool(
        "memory.store",
        json!({"node_id":"fixture-count", "content":"Fixture output schema", "project":"demo"}),
    );
    let result = mcp.tool("memory.find", json!({"query":"fixture", "project":"demo"}));
    let first = &result["structuredContent"]["hits"][0];
    assert_eq!(first["node_id"], "fixture-count");
    assert!(first.get("useful_count").is_none());
}

#[test]
#[cfg(unix)]
fn native_okf_checkpoint_round_trips_across_mcp_processes() {
    use serde_json::json;
    let temp = TempDir::new("okf-session");
    let key = json!({"user_id":"default","session_id":"handoff","task_id":"OKF-CHECKPOINT"});
    let first = {
        let mut mcp = Mcp::new(temp.path(), false);
        mcp.tool(
            "memory.session.checkpoint",
            json!({
                "agent_id":"producer",
                "session_id":"handoff",
                "task_id":"OKF-CHECKPOINT",
                "current_task":"Check the synthetic handoff.",
                "next_step":"Resume in a fresh MCP process.",
                "plan_pointer":"Review steps A and B.",
                "last_decisions":["Preserve the exact checkpoint."]
            }),
        )["structuredContent"]["packet"]
            .clone()
    };
    assert_eq!(first["goal"], "Check the synthetic handoff.");
    let current_anchor_paths = || {
        fs::read_dir(temp.join("bundle/.artesian-okf-anchors"))
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect::<Vec<_>>()
    };
    let anchor_paths = current_anchor_paths();
    assert_eq!(anchor_paths.len(), 1);
    let check = |mcp: &mut Mcp, packet: &serde_json::Value| {
        let exact = mcp.tool("memory.session.resume", key.clone());
        assert_eq!(&exact["structuredContent"]["packet"], packet);
        let by_task = mcp.tool(
            "memory.session.resume_by_task",
            json!({
                "task_query":"okf-checkpoint","user_id":"default"
            }),
        );
        assert_eq!(&by_task["structuredContent"]["packet"], packet);
    };
    let second = {
        let mut mcp = Mcp::new(temp.path(), false);
        check(&mut mcp, &first);
        mcp.tool(
            "memory.session.checkpoint",
            json!({
                "agent_id":"second producer",
                "session_id":"handoff",
                "task_id":"OKF-CHECKPOINT",
                "next_step":"Continue with the second checkpoint."
            }),
        )["structuredContent"]["packet"]
            .clone()
    };
    assert_eq!(second["goal"], first["goal"]);
    let state = second["restored_working_state"].as_str().unwrap();
    assert!(state.contains("Review steps A and B."));
    assert!(state.contains("Preserve the exact checkpoint."));
    let mut mcp = Mcp::new(temp.path(), false);
    check(&mut mcp, &second);
    assert_eq!(current_anchor_paths(), anchor_paths);
    let anchor: serde_json::Value =
        serde_json::from_slice(&fs::read(&anchor_paths[0]).unwrap()).unwrap();
    assert_eq!(anchor["next_step"], "Continue with the second checkpoint.");
    assert!(!temp.join("bundle/log.md").exists());
    assert!(!temp.join("bundle/memory/log.md").exists());
}

#[cfg(unix)]
async fn put_legacy_anchor(log: &Path, session: &str, task: &str, goal: &str) {
    use aquifer::{AnchorAnchorStore, SessionAnchor, SessionKey};
    let key = SessionKey::new(None, Some(session.into()), Some(task.into()));
    let mut anchor = SessionAnchor::new(goal, "Follow the old plan.");
    anchor.plan_pointer = Some("Retain the sample ``` and <!-- /artesian:anchor --> text.".into());
    AnchorAnchorStore::from_log_path(log)
        .set_for_session(&key, anchor)
        .await
        .unwrap();
}

#[tokio::test]
#[cfg(unix)]
async fn native_okf_checkpoints_preserve_human_logs() {
    use serde_json::json;
    let temp = TempDir::new("okf-human-logs");
    let root_log = temp.join("bundle/log.md");
    let nested_log = temp.join("bundle/memory/log.md");
    fs::create_dir_all(nested_log.parent().unwrap()).unwrap();
    fs::write(
        &root_log,
        "# Team log\n\n## 2026-01-02\n\n* Reviewed the plan.\n",
    )
    .unwrap();
    fs::write(
        &nested_log,
        "# Notes\n\n## 2026-01-03\n\n* Sample marker.\n\n```text\n<!-- artesian:anchor -->\n```\n",
    )
    .unwrap();
    put_legacy_anchor(&root_log, "handoff", "OKF-OLD-TASK", "Keep the old goal.").await;
    let before_root = fs::read(&root_log).unwrap();
    let before_nested = fs::read(&nested_log).unwrap();

    let mut mcp = Mcp::new(temp.path(), false);
    let checkpoint = mcp.tool(
        "memory.session.checkpoint",
        json!({
            "agent_id":"new producer", "session_id":"handoff","task_id":"OKF-OLD-TASK"
        }),
    );
    let packet = &checkpoint["structuredContent"]["packet"];
    assert_eq!(packet["goal"], "Keep the old goal.");
    assert!(
        packet["restored_working_state"]
            .as_str()
            .unwrap()
            .contains("<!-- /artesian:anchor -->")
    );
    assert_eq!(fs::read(&root_log).unwrap(), before_root);
    assert_eq!(fs::read(&nested_log).unwrap(), before_nested);
}

#[tokio::test]
#[cfg(unix)]
async fn native_okf_archives_generated_legacy_logs_and_retries() {
    use serde_json::json;
    let temp = TempDir::new("okf-generated-logs");
    let root_log = temp.join("bundle/log.md");
    let nested_log = temp.join("bundle/memory/log.md");
    put_legacy_anchor(&root_log, "root", "OKF-ROOT", "Recover the root anchor.").await;
    put_legacy_anchor(
        &nested_log,
        "nested",
        "OKF-NESTED",
        "Recover the nested anchor.",
    )
    .await;
    let originals = [&root_log, &nested_log].map(|path| fs::read(path).unwrap());

    // A separate invalid user file still blocks the native concept write. The
    // runtime archive and anchor remain available for the next process to retry.
    let mixed = temp.join("bundle/section/log.md");
    fs::create_dir_all(mixed.parent().unwrap()).unwrap();
    let mixed_text = "---\ntype: note\n---\n\nUser content to preserve.\n";
    fs::write(&mixed, mixed_text).unwrap();
    let args = json!({"agent_id":"producer","session_id":"root","task_id":"OKF-ROOT"});
    let error = Mcp::new(temp.path(), false).request(
        "tools/call",
        json!({
            "name":"memory.session.checkpoint", "arguments":args
        }),
    );
    assert_eq!(error["error"]["code"], -32603, "{error}");
    assert!(
        error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("section/log.md"),
        "{error}"
    );
    assert_eq!(fs::read_to_string(&mixed).unwrap(), mixed_text);
    fs::remove_file(mixed).unwrap();

    let mut mcp = Mcp::new(temp.path(), false);
    for (session, task, expected) in [
        ("root", "OKF-ROOT", "Recover the root anchor."),
        ("nested", "OKF-NESTED", "Recover the nested anchor."),
    ] {
        let result = mcp.tool(
            "memory.session.checkpoint",
            json!({
                "agent_id":"producer","session_id":session,"task_id":task
            }),
        );
        assert_eq!(result["structuredContent"]["packet"]["goal"], expected);
    }
    let archives: Vec<_> = fs::read_dir(temp.join("bundle"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| {
            path.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with(".artesian-okf-legacy-")
        })
        .map(|path| fs::read(path.join("log.md")).unwrap())
        .collect();
    assert_eq!(archives.len(), 2);
    assert!(originals.iter().all(|bytes| archives.contains(bytes)));
    assert!(!root_log.exists());
    assert!(!nested_log.exists());

    let mut edited = originals[0].clone();
    edited.extend_from_slice(b"\nHuman prose in the old log.\n");
    fs::write(&root_log, &edited).unwrap();
    let error = mcp.request(
        "tools/call",
        json!({
            "name":"memory.session.checkpoint",
            "arguments":{"agent_id":"producer","session_id":"root","task_id":"OKF-ROOT"}
        }),
    );
    assert_eq!(error["error"]["code"], -32603, "{error}");
    assert!(
        error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("Preserve a copy"),
        "{error}"
    );
    assert_eq!(fs::read(&root_log).unwrap(), edited);
}

#[test]
#[cfg(unix)]
fn native_okf_checkpoint_keeps_case_distinct_concept() {
    use serde_json::json;
    let temp = TempDir::new("okf-case-log");
    fs::create_dir(temp.join("bundle")).unwrap();
    let concept = temp.join("bundle/Log.md");
    let text = "---\ntype: Decision\n---\n\nA case-distinct concept.\n";
    fs::write(&concept, text).unwrap();
    let mut mcp = Mcp::new(temp.path(), false);
    mcp.tool(
        "memory.session.checkpoint",
        json!({
            "agent_id":"producer","session_id":"handoff","task_id":"OKF-CASE"
        }),
    );
    let recall = mcp.tool("memory.find", json!({"query":"case-distinct"}));
    assert!(
        recall.to_string().contains("A case-distinct concept."),
        "{recall}"
    );
    assert_eq!(fs::read_to_string(&concept).unwrap(), text);
}
