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
            r#"{"subject":"decision","predicate":"complements","object":"checklist"}"#,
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
            .any(|d| d.contains("type: Decision") && d.contains("[complements](/concepts/"))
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
            assert_eq!(tools.len(), 41);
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
            .env_remove("ARTESIAN_PLUGIN_TOOLSET")
            .env("XDG_CONFIG_HOME", root.join("settings"))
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

        let alternatives = root["anyOf"]
            .as_array()
            .expect("both session response shapes");
        let legacy = definition(root, &alternatives[0]);
        let governed = definition(root, &alternatives[1]);
        let governed_with_packet = if name == "memory.session.checkpoint" {
            let outcomes = governed["oneOf"].as_array().unwrap();
            let admitted = outcomes
                .iter()
                .find(|schema| schema["properties"]["status"]["const"] == "admitted")
                .unwrap();
            let rejected = outcomes
                .iter()
                .find(|schema| schema["properties"]["status"]["const"] == "rejected")
                .unwrap();
            assert!(rejected["properties"].get("packet").is_none());
            assert_eq!(root["then"]["not"]["required"], json!(["packet"]));
            admitted
        } else {
            governed
        };
        assert_eq!(definition(root, &legacy["properties"]["packet"]), packet);
        assert_eq!(
            definition(root, &governed_with_packet["properties"]["packet"]),
            packet
        );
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

#[test]
#[cfg(unix)]
fn governed_checkpoint_replays_and_resumes_through_fresh_cli_and_mcp() {
    use serde_json::{Value, json};

    let temp = TempDir::new("governed-okf-session");
    let root = temp.path();
    fs::write(
        root.join("artesian.toml"),
        r#"mode = "memory"
agents = []
[memory]
backend = "okf"
root = "bundle"
project = "demo"
track_savings = false
"#,
    )
    .unwrap();
    let create = |request_id: &str, body: &str, expected: Option<&str>| {
        let mut args = vec![
            "session",
            "checkpoint",
            "--backend",
            "okf",
            "--root",
            "bundle",
            "--agent-id",
            "producer",
            "--session",
            "governed",
            "--task",
            "SYNTH-TASK",
            "--user",
            "reader",
            "--branch",
            "review",
            "--request-id",
            request_id,
            "--current-task",
            body,
        ];
        if let Some(expected) = expected {
            args.extend(["--expected-revision", expected]);
        }
        serde_json::from_str::<Value>(&cli(root, &args)).unwrap()
    };
    let first_text = "Preserve café.\r\nСохранить   три пробела.";
    let (first, replay) = std::thread::scope(|scope| {
        let caller = scope.spawn(|| create("request-a", first_text, None));
        let current = create("request-a", first_text, None);
        (caller.join().unwrap(), current)
    });
    assert_eq!(first, replay);
    assert_eq!(first["status"], "admitted", "{first}");
    assert_eq!(first["packet"]["goal"], first_text);
    let first_revision = first["revision"].as_str().unwrap();
    assert!(!root.join("bundle/.artesian-okf-anchors").exists());

    let mut conflicting = Mcp::new(root, false);
    let reply = conflicting.request(
        "tools/call",
        json!({"name":"memory.session.checkpoint","arguments":{
            "agent_id":"producer","user_id":"reader","session_id":"governed","task_id":"SYNTH-TASK",
            "current_task":"Different synthetic intent", "working_state":{"branch":"review","request_id":"request-a"}
        }}),
    );
    assert_eq!(reply["error"]["code"], -32602, "{reply}");
    assert!(reply.to_string().contains("different intent"), "{reply}");
    drop(conflicting);

    let exact = |revision: Option<&str>| {
        let mut mcp = Mcp::new(root, false);
        mcp.tool(
            "memory.session.resume",
            json!({"user_id":"reader", "session_id":"governed", "task_id":"SYNTH-TASK",
                "working_state":{"branch":"review", "revision":revision}}),
        )["structuredContent"]
            .clone()
    };
    assert_eq!(exact(None)["packet"], first["packet"]);
    {
        let mut mcp = Mcp::new(root, false);
        let scoped = mcp.tool(
            "memory.session.resume_by_task",
            json!({"task_query":"synth-task", "user_id":"reader", "working_state":{"branch":"review"}}),
        );
        assert_eq!(scoped["structuredContent"]["packet"], first["packet"]);
    }

    let second = create(
        "request-b",
        "A more recent synthetic task",
        Some(first_revision),
    );
    assert_eq!(second["status"], "admitted", "{second}");
    assert_ne!(second["revision"], first["revision"]);
    assert_eq!(exact(None)["packet"], second["packet"]);
    assert_eq!(exact(Some(first_revision))["packet"], first["packet"]);
    assert_eq!(create("request-a", first_text, None), first);

    let stale = create("stale", "discarded synthetic text", Some(first_revision));
    assert_eq!(stale["status"], "rejected");
    assert_eq!(stale["qualification"]["reason_code"], "stale_version");
    assert_eq!(stale["current_revision"], second["revision"]);
    assert!(!stale.to_string().contains("discarded synthetic text"));

    let mut mcp = Mcp::new(root, false);
    let budget = json!({
        "agent_id":"producer", "user_id":"reader", "session_id":"governed", "task_id":"SYNTH-TASK",
        "current_task":"private synthetic candidate rejected by explicit budget",
        "working_state":{"request_id":"low-budget", "branch":"review",
            "expected_revision":second["revision"], "max_tokens":0}
    });
    let rejected =
        mcp.tool("memory.session.checkpoint", budget.clone())["structuredContent"].clone();
    assert_eq!(rejected["status"], "rejected", "{rejected}");
    assert_eq!(rejected["qualification"]["reason_code"], "budget_saturated");
    assert_eq!(rejected["qualification"]["admitted"], false);
    assert!(!rejected.to_string().contains("private synthetic candidate"));
    drop(mcp);
    let mut restarted = Mcp::new(root, false);
    assert_eq!(
        restarted.tool("memory.session.checkpoint", budget)["structuredContent"],
        rejected
    );
    assert_eq!(exact(None)["packet"], second["packet"]);

    let predecessor = second["revision"].as_str().unwrap();
    let (left, right) = std::thread::scope(|scope| {
        let left = scope.spawn(|| create("left", "Left synthetic revision", Some(predecessor)));
        let right = create("right", "Right synthetic revision", Some(predecessor));
        (left.join().unwrap(), right)
    });
    let (winner, loser) = if left["status"] == "admitted" {
        (left, right)
    } else {
        (right, left)
    };
    assert_eq!(winner["status"], "admitted");
    assert_eq!(loser["status"], "rejected");
    assert_eq!(loser["qualification"]["reason_code"], "stale_version");
    assert_eq!(exact(None)["packet"], winner["packet"]);

    let lifecycle = |action: &str, request_id: &str, expected: &str, delay: Option<&str>| {
        let mut args = vec![
            "session",
            "lifecycle",
            action,
            "--backend",
            "okf",
            "--root",
            "bundle",
            "--session",
            "governed",
            "--task",
            "SYNTH-TASK",
            "--user",
            "reader",
            "--branch",
            "review",
            "--request-id",
            request_id,
            "--expected-revision",
            expected,
        ];
        if let Some(delay) = delay {
            args.extend(["--archive-after-seconds", delay]);
        }
        serde_json::from_str::<Value>(&cli(root, &args)).unwrap()
    };
    let winner_revision = winner["revision"].as_str().unwrap();
    let (closed, replayed_close) = std::thread::scope(|scope| {
        let caller = scope.spawn(|| lifecycle("close", "close", winner_revision, Some("0")));
        let current = lifecycle("close", "close", winner_revision, Some("0"));
        (caller.join().unwrap(), current)
    });
    assert_eq!(closed, replayed_close);
    assert_eq!(closed["phase"]["state"], "closed");
    assert_eq!(closed["checkpoint_revision"], winner_revision);
    assert_eq!(exact(Some(winner_revision))["packet"], winner["packet"]);
    let closed_revision = closed["revision"].as_str().unwrap();
    let too_late = create(
        "closed-write",
        "another synthetic text",
        Some(closed_revision),
    );
    assert_eq!(too_late["qualification"]["reason_code"], "session_closed");
    let archived = lifecycle("archive", "archive", closed_revision, None);
    assert_eq!(archived["phase"]["state"], "archived");
    let mut fresh = Mcp::new(root, false);
    let missing = fresh.request(
        "tools/call",
        json!({"name":"memory.session.resume_by_task", "arguments":{"task_query":"synth-task",
            "user_id":"reader", "working_state":{"branch":"review"}}}),
    );
    assert_eq!(missing["error"]["code"], -32602, "{missing}");
    assert_eq!(exact(Some(winner_revision))["packet"], winner["packet"]);
    assert_eq!(
        lifecycle("close", "close", winner_revision, Some("0")),
        closed
    );
    let restored = lifecycle(
        "restore",
        "restore",
        archived["revision"].as_str().unwrap(),
        None,
    );
    assert_eq!(restored["phase"]["state"], "open");
    assert_eq!(restored["checkpoint_revision"], winner_revision);
    assert_eq!(exact(None)["packet"], winner["packet"]);
}

#[tokio::test]
#[cfg(unix)]
async fn default_session_writes_record_actual_qualification_without_changing_the_packet() {
    use std::sync::Arc;

    use aquifer::{MemoryBackend, OkfBackend, SessionKey, SessionStore};
    use serde_json::{Value, json};

    let temp = TempDir::new("qualified-session-defaults");
    let mut mcp = Mcp::new(temp.path(), false);
    let session = json!({"user_id":"reader", "session_id":"active", "task_id":"SYNTH-TASK"});
    let saved = mcp.tool(
        "memory.store",
        json!({"content":"Preserve the café state.", "node_id":"fixture-state", "scope":"session",
            "user_id":"reader", "session_id":"active", "task_id":"SYNTH-TASK"}),
    );
    assert_eq!(saved["structuredContent"]["node_id"], "fixture-state");
    let backend = Arc::new(OkfBackend::new(temp.join("bundle")));
    let record = backend.get_node("fixture-state").await.unwrap().unwrap();
    assert_eq!(record.content, "Preserve the café state.");
    let receipt: Value =
        serde_json::from_str(&record.metadata["artesian_session_qualification"]).unwrap();
    assert_eq!(receipt["admitted"], true);
    assert_eq!(receipt["reason_code"], "qualified");
    assert_eq!(receipt["unit_ref"], "fixture-state");

    let rejected = mcp.request(
        "tools/call",
        json!({"name":"memory.store", "arguments":{"content":" \t\n ", "node_id":"empty-fixture-state", "scope":"session",
            "user_id":"reader", "session_id":"active", "task_id":"SYNTH-TASK"}}),
    );
    assert!(
        rejected.to_string().contains("empty_session_entry"),
        "{rejected}"
    );
    assert!(
        backend
            .get_node("empty-fixture-state")
            .await
            .unwrap()
            .is_none()
    );

    let mut request = session.clone();
    request["agent_id"] = json!("producer");
    request["current_task"] = json!("Preserve the accepted synthetic state.");
    let packet =
        mcp.tool("memory.session.checkpoint", request)["structuredContent"]["packet"].clone();
    drop(mcp);
    let store = SessionStore::new(backend);
    let saved = store
        .load(&SessionKey::new(
            Some("reader".into()),
            Some("active".into()),
            Some("SYNTH-TASK".into()),
        ))
        .await
        .unwrap()
        .unwrap();
    assert!(
        saved
            .qualify
            .iter()
            .any(|receipt| receipt["entry_id"] == "anchor-task"
                && receipt["policy_version"] == 1
                && receipt["reason_code"] == "qualified")
    );
    let mut fresh = Mcp::new(temp.path(), false);
    assert_eq!(
        fresh.tool("memory.session.resume", session)["structuredContent"]["packet"],
        packet
    );
}

#[test]
#[cfg(unix)]
fn session_promotion_uses_exact_admitted_evidence_and_durable_revision() {
    use serde_json::{Value, json};

    let temp = TempDir::new("session-promotion");
    let root = temp.path();
    fs::write(
        root.join("artesian.toml"),
        r#"mode = "memory"
agents = []
[memory]
backend = "okf"
root = "bundle"
project = "demo"
track_savings = false
"#,
    )
    .unwrap();
    let mut mcp = Mcp::new(root, false);
    let observation = "The synthetic cobalt filter used exactly three staged samples.";
    mcp.tool(
        "memory.store",
        json!({"content":observation,"node_id":"working-cobalt","scope":"session",
            "user_id":"reader","session_id":"active","task_id":"PROMOTE-FIXTURE"}),
    );
    let checkpoint = |mcp: &mut Mcp, id: &str, parent: Option<&str>| {
        mcp.tool(
            "memory.session.checkpoint",
            json!({"agent_id":"producer","user_id":"reader","session_id":"active","task_id":"PROMOTE-FIXTURE",
                "current_task":"Review the synthetic cobalt filter.", "goal":"synthetic cobalt filter",
                "working_state":{"branch":"review","request_id":id,"expected_revision":parent}}),
        )["structuredContent"].clone()
    };
    let first = checkpoint(&mut mcp, "first", None);
    let first_revision = first["revision"].as_str().unwrap();
    let selected_entry = |state: &Value| {
        state["packet"]["snapshot"]["entries"]
            .as_array()
            .unwrap()
            .iter()
            .find(|entry| entry["slot"] == "fact" && entry["content"] == observation)
            .expect("admitted working observation")["id"]
            .as_str()
            .unwrap()
            .to_owned()
    };
    let entry_id = selected_entry(&first);
    let curated = "The cobalt fixture validates its filter with three staged samples.";
    let original = json!({
        "user_id":"reader","session_id":"active","task_id":"PROMOTE-FIXTURE","branch":"review",
        "expected_checkpoint_revision":first_revision,"entry_id":entry_id,"slot":"fact",
        "node_id":"durable-cobalt","content":curated,"request_id":"promotion-one"
    });
    let promoted =
        mcp.tool("memory.session.promote", original.clone())["structuredContent"].clone();
    assert_eq!(promoted["checkpoint_revision"], first_revision);
    assert_eq!(promoted["node_id"], "durable-cobalt");
    assert!(promoted["predecessor_id"].is_null());
    let active = checkpoint(&mut mcp, "second", Some(first_revision));
    assert_ne!(active["revision"], first_revision);
    let cli_replay = cli(
        root,
        &[
            "session",
            "promote",
            "--backend",
            "okf",
            "--root",
            "bundle",
            "--user",
            "reader",
            "--session",
            "active",
            "--task",
            "PROMOTE-FIXTURE",
            "--branch",
            "review",
            "--expected-checkpoint-revision",
            first_revision,
            "--entry-id",
            &entry_id,
            "--slot",
            "fact",
            "--node-id",
            "durable-cobalt",
            "--content",
            curated,
            "--request-id",
            "promotion-one",
        ],
    );
    assert_eq!(
        serde_json::from_str::<Value>(&cli_replay).unwrap(),
        promoted
    );

    let mut changed_body = original.clone();
    changed_body["content"] = json!("A different proposed statement under the old identity.");
    let invalid = mcp.request(
        "tools/call",
        json!({"name":"memory.session.promote","arguments":changed_body}),
    );
    assert_eq!(invalid["error"]["code"], -32602, "{invalid}");
    assert!(invalid.to_string().contains("different"), "{invalid}");

    let mut stale = original;
    stale["request_id"] = json!("another-promotion");
    stale["node_id"] = json!("stale-source-cobalt");
    let invalid = mcp.request(
        "tools/call",
        json!({"name":"memory.session.promote","arguments":stale}),
    );
    assert_eq!(invalid["error"]["code"], -32602, "{invalid}");
    assert!(
        invalid.to_string().contains("source checkpoint is stale"),
        "{invalid}"
    );

    let replacement_text =
        "The cobalt fixture repeats the three-sample validation before publishing.";
    let revised = mcp.tool("memory.session.promote", json!({
        "user_id":"reader","session_id":"active","task_id":"PROMOTE-FIXTURE","branch":"review",
        "expected_checkpoint_revision":active["revision"],"entry_id":selected_entry(&active),"slot":"fact",
        "node_id":"durable-cobalt","content":replacement_text,"request_id":"promotion-two",
        "expected_generation_id":promoted["generation_id"]
    }))["structuredContent"].clone();
    assert_eq!(revised["predecessor_id"], promoted["generation_id"]);
    assert_ne!(revised["generation_id"], promoted["generation_id"]);
    drop(mcp);
    let mut fresh = Mcp::new(root, false);
    let current = fresh.tool(
        "memory.find",
        json!({"query":"","node_id":"durable-cobalt","user_id":"reader"}),
    );
    let hits = current["structuredContent"]["hits"].as_array().unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0]["content"], replacement_text);

    let active_revision = active["revision"].as_str().unwrap();
    let lifecycle = |action: &str, previous: &str, options: &[&str]| {
        let mut args = vec![
            "session",
            "lifecycle",
            action,
            "--backend",
            "okf",
            "--root",
            "bundle",
            "--session",
            "active",
            "--task",
            "PROMOTE-FIXTURE",
            "--user",
            "reader",
            "--branch",
            "review",
            "--request-id",
            action,
            "--expected-revision",
            previous,
        ];
        args.extend_from_slice(options);
        serde_json::from_str::<Value>(&cli(root, &args)).unwrap()
    };
    let closed = lifecycle("close", active_revision, &["--archive-after-seconds", "0"]);
    let archived = lifecycle("archive", closed["revision"].as_str().unwrap(), &[]);
    assert_eq!(archived["phase"]["state"], "archived");
    let retained = fresh.tool("memory.session.promote", json!({
        "user_id":"reader","session_id":"active","task_id":"PROMOTE-FIXTURE","branch":"review",
        "expected_checkpoint_revision":active_revision,"entry_id":selected_entry(&active),"slot":"fact",
        "node_id":"durable-archived-evidence","content":"Retain the archived fixture's accepted evidence.",
        "request_id":"promotion-after-archive"
    }))["structuredContent"].clone();
    assert_eq!(retained["checkpoint_revision"], active_revision);
    let unavailable = fresh.request("tools/call", json!({"name":"memory.session.resume","arguments":{
        "user_id":"reader","session_id":"active","task_id":"PROMOTE-FIXTURE","working_state":{"branch":"review"}
    }}));
    assert_eq!(unavailable["error"]["code"], -32602, "{unavailable}");
}

#[test]
#[cfg(unix)]
fn governed_lightweight_entry_obeys_branch_closure_and_can_be_promoted() {
    use serde_json::{Value, json};

    let temp = TempDir::new("governed-lightweight-session");
    let root = temp.path();
    fs::write(
        root.join("artesian.toml"),
        r#"mode = "memory"
agents = []
[memory]
backend = "okf"
root = "bundle"
project = "demo"
track_savings = false
"#,
    )
    .unwrap();
    let content = "Record this fixture: café.\r\nСохранить  два пробела.";
    let attempt = cli(
        root,
        &[
            "session",
            "checkpoint",
            "--session",
            "actual",
            "--task",
            "LIGHT-FIXTURE",
            "--user",
            "reader",
            "--agent-id",
            "producer",
            "--branch",
            "main",
            "--request-id",
            "direct-first",
            "--entry-id",
            "direct-fact",
            "--entry-content",
            content,
            "--backend",
            "okf",
            "--root",
            "bundle",
        ],
    );
    let first: Value = serde_json::from_str(&attempt).unwrap();
    assert_eq!(first["status"], "admitted", "{first}");
    let entries = first["packet"]["snapshot"]["entries"].as_array().unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0]["id"], "direct-fact");
    assert_eq!(entries[0]["content"], content);
    let revision = first["revision"].as_str().unwrap();
    let mut mcp = Mcp::new(root, false);
    let exact = mcp.tool("memory.session.resume", json!({
        "user_id":"reader","session_id":"actual","task_id":"LIGHT-FIXTURE","working_state":{"branch":"main"}
    }));
    assert_eq!(exact["structuredContent"]["packet"], first["packet"]);

    let lifecycle = |action: &str, previous: &str, options: &[&str]| {
        let mut args = vec![
            "session",
            "lifecycle",
            action,
            "--backend",
            "okf",
            "--root",
            "bundle",
            "--session",
            "actual",
            "--task",
            "LIGHT-FIXTURE",
            "--user",
            "reader",
            "--branch",
            "main",
            "--request-id",
            action,
            "--expected-revision",
            previous,
        ];
        args.extend_from_slice(options);
        serde_json::from_str::<Value>(&cli(root, &args)).unwrap()
    };
    let try_entry = |mcp: &mut Mcp, operation: &str, previous: &Value| {
        mcp.tool("memory.session.checkpoint", json!({
            "agent_id":"producer","user_id":"reader","session_id":"actual","task_id":"LIGHT-FIXTURE",
            "working_state":{"branch":"main","request_id":operation,"expected_revision":previous,
                "entry":{"id":"late-fact","content":"Different synthetic working text."}}
        }))["structuredContent"].clone()
    };
    let closed = lifecycle("close", revision, &["--archive-after-seconds", "0"]);
    let mut expired = Mcp::new(root, false);
    for (name, arguments) in [
        (
            "memory.session.resume",
            json!({"user_id":"reader","session_id":"actual","task_id":"LIGHT-FIXTURE","working_state":{"branch":"main"}}),
        ),
        (
            "memory.session.resume_by_task",
            json!({"user_id":"reader","task_query":"light-fixture","working_state":{"branch":"main"}}),
        ),
    ] {
        let unavailable = expired.request("tools/call", json!({"name":name,"arguments":arguments}));
        assert_eq!(unavailable["error"]["code"], -32602, "{unavailable}");
    }
    assert_eq!(
        try_entry(&mut mcp, "closed-entry", &closed["revision"])["qualification"]["reason_code"],
        "session_closed"
    );
    let archived = lifecycle("archive", closed["revision"].as_str().unwrap(), &[]);
    let rejected = try_entry(&mut mcp, "archived-entry", &archived["revision"]);
    assert_eq!(rejected["qualification"]["reason_code"], "session_closed");
    assert!(
        !rejected
            .to_string()
            .contains("Different synthetic working text.")
    );

    let plain_content = "A legacy unbranched observation.";
    let plain_arguments = json!({"content":plain_content,"node_id":"plain-fixture",
        "scope":"session","user_id":"reader","session_id":"actual","task_id":"LIGHT-FIXTURE"});
    let plain = mcp.tool("memory.store", plain_arguments.clone());
    assert_eq!(plain["structuredContent"]["node_id"], "plain-fixture");
    let plain_id = plain["structuredContent"]["id"].as_str().unwrap();
    let matching_concepts = fs::read_dir(root.join("bundle/concepts"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter_map(|path| {
            let text = fs::read_to_string(&path).ok()?;
            text.contains(plain_content).then_some((path, text))
        })
        .collect::<Vec<_>>();
    let [(stored_path, stored)] = matching_concepts.as_slice() else {
        panic!("expected one visible concept for the unbranched observation");
    };
    assert!(stored.contains("artesian_session_qualification"));
    let retry = cli(
        root,
        &[
            "memory",
            "store",
            plain_content,
            "--node-id",
            "plain-fixture",
            "--scope",
            "session",
            "--user-id",
            "reader",
            "--session-id",
            "actual",
            "--task-id",
            "LIGHT-FIXTURE",
            "--project",
            "demo",
            "--backend",
            "okf",
            "--root",
            "bundle",
        ],
    );
    assert_eq!(
        retry.trim(),
        format!("stored memory id={plain_id} node_id=plain-fixture")
    );
    let mut fresh = Mcp::new(root, false);
    let repeated = fresh.tool("memory.store", plain_arguments.clone());
    assert_eq!(repeated["structuredContent"]["id"], plain_id);
    for (field, changed) in [
        ("content", json!("A changed observation.")),
        ("tags", json!(["changed"])),
    ] {
        let mut arguments = plain_arguments.clone();
        arguments[field] = changed;
        let conflict = fresh.request(
            "tools/call",
            json!({"name":"memory.store","arguments":arguments}),
        );
        assert_eq!(conflict["error"]["code"], -32602, "{conflict}");
    }
    assert_eq!(fs::read_to_string(stored_path).unwrap(), *stored);
    let archived_stays = mcp.request("tools/call", json!({"name":"memory.session.resume","arguments":{
        "user_id":"reader","session_id":"actual","task_id":"LIGHT-FIXTURE","working_state":{"branch":"main"}
    }}));
    assert_eq!(archived_stays["error"]["code"], -32602, "{archived_stays}");

    let promotion = mcp.tool("memory.session.promote", json!({
        "user_id":"reader","session_id":"actual","task_id":"LIGHT-FIXTURE","branch":"main",
        "expected_checkpoint_revision":revision,"entry_id":"direct-fact","slot":"fact",
        "node_id":"durable-direct-fixture","content":"Curate the accepted direct observation into one synthetic fact.",
        "request_id":"promote-direct"
    }));
    assert_eq!(
        promotion["structuredContent"]["checkpoint_revision"],
        revision
    );
}

#[test]
#[cfg(unix)]
fn session_revision_qualifies_replacement_and_replays_original_proof() {
    use serde_json::{Value, json};
    use sha2::{Digest, Sha256};

    let temp = TempDir::new("session-revision-admission");
    let root = temp.path();
    let scope = json!({"node_id":"fixture-state","scope":"session","user_id":"reader",
        "session_id":"fixture","task_id":"REVISION-FIXTURE"});
    let mut mcp = Mcp::new(root, false);
    let original = "An initial synthetic session entry.";
    let mut body = scope.clone();
    body["content"] = json!(original);
    let stored = mcp.tool("memory.store", body);
    let first = stored["structuredContent"]["id"].as_str().unwrap();
    let history = |mcp: &mut Mcp| {
        mcp.tool("memory.history", scope.clone())["structuredContent"]["versions"]
            .as_array()
            .unwrap()
            .clone()
    };
    let qualification = |version: &Value| {
        let key = aquifer::revision::SESSION_QUALIFICATION_METADATA_KEY;
        serde_json::from_str::<Value>(version["body"]["metadata"][key].as_str().unwrap()).unwrap()
    };
    let initial_history = history(&mut mcp);
    assert_eq!(qualification(&initial_history[0])["admitted"], true);
    let replacement = "A corrected synthetic entry: café.\r\nСохранить  пробел.";
    let mut intent = scope.clone();
    intent["expected_generation_id"] = json!(first);
    intent["request_id"] = json!("replace-state");
    intent["content"] = json!(replacement);
    let revised = mcp.tool("memory.revise", intent.clone())["structuredContent"].clone();
    let after = history(&mut mcp);
    assert_eq!(after.len(), 2);
    assert_eq!(after[0]["body"]["content"], replacement);
    assert_eq!(after[1]["body"]["content"], original);
    assert_eq!(qualification(&after[1]), qualification(&initial_history[0]));
    let proof = qualification(&after[0]);
    assert_eq!(proof["admitted"], true);
    assert_eq!(proof["reason_code"], "qualified");
    assert_eq!(proof["expected_revision"], first);
    assert_eq!(proof["operation_ref"], "replace-state");
    assert_eq!(
        proof["entry_id"],
        format!("{:x}", Sha256::digest(replacement.as_bytes()))
    );

    let retry = cli(
        root,
        &[
            "memory",
            "revise",
            "fixture-state",
            replacement,
            "--scope",
            "session",
            "--user-id",
            "reader",
            "--session-id",
            "fixture",
            "--task-id",
            "REVISION-FIXTURE",
            "--expected",
            first,
            "--request-id",
            "replace-state",
            "--project",
            "demo",
            "--backend",
            "okf",
            "--root",
            "bundle",
        ],
    );
    assert_eq!(serde_json::from_str::<Value>(&retry).unwrap(), revised);
    drop(mcp);
    let mut fresh = Mcp::new(root, false);
    assert_eq!(history(&mut fresh), after);
    intent["content"] = json!("A different intent with the reused operation ID.");
    let conflict = fresh.request(
        "tools/call",
        json!({"name":"memory.revise","arguments":intent}),
    );
    assert_eq!(conflict["error"]["code"], -32602, "{conflict}");
    assert_eq!(history(&mut fresh), after);
}
