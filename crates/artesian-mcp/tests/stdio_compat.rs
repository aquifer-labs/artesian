// SPDX-License-Identifier: Apache-2.0

use std::{
    fs,
    io::{BufRead, BufReader, Write},
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
};

use artesian_test_support::TempDir;
use serde_json::{Value, json};

const ANTIGRAVITY: &str = "antigravity-client";
const FILES_CONFIG: &str = "agents = []\n[memory]\nbackend = 'files'\nroot = 'memory'\n";

struct Mcp {
    child: Child,
    input: Option<ChildStdin>,
    output: BufReader<ChildStdout>,
    id: u32,
    _temp: TempDir,
}

impl Mcp {
    fn start(args: &[&str], env_names: Option<&str>) -> Self {
        let temp = TempDir::new("mcp-stdio-compat");
        let mut command = Self::command(&temp);
        command.args(args);
        if let Some(value) = env_names {
            command.env("ARTESIAN_MCP_TOOL_NAMES", value);
        }
        Self::spawn(command, temp)
    }

    fn command(temp: &TempDir) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_artesian-mcp"));
        command
            .current_dir(temp.path())
            .env("ARTESIAN_MCP_LOG", temp.join("mcp.log"))
            .env("ARTESIAN_STATS_DIR", temp.join("stats"))
            .env_remove("ARTESIAN_MCP_TOOL_NAMES")
            .env_remove("ARTESIAN_PLUGIN_TOOLSET")
            .env("XDG_CONFIG_HOME", temp.join("settings"))
            .args(["--root", "memory", "--project", "compat"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped());
        command
    }

    fn spawn(mut command: Command, temp: TempDir) -> Self {
        let mut child = command.spawn().unwrap();
        Self {
            input: child.stdin.take(),
            output: BufReader::new(child.stdout.take().unwrap()),
            child,
            id: 0,
            _temp: temp,
        }
    }

    fn send(&mut self, message: Value) {
        let input = self.input.as_mut().unwrap();
        writeln!(input, "{message}").unwrap();
        input.flush().unwrap();
    }

    fn request(&mut self, method: &str, params: Value) -> Value {
        self.id += 1;
        let id = self.id;
        self.send(json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}));
        let mut line = String::new();
        loop {
            line.clear();
            assert_ne!(
                self.output.read_line(&mut line).unwrap(),
                0,
                "EOF awaiting {method}"
            );
            let response: Value = serde_json::from_str(&line).unwrap();
            if response["id"] == id {
                return response;
            }
        }
    }

    fn call(&mut self, method: &str, params: Value) -> Value {
        let response = self.request(method, params);
        assert!(response.get("error").is_none(), "{response}");
        assert_ne!(response["result"]["isError"], true, "{response}");
        response["result"].clone()
    }

    fn discover(&mut self) {
        let response = self.request("server/discover", json!({}));
        assert_eq!(response["error"]["code"], -32601, "{response}");
    }

    fn initialize(&mut self, name: &str) -> Value {
        let info = self.call(
            "initialize",
            json!({
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": name, "version": "v1.0.0"}
            }),
        );
        self.send(json!({"jsonrpc": "2.0", "method": "notifications/initialized"}));
        info
    }

    fn tool(&mut self, name: &str, arguments: Value) -> Value {
        self.call("tools/call", json!({"name": name, "arguments": arguments}))["structuredContent"]
            .clone()
    }
}

impl Drop for Mcp {
    fn drop(&mut self) {
        drop(self.input.take());
        let status = self.child.wait().unwrap();
        if !std::thread::panicking() {
            assert!(status.success(), "{status}");
        }
    }
}

fn assert_listing(mcp: &mut Mcp, separator: char) -> Vec<String> {
    let list = mcp.call("tools/list", json!({}));
    let tools = list["tools"].as_array().unwrap();
    let find_name = format!("memory{separator}find");
    let store_name = format!("memory{separator}store");
    let find = tools.iter().find(|tool| tool["name"] == find_name).unwrap();
    let store = tools
        .iter()
        .find(|tool| tool["name"] == store_name)
        .unwrap();
    for tool in [find, store] {
        assert_eq!(
            tool["inputSchema"]["properties"]["collection"]["type"],
            "string"
        );
    }
    assert!(!tools.iter().any(|tool| tool["name"]
        == if separator == '_' {
            "memory.find"
        } else {
            "memory_find"
        }));
    assert_eq!(
        find["inputSchema"]["properties"]["limit"]["type"],
        "integer"
    );
    assert!(
        find["inputSchema"]["properties"]["limit"]
            .get("format")
            .is_none()
    );
    assert_eq!(find["inputSchema"]["properties"]["scope"]["type"], "string");
    assert!(find["inputSchema"].get("$defs").is_none());
    assert!(find["outputSchema"].is_object());
    tools
        .iter()
        .map(|tool| tool["name"].as_str().unwrap().to_owned())
        .collect()
}

fn store_and_find(mcp: &mut Mcp, store_name: &str, find_name: &str, projects_name: Option<&str>) {
    let content = "Synthetic Antigravity wire compatibility checklist";
    let node_id = format!("compat-{store_name}");
    mcp.tool(store_name, json!({"content": content, "node_id": node_id}));
    // Run the listing before find schedules a background access writeback.
    if let Some(projects_name) = projects_name {
        assert_eq!(
            mcp.tool(projects_name, json!({}))["projects"],
            json!(["compat"])
        );
    }
    let found = mcp.tool(find_name, json!({"query": "", "node_id": node_id}));
    assert_eq!(found["hits"][0]["content"], content, "{found}");
}

#[test]
fn antigravity_discovers_lists_and_calls_underscore_tools() {
    let mut mcp = Mcp::start(&[], None);
    mcp.discover();
    let info = mcp.initialize(ANTIGRAVITY);
    assert!(
        info["instructions"]
            .as_str()
            .unwrap()
            .contains("memory_find")
    );
    assert!(assert_listing(&mut mcp, '_').len() > 2);
    store_and_find(
        &mut mcp,
        "memory_store",
        "memory_find",
        Some("memory_projects"),
    );
}

#[test]
fn antigravity_plugin_defaults_to_local_memory_tools_with_normalized_schemas() {
    let mut mcp = Mcp::start(&["--plugin-memory"], None);
    mcp.discover();
    let info = mcp.initialize(ANTIGRAVITY);
    assert!(
        info["instructions"]
            .as_str()
            .unwrap()
            .contains("memory_context")
    );
    let names = assert_listing(&mut mcp, '_');
    assert_eq!(names.len(), 41);
    for expected in [
        "memory_link",
        "memory_forget",
        "memory_retract",
        "memory_mark_used",
        "memory_annotate",
        "memory_feedback",
        "memory_timeline",
        "memory_upkeep_status",
        "okf_validate",
        "memory_neighbors",
        "memory_timeline_chain",
        "memory_session_list",
        "memory_session_lifecycle",
        "okf_export",
        "okf_import",
        "okf_verify",
    ] {
        assert!(
            names.iter().any(|name| name == expected),
            "missing {expected}"
        );
    }
    assert!(names.iter().any(|name| name == "memory_collections"));
    store_and_find(
        &mut mcp,
        "memory_store",
        "memory_find",
        Some("memory_projects"),
    );
}

#[test]
fn antigravity_minimal_plugin_lists_only_find_and_store() {
    let mut mcp = Mcp::start(&["--plugin-memory", "--plugin-toolset", "minimal"], None);
    let info = mcp.initialize(ANTIGRAVITY);
    assert!(
        info["instructions"]
            .as_str()
            .unwrap()
            .contains("memory_find and memory_store")
    );
    assert_eq!(assert_listing(&mut mcp, '_').len(), 2);
    store_and_find(&mut mcp, "memory_store", "memory_find", None);
    let absent = mcp.request(
        "tools/call",
        json!({"name": "memory_projects", "arguments": {}}),
    );
    assert_eq!(absent["error"]["code"], -32602, "{absent}");
}

#[test]
fn configured_collections_route_data_and_enforce_access_over_stdio() {
    let fixture = TempDir::new("mcp-collections");
    let config = r#"
mode = "memory"
agents = []
[memory]
backend = "files"
root = "unused-root"
collection = "personal"
project = "base-private"
track_access = true
[memory.collections.personal]
root = "personal"
project = "private"
[memory.collections.bots]
root = "bots"
[memory.collections.reference]
root = "reference"
project = "reference-project"
access = "read-write"
"#;
    let start = |config| {
        fs::write(fixture.join("artesian.toml"), config).unwrap();
        let process = TempDir::new("mcp-collections-process");
        let mut command = Mcp::command(&process);
        command
            .current_dir(fixture.path())
            .env("ARTESIAN_STATS_DIR", fixture.join("stats"))
            .args(["--plugin-memory", "--config", "artesian.toml"]);
        Mcp::spawn(command, process)
    };

    let mut setup = start(config.to_string());
    setup.initialize("codex");
    let mut reference_id = Value::Null;
    for (name, project) in [
        ("personal", "private"),
        ("bots", "shared"),
        ("reference", "reference-project"),
    ] {
        let marker = format!("{name} checklist");
        fs::create_dir_all(fixture.join(format!("{name}/memory"))).unwrap();
        fs::write(fixture.join(format!("{name}/memory/index.md")), &marker).unwrap();
        let stored = setup.tool(
            "memory.store",
            json!({
                "collection": name, "node_id": "checklist", "content": marker, "tags": [name]
            }),
        );
        let revised = setup.tool(
            "memory.revise",
            json!({
                "collection": name, "node_id": "checklist", "expected_generation_id": stored["id"],
                "request_id": "checklist-v2", "content": format!("{marker} verified")
            }),
        );
        assert_eq!(revised["node"]["project"], project);
        setup.tool(
            "memory.learn",
            json!({
                "collection": name, "title": marker, "content": "Use the checklist",
                "procedure": [{"run": "true"}]
            }),
        );
        setup.tool(
            "memory.session.checkpoint",
            json!({
                "collection": name, "agent_id": "fixture-agent", "session_id": "session",
                "task_id": "task", "current_task": marker, "next_step": "verify checklist"
            }),
        );
        setup.tool(
            "memory.anchor.set",
            json!({
                "collection": name, "current_task": marker, "next_step": "verify checklist"
            }),
        );
        setup.tool(
            "memory.kit.set",
            json!({"collection": name, "vision": marker}),
        );
        if name == "reference" {
            reference_id = revised["generation_id"].clone();
        }
    }
    drop(setup);

    let record_path = fs::read_dir(fixture.join("reference/memory"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.is_dir())
        .map(|path| path.join(format!("{}.md", reference_id.as_str().unwrap())))
        .find(|path| path.is_file())
        .unwrap();
    let reference_before = fs::read(&record_path).unwrap();

    let mut mcp = start(config.replace("access = \"read-write\"", "access = \"read-only\""));
    let info = mcp.initialize(ANTIGRAVITY);
    assert!(
        info["instructions"]
            .as_str()
            .unwrap()
            .contains("memory_collections")
    );
    assert_eq!(
        mcp.tool("memory_collections", json!({})),
        json!({
            "default": "personal",
            "collections": [
                {"name": "personal", "default_project": "private", "access": "read-write", "source": "configured"},
                {"name": "bots", "default_project": null, "access": "read-write", "source": "configured"},
                {"name": "reference", "default_project": "reference-project", "access": "read-only", "source": "configured"}
            ]
        })
    );

    let mut optional_selectors = 0;
    for tool in mcp.call("tools/list", json!({}))["tools"]
        .as_array()
        .unwrap()
    {
        let name = tool["name"].as_str().unwrap();
        assert!(!name.contains('.'));
        if !name.starts_with("memory_") || name == "memory_collections" {
            continue;
        }
        let schema = &tool["inputSchema"];
        assert_eq!(
            schema["properties"]["collection"]["type"], "string",
            "{name}: {schema}"
        );
        let rendered = schema.to_string();
        for keyword in ["$defs", "$ref", "oneOf", "anyOf", "allOf", "$schema"] {
            assert!(
                !rendered.contains(&format!("\"{keyword}\":")),
                "{name}: {schema}"
            );
        }
        assert!(
            !schema["required"]
                .as_array()
                .is_some_and(|required| required.contains(&json!("collection")))
        );
        optional_selectors += 1;
    }
    assert_eq!(optional_selectors, 35);

    for (name, project) in [
        ("personal", "private"),
        ("bots", "shared"),
        ("reference", "reference-project"),
    ] {
        let marker = format!("{name} checklist");
        let args = json!({"collection": name});
        let projects = mcp.tool("memory_projects", args.clone());
        assert_eq!(projects["collection"], name);
        if project != "shared" {
            assert!(
                projects["projects"]
                    .as_array()
                    .unwrap()
                    .contains(&json!(project))
            );
        }
        let tags = mcp.tool("memory_tags", args.clone());
        assert_eq!(tags["scope_applied"]["project"], project);
        assert_eq!(tags["scope_applied"]["collection"], name);
        let tag_rows = tags["tags"].as_array().unwrap();
        assert!(tag_rows.iter().any(|tag| tag["tag"] == name), "{tags}");
        for other in ["personal", "bots", "reference"]
            .into_iter()
            .filter(|other| *other != name)
        {
            assert!(!tag_rows.iter().any(|tag| tag["tag"] == other), "{tags}");
        }
        let found = mcp.tool(
            "memory_find",
            json!({
                "collection": name, "query": "", "node_id": "checklist"
            }),
        );
        assert_eq!(found["scope_applied"]["collection"], name);
        assert_eq!(found["scope_applied"]["project"], project);
        assert_eq!(found["hits"].as_array().unwrap().len(), 1);
        assert_eq!(found["hits"][0]["content"], format!("{marker} verified"));
        let context = mcp.tool(
            "memory_context",
            json!({"collection": name, "query": &marker, "index_chars": 120}),
        );
        assert_eq!(context["scope_applied"]["collection"], name);
        assert!(
            context["index"]
                .as_str()
                .unwrap()
                .contains(&format!("{marker} verified")),
            "{context}"
        );
        let history = mcp.tool(
            "memory_history",
            json!({"collection": name, "node_id": "checklist"}),
        );
        assert_eq!(
            history["versions"][0]["body"]["content"],
            format!("{marker} verified")
        );
        let skills = mcp.tool("memory_skills", args.clone());
        assert_eq!(skills["skills"].as_array().unwrap().len(), 1);
        assert_eq!(skills["skills"][0]["title"], marker);
        assert_eq!(
            mcp.tool(
                "memory_skill_replay",
                json!({"collection": name, "title": &marker})
            )["status"],
            "dry-run"
        );
        let resumed = mcp.tool(
            "memory_session_resume",
            json!({
                "collection": name, "session_id": "session", "task_id": "task"
            }),
        );
        assert!(
            resumed["packet"]["restored_working_state"]
                .as_str()
                .unwrap()
                .contains(&marker)
        );
        let by_task = mcp.tool(
            "memory_session_resume_by_task",
            json!({"collection": name, "task_query": "task"}),
        );
        assert_eq!(
            by_task["packet"]["restored_working_state"],
            resumed["packet"]["restored_working_state"]
        );
        assert_eq!(
            mcp.tool("memory_anchor_get", args.clone())["anchor"]["current_task"],
            marker
        );
        let kit = mcp.tool("memory_kit_get", args);
        assert_eq!(kit["vision"], marker);
        assert_eq!(kit["anchor"]["current_task"], marker);
    }

    assert_eq!(
        mcp.tool("memory_projects", json!({}))["collection"],
        "personal"
    );
    assert_eq!(
        mcp.tool("memory_anchor_get", json!({}))["anchor"]["current_task"],
        "personal checklist"
    );
    let without_arguments = mcp.call("tools/call", json!({"name": "memory_kit_get"}));
    assert_eq!(
        without_arguments["structuredContent"]["vision"],
        "personal checklist"
    );
    let answer = mcp.tool(
        "memory_answer",
        json!({"collection": "reference", "question": "reference checklist"}),
    );
    assert!(
        answer["answer"]
            .as_str()
            .unwrap()
            .contains("reference checklist")
    );
    assert!(
        mcp.tool(
            "memory_qualify",
            json!({
                "collection": "reference", "candidate": "reference checklist"
            })
        )["admitted"]
            .is_boolean()
    );
    let savings = mcp.tool("memory_savings", json!({"collection": "reference"}));
    assert!(savings["calls"].as_u64().unwrap() >= 4, "{savings}");
    let totals = mcp.tool("memory_savings", json!({}));
    assert!(totals["calls"].as_u64().unwrap() > savings["calls"].as_u64().unwrap());

    for (tool, mut args) in [
        ("memory_store", json!({"content": "blocked"})),
        (
            "memory_revise",
            json!({
                "node_id": "checklist", "expected_generation_id": reference_id,
                "request_id": "blocked", "content": "blocked"
            }),
        ),
        (
            "memory_learn",
            json!({"title": "blocked", "content": "blocked"}),
        ),
        ("memory_commit", json!({"query": "blocked"})),
        (
            "memory_session_checkpoint",
            json!({"agent_id": "fixture-agent"}),
        ),
        (
            "memory_session_checkpoint",
            json!({
                "agent_id": "fixture-agent", "working_state": {"branch": "main", "request_id": "blocked"}
            }),
        ),
        (
            "memory_session_promote",
            json!({
                "branch": "main", "expected_checkpoint_revision": "blocked", "request_id": "blocked",
                "entry_id": "blocked", "slot": "task", "node_id": "blocked", "content": "blocked"
            }),
        ),
        (
            "memory_anchor_set",
            json!({"current_task": "blocked", "next_step": "blocked"}),
        ),
        ("memory_kit_set", json!({"vision": "blocked"})),
        ("memory_dream", json!({"out": "blocked-dream"})),
    ] {
        args["collection"] = json!("reference");
        let response = mcp.request("tools/call", json!({"name": tool, "arguments": args}));
        assert_eq!(response["error"]["code"], -32602, "{tool}: {response}");
        assert!(
            response["error"]["message"]
                .as_str()
                .unwrap()
                .contains("\"reference\" is read-only"),
            "{tool}: {response}"
        );
    }
    for (tool, mut args) in [
        ("memory_find", json!({"query": "checklist"})),
        ("memory_store", json!({"content": "blocked"})),
        ("memory_anchor_get", json!({})),
        ("memory_kit_set", json!({})),
        ("memory_savings", json!({})),
    ] {
        for name in ["unlisted", "", " bots", "BOTS"] {
            args["collection"] = json!(name);
            let response = mcp.request("tools/call", json!({"name": tool, "arguments": args}));
            assert_eq!(response["error"]["code"], -32602, "{tool}: {response}");
            assert!(
                response["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("allowed collections: bots, personal, reference"),
                "{tool}: {response}"
            );
        }
    }
    drop(mcp);
    assert!(!fixture.join("blocked-dream").exists());
    assert_eq!(fs::read(record_path).unwrap(), reference_before);
}

#[test]
fn plugin_defaults_to_dotted_local_memory_even_with_full_runtime_config() {
    let temp = TempDir::new("mcp-plugin-full-config");
    fs::write(
        temp.join("artesian.toml"),
        format!("mode = 'full'\n{FILES_CONFIG}"),
    )
    .unwrap();
    let catalog = temp.join("memory/agents.json");
    let mut command = Mcp::command(&temp);
    command.args(["--plugin-memory", "--config", "artesian.toml"]);
    let mut mcp = Mcp::spawn(command, temp);
    let info = mcp.initialize("codex");
    assert!(
        info["instructions"]
            .as_str()
            .unwrap()
            .contains("memory.context")
    );
    let names = assert_listing(&mut mcp, '.');
    assert_eq!(names.len(), 41);
    for expected in [
        "memory.link",
        "memory.forget",
        "memory.retract",
        "memory.mark_used",
        "memory.annotate",
        "memory.feedback",
        "memory.timeline",
        "memory.upkeep.status",
        "okf.validate",
        "memory.neighbors",
        "memory.timeline_chain",
        "memory.session.list",
        "memory.session.lifecycle",
        "okf.export",
        "okf.import",
        "okf.verify",
    ] {
        assert!(
            names.iter().any(|name| name == expected),
            "missing {expected}"
        );
    }
    assert!(names.iter().any(|name| name == "memory.context"));
    assert!(!names.iter().any(|name| name == "agents.list"));
    assert!(!catalog.exists(), "memory mode refreshed the agent catalog");
}

#[test]
fn full_plugin_lists_orchestration_and_denies_skill_execution() {
    for (client, style, separator) in [(ANTIGRAVITY, "dotted", '.'), ("codex", "underscore", '_')] {
        let mut mcp = Mcp::start(
            &[
                "--plugin-memory",
                "--plugin-toolset",
                "full",
                "--tool-names",
                style,
            ],
            None,
        );
        let info = mcp.initialize(client);
        let instructions = info["instructions"].as_str().unwrap();
        let names = assert_listing(&mut mcp, separator);
        assert_eq!(names.len(), 61);
        assert!(names.contains(&["memory", "collections"].join(&separator.to_string())));
        for name in ["agents.list", "orchestrate.delegate", "team.run"] {
            let name = name.replace('.', &separator.to_string());
            assert!(names.contains(&name), "{names:?}");
            assert!(instructions.contains(&name), "{instructions}");
        }
        let name = ["memory", "skill", "replay"].join(&separator.to_string());
        let denied = mcp.request(
            "tools/call",
            json!({"name": name, "arguments": {"title": "unused", "execute": true}}),
        );
        assert!(
            denied.to_string().contains("skill execution is disabled"),
            "{denied}"
        );
    }
}

#[test]
fn plugin_toolset_uses_flag_env_config_preference_then_default() {
    for (flag, env, config, preference, expected) in [
        (Some("minimal"), Some("full"), Some("memory"), "full", 2),
        (None, Some("core"), Some("minimal"), "memory", 8),
        (None, Some("full"), Some("minimal"), "memory", 61),
        (None, None, Some("memory"), "minimal", 41),
        (None, None, None, "  minimal\n", 2),
        (None, None, None, "  core\n", 8),
        (None, None, None, " \n", 41),
    ] {
        let temp = TempDir::new("mcp-plugin-precedence");
        fs::create_dir_all(temp.join("settings/artesian")).unwrap();
        fs::write(temp.join("settings/artesian/plugin-toolset"), preference).unwrap();
        let setting = config.map_or(String::new(), |value| {
            format!("plugin_toolset = '{value}'\n")
        });
        fs::write(
            temp.join("artesian.toml"),
            format!("mode = 'memory'\n{setting}{FILES_CONFIG}"),
        )
        .unwrap();
        let mut command = Mcp::command(&temp);
        command.args(["--plugin-memory", "--config", "artesian.toml"]);
        if let Some(value) = flag {
            command.args(["--plugin-toolset", value]);
        }
        if let Some(value) = env {
            command.env("ARTESIAN_PLUGIN_TOOLSET", value);
        }
        let mut mcp = Mcp::spawn(command, temp);
        mcp.initialize("codex");
        assert_eq!(
            assert_listing(&mut mcp, '.').len(),
            expected,
            "{flag:?} {env:?} {config:?} {preference:?}"
        );
    }
}

#[test]
fn plugin_preference_falls_back_to_home_and_reports_invalid_values() {
    let temp = TempDir::new("mcp-plugin-home");
    fs::create_dir_all(temp.join(".config/artesian")).unwrap();
    let preference = temp.join(".config/artesian/plugin-toolset");
    fs::write(&preference, "unsupported").unwrap();
    let mut command = Mcp::command(&temp);
    command
        .env("XDG_CONFIG_HOME", "")
        .env("HOME", temp.path())
        .env("USERPROFILE", temp.path())
        .arg("--plugin-memory");
    let output = command.stdin(Stdio::null()).output().unwrap();
    assert!(!output.status.success());
    let error = String::from_utf8(output.stderr).unwrap();
    assert!(error.contains(&preference.display().to_string()), "{error}");
    assert!(
        error.contains("expected minimal, core, memory, or full"),
        "{error}"
    );

    fs::write(&preference, "minimal").unwrap();
    command.stdin(Stdio::piped());
    let mut mcp = Mcp::spawn(command, temp);
    mcp.initialize("codex");
    assert_eq!(assert_listing(&mut mcp, '.').len(), 2);
}

#[test]
fn standalone_server_ignores_plugin_toolset_environment() {
    let temp = TempDir::new("mcp-standalone-toolset");
    fs::write(
        temp.join("artesian.toml"),
        format!("mode = 'memory'\n{FILES_CONFIG}"),
    )
    .unwrap();
    let mut command = Mcp::command(&temp);
    command
        .env("ARTESIAN_PLUGIN_TOOLSET", "minimal")
        .args(["--config", "artesian.toml"]);
    let mut mcp = Mcp::spawn(command, temp);
    mcp.initialize("zed");
    assert_eq!(assert_listing(&mut mcp, '.').len(), 41);
}

#[test]
fn plugin_rejects_http_and_skill_execution_opt_in() {
    let temp = TempDir::new("mcp-plugin-guards");
    let http_expected: &[&str] = if cfg!(feature = "http") {
        &["requires a loopback bind address"]
    } else {
        &["--transport http requires building artesian-mcp with --features http"]
    };
    for (args, expected) in [
        (
            &["--transport", "http", "--bind", "0.0.0.0:8080"][..],
            http_expected,
        ),
        (
            &["--allow-skill-execution"][..],
            &[
                "cannot be used with",
                "--plugin-memory",
                "--allow-skill-execution",
            ][..],
        ),
    ] {
        let output = Mcp::command(&temp)
            .args(["--plugin-memory", "--plugin-toolset", "full"])
            .args(args)
            .stdin(Stdio::null())
            .output()
            .unwrap();
        assert!(!output.status.success());
        let error = String::from_utf8(output.stderr).unwrap();
        for message in expected {
            assert!(error.contains(message), "{error}");
        }
    }
}

#[test]
fn codex_claude_and_discovery_first_zed_keep_dotted_names_and_accept_aliases() {
    for name in ["codex", "claude-code", "zed"] {
        let mut mcp = Mcp::start(&[], None);
        if name == "zed" {
            mcp.discover();
        }
        mcp.initialize(name);
        assert_listing(&mut mcp, '.');
        for (store, find) in [
            ("memory.store", "memory.find"),
            ("memory_store", "memory_find"),
        ] {
            store_and_find(&mut mcp, store, find, None);
        }
    }
}

#[test]
fn flags_override_auto_and_environment() {
    for (name, args, env_names, separator) in [
        (
            ANTIGRAVITY,
            &["--tool-names", "dotted"][..],
            Some("underscore"),
            '.',
        ),
        (
            "codex",
            &["--tool-names", "underscore"][..],
            Some("dotted"),
            '_',
        ),
        ("unknown", &[][..], Some("underscore"), '_'),
        ("AnTiGrAvItY-client", &[][..], None, '_'),
    ] {
        let mut mcp = Mcp::start(args, env_names);
        mcp.initialize(name);
        assert_listing(&mut mcp, separator);
    }
}

#[cfg(unix)]
#[test]
fn writes_succeed_from_read_only_cwd_with_absolute_root() {
    use std::{os::unix::fs::PermissionsExt, path::PathBuf};

    struct ReadOnlyGuard(PathBuf);
    impl Drop for ReadOnlyGuard {
        fn drop(&mut self) {
            let _ = fs::set_permissions(&self.0, fs::Permissions::from_mode(0o700));
        }
    }

    let temp = TempDir::new("mcp-ro-cwd");
    let readonly_cwd = temp.join("readonly-cwd");
    let writable_root = temp.join("memory-root");
    let home = temp.join("home");
    fs::create_dir_all(&readonly_cwd).unwrap();
    fs::create_dir_all(&writable_root).unwrap();
    fs::create_dir_all(&home).unwrap();
    fs::set_permissions(&readonly_cwd, fs::Permissions::from_mode(0o500)).unwrap();
    let _guard = ReadOnlyGuard(readonly_cwd.clone());

    let mut command = Command::new(env!("CARGO_BIN_EXE_artesian-mcp"));
    command
        .current_dir(&readonly_cwd)
        .env("HOME", &home)
        .env("XDG_CACHE_HOME", temp.join("xdg-cache"))
        .env("ARTESIAN_MCP_LOG", temp.join("mcp.log"))
        .env("ARTESIAN_STATS_DIR", temp.join("stats"))
        .env("XDG_CONFIG_HOME", temp.join("settings"))
        .env_remove("ARTESIAN_LANE_LOCK_DIR")
        .env_remove("ARTESIAN_MCP_TOOL_NAMES")
        .env_remove("ARTESIAN_PLUGIN_TOOLSET")
        .args([
            "--backend",
            "files",
            "--root",
            writable_root.to_str().unwrap(),
            "--project",
            "ro-cwd",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped());

    let mut mcp = Mcp::spawn(command, temp);
    mcp.initialize("codex");

    let stored = mcp.tool(
        "memory.store",
        json!({"content": "remember write without cwd permissions"}),
    );
    assert!(stored["id"].as_str().is_some(), "{stored}");

    let canonical = mcp.tool(
        "memory.store",
        json!({"node_id": "ro-plan", "content": "plan v1"}),
    );
    let revised = mcp.tool(
        "memory.revise",
        json!({
            "node_id": "ro-plan",
            "expected_generation_id": canonical["id"],
            "request_id": "ro-plan-v2",
            "content": "plan v2"
        }),
    );
    assert_ne!(revised["generation_id"], canonical["id"]);

    mcp.tool(
        "memory.session.checkpoint",
        json!({
            "agent_id": "worker",
            "session_id": "ro-session",
            "task_id": "ro-task",
            "current_task": "Verify write path",
            "next_step": "Assert lock location"
        }),
    );
    mcp.tool(
        "memory.anchor.set",
        json!({"current_task": "Verify write path", "next_step": "Done"}),
    );
    mcp.tool("memory.kit.set", json!({"vision": "Write without cwd"}));

    assert!(
        !readonly_cwd.join(".artesian").exists(),
        "server must not write .artesian into cwd"
    );
    assert!(
        writable_root.join("locks").is_dir(),
        "lane locks should live under the configured root"
    );
}

#[cfg(unix)]
#[test]
fn explicit_lane_lock_dir_overrides_root_under_read_only_cwd() {
    use std::{os::unix::fs::PermissionsExt, path::PathBuf};

    struct ReadOnlyGuard(PathBuf);
    impl Drop for ReadOnlyGuard {
        fn drop(&mut self) {
            let _ = fs::set_permissions(&self.0, fs::Permissions::from_mode(0o700));
        }
    }

    let temp = TempDir::new("mcp-ro-cwd-override");
    let readonly_cwd = temp.join("readonly-cwd");
    let writable_root = temp.join("memory-root");
    let explicit_locks = temp.join("explicit-locks");
    fs::create_dir_all(&readonly_cwd).unwrap();
    fs::create_dir_all(&writable_root).unwrap();
    fs::set_permissions(&readonly_cwd, fs::Permissions::from_mode(0o500)).unwrap();
    let _guard = ReadOnlyGuard(readonly_cwd.clone());

    let mut command = Command::new(env!("CARGO_BIN_EXE_artesian-mcp"));
    command
        .current_dir(&readonly_cwd)
        .env("ARTESIAN_LANE_LOCK_DIR", &explicit_locks)
        .env("ARTESIAN_MCP_LOG", temp.join("mcp.log"))
        .env("ARTESIAN_STATS_DIR", temp.join("stats"))
        .env("XDG_CONFIG_HOME", temp.join("settings"))
        .args([
            "--backend",
            "files",
            "--root",
            writable_root.to_str().unwrap(),
            "--project",
            "ro-cwd-override",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped());

    let mut mcp = Mcp::spawn(command, temp);
    mcp.initialize("codex");
    mcp.tool(
        "memory.store",
        json!({"content": "explicit lane lock dir wins"}),
    );

    assert!(explicit_locks.is_dir());
    assert!(!writable_root.join("locks").exists());
    assert!(!readonly_cwd.join(".artesian").exists());
}

fn assert_exposure_and_descriptions(tools: &[Value], separator: char, expected_core: &[&str]) {
    use std::collections::BTreeSet;

    let map_name = |name: &str| name.replace('.', &separator.to_string());
    let expected_core_set: BTreeSet<String> = expected_core.iter().map(|n| map_name(n)).collect();
    let mut core_eager = BTreeSet::new();
    let mut secondary_lazy = BTreeSet::new();

    for tool in tools {
        let name = tool["name"].as_str().unwrap().to_owned();
        let meta = tool["_meta"]
            .as_object()
            .unwrap_or_else(|| panic!("missing _meta on {name}"));
        let is_core = meta["core_eager"]
            .as_bool()
            .unwrap_or_else(|| panic!("missing boolean _meta.core_eager on {name}"));
        let exposure = meta["exposure"]
            .as_str()
            .unwrap_or_else(|| panic!("missing string _meta.exposure on {name}"));
        if is_core {
            assert_eq!(exposure, "core_eager", "{name}");
            core_eager.insert(name);
        } else {
            assert_eq!(exposure, "secondary_lazy", "{name}");
            secondary_lazy.insert(name);
        }
    }

    assert_eq!(core_eager, expected_core_set);
    assert_eq!(
        secondary_lazy.len(),
        tools.len() - core_eager.len(),
        "secondary lazy count must equal total registered tools minus core eager tools"
    );

    for name in &expected_core_set {
        let tool = tools.iter().find(|t| t["name"] == *name).unwrap();
        let desc = tool["description"].as_str().unwrap();
        for required in ["WHEN TO CALL", "DO NOT CALL", "task_id", "project"] {
            assert!(
                desc.contains(required),
                "{name} description missing {required:?}: {desc}"
            );
        }
    }

    if separator == '_' {
        let store_desc = tools.iter().find(|t| t["name"] == "memory_store").unwrap()["description"]
            .as_str()
            .unwrap();
        assert!(store_desc.contains("memory_revise"), "{store_desc}");
        assert!(!store_desc.contains("memory.revise"), "{store_desc}");
        let revise_desc =
            tools.iter().find(|t| t["name"] == "memory_revise").unwrap()["description"]
                .as_str()
                .unwrap();
        assert!(revise_desc.contains("memory_store"), "{revise_desc}");
        assert!(!revise_desc.contains("memory.store"), "{revise_desc}");
    }

    for secondary in [
        "memory.mark_used",
        "memory.annotate",
        "memory.feedback",
        "memory.session.resume_by_task",
        "memory.link",
        "memory.retract",
        "memory.history",
        "okf.validate",
        "memory.neighbors",
        "memory.timeline_chain",
        "memory.session.list",
        "memory.session.lifecycle",
        "okf.export",
        "okf.import",
        "okf.verify",
    ] {
        let mapped = map_name(secondary);
        if let Some(tool) = tools.iter().find(|t| t["name"] == mapped) {
            let desc = tool["description"].as_str().unwrap();
            assert!(
                desc.contains("WHEN TO CALL:"),
                "{mapped} description missing 'WHEN TO CALL:': {desc}"
            );
        }
    }
}

#[test]
fn core_eager_exposure_and_directive_descriptions_hold_across_toolsets() {
    const CORE_EAGER: [&str; 4] = [
        "memory.context",
        "memory.store",
        "memory.revise",
        "memory.find",
    ];
    for (client, separator) in [("codex", '.'), (ANTIGRAVITY, '_')] {
        let mut mcp = Mcp::start(&["--plugin-memory"], None);
        mcp.initialize(client);
        let list = mcp.call("tools/list", json!({}));
        let tools = list["tools"].as_array().unwrap();
        assert!(tools.len() > CORE_EAGER.len());
        assert_exposure_and_descriptions(tools, separator, &CORE_EAGER);
    }

    let mut minimal = Mcp::start(&["--plugin-memory", "--plugin-toolset", "minimal"], None);
    minimal.initialize("codex");
    let list = minimal.call("tools/list", json!({}));
    let tools = list["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 2);
    assert_exposure_and_descriptions(tools, '.', &["memory.find", "memory.store"]);

    let mut core = Mcp::start(&["--plugin-memory", "--plugin-toolset", "core"], None);
    core.initialize("codex");
    let list = core.call("tools/list", json!({}));
    let tools = list["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 8);
    let mut names: Vec<&str> = tools
        .iter()
        .map(|tool| tool["name"].as_str().unwrap())
        .collect();
    names.sort_unstable();
    assert_eq!(
        names,
        vec![
            "memory.context",
            "memory.find",
            "memory.history",
            "memory.link",
            "memory.mark_used",
            "memory.retract",
            "memory.revise",
            "memory.store",
        ]
    );
}

#[test]
fn pre_init_stdin_eof_exits_zero_and_logs_clean_reason() {
    let temp = TempDir::new("mcp-pre-init-eof");
    let log_path = temp.join("mcp.log");
    let output = Mcp::command(&temp)
        .env("ARTESIAN_MCP_LOG", &log_path)
        .args(["--plugin-memory", "--plugin-toolset", "core"])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "expected exit 0 on pre-init stdin EOF, got {:?}: {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    let log = fs::read_to_string(&log_path).expect("mcp.log should exist");
    assert!(
        log.contains("shutdown reason=stdin-eof-before-init"),
        "{log}"
    );
    assert!(!log.contains("error transport/serve failed:"), "{log}");
}

#[test]
fn readme_matches_registered_tool_counts_cli_defaults_and_okf_lockfile() {
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("repo root");
    let readme = fs::read_to_string(repo_root.join("README.md")).expect("read README.md");
    let lock_text = fs::read_to_string(repo_root.join("crates/aquifer/okf-upstream.lock.toml"))
        .expect("read okf-upstream.lock.toml");

    let mut minimal_mcp = Mcp::start(&["--plugin-memory", "--plugin-toolset", "minimal"], None);
    minimal_mcp.initialize("codex");
    let minimal_count = minimal_mcp.call("tools/list", json!({}))["tools"]
        .as_array()
        .unwrap()
        .len();

    let mut memory_mcp = Mcp::start(&["--plugin-memory"], None);
    memory_mcp.initialize("codex");
    let memory_tools = memory_mcp.call("tools/list", json!({}))["tools"]
        .as_array()
        .unwrap()
        .clone();
    let memory_count = memory_tools.len();
    let core_eager_count = memory_tools
        .iter()
        .filter(|tool| tool["_meta"]["core_eager"].as_bool() == Some(true))
        .count();
    let secondary_lazy_count = memory_tools
        .iter()
        .filter(|tool| tool["_meta"]["exposure"].as_str() == Some("secondary_lazy"))
        .count();
    assert_eq!(core_eager_count + secondary_lazy_count, memory_count);

    let mut full_mcp = Mcp::start(&["--plugin-memory", "--plugin-toolset", "full"], None);
    full_mcp.initialize("codex");
    let full_count = full_mcp.call("tools/list", json!({}))["tools"]
        .as_array()
        .unwrap()
        .len();

    for needle in [
        format!("| `minimal` | **{minimal_count}** |"),
        format!("| `memory` *(default)* | **{memory_count}** | **{core_eager_count} Core Eager**"),
        format!("+ **{secondary_lazy_count} Secondary Lazy**"),
        format!("| `full` | **{full_count}** |"),
        format!(
            "All `{memory_count}` memory/OKF tools + `{}`",
            full_count - memory_count
        ),
        "default backend = Files".to_string(),
        "default backend = Qdrant".to_string(),
        "crates/aquifer/okf-upstream.lock.toml".to_string(),
    ] {
        assert!(
            readme.contains(&needle),
            "README.md missing registry-derived parity string {needle:?}"
        );
    }

    for stale in ["25 local memory tools", "full (45)", "31 tools"] {
        assert!(
            !readme.contains(stale),
            "README.md contains stale tool count string {stale:?}"
        );
    }

    let mut section = "";
    for raw_line in lock_text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            section = &line[1..line.len() - 1];
            continue;
        }
        if let Some((key, raw_val)) = line.split_once('=') {
            let key = key.trim();
            let val = raw_val.trim().trim_matches('"');
            if matches!(
                (section, key),
                ("spec", "version")
                    | ("spec", "commit")
                    | ("spec", "spec_sha256")
                    | ("knowledge_compiler_ref", "version")
                    | ("knowledge_compiler_ref", "commit")
            ) {
                assert!(
                    readme.contains(val),
                    "README.md missing okf-upstream.lock.toml pin [{section}].{key} = {val:?}"
                );
            }
        }
    }
}
