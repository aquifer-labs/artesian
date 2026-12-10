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
    assert!(tools.iter().any(|tool| tool["name"] == store_name));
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

fn store_and_find(mcp: &mut Mcp, store_name: &str, find_name: &str) {
    let content = "Synthetic Antigravity wire compatibility checklist";
    let node_id = format!("compat-{store_name}");
    mcp.tool(store_name, json!({"content": content, "node_id": node_id}));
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
    store_and_find(&mut mcp, "memory_store", "memory_find");
    assert_eq!(
        mcp.tool("memory_projects", json!({}))["projects"],
        json!(["compat"])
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
    assert_eq!(assert_listing(&mut mcp, '_').len(), 24);
    store_and_find(&mut mcp, "memory_store", "memory_find");
    assert_eq!(
        mcp.tool("memory_projects", json!({}))["projects"],
        json!(["compat"])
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
    store_and_find(&mut mcp, "memory_store", "memory_find");
    let absent = mcp.request(
        "tools/call",
        json!({"name": "memory_projects", "arguments": {}}),
    );
    assert_eq!(absent["error"]["code"], -32602, "{absent}");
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
    assert_eq!(names.len(), 24);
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
        assert_eq!(names.len(), 44);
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
        (None, Some("full"), Some("minimal"), "memory", 44),
        (None, None, Some("memory"), "minimal", 24),
        (None, None, None, "  minimal\n", 2),
        (None, None, None, " \n", 24),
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
        error.contains("expected minimal, memory, or full"),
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
    assert_eq!(assert_listing(&mut mcp, '.').len(), 24);
}

#[test]
fn plugin_rejects_http_and_skill_execution_opt_in() {
    let temp = TempDir::new("mcp-plugin-guards");
    for (args, expected) in [
        (
            &["--transport", "http"][..],
            &["--plugin-memory requires stdio"][..],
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
            store_and_find(&mut mcp, store, find);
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
