// SPDX-License-Identifier: Apache-2.0

use std::{
    io::{BufRead, BufReader, Write},
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
};

use artesian_test_support::TempDir;
use serde_json::{Value, json};

const ANTIGRAVITY: &str = "antigravity-client";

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
        let mut command = Command::new(env!("CARGO_BIN_EXE_artesian-mcp"));
        command
            .current_dir(temp.path())
            .env("ARTESIAN_MCP_LOG", temp.join("mcp.log"))
            .env("ARTESIAN_STATS_DIR", temp.join("stats"))
            .env_remove("ARTESIAN_MCP_TOOL_NAMES")
            .args(["--root", "memory", "--project", "compat"])
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped());
        if let Some(value) = env_names {
            command.env("ARTESIAN_MCP_TOOL_NAMES", value);
        }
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

fn assert_listing(mcp: &mut Mcp, separator: char) -> usize {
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
    tools.len()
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
    assert!(assert_listing(&mut mcp, '_') > 2);
    store_and_find(&mut mcp, "memory_store", "memory_find");
    assert_eq!(
        mcp.tool("memory_projects", json!({}))["projects"],
        json!(["compat"])
    );
}

#[test]
fn antigravity_plugin_lists_only_its_two_underscore_tools() {
    let mut mcp = Mcp::start(&["--plugin-memory"], None);
    mcp.discover();
    mcp.initialize(ANTIGRAVITY);
    assert_eq!(assert_listing(&mut mcp, '_'), 2);
    store_and_find(&mut mcp, "memory_store", "memory_find");
    let absent = mcp.request(
        "tools/call",
        json!({"name": "memory_projects", "arguments": {}}),
    );
    assert_eq!(absent["error"]["code"], -32602, "{absent}");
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
