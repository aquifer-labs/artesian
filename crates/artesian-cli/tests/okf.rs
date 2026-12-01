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

#[test]
#[cfg(unix)]
fn plugin_mcp_writes_native_okf_and_reloads_manual_edits() {
    use serde_json::{Value, json};
    use std::{
        io::{BufRead, BufReader, Write},
        os::unix::fs::symlink,
        process::Stdio,
    };
    let temp = TempDir::new("okf-mcp");
    let root = temp.path();
    let mcp = temp.join("artesian-mcp");
    symlink(env!("CARGO_BIN_EXE_artesian"), &mcp).unwrap();
    let mut child = Command::new(mcp)
        .current_dir(root)
        .env("ARTESIAN_STATS_DIR", root.join("stats"))
        .env("ARTESIAN_MCP_LOG", root.join("mcp.log"))
        .args([
            "--plugin-memory",
            "--backend",
            "okf",
            "--root",
            "bundle",
            "--project",
            "demo",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    let mut output = BufReader::new(child.stdout.take().unwrap());
    {
        let mut rpc = |id: Option<u32>, method: &str, params: Value| -> Value {
            let mut msg = json!({"jsonrpc":"2.0","method":method,"params":params});
            if let Some(id) = id {
                msg["id"] = Value::from(id);
            }
            writeln!(input, "{msg}").unwrap();
            input.flush().unwrap();
            let Some(id) = id else { return Value::Null };
            loop {
                let mut line = String::new();
                assert_ne!(output.read_line(&mut line).unwrap(), 0, "premature MCP EOF");
                let r: Value = serde_json::from_str(&line).unwrap();
                if r["id"] == id {
                    assert!(r.get("error").is_none(), "{r}");
                    assert_ne!(r["result"]["isError"], true, "{r}");
                    return r["result"].clone();
                }
            }
        };
        rpc(
            Some(1),
            "initialize",
            json!({"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"okf-test","version":"1"}}),
        );
        rpc(None, "notifications/initialized", json!({}));
        let list = rpc(Some(2), "tools/list", json!({}));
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
        rpc(
            Some(3),
            "tools/call",
            json!({"name":"memory.store","arguments":{"node_id":"emerald-test","concept_type":"Decision","title":"Review","content":"Emerald test assertion","project":"demo"}}),
        );
        let concepts = root.join("bundle/concepts");
        let p = fs::read_dir(concepts)
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        let doc = fs::read_to_string(&p).unwrap();
        assert!(doc.contains("type: Decision"));
        fs::write(
            &p,
            doc.replace("Emerald test assertion", "Corrected emerald assertion"),
        )
        .unwrap();
        let found = rpc(
            Some(4),
            "tools/call",
            json!({"name":"memory.find","arguments":{"query":"emerald","project":"demo"}}),
        );
        assert!(found.to_string().contains("Corrected emerald assertion"));
        assert!(found.to_string().contains("unverified"));
    }
    drop(input);
    assert!(child.wait().unwrap().success());
}
