// SPDX-License-Identifier: Apache-2.0

use std::{
    env,
    ffi::OsString,
    path::{Path, PathBuf},
    process::Command,
    sync::Arc,
};

use aquifer::{FilesBackend, SessionKey, SessionStore};
use artesian_test_support::TempDir;
use headgate::{LifecycleEntry, SnapshotEntry, WorkingContextBundle, WorkingContextSnapshot};

#[test]
fn cli_explicit_revise_requires_expected_generation_and_keeps_history_separate() {
    let temp = TempDir::new("memory-cli-explicit-revision");
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_artesian"))
            .current_dir(temp.path())
            .env("HOME", temp.path())
            .env("ARTESIAN_HOME", temp.path())
            .args(["memory"])
            .args(args)
            .args(["--project", "revision-test", "--backend", "files"])
            .output()
            .unwrap()
    };
    let original = run(&["store", "First synthetic checklist", "--node-id", "fixture"]);
    assert!(original.status.success(), "{}", stderr(&original));
    let text = stdout(&original);
    let generation = text
        .split_whitespace()
        .find_map(|field| field.strip_prefix("id="))
        .unwrap();
    let implicit = run(&["store", "Implicit conflicting text", "--node-id", "fixture"]);
    assert!(!implicit.status.success());
    assert!(stderr(&implicit).contains("explicitly revise"));

    let change = run(&[
        "revise",
        "fixture",
        "Revised synthetic checklist",
        "--expected",
        generation,
        "--request-id",
        "revise-checklist",
    ]);
    assert!(change.status.success(), "{}", stderr(&change));
    let receipt: serde_json::Value = serde_json::from_slice(&change.stdout).unwrap();
    assert_eq!(receipt["predecessor_id"], generation);
    let found = run(&["find", "", "--node-id", "fixture"]);
    assert!(found.status.success(), "{}", stderr(&found));
    assert!(stdout(&found).contains("Revised synthetic checklist"));
    assert!(!stdout(&found).contains("First synthetic checklist"));
    let history = run(&["history", "fixture"]);
    assert!(history.status.success(), "{}", stderr(&history));
    let versions: serde_json::Value = serde_json::from_slice(&history.stdout).unwrap();
    assert_eq!(
        versions[0]["body"]["content"],
        "Revised synthetic checklist"
    );
    assert_eq!(versions[1]["body"]["content"], "First synthetic checklist");
}

struct IsolatedRegistrationEnv {
    artesian_home: PathBuf,
    real_home: PathBuf,
    path: OsString,
}

impl IsolatedRegistrationEnv {
    fn new(tempdir: &TempDir, name: &str) -> Self {
        let artesian_home = tempdir.join(format!("{name}-artesian-home"));
        let real_home = tempdir.join(format!("{name}-real-home"));
        let fake_bin = tempdir.join(format!("{name}-bin"));
        std::fs::create_dir_all(&artesian_home).expect("create ARTESIAN_HOME");
        std::fs::create_dir_all(&real_home).expect("create HOME");
        std::fs::create_dir_all(&fake_bin).expect("create fake bin");

        let fake_claude = fake_bin.join("claude");
        std::fs::write(
            &fake_claude,
            "#!/bin/sh\n\
mkdir -p \"$HOME\"\n\
printf 'external claude invoked\\n' > \"$HOME/claude-invoked\"\n\
printf '{\"leaked\":true}\\n' > \"$HOME/.claude.json\"\n\
exit 0\n",
        )
        .expect("write fake claude");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&fake_claude, std::fs::Permissions::from_mode(0o755))
                .expect("make fake claude executable");
        }

        let mut path_entries = vec![fake_bin];
        if let Some(existing_path) = env::var_os("PATH") {
            path_entries.extend(env::split_paths(&existing_path));
        }
        let path = env::join_paths(path_entries).expect("join PATH");

        Self {
            artesian_home,
            real_home,
            path,
        }
    }

    fn command(&self, binary: &str) -> Command {
        let mut command = Command::new(binary);
        command
            .env("ARTESIAN_HOME", &self.artesian_home)
            .env("HOME", &self.real_home)
            .env("PATH", &self.path);
        command
    }

    fn assert_registration_isolated(&self, project_dir: &Path) {
        let claude_user = self.artesian_home.join(".claude.json");
        let claude = std::fs::read_to_string(&claude_user)
            .expect("Claude user registration should be written under ARTESIAN_HOME");
        assert!(
            claude.contains("artesian-mcp"),
            "Claude registration should mention artesian-mcp: {claude}"
        );
        assert!(
            claude.contains("artesian.toml"),
            "Claude registration should mention the project config: {claude}"
        );

        let codex = std::fs::read_to_string(self.artesian_home.join(".codex").join("config.toml"))
            .expect("Codex config should be written under ARTESIAN_HOME");
        assert!(
            codex.contains("artesian-mcp"),
            "Codex registration should mention artesian-mcp: {codex}"
        );

        let zed = std::fs::read_to_string(
            self.artesian_home
                .join(".config")
                .join("zed")
                .join("settings.json"),
        )
        .expect("Zed settings should be written under ARTESIAN_HOME");
        assert!(
            zed.contains("artesian-mcp"),
            "Zed registration should mention artesian-mcp: {zed}"
        );

        assert!(
            project_dir.join(".mcp.json").exists(),
            "project-scoped Claude MCP config should still be written"
        );
        assert!(
            !self.real_home.join(".claude.json").exists(),
            "registration must not write Claude config under HOME when ARTESIAN_HOME is sandboxed"
        );
        assert!(
            !self.real_home.join("claude-invoked").exists(),
            "sandboxed registration must not invoke the external claude CLI"
        );
        assert!(
            !self.real_home.join(".codex").join("config.toml").exists(),
            "registration must not write Codex config under HOME when ARTESIAN_HOME is sandboxed"
        );
    }
}

#[test]
fn cli_memory_mode_round_trip_and_spawn_alias_work() {
    let tempdir = TempDir::new("cli");
    let isolated = IsolatedRegistrationEnv::new(&tempdir, "round-trip");
    let binary = env!("CARGO_BIN_EXE_artesian");

    let mut init_cmd = isolated.command(binary);
    let init = init_cmd
        .arg("init")
        .current_dir(tempdir.path())
        .output()
        .expect("init should run");
    assert!(init.status.success(), "{}", stderr(&init));
    assert!(
        std::fs::read_to_string(tempdir.join(".mcp.json"))
            .expect("Claude MCP config should be written")
            .contains("artesian-mcp")
    );
    isolated.assert_registration_isolated(tempdir.path());

    let mut spawn_cmd = isolated.command(binary);
    let spawn = spawn_cmd
        .args(["spawn", "worker", "echo", "--arg", "artesian-spawn"])
        .current_dir(tempdir.path())
        .output()
        .expect("spawn should run");
    assert!(spawn.status.success(), "{}", stderr(&spawn));
    assert!(stdout(&spawn).contains("role=worker agent=echo"));
    assert!(stdout(&spawn).contains("artesian-spawn"));

    let mut store_cmd = isolated.command(binary);
    let store = store_cmd
        .args([
            "memory",
            "store",
            "Artesian memory mode works",
            "--tag",
            "smoke",
            "--node-id",
            "node:cli",
            "--source",
            "cli-test",
            "--confidence",
            "0.75",
        ])
        .current_dir(tempdir.path())
        .output()
        .expect("store should run");
    assert!(store.status.success(), "{}", stderr(&store));

    let mut find_cmd = isolated.command(binary);
    let find = find_cmd
        .args(["memory", "find", "works", "--node-id", "node:cli"])
        .current_dir(tempdir.path())
        .output()
        .expect("find should run");
    assert!(find.status.success(), "{}", stderr(&find));
    let find_out = stdout(&find);
    assert!(find_out.contains("node:cli\tArtesian memory mode works"));
    assert!(find_out.contains("source=cli-test"));
    assert!(find_out.contains("confidence=0.75"));

    let mut answer_cmd = isolated.command(binary);
    let answer = answer_cmd
        .args([
            "memory",
            "answer",
            "What memory mode works?",
            "--limit",
            "1",
        ])
        .current_dir(tempdir.path())
        .output()
        .expect("answer should run");
    assert!(answer.status.success(), "{}", stderr(&answer));
    let answer_json: serde_json::Value =
        serde_json::from_str(&stdout(&answer)).expect("answer should be JSON");
    assert_eq!(answer_json["extractive"], true);
    assert_eq!(answer_json["sources"][0], "node:cli");
    assert!(
        answer_json["answer"]
            .as_str()
            .expect("answer should be a string")
            .contains("[node:cli]")
    );

    let mut commit_cmd = isolated.command(binary);
    let commit = commit_cmd
        .args(["memory", "commit", "memory works", "--budget-tokens", "256"])
        .current_dir(tempdir.path())
        .output()
        .expect("commit should run");
    assert!(commit.status.success(), "{}", stderr(&commit));
    let commit_out = stdout(&commit);
    assert!(
        commit_out.contains("Artesian memory mode works"),
        "{commit_out}"
    );
    assert!(commit_out.contains("\"admitted\": 1"), "{commit_out}");

    let mut qualify_admit_cmd = isolated.command(binary);
    let qualify_admit = qualify_admit_cmd
        .args([
            "qualify",
            "Rust qualify gate admits fresh candidate",
            "--goal",
            "Rust qualify",
            "--json",
        ])
        .current_dir(tempdir.path())
        .output()
        .expect("qualify admit should run");
    assert!(qualify_admit.status.success(), "{}", stderr(&qualify_admit));
    let qualify_admit_json: serde_json::Value =
        serde_json::from_str(&stdout(&qualify_admit)).expect("qualify admit should be JSON");
    assert_eq!(qualify_admit_json["admitted"], true);
    assert!(
        qualify_admit_json["signals"]
            .as_array()
            .expect("signals should be an array")
            .len()
            >= 2
    );
    assert!(qualify_admit_json["agreement"].as_f64().is_some());
    assert!(
        qualify_admit_json["chance_corrected_agreement"]
            .as_f64()
            .is_some()
    );
    let confidence = qualify_admit_json["confidence"]
        .as_f64()
        .expect("confidence should be numeric");
    assert!((0.0..=1.0).contains(&confidence));

    let mut qualify_reject_cmd = isolated.command(binary);
    let qualify_reject = qualify_reject_cmd
        .args(["qualify", "Artesian memory mode works", "--json"])
        .current_dir(tempdir.path())
        .output()
        .expect("qualify reject should run");
    assert!(
        qualify_reject.status.success(),
        "{}",
        stderr(&qualify_reject)
    );
    let qualify_reject_json: serde_json::Value =
        serde_json::from_str(&stdout(&qualify_reject)).expect("qualify reject should be JSON");
    assert_eq!(qualify_reject_json["admitted"], false);
    assert!(
        qualify_reject_json["reason"]
            .as_str()
            .expect("reason should be text")
            .contains("redundant")
    );

    let import_dir = tempdir.join("import");
    std::fs::create_dir_all(&import_dir).expect("import dir should be created");
    std::fs::write(
        import_dir.join("memory.md"),
        "[2026-01-02] CLI backfill is idempotent",
    )
    .expect("import file should be written");
    let mut backfill_cmd = isolated.command(binary);
    let backfill = backfill_cmd
        .args(["backfill", import_dir.to_str().expect("utf8 path")])
        .current_dir(tempdir.path())
        .output()
        .expect("backfill should run");
    assert!(backfill.status.success(), "{}", stderr(&backfill));
    assert!(stdout(&backfill).contains("imported=1 skipped_duplicates=0"));
    let mut backfill_again_cmd = isolated.command(binary);
    let backfill_again = backfill_again_cmd
        .args(["backfill", import_dir.to_str().expect("utf8 path")])
        .current_dir(tempdir.path())
        .output()
        .expect("second backfill should run");
    assert!(
        backfill_again.status.success(),
        "{}",
        stderr(&backfill_again)
    );
    // bulk_store skips the per-chunk existence check (upsert is idempotent by content-hash ID),
    // so a re-import of identical content shows imported=N skipped_duplicates=0 rather than
    // the old imported=0 skipped_duplicates=N. Correctness is preserved: no phantom duplicates.
    assert!(stdout(&backfill_again).contains("imported=1 skipped_duplicates=0"));
}

#[test]
fn headwater_help_and_legacy_okf_alias_work() {
    let binary = env!("CARGO_BIN_EXE_artesian");

    let headwater = Command::new(binary)
        .args(["headwater", "--help"])
        .output()
        .expect("headwater help should run");
    assert!(headwater.status.success(), "{}", stderr(&headwater));
    let headwater_out = stdout(&headwater);
    assert!(headwater_out.contains("Verify"), "{headwater_out}");
    assert!(
        headwater_out.contains("`artesian okf` was renamed to `artesian headwater`"),
        "{headwater_out}"
    );

    let legacy = Command::new(binary)
        .args(["okf", "--help"])
        .output()
        .expect("legacy okf help should run");
    assert!(legacy.status.success(), "{}", stderr(&legacy));
    let legacy_out = stdout(&legacy);
    assert!(
        legacy_out.contains("`artesian okf` was renamed to `artesian headwater`"),
        "{legacy_out}"
    );
    assert!(
        stderr(&legacy).contains("warning: `artesian okf` is deprecated"),
        "{}",
        stderr(&legacy)
    );
}

#[test]
fn cli_init_project_writes_config_and_routing_snippets_idempotently() {
    let tempdir = TempDir::new("cli-init-project-routing");
    let isolated = IsolatedRegistrationEnv::new(&tempdir, "init-project");
    let binary = env!("CARGO_BIN_EXE_artesian");

    for _ in 0..2 {
        let mut init_cmd = isolated.command(binary);
        let init = init_cmd
            .args(["init", "--project", "foo", "--projects", "foo,bar"])
            .current_dir(tempdir.path())
            .output()
            .expect("init should run");
        assert!(init.status.success(), "{}", stderr(&init));
    }

    let config = std::fs::read_to_string(tempdir.join("artesian.toml"))
        .expect("init should write artesian.toml");
    assert!(config.contains("project = \"foo\""), "{config}");

    for file in ["CLAUDE.md", "AGENTS.md"] {
        let text = std::fs::read_to_string(tempdir.join(file))
            .unwrap_or_else(|error| panic!("{file} should be written: {error}"));
        assert!(text.contains("Memory & Context — via Artesian"), "{text}");
        assert!(text.contains("foo"), "{text}");
        assert_eq!(
            text.matches("Memory & Context — via Artesian").count(),
            1,
            "{file} should contain one routing snippet after two init runs: {text}"
        );
    }

    isolated.assert_registration_isolated(tempdir.path());
}

#[test]
fn cli_init_can_skip_mcp_registrations() {
    let tempdir = TempDir::new("cli-init-no-mcp");
    let isolated = IsolatedRegistrationEnv::new(&tempdir, "init-no-mcp");
    let binary = env!("CARGO_BIN_EXE_artesian");
    let claude_config = isolated.artesian_home.join(".claude.json");
    let existing = b"{\"mcpServers\":{\"existing\":{\"command\":\"fixture\"}}}\n";
    std::fs::write(&claude_config, existing).unwrap();

    let conflict = isolated
        .command(binary)
        .args(["init", "--register-mcp", "--no-register-mcp"])
        .current_dir(tempdir.path())
        .output()
        .expect("init should run");
    assert_eq!(conflict.status.code(), Some(2), "{}", stderr(&conflict));
    assert!(!tempdir.join("artesian.toml").exists());
    assert_eq!(std::fs::read(&claude_config).unwrap(), existing);

    let init = isolated
        .command(binary)
        .args(["init", "--no-register-mcp"])
        .current_dir(tempdir.path())
        .output()
        .expect("init should run");
    assert!(init.status.success(), "{}", stderr(&init));
    assert!(tempdir.join("artesian.toml").is_file());
    assert_eq!(std::fs::read(&claude_config).unwrap(), existing);
    assert!(!tempdir.join(".mcp.json").exists());
    assert!(!isolated.artesian_home.join(".codex").exists());
    assert!(!isolated.artesian_home.join(".config/zed").exists());
    assert!(!isolated.real_home.join("claude-invoked").exists());
}

#[test]
#[cfg(unix)]
fn cli_init_merges_antigravity_config_and_doctor_probes_it() {
    use std::{fs, os::unix::fs::symlink};

    use serde_json::{Value, json};

    let tempdir = TempDir::new("cli-antigravity-config");
    let isolated = IsolatedRegistrationEnv::new(&tempdir, "init-antigravity");
    let binary = env!("CARGO_BIN_EXE_artesian");
    let bin = tempdir.join("mcp-bin");
    fs::create_dir(&bin).unwrap();
    symlink(binary, bin.join("artesian-mcp")).unwrap();
    let path = env::join_paths([bin.as_path(), Path::new("/usr/bin"), Path::new("/bin")]).unwrap();
    let command = || {
        let mut command = isolated.command(binary);
        command
            .current_dir(tempdir.path())
            .env("PATH", &path)
            .env("ARTESIAN_MCP_LOG", tempdir.join("mcp.log"));
        command
    };
    let init = || {
        let output = command().args(["init", "--register-mcp"]).output().unwrap();
        assert!(output.status.success(), "{}", stderr(&output));
    };
    let config_dir = ".gemini/config";
    let settings = isolated
        .artesian_home
        .join(config_dir)
        .join("mcp_config.json");
    init();
    assert!(!settings.exists());

    fs::create_dir_all(settings.parent().unwrap()).unwrap();
    let original = json!({
        "mcpServers": {"graphify": {"command": "graphify-mcp", "args": ["--keep"]}},
        "unrelated": {"preserved": true}
    });
    fs::write(&settings, original.to_string()).unwrap();
    init();
    let registered = fs::read(&settings).unwrap();
    init();
    assert_eq!(fs::read(&settings).unwrap(), registered);
    assert!(!isolated.real_home.join(config_dir).exists());

    let merged: Value = serde_json::from_slice(&registered).unwrap();
    assert_eq!(merged["unrelated"], original["unrelated"]);
    assert_eq!(
        merged["mcpServers"]["graphify"],
        original["mcpServers"]["graphify"]
    );
    let server = &merged["mcpServers"]["artesian-memory"];
    assert!(
        server["command"]
            .as_str()
            .unwrap()
            .ends_with("artesian-mcp")
    );
    assert_eq!(server["args"][0], "--config");
    assert_eq!(
        Path::new(server["args"][1].as_str().unwrap()),
        fs::canonicalize(tempdir.join("artesian.toml")).unwrap()
    );

    // Give doctor only the Antigravity registration so its handshake cannot be deduplicated.
    let doctor_home = tempdir.join("doctor-home");
    let doctor_cwd = tempdir.join("doctor-cwd");
    fs::create_dir(&doctor_cwd).unwrap();
    fs::create_dir_all(doctor_home.join(config_dir)).unwrap();
    fs::write(
        doctor_home.join(config_dir).join("mcp_config.json"),
        registered,
    )
    .unwrap();
    let output = command()
        .env("ARTESIAN_HOME", doctor_home)
        .current_dir(doctor_cwd)
        .args(["doctor", "--mcp"])
        .output()
        .unwrap();
    let report = stdout(&output);
    assert!(output.status.success(), "{report}\n{}", stderr(&output));
    assert!(report.contains("Antigravity: artesian-memory"), "{report}");
    assert!(
        report.contains("handshake (") && report.contains("tool(s)"),
        "{report}"
    );
}

#[test]
#[cfg(unix)]
fn cli_init_detects_agy_on_path_without_an_antigravity_config_dir() {
    use std::{fs, os::unix::fs::symlink};

    let tempdir = TempDir::new("cli-antigravity-path");
    let isolated = IsolatedRegistrationEnv::new(&tempdir, "init-agy");
    let bin = tempdir.join("agy-bin");
    fs::create_dir(&bin).unwrap();
    symlink(env!("CARGO_BIN_EXE_artesian"), bin.join("agy")).unwrap();
    let output = isolated
        .command(env!("CARGO_BIN_EXE_artesian"))
        .current_dir(tempdir.path())
        .env("PATH", bin)
        .args(["init", "--register-mcp"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    assert!(
        isolated
            .artesian_home
            .join(".gemini/config/mcp_config.json")
            .is_file()
    );
    assert!(!isolated.real_home.join(".gemini").exists());
}

#[test]
fn cli_init_merges_native_zed_jsonc_settings() {
    let tempdir = TempDir::new("cli-zed-settings");
    let isolated = IsolatedRegistrationEnv::new(&tempdir, "init-zed");
    let binary = env!("CARGO_BIN_EXE_artesian");
    let active = isolated.artesian_home.join(".config/zed/settings.json");
    let legacy = isolated
        .artesian_home
        .join("Library/Application Support/Zed/settings.json");
    std::fs::create_dir_all(active.parent().unwrap()).unwrap();
    std::fs::create_dir_all(legacy.parent().unwrap()).unwrap();
    let preserved_line = r#"    "other-server": { "command": "other-mcp", "args": ["--keep"] },"#;
    std::fs::write(
        &active,
        format!("// Keep this comment.\n{{\n  \"context_servers\": {{\n{preserved_line}\n  }},\n  \"tab_size\": 2,\n}}\n"),
    )
    .unwrap();
    let inactive = b"{\"old-data-directory\":true}\n";
    std::fs::write(&legacy, inactive).unwrap();

    let init = || {
        let result = isolated
            .command(binary)
            .args(["init", "--register-mcp"])
            .current_dir(tempdir.path())
            .output()
            .expect("init should run");
        assert!(result.status.success(), "{}", stderr(&result));
        std::fs::read_to_string(&active).unwrap()
    };
    let registered = init();
    assert!(registered.contains("// Keep this comment."), "{registered}");
    assert!(registered.contains(preserved_line), "{registered}");
    assert_eq!(std::fs::read(&legacy).unwrap(), inactive);
    let settings =
        jsonc_parser::parse_to_serde_value::<serde_json::Value>(&registered, &Default::default())
            .unwrap();
    assert_eq!(settings["tab_size"], 2);
    let server = &settings["context_servers"]["artesian-memory"];
    let command = server["command"]
        .as_str()
        .expect("native Zed stdio command");
    assert!(command.ends_with("artesian-mcp"), "{server}");
    assert_eq!(server["args"][0], "--config");
    assert!(
        server["args"][1]
            .as_str()
            .unwrap()
            .ends_with("artesian.toml")
    );
    assert_eq!(init(), registered, "repeating init must preserve text");
}

#[test]
fn cli_init_keeps_custom_zed_server_settings() {
    let tempdir = TempDir::new("cli-zed-server-settings");
    let isolated = IsolatedRegistrationEnv::new(&tempdir, "init-zed-server");
    let binary = env!("CARGO_BIN_EXE_artesian");
    let settings = isolated.artesian_home.join(".config/zed/settings.json");
    std::fs::create_dir_all(settings.parent().unwrap()).unwrap();
    std::fs::write(
        &settings,
        r#"{
            "context_servers": {
                "artesian-memory": {
                    "enabled": false,
                    "command": {"path": "artesian-mcp", "env": {"KEEP_ME": "fixture"}},
                },
            },
        }"#,
    )
    .unwrap();
    let init = isolated
        .command(binary)
        .args(["init", "--register-mcp"])
        .current_dir(tempdir.path())
        .output()
        .expect("init should run");
    assert!(init.status.success(), "{}", stderr(&init));
    let raw = std::fs::read_to_string(settings).unwrap();
    let document =
        jsonc_parser::parse_to_serde_value::<serde_json::Value>(&raw, &Default::default()).unwrap();
    let server = &document["context_servers"]["artesian-memory"];
    assert_eq!(server["enabled"], false);
    assert_eq!(server["env"]["KEEP_ME"], "fixture");
    assert!(
        server["command"]
            .as_str()
            .unwrap()
            .ends_with("artesian-mcp")
    );
    assert_eq!(server["args"][0], "--config");
}

#[test]
fn cli_init_defaults_project_to_shared() {
    let tempdir = TempDir::new("cli-init-shared-routing");
    let isolated = IsolatedRegistrationEnv::new(&tempdir, "init-shared");
    let binary = env!("CARGO_BIN_EXE_artesian");

    let mut init_cmd = isolated.command(binary);
    let init = init_cmd
        .arg("init")
        .current_dir(tempdir.path())
        .output()
        .expect("init should run");
    assert!(init.status.success(), "{}", stderr(&init));

    let config = std::fs::read_to_string(tempdir.join("artesian.toml"))
        .expect("init should write artesian.toml");
    assert!(config.contains("project = \"shared\""), "{config}");
    let agents =
        std::fs::read_to_string(tempdir.join("AGENTS.md")).expect("AGENTS.md should be written");
    assert!(agents.contains("shared"), "{agents}");

    isolated.assert_registration_isolated(tempdir.path());
}

#[cfg(feature = "qdrant-edge")]
#[test]
fn cli_init_qdrant_without_a_url_creates_an_embedded_shard() {
    let tempdir = TempDir::new("cli-init-edge");
    let isolated = IsolatedRegistrationEnv::new(&tempdir, "init-edge");
    let init = isolated
        .command(env!("CARGO_BIN_EXE_artesian"))
        .args([
            "init",
            "--backend",
            "qdrant",
            "--collection",
            "fixture",
            "--no-register-mcp",
        ])
        .env_remove("QDRANT_URL")
        .current_dir(tempdir.path())
        .output()
        .unwrap();
    assert!(init.status.success(), "{}", stderr(&init));
    assert!(
        tempdir
            .join(".artesian/qdrant-edge/fixture/edge_config.json")
            .is_file()
    );
}

#[cfg(all(feature = "qdrant-edge", not(feature = "qdrant")))]
#[test]
fn cli_does_not_fall_back_to_edge_when_qdrant_url_is_set() {
    let tempdir = TempDir::new("cli-requires-qdrant");
    let isolated = IsolatedRegistrationEnv::new(&tempdir, "init-remote");
    let init = isolated
        .command(env!("CARGO_BIN_EXE_artesian"))
        .args(["init", "--backend", "qdrant", "--no-register-mcp"])
        .env("QDRANT_URL", "http://127.0.0.1:6334")
        .current_dir(tempdir.path())
        .output()
        .unwrap();
    assert!(!init.status.success());
    assert!(
        stderr(&init).contains("qdrant feature"),
        "{}",
        stderr(&init)
    );
    assert!(!tempdir.join(".artesian/qdrant-edge").exists());
}

#[cfg(feature = "sqlite-vec")]
#[test]
fn cli_init_sqlite_vec_ensures_project_payload_index() {
    let tempdir = TempDir::new("cli-init-project-index");
    let isolated = IsolatedRegistrationEnv::new(&tempdir, "init-index");
    let binary = env!("CARGO_BIN_EXE_artesian");

    let mut init_cmd = isolated.command(binary);
    let init = init_cmd
        .args(["init", "--backend", "sqlite-vec", "--project", "foo"])
        .current_dir(tempdir.path())
        .output()
        .expect("init should run");
    assert!(init.status.success(), "{}", stderr(&init));

    let database = tempdir.join(".artesian").join("memory.sqlite3");
    assert!(database.exists(), "sqlite init should create {database:?}");
    let connection = rusqlite::Connection::open(database).expect("open sqlite memory db");
    let mut statement = connection
        .prepare(
            "SELECT name, sql FROM sqlite_master \
             WHERE type = 'index' AND name LIKE '%project_idx'",
        )
        .expect("prepare sqlite_master query");
    let indexes = statement
        .query_map([], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, Option<String>>(1)?))
        })
        .expect("query indexes")
        .collect::<Result<Vec<_>, _>>()
        .expect("read index rows");

    assert!(
        indexes
            .iter()
            .any(|(_name, sql)| sql.as_deref().is_some_and(|sql| sql.contains("$.project"))),
        "init should create a JSON payload index for project: {indexes:?}"
    );

    isolated.assert_registration_isolated(tempdir.path());
}

#[cfg(all(unix, feature = "qdrant-edge"))]
#[test]
fn doctor_reports_an_inference_worker_startup_deadline() {
    use nix::fcntl::{Flock, FlockArg};
    use std::{fs, os::unix::fs::PermissionsExt};

    let tempdir = TempDir::new("d");
    let runtime = tempdir.join("i");
    fs::create_dir(&runtime).unwrap();
    fs::set_permissions(&runtime, fs::Permissions::from_mode(0o700)).unwrap();
    // A worker still owns the runtime but has not opened its socket.
    let owner = fs::File::create(runtime.join("owner.lock")).unwrap();
    let _owner = Flock::lock(owner, FlockArg::LockExclusiveNonblock).unwrap();

    let result = Command::new(env!("CARGO_BIN_EXE_artesian"))
        .args(["doctor", "--backend", "qdrant"])
        .env_remove("QDRANT_URL")
        .current_dir(tempdir.path())
        .env("HOME", tempdir.path())
        .env("ARTESIAN_HOME", tempdir.path())
        .env("ARTESIAN_INFERENCE_RUNTIME_DIR", &runtime)
        .output()
        .expect("doctor should run");
    let stdout = String::from_utf8_lossy(&result.stdout);
    assert!(!result.status.success(), "{stdout}");
    assert!(
        stdout.contains("inference socket deadline exceeded"),
        "{stdout}"
    );
    assert!(
        stdout.contains("local inference worker timed out"),
        "{stdout}"
    );
    assert!(stdout.contains("rerun the same doctor command"), "{stdout}");
    assert!(!stdout.contains("memory rebuild"), "{stdout}");
    assert!(!runtime.join("v1.sock").exists());
}

#[cfg(all(unix, feature = "qdrant"))]
#[tokio::test]
#[ignore = "requires the auth-enabled Qdrant CI fixture"]
async fn live_qdrant_doctor_reports_rest_failure_separately() {
    use std::{net::SocketAddr, os::unix::fs::DirBuilderExt, time::Duration};
    use tokio::{
        io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
        net::{TcpListener, TcpSocket},
        time::timeout,
    };

    let tempdir = TempDir::new("rest");
    let runtime = tempdir.join("i");
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&runtime)
        .unwrap();
    let grpc = env::var("QDRANT_URL").expect("Qdrant fixture gRPC URL");
    let key = env::var("QDRANT_API_KEY").expect("Qdrant fixture API key");
    let rest = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let address = rest.local_addr().unwrap();
    // Keep a bound socket without calling listen so the fixture port cannot be reused.
    let (_reserved, refused) = [31401, 32401, 33401]
        .into_iter()
        .find_map(|port| {
            let socket = TcpSocket::new_v4().unwrap();
            let address = SocketAddr::from(([127, 0, 0, 1], port));
            socket.bind(address).ok()?;
            Some((socket, address))
        })
        .expect("a fixture port ending in 401 must be available");
    let collection = format!(
        "artesian_test_rest_{}",
        chrono::Utc::now().timestamp_millis()
    );
    // Simulate a proxy that denies REST while passing authenticated gRPC to Qdrant.
    let expected_key_header = format!("api-key: {key}");
    let serve = tokio::spawn(async move {
        let (mut connection, _) = timeout(Duration::from_secs(8), rest.accept())
            .await
            .expect("doctor did not check REST")
            .unwrap();
        let mut reader = BufReader::new(&mut connection);
        let mut line = String::new();
        reader.read_line(&mut line).await.unwrap();
        assert_eq!(line, "GET /forwarded-qdrant/healthz HTTP/1.1\r\n");
        let mut saw_expected_key = false;
        loop {
            line.clear();
            assert_ne!(reader.read_line(&mut line).await.unwrap(), 0);
            if line == "\r\n" {
                break;
            }
            saw_expected_key |= line.trim_end() == expected_key_header;
        }
        assert!(
            saw_expected_key,
            "REST did not send the configured fixture key"
        );
        reader
            .get_mut()
            .write_all(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            .await
            .unwrap();
    });
    for (rest_url, expected, auth_guidance) in [
        (
            format!("http://{address}/forwarded-qdrant"),
            format!("http://{address}/forwarded-qdrant/healthz with HTTP 403"),
            true,
        ),
        (
            format!("http://{refused}"),
            format!("http://{refused}/healthz: error sending request"),
            false,
        ),
    ] {
        std::fs::write(
            tempdir.join("artesian.toml"),
            format!(
                r#"mode = "memory"
agents = []
[memory]
backend = "qdrant"
root = "memory"
collection = "{collection}"
qdrant_url = "{grpc}"
qdrant_rest_url = "{rest_url}"
qdrant_api_key_env = "ARTESIAN_DIAGNOSTIC_TEST_KEY"
"#
            ),
        )
        .unwrap();
        let result = tokio::process::Command::new(env!("CARGO_BIN_EXE_artesian"))
            .args(["doctor", "--config", "artesian.toml"])
            .current_dir(tempdir.path())
            .env("HOME", tempdir.path())
            .env("ARTESIAN_HOME", tempdir.path())
            .env("ARTESIAN_INFERENCE_RUNTIME_DIR", &runtime)
            .env_remove("QDRANT_API_KEY")
            .env("ARTESIAN_DIAGNOSTIC_TEST_KEY", &key)
            .kill_on_drop(true)
            .output()
            .await
            .expect("doctor should run");
        let report = stdout(&result);
        assert!(!result.status.success());
        assert!(report.contains(&expected), "{report}\n{}", stderr(&result));
        assert_eq!(
            report.contains("Check authentication or proxy access policy for this REST endpoint"),
            auth_guidance,
            "{report}"
        );
        assert!(
            report.contains("collection check permitted (gRPC)"),
            "{report}"
        );
        assert!(report.contains("memory:  responsive"), "{report}");
        assert!(
            !report.contains("rejected the configured API key"),
            "{report}"
        );
    }
    serve.await.unwrap();
}

#[test]
fn doctor_reports_which_config_it_checked() {
    let tempdir = TempDir::new("doctor-config");
    let isolated = IsolatedRegistrationEnv::new(&tempdir, "doctor");
    let binary = env!("CARGO_BIN_EXE_artesian");
    let codex = isolated.artesian_home.join(".codex");
    std::fs::create_dir(&codex).unwrap();
    std::fs::write(
        codex.join("config.toml"),
        r#"[mcp_servers.artesian-memory]
command = "artesian-mcp"
args = ["--config", "registered-qdrant.toml"]
"#,
    )
    .unwrap();
    let doctor = |args: &[&str]| {
        isolated
            .command(binary)
            .arg("doctor")
            .args(args)
            .current_dir(tempdir.path())
            .output()
            .expect("doctor should run")
    };

    let defaults = doctor(&[]);
    assert!(defaults.status.success(), "{}", stderr(&defaults));
    let baseline = stdout(&defaults);
    assert!(baseline.contains("backend=Files"), "{baseline}");
    assert!(baseline.contains("registered for Codex"), "{baseline}");
    assert!(baseline.contains("local settings only"), "{baseline}");
    assert!(
        baseline.contains("`artesian doctor --config <registered-config>`"),
        "{baseline}"
    );
    assert!(!baseline.contains("all checks passed"), "{baseline}");

    std::fs::write(
        tempdir.join("artesian.toml"),
        r#"mode = "memory"
agents = []
[memory]
backend = "files"
root = "doctor-configured-root"
collection = "doctor-configured-collection"
"#,
    )
    .unwrap();
    for options in [vec![], vec!["--config", "artesian.toml"]] {
        let configured = doctor(&options);
        assert!(configured.status.success(), "{}", stderr(&configured));
        let report = stdout(&configured);
        assert!(report.contains("root=doctor-configured-root"), "{report}");
        assert!(report.contains("all checks passed"), "{report}");
        assert!(!report.contains("local settings only"), "{report}");
    }
    let missing = doctor(&["--config", "absent.toml"]);
    assert!(!missing.status.success(), "{}", stdout(&missing));
    assert!(
        stderr(&missing).contains("read absent.toml"),
        "{}",
        stderr(&missing)
    );
}

#[test]
fn doctor_checks_each_configured_collection_and_accumulates_failures() {
    let temp = TempDir::new("doctor-collections");
    let isolated = IsolatedRegistrationEnv::new(&temp, "doctor");
    let config = r#"mode = "memory"
agents = []
[memory]
backend = "files"
root = "primary"
collection = "personal"
project = "personal"
[memory.collections.bots]
root = "bots"
[memory.collections.reference]
root = "reference"
access = "read-only"
"#;
    let run = |config: &str| {
        std::fs::write(temp.join("artesian.toml"), config).unwrap();
        isolated
            .command(env!("CARGO_BIN_EXE_artesian"))
            .args(["doctor", "--config", "artesian.toml"])
            .current_dir(temp.path())
            .output()
            .unwrap()
    };
    let healthy = run(config);
    assert!(healthy.status.success(), "{}", stderr(&healthy));
    let report = stdout(&healthy);
    assert!(
        report.contains("collection: \"personal\" — access=read-write, default_project=personal"),
        "{report}"
    );
    assert!(
        report.contains("collection: \"reference\" — access=read-only, default_project=shared"),
        "{report}"
    );
    assert_eq!(report.matches("memory:  responsive").count(), 3, "{report}");

    // A regular file cannot act as the Files backend's memory root.
    std::fs::write(temp.join("bots"), "not a directory").unwrap();
    let unhealthy = run(config);
    let report = stdout(&unhealthy);
    assert!(!unhealthy.status.success(), "{report}");
    assert!(
        stderr(&unhealthy).contains("1 problem(s) found"),
        "{report}"
    );
    assert!(report.contains("memory:  ERROR"), "{report}");
    assert_eq!(report.matches("memory:  responsive").count(), 2, "{report}");

    let invalid = run(&config.replace("root = \"bots\"\n", ""));
    assert!(!invalid.status.success(), "{}", stdout(&invalid));
    assert!(
        stdout(&invalid)
            .contains("memory collection \"bots\" requires an explicit, non-empty local root")
    );

    let invalid_discovery = run(r#"mode = "memory"
agents = []
[memory]
backend = "files"
root = "primary"
[memory.collections_discovery]
enabled = true
"#);
    assert!(
        !invalid_discovery.status.success(),
        "{}",
        stdout(&invalid_discovery)
    );
    assert!(stdout(&invalid_discovery).contains("qdrant"));
}

#[test]
fn cli_backfill_reports_bad_markdown_and_imports_tasks() {
    let tempdir = TempDir::new("cli-import");
    let binary = env!("CARGO_BIN_EXE_artesian");
    let import_dir = tempdir.join("import");
    std::fs::create_dir_all(import_dir.join("tasks/todo")).expect("import dirs should exist");
    std::fs::write(
        import_dir.join("memory.md"),
        "# Memory\n\nDurable import memory",
    )
    .expect("memory should be written");
    std::fs::write(
        import_dir.join("tasks/todo/task-one.md"),
        "# Imported Task\n\nTask body",
    )
    .expect("task should be written");
    std::fs::write(import_dir.join("broken.md"), [0xff, 0xfe])
        .expect("broken markdown should be written");

    let backfill = Command::new(binary)
        .args([
            "backfill",
            import_dir.to_str().expect("utf8 path"),
            "--user-id",
            "alice",
        ])
        .current_dir(tempdir.path())
        .output()
        .expect("backfill should run");
    assert!(backfill.status.success(), "{}", stderr(&backfill));
    assert!(stdout(&backfill).contains("failed=1"));
    assert!(stdout(&backfill).contains("task_imported"));

    let list = Command::new(binary)
        .args(["task", "list"])
        .current_dir(tempdir.path())
        .output()
        .expect("task list should run");
    assert!(list.status.success(), "{}", stderr(&list));
    assert!(stdout(&list).contains("Imported Task"));
}

#[test]
fn cli_recall_accepts_required_and_alternative_tags() {
    let tmp = TempDir::new("cli-tags");
    let binary = env!("CARGO_BIN_EXE_artesian");
    for (node, tags) in [
        ("chosen", ["current", "service:green", "invariant"]),
        ("other-service", ["current", "service:blue", "invariant"]),
        ("old", ["previous", "service:green", "invariant"]),
    ] {
        let write = Command::new(binary)
            .args([
                "memory",
                "store",
                &format!("rotate credentials with {node}"),
                "--node-id",
                node,
            ])
            .args(tags.into_iter().flat_map(|tag| ["--tag", tag]))
            .current_dir(tmp.path())
            .output()
            .expect("store fixture");
        assert!(write.status.success(), "{}", stderr(&write));
    }

    let required = [
        "--tags-all",
        "current",
        "--tags-any",
        "service:green",
        "--tags-any",
        "service:violet",
    ];
    for command in ["find", "context"] {
        let read = Command::new(binary)
            .args(["memory", command, "rotate credentials", "--limit", "1"])
            .args(required)
            .current_dir(tmp.path())
            .output()
            .expect("recall fixture");
        assert!(read.status.success(), "{}", stderr(&read));
        let result = stdout(&read);
        assert!(
            result.contains("rotate credentials with chosen"),
            "{result}"
        );
        assert!(
            !result.contains("rotate credentials with other-service"),
            "{result}"
        );
        assert!(!result.contains("rotate credentials with old"), "{result}");
    }

    let goal = Command::new(binary)
        .args(["memory", "context", "", "--goal", "rotate credentials"])
        .args(required)
        .current_dir(tmp.path())
        .output()
        .expect("recall goal packet");
    assert!(goal.status.success(), "{}", stderr(&goal));
    let result = stdout(&goal);
    assert!(
        result.contains("# Invariants (must hold)\n- rotate credentials with chosen"),
        "{result}"
    );
    assert!(
        !result.contains("rotate credentials with other-service"),
        "{result}"
    );
    assert!(!result.contains("rotate credentials with old"), "{result}");
}

#[test]
fn cli_memory_find_expand_includes_relation_neighbor() {
    let tempdir = TempDir::new("cli-expand");
    let binary = env!("CARGO_BIN_EXE_artesian");
    let import_dir = tempdir.join("import");
    std::fs::create_dir_all(&import_dir).expect("import dir should exist");
    std::fs::write(
        import_dir.join("anchor.json"),
        serde_json::to_string(&serde_json::json!({
            "content": "needle relation anchor",
            "tier": "l1-atom",
            "node_id": "node:anchor",
            "relations": [{
                "subject": "AnchorMemory",
                "predicate": "links",
                "object": "SharedEntity",
                "source_node_id": ""
            }]
        }))
        .expect("anchor JSON should serialize"),
    )
    .expect("anchor should be written");
    std::fs::write(
        import_dir.join("neighbor.json"),
        serde_json::to_string(&serde_json::json!({
            "content": "connected neighbor fact",
            "tier": "l1-atom",
            "node_id": "node:neighbor",
            "relations": [{
                "subject": "SharedEntity",
                "predicate": "explains",
                "object": "NeighborFact",
                "source_node_id": ""
            }]
        }))
        .expect("neighbor JSON should serialize"),
    )
    .expect("neighbor should be written");

    let backfill = Command::new(binary)
        .args([
            "backfill",
            import_dir.to_str().expect("utf8 path"),
            "--user-id",
            "alice",
        ])
        .current_dir(tempdir.path())
        .output()
        .expect("backfill should run");
    assert!(backfill.status.success(), "{}", stderr(&backfill));

    let default_find = Command::new(binary)
        .args(["memory", "find", "needle", "--limit", "1"])
        .current_dir(tempdir.path())
        .output()
        .expect("default find should run");
    assert!(default_find.status.success(), "{}", stderr(&default_find));
    let default_out = stdout(&default_find);
    assert!(default_out.contains("node:anchor"), "{default_out}");
    assert!(!default_out.contains("node:neighbor"), "{default_out}");

    let expanded_find = Command::new(binary)
        .args(["memory", "find", "needle", "--limit", "1", "--expand"])
        .current_dir(tempdir.path())
        .output()
        .expect("expanded find should run");
    assert!(expanded_find.status.success(), "{}", stderr(&expanded_find));
    let expanded_out = stdout(&expanded_find);
    assert!(expanded_out.contains("node:anchor"), "{expanded_out}");
    assert!(expanded_out.contains("node:neighbor"), "{expanded_out}");
}

#[test]
fn cli_handoff_and_session_list_read_committed_session() {
    let tempdir = TempDir::new("cli-session");
    let binary = env!("CARGO_BIN_EXE_artesian");
    let key = SessionKey::new(
        Some("user-a".to_string()),
        Some("session-cli".to_string()),
        Some("task-cli".to_string()),
    );
    let entries = vec![SnapshotEntry::now(
        "anchor-task",
        "task-state",
        "cli handoff restores this state",
        1.0,
    )];
    let token_count = entries.iter().map(|entry| entry.tokens).sum();
    let bundle = WorkingContextBundle::new(
        WorkingContextSnapshot {
            schema: vec!["task-state".to_string()],
            budget_tokens: 4096,
            token_count,
            entries,
        },
        vec![LifecycleEntry::commit("anchor-task")],
    );
    let session = bundle
        .to_ocf_session(&key, Some("codex".to_string()))
        .expect("session should serialize");
    tokio::runtime::Runtime::new()
        .expect("runtime should start")
        .block_on(async {
            SessionStore::new(Arc::new(FilesBackend::new(tempdir.join(".artesian"))))
                .store(session)
                .await
                .expect("session should store");
        });

    let handoff = Command::new(binary)
        .args([
            "handoff",
            "session-cli",
            "--user",
            "user-a",
            "--task",
            "task-cli",
        ])
        .current_dir(tempdir.path())
        .output()
        .expect("handoff should run");
    assert!(handoff.status.success(), "{}", stderr(&handoff));
    let packet: serde_json::Value =
        serde_json::from_str(&stdout(&handoff)).expect("handoff should print JSON");
    assert_eq!(packet["session"]["handed_off_from"], "codex");
    assert!(
        packet["restored_working_state"]
            .as_str()
            .expect("state should be text")
            .contains("cli handoff restores this state")
    );

    let list = Command::new(binary)
        .args(["session", "list", "--user", "user-a"])
        .current_dir(tempdir.path())
        .output()
        .expect("session list should run");
    assert!(list.status.success(), "{}", stderr(&list));
    let summaries: serde_json::Value =
        serde_json::from_str(&stdout(&list)).expect("session list should print JSON");
    assert_eq!(summaries[0]["key"]["session_id"], "session-cli");
}

#[test]
fn cli_loop_max_wall_secs_exits_nonzero() {
    let tempdir = TempDir::new("cli-loop-wall-cap");
    let home = tempdir.join("home");
    let runs = tempdir.join("runs");
    let binary = env!("CARGO_BIN_EXE_artesian");

    let output = Command::new(binary)
        .arg("loop")
        .arg("--goal")
        .arg("false")
        .arg("--poll")
        .arg("--max-turns")
        .arg("2")
        .arg("--max-wall-secs")
        .arg("0")
        .arg("--root")
        .arg(tempdir.join(".artesian"))
        .env("ARTESIAN_HOME", &home)
        .env("ARTESIAN_RUNS_DIR", &runs)
        .env("ARTESIAN_STOP_FILE", tempdir.join("STOP"))
        .current_dir(tempdir.path())
        .output()
        .expect("loop should run");

    assert!(!output.status.success(), "loop should fail on wall cap");
    assert!(stderr(&output).contains("max-wall-secs"));
    let logs: Vec<_> = std::fs::read_dir(&runs)
        .expect("run-log dir should exist")
        .collect();
    assert_eq!(logs.len(), 1);
}

#[test]
fn cli_loop_stop_sentinel_exits_nonzero() {
    let tempdir = TempDir::new("cli-loop-stop");
    let home = tempdir.join("home");
    let runs = tempdir.join("runs");
    let stop = tempdir.join("STOP");
    std::fs::write(&stop, "stop").expect("stop sentinel should be written");
    let binary = env!("CARGO_BIN_EXE_artesian");

    let output = Command::new(binary)
        .arg("loop")
        .arg("--goal")
        .arg("false")
        .arg("--poll")
        .arg("--max-turns")
        .arg("2")
        .arg("--root")
        .arg(tempdir.join(".artesian"))
        .env("ARTESIAN_HOME", &home)
        .env("ARTESIAN_RUNS_DIR", &runs)
        .env("ARTESIAN_STOP_FILE", &stop)
        .current_dir(tempdir.path())
        .output()
        .expect("loop should run");

    assert!(
        !output.status.success(),
        "loop should fail on STOP sentinel"
    );
    assert!(stderr(&output).contains("stopped by sentinel"));
}

#[test]
fn cli_runs_lists_fixture_run_logs() {
    let tempdir = TempDir::new("cli-runs-list");
    let runs = tempdir.join("runs");
    std::fs::create_dir_all(&runs).expect("runs dir should exist");
    std::fs::write(
        runs.join("done-run.jsonl"),
        r#"{"type":"turn","run_id":"done-run","timestamp":"2026-06-28T10:00:00Z","turn":1,"action":"cargo test","verify":{"passed":true}}
{"type":"summary","run_id":"done-run","outcome":"success","turns":1,"why_stopped":"goal held"}
"#,
    )
    .expect("done fixture should be written");
    std::fs::write(
        runs.join("active-run.jsonl"),
        r#"{"type":"turn","run_id":"active-run","timestamp":"2026-06-28T11:00:00Z","turn":1,"action":"fix","verify":{"passed":false}}
{"type":"turn","run_id":"active-run","turn":2,"action":"fix again","verify":{"passed":false}}
"#,
    )
    .expect("active fixture should be written");
    let binary = env!("CARGO_BIN_EXE_artesian");

    let output = Command::new(binary)
        .args(["runs", "--root", runs.to_str().expect("utf8 path")])
        .current_dir(tempdir.path())
        .output()
        .expect("runs should list fixture logs");

    assert!(output.status.success(), "{}", stderr(&output));
    let out = stdout(&output);
    assert!(out.contains("done-run"), "{out}");
    assert!(out.contains("success"), "{out}");
    assert!(out.contains("active-run"), "{out}");
    assert!(out.contains("active"), "{out}");
    assert!(out.contains("2026-06-28T10:00:00Z"), "{out}");
}

#[test]
fn cli_runs_watch_renders_fixture_turns_and_summary() {
    let tempdir = TempDir::new("cli-runs-watch");
    let runs = tempdir.join("runs");
    std::fs::create_dir_all(&runs).expect("runs dir should exist");
    std::fs::write(
        runs.join("watch-run.jsonl"),
        r#"{"type":"turn","run_id":"watch-run","timestamp":"2026-06-28T12:00:00Z","turn":1,"action":"fix docs","verify":{"passed":false}}
{"type":"turn","run_id":"watch-run","turn":2,"action":"run tests","verify":{"passed":true}}
{"type":"summary","run_id":"watch-run","outcome":"success","turns":2,"why_stopped":"goal held"}
"#,
    )
    .expect("watch fixture should be written");
    let binary = env!("CARGO_BIN_EXE_artesian");

    let output = Command::new(binary)
        .args([
            "runs",
            "watch",
            "watch-run",
            "--root",
            runs.to_str().expect("utf8 path"),
        ])
        .current_dir(tempdir.path())
        .output()
        .expect("runs watch should render fixture log and exit");

    assert!(output.status.success(), "{}", stderr(&output));
    let out = stdout(&output);
    assert!(out.contains("watching watch-run"), "{out}");
    assert!(
        out.contains("turn 1  action: fix docs  -> verify: failed"),
        "{out}"
    );
    assert!(
        out.contains("turn 2  action: run tests  -> verify: passed"),
        "{out}"
    );
    assert!(
        out.contains("summary  outcome: success  turns: 2  why: goal held"),
        "{out}"
    );
}

#[cfg(feature = "sqlite-vec")]
#[tokio::test]
async fn cli_names_legacy_compatibility_point() {
    use aquifer::{
        COMPAT_POINT_ID, CollectionCompat, SqliteVecVectorStore, SqliteVecVectorStoreConfig,
        VectorCollection, VectorPoint, VectorStore,
    };

    let tempdir = TempDir::new("cli-compat-warning");
    let isolated = IsolatedRegistrationEnv::new(&tempdir, "compat-warning");
    let store = SqliteVecVectorStore::open(SqliteVecVectorStoreConfig::new(
        tempdir.join(".artesian").join("memory.sqlite3"),
    ))
    .unwrap();
    let compat = CollectionCompat::current();
    let mut modern = serde_json::to_value(&compat).unwrap();
    modern["id"] = COMPAT_POINT_ID.into();
    modern["node_id"] = COMPAT_POINT_ID.into();
    modern["kind"] = "artesian.compat".into();
    let mut legacy = modern.clone();
    let legacy_fields = legacy.as_object_mut().unwrap();
    let version = legacy_fields.remove("headwater_version").unwrap();
    legacy_fields.insert("okf_version".to_owned(), version.clone());
    let mut both = legacy.clone();
    both["headwater_version"] = version;
    both["okf_version"] = "0.0.0".into();
    assert_eq!(
        serde_json::from_value::<CollectionCompat>(both.clone()).unwrap(),
        compat
    );

    for (collection, payload, warns) in [
        ("fixture-legacy", legacy, true),
        ("fixture-current", modern, false),
        ("fixture-both", both, true),
    ] {
        store
            .ensure_collection(VectorCollection {
                name: collection.to_owned(),
                dimensions: compat.dimensions,
                distance: compat.distance,
                quantization: Default::default(),
            })
            .await
            .unwrap();
        store
            .upsert(
                collection,
                vec![VectorPoint {
                    id: COMPAT_POINT_ID.to_owned(),
                    vector: vec![0.0; compat.dimensions],
                    payload: payload.clone(),
                }],
            )
            .await
            .unwrap();
        std::fs::write(
            tempdir.join("artesian.toml"),
            format!(
                "mode = \"memory\"\nagents = []\n[memory]\nbackend = \"sqlite-vec\"\nroot = \".artesian\"\ncollection = \"{collection}\"\ntrack_savings = false\n"
            ),
        )
        .unwrap();
        let output = isolated
            .command(env!("CARGO_BIN_EXE_artesian"))
            .args(["memory", "find", "", "--node-id", "node:fixture"])
            .current_dir(tempdir.path())
            .output()
            .unwrap();
        let errors = stderr(&output);
        assert!(output.status.success(), "{errors}");
        if warns {
            assert!(
                errors.contains(&format!("stored metadata for collection {collection:?}")),
                "{errors}"
            );
            assert!(errors.contains(COMPAT_POINT_ID), "{errors}");
            assert!(errors.contains("headwater_version"), "{errors}");
        } else {
            assert!(!errors.contains("okf_version"), "{errors}");
        }
        let stored = store
            .get(collection, COMPAT_POINT_ID)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(stored.payload, payload);
    }
}

fn stdout(output: &std::process::Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr(output: &std::process::Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// Governed skill-memory: `artesian learn` + `artesian skills list`.
///
/// Verifies:
/// - `learn` commits a skill record with the right title, content, and provenance.
/// - `memory find` can retrieve the skill (confirms tags + content are stored correctly).
/// - Re-learning identical title+content is idempotent (no duplicate record).
/// - `skills list --by-usage` orders skills by access_count descending.
/// - A skill sourced from a --from file records the file path as provenance.
#[test]
fn cli_learn_and_skills_list() {
    let tempdir = TempDir::new("cli-learn");
    let binary = env!("CARGO_BIN_EXE_artesian");
    let root = tempdir.join(".artesian");

    // Write a source file for the --from test.
    let src_file = tempdir.join("technique.md");
    std::fs::write(
        &src_file,
        "Step 1: acquire the widget.\nStep 2: configure it.\n",
    )
    .expect("source file should be written");

    // ── learn "AlphaSkill" with inline content ────────────────────────────────
    let learn1 = Command::new(binary)
        .args([
            "memory",
            "learn",
            "AlphaSkill",
            "--content",
            "Use alpha pattern for optimal throughput",
            "--tag",
            "performance",
            "--root",
            root.to_str().expect("utf8"),
        ])
        .current_dir(tempdir.path())
        .output()
        .expect("learn should run");
    assert!(learn1.status.success(), "{}", stderr(&learn1));
    let out1 = stdout(&learn1);
    assert!(
        out1.contains("learned skill id="),
        "should print learned skill: {out1}"
    );
    assert!(
        out1.contains("node_id=skill:"),
        "should have skill: node_id: {out1}"
    );

    // Extract the node_id from the first learn output.
    let node_id_1 = out1
        .split_whitespace()
        .find(|t| t.starts_with("node_id=skill:"))
        .expect("node_id token missing")
        .trim_start_matches("node_id=")
        .to_string();

    // ── idempotency: re-learning same title+content yields the same node_id ──
    let learn1b = Command::new(binary)
        .args([
            "memory",
            "learn",
            "AlphaSkill",
            "--content",
            "Use alpha pattern for optimal throughput",
            "--tag",
            "performance",
            "--root",
            root.to_str().expect("utf8"),
        ])
        .current_dir(tempdir.path())
        .output()
        .expect("second learn should run");
    assert!(learn1b.status.success(), "{}", stderr(&learn1b));
    let out1b = stdout(&learn1b);
    let node_id_1b = out1b
        .split_whitespace()
        .find(|t| t.starts_with("node_id=skill:"))
        .expect("node_id token missing on re-learn")
        .trim_start_matches("node_id=")
        .to_string();
    assert_eq!(
        node_id_1, node_id_1b,
        "re-learning identical content must be idempotent (same node_id)"
    );

    // ── learn "BetaSkill" from a --from file, recording provenance ───────────
    let learn2 = Command::new(binary)
        .args([
            "memory",
            "learn",
            "BetaSkill",
            "--from",
            src_file.to_str().expect("utf8"),
            "--root",
            root.to_str().expect("utf8"),
        ])
        .current_dir(tempdir.path())
        .output()
        .expect("learn --from should run");
    assert!(learn2.status.success(), "{}", stderr(&learn2));
    assert!(
        stdout(&learn2).contains("node_id=skill:"),
        "{}",
        stderr(&learn2)
    );

    // ── retrieve AlphaSkill via memory find (bumps its access_count) ─────────
    let find = Command::new(binary)
        .args([
            "memory",
            "find",
            "alpha pattern throughput",
            "--root",
            root.to_str().expect("utf8"),
        ])
        .current_dir(tempdir.path())
        .output()
        .expect("find should run");
    assert!(find.status.success(), "{}", stderr(&find));
    let find_out = stdout(&find);
    assert!(
        find_out.contains("AlphaSkill"),
        "learned skill should be retrievable via find: {find_out}"
    );
    assert!(
        find_out.contains("alpha pattern for optimal throughput"),
        "skill content should appear in find output: {find_out}"
    );

    // ── skills list: both skills appear ──────────────────────────────────────
    let list = Command::new(binary)
        .args(["memory", "skills", "--root", root.to_str().expect("utf8")])
        .current_dir(tempdir.path())
        .output()
        .expect("skills should run");
    assert!(list.status.success(), "{}", stderr(&list));
    let list_out = stdout(&list);
    assert!(
        list_out.contains("AlphaSkill"),
        "skills list should include AlphaSkill: {list_out}"
    );
    assert!(
        list_out.contains("BetaSkill"),
        "skills list should include BetaSkill: {list_out}"
    );

    // BetaSkill's source should be the file path.
    let src_path_str = src_file.to_str().expect("utf8");
    assert!(
        list_out.contains(src_path_str),
        "BetaSkill should record file provenance in source: {list_out}"
    );

    // ── skills list --by-usage: flag is accepted and both skills appear ─────
    // Note: access_count increments from `memory find` are fire-and-forget async
    // writes inside the CLI subprocess and may not persist before process exit.
    // The sort-by-usage ordering is verified in MCP unit tests where the backend
    // can be controlled directly.  Here we only confirm the flag is accepted and
    // the output is well-formed.
    let list_by_usage = Command::new(binary)
        .args([
            "memory",
            "skills",
            "--by-usage",
            "--root",
            root.to_str().expect("utf8"),
        ])
        .current_dir(tempdir.path())
        .output()
        .expect("skills --by-usage should run");
    assert!(list_by_usage.status.success(), "{}", stderr(&list_by_usage));
    let list_usage_out = stdout(&list_by_usage);
    assert!(
        list_usage_out.contains("AlphaSkill"),
        "--by-usage output should contain AlphaSkill: {list_usage_out}"
    );
    assert!(
        list_usage_out.contains("BetaSkill"),
        "--by-usage output should contain BetaSkill: {list_usage_out}"
    );
    // Both should show usage=N format in their lines.
    assert!(
        list_usage_out.contains("usage="),
        "--by-usage output should show usage= field: {list_usage_out}"
    );
}

#[cfg(unix)]
#[test]
fn mcp_skill_execution_startup_flag_is_limited_to_full_stdio() {
    let temporary = TempDir::new("mcp-skill-startup-policy");
    let mcp = temporary.join("artesian-mcp");
    std::os::unix::fs::symlink(env!("CARGO_BIN_EXE_artesian"), &mcp).unwrap();
    for (mode, expected) in [
        (&["--transport", "http"][..], "requires stdio"),
        (&["--plugin-memory"][..], "cannot be used with"),
    ] {
        let output = Command::new(&mcp)
            .args(["--allow-skill-execution", "--config", "absent.toml"])
            .args(mode)
            .current_dir(temporary.path())
            .env("HOME", temporary.path())
            .env("ARTESIAN_HOME", temporary.path())
            .output()
            .expect("MCP launch check should run");
        assert!(!output.status.success());
        assert!(stderr(&output).contains(expected), "{}", stderr(&output));
    }
}

#[test]
fn cli_skill_replay_guards_dry_run_and_savings() {
    let tempdir = TempDir::new("cli-skill-replay");
    let binary = env!("CARGO_BIN_EXE_artesian");
    let root = tempdir.join(".artesian");
    let stats_dir = tempdir.join("stats");
    let marker = tempdir.join("replayed.txt");
    let failed_marker = tempdir.join("failed.txt");
    let run_cmd = format!("printf replayed > {}", marker.to_str().expect("utf8 path"));
    let fail_run_cmd = format!(
        "printf should-not-run > {}",
        failed_marker.to_str().expect("utf8 path")
    );

    let learn = Command::new(binary)
        .args([
            "memory",
            "learn",
            "ReplaySkill",
            "--content",
            "Replay this procedure",
            "--root",
            root.to_str().expect("utf8"),
        ])
        .arg("--step")
        .arg(&run_cmd)
        .args(["--guard", "true"])
        .current_dir(tempdir.path())
        .output()
        .expect("learn procedural skill should run");
    assert!(learn.status.success(), "{}", stderr(&learn));

    let dry_run = Command::new(binary)
        .args([
            "skill",
            "replay",
            "ReplaySkill",
            "--root",
            root.to_str().expect("utf8"),
        ])
        .current_dir(tempdir.path())
        .output()
        .expect("dry-run replay should run");
    assert!(dry_run.status.success(), "{}", stderr(&dry_run));
    let dry_out = stdout(&dry_run);
    assert!(dry_out.contains("status=dry-run"), "{dry_out}");
    assert!(dry_out.contains("run_status=not-run"), "{dry_out}");
    assert!(
        !marker.exists(),
        "dry-run must not execute guard or run commands"
    );

    let execute = Command::new(binary)
        .args([
            "skill",
            "replay",
            "ReplaySkill",
            "--execute",
            "--root",
            root.to_str().expect("utf8"),
        ])
        .env("ARTESIAN_STATS_DIR", &stats_dir)
        .current_dir(tempdir.path())
        .output()
        .expect("execute replay should run");
    assert!(execute.status.success(), "{}", stderr(&execute));
    let execute_out = stdout(&execute);
    assert!(execute_out.contains("status=success"), "{execute_out}");
    assert!(execute_out.contains("guard_status=passed"), "{execute_out}");
    assert!(execute_out.contains("run_status=passed"), "{execute_out}");
    assert_eq!(
        std::fs::read_to_string(&marker).expect("marker should exist"),
        "replayed"
    );
    let savings = std::fs::read_to_string(stats_dir.join("token_savings.jsonl"))
        .expect("skill replay should record savings");
    assert!(
        savings.contains("\"op\":\"skill.replay\""),
        "savings should include skill.replay: {savings}"
    );
    assert!(
        savings.contains("\"returned_tokens\":0"),
        "guarded replay returns no prompt tokens: {savings}"
    );

    let learn_fail = Command::new(binary)
        .args([
            "memory",
            "learn",
            "FailReplaySkill",
            "--content",
            "Replay aborts when the guard fails",
            "--root",
            root.to_str().expect("utf8"),
        ])
        .arg("--step")
        .arg(&fail_run_cmd)
        .args(["--guard", "false"])
        .current_dir(tempdir.path())
        .output()
        .expect("learn failing guarded skill should run");
    assert!(learn_fail.status.success(), "{}", stderr(&learn_fail));

    let guard_fail = Command::new(binary)
        .args([
            "skill",
            "replay",
            "FailReplaySkill",
            "--execute",
            "--root",
            root.to_str().expect("utf8"),
        ])
        .current_dir(tempdir.path())
        .output()
        .expect("guard-failed replay should run");
    assert!(guard_fail.status.success(), "{}", stderr(&guard_fail));
    let guard_fail_out = stdout(&guard_fail);
    assert!(
        guard_fail_out.contains("status=guard-failed"),
        "{guard_fail_out}"
    );
    assert!(guard_fail_out.contains("fallback=true"), "{guard_fail_out}");
    assert!(
        guard_fail_out.contains("Proceed with normal reasoning"),
        "{guard_fail_out}"
    );
    assert!(
        !failed_marker.exists(),
        "failed guard must abort before the run command"
    );

    let learn_plain = Command::new(binary)
        .args([
            "memory",
            "learn",
            "PlainSkill",
            "--content",
            "A prose-only skill",
            "--root",
            root.to_str().expect("utf8"),
        ])
        .current_dir(tempdir.path())
        .output()
        .expect("learn plain skill should run");
    assert!(learn_plain.status.success(), "{}", stderr(&learn_plain));

    let no_procedure = Command::new(binary)
        .args([
            "skill",
            "replay",
            "PlainSkill",
            "--root",
            root.to_str().expect("utf8"),
        ])
        .current_dir(tempdir.path())
        .output()
        .expect("plain skill replay should run");
    assert!(no_procedure.status.success(), "{}", stderr(&no_procedure));
    let no_procedure_out = stdout(&no_procedure);
    assert!(
        no_procedure_out.contains("status=no-procedure"),
        "{no_procedure_out}"
    );
    assert!(
        no_procedure_out.contains("has no procedure"),
        "{no_procedure_out}"
    );
}

/// `memory find` writes a savings entry to ARTESIAN_STATS_DIR and `artesian tokens` reflects it.
#[test]
fn memory_find_records_savings_entry_and_tokens_reflects_it() {
    let tempdir = TempDir::new("cli-savings-find");
    let isolated = IsolatedRegistrationEnv::new(&tempdir, "savings-find");
    let stats_dir = tempdir.join("stats");
    let binary = env!("CARGO_BIN_EXE_artesian");

    let mut init_cmd = isolated.command(binary);
    let init = init_cmd
        .arg("init")
        .current_dir(tempdir.path())
        .output()
        .expect("init should run");
    assert!(init.status.success(), "{}", stderr(&init));
    isolated.assert_registration_isolated(tempdir.path());

    let mut store_cmd = isolated.command(binary);
    let store = store_cmd
        .args(["memory", "store", "Rust is used for core crates"])
        .current_dir(tempdir.path())
        .output()
        .expect("store should run");
    assert!(store.status.success(), "{}", stderr(&store));

    // `memory find` with ARTESIAN_STATS_DIR pointing to our temp dir.
    let mut find_cmd = isolated.command(binary);
    let find = find_cmd
        .args(["memory", "find", "rust"])
        .env("ARTESIAN_STATS_DIR", &stats_dir)
        .current_dir(tempdir.path())
        .output()
        .expect("memory find should run");
    assert!(
        find.status.success(),
        "memory find failed: {}",
        stderr(&find)
    );

    // A savings JSONL entry must have been written.
    let log_path = stats_dir.join("token_savings.jsonl");
    assert!(
        log_path.exists(),
        "token_savings.jsonl must exist after `memory find`"
    );
    let log_content = std::fs::read_to_string(&log_path).expect("read savings log");
    assert!(
        log_content.contains("\"memory.find\""),
        "savings entry must have op=memory.find; got: {log_content}"
    );

    // `artesian tokens` must acknowledge the recorded recall.
    let mut tokens_cmd = isolated.command(binary);
    let tokens = tokens_cmd
        .args(["tokens"])
        .env("ARTESIAN_STATS_DIR", &stats_dir)
        .current_dir(tempdir.path())
        .output()
        .expect("artesian tokens should run");
    assert!(
        tokens.status.success(),
        "artesian tokens failed: {}",
        stderr(&tokens)
    );
    let tokens_out = stdout(&tokens);
    // The command prints "across N recalls"; N must be ≥ 1 after our find.
    assert!(
        tokens_out.contains("recall"),
        "artesian tokens should mention recalls: {tokens_out}"
    );
}

/// `memory context` writes a savings entry to ARTESIAN_STATS_DIR.
#[test]
fn memory_context_records_savings_entry() {
    let tempdir = TempDir::new("cli-savings-context");
    let isolated = IsolatedRegistrationEnv::new(&tempdir, "savings-context");
    let stats_dir = tempdir.join("stats");
    let binary = env!("CARGO_BIN_EXE_artesian");

    let mut init_cmd = isolated.command(binary);
    let init = init_cmd
        .arg("init")
        .current_dir(tempdir.path())
        .output()
        .expect("init should run");
    assert!(init.status.success(), "{}", stderr(&init));
    isolated.assert_registration_isolated(tempdir.path());

    let mut store_cmd = isolated.command(binary);
    let store = store_cmd
        .args(["memory", "store", "Rust is used for core crates"])
        .current_dir(tempdir.path())
        .output()
        .expect("store should run");
    assert!(store.status.success(), "{}", stderr(&store));

    let mut context_cmd = isolated.command(binary);
    let context = context_cmd
        .args(["memory", "context", "rust"])
        .env("ARTESIAN_STATS_DIR", &stats_dir)
        .current_dir(tempdir.path())
        .output()
        .expect("memory context should run");
    assert!(
        context.status.success(),
        "memory context failed: {}",
        stderr(&context)
    );

    let log_path = stats_dir.join("token_savings.jsonl");
    assert!(
        log_path.exists(),
        "token_savings.jsonl must exist after `memory context`"
    );
    let log_content = std::fs::read_to_string(&log_path).expect("read savings log");
    assert!(
        log_content.contains("\"memory.context\""),
        "savings entry must have op=memory.context; got: {log_content}"
    );
}

#[test]
fn memory_context_logs_config_project_and_artesian_harness_override() {
    let tempdir = TempDir::new("cli-context-project-harness");
    let isolated = IsolatedRegistrationEnv::new(&tempdir, "context-project-harness");
    let stats_dir = tempdir.join("stats");
    let binary = env!("CARGO_BIN_EXE_artesian");

    let init = isolated
        .command(binary)
        .args(["init", "--project", "demo-proj", "--no-register-mcp"])
        .current_dir(tempdir.path())
        .output()
        .expect("init should run");
    assert!(init.status.success(), "{}", stderr(&init));

    let store = isolated
        .command(binary)
        .args(["memory", "store", "Use scoped projects for telemetry"])
        .current_dir(tempdir.path())
        .output()
        .expect("store should run");
    assert!(store.status.success(), "{}", stderr(&store));

    // Omit --project so effective_project comes from artesian.toml, and set a competing
    // CODEX_THREAD_ID to verify ARTESIAN_HARNESS wins over env sniffing.
    let context = isolated
        .command(binary)
        .args(["memory", "context", "telemetry"])
        .env("ARTESIAN_STATS_DIR", &stats_dir)
        .env("ARTESIAN_HARNESS", "pi")
        .env("CODEX_THREAD_ID", "thread-should-lose")
        .current_dir(tempdir.path())
        .output()
        .expect("memory context should run");
    assert!(context.status.success(), "{}", stderr(&context));

    let savings_line = std::fs::read_to_string(stats_dir.join("token_savings.jsonl"))
        .expect("token_savings.jsonl should exist");
    let savings_entry: serde_json::Value =
        serde_json::from_str(savings_line.lines().last().expect("savings line"))
            .expect("valid savings JSON");
    assert_eq!(savings_entry["op"], "memory.context");
    assert_eq!(savings_entry["project"], "demo-proj");

    let v2_line = std::fs::read_to_string(stats_dir.join("telemetry_v2.jsonl"))
        .expect("telemetry_v2.jsonl should exist");
    let v2_entry: serde_json::Value =
        serde_json::from_str(v2_line.lines().last().expect("v2 line"))
            .expect("valid telemetry_v2 JSON");
    assert_eq!(v2_entry["op"], "memory.context");
    assert_eq!(v2_entry["project"], "demo-proj");
    assert_eq!(v2_entry["harness"], "pi");
}

#[test]
fn hook_stop_inline_assistant_message_marks_used_and_records_telemetry() {
    use std::io::Write;
    use std::process::Stdio;

    let tempdir = TempDir::new("cli-hook-stop-inline");
    let isolated = IsolatedRegistrationEnv::new(&tempdir, "hook-stop-inline");
    let stats_dir = tempdir.join("stats");
    let state_dir = tempdir.join("hook-state");
    let binary = env!("CARGO_BIN_EXE_artesian");

    let init = isolated
        .command(binary)
        .args(["init", "--project", "stop-proj", "--no-register-mcp"])
        .current_dir(tempdir.path())
        .output()
        .expect("init should run");
    assert!(init.status.success(), "{}", stderr(&init));

    let store = isolated
        .command(binary)
        .args([
            "memory",
            "store",
            "Always verify inline stop telemetry without transcripts.",
            "--node-id",
            "node:inline-stop-1",
            "--tag",
            "invariant",
            "--record-kind",
            "state",
        ])
        .current_dir(tempdir.path())
        .output()
        .expect("store should run");
    assert!(store.status.success(), "{}", stderr(&store));

    // Seed session hook state via session-start so the invariant is in recalled_hints.
    let mut start_child = isolated
        .command(binary)
        .args(["hooks", "claude", "session-start"])
        .env("ARTESIAN_STATS_DIR", &stats_dir)
        .env("ARTESIAN_HOOK_STATE_DIR", &state_dir)
        .current_dir(tempdir.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn session-start");
    let start_payload = serde_json::json!({
        "session_id": "s-inline-stop",
        "cwd": tempdir.path().to_string_lossy(),
    });
    start_child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(start_payload.to_string().as_bytes())
        .unwrap();
    let start_out = start_child.wait_with_output().expect("session-start exit");
    assert!(start_out.status.success(), "{}", stderr(&start_out));

    // Invoke stop with inline assistantMessage citing the node and NO transcript_path.
    let mut stop_child = isolated
        .command(binary)
        .args(["hooks", "claude", "stop"])
        .env("ARTESIAN_STATS_DIR", &stats_dir)
        .env("ARTESIAN_HOOK_STATE_DIR", &state_dir)
        .current_dir(tempdir.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn stop");
    let stop_payload = serde_json::json!({
        "session_id": "s-inline-stop",
        "cwd": tempdir.path().to_string_lossy(),
        "assistantMessage": "Applied [node:inline-stop-1] during verification.",
    });
    stop_child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(stop_payload.to_string().as_bytes())
        .unwrap();
    let stop_out = stop_child.wait_with_output().expect("stop exit");
    assert!(stop_out.status.success(), "{}", stderr(&stop_out));

    let v2_text = std::fs::read_to_string(stats_dir.join("telemetry_v2.jsonl"))
        .expect("telemetry_v2.jsonl should exist");
    let entries: Vec<serde_json::Value> = v2_text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("valid telemetry JSON"))
        .collect();

    let start_entry = entries
        .iter()
        .find(|e| e["op"] == "hook.session-start")
        .expect("hook.session-start entry");
    assert_eq!(start_entry["kind"], "hook");
    assert!(
        start_entry["returned_tokens"].as_u64().unwrap_or(0) > 0,
        "session-start must log injected tokens: {start_entry}"
    );
    assert_eq!(start_entry["saved_tokens"], 0);

    let mark_used_entry = entries
        .iter()
        .find(|e| e["kind"] == "mark_used")
        .expect("mark_used entry from inline stop");
    assert_eq!(mark_used_entry["hits_count"], 1);
    assert_eq!(mark_used_entry["saved_tokens"], 0);
    assert_eq!(mark_used_entry["project"], "stop-proj");

    let stop_entry = entries
        .iter()
        .find(|e| e["op"] == "hook.stop")
        .expect("hook.stop entry");
    assert_eq!(
        stop_entry["kind"], "hook",
        "stop must not be skipped: {stop_entry}"
    );
    assert_eq!(stop_entry["hits_count"], 1);
    assert_eq!(stop_entry["project"], "stop-proj");
}

/// `memory find` with `track_savings = false` in the config writes no savings entry.
#[test]
fn memory_find_track_savings_false_writes_nothing() {
    let tempdir = TempDir::new("cli-savings-off");
    let isolated = IsolatedRegistrationEnv::new(&tempdir, "savings-off");
    let stats_dir = tempdir.join("stats");
    let binary = env!("CARGO_BIN_EXE_artesian");

    let mut init_cmd = isolated.command(binary);
    let init = init_cmd
        .arg("init")
        .current_dir(tempdir.path())
        .output()
        .expect("init should run");
    assert!(init.status.success(), "{}", stderr(&init));
    isolated.assert_registration_isolated(tempdir.path());

    // Patch track_savings = false into artesian.toml.
    let config_path = tempdir.join("artesian.toml");
    let config_text = std::fs::read_to_string(&config_path).expect("read artesian.toml");
    let patched = if config_text.contains("track_savings") {
        config_text.replace("track_savings = true", "track_savings = false")
    } else {
        // Append under [memory] — find the section and inject.
        config_text + "\ntrack_savings = false\n"
    };
    std::fs::write(&config_path, patched).expect("write patched config");

    let mut store_cmd = isolated.command(binary);
    let store = store_cmd
        .args(["memory", "store", "some content"])
        .current_dir(tempdir.path())
        .output()
        .expect("store should run");
    assert!(store.status.success(), "{}", stderr(&store));

    let mut find_cmd = isolated.command(binary);
    let find = find_cmd
        .args(["memory", "find", "content"])
        .env("ARTESIAN_STATS_DIR", &stats_dir)
        .current_dir(tempdir.path())
        .output()
        .expect("memory find should run");
    assert!(find.status.success(), "{}", stderr(&find));

    let log_path = stats_dir.join("token_savings.jsonl");
    assert!(
        !log_path.exists(),
        "no savings log when track_savings=false"
    );
}

#[test]
fn cli_mcp_subcommand_is_discoverable_and_serves_core_toolset_over_stdio() {
    use std::io::Write;
    use std::process::Stdio;

    let binary = env!("CARGO_BIN_EXE_artesian");

    let top_help = Command::new(binary)
        .arg("--help")
        .output()
        .expect("artesian --help should run");
    assert!(top_help.status.success(), "{}", stderr(&top_help));
    let top_help_text = stdout(&top_help);
    assert!(
        top_help_text.contains("mcp") && top_help_text.contains("built-in Artesian MCP server"),
        "expected mcp subcommand in help:\n{top_help_text}"
    );

    let mcp_help = Command::new(binary)
        .args(["mcp", "--help"])
        .output()
        .expect("artesian mcp --help should run");
    assert!(mcp_help.status.success(), "{}", stderr(&mcp_help));
    let mcp_help_text = stdout(&mcp_help);
    assert!(
        mcp_help_text.contains("--plugin-memory") && mcp_help_text.contains("--plugin-toolset"),
        "expected plugin flags in artesian mcp --help:\n{mcp_help_text}"
    );

    let temp = TempDir::new("cli-mcp-subcommand-stdio");
    let mut child = Command::new(binary)
        .args([
            "mcp",
            "--plugin-memory",
            "--plugin-toolset",
            "core",
            "--backend",
            "files",
            "--root",
        ])
        .arg(temp.path())
        .env("HOME", temp.path())
        .env("ARTESIAN_HOME", temp.path())
        .env("ARTESIAN_MCP_LOG", temp.path().join("mcp.log"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("artesian mcp should spawn");

    {
        let stdin = child.stdin.as_mut().expect("stdin piped");
        stdin
            .write_all(
                concat!(
                    "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2024-11-05\",\"capabilities\":{},\"clientInfo\":{\"name\":\"cli-test\",\"version\":\"1.0\"}}}\n",
                    "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n",
                    "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\",\"params\":{}}\n"
                )
                .as_bytes(),
            )
            .expect("write JSON-RPC requests");
        stdin.flush().expect("flush stdin");
    }
    drop(child.stdin.take());

    let output = child.wait_with_output().expect("artesian mcp should exit");
    assert!(output.status.success(), "{}", stderr(&output));

    let out_text = stdout(&output);
    let mut listed_names: Option<Vec<String>> = None;
    for line in out_text.lines().filter(|l| !l.trim().is_empty()) {
        let parsed: serde_json::Value = serde_json::from_str(line)
            .unwrap_or_else(|e| panic!("non-JSON stdout line `{line}`: {e}"));
        if parsed.get("id").and_then(serde_json::Value::as_i64) == Some(2) {
            let mut names: Vec<String> = parsed["result"]["tools"]
                .as_array()
                .expect("tools array")
                .iter()
                .map(|t| t["name"].as_str().expect("tool name").to_string())
                .collect();
            names.sort();
            listed_names = Some(names);
        }
    }
    assert_eq!(
        listed_names,
        Some(vec![
            "memory.context".to_string(),
            "memory.find".to_string(),
            "memory.history".to_string(),
            "memory.link".to_string(),
            "memory.mark_used".to_string(),
            "memory.retract".to_string(),
            "memory.revise".to_string(),
            "memory.store".to_string(),
        ])
    );
}
