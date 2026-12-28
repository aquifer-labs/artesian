// SPDX-License-Identifier: Apache-2.0
//! `artesian doctor --mcp`: inventories every artesian MCP registration (Claude Code project +
//! user scope, Codex, Zed), checks the registered command's path/version health, drives a real
//! stdio JSON-RPC handshake against each distinct one, and scans recent Claude Code session
//! transcripts for the "stale resumed session" pattern described in
//! `docs/mcp-troubleshooting.md`: a harness-side MCP restart removes the `mcp__<server>__*` tools
//! mid-session and a `--resume` never gets them back, even though the server's instructions come
//! back on reconnect. That is an upstream Claude Code resume limitation, not an artesian-mcp
//! defect — this module exists to make it diagnosable in one command instead of hours of manual
//! JSONL forensics.
//!
//! The registration-hygiene helpers here (`resolve_registration_command`, `plan_registration`,
//! `existing_command_for`) are also used by `artesian init --register-mcp` (see `main.rs`) so the
//! same Cellar-pinning and drift rules apply whether you're registering or just diagnosing.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    process::Stdio,
    time::{Duration, Instant},
};

use anyhow::{Context, Result};
use serde_json::{Value, json};
use tokio::process::Command as TokioCommand;

use crate::update::{
    VersionProbe, discover_running_mcp_processes, probe_binary_version, resolve_on_path,
};
use crate::{command_on_path, home_dir, zed_settings_path};

pub(crate) const CELLAR_MARKER: &str = "/Cellar/artesian/";
const CELLAR_STABLE_PATH: &str = "/opt/homebrew/opt/artesian/bin/artesian-mcp";
const MAX_STALE_RESUME_SESSIONS: usize = 6;
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(20);
pub(crate) const ANTIGRAVITY_CONFIG_DIR: &str = ".gemini/config";
pub(crate) const ANTIGRAVITY_LABEL: &str = "Antigravity";

/// Dedup key for the handshake probe: (command, args, sorted env) — two registrations that agree
/// on all three would produce an identical handshake, so only probe one of them.
type HandshakeDedupKey = (String, Vec<String>, Vec<(String, String)>);

// ---------------------------------------------------------------------------------------------
// Registration sources: where an artesian MCP server can be registered.
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RegistrationKind {
    ClaudeProject,
    ClaudeUser,
    ClaudeDesktop,
    Codex,
    Zed,
    Antigravity,
}

pub(crate) fn claude_desktop_config_path() -> Option<PathBuf> {
    #[cfg(target_os = "macos")]
    {
        home_dir().ok().map(|home| {
            home.join("Library")
                .join("Application Support")
                .join("Claude")
                .join("claude_desktop_config.json")
        })
    }
    #[cfg(target_os = "windows")]
    {
        std::env::var_os("APPDATA")
            .filter(|v| !v.is_empty())
            .map(|appdata| {
                PathBuf::from(appdata)
                    .join("Claude")
                    .join("claude_desktop_config.json")
            })
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        std::env::var_os("XDG_CONFIG_HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(|| home_dir().ok().map(|home| home.join(".config")))
            .map(|cfg| cfg.join("Claude").join("claude_desktop_config.json"))
    }
}

#[derive(Debug, Clone)]
pub(crate) struct RegistrationSource {
    pub label: &'static str,
    pub path: PathBuf,
    pub kind: RegistrationKind,
}

/// The places `artesian init --register-mcp` writes to, resolved for this machine (some
/// may not exist yet — that is not itself a problem, just an empty inventory contribution).
pub(crate) fn registration_sources() -> Vec<RegistrationSource> {
    let mut sources = vec![RegistrationSource {
        label: "Claude Code (project .mcp.json)",
        path: PathBuf::from(".mcp.json"),
        kind: RegistrationKind::ClaudeProject,
    }];
    if let Ok(home) = home_dir() {
        sources.push(RegistrationSource {
            label: "Claude Code (user ~/.claude.json)",
            path: home.join(".claude.json"),
            kind: RegistrationKind::ClaudeUser,
        });
        sources.push(RegistrationSource {
            label: "Codex",
            path: home.join(".codex").join("config.toml"),
            kind: RegistrationKind::Codex,
        });
        let config_dir = home.join(ANTIGRAVITY_CONFIG_DIR);
        if config_dir.is_dir() || command_on_path("agy") {
            sources.push(RegistrationSource {
                label: ANTIGRAVITY_LABEL,
                path: config_dir.join("mcp_config.json"),
                kind: RegistrationKind::Antigravity,
            });
        }
    }
    if let Some(path) = claude_desktop_config_path()
        && (path.is_file() || path.parent().is_some_and(Path::is_dir))
    {
        sources.push(RegistrationSource {
            label: "Claude Desktop",
            path,
            kind: RegistrationKind::ClaudeDesktop,
        });
    }
    if let Ok(path) = zed_settings_path() {
        sources.push(RegistrationSource {
            label: "Zed",
            path,
            kind: RegistrationKind::Zed,
        });
    }
    sources
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct RawServerEntry {
    pub command: String,
    pub args: Vec<String>,
    pub env: BTreeMap<String, String>,
}

/// Every `mcpServers`/`mcp_servers`/`context_servers` entry declared at `source.path`, keyed by
/// server name. Best-effort: a missing or unparsable file yields an empty map, never an error —
/// doctor should never crash because some *other* client's config is malformed.
fn read_entries(source: &RegistrationSource) -> BTreeMap<String, RawServerEntry> {
    match source.kind {
        RegistrationKind::ClaudeProject
        | RegistrationKind::ClaudeUser
        | RegistrationKind::ClaudeDesktop
        | RegistrationKind::Antigravity => read_claude_style_json(&source.path),
        RegistrationKind::Codex => read_codex_toml(&source.path),
        RegistrationKind::Zed => read_zed_json(&source.path),
    }
}

fn read_claude_style_json(path: &Path) -> BTreeMap<String, RawServerEntry> {
    let Ok(text) = fs::read_to_string(path) else {
        return BTreeMap::new();
    };
    let Ok(root) = serde_json::from_str::<Value>(&text) else {
        return BTreeMap::new();
    };
    let Some(servers) = root.get("mcpServers").and_then(Value::as_object) else {
        return BTreeMap::new();
    };
    servers
        .iter()
        .filter_map(|(name, entry)| {
            let server = raw_entry_from_json(entry);
            let remote = ["url", "serverUrl"]
                .iter()
                .any(|key| entry.get(key).is_some_and(Value::is_string));
            (!remote || !server.command.is_empty()).then(|| (name.clone(), server))
        })
        .collect()
}

fn read_zed_json(path: &Path) -> BTreeMap<String, RawServerEntry> {
    let Ok(text) = fs::read_to_string(path) else {
        return BTreeMap::new();
    };
    let Ok(root) = jsonc_parser::parse_to_serde_value::<Value>(&text, &Default::default()) else {
        return BTreeMap::new();
    };
    let Some(servers) = root.get("context_servers").and_then(Value::as_object) else {
        return BTreeMap::new();
    };
    servers
        .iter()
        .filter(|(_, entry)| entry.get("url").is_none())
        .map(|(name, entry)| {
            let command = entry
                .get("command")
                .filter(|command| command.is_object())
                .unwrap_or(entry);
            (name.clone(), raw_entry_from_json(command))
        })
        .collect()
}

fn raw_entry_from_json(entry: &Value) -> RawServerEntry {
    let command = entry
        .get("command")
        .and_then(Value::as_str)
        .or_else(|| entry.get("path").and_then(Value::as_str))
        .unwrap_or_default()
        .to_string();
    let args = entry
        .get("args")
        .and_then(Value::as_array)
        .map(|values| {
            values
                .iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    let env = entry
        .get("env")
        .and_then(Value::as_object)
        .map(|values| {
            values
                .iter()
                .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string())))
                .collect()
        })
        .unwrap_or_default();
    RawServerEntry { command, args, env }
}

fn read_codex_toml(path: &Path) -> BTreeMap<String, RawServerEntry> {
    let Ok(text) = fs::read_to_string(path) else {
        return BTreeMap::new();
    };
    let Ok(document) = text.parse::<toml_edit::DocumentMut>() else {
        return BTreeMap::new();
    };
    let Some(servers) = document.get("mcp_servers").and_then(|item| item.as_table()) else {
        return BTreeMap::new();
    };
    servers
        .iter()
        .filter(|(_, item)| {
            item.as_table_like()
                .and_then(|t| t.get("enabled"))
                .and_then(|v| v.as_bool())
                != Some(false)
        })
        .map(|(name, item)| {
            let table = item.as_table_like();
            let command = table
                .and_then(|t| t.get("command"))
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .to_string();
            let args = table
                .and_then(|t| t.get("args"))
                .and_then(|v| v.as_array())
                .map(|values| {
                    values
                        .iter()
                        .filter_map(|v| v.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            let env = table
                .and_then(|t| t.get("env"))
                .and_then(|v| v.as_table_like())
                .map(|env_table| {
                    env_table
                        .iter()
                        .filter_map(|(k, v)| v.as_str().map(|s| (k.to_string(), s.to_string())))
                        .collect()
                })
                .unwrap_or_default();
            (name.to_string(), RawServerEntry { command, args, env })
        })
        .collect()
}

/// The existing command registered for `server_name` at `source`, if any (used by `init
/// --register-mcp` to decide whether it is safe to overwrite).
pub(crate) fn existing_command_for(
    source: &RegistrationSource,
    server_name: &str,
) -> Option<String> {
    read_entries(source)
        .get(server_name)
        .map(|entry| entry.command.clone())
        .filter(|command| !command.is_empty())
}

// ---------------------------------------------------------------------------------------------
// Path / executable / Cellar-pinning helpers, shared by the doctor checks and by init's hygiene.
// ---------------------------------------------------------------------------------------------

/// Resolve `command` to a concrete path: absolute/relative paths are checked directly, bare
/// names are looked up on `PATH` (same rule the OS uses when a client execs the registered
/// command).
fn resolve_registered_command(command: &str) -> Option<PathBuf> {
    resolve_on_path(command)
}

pub(crate) fn is_executable(path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::metadata(path)
            .map(|metadata| metadata.permissions().mode() & 0o111 != 0)
            .unwrap_or(false)
    }
    #[cfg(not(unix))]
    {
        path.is_file()
    }
}

/// If `path` is a shebang script, return the token following its last `exec` line (the binary a
/// wrapper like `artesian init`'s Qdrant-key shim ultimately hands off to).
pub(crate) fn script_exec_target(path: &Path) -> Option<String> {
    let content = fs::read_to_string(path).ok()?;
    if !content.starts_with("#!") {
        return None;
    }
    content.lines().rev().find_map(|line| {
        let rest = line.trim().strip_prefix("exec ")?;
        rest.split_whitespace()
            .next()
            .map(|token| token.trim_matches('"').to_string())
    })
}

pub(crate) fn is_cellar_pinned(path: &str) -> bool {
    path.contains(CELLAR_MARKER)
}

/// Decide what command `init --register-mcp` should write. If the *currently running* `artesian`
/// binary is itself a version-pinned Homebrew Cellar copy, prefer the version-stable `opt`
/// symlink so the registration survives the next `brew upgrade` — but only if that symlink
/// actually exists; otherwise keep whatever would have been registered anyway.
pub(crate) fn resolve_registration_command(default_command: &str) -> String {
    match std::env::current_exe() {
        Ok(exe)
            if is_cellar_pinned(&exe.display().to_string())
                && Path::new(CELLAR_STABLE_PATH).is_file() =>
        {
            CELLAR_STABLE_PATH.to_string()
        }
        _ => default_command.to_string(),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RegistrationAction {
    /// Safe to (re)write. `replaced_stale` is true when an existing entry was overwritten
    /// because it pointed at a missing/non-executable path.
    Write { replaced_stale: bool },
    /// An existing, working registration points at a *different* binary than the one we'd
    /// write — leave it alone rather than silently clobbering a deliberate override.
    Skip { existing_command: String },
}

pub(crate) fn plan_registration(existing: Option<&str>, new_command: &str) -> RegistrationAction {
    match existing {
        None => RegistrationAction::Write {
            replaced_stale: false,
        },
        Some(existing) if existing == new_command => RegistrationAction::Write {
            replaced_stale: false,
        },
        Some(existing) => {
            let still_works =
                resolve_registered_command(existing).is_some_and(|path| is_executable(&path));
            if still_works {
                RegistrationAction::Skip {
                    existing_command: existing.to_string(),
                }
            } else {
                RegistrationAction::Write {
                    replaced_stale: true,
                }
            }
        }
    }
}

fn version_token(full: &str) -> &str {
    full.rsplit(' ').next().unwrap_or(full).trim()
}

/// A short human label for `command`'s reported version, for drift warnings. Best-effort: any
/// failure to resolve/run/parse becomes a short descriptive string, never an error.
pub(crate) fn probe_version_label(command: &str) -> String {
    match resolve_registered_command(command).map(|path| probe_binary_version(&path)) {
        Some(VersionProbe::Found(text)) => version_token(&text).to_string(),
        Some(VersionProbe::Failed(message)) => format!("error: {message}"),
        Some(VersionProbe::NotInstalled) | None => "not found".to_string(),
    }
}

/// The binary a registration ultimately runs: follows one level of shebang-script `exec`
/// indirection (e.g. the Qdrant-key wrapper) and resolves bare names on `PATH`. Falls back to
/// the raw command string when nothing resolves, so callers always have a display value.
fn final_target(command: &str) -> String {
    let Some(resolved) = resolve_registered_command(command) else {
        return command.to_string();
    };
    match script_exec_target(&resolved) {
        Some(target) => resolve_registered_command(&target)
            .map(|path| path.display().to_string())
            .unwrap_or(target),
        None => resolved.display().to_string(),
    }
}

// ---------------------------------------------------------------------------------------------
// Inventory: every artesian-looking registration across all four sources.
// ---------------------------------------------------------------------------------------------

pub(crate) struct McpRegistrationEntry {
    pub source_label: &'static str,
    pub server_name: String,
    pub entry: RawServerEntry,
}

fn is_artesian_like(name: &str, entry: &RawServerEntry) -> bool {
    if name.to_ascii_lowercase().contains("artesian") {
        return true;
    }
    let command_basename = Path::new(&entry.command)
        .file_name()
        .and_then(|f| f.to_str())
        .unwrap_or_default();
    if command_basename.contains("artesian-mcp") {
        return true;
    }
    resolve_registered_command(&entry.command)
        .and_then(|path| script_exec_target(&path))
        .is_some_and(|target| target.contains("artesian-mcp"))
}

fn collect_registrations() -> Vec<McpRegistrationEntry> {
    let mut found = Vec::new();
    for source in registration_sources() {
        if !source.path.exists() {
            continue;
        }
        for (name, entry) in read_entries(&source) {
            if is_artesian_like(&name, &entry) {
                found.push(McpRegistrationEntry {
                    source_label: source.label,
                    server_name: name,
                    entry,
                });
            }
        }
    }
    found
}

// ---------------------------------------------------------------------------------------------
// Live stdio JSON-RPC handshake probe (initialize -> notifications/initialized -> tools/list).
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HandshakeOk {
    pub elapsed_ms: u128,
    pub tools_count: usize,
}

pub(crate) async fn probe_handshake(
    command: &str,
    args: &[String],
    env: &BTreeMap<String, String>,
) -> Result<HandshakeOk, String> {
    probe_handshake_with_timeout(command, args, env, HANDSHAKE_TIMEOUT).await
}

pub(crate) async fn probe_handshake_with_timeout(
    command: &str,
    args: &[String],
    env: &BTreeMap<String, String>,
    budget: Duration,
) -> Result<HandshakeOk, String> {
    match tokio::time::timeout(budget, probe_handshake_inner(command, args, env)).await {
        Ok(Ok(ok)) => Ok(ok),
        Ok(Err(error)) => Err(error.to_string()),
        Err(_) => Err("handshake timed out".to_string()),
    }
}

async fn probe_handshake_inner(
    command: &str,
    args: &[String],
    env: &BTreeMap<String, String>,
) -> Result<HandshakeOk> {
    let start = Instant::now();
    let mut child = TokioCommand::new(command)
        .args(args)
        .envs(env.iter())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .with_context(|| format!("spawn `{command}`"))?;
    let mut stdin = child.stdin.take().context("child has no stdin")?;
    let stdout = child.stdout.take().context("child has no stdout")?;
    let mut reader = tokio::io::BufReader::new(stdout);

    let result: Result<HandshakeOk> = async {
        write_json_line(
            &mut stdin,
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "artesian-doctor", "version": env!("CARGO_PKG_VERSION")}
                }
            }),
        )
        .await?;
        let _initialize_response = read_json_line(&mut reader).await?;

        write_json_line(
            &mut stdin,
            &json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        )
        .await?;

        write_json_line(
            &mut stdin,
            &json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}),
        )
        .await?;
        let tools_response = read_json_line(&mut reader).await?;

        let tools_count = tools_response
            .get("result")
            .and_then(|result| result.get("tools"))
            .and_then(Value::as_array)
            .map(Vec::len)
            .unwrap_or(0);
        Ok(HandshakeOk {
            elapsed_ms: start.elapsed().as_millis(),
            tools_count,
        })
    }
    .await;

    let _ = child.start_kill();
    let _ = child.wait().await;
    result
}

async fn write_json_line(stdin: &mut tokio::process::ChildStdin, value: &Value) -> Result<()> {
    use tokio::io::AsyncWriteExt;
    let mut line = serde_json::to_string(value)?;
    line.push('\n');
    stdin.write_all(line.as_bytes()).await?;
    stdin.flush().await?;
    Ok(())
}

async fn read_json_line(
    reader: &mut tokio::io::BufReader<tokio::process::ChildStdout>,
) -> Result<Value> {
    use tokio::io::AsyncBufReadExt;
    let mut line = String::new();
    let bytes = reader.read_line(&mut line).await?;
    if bytes == 0 {
        anyhow::bail!("child closed its stdout before responding");
    }
    serde_json::from_str(line.trim())
        .with_context(|| format!("parse JSON-RPC response line: {}", line.trim()))
}

// ---------------------------------------------------------------------------------------------
// Stale-resume detection: the "wife's 2-hour forensics" as one pass over recent session JSONL.
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StaleResumeFinding {
    pub session_file: PathBuf,
    pub session_id: Option<String>,
    pub server_name: String,
    pub removed_at: Option<String>,
}

/// Claude Code's session-transcript directory encoding: the absolute cwd with `/` and `.`
/// replaced by `-` (verified against the real `~/.claude/projects` layout on this machine).
fn encode_claude_project_dir(cwd: &Path) -> String {
    cwd.display()
        .to_string()
        .chars()
        .map(|c| if c == '/' || c == '.' { '-' } else { c })
        .collect()
}

fn claude_projects_dir_for(home: &Path, cwd: &Path) -> PathBuf {
    home.join(".claude")
        .join("projects")
        .join(encode_claude_project_dir(cwd))
}

/// The `max` most-recently-modified `*.jsonl` files directly under `dir`, newest first.
fn recent_session_files(dir: &Path, max: usize) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<(std::time::SystemTime, PathBuf)> = entries
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            if path.extension().and_then(|ext| ext.to_str()) != Some("jsonl") {
                return None;
            }
            let modified = entry.metadata().ok()?.modified().ok()?;
            Some((modified, path))
        })
        .collect();
    files.sort_by_key(|(modified, _)| std::cmp::Reverse(*modified));
    files.into_iter().take(max).map(|(_, path)| path).collect()
}

/// `mcp__<server>__<tool>` -> `(server, tool)`. Server names use hyphens/single underscores, so
/// the first double-underscore after the `mcp__` prefix is always the separator.
fn parse_mcp_tool_name(name: &str) -> Option<(&str, &str)> {
    let rest = name.strip_prefix("mcp__")?;
    let idx = rest.find("__")?;
    Some((&rest[..idx], &rest[idx + 2..]))
}

fn server_is_artesian(server: &str) -> bool {
    server.to_ascii_lowercase().contains("artesian")
}

fn string_list(value: Option<&Value>) -> Vec<String> {
    value
        .and_then(Value::as_array)
        .map(|values| {
            values
                .iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

#[derive(Default)]
struct ServerDeltaState {
    removed_at: Option<String>,
    readded_after_removal: bool,
    instructions_readded_at: Option<String>,
}

/// Stream one session transcript line-by-line (never materializing the whole file — these can be
/// huge), looking only at `deferred_tools_delta`/`mcp_instructions_delta` attachment lines, and
/// flag any artesian server that was removed and never re-added, while its instructions came back
/// later — the signature of a stale resumed session.
fn analyze_session_file(path: &Path) -> Result<Vec<StaleResumeFinding>> {
    let file = fs::File::open(path)?;
    let reader = BufReader::new(file);

    let mut session_id: Option<String> = None;
    let mut per_server: BTreeMap<String, ServerDeltaState> = BTreeMap::new();

    for line in reader.lines() {
        let Ok(line) = line else { continue };
        if !(line.contains("deferred_tools_delta") || line.contains("mcp_instructions_delta")) {
            continue;
        }
        let Ok(value) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        if session_id.is_none() {
            session_id = value
                .get("sessionId")
                .and_then(Value::as_str)
                .map(str::to_string);
        }
        let timestamp = value
            .get("timestamp")
            .and_then(Value::as_str)
            .map(str::to_string);
        let Some(attachment) = value.get("attachment") else {
            continue;
        };

        match attachment.get("type").and_then(Value::as_str) {
            Some("deferred_tools_delta") => {
                let removed = string_list(attachment.get("removedNames"));
                let added = string_list(attachment.get("addedNames"));
                let readded = string_list(attachment.get("readdedNames"));
                for name in &removed {
                    if let Some((server, _tool)) = parse_mcp_tool_name(name)
                        && server_is_artesian(server)
                    {
                        let state = per_server.entry(server.to_string()).or_default();
                        state.removed_at = timestamp.clone();
                        state.readded_after_removal = false;
                        state.instructions_readded_at = None;
                    }
                }
                for name in added.iter().chain(readded.iter()) {
                    if let Some((server, _tool)) = parse_mcp_tool_name(name)
                        && let Some(state) = per_server.get_mut(server)
                        && state.removed_at.is_some()
                    {
                        state.readded_after_removal = true;
                    }
                }
            }
            Some("mcp_instructions_delta") => {
                for server in string_list(attachment.get("addedNames")) {
                    if server_is_artesian(&server)
                        && let Some(state) = per_server.get_mut(&server)
                        && state.removed_at.is_some()
                        && !state.readded_after_removal
                    {
                        state.instructions_readded_at = timestamp.clone();
                    }
                }
            }
            _ => {}
        }
    }

    Ok(per_server
        .into_iter()
        .filter(|(_, state)| {
            state.removed_at.is_some()
                && !state.readded_after_removal
                && state.instructions_readded_at.is_some()
        })
        .map(|(server_name, state)| StaleResumeFinding {
            session_file: path.to_path_buf(),
            session_id: session_id.clone(),
            server_name,
            removed_at: state.removed_at,
        })
        .collect())
}

fn stale_resume_findings(cwd: &Path) -> Result<Vec<StaleResumeFinding>> {
    let home = home_dir()?;
    let dir = claude_projects_dir_for(&home, cwd);
    if !dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut findings = Vec::new();
    for path in recent_session_files(&dir, MAX_STALE_RESUME_SESSIONS) {
        findings.extend(analyze_session_file(&path)?);
    }
    Ok(findings)
}

// ---------------------------------------------------------------------------------------------
// Top-level `artesian doctor --mcp` report.
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Level {
    Ok,
    Warn,
    Fail,
}

fn report(level: Level, line: &str, fix: Option<&str>, problems: &mut usize) {
    let tag = match level {
        Level::Ok => "ok",
        Level::Warn => "warn",
        Level::Fail => "fail",
    };
    println!("  [{tag:<4}] {line}");
    if let Some(fix) = fix {
        println!("           fix: {fix}");
    }
    if matches!(level, Level::Fail) {
        *problems += 1;
    }
}

/// Physical footprint of a process, in MB.
///
/// Deliberately not RSS: a server that has been swapped out reports a few hundred kilobytes while
/// still owing hundreds of megabytes, and a machine deep enough in swap to do that is exactly the
/// one this check exists to explain.
#[cfg(target_os = "macos")]
fn process_footprint_mb(pid: u32) -> Option<f64> {
    let output = std::process::Command::new("vmmap")
        .args(["-summary", &pid.to_string()])
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&output.stdout);
    let raw = text
        .lines()
        .find(|line| line.starts_with("Physical footprint:"))?
        .split(':')
        .nth(1)?
        .trim()
        .to_string();
    let (value, scale) = match raw.chars().last()? {
        'G' => (&raw[..raw.len() - 1], 1024.0),
        'M' => (&raw[..raw.len() - 1], 1.0),
        'K' => (&raw[..raw.len() - 1], 1.0 / 1024.0),
        _ => (raw.as_str(), 1.0 / (1024.0 * 1024.0)),
    };
    Some(value.trim().parse::<f64>().ok()? * scale)
}

#[cfg(not(target_os = "macos"))]
fn process_footprint_mb(_pid: u32) -> Option<f64> {
    None
}

/// Combined footprint past which the running servers are worth a second look.
///
/// Not a correctness threshold — one server per open client is normal. It is the point where the
/// total stops being background noise on a laptop.
const MCP_FOOTPRINT_WARN_MB: f64 = 4096.0;

/// Inventory the live `artesian-mcp` processes and what they cost together.
///
/// Include the shared model worker in the total alongside the client-side memory servers.
fn check_running_processes(problems: &mut usize) {
    let processes = match discover_running_mcp_processes(true) {
        Ok(processes) => processes,
        Err(error) => {
            report(
                Level::Warn,
                &format!("processes: could not inventory running artesian-mcp processes: {error}"),
                None,
                problems,
            );
            return;
        }
    };

    if processes.is_empty() {
        report(
            Level::Ok,
            "processes: no artesian-mcp servers are running",
            None,
            problems,
        );
        return;
    }

    let measured = processes
        .iter()
        .map(|process| (process, process_footprint_mb(process.pid)))
        .collect::<Vec<_>>();
    let total_mb = measured
        .iter()
        .filter_map(|(_, footprint)| *footprint)
        .sum::<f64>();
    let unmeasured = measured
        .iter()
        .filter(|(_, footprint)| footprint.is_none())
        .count();

    let workers = processes
        .iter()
        .filter(|p| p.command.ends_with(" --inference-worker"))
        .count();
    let clients = processes.len() - workers;
    let summary = if total_mb > 0.0 {
        format!(
            "processes: {clients} MCP server(s), {workers} inference worker(s), {:.1} GB combined",
            total_mb / 1024.0
        )
    } else {
        format!("processes: {clients} MCP server(s), {workers} inference worker(s)")
    };

    let level = if total_mb >= MCP_FOOTPRINT_WARN_MB {
        Level::Warn
    } else {
        Level::Ok
    };
    let fix = (total_mb >= MCP_FOOTPRINT_WARN_MB).then_some(
        "check for MCP clients still using an older release and reconnect them to the shared worker",
    );
    report(level, &summary, fix, problems);

    for (process, footprint) in &measured {
        let cost = footprint
            .map(|mb| format!("{mb:>8.1} MB"))
            .unwrap_or_else(|| "        ? MB".to_string());
        println!(
            "           - pid {:<7} {cost}  {}",
            process.pid, process.command
        );
    }
    if unmeasured > 0 {
        println!("           ({unmeasured} process(es) reported no footprint)");
    }
}

fn check_path_health(reg: &McpRegistrationEntry, problems: &mut usize) {
    let label = format!("path ({}: {})", reg.source_label, reg.server_name);
    let Some(resolved) = resolve_registered_command(&reg.entry.command) else {
        report(
            Level::Fail,
            &format!(
                "{label}: command '{}' was not found (not on PATH, not a file)",
                reg.entry.command
            ),
            Some(
                "re-run `artesian init --register-mcp`, or repoint the registration at an installed artesian-mcp",
            ),
            problems,
        );
        return;
    };
    if !is_executable(&resolved) {
        report(
            Level::Fail,
            &format!(
                "{label}: {} exists but is not executable",
                resolved.display()
            ),
            Some(&format!("chmod +x {}", resolved.display())),
            problems,
        );
        return;
    }
    if is_cellar_pinned(&resolved.display().to_string()) {
        report(
            Level::Warn,
            &format!(
                "{label}: {} is a version-pinned Homebrew Cellar path",
                resolved.display()
            ),
            Some(&format!("use {CELLAR_STABLE_PATH} (survives upgrades)")),
            problems,
        );
    } else {
        report(
            Level::Ok,
            &format!("{label}: {} exists and is executable", resolved.display()),
            None,
            problems,
        );
    }

    let Some(target) = script_exec_target(&resolved) else {
        return;
    };
    let target_label = format!("{label} script exec target '{target}'");
    match resolve_registered_command(&target) {
        Some(target_path) if is_executable(&target_path) => {
            if is_cellar_pinned(&target_path.display().to_string()) {
                report(
                    Level::Warn,
                    &format!(
                        "{target_label}: {} is a version-pinned Homebrew Cellar path",
                        target_path.display()
                    ),
                    Some(&format!("use {CELLAR_STABLE_PATH} (survives upgrades)")),
                    problems,
                );
            } else {
                report(
                    Level::Ok,
                    &format!(
                        "{target_label}: {} exists and is executable",
                        target_path.display()
                    ),
                    None,
                    problems,
                );
            }
        }
        Some(target_path) => report(
            Level::Fail,
            &format!(
                "{target_label}: {} exists but is not executable",
                target_path.display()
            ),
            Some(&format!("chmod +x {}", target_path.display())),
            problems,
        ),
        None => report(
            Level::Fail,
            &format!("{target_label}: not found on PATH"),
            Some("install artesian-mcp on PATH (e.g. `brew install aquifer-labs/tap/artesian`)"),
            problems,
        ),
    }
}

fn is_script_interpreter(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "python" | "python3" | "node" | "sh" | "bash" | "zsh" | "env" | "ruby" | "perl"
    ) || lower.starts_with("python3.")
}

fn check_version_drift(target: &str, current_version: &str, problems: &mut usize) {
    let label = format!("version ({target})");
    let Some(path) = resolve_registered_command(target) else {
        report(
            Level::Warn,
            &format!("{label}: could not resolve to run --version"),
            Some("verify the binary is installed and on PATH"),
            problems,
        );
        return;
    };
    if is_script_interpreter(&path) {
        report(
            Level::Ok,
            &format!("{label}: wrapper invokes script interpreter; verified via handshake below"),
            None,
            problems,
        );
        return;
    }
    match probe_binary_version(&path) {
        VersionProbe::Found(text) => {
            let found = version_token(&text);
            if found == current_version {
                report(
                    Level::Ok,
                    &format!("{label}: {found} matches this CLI ({current_version})"),
                    None,
                    problems,
                );
            } else {
                report(
                    Level::Warn,
                    &format!("{label}: reports {found}, this CLI is {current_version}"),
                    Some("re-run `artesian init --register-mcp` or update the copy"),
                    problems,
                );
            }
        }
        VersionProbe::Failed(message) => report(
            Level::Warn,
            &format!("{label}: --version failed ({message})"),
            Some("re-run `artesian init --register-mcp` or update the copy"),
            problems,
        ),
        VersionProbe::NotInstalled => report(
            Level::Warn,
            &format!("{label}: not installed"),
            Some("re-run `artesian init --register-mcp` or update the copy"),
            problems,
        ),
    }
}

async fn check_handshake(entry: &RawServerEntry, problems: &mut usize) {
    let label = format!("handshake ({} {})", entry.command, entry.args.join(" "));
    match probe_handshake(&entry.command, &entry.args, &entry.env).await {
        Ok(ok) => report(
            Level::Ok,
            &format!(
                "{label}: responded in {}ms with {} tool(s)",
                ok.elapsed_ms, ok.tools_count
            ),
            None,
            problems,
        ),
        Err(error) => report(
            Level::Fail,
            &format!("{label}: {error}"),
            Some(
                "run the command manually and check stderr, or re-run `artesian init --register-mcp`",
            ),
            problems,
        ),
    }
}

fn check_stale_resume(cwd: &Path, problems: &mut usize) {
    match stale_resume_findings(cwd) {
        Ok(findings) if findings.is_empty() => report(
            Level::Ok,
            "stale-resume: no stale resumed sessions detected in the most recent transcripts",
            None,
            problems,
        ),
        Ok(findings) => {
            for finding in findings {
                let removed_at = finding.removed_at.as_deref().unwrap_or("unknown time");
                report(
                    Level::Warn,
                    &format!(
                        "stale-resume: session {} ({}) removed '{}' tools at {removed_at} and \
                         never re-added them, though its MCP instructions were re-added later — \
                         this Claude session sees the server's instructions but cannot call its tools",
                        finding.session_id.as_deref().unwrap_or("unknown"),
                        finding.session_file.display(),
                        finding.server_name,
                    ),
                    Some(
                        "start a NEW chat (do not resume this session) — this is an upstream Claude Code resume limitation",
                    ),
                    problems,
                );
            }
        }
        Err(error) => report(
            Level::Warn,
            &format!("stale-resume: could not scan Claude Code session transcripts: {error}"),
            Some("check read permissions on ~/.claude/projects"),
            problems,
        ),
    }
}

fn canonical_config_path() -> Option<PathBuf> {
    if let Some(explicit) = std::env::var_os("ARTESIAN_CONFIG").filter(|p| !p.is_empty()) {
        return Some(PathBuf::from(explicit));
    }
    let config_home = std::env::var_os("XDG_CONFIG_HOME")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
        .or_else(|| home_dir().ok().map(|home| home.join(".config")))?;
    let candidate = config_home.join("artesian").join("artesian.toml");
    candidate.exists().then_some(candidate)
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct NativePlugins {
    pub agy: Option<String>,
    pub claude: Option<String>,
    pub codex: Option<String>,
}

impl NativePlugins {
    pub(crate) fn any_installed(&self) -> bool {
        self.agy.is_some() || self.claude.is_some() || self.codex.is_some()
    }
}

pub(crate) fn codex_home(home: &Path) -> PathBuf {
    std::env::var_os("CODEX_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join(".codex"))
}

pub(crate) fn codex_plugin_enabled(codex_dir: &Path) -> bool {
    let config_path = codex_dir.join("config.toml");
    let explicit = fs::read_to_string(&config_path)
        .ok()
        .and_then(|text| text.parse::<toml_edit::DocumentMut>().ok())
        .and_then(|doc| {
            doc.get("plugins")
                .and_then(|p| p.as_table_like())
                .and_then(|p| p.get("artesian@aquifer-labs"))
                .and_then(|e| e.as_table_like())
                .and_then(|e| e.get("enabled"))
                .and_then(|v| v.as_bool())
        });
    match explicit {
        Some(false) => false,
        Some(true) => true,
        None => codex_dir
            .join("plugins/cache/aquifer-labs/artesian")
            .is_dir(),
    }
}

fn parse_semver_triple(value: &str) -> Option<(u32, u32, u32)> {
    let mut parts = value.split('.');
    let parse_part = |part: Option<&str>| {
        let s = part?;
        let n = s.parse::<u32>().ok()?;
        (n.to_string() == s).then_some(n)
    };
    let triple = (
        parse_part(parts.next())?,
        parse_part(parts.next())?,
        parse_part(parts.next())?,
    );
    parts.next().is_none().then_some(triple)
}

fn parse_claude_plugin_install_path(text: &str) -> Option<PathBuf> {
    let json = serde_json::from_str::<Value>(text).ok()?;
    let entry = json
        .get("plugins")
        .and_then(|p| p.get("artesian@aquifer-labs"))
        .or_else(|| json.get("artesian@aquifer-labs"))?;
    let install_path = entry
        .as_array()
        .and_then(|arr| arr.first())
        .or(Some(entry))
        .and_then(|item| item.get("installPath"))
        .and_then(Value::as_str)?;
    let trimmed = install_path.trim();
    (!trimmed.is_empty()).then(|| PathBuf::from(trimmed))
}

fn is_safe_real_dir(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|meta| !meta.file_type().is_symlink() && meta.is_dir())
}

pub(crate) fn claude_plugin_install_dir(home: &Path) -> Option<PathBuf> {
    let claude_path = home.join(".claude/plugins/installed_plugins.json");
    if let Ok(text) = fs::read_to_string(&claude_path)
        && let Some(path) = parse_claude_plugin_install_path(&text)
        && is_safe_real_dir(&path)
    {
        return Some(path);
    }
    let fallback = home.join(".claude/plugins/artesian");
    check_regular_plugin_file(&fallback, "plugin.json")
        .is_ok()
        .then_some(fallback)
}

pub(crate) fn codex_plugin_install_dir(codex_dir: &Path) -> Option<PathBuf> {
    let cache = codex_dir.join("plugins/cache/aquifer-labs/artesian");
    fs::read_dir(&cache)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            if !is_safe_real_dir(&path) {
                return None;
            }
            let name = entry.file_name().into_string().ok()?;
            let ver = parse_semver_triple(&name)?;
            Some((ver, path))
        })
        .max_by_key(|(ver, _)| *ver)
        .map(|(_, path)| path)
}

pub(crate) fn extract_launcher_version(content: &str) -> Option<String> {
    for line in content.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("VERSION") {
            let rest = rest.trim_start();
            if let Some(rhs) = rest.strip_prefix('=') {
                let value = rhs.trim().trim_matches('"').trim_matches('\'');
                if !value.is_empty() {
                    return Some(value.to_string());
                }
            }
        }
    }
    None
}

pub(crate) fn validate_hooks_json_schema(val: &Value) -> std::result::Result<(), String> {
    let Some(obj) = val.as_object() else {
        return Err("hooks.json must be a JSON object".to_string());
    };
    if obj.is_empty() {
        return Err("hooks.json must define at least one named hook".to_string());
    }
    if obj.contains_key("hooks") {
        return Err(
            "hooks.json uses Claude/Codex top-level \"hooks\" wrapper; Antigravity plugins require top-level named hooks with flat handler arrays"
                .to_string(),
        );
    }
    for (hook_name, spec) in obj {
        let Some(spec_obj) = spec.as_object() else {
            return Err(format!("hook \"{hook_name}\" must be a JSON object"));
        };
        let mut saw_event = false;
        for (event, entries) in spec_obj {
            if event == "enabled" {
                continue;
            }
            saw_event = true;
            let Some(entries_arr) = entries.as_array() else {
                return Err(format!("hook \"{hook_name}\".{event} must be an array"));
            };
            if entries_arr.is_empty() {
                return Err(format!("hook \"{hook_name}\".{event} must not be empty"));
            }
            for entry in entries_arr {
                let is_grouped = matches!(event.as_str(), "PreToolUse" | "PostToolUse");
                let handlers: Vec<&Value> = if is_grouped {
                    let Some(arr) = entry.get("hooks").and_then(Value::as_array) else {
                        return Err(format!(
                            "hook \"{hook_name}\".{event} entries must wrap handlers in a \"hooks\" array"
                        ));
                    };
                    if arr.is_empty() {
                        return Err(format!(
                            "hook \"{hook_name}\".{event} handler array must not be empty"
                        ));
                    }
                    arr.iter().collect()
                } else {
                    vec![entry]
                };
                for handler in handlers {
                    let valid_type = handler
                        .get("type")
                        .and_then(Value::as_str)
                        .is_none_or(|t| t == "command");
                    let valid_cmd = handler
                        .get("command")
                        .and_then(Value::as_str)
                        .is_some_and(|c| !c.trim().is_empty());
                    if !(valid_type && valid_cmd) {
                        return Err(format!(
                            "hook \"{hook_name}\".{event} handlers must specify type=\"command\" and non-empty command"
                        ));
                    }
                }
            }
        }
        if !saw_event {
            return Err(format!(
                "hook \"{hook_name}\" must define at least one event"
            ));
        }
    }
    Ok(())
}

pub(crate) enum PluginFileReadError {
    NotFound,
    UnsafeOrUnreadable(String),
}

pub(crate) fn check_regular_plugin_file(
    plugin_dir: &Path,
    rel: &str,
) -> std::result::Result<PathBuf, PluginFileReadError> {
    match fs::symlink_metadata(plugin_dir) {
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err(PluginFileReadError::UnsafeOrUnreadable(format!(
                "symlinked plugin root directory: {}",
                plugin_dir.display()
            )));
        }
        Ok(meta) if !meta.is_dir() => {
            return Err(PluginFileReadError::UnsafeOrUnreadable(format!(
                "non-directory plugin root: {}",
                plugin_dir.display()
            )));
        }
        Ok(_) => {}
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Err(PluginFileReadError::NotFound);
        }
        Err(err) => {
            return Err(PluginFileReadError::UnsafeOrUnreadable(format!(
                "cannot inspect plugin root {}: {err}",
                plugin_dir.display()
            )));
        }
    }
    let mut cur = plugin_dir.to_path_buf();
    let components: Vec<_> = Path::new(rel).components().collect();
    for (idx, component) in components.iter().enumerate() {
        if !matches!(component, std::path::Component::Normal(_)) {
            return Err(PluginFileReadError::UnsafeOrUnreadable(format!(
                "non-normal plugin path component in {rel:?}"
            )));
        }
        cur.push(component.as_os_str());
        let is_last = idx + 1 == components.len();
        let rel_cur = cur
            .strip_prefix(plugin_dir)
            .unwrap_or(&cur)
            .display()
            .to_string();
        match fs::symlink_metadata(&cur) {
            Ok(meta) if meta.file_type().is_symlink() => {
                let kind = if is_last { "file" } else { "directory" };
                return Err(PluginFileReadError::UnsafeOrUnreadable(format!(
                    "symlinked plugin {kind}: {rel_cur}"
                )));
            }
            Ok(meta) if !is_last && !meta.is_dir() => {
                return Err(PluginFileReadError::UnsafeOrUnreadable(format!(
                    "non-directory plugin path: {rel_cur}"
                )));
            }
            Ok(meta) if is_last && !meta.is_file() => {
                return Err(PluginFileReadError::UnsafeOrUnreadable(format!(
                    "non-file plugin path: {rel_cur}"
                )));
            }
            Ok(_) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Err(PluginFileReadError::NotFound);
            }
            Err(err) => {
                return Err(PluginFileReadError::UnsafeOrUnreadable(format!(
                    "cannot inspect plugin path: {rel_cur}: {err}"
                )));
            }
        }
    }
    Ok(cur)
}

fn read_regular_plugin_file(
    plugin_dir: &Path,
    rel: &str,
) -> std::result::Result<String, PluginFileReadError> {
    let cur = check_regular_plugin_file(plugin_dir, rel)?;
    fs::read_to_string(&cur).map_err(|err| {
        PluginFileReadError::UnsafeOrUnreadable(format!("unreadable plugin file: {rel}: {err}"))
    })
}

pub(crate) fn validate_plugin_bundle(plugin_dir: &Path) -> Vec<String> {
    let mut issues = Vec::new();
    match fs::symlink_metadata(plugin_dir) {
        Ok(meta) if meta.file_type().is_symlink() => {
            issues.push(format!(
                "symlinked plugin root directory: {}",
                plugin_dir.display()
            ));
            return issues;
        }
        Ok(meta) if !meta.is_dir() => {
            issues.push(format!(
                "non-directory plugin root: {}",
                plugin_dir.display()
            ));
            return issues;
        }
        Ok(_) => {}
        Err(err) => {
            issues.push(format!(
                "cannot inspect plugin root {}: {err}",
                plugin_dir.display()
            ));
            return issues;
        }
    }
    let plugin_version = match read_regular_plugin_file(plugin_dir, "plugin.json") {
        Ok(text) => match serde_json::from_str::<Value>(&text) {
            Ok(val) => match val
                .get("version")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|v| !v.is_empty())
            {
                Some(v) => Some(v.to_string()),
                None => {
                    issues.push("plugin.json is missing a non-empty \"version\"".to_string());
                    None
                }
            },
            Err(err) => {
                issues.push(format!("plugin.json is invalid JSON: {err}"));
                None
            }
        },
        Err(PluginFileReadError::NotFound) => {
            issues.push("missing plugin.json".to_string());
            None
        }
        Err(PluginFileReadError::UnsafeOrUnreadable(msg)) => {
            issues.push(msg);
            None
        }
    };

    for required in ["rules/artesian-memory.md", "skills/artesian-setup/SKILL.md"] {
        let req_path = plugin_dir.join(required);
        match fs::symlink_metadata(&req_path) {
            Ok(meta) if meta.file_type().is_symlink() => {
                issues.push(format!("symlinked plugin markdown file: {required}"));
            }
            Ok(meta) if !meta.is_file() => {
                issues.push(format!("non-file plugin markdown path: {required}"));
            }
            Ok(_) => match fs::read_to_string(&req_path) {
                Ok(text) if !text.trim().is_empty() => {}
                Ok(_) => issues.push(format!("empty plugin markdown file: {required}")),
                Err(err) => {
                    issues.push(format!(
                        "unreadable plugin markdown file: {required}: {err}"
                    ));
                }
            },
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                issues.push(format!("missing plugin markdown file: {required}"));
            }
            Err(err) => {
                issues.push(format!(
                    "cannot inspect plugin markdown file: {required}: {err}"
                ));
            }
        }
    }

    let rules_dir = plugin_dir.join("rules");
    for dir in [rules_dir, plugin_dir.join("skills")] {
        let mut stack = vec![dir];
        while let Some(cur) = stack.pop() {
            let rel_cur = cur
                .strip_prefix(plugin_dir)
                .unwrap_or(&cur)
                .display()
                .to_string();
            match fs::symlink_metadata(&cur) {
                Ok(meta) if meta.file_type().is_symlink() => {
                    issues.push(format!("symlinked plugin markdown directory: {rel_cur}"));
                    continue;
                }
                Ok(meta) if !meta.is_dir() => {
                    issues.push(format!("non-directory plugin markdown path: {rel_cur}"));
                    continue;
                }
                Ok(_) => {}
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
                Err(err) => {
                    issues.push(format!(
                        "cannot inspect plugin markdown directory: {rel_cur}: {err}"
                    ));
                    continue;
                }
            }
            let entries = match fs::read_dir(&cur) {
                Ok(entries) => entries,
                Err(err) => {
                    issues.push(format!(
                        "cannot read plugin markdown directory: {rel_cur}: {err}"
                    ));
                    continue;
                }
            };
            for entry in entries {
                let entry = match entry {
                    Ok(entry) => entry,
                    Err(err) => {
                        issues.push(format!(
                            "error reading entry in plugin directory {rel_cur}: {err}"
                        ));
                        continue;
                    }
                };
                let path = entry.path();
                let rel = path
                    .strip_prefix(plugin_dir)
                    .unwrap_or(&path)
                    .display()
                    .to_string();
                let meta = match fs::symlink_metadata(&path) {
                    Ok(meta) => meta,
                    Err(err) => {
                        issues.push(format!("cannot inspect plugin path {rel}: {err}"));
                        continue;
                    }
                };
                let file_type = meta.file_type();
                if file_type.is_symlink() {
                    issues.push(format!("symlinked plugin markdown path: {rel}"));
                    continue;
                }
                if file_type.is_dir() {
                    stack.push(path);
                } else if file_type.is_file()
                    && path.extension().and_then(|s| s.to_str()) == Some("md")
                {
                    match fs::read_to_string(&path) {
                        Ok(text) if text.trim().is_empty() => {
                            issues.push(format!("empty plugin markdown file: {rel}"));
                        }
                        Ok(_) => {}
                        Err(err) => {
                            issues.push(format!("unreadable plugin markdown file: {rel}: {err}"));
                        }
                    }
                }
            }
        }
    }

    match read_regular_plugin_file(plugin_dir, "hooks.json") {
        Ok(text) => match serde_json::from_str::<Value>(&text) {
            Ok(val) => {
                if let Err(err) = validate_hooks_json_schema(&val) {
                    issues.push(err);
                }
            }
            Err(err) => issues.push(format!("hooks.json is invalid JSON: {err}")),
        },
        Err(PluginFileReadError::NotFound) => issues.push("missing hooks.json".to_string()),
        Err(PluginFileReadError::UnsafeOrUnreadable(msg)) => issues.push(msg),
    }

    match read_regular_plugin_file(plugin_dir, "bin/artesian-mcp") {
        Ok(content) => match extract_launcher_version(&content) {
            Some(launcher_ver) => {
                if let Some(ref expected) = plugin_version
                    && launcher_ver != *expected
                {
                    issues.push(format!(
                        "bin/artesian-mcp VERSION ({launcher_ver}) does not match plugin.json ({expected})"
                    ));
                }
            }
            None => issues.push("bin/artesian-mcp is missing VERSION constant".to_string()),
        },
        Err(PluginFileReadError::NotFound) => {
            issues.push("missing bin/artesian-mcp launcher".to_string())
        }
        Err(PluginFileReadError::UnsafeOrUnreadable(msg)) => issues.push(msg),
    }

    if let Some(ref expected) = plugin_version {
        match read_regular_plugin_file(plugin_dir, ".claude-plugin/plugin.json") {
            Ok(text) => match serde_json::from_str::<Value>(&text)
                .ok()
                .and_then(|v| v.get("version").and_then(Value::as_str).map(str::to_string))
            {
                Some(claude_ver) if claude_ver == *expected => {}
                Some(claude_ver) => issues.push(format!(
                    ".claude-plugin/plugin.json version ({claude_ver}) does not match plugin.json ({expected})"
                )),
                None => issues.push(
                    ".claude-plugin/plugin.json is missing a valid \"version\"".to_string(),
                ),
            },
            Err(PluginFileReadError::NotFound) => {}
            Err(PluginFileReadError::UnsafeOrUnreadable(msg)) => issues.push(msg),
        }
    }

    let references_run_launcher = ["mcp_config.json", "mcp.json", "hooks.json"]
        .into_iter()
        .any(|rel| {
            read_regular_plugin_file(plugin_dir, rel)
                .is_ok_and(|text| text.contains("run-launcher.mjs"))
        });
    if references_run_launcher {
        match check_regular_plugin_file(plugin_dir, "bin/run-launcher.mjs") {
            Ok(_) => {}
            Err(PluginFileReadError::NotFound) => {
                issues.push("missing bin/run-launcher.mjs launcher".to_string());
            }
            Err(PluginFileReadError::UnsafeOrUnreadable(msg)) => {
                issues.push(msg);
            }
        }
    }

    issues
}

fn check_plugin_bundle_integrity(label: &str, plugin_dir: &Path, problems: &mut usize) {
    let issues = validate_plugin_bundle(plugin_dir);
    if issues.is_empty() {
        report(
            Level::Ok,
            &format!("plugin bundle ({label}): ok ({})", plugin_dir.display()),
            None,
            problems,
        );
    } else {
        for issue in issues {
            report(
                Level::Fail,
                &format!("plugin bundle ({label}): {issue}"),
                Some("run `artesian update` to sync native plugins"),
                problems,
            );
        }
    }
}

fn resolve_doctor_config_path_with(
    cwd: &Path,
    env_config: Option<&Path>,
    xdg_config_home: Option<&Path>,
    home: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(explicit) = env_config {
        return Some(explicit.to_path_buf());
    }
    for ancestor in cwd.ancestors() {
        let root_candidate = ancestor.join("artesian.toml");
        if root_candidate.is_file() {
            return Some(root_candidate);
        }
        let nested_candidate = ancestor.join(".artesian/artesian.toml");
        if nested_candidate.is_file() {
            return Some(nested_candidate);
        }
    }
    let config_home = xdg_config_home
        .map(Path::to_path_buf)
        .or_else(|| home.map(|h| h.join(".config")));
    if let Some(base) = config_home {
        let candidate = base.join("artesian/artesian.toml");
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn authority_has_userinfo(raw: &str) -> bool {
    let Some((_, rest)) = raw.split_once("://") else {
        return false;
    };
    let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    rest[..end].contains('@')
}

fn parse_http_probe_url(raw: &str, label: &str) -> std::result::Result<reqwest::Url, String> {
    let trimmed = raw.trim();
    let safe = artesian_core::sanitize_url_for_display(trimmed);
    let parsed =
        reqwest::Url::parse(trimmed).map_err(|err| format!("invalid {label} {safe}: {err}"))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(format!("invalid {label} {safe}: unsupported scheme"));
    }
    if parsed.host_str().is_none_or(str::is_empty) {
        return Err(format!("invalid {label} {safe}: missing host"));
    }
    if !parsed.username().is_empty()
        || parsed.password().is_some()
        || authority_has_userinfo(trimmed)
    {
        return Err(format!(
            "invalid {label} {safe}: userinfo/credentials are forbidden"
        ));
    }
    Ok(parsed)
}

fn format_probe_base_url(mut parsed: reqwest::Url) -> String {
    parsed.set_query(None);
    parsed.set_fragment(None);
    parsed.as_str().trim_end_matches('/').to_string()
}

fn derive_qdrant_rest_probe_url_with(
    memory: &artesian_core::MemoryConfig,
    env_qdrant_url: Option<&str>,
    env_rest_url: Option<&str>,
) -> std::result::Result<Option<String>, String> {
    // Explicit empty string (`qdrant_url = ""`) selects embedded Edge, overriding ambient env vars.
    if memory
        .qdrant_url
        .as_deref()
        .is_some_and(|s| s.trim().is_empty())
    {
        return Ok(None);
    }
    let effective_qdrant = match memory.qdrant_url.as_deref() {
        Some(raw) => Some(raw.trim()),
        None => env_qdrant_url.map(str::trim).filter(|s| !s.is_empty()),
    };
    // Always validate qdrant_url even when a REST override is configured.
    let parsed_qdrant = effective_qdrant
        .map(|raw| parse_http_probe_url(raw, "qdrant URL"))
        .transpose()?;

    // Match runtime: when qdrant_url is absent in config and env, embedded Edge is selected
    // even if QDRANT_REST_URL is set.
    let Some(mut parsed) = parsed_qdrant else {
        return Ok(None);
    };

    if let Some(rest) = memory
        .qdrant_rest_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let parsed_rest = parse_http_probe_url(rest, "qdrant URL (qdrant_rest_url)")?;
        return Ok(Some(format_probe_base_url(parsed_rest)));
    }
    if let Some(env_rest) = env_rest_url.map(str::trim).filter(|s| !s.is_empty()) {
        let parsed_rest = parse_http_probe_url(env_rest, "qdrant URL (QDRANT_REST_URL)")?;
        return Ok(Some(format_probe_base_url(parsed_rest)));
    }
    // Match runtime QdrantEndpoints::from_urls port derivation.
    match parsed.port() {
        Some(6333) => {}
        Some(6334) | None => {
            let _ = parsed.set_port(Some(6333));
        }
        Some(port) => {
            return Err(format!(
                "cannot derive Qdrant REST endpoint from custom qdrant_url port {port}; pass qdrant_rest_url explicitly"
            ));
        }
    }
    Ok(Some(format_probe_base_url(parsed)))
}

fn derive_qdrant_rest_probe_url(
    memory: &artesian_core::MemoryConfig,
) -> std::result::Result<Option<String>, String> {
    let env_qdrant = std::env::var("QDRANT_URL").ok();
    let env_rest = std::env::var("QDRANT_REST_URL").ok();
    derive_qdrant_rest_probe_url_with(memory, env_qdrant.as_deref(), env_rest.as_deref())
}

fn resolve_backend_root(cfg_path: &Path, root: &str) -> PathBuf {
    let raw = PathBuf::from(root);
    if raw.is_absolute() {
        raw
    } else {
        cfg_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .join(raw)
    }
}

fn backend_kind_label(kind: artesian_core::MemoryBackendKind) -> &'static str {
    use artesian_core::MemoryBackendKind;
    match kind {
        MemoryBackendKind::Files => "files",
        MemoryBackendKind::Okf => "okf",
        MemoryBackendKind::SqliteVec => "sqlite-vec",
        MemoryBackendKind::Qdrant => "qdrant",
        MemoryBackendKind::TencentDb => "tencent-db",
    }
}

fn classify_qdrant_probe_status(display_url: &str, status: reqwest::StatusCode) -> String {
    if matches!(
        status,
        reqwest::StatusCode::UNAUTHORIZED | reqwest::StatusCode::FORBIDDEN
    ) {
        format!(
            "{display_url} rejected authentication (HTTP {status}; check API key env var — value not shown)"
        )
    } else {
        format!("{display_url} returned HTTP {status}")
    }
}

fn classify_qdrant_probe_error(display_url: &str, err: reqwest::Error) -> String {
    if err.is_timeout() {
        format!("{display_url} timed out: {}", err.without_url())
    } else if err.is_connect() {
        format!(
            "{display_url} connection refused/unreachable: {}",
            err.without_url()
        )
    } else {
        format!("{display_url} unreachable: {}", err.without_url())
    }
}

fn resolve_explicit_qdrant_api_key(memory: &artesian_core::MemoryConfig) -> Option<String> {
    let var_name = memory.qdrant_api_key_env.as_deref()?.trim();
    if var_name.is_empty() {
        return None;
    }
    std::env::var(var_name)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

async fn probe_qdrant_collection_read_only(
    base_url: &str,
    collection: &str,
    api_key: Option<&str>,
) -> Vec<(Level, String, Option<&'static str>)> {
    let mut findings = Vec::new();
    let client = match reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .redirect(reqwest::redirect::Policy::none())
        .build()
    {
        Ok(c) => c,
        Err(e) => {
            findings.push((
                Level::Fail,
                format!("qdrant collection probe client failed: {e}"),
                None,
            ));
            return findings;
        }
    };
    let display_base = artesian_core::sanitize_url_for_display(base_url);
    let col_url = format!("{base_url}/collections/{collection}");
    let display_col = format!("{display_base}/collections/{collection}");
    let mut req = client.get(&col_url);
    if let Some(key) = api_key {
        req = req.header("api-key", key);
    }
    match req.send().await {
        Ok(resp) if resp.status().is_success() => {
            findings.push((
                Level::Ok,
                format!("qdrant collection '{collection}' reachable ({display_col})"),
                None,
            ));
            if let Ok(body) = resp.json::<Value>().await {
                let schema = body
                    .pointer("/result/payload_schema")
                    .and_then(Value::as_object);
                let missing: Vec<&str> = aquifer::REQUIRED_PAYLOAD_INDEXES
                    .iter()
                    .copied()
                    .filter(|field| {
                        let native = crate::migrate_v2::qdrant_native_field(field);
                        schema.is_none_or(|s| !s.contains_key(native))
                    })
                    .collect();
                if missing.is_empty() {
                    findings.push((
                        Level::Ok,
                        format!(
                            "qdrant collection '{collection}' has all {} required payload indexes",
                            aquifer::REQUIRED_PAYLOAD_INDEXES.len()
                        ),
                        None,
                    ));
                } else {
                    findings.push((
                        Level::Warn,
                        format!(
                            "qdrant collection '{collection}' missing {} required payload index(es): {}",
                            missing.len(),
                            missing.join(", ")
                        ),
                        Some("run `artesian memory migrate-v2 --apply --collection <name>`"),
                    ));
                }
            }
        }
        Ok(resp) if resp.status() == reqwest::StatusCode::NOT_FOUND => {
            findings.push((
                Level::Warn,
                format!("qdrant collection '{collection}' not found ({display_col})"),
                Some("initialize the collection or run `artesian onboard`"),
            ));
            return findings;
        }
        Ok(resp) => {
            findings.push((
                Level::Fail,
                classify_qdrant_probe_status(&display_col, resp.status()),
                Some("verify Qdrant API key env var and collection read permissions"),
            ));
            return findings;
        }
        Err(err) => {
            findings.push((
                Level::Fail,
                classify_qdrant_probe_error(&display_col, err),
                Some("verify Qdrant endpoint reachability and timeout"),
            ));
            return findings;
        }
    }

    let compat_uuid = crate::migrate_v2::compat_qdrant_point_id();
    let compat_url = format!("{base_url}/collections/{collection}/points/{compat_uuid}");
    let display_compat = format!("{display_base}/collections/{collection}/points/{compat_uuid}");
    let mut compat_req = client.get(&compat_url);
    if let Some(key) = api_key {
        compat_req = compat_req.header("api-key", key);
    }
    match compat_req.send().await {
        Ok(resp) if resp.status().is_success() => {
            findings.push((
                Level::Ok,
                format!("qdrant collection '{collection}' has __artesian_compat sentinel"),
                None,
            ));
        }
        Ok(resp) if resp.status() == reqwest::StatusCode::NOT_FOUND => {
            findings.push((
                Level::Warn,
                format!("qdrant collection '{collection}' is missing __artesian_compat sentinel"),
                Some("run `artesian memory migrate-v2 --apply --collection <name>` to repair"),
            ));
        }
        Ok(resp) => {
            findings.push((
                Level::Fail,
                classify_qdrant_probe_status(&display_compat, resp.status()),
                Some("verify Qdrant API key env var and point read permissions"),
            ));
        }
        Err(err) => {
            findings.push((
                Level::Fail,
                classify_qdrant_probe_error(&display_compat, err),
                Some("verify Qdrant endpoint reachability and timeout"),
            ));
        }
    }
    findings
}

async fn probe_backend_read_only(
    cfg_path: &Path,
    memory: &artesian_core::MemoryConfig,
) -> std::result::Result<(Level, String), String> {
    use artesian_core::MemoryBackendKind;
    match memory.backend {
        MemoryBackendKind::Files | MemoryBackendKind::Okf => {
            let label = backend_kind_label(memory.backend);
            let root = resolve_backend_root(cfg_path, &memory.root);
            let meta = fs::metadata(&root)
                .map_err(|e| format!("{label} root {} is unreadable: {e}", root.display()))?;
            if !meta.is_dir() {
                return Err(format!(
                    "{label} root {} is not a directory",
                    root.display()
                ));
            }
            fs::read_dir(&root)
                .map_err(|e| format!("cannot list {label} root {}: {e}", root.display()))?;
            Ok((
                Level::Ok,
                format!("{label} root readable ({})", root.display()),
            ))
        }
        MemoryBackendKind::SqliteVec => {
            let root = resolve_backend_root(cfg_path, &memory.root);
            if root.exists() {
                let meta = fs::metadata(&root).map_err(|e| {
                    format!("sqlite-vec path {} is unreadable: {e}", root.display())
                })?;
                if meta.is_file() {
                    fs::File::open(&root).map_err(|e| {
                        format!("cannot open sqlite-vec file {}: {e}", root.display())
                    })?;
                    return Ok((
                        Level::Ok,
                        format!("sqlite-vec file readable ({})", root.display()),
                    ));
                }
                if meta.is_dir() {
                    fs::read_dir(&root).map_err(|e| {
                        format!("cannot list sqlite-vec root {}: {e}", root.display())
                    })?;
                    return Ok((
                        Level::Ok,
                        format!("sqlite-vec root readable ({})", root.display()),
                    ));
                }
            }
            let parent = root
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            fs::read_dir(parent).map_err(|e| {
                format!(
                    "sqlite-vec path {} does not exist and parent {} is unreadable: {e}",
                    root.display(),
                    parent.display()
                )
            })?;
            Ok((
                Level::Warn,
                format!(
                    "sqlite-vec path {} not yet created (parent {} readable)",
                    root.display(),
                    parent.display()
                ),
            ))
        }
        MemoryBackendKind::Qdrant => {
            if let Some(base_url) = derive_qdrant_rest_probe_url(memory)? {
                // Health probes (/healthz, /readyz) are unauthenticated: NEVER read
                // qdrant_api_key_env, attach credentials, or follow redirects.
                let client = reqwest::Client::builder()
                    .timeout(Duration::from_secs(2))
                    .redirect(reqwest::redirect::Policy::none())
                    .build()
                    .map_err(|e| format!("failed to build HTTP probe client: {e}"))?;
                let mut last_err = String::new();
                for path in ["/healthz", "/readyz"] {
                    let url = format!("{base_url}{path}");
                    let display_url = format!(
                        "{}{path}",
                        artesian_core::sanitize_url_for_display(&base_url)
                    );
                    match client.get(&url).send().await {
                        Ok(resp) if resp.status().is_success() => {
                            return Ok((
                                Level::Ok,
                                format!(
                                    "qdrant REST health probe ok (gRPC not probed; {display_url} -> {})",
                                    resp.status()
                                ),
                            ));
                        }
                        Ok(resp) => {
                            last_err = classify_qdrant_probe_status(&display_url, resp.status());
                        }
                        Err(err) => {
                            last_err = classify_qdrant_probe_error(&display_url, err);
                        }
                    }
                }
                return Err(format!("qdrant read-only probe failed: {last_err}"));
            }
            let root = resolve_backend_root(cfg_path, &memory.root);
            let edge_dir = root.join("qdrant-edge");
            let probe_dir = if edge_dir.exists() { &edge_dir } else { &root };
            let meta = fs::metadata(probe_dir).map_err(|e| {
                format!(
                    "qdrant-edge path {} is unreadable: {e}",
                    probe_dir.display()
                )
            })?;
            if !meta.is_dir() {
                return Err(format!(
                    "qdrant-edge path {} is not a directory",
                    probe_dir.display()
                ));
            }
            fs::read_dir(probe_dir).map_err(|e| {
                format!("cannot list qdrant-edge path {}: {e}", probe_dir.display())
            })?;
            Ok((
                Level::Ok,
                format!("qdrant-edge root readable ({})", probe_dir.display()),
            ))
        }
        MemoryBackendKind::TencentDb => Err("tencent-db backend is not yet available".to_string()),
    }
}

fn registered_absolute_config_path(registrations: &[McpRegistrationEntry]) -> Option<PathBuf> {
    for reg in registrations {
        let mut args = reg.entry.args.iter();
        while let Some(arg) = args.next() {
            let candidate = if arg == "--config" {
                args.next().map(String::as_str)
            } else {
                arg.strip_prefix("--config=")
            };
            if let Some(raw) = candidate {
                let path = Path::new(raw);
                if path.is_absolute() && path.is_file() {
                    return Some(path.to_path_buf());
                }
            }
        }
    }
    None
}

async fn check_backend_config_readiness(
    cwd: &Path,
    explicit_config: Option<&Path>,
    registered_config: Option<&Path>,
    problems: &mut usize,
) {
    let env_config = std::env::var_os("ARTESIAN_CONFIG")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from);
    let xdg_config_home = std::env::var_os("XDG_CONFIG_HOME")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from);
    let home = home_dir().ok();
    println!("[config]");
    let Some(cfg_path) = resolve_doctor_config_path_with(
        cwd,
        explicit_config
            .or(env_config.as_deref())
            .or(registered_config),
        xdg_config_home.as_deref(),
        home.as_deref(),
    ) else {
        report(
            Level::Warn,
            "backend config: no artesian.toml found (defaulting to local files backend)",
            Some("run `artesian onboard --guided --dry-run` to preview setup"),
            problems,
        );
        return;
    };
    let parsed = fs::read_to_string(&cfg_path)
        .map_err(|e| e.to_string())
        .and_then(|text| artesian_core::ArtesianConfig::from_toml_validated(&text));
    let config = match parsed {
        Ok(cfg) => {
            report(
                Level::Ok,
                &format!(
                    "backend config: valid ({}, backend={})",
                    cfg_path.display(),
                    backend_kind_label(cfg.memory.backend)
                ),
                None,
                problems,
            );
            cfg
        }
        Err(err) => {
            report(
                Level::Fail,
                &format!("backend config: invalid {}: {err}", cfg_path.display()),
                Some("fix artesian.toml errors or rerun `artesian onboard --guided --dry-run`"),
                problems,
            );
            return;
        }
    };
    println!("[backend-probe]");
    match probe_backend_read_only(&cfg_path, &config.memory).await {
        Ok((level, msg)) => report(
            level,
            &format!("backend probe: {msg}"),
            (level == Level::Warn).then_some("initialize the backend store if needed"),
            problems,
        ),
        Err(err) => report(
            Level::Fail,
            &format!("backend probe: {err}"),
            Some("verify storage root permissions or remote Qdrant endpoint"),
            problems,
        ),
    }
    // Only send credentials on an explicitly passed --config (never on repo-discovered auto-config).
    if explicit_config.is_some()
        && config.memory.backend == artesian_core::MemoryBackendKind::Qdrant
        && let Ok(Some(base_url)) = derive_qdrant_rest_probe_url(&config.memory)
    {
        let api_key = resolve_explicit_qdrant_api_key(&config.memory);
        let collection = config.memory.collection.trim();
        if !collection.is_empty() {
            for (level, msg, fix) in
                probe_qdrant_collection_read_only(&base_url, collection, api_key.as_deref()).await
            {
                report(level, &msg, fix, problems);
            }
        }
    }
}

fn check_installed_plugin_bundles(home: &Path, codex_dir: &Path, problems: &mut usize) {
    let agy_dir = home.join(".gemini/config/plugins/artesian");
    if agy_dir.is_dir() {
        check_plugin_bundle_integrity("Antigravity", &agy_dir, problems);
    }
    if let Some(claude_dir) = claude_plugin_install_dir(home) {
        check_plugin_bundle_integrity("Claude Code", &claude_dir, problems);
    }
    if codex_plugin_enabled(codex_dir)
        && let Some(codex_plugin_dir) = codex_plugin_install_dir(codex_dir)
    {
        check_plugin_bundle_integrity("Codex", &codex_plugin_dir, problems);
    }
    for warning in codex_config_warnings(codex_dir) {
        println!("  warning: {warning}");
        *problems += 1;
    }
}

fn camel_to_snake(name: &str) -> String {
    let chars: Vec<char> = name.chars().collect();
    let mut out = String::with_capacity(name.len() + 4);
    for (i, &ch) in chars.iter().enumerate() {
        if ch.is_ascii_uppercase() {
            let prev_is_boundary = i > 0
                && chars[i - 1] != '_'
                && (!chars[i - 1].is_ascii_uppercase()
                    || chars.get(i + 1).is_some_and(|n| n.is_ascii_lowercase()));
            if prev_is_boundary {
                out.push('_');
            }
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push(ch);
        }
    }
    out
}

/// Extract Codex `[hooks.state]` path-indexed keys for Artesian hooks declared in `hooks.json`.
///
/// Codex tracks entries in `~/.codex/config.toml` under `[hooks.state]` using
/// `"<hooks_json_path>:<event_snake>:<group_idx>:<hook_idx>"`.
fn codex_hooks_json_artesian_keys(codex_dir: &Path) -> Vec<String> {
    let hooks_json_path = codex_dir.join("hooks.json");
    let Ok(raw) = fs::read_to_string(&hooks_json_path) else {
        return Vec::new();
    };
    let Ok(doc) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return Vec::new();
    };
    let Some(hooks_map) = doc.get("hooks").and_then(serde_json::Value::as_object) else {
        return Vec::new();
    };
    let path_display = hooks_json_path.display();
    let mut keys = Vec::new();
    for (event_name, groups_val) in hooks_map {
        let Some(groups) = groups_val.as_array() else {
            continue;
        };
        let event_snake = camel_to_snake(event_name);
        for (group_idx, group) in groups.iter().enumerate() {
            let Some(hooks) = group.get("hooks").and_then(serde_json::Value::as_array) else {
                continue;
            };
            for (hook_idx, hook) in hooks.iter().enumerate() {
                let is_artesian = hook
                    .get("command")
                    .and_then(serde_json::Value::as_str)
                    .is_some_and(|c| c.to_ascii_lowercase().contains("artesian"));
                if is_artesian {
                    keys.push(format!(
                        "{path_display}:{event_snake}:{group_idx}:{hook_idx}"
                    ));
                }
            }
        }
    }
    keys
}

/// Inspect `~/.codex/config.toml` for missing/disabled Artesian `[hooks.state]` entries
/// and missing/unapproved `[mcp_servers.artesian-memory]` configuration for headless `codex exec`.
pub(crate) fn codex_config_warnings(codex_dir: &Path) -> Vec<String> {
    use crate::MCP_SERVER_NAME;
    let config_path = codex_dir.join("config.toml");
    let Ok(text) = fs::read_to_string(&config_path) else {
        return Vec::new();
    };
    let Ok(doc) = text.parse::<toml::Value>() else {
        return vec![format!(
            "Codex config {} is invalid TOML; cannot verify [hooks.state] or [mcp_servers.artesian-memory]",
            config_path.display()
        )];
    };
    let mut warnings = Vec::new();

    let artesian_hook_keys = codex_hooks_json_artesian_keys(codex_dir);
    let artesian_hook_key_set: std::collections::HashSet<&str> =
        artesian_hook_keys.iter().map(String::as_str).collect();
    let hooks_state = doc
        .get("hooks")
        .and_then(|h| h.get("state"))
        .and_then(toml::Value::as_table);

    let hooks_json_prefix = format!("{}:", codex_dir.join("hooks.json").display());
    let mut saw_named_artesian = false;
    let mut named_artesian_enabled = false;
    if let Some(table) = hooks_state {
        for (key, val) in table {
            if key.starts_with(&hooks_json_prefix) || artesian_hook_key_set.contains(key.as_str()) {
                continue;
            }
            let key_lower = key.to_ascii_lowercase();
            let mentions_artesian = key_lower.contains("artesian")
                || val
                    .get("command")
                    .and_then(toml::Value::as_str)
                    .is_some_and(|c| c.to_ascii_lowercase().contains("artesian"));
            if mentions_artesian {
                saw_named_artesian = true;
                let enabled = val
                    .get("enabled")
                    .and_then(toml::Value::as_bool)
                    .unwrap_or(false);
                if enabled {
                    named_artesian_enabled = true;
                } else {
                    warnings.push(format!(
                        "Codex [hooks.state.{key}] is missing `enabled = true` in {}; run `artesian hooks codex install` and enable it in Codex",
                        config_path.display()
                    ));
                }
            }
        }
    }

    if !named_artesian_enabled {
        if !artesian_hook_keys.is_empty() {
            for key in &artesian_hook_keys {
                let enabled = hooks_state
                    .and_then(|t| t.get(key))
                    .and_then(|v| v.get("enabled"))
                    .and_then(toml::Value::as_bool)
                    .unwrap_or(false);
                if !enabled {
                    warnings.push(format!(
                        "Codex [hooks.state.{key}] is missing `enabled = true` in {}; run `artesian hooks codex install` and enable it in Codex",
                        config_path.display()
                    ));
                }
            }
        } else if !saw_named_artesian
            && warnings.is_empty()
            && codex_dir.join("hooks.json").exists()
        {
            warnings.push(format!(
                "Codex {} has no enabled Artesian entry under [hooks.state]; add `enabled = true` for Artesian hooks so Codex invokes them",
                config_path.display()
            ));
        }
    }

    match doc
        .get("mcp_servers")
        .and_then(|m| m.get(MCP_SERVER_NAME))
        .and_then(toml::Value::as_table)
    {
        None => {
            if !codex_plugin_enabled(codex_dir) {
                warnings.push(format!(
                    "Codex {} is missing [mcp_servers.{MCP_SERVER_NAME}] for headless `codex exec`; run `artesian init --register-mcp`",
                    config_path.display()
                ));
            }
        }
        Some(server) => {
            if server.get("enabled").and_then(toml::Value::as_bool) == Some(false) {
                warnings.push(format!(
                    "Codex [mcp_servers.{MCP_SERVER_NAME}] has `enabled = false` in {}",
                    config_path.display()
                ));
            }
            let approved = server
                .get("approval_mode")
                .and_then(toml::Value::as_str)
                .is_some_and(|m| {
                    m.eq_ignore_ascii_case("approve") || m.eq_ignore_ascii_case("auto")
                })
                || server.get("auto_approve").and_then(toml::Value::as_bool) == Some(true)
                || server.get("trusted").and_then(toml::Value::as_bool) == Some(true);
            if !approved {
                warnings.push(format!(
                    "Codex [mcp_servers.{MCP_SERVER_NAME}] in {} lacks headless approval (`approval_mode = \"approve\"` or `trusted = true`) for `codex exec`",
                    config_path.display()
                ));
            }
        }
    }

    warnings
}

pub(crate) fn detect_native_plugins(home: &Path) -> NativePlugins {
    detect_native_plugins_in(home, &codex_home(home))
}

fn detect_native_plugins_in(home: &Path, codex_dir: &Path) -> NativePlugins {
    let agy_dir = home.join(".gemini/config/plugins/artesian");
    let agy = read_regular_plugin_file(&agy_dir, "plugin.json")
        .ok()
        .map(|text| {
            serde_json::from_str::<Value>(&text)
                .ok()
                .and_then(|v| v.get("version").and_then(Value::as_str).map(str::to_string))
                .unwrap_or_else(|| "installed".to_string())
        });

    let claude_path = home.join(".claude/plugins/installed_plugins.json");
    let claude = fs::read_to_string(&claude_path).ok().and_then(|text| {
        if let Ok(json) = serde_json::from_str::<Value>(&text) {
            let entry = json
                .get("plugins")
                .and_then(|p| p.get("artesian@aquifer-labs"))
                .or_else(|| json.get("artesian@aquifer-labs"));
            if let Some(val) = entry {
                let version = val
                    .as_array()
                    .and_then(|arr| arr.first())
                    .and_then(|item| item.get("version"))
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .unwrap_or_else(|| "installed".to_string());
                return Some(version);
            }
        }
        text.contains("artesian@aquifer-labs")
            .then(|| "installed".to_string())
    });

    let codex = codex_plugin_enabled(codex_dir).then(|| {
        let cache = codex_dir.join("plugins/cache/aquifer-labs/artesian");
        fs::read_dir(&cache)
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|entry| {
                if !entry.path().is_dir() {
                    return None;
                }
                let name = entry.file_name().into_string().ok()?;
                let ver = parse_semver_triple(&name)?;
                Some((ver, name))
            })
            .max_by_key(|(ver, _)| *ver)
            .map(|(_, name)| name)
            .unwrap_or_else(|| "installed".to_string())
    });

    NativePlugins { agy, claude, codex }
}

fn empty_registrations_finding(
    native: &NativePlugins,
) -> (Level, &'static str, Option<&'static str>) {
    if native.any_installed() {
        (
            Level::Ok,
            "registrations: managed by native plugin(s) (no manual MCP entries needed)",
            None,
        )
    } else {
        (
            Level::Warn,
            "registrations: no artesian MCP registrations found locally",
            Some(
                "run `artesian init --register-mcp`; on a headless server, verify remote clients with tools/list over SSH stdio",
            ),
        )
    }
}

fn check_native_plugins_and_duplicates(
    registrations: &[McpRegistrationEntry],
    native: &NativePlugins,
    problems: &mut usize,
) {
    if let Some(config) = canonical_config_path() {
        report(
            Level::Ok,
            &format!("config: {}", config.display()),
            None,
            problems,
        );
    }
    let current = env!("CARGO_PKG_VERSION");

    let entries = [
        ("Antigravity", native.agy.as_deref()),
        ("Claude Code", native.claude.as_deref()),
        ("Codex", native.codex.as_deref()),
    ];
    let mut installed = Vec::new();
    for (name, version) in entries {
        if let Some(ver) = version {
            if ver == "installed" {
                installed.push(name.to_string());
            } else {
                installed.push(format!("{name} ({ver})"));
            }
        }
    }
    if !installed.is_empty() {
        report(
            Level::Ok,
            &format!(
                "plugins: native artesian plugin installed for {}",
                installed.join(", ")
            ),
            None,
            problems,
        );
    }
    for (name, version) in entries {
        if let Some(ver) = version
            && ver != "installed"
            && ver != current
        {
            report(
                Level::Warn,
                &format!("plugins ({name}): installed plugin is {ver}, this CLI is {current}"),
                Some("run `artesian update` to sync native plugins"),
                problems,
            );
        }
    }
    for reg in registrations {
        let duplicate_fix = if native.claude.is_some()
            && reg.source_label.starts_with("Claude Code (user")
        {
            Some("remove manual artesian-memory from ~/.claude.json so only the native plugin runs")
        } else if native.codex.is_some() && reg.source_label == "Codex" {
            Some("remove [mcp_servers.artesian-memory] in ~/.codex/config.toml to keep plugin only")
        } else if native.agy.is_some() && reg.source_label == ANTIGRAVITY_LABEL {
            Some("remove manual artesian-memory from ~/.gemini/config/mcp_config.json to avoid dup")
        } else {
            None
        };
        if let Some(fix) = duplicate_fix {
            report(
                Level::Warn,
                &format!(
                    "duplicate ({}): manual '{}' overlaps the installed native artesian plugin",
                    reg.source_label, reg.server_name
                ),
                Some(fix),
                problems,
            );
        }
    }
}

/// Run all `--mcp` checks and print an ok/warn/fail report. Returns an error (after printing
/// everything) when any fail-level finding was seen, so scripts can gate on the exit code.
pub(crate) async fn run(cwd: &Path, explicit_config: Option<&Path>) -> Result<()> {
    println!("artesian doctor --mcp (v{})", env!("CARGO_PKG_VERSION"));
    let mut problems = 0usize;

    println!("[registrations]");
    let native = home_dir()
        .ok()
        .map(|home| detect_native_plugins(&home))
        .unwrap_or_default();
    let registrations = collect_registrations();
    if registrations.is_empty() {
        let (level, line, fix) = empty_registrations_finding(&native);
        report(level, line, fix, &mut problems);
    } else {
        report(
            Level::Ok,
            &format!(
                "registrations: found {} artesian MCP registration(s)",
                registrations.len()
            ),
            None,
            &mut problems,
        );
        for reg in &registrations {
            println!(
                "           - {}: {} -> {} {}",
                reg.source_label,
                reg.server_name,
                reg.entry.command,
                reg.entry.args.join(" ")
            );
        }
    }

    println!("[binary]");
    for reg in &registrations {
        check_path_health(reg, &mut problems);
    }

    check_running_processes(&mut problems);

    let current_version = env!("CARGO_PKG_VERSION");
    let mut seen_targets: BTreeSet<String> = BTreeSet::new();
    for reg in &registrations {
        // Probe the binary a registration ultimately runs, not the wrapper script: wrappers
        // hardcode their args (no `"$@"`), so `--version` against the wrapper starts a real
        // server that then fails the probe.
        let target = final_target(&reg.entry.command);
        if seen_targets.insert(target.clone()) {
            check_version_drift(&target, current_version, &mut problems);
        }
    }

    let mut seen_commands: BTreeSet<HandshakeDedupKey> = BTreeSet::new();
    for reg in &registrations {
        let key = (
            reg.entry.command.clone(),
            reg.entry.args.clone(),
            reg.entry.env.clone().into_iter().collect(),
        );
        if seen_commands.insert(key) {
            check_handshake(&reg.entry, &mut problems).await;
        }
    }

    check_native_plugins_and_duplicates(&registrations, &native, &mut problems);
    if let Ok(home) = home_dir() {
        check_installed_plugin_bundles(&home, &codex_home(&home), &mut problems);
    }
    let registered_config = registered_absolute_config_path(&registrations);
    check_backend_config_readiness(
        cwd,
        explicit_config,
        registered_config.as_deref(),
        &mut problems,
    )
    .await;
    check_stale_resume(cwd, &mut problems);
    let rollup = crate::load_telemetry_v2_rollup();
    if let Some(count) = rollup.by_skip_reason.get("fallback_empty_backend")
        && *count > 0
    {
        println!(
            "  [warn] telemetry: fallback_empty_backend={count} — hooks fell back to an empty local backend; verify ARTESIAN_CONFIG"
        );
        problems += 1;
    }

    println!();
    if problems == 0 {
        println!("\u{2713} all --mcp checks passed");
        Ok(())
    } else {
        anyhow::bail!("{problems} problem(s) found — see the fixes above")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write as _;

    #[test]
    fn cellar_path_is_detected() {
        assert!(is_cellar_pinned(
            "/opt/homebrew/Cellar/artesian/0.5.2/bin/artesian-mcp"
        ));
        assert!(!is_cellar_pinned(
            "/opt/homebrew/opt/artesian/bin/artesian-mcp"
        ));
        assert!(!is_cellar_pinned("artesian-mcp"));
    }

    #[test]
    fn resolve_registration_command_keeps_default_when_not_cellar_pinned() {
        // current_exe() in the test harness is never a Cellar path, so this should be a no-op.
        assert_eq!(resolve_registration_command("artesian-mcp"), "artesian-mcp");
    }

    #[test]
    fn script_exec_target_extracts_final_exec_binary() {
        let dir = tempdir();
        let path = dir.join("run-artesian-mcp.sh");
        fs::write(
            &path,
            "#!/bin/sh\nif [ -z \"$QDRANT_API_KEY\" ]; then\n  true\nfi\nexec artesian-mcp \"$@\"\n",
        )
        .unwrap();
        assert_eq!(script_exec_target(&path), Some("artesian-mcp".to_string()));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn script_exec_target_none_for_non_script() {
        let dir = tempdir();
        let path = dir.join("not-a-script");
        fs::write(&path, "just some text\n").unwrap();
        assert_eq!(script_exec_target(&path), None);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn zed_inventory_read_supports_current_and_legacy_stdio_entries() {
        let directory = artesian_test_support::TempDir::new("zed-inventory");
        let path = directory.join("settings.json");
        fs::write(
            &path,
            r#"{
                // Zed allows comments and trailing commas.
                "context_servers": {
                    "artesian-memory": { "command": "artesian-mcp", "args": ["--config", "artesian.toml"], "env": {"FIXTURE": "yes"} },
                    "legacy": { "command": { "path": "legacy-mcp", "args": ["--keep"] } },
                    "remote": { "url": "http://127.0.0.1:12345/mcp" },
                },
            }"#,
        )
        .unwrap();
        let entries = read_zed_json(&path);
        let current = &entries["artesian-memory"];
        assert_eq!(current.command, "artesian-mcp");
        assert_eq!(current.args, ["--config", "artesian.toml"]);
        assert_eq!(current.env["FIXTURE"], "yes");
        assert_eq!(entries["legacy"].command, "legacy-mcp");
        assert_eq!(entries["legacy"].args, ["--keep"]);
        assert!(!entries.contains_key("remote"));
    }

    #[test]
    fn plan_registration_writes_when_nothing_registered_yet() {
        assert_eq!(
            plan_registration(None, "artesian-mcp"),
            RegistrationAction::Write {
                replaced_stale: false
            }
        );
    }

    #[test]
    fn plan_registration_writes_when_identical() {
        assert_eq!(
            plan_registration(Some("artesian-mcp"), "artesian-mcp"),
            RegistrationAction::Write {
                replaced_stale: false
            }
        );
    }

    #[test]
    fn plan_registration_replaces_missing_binary() {
        let action = plan_registration(
            Some("/definitely/does/not/exist/artesian-mcp"),
            "artesian-mcp",
        );
        assert_eq!(
            action,
            RegistrationAction::Write {
                replaced_stale: true
            }
        );
    }

    #[test]
    fn plan_registration_skips_when_existing_binary_still_works() {
        let dir = tempdir();
        let existing = dir.join("artesian-mcp-old");
        fs::write(&existing, "#!/bin/sh\nexit 0\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&existing, fs::Permissions::from_mode(0o755)).unwrap();
        }
        let action = plan_registration(Some(existing.to_str().unwrap()), "artesian-mcp");
        assert_eq!(
            action,
            RegistrationAction::Skip {
                existing_command: existing.to_str().unwrap().to_string()
            }
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn version_token_takes_last_whitespace_separated_word() {
        assert_eq!(version_token("artesian-mcp 0.5.9"), "0.5.9");
        assert_eq!(version_token("0.5.9"), "0.5.9");
    }

    #[test]
    fn encode_claude_project_dir_replaces_slash_and_dot() {
        assert_eq!(
            encode_claude_project_dir(Path::new("/Users/alice/Documents/git/artesian")),
            "-Users-alice-Documents-git-artesian"
        );
        assert_eq!(
            encode_claude_project_dir(Path::new("/Users/alice/proj.name")),
            "-Users-alice-proj-name"
        );
    }

    #[test]
    fn parse_mcp_tool_name_splits_on_first_double_underscore() {
        assert_eq!(
            parse_mcp_tool_name("mcp__artesian-memory__memory_find"),
            Some(("artesian-memory", "memory_find"))
        );
        assert_eq!(
            parse_mcp_tool_name("mcp__claude_ai_Gmail__apply_sensitive_message_label"),
            Some(("claude_ai_Gmail", "apply_sensitive_message_label"))
        );
        assert_eq!(parse_mcp_tool_name("EnterWorktree"), None);
    }

    fn tempdir() -> PathBuf {
        // pid + timestamp alone can collide when parallel tests hit the same clock tick —
        // a per-process counter makes every call unique.
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "artesian-mcp-doctor-test-{}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn jsonl_line(json: Value) -> String {
        serde_json::to_string(&json).unwrap()
    }

    /// removal -> no re-add -> instructions re-added later = flagged.
    #[test]
    fn analyze_session_flags_removal_never_readded_with_instructions_back() {
        let dir = tempdir();
        let path = dir.join("session.jsonl");
        let mut file = fs::File::create(&path).unwrap();
        writeln!(
            file,
            "{}",
            jsonl_line(json!({
                "sessionId": "sess-1",
                "timestamp": "2026-06-17T22:00:00.000Z",
                "attachment": {
                    "type": "deferred_tools_delta",
                    "addedNames": ["mcp__artesian-memory__memory_find"],
                    "removedNames": [],
                    "readdedNames": []
                }
            }))
        )
        .unwrap();
        writeln!(
            file,
            "{}",
            jsonl_line(json!({
                "sessionId": "sess-1",
                "timestamp": "2026-06-17T22:01:00.000Z",
                "attachment": {
                    "type": "deferred_tools_delta",
                    "addedNames": [],
                    "removedNames": ["mcp__artesian-memory__memory_find"],
                    "readdedNames": []
                }
            }))
        )
        .unwrap();
        writeln!(
            file,
            "{}",
            jsonl_line(json!({
                "sessionId": "sess-1",
                "timestamp": "2026-06-17T22:03:45.518Z",
                "attachment": {
                    "type": "mcp_instructions_delta",
                    "addedNames": ["artesian-memory"],
                    "removedNames": []
                }
            }))
        )
        .unwrap();
        drop(file);

        let findings = analyze_session_file(&path).unwrap();
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].server_name, "artesian-memory");
        assert_eq!(findings[0].session_id.as_deref(), Some("sess-1"));
        assert_eq!(
            findings[0].removed_at.as_deref(),
            Some("2026-06-17T22:01:00.000Z")
        );
        let _ = fs::remove_dir_all(&dir);
    }

    /// removal -> re-add = clean (no finding), even if instructions come back too.
    #[test]
    fn analyze_session_is_clean_when_tools_are_readded() {
        let dir = tempdir();
        let path = dir.join("session.jsonl");
        let mut file = fs::File::create(&path).unwrap();
        writeln!(
            file,
            "{}",
            jsonl_line(json!({
                "sessionId": "sess-2",
                "timestamp": "2026-06-17T22:01:00.000Z",
                "attachment": {
                    "type": "deferred_tools_delta",
                    "addedNames": [],
                    "removedNames": ["mcp__artesian-memory__memory_find"],
                    "readdedNames": []
                }
            }))
        )
        .unwrap();
        writeln!(
            file,
            "{}",
            jsonl_line(json!({
                "sessionId": "sess-2",
                "timestamp": "2026-06-17T22:02:00.000Z",
                "attachment": {
                    "type": "deferred_tools_delta",
                    "addedNames": [],
                    "removedNames": [],
                    "readdedNames": ["mcp__artesian-memory__memory_find"]
                }
            }))
        )
        .unwrap();
        writeln!(
            file,
            "{}",
            jsonl_line(json!({
                "sessionId": "sess-2",
                "timestamp": "2026-06-17T22:03:45.518Z",
                "attachment": {
                    "type": "mcp_instructions_delta",
                    "addedNames": ["artesian-memory"],
                    "removedNames": []
                }
            }))
        )
        .unwrap();
        drop(file);

        let findings = analyze_session_file(&path).unwrap();
        assert!(findings.is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn probe_handshake_reports_tools_from_fake_server() {
        let dir = tempdir();
        let script = dir.join("fake-mcp.sh");
        fs::write(
            &script,
            "#!/bin/sh\n\
             read -r _init\n\
             printf '{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"capabilities\":{}}}\\n'\n\
             read -r _initialized\n\
             read -r _list\n\
             printf '{\"jsonrpc\":\"2.0\",\"id\":2,\"result\":{\"tools\":[{\"name\":\"memory_find\"},{\"name\":\"memory_store\"}]}}\\n'\n\
             sleep 2\n",
        )
        .unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();
        }

        let result = probe_handshake_with_timeout(
            script.to_str().unwrap(),
            &[],
            &BTreeMap::new(),
            Duration::from_secs(5),
        )
        .await
        .expect("handshake should succeed against the fake server");
        assert_eq!(result.tools_count, 2);
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn probe_handshake_times_out_against_a_silent_process() {
        let dir = tempdir();
        let script = dir.join("silent.sh");
        fs::write(&script, "#!/bin/sh\nsleep 5\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();
        }

        let result = probe_handshake_with_timeout(
            script.to_str().unwrap(),
            &[],
            &BTreeMap::new(),
            Duration::from_millis(200),
        )
        .await;
        assert_eq!(result, Err("handshake timed out".to_string()));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_claude_style_json_parses_mcp_servers() {
        let dir = tempdir();
        let path = dir.join(".mcp.json");
        fs::write(
            &path,
            r#"{"mcpServers":{"artesian-memory":{"command":"artesian-mcp","args":["--config","artesian.toml"],"env":{"FOO":"bar"}}}}"#,
        )
        .unwrap();
        let entries = read_claude_style_json(&path);
        let entry = entries.get("artesian-memory").expect("entry present");
        assert_eq!(entry.command, "artesian-mcp");
        assert_eq!(entry.args, vec!["--config", "artesian.toml"]);
        assert_eq!(entry.env.get("FOO"), Some(&"bar".to_string()));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_claude_style_json_filters_url_only_servers() {
        let dir = artesian_test_support::TempDir::new("remote-mcp-config");
        let path = dir.path().join("mcp_config.json");
        fs::write(
            &path,
            r#"{"mcpServers":{
                "claude-remote":{"url":"https://example.test/mcp"},
                "antigravity-remote":{"serverUrl":"https://example.test/mcp"},
                "local":{"command":"artesian-mcp"},
                "command-with-url":{"command":"artesian-mcp","url":"https://example.test/mcp"},
                "broken-local":{}
            }}"#,
        )
        .unwrap();
        let entries = read_claude_style_json(&path);
        assert_eq!(
            entries.keys().collect::<Vec<_>>(),
            ["broken-local", "command-with-url", "local"]
        );
        assert_eq!(entries["local"].command, "artesian-mcp");
        assert_eq!(entries["command-with-url"].command, "artesian-mcp");
    }

    #[test]
    fn codex_config_warnings_flag_missing_hook_state_and_mcp_approval() {
        let dir = std::env::temp_dir().join(format!(
            "artesian-codex-warn-{}-{}",
            std::process::id(),
            chrono::Utc::now().timestamp_nanos_opt().unwrap_or_default()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("hooks.json"), "{}").unwrap();
        fs::write(
            dir.join("config.toml"),
            r#"
[mcp_servers.artesian-memory]
command = "artesian-mcp"
"#,
        )
        .unwrap();
        let warnings = codex_config_warnings(&dir);
        assert!(
            warnings.iter().any(|w| w.contains("[hooks.state]")),
            "expected hooks.state warning, got {warnings:?}"
        );
        assert!(
            warnings.iter().any(|w| w.contains("headless approval")),
            "expected headless approval warning, got {warnings:?}"
        );

        // Clean passing config produces zero warnings.
        fs::write(
            dir.join("config.toml"),
            r#"
[hooks.state.artesian]
enabled = true

[mcp_servers.artesian-memory]
command = "artesian-mcp"
approval_mode = "approve"
"#,
        )
        .unwrap();
        assert!(codex_config_warnings(&dir).is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn codex_config_warnings_warns_when_artesian_hook_state_missing_alongside_orca() {
        let dir = tempdir();
        let hooks_path = dir.join("hooks.json");
        fs::write(
            &hooks_path,
            r#"{
  "hooks": {
    "SessionStart": [
      { "hooks": [{ "type": "command", "command": "/bin/sh ~/.orca/agent-hooks/codex-hook.sh" }] },
      { "matcher": "startup|compact|clear", "hooks": [{ "type": "command", "command": "/opt/homebrew/bin/artesian hooks codex session-start" }] }
    ]
  }
}"#,
        )
        .unwrap();
        let orca_key = format!("{}:session_start:0:0", hooks_path.display());
        let artesian_key = format!("{}:session_start:1:0", hooks_path.display());
        fs::write(
            dir.join("config.toml"),
            format!(
                r#"
[hooks.state."{orca_key}"]
enabled = true

[mcp_servers.artesian-memory]
command = "artesian-mcp"
approval_mode = "approve"
"#
            ),
        )
        .unwrap();
        let warnings = codex_config_warnings(&dir);
        assert!(
            warnings
                .iter()
                .any(|w| w.contains(&format!("[hooks.state.{artesian_key}]"))),
            "expected warning naming {artesian_key}, got {warnings:?}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn codex_config_warnings_accepts_enabled_path_indexed_artesian_hook() {
        let dir = tempdir();
        let hooks_path = dir.join("hooks.json");
        fs::write(
            &hooks_path,
            r#"{
  "hooks": {
    "SessionStart": [
      { "hooks": [{ "type": "command", "command": "/bin/sh ~/.orca/agent-hooks/codex-hook.sh" }] },
      { "matcher": "startup|compact|clear", "hooks": [{ "type": "command", "command": "/opt/homebrew/bin/artesian hooks codex session-start" }] }
    ]
  }
}"#,
        )
        .unwrap();
        let artesian_key = format!("{}:session_start:1:0", hooks_path.display());
        fs::write(
            dir.join("config.toml"),
            format!(
                r#"
[hooks.state."{artesian_key}"]
enabled = true

[mcp_servers.artesian-memory]
command = "artesian-mcp"
approval_mode = "approve"
"#
            ),
        )
        .unwrap();
        let warnings = codex_config_warnings(&dir);
        assert!(warnings.is_empty(), "expected 0 warnings, got {warnings:?}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn codex_config_warnings_warns_when_path_indexed_artesian_hook_disabled() {
        let dir = tempdir();
        let hooks_path = dir.join("hooks.json");
        fs::write(
            &hooks_path,
            r#"{
  "hooks": {
    "SessionStart": [
      { "hooks": [{ "type": "command", "command": "/bin/sh ~/.orca/agent-hooks/codex-hook.sh" }] },
      { "matcher": "startup|compact|clear", "hooks": [{ "type": "command", "command": "/opt/homebrew/bin/artesian hooks codex session-start" }] }
    ]
  }
}"#,
        )
        .unwrap();
        let artesian_key = format!("{}:session_start:1:0", hooks_path.display());
        fs::write(
            dir.join("config.toml"),
            format!(
                r#"
[hooks.state."{artesian_key}"]
enabled = false

[mcp_servers.artesian-memory]
command = "artesian-mcp"
approval_mode = "approve"
"#
            ),
        )
        .unwrap();
        let warnings = codex_config_warnings(&dir);
        assert!(
            warnings
                .iter()
                .any(|w| w.contains(&format!("[hooks.state.{artesian_key}]"))),
            "expected warning naming {artesian_key}, got {warnings:?}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_codex_toml_parses_mcp_servers_table() {
        let dir = tempdir();
        let path = dir.join("config.toml");
        fs::write(
            &path,
            "[mcp_servers.artesian-memory]\ncommand = \"artesian-mcp\"\nargs = [\"--config\", \"artesian.toml\"]\n\n[mcp_servers.artesian-memory.env]\nARTESIAN_MCP_TOOL_HINT = \"hint\"\n",
        )
        .unwrap();
        let entries = read_codex_toml(&path);
        let entry = entries.get("artesian-memory").expect("entry present");
        assert_eq!(entry.command, "artesian-mcp");
        assert_eq!(entry.args, vec!["--config", "artesian.toml"]);
        assert_eq!(
            entry.env.get("ARTESIAN_MCP_TOOL_HINT"),
            Some(&"hint".to_string())
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn claude_desktop_config_path_and_json_reader_work() {
        let dir = std::env::temp_dir().join(format!(
            "artesian-claude-desktop-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("claude_desktop_config.json");
        fs::write(
            &path,
            r#"{"mcpServers":{"artesian-memory":{"command":"/opt/homebrew/opt/artesian/bin/artesian-mcp","args":["--config","/tmp/artesian.toml"]}}}"#,
        )
        .unwrap();
        let source = RegistrationSource {
            label: "Claude Desktop",
            path: path.clone(),
            kind: RegistrationKind::ClaudeDesktop,
        };
        let entries = read_entries(&source);
        let entry = entries.get("artesian-memory").expect("entry present");
        assert_eq!(entry.command, "/opt/homebrew/opt/artesian/bin/artesian-mcp");
        assert_eq!(entry.args, vec!["--config", "/tmp/artesian.toml"]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_codex_toml_skips_disabled_entries() {
        let dir = tempdir();
        let path = dir.join("config.toml");
        fs::write(
            &path,
            "[mcp_servers.artesian-memory]\ncommand = \"artesian-mcp\"\n\n[mcp_servers.openbot_artesian-memory]\ncommand = \"openbot-mcp\"\nenabled = false\n",
        )
        .unwrap();
        let entries = read_codex_toml(&path);
        assert!(entries.contains_key("artesian-memory"));
        assert!(!entries.contains_key("openbot_artesian-memory"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn is_script_interpreter_recognizes_common_interpreters() {
        for path in [
            "/usr/bin/python3",
            "/opt/homebrew/bin/python3.14",
            "/usr/local/bin/node",
            "/bin/sh",
            "/usr/bin/env",
        ] {
            assert!(is_script_interpreter(Path::new(path)), "{path}");
        }
        for path in [
            "/opt/homebrew/bin/artesian-mcp",
            "/Users/example/bin/run-artesian-mcp.sh",
        ] {
            assert!(!is_script_interpreter(Path::new(path)), "{path}");
        }
    }

    #[test]
    fn detect_native_plugins_reads_versions_and_respects_disabled_codex() {
        let dir = tempdir();
        let agy_dir = dir.join(".gemini/config/plugins/artesian");
        fs::create_dir_all(&agy_dir).unwrap();
        fs::write(agy_dir.join("plugin.json"), r#"{"version":"0.6.1"}"#).unwrap();

        let claude_dir = dir.join(".claude/plugins");
        fs::create_dir_all(&claude_dir).unwrap();
        fs::write(
            claude_dir.join("installed_plugins.json"),
            r#"{"plugins":{"artesian@aquifer-labs":[{"version":"0.6.1"}]}}"#,
        )
        .unwrap();

        let codex_dir = dir.join(".codex");
        fs::create_dir_all(codex_dir.join("plugins/cache/aquifer-labs/artesian/0.6.0")).unwrap();
        fs::create_dir_all(codex_dir.join("plugins/cache/aquifer-labs/artesian/0.6.1")).unwrap();
        fs::write(
            codex_dir.join("config.toml"),
            "[plugins.\"artesian@aquifer-labs\"]\nenabled = true\n",
        )
        .unwrap();

        let detected = detect_native_plugins_in(&dir, &codex_dir);
        assert_eq!(detected.agy.as_deref(), Some("0.6.1"));
        assert_eq!(detected.claude.as_deref(), Some("0.6.1"));
        assert_eq!(detected.codex.as_deref(), Some("0.6.1"));

        let disabled_dir = tempdir();
        let disabled_codex = disabled_dir.join(".codex");
        fs::create_dir_all(disabled_codex.join("plugins/cache/aquifer-labs/artesian/0.6.1"))
            .unwrap();
        fs::write(
            disabled_codex.join("config.toml"),
            "[plugins.\"artesian@aquifer-labs\"]\nenabled = false\n",
        )
        .unwrap();
        assert_eq!(
            detect_native_plugins_in(&disabled_dir, &disabled_codex).codex,
            None
        );

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&disabled_dir);
    }

    #[test]
    fn empty_registrations_finding_ok_when_native_plugins_installed() {
        let (level, msg, fix) = empty_registrations_finding(&NativePlugins::default());
        assert_eq!(level, Level::Warn);
        assert!(msg.contains("no artesian MCP registrations found"));
        let fix = fix.expect("expected fix hint");
        assert!(fix.contains("run `artesian init --register-mcp`"), "{fix}");
        assert!(fix.contains("tools/list over SSH stdio"), "{fix}");

        let (level, msg, fix) = empty_registrations_finding(&NativePlugins {
            codex: Some("0.6.2".to_string()),
            ..Default::default()
        });
        assert_eq!(level, Level::Ok);
        assert!(msg.contains("managed by native plugin(s)"));
        assert_eq!(fix, None);
    }

    #[test]
    fn validate_plugin_bundle_checks_rules_skills_hooks_and_version_parity() {
        let dir = tempdir();
        let plugin = dir.join("artesian");
        fs::create_dir_all(plugin.join("rules")).unwrap();
        fs::create_dir_all(plugin.join("skills/artesian-setup")).unwrap();
        fs::create_dir_all(plugin.join("bin")).unwrap();
        fs::create_dir_all(plugin.join(".claude-plugin")).unwrap();

        fs::write(
            plugin.join("plugin.json"),
            r#"{"name":"artesian","version":"0.7.0"}"#,
        )
        .unwrap();
        fs::write(
            plugin.join(".claude-plugin/plugin.json"),
            r#"{"name":"artesian","version":"0.7.0"}"#,
        )
        .unwrap();
        fs::write(plugin.join("rules/artesian-memory.md"), "# Rules\n").unwrap();
        fs::write(plugin.join("skills/artesian-setup/SKILL.md"), "# Setup\n").unwrap();
        fs::write(
            plugin.join("hooks.json"),
            r#"{"artesian-memory":{"SessionStart":[{"type":"command","command":"./bin/artesian hooks antigravity session-start"}]}}"#,
        )
        .unwrap();
        fs::write(plugin.join("bin/artesian-mcp"), "VERSION = \"0.7.0\"\n").unwrap();

        assert!(validate_plugin_bundle(&plugin).is_empty());

        // Break hooks schema, version parity, and leave an empty markdown rule/skill.
        fs::write(
            plugin.join("hooks.json"),
            r#"{"hooks":{"SessionStart":[{"hooks":[{"type":"command","command":"./bin/artesian hooks antigravity session-start"}]}]}}"#,
        )
        .unwrap();
        fs::write(plugin.join("bin/artesian-mcp"), "VERSION = \"0.6.0\"\n").unwrap();
        fs::write(plugin.join("rules/artesian-memory.md"), "   \n").unwrap();
        fs::write(plugin.join("skills/artesian-setup/SKILL.md"), "").unwrap();

        let issues = validate_plugin_bundle(&plugin);
        assert!(issues.iter().any(|i| i.contains("rules/")), "{issues:?}");
        assert!(issues.iter().any(|i| i.contains("skills/")), "{issues:?}");
        assert!(
            issues.iter().any(|i| i.contains("top-level named hooks")),
            "{issues:?}"
        );
        assert!(
            issues
                .iter()
                .any(|i| i.contains("does not match plugin.json")),
            "{issues:?}"
        );

        // Missing required rule and setup skill must also be caught.
        fs::remove_file(plugin.join("rules/artesian-memory.md")).unwrap();
        fs::remove_file(plugin.join("skills/artesian-setup/SKILL.md")).unwrap();
        let missing = validate_plugin_bundle(&plugin);
        assert!(
            missing
                .iter()
                .any(|i| i.contains("missing plugin markdown file: rules/artesian-memory.md")),
            "{missing:?}"
        );
        assert!(
            missing
                .iter()
                .any(|i| i.contains("missing plugin markdown file: skills/artesian-setup/SKILL.md")),
            "{missing:?}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn validate_plugin_bundle_requires_run_launcher_when_referenced() {
        let dir = tempdir();
        let plugin = dir.join("artesian");
        fs::create_dir_all(plugin.join("rules")).unwrap();
        fs::create_dir_all(plugin.join("skills/artesian-setup")).unwrap();
        fs::create_dir_all(plugin.join("bin")).unwrap();
        fs::write(
            plugin.join("plugin.json"),
            r#"{"name":"artesian","version":"0.9.1"}"#,
        )
        .unwrap();
        fs::write(plugin.join("rules/artesian-memory.md"), "# Rules\n").unwrap();
        fs::write(plugin.join("skills/artesian-setup/SKILL.md"), "# Setup\n").unwrap();
        fs::write(
            plugin.join("hooks.json"),
            r#"{"artesian-memory":{"SessionStart":[{"type":"command","command":"node bin/run-launcher.mjs artesian hooks antigravity session-start"}]}}"#,
        )
        .unwrap();
        fs::write(
            plugin.join("mcp_config.json"),
            r#"{"mcpServers":{"artesian-memory":{"command":"node","args":["${PLUGIN_ROOT}/bin/run-launcher.mjs","artesian-mcp"]}}}"#,
        )
        .unwrap();
        fs::write(plugin.join("bin/artesian-mcp"), "VERSION = \"0.9.1\"\n").unwrap();

        let missing = validate_plugin_bundle(&plugin);
        assert!(
            missing.iter().any(|i| i.contains("bin/run-launcher.mjs")),
            "expected missing run-launcher.mjs issue, got {missing:?}"
        );

        fs::write(plugin.join("bin/run-launcher.mjs"), "// launcher\n").unwrap();
        let present = validate_plugin_bundle(&plugin);
        assert!(present.is_empty(), "expected 0 issues, got {present:?}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn validate_plugin_bundle_flags_symlinked_rules_and_skills() {
        use std::os::unix::fs::symlink;
        let dir = tempdir();
        let plugin = dir.join("artesian");
        let outside = dir.join("outside");
        fs::create_dir_all(&outside).unwrap();
        fs::create_dir_all(plugin.join("rules")).unwrap();
        fs::create_dir_all(plugin.join("skills/artesian-setup")).unwrap();
        fs::create_dir_all(plugin.join("bin")).unwrap();
        fs::write(
            plugin.join("plugin.json"),
            r#"{"name":"artesian","version":"0.8.5"}"#,
        )
        .unwrap();
        fs::write(
            plugin.join("hooks.json"),
            r#"{"artesian-memory":{"SessionStart":[{"type":"command","command":"./bin/artesian hooks antigravity session-start"}]}}"#,
        )
        .unwrap();
        fs::write(plugin.join("bin/artesian-mcp"), "VERSION = \"0.8.5\"\n").unwrap();
        let secret = outside.join("secret.md");
        fs::write(&secret, "# secret\n").unwrap();
        symlink(&secret, plugin.join("rules/artesian-memory.md")).unwrap();
        symlink(&outside, plugin.join("skills/linked-dir")).unwrap();
        fs::write(plugin.join("skills/artesian-setup/SKILL.md"), "# Setup\n").unwrap();

        let issues = validate_plugin_bundle(&plugin);
        assert!(
            issues
                .iter()
                .any(|i| i.contains("symlinked plugin markdown file: rules/artesian-memory.md")),
            "{issues:?}"
        );
        assert!(
            issues
                .iter()
                .any(|i| i.contains("symlinked plugin markdown path: skills/linked-dir")),
            "{issues:?}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn backend_config_readiness_validates_typed_config_and_probes_backend() {
        let dir = tempdir();
        let root_cfg = dir.join("artesian.toml");
        let nested_cfg = dir.join(".artesian/artesian.toml");
        let sub = dir.join("nested/sub");
        fs::create_dir_all(dir.join(".artesian")).unwrap();
        fs::create_dir_all(&sub).unwrap();
        fs::write(&root_cfg, "").unwrap();
        fs::write(&nested_cfg, "").unwrap();

        // Ancestor resolution finds artesian.toml before .artesian/artesian.toml, and ARTESIAN_CONFIG wins.
        assert_eq!(
            resolve_doctor_config_path_with(&sub, None, None, None),
            Some(root_cfg.clone())
        );
        let explicit = dir.join("explicit.toml");
        assert_eq!(
            resolve_doctor_config_path_with(&sub, Some(&explicit), None, None),
            Some(explicit.clone())
        );

        // Syntactically valid TOML with invalid memory backend must fail typed validation.
        fs::write(
            &root_cfg,
            "mode = \"memory\"\nagents = []\n[memory]\nbackend = \"nonexistent\"\nroot = \".artesian\"\n",
        )
        .unwrap();
        assert!(
            artesian_core::ArtesianConfig::from_toml_validated(
                &fs::read_to_string(&root_cfg).unwrap()
            )
            .is_err()
        );

        // Valid files backend passes read-only probe when root exists and fails when missing.
        let ok_files = artesian_core::ArtesianConfig::from_toml_validated(
            "mode = \"memory\"\nagents = []\n[memory]\nbackend = \"files\"\nroot = \".artesian\"\n",
        )
        .unwrap();
        assert!(
            probe_backend_read_only(&root_cfg, &ok_files.memory)
                .await
                .is_ok()
        );

        let missing_files = artesian_core::ArtesianConfig::from_toml_validated(
            "mode = \"memory\"\nagents = []\n[memory]\nbackend = \"files\"\nroot = \"does-not-exist\"\n",
        )
        .unwrap();
        assert!(
            probe_backend_read_only(&root_cfg, &missing_files.memory)
                .await
                .is_err()
        );

        // Unreachable Qdrant server must fail read-only probe.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let unreachable_qdrant = artesian_core::ArtesianConfig::from_toml_validated(&format!(
            "mode = \"memory\"\nagents = []\n[memory]\nbackend = \"qdrant\"\nroot = \".artesian\"\nqdrant_url = \"http://127.0.0.1:{port}\"\n"
        ))
        .unwrap();
        assert!(
            probe_backend_read_only(&root_cfg, &unreachable_qdrant.memory)
                .await
                .is_err()
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn derive_qdrant_rest_probe_url_validates_and_preserves_base_path() {
        // Pure unit test isolated from ambient QDRANT_URL / QDRANT_REST_URL env vars.
        let invalid_url = artesian_core::ArtesianConfig::from_toml_validated(
            "mode = \"memory\"\nagents = []\n[memory]\nbackend = \"qdrant\"\nroot = \".artesian\"\nqdrant_url = \"not-a-url\"\n",
        )
        .unwrap();
        let err = derive_qdrant_rest_probe_url_with(&invalid_url.memory, None, None).unwrap_err();
        assert!(err.contains("invalid qdrant URL"), "{err}");
        assert!(err.contains("<invalid-url>"), "{err}");
        assert!(!err.contains("not-a-url"), "{err}");

        let slashes_url = artesian_core::ArtesianConfig::from_toml_validated(
            "mode = \"memory\"\nagents = []\n[memory]\nbackend = \"qdrant\"\nroot = \".artesian\"\nqdrant_url = \"///\"\n",
        )
        .unwrap();
        let err = derive_qdrant_rest_probe_url_with(&slashes_url.memory, None, None).unwrap_err();
        assert!(err.contains("invalid qdrant URL"), "{err}");

        // Invalid qdrant_url must be rejected even when qdrant_rest_url override is valid.
        let bad_grpc_good_rest = artesian_core::ArtesianConfig::from_toml_validated(
            "mode = \"memory\"\nagents = []\n[memory]\nbackend = \"qdrant\"\nroot = \".artesian\"\nqdrant_url = \"http://user:secret@bad host\"\nqdrant_rest_url = \"http://127.0.0.1:6333\"\n",
        )
        .unwrap();
        let err =
            derive_qdrant_rest_probe_url_with(&bad_grpc_good_rest.memory, None, None).unwrap_err();
        assert!(err.contains("invalid qdrant URL"), "{err}");
        assert!(!err.contains("secret"), "{err}");

        let invalid_rest = artesian_core::ArtesianConfig::from_toml_validated(
            "mode = \"memory\"\nagents = []\n[memory]\nbackend = \"qdrant\"\nroot = \".artesian\"\nqdrant_url = \"http://127.0.0.1:6334\"\nqdrant_rest_url = \":::bad:::\"\n",
        )
        .unwrap();
        let err = derive_qdrant_rest_probe_url_with(&invalid_rest.memory, None, None).unwrap_err();
        assert!(err.contains("invalid qdrant URL"), "{err}");
        assert!(!err.contains(":::bad:::"), "{err}");

        // Userinfo (@) must be rejected and never disclosed in error diagnostics.
        let userinfo_url = artesian_core::ArtesianConfig::from_toml_validated(
            "mode = \"memory\"\nagents = []\n[memory]\nbackend = \"qdrant\"\nroot = \".artesian\"\nqdrant_url = \"https://admin:topsecret@example.com:6334\"\n",
        )
        .unwrap();
        let err = derive_qdrant_rest_probe_url_with(&userinfo_url.memory, None, None).unwrap_err();
        assert!(err.contains("userinfo/credentials are forbidden"), "{err}");
        assert!(!err.contains("topsecret"), "{err}");
        assert!(!err.contains("admin"), "{err}");
        assert!(err.contains("https://example.com:6334"), "{err}");

        let empty_userinfo_url = artesian_core::ArtesianConfig::from_toml_validated(
            "mode = \"memory\"\nagents = []\n[memory]\nbackend = \"qdrant\"\nroot = \".artesian\"\nqdrant_url = \"http://@example.com:6333\"\n",
        )
        .unwrap();
        assert!(derive_qdrant_rest_probe_url_with(&empty_userinfo_url.memory, None, None).is_err());

        // Omitted port derives default Qdrant REST port 6333 (matching runtime).
        let no_port = artesian_core::ArtesianConfig::from_toml_validated(
            "mode = \"memory\"\nagents = []\n[memory]\nbackend = \"qdrant\"\nroot = \".artesian\"\nqdrant_url = \"https://qdrant.example.com\"\n",
        )
        .unwrap();
        assert_eq!(
            derive_qdrant_rest_probe_url_with(&no_port.memory, None, None).unwrap(),
            Some("https://qdrant.example.com:6333".to_string())
        );

        // Reverse-proxy base paths must be preserved (trimmed of trailing '/', stripped of query/fragment).
        let proxy_path = artesian_core::ArtesianConfig::from_toml_validated(
            "mode = \"memory\"\nagents = []\n[memory]\nbackend = \"qdrant\"\nroot = \".artesian\"\nqdrant_url = \"https://host/qdrant\"\nqdrant_rest_url = \"https://host/qdrant/?token=abc#frag\"\n",
        )
        .unwrap();
        assert_eq!(
            derive_qdrant_rest_probe_url_with(&proxy_path.memory, None, None).unwrap(),
            Some("https://host/qdrant".to_string())
        );
        let derived_proxy_path = artesian_core::ArtesianConfig::from_toml_validated(
            "mode = \"memory\"\nagents = []\n[memory]\nbackend = \"qdrant\"\nroot = \".artesian\"\nqdrant_url = \"https://host/qdrant\"\n",
        )
        .unwrap();
        assert_eq!(
            derive_qdrant_rest_probe_url_with(&derived_proxy_path.memory, None, None).unwrap(),
            Some("https://host:6333/qdrant".to_string())
        );

        // Custom non-6333/6334 port without qdrant_rest_url fails like runtime.
        let custom_port = artesian_core::ArtesianConfig::from_toml_validated(
            "mode = \"memory\"\nagents = []\n[memory]\nbackend = \"qdrant\"\nroot = \".artesian\"\nqdrant_url = \"http://127.0.0.1:7000\"\n",
        )
        .unwrap();
        assert!(derive_qdrant_rest_probe_url_with(&custom_port.memory, None, None).is_err());

        // Absent qdrant_url selects embedded Edge even if QDRANT_REST_URL is set.
        let absent_qdrant = artesian_core::ArtesianConfig::from_toml_validated(
            "mode = \"memory\"\nagents = []\n[memory]\nbackend = \"qdrant\"\nroot = \".artesian\"\n",
        )
        .unwrap();
        assert_eq!(
            derive_qdrant_rest_probe_url_with(
                &absent_qdrant.memory,
                None,
                Some("http://ambient:6333"),
            )
            .unwrap(),
            None
        );

        // Explicit Edge (`qdrant_url = ""`) overrides ambient QDRANT_URL and QDRANT_REST_URL.
        let explicit_edge = artesian_core::ArtesianConfig::from_toml_validated(
            "mode = \"memory\"\nagents = []\n[memory]\nbackend = \"qdrant\"\nroot = \".artesian\"\nqdrant_url = \"\"\n",
        )
        .unwrap();
        assert_eq!(
            derive_qdrant_rest_probe_url_with(
                &explicit_edge.memory,
                Some("http://ambient:6334"),
                Some("http://ambient:6333"),
            )
            .unwrap(),
            None
        );
    }

    #[tokio::test]
    async fn qdrant_health_probe_sends_no_credentials_and_refuses_redirects() {
        use std::io::{Read as _, Write as _};
        use std::sync::{Arc, Mutex};

        let dir = tempdir();
        let root_cfg = dir.join("artesian.toml");
        fs::write(&root_cfg, "").unwrap();

        fn accept_with_timeout(
            listener: &std::net::TcpListener,
            timeout: Duration,
        ) -> Option<std::net::TcpStream> {
            let deadline = std::time::Instant::now() + timeout;
            loop {
                match listener.accept() {
                    Ok((stream, _)) => return Some(stream),
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        if std::time::Instant::now() >= deadline {
                            return None;
                        }
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => return None,
                }
            }
        }

        // 1. Verify no `api-key` header is ever sent even when qdrant_api_key_env points to a set var.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        listener.set_nonblocking(true).unwrap();
        let captured = Arc::new(Mutex::new(String::new()));
        let captured_clone = Arc::clone(&captured);
        let server = std::thread::spawn(move || {
            if let Some(mut stream) = accept_with_timeout(&listener, Duration::from_secs(5)) {
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                let mut buf = [0u8; 4096];
                let n = stream.read(&mut buf).unwrap_or(0);
                *captured_clone.lock().unwrap() = String::from_utf8_lossy(&buf[..n]).to_lowercase();
                let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok");
            }
        });

        let cfg = artesian_core::ArtesianConfig::from_toml_validated(&format!(
            "mode = \"memory\"\nagents = []\n[memory]\nbackend = \"qdrant\"\nroot = \".artesian\"\nqdrant_url = \"http://127.0.0.1:{port}\"\nqdrant_rest_url = \"http://127.0.0.1:{port}\"\nqdrant_api_key_env = \"HOME\"\n"
        ))
        .unwrap();
        let res = probe_backend_read_only(&root_cfg, &cfg.memory).await;
        server.join().unwrap();
        let (level, msg) = res.expect("health probe should succeed");
        assert_eq!(level, Level::Ok);
        assert!(
            msg.contains("qdrant REST health probe ok (gRPC not probed"),
            "{msg}"
        );
        let req_text = captured.lock().unwrap().clone();
        assert!(
            !req_text.contains("api-key:"),
            "health probe leaked api-key header: {req_text}"
        );

        // 2. Verify 302 redirect is NOT followed.
        let target_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let target_port = target_listener.local_addr().unwrap().port();
        target_listener.set_nonblocking(true).unwrap();

        let redirect_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let redirect_port = redirect_listener.local_addr().unwrap().port();
        redirect_listener.set_nonblocking(true).unwrap();
        let redirect_server = std::thread::spawn(move || {
            for _ in 0..2 {
                if let Some(mut stream) =
                    accept_with_timeout(&redirect_listener, Duration::from_secs(5))
                {
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                    let mut buf = [0u8; 1024];
                    let _ = stream.read(&mut buf);
                    let resp = format!(
                        "HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:{target_port}/healthz\r\nContent-Length: 0\r\n\r\n"
                    );
                    let _ = stream.write_all(resp.as_bytes());
                }
            }
        });

        let redirect_cfg = artesian_core::ArtesianConfig::from_toml_validated(&format!(
            "mode = \"memory\"\nagents = []\n[memory]\nbackend = \"qdrant\"\nroot = \".artesian\"\nqdrant_url = \"http://127.0.0.1:{redirect_port}\"\nqdrant_rest_url = \"http://127.0.0.1:{redirect_port}\"\n"
        ))
        .unwrap();
        let redirect_res = probe_backend_read_only(&root_cfg, &redirect_cfg.memory).await;
        redirect_server.join().unwrap();
        assert!(redirect_res.is_err(), "redirect must not be followed");
        assert!(
            matches!(target_listener.accept(), Err(e) if e.kind() == std::io::ErrorKind::WouldBlock),
            "redirect target should never be contacted"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn validate_plugin_bundle_rejects_symlinked_manifest_and_launcher() {
        let dir = tempdir();
        let outside = dir.join("outside");
        let plugin = dir.join("plugin");
        fs::create_dir_all(&outside).unwrap();
        fs::create_dir_all(plugin.join("rules")).unwrap();
        fs::create_dir_all(plugin.join("skills/artesian-setup")).unwrap();
        fs::create_dir_all(plugin.join("bin")).unwrap();

        fs::write(plugin.join("rules/artesian-memory.md"), "# rules\n").unwrap();
        fs::write(plugin.join("skills/artesian-setup/SKILL.md"), "# setup\n").unwrap();
        fs::write(outside.join("plugin.json"), r#"{"version":"0.8.5"}"#).unwrap();
        fs::write(outside.join("hooks.json"), r#"{}"#).unwrap();
        fs::write(outside.join("artesian-mcp"), "VERSION=\"0.8.5\"\n").unwrap();

        std::os::unix::fs::symlink(outside.join("plugin.json"), plugin.join("plugin.json"))
            .unwrap();
        std::os::unix::fs::symlink(outside.join("hooks.json"), plugin.join("hooks.json")).unwrap();
        std::os::unix::fs::symlink(
            outside.join("artesian-mcp"),
            plugin.join("bin/artesian-mcp"),
        )
        .unwrap();

        let issues = validate_plugin_bundle(&plugin);
        assert!(
            issues
                .iter()
                .any(|i| i.contains("symlinked plugin file: plugin.json")),
            "{issues:?}"
        );
        assert!(
            issues
                .iter()
                .any(|i| i.contains("symlinked plugin file: hooks.json")),
            "{issues:?}"
        );

        // Native plugin detection must not follow symlinked plugin.json.
        let home = dir.join("home");
        let agy_dir = home.join(".gemini/config/plugins/artesian");
        fs::create_dir_all(&agy_dir).unwrap();
        std::os::unix::fs::symlink(outside.join("plugin.json"), agy_dir.join("plugin.json"))
            .unwrap();
        let native = detect_native_plugins_in(&home, &home.join(".codex"));
        assert_eq!(native.agy, None);
        assert!(
            issues
                .iter()
                .any(|i| i.contains("symlinked plugin file: bin/artesian-mcp")),
            "{issues:?}"
        );

        let link_root = dir.join("plugin-link");
        std::os::unix::fs::symlink(&plugin, &link_root).unwrap();
        let root_issues = validate_plugin_bundle(&link_root);
        assert!(
            root_issues
                .iter()
                .any(|i| i.contains("symlinked plugin root directory")),
            "{root_issues:?}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn empty_registrations_finding_includes_headless_ssh_hint() {
        let (level, line, fix) = empty_registrations_finding(&NativePlugins::default());
        assert_eq!(level, Level::Warn);
        assert!(line.contains("registrations:"), "{line}");
        let fix = fix.expect("expected fix hint");
        assert!(fix.contains("headless server"), "{fix}");
        assert!(fix.contains("tools/list over SSH stdio"), "{fix}");
    }

    #[test]
    fn classify_qdrant_probe_status_distinguishes_auth_rejection() {
        let m401 = classify_qdrant_probe_status(
            "http://127.0.0.1:6333/healthz",
            reqwest::StatusCode::UNAUTHORIZED,
        );
        assert!(m401.contains("rejected authentication"), "{m401}");
        assert!(m401.contains("401"), "{m401}");

        let m403 = classify_qdrant_probe_status(
            "http://127.0.0.1:6333/healthz",
            reqwest::StatusCode::FORBIDDEN,
        );
        assert!(m403.contains("rejected authentication"), "{m403}");
        assert!(m403.contains("403"), "{m403}");

        let m500 = classify_qdrant_probe_status(
            "http://127.0.0.1:6333/healthz",
            reqwest::StatusCode::INTERNAL_SERVER_ERROR,
        );
        assert!(!m500.contains("authentication"), "{m500}");
        assert!(m500.contains("500"), "{m500}");
    }

    #[tokio::test]
    async fn explicit_qdrant_collection_probe_checks_auth_compat_and_indexes() {
        use std::io::{Read as _, Write as _};

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let compat_uuid = crate::migrate_v2::compat_qdrant_point_id();
        let compat_path = format!("/collections/demo/points/{compat_uuid}");
        let server = std::thread::spawn(move || {
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut buf = [0u8; 4096];
                let n = stream.read(&mut buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let first_line = req.lines().next().unwrap_or("");
                let (status, body) = if first_line.contains(&compat_path) {
                    ("404 Not Found", r#"{"status":"error"}"#)
                } else {
                    (
                        "200 OK",
                        r#"{"result":{"payload_schema":{"node_id":{"data_type":"keyword"}}}}"#,
                    )
                };
                let resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
            }
        });

        let findings =
            probe_qdrant_collection_read_only(&format!("http://127.0.0.1:{port}"), "demo", None)
                .await;
        server.join().unwrap();
        assert!(
            findings
                .iter()
                .any(|(lvl, msg, _)| *lvl == Level::Ok && msg.contains("reachable")),
            "{findings:?}"
        );
        assert!(
            findings.iter().any(|(lvl, msg, _)| *lvl == Level::Warn
                && msg.contains("metadata.artesian_revision_group")),
            "{findings:?}"
        );
        assert!(
            findings
                .iter()
                .any(|(lvl, msg, _)| *lvl == Level::Warn && msg.contains("__artesian_compat")),
            "{findings:?}"
        );

        // Verify 401 auth rejection is classified explicitly and never leaks the secret value.
        let auth_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let auth_port = auth_listener.local_addr().unwrap().port();
        let auth_server = std::thread::spawn(move || {
            let (mut stream, _) = auth_listener.accept().unwrap();
            let mut buf = [0u8; 4096];
            let _ = stream.read(&mut buf);
            let _ = stream.write_all(b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\n\r\n");
        });
        let secret = "super-secret-api-key-value";
        let auth_findings = probe_qdrant_collection_read_only(
            &format!("http://127.0.0.1:{auth_port}"),
            "demo",
            Some(secret),
        )
        .await;
        auth_server.join().unwrap();
        assert_eq!(auth_findings.len(), 1);
        assert_eq!(auth_findings[0].0, Level::Fail);
        assert!(auth_findings[0].1.contains("rejected authentication"));
        assert!(!auth_findings[0].1.contains(secret));
    }
}
