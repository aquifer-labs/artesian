// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{BTreeMap, BTreeSet},
    env,
    ffi::OsString,
    fs,
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    process::Stdio,
    str::FromStr,
    sync::Arc,
    time::Duration,
};

use anyhow::{Context, Result, bail};
use aquifer::{
    AnchorAnchorStore, CollectionCompat, ConsolidationOptions, DecayConfig, EvictionPolicy,
    MemoryBackend, MemoryQuery, MemoryRecord, MemoryScope, MemoryState, MemoryTier, MigrationPlan,
    ProcedureStep, SHARED_PROJECT, SearchHit, Session, SessionAnchor, SessionKey,
    SessionListFilter, SessionStore, StoreMemory, VectorMemoryConfig, append_eviction_log,
    consolidation_pass, default_migration_collection, entity_timeline, evict,
    export_headwater_bundle, insert_skill_procedure_metadata, normalize_project,
    recover_after_compaction, verify_headwater_bundle,
};
use artesian_core::{
    Agent, AgentBinding, ArtesianConfig, CollectionAccess, MemoryBackendKind, MemoryConfig, Mode,
    ResolvedCollectionConfig, Role, SpawnRequest,
};
use artesian_mcp::{
    QualifyResponse, SessionCheckpointRequest, SessionLifecycleAction, SessionLifecycleRequest,
    SessionPromotionRequest, WorkingSessionEntry, WorkingSessionTaskRead, WorkingSessionWrite,
    build_session_bundle_for_cli, change_session_phase, governed_checkpoint,
    governed_resume_by_task, open_anchor_store, prepare_checkpoint_anchor_for_cli,
    promote_session_entry, qualify_memory_candidate, qualify_session_store, revise_memory,
    session_scoped_hits_for_cli,
};
use artesian_process_agent::{
    ProcessAgent, ProcessAgentConfig, ProcessSupervisor, fallback_agent_catalog,
    refresh_agent_catalog,
};
use clap::{Parser, Subcommand, ValueEnum};
use flume::loop_core::{
    LOOP_SKILL_TAG, LoopCommandFuture, LoopCommands, LoopRunOptions,
    assemble_goal_packet_for_query, loop_recall_for_query, loop_run_id, loop_run_log_dir,
    loop_stop_file, run_loop_core, stable_content_hash,
};
use flume::quota::{QuotaLoopConfig, QuotaStatusKind, read_local_quota};
use flume::{
    TeamCreate, TeamGcOptions, TeamMessage, TeamMessageKind, TeamRuntime, TeamRuntimeConfig,
    TeamSpawn, TeamTaskAdd, TeamTaskClaim, TeamTaskComplete, TeamWorkerEvent,
    load_role_definitions, role_summaries,
};
use headgate::{
    Headgate, HeadgateConfig, LifecycleEntry, MemoryRecallStore, RecallStore, SnapshotEntry,
    TelemetryV2Rollup, TokenSavingsMetadata, WorkingContextBundle, WorkingContextSnapshot,
    count_tokens, load_savings_rollup, load_telemetry_v2_rollup, qualify_legacy_checkpoint,
    record_hook_telemetry, record_hook_telemetry_with_tokens, record_mark_used_telemetry,
    record_savings, record_savings_with_metadata,
};
use headrace::{
    ClaimRequest, CommandVerifier, FilesTaskStore, NewTask, TaskKind, TaskStore, VectorTaskStore,
    Verifier, VerifierGate,
};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::process::Command as TokioCommand;
use toml_edit::{Array, DocumentMut, Item, Table, value};

const DEFAULT_CONFIG: &str = "artesian.toml";
const ROUTING_SNIPPET_MARKER: &str = "Memory & Context — via Artesian";
const MCP_SERVER_NAME: &str = "artesian-memory";
const MCP_TOOL_HINT: &str =
    "ALWAYS search the project memory before non-trivial work; store durable, reusable learnings.";
const CLAUDE_SESSION_START_COMMAND: &str =
    "artesian hooks claude session-start --config artesian.toml --root .artesian";
const CLAUDE_PRE_COMPACT_COMMAND: &str =
    "artesian hooks claude pre-compact --config artesian.toml --root .artesian";
const HOOK_RECOVERY_MAX_CHARS: usize = 1200;
const HOOK_PROMPT_RECALL_MAX_TOKENS: usize = 400;
const HOOK_PROMPT_RECALL_TIMEOUT_MS: u64 = 2500;
const HOOK_STARTUP_MEMORY_MAX_TOKENS: usize = 300;
const HOOK_STARTUP_MEMORY_TIMEOUT_MS: u64 = 600;
const HOOK_STOP_MARK_USED_TIMEOUT_MS: u64 = 2500;
const HOOK_TRANSCRIPT_TAIL_BYTES: u64 = 65_536;
const HOOK_WORKSPACE_ANCHOR_MAX_AGE_SECS: i64 = 86_400;
const CLAUDE_ARTESIAN_LOOP_SKILL: &str = r#"---
name: artesian-loop
description: Recall committed Artesian memory, act, verify, and checkpoint durable context with artesian-memory MCP tools.
---

# Artesian Loop

Use this loop for non-trivial implementation work in an Artesian-enabled project.

1. Recall committed context before acting. Prefer `memory.session.resume` when a user/session/task key is available; otherwise query with `memory.find` for the current goal and relevant constraints.
2. Act in small, reversible steps. Keep durable project knowledge in memory, not transient chat.
3. Verify the change with the repository's normal checks before claiming completion.
4. Commit useful learnings with `memory.store`, scoped and tagged so future agents can retrieve them.
5. Before handoff or compaction, call `memory.session.checkpoint` with the current user/session/task key, current task, next step, decisions, and last failed check when one exists.

Use the `artesian-memory` MCP server and its `memory.find`, `memory.store`, `memory.session.resume`, and `memory.session.checkpoint` tools. Do not use stale `qdrant-find` or `qdrant-store` tool names.
"#;

mod artesiand;
mod candidate_queue;
mod compile_corpus;
mod compile_okf;
mod hook_filters;
mod import;
mod mcp_doctor;
mod migrate_v2;
mod okf;
mod okf_upstream;
mod onboard_splice;
mod onboard_wizard;
mod qdrant_ops;
mod rebuild;
mod runs;
mod runtime;
mod update;
use import::{HarnessImportOptions, ImportOptions, import_directory, import_harness};
use runtime::{
    build_orchestrator, ensure_memory_collection, ensure_qdrant_edge_collection, load_config,
    open_memory_backend, open_memory_backend_with_relations, open_qdrant_edge_backend,
    process_supervisor_from_config, shutdown_signal,
};

#[derive(Debug, Parser)]
#[command(
    name = "artesian",
    about = "Multi-agent context orchestration",
    version,
    after_help = "Common task workflows:\n  \
        artesian onboard                 Interactive setup wizard (config, backend, MCP registration)\n  \
        artesian backfill                Index or import existing notes and docs into memory\n  \
        artesian mcp                     Run the MCP stdio server (same as `artesian-mcp`)\n  \
        artesian doctor --mcp            Diagnose MCP registrations, binaries, handshakes, and backend config\n  \
        artesian doctor --config <path>  Probe a specific artesian.toml and Qdrant collection"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

struct InitOptions {
    config_path: PathBuf,
    memory_root: PathBuf,
    backend: BackendArg,
    force_edge: bool,
    collection: String,
    project: String,
    explicit_project: bool,
    projects: Vec<String>,
    qdrant_url: Option<String>,
    qdrant_rest_url: Option<String>,
    qdrant_api_key_env: String,
    qdrant_api_key_file: Option<String>,
    register_mcp: bool,
    mcp_harnesses: Option<Vec<String>>,
    write_routing_snippets: bool,
    tracker: Option<onboard_wizard::TrackerChoice>,
    claude_desktop: bool,
    force: bool,
}

#[derive(Debug, Subcommand)]
enum Command {
    Init {
        #[arg(long)]
        memory_root: Option<PathBuf>,
        #[arg(long)]
        project: Option<String>,
        #[arg(long, value_delimiter = ',')]
        projects: Vec<String>,
        #[arg(long, value_enum, default_value_t = BackendArg::Files)]
        backend: BackendArg,
        #[arg(long)]
        collection: Option<String>,
        #[arg(long, env = "QDRANT_URL")]
        qdrant_url: Option<String>,
        #[arg(long, env = "QDRANT_REST_URL")]
        qdrant_rest_url: Option<String>,
        #[arg(long, default_value = "QDRANT_API_KEY")]
        qdrant_api_key_env: String,
        #[arg(long)]
        qdrant_api_key_file: Option<String>,
        #[arg(long)]
        non_interactive: bool,
        /// Register the MCP server with supported clients (default).
        #[arg(long, default_value_t = true)]
        register_mcp: bool,
        /// Configure Artesian without writing MCP client registrations.
        #[arg(long, conflicts_with = "register_mcp")]
        no_register_mcp: bool,
        /// Opt-in: merge `artesian-memory` into Claude Desktop's `claude_desktop_config.json`.
        #[arg(long, default_value_t = false)]
        claude_desktop: bool,
        /// Proceed with `--claude-desktop` even if Claude Desktop appears to be running.
        #[arg(long, default_value_t = false)]
        force: bool,
    },
    /// Run one bounded, single-flight autonomous memory upkeep cycle (dream -> consolidate -> TTL prune),
    /// or manage the OS-native scheduled upkeep job (`schedule install | status | uninstall`).
    Upkeep {
        #[command(subcommand)]
        command: Option<UpkeepSubcommand>,
        #[arg(long)]
        collection: Option<String>,
        #[arg(long)]
        project: Option<String>,
        #[arg(long, default_value_t = false)]
        dry_run: bool,
        #[arg(long, default_value_t = false)]
        force: bool,
        #[arg(long, default_value_t = false)]
        json: bool,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
    },
    Spawn {
        role: String,
        agent: String,
        #[arg(long = "arg")]
        args: Vec<String>,
        #[arg(long)]
        model: Option<String>,
        #[arg(long, default_value_t = 30)]
        timeout_seconds: u64,
    },
    Agents {
        #[command(subcommand)]
        command: AgentsCommand,
    },
    Hooks {
        #[command(subcommand)]
        command: HooksCommand,
    },
    Run {
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long)]
        root: Option<PathBuf>,
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        once: bool,
    },
    Orchestrate {
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long)]
        root: Option<PathBuf>,
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        once: bool,
    },
    Runs {
        #[arg(long)]
        root: Option<PathBuf>,
        #[command(subcommand)]
        command: Option<RunsCommand>,
    },
    /// Alias for `artesian runs watch`.
    Watch {
        run_id: Option<String>,
        #[arg(long)]
        root: Option<PathBuf>,
    },
    Memory {
        #[command(subcommand)]
        command: MemoryCommand,
    },
    /// Run the ACC qualify-gate on one candidate without storing it.
    Qualify {
        candidate: String,
        /// Optional current goal/task used for relevance scoring and committed-state recall.
        #[arg(long)]
        goal: Option<String>,
        /// Emit the audited gate decision as JSON.
        #[arg(long)]
        json: bool,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
    },
    Skill {
        #[command(subcommand)]
        command: SkillCommand,
    },
    /// Print the committed resume packet for a cross-agent session.
    Handoff {
        session_id: String,
        #[arg(long = "user")]
        user_id: Option<String>,
        #[arg(long = "task")]
        task_id: Option<String>,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
    },
    Session {
        #[command(subcommand)]
        command: SessionCommand,
    },
    Task {
        #[command(subcommand)]
        command: TaskCommand,
    },
    Team {
        #[command(subcommand)]
        command: TeamCommand,
    },
    /// List distinct project partition values present in the configured memory collection.
    Projects {
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
    },
    Backfill {
        directory: PathBuf,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
        #[arg(long)]
        user_id: Option<String>,
        #[arg(long)]
        project: Option<String>,
        /// Disable deterministic entity-relation extraction during import.
        /// By default, import extracts `mentions` relations from each chunk's content and tags
        /// (no LLM required), so `neighbors` and `by_entity` return links immediately.
        #[arg(long)]
        no_link: bool,
        /// After import, run the LLM consolidation pass (same as `artesian consolidate`).
        /// Requires an LLM configured under `[acc.compressor]` or `[acc.judge]` in artesian.toml.
        /// If no LLM is configured, prints a note and continues without failing.
        #[arg(long)]
        consolidate: bool,
    },
    ImportHarness {
        harness: HarnessArg,
        path: PathBuf,
        #[arg(long)]
        project: String,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
        #[arg(long)]
        user_id: Option<String>,
    },
    Onboard {
        #[arg(value_name = "PROJECT_OR_DIRECTORY")]
        project_or_directory: Option<String>,
        #[arg(value_name = "DIRECTORY")]
        directory: Option<PathBuf>,
        #[arg(long = "project")]
        default_project: Option<String>,
        #[arg(long, value_delimiter = ',')]
        projects: Vec<String>,
        #[arg(long, value_enum, default_value_t = BackendArg::Qdrant)]
        backend: BackendArg,
        #[arg(long)]
        memory_root: Option<PathBuf>,
        #[arg(long)]
        collection: Option<String>,
        #[arg(long, env = "QDRANT_URL")]
        qdrant_url: Option<String>,
        #[arg(long, env = "QDRANT_REST_URL")]
        qdrant_rest_url: Option<String>,
        #[arg(long, default_value = "QDRANT_API_KEY")]
        qdrant_api_key_env: String,
        #[arg(long)]
        qdrant_api_key_file: Option<String>,
        #[arg(long)]
        user_id: Option<String>,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        /// Disable deterministic entity-relation extraction during import.
        /// By default, import extracts `mentions` relations from each chunk's content and tags
        /// (no LLM required), so `neighbors` and `by_entity` return links immediately.
        #[arg(long)]
        no_link: bool,
        /// After import, run the LLM consolidation pass (same as `artesian consolidate`).
        /// Requires an LLM configured under `[acc.compressor]` or `[acc.judge]` in artesian.toml.
        /// If no LLM is configured, prints a note and continues without failing.
        #[arg(long)]
        consolidate: bool,
        /// Run the interactive 5-branch guided onboarding wizard.
        #[arg(long)]
        guided: bool,
        /// Storage profile for guided/non-interactive onboarding.
        #[arg(long, value_enum)]
        storage: Option<onboard_wizard::StorageChoice>,
        /// Harnesses to configure (comma-separated: claude,codex,antigravity,pi,all,none).
        #[arg(long)]
        harness: Option<String>,
        /// Onboarding branch (new, brownfield, existing, migrate, ci).
        #[arg(long = "mode", value_enum)]
        onboard_mode: Option<onboard_wizard::OnboardBranch>,
        /// Markdown files to splice (comma-separated AGENTS.md,CLAUDE.md,SOUL.md,DESIGN.md,MEMORY.md, all, or none).
        #[arg(long)]
        splice: Option<String>,
        /// Task tracker integration choice.
        #[arg(long, value_enum)]
        tracker: Option<onboard_wizard::TrackerChoice>,
        /// Autonomy profile for spliced instruction blocks (advisory, assisted, autonomous).
        #[arg(long, value_enum)]
        autonomy: Option<onboard_splice::AutonomyProfile>,
        /// Preview planned onboarding actions and splice diffs without writing any files.
        #[arg(long)]
        dry_run: bool,
    },
    Consolidate {
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long)]
        allow_llm: bool,
        /// Apply safe exact-duplicate consolidation by retracting redundant copies.
        #[arg(long)]
        apply: bool,
    },
    /// Bundle-to-bundle OCF memory consolidation: read committed records, score by access signals,
    /// write a new OCF bundle with every admit/reject/merge decision logged in qualify.jsonl.
    /// Source collection is NEVER mutated. Schedule with cron or trigger at compaction boundaries.
    ///
    /// Example: artesian dream --out .artesian/dreams/2026-06-23 --diary
    Dream {
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        /// Collection to read records from (defaults to the configured collection).
        #[arg(long)]
        collection: Option<String>,
        /// Output directory to write the OCF bundle into (created if absent).
        #[arg(long)]
        out: PathBuf,
        /// Also write a human-readable DREAMS.md narrative alongside the OCF files.
        #[arg(long, default_value_t = false)]
        diary: bool,
        /// Admission score threshold [0.0–1.0]. Records scoring below this are rejected.
        #[arg(long, default_value_t = 0.3)]
        admit_threshold: f32,
        /// Jaccard similarity threshold for the dedup consolidation grouping pass [0.0–1.0].
        #[arg(long, default_value_t = 0.6)]
        similarity_threshold: f32,
    },
    Migrate {
        #[command(subcommand)]
        command: MigrateCommand,
    },
    Snapshot {
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long)]
        output_dir: PathBuf,
        #[arg(long)]
        collection: Option<String>,
    },
    /// Verify and export headwater files.
    #[command(
        alias = "okf",
        after_help = "Deprecated alias: `artesian okf` was renamed to `artesian headwater`. For Google OKF 0.3 use `artesian memory export-okf` or `artesian memory import-okf`."
    )]
    Headwater {
        #[command(subcommand)]
        command: HeadwaterCommand,
    },
    /// Loop memory kit: initialize and export the anchor-set bundle (vision / prompt / memory /
    /// skills), portable across Codex and Claude Code.
    Kit {
        #[command(subcommand)]
        command: KitCommand,
    },
    /// Print tokens-per-iteration saved vs full-context replay, and verify compaction survival.
    Perf {
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long)]
        budget_tokens: Option<usize>,
    },
    /// Show cumulative token-savings from targeted recall: how many tokens Artesian saved
    /// vs loading the full source records.
    Tokens {
        /// Emit the raw JSON rollup (machine-readable / badge use).
        #[arg(long)]
        json: bool,
        /// Only count recalls at or after this UTC timestamp (ISO 8601, e.g.
        /// `2026-01-01T00:00:00Z`).
        #[arg(long)]
        since: Option<String>,
        /// Show per-operation breakdown alongside the total.
        #[arg(long)]
        by_op: bool,
        /// Show v2 cross-harness trigger telemetry (`telemetry_v2.json`), hook latencies,
        /// host capability status, and scoped candidate-queue backlog.
        #[arg(long)]
        v2: bool,
    },
    /// Print token-free local coding-agent quota status.
    Quota {
        /// Emit machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
    /// Run an autonomous memory-first loop: repeat a worker action until a goal command succeeds
    /// (exit 0), writing a resume anchor each turn. The worker can be any shell command — a script
    /// or an agent CLI such as `codex exec '...'`.
    Loop {
        /// Verifier command; exit code 0 means the goal holds (the stop condition).
        #[arg(long)]
        goal: String,
        /// Per-iteration worker action (a shell command). Omit with `--poll` to only re-check.
        #[arg(long)]
        worker_cmd: Option<String>,
        /// Maximum iterations before giving up.
        #[arg(long, default_value_t = 10)]
        max_turns: u32,
        /// Maximum wall-clock seconds before aborting the loop.
        #[arg(long)]
        max_wall_secs: Option<u64>,
        /// Poll mode: do not run a worker, only re-check the goal each turn.
        #[arg(long)]
        poll: bool,
        /// Disable durable skill/spec/invariant learning for this loop run.
        #[arg(long)]
        no_learn: bool,
        /// Maximum consecutive verify failures before escalating with a failure trail.
        /// Each failing turn injects $ARTESIAN_LAST_FAILURE into the next worker so retries
        /// target the specific failure rather than blindly retrying. Set to 0 to disable
        /// escalation (the loop will run to --max-turns instead).
        #[arg(long, default_value_t = flume::loop_core::LOOP_REMEDIATION_ATTEMPTS_DEFAULT)]
        max_remediation_attempts: u32,
        /// Warn when a local coding-agent quota window reaches this used percentage.
        #[arg(long, default_value_t = flume::quota::DEFAULT_QUOTA_WARN_PCT)]
        quota_warn_pct: f64,
        /// Write a continuation checkpoint as soon as any quota warning threshold is crossed.
        #[arg(long)]
        checkpoint_on_quota: bool,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        /// Project config; its memory backend is used for per-turn recall/commit. Falls back to a
        /// local files backend under `root` when the file is absent.
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
    },
    /// Replicate a Qdrant collection between two endpoints (e.g. a LAN instance and a local Docker
    /// instance) — scroll + upsert, merging by point id. Pass your own URLs/keys; the endpoints
    /// live in your local config, never in the repo.
    ///
    /// Default mode is incremental: only points missing from the target are sent. Use `--full` to
    /// force a complete scroll-and-upsert of all source points. Use `--prune` (incremental only)
    /// to also delete from the target any points whose IDs are no longer in the source.
    Replicate {
        /// Source Qdrant URL.
        #[arg(long)]
        from_url: String,
        /// Target Qdrant URL.
        #[arg(long)]
        to_url: String,
        #[arg(long)]
        from_key: Option<String>,
        #[arg(long)]
        to_key: Option<String>,
        /// Collection name to replicate (read from the source).
        #[arg(long)]
        collection: String,
        /// Target collection name (defaults to --collection).
        #[arg(long)]
        to_collection: Option<String>,
        /// Only check that both endpoints are reachable; do not copy.
        #[arg(long)]
        status: bool,
        /// Force a full scroll-and-upsert of all source points (the old behaviour).
        #[arg(long)]
        full: bool,
        /// Incremental mode (default): only send points missing from the target.
        /// Passing `--incremental` is a no-op if `--full` is not also set (incremental is the default).
        #[arg(long)]
        incremental: bool,
        /// Delete from the target any points whose IDs are no longer in the source (incremental only).
        #[arg(long)]
        prune: bool,
        #[arg(long, default_value_t = 256)]
        batch: u32,
    },
    /// Health check: verify the binary, config, backend reachability, collection compatibility,
    /// and MCP registrations — and print the exact fix for anything that drifted (e.g. after an
    /// upgrade). Exits non-zero if a critical problem is found.
    Doctor {
        /// Memory config to check. Defaults to artesian.toml in the current directory when present.
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
        /// Run only the MCP registration/path/version/handshake/stale-resume diagnostics (see
        /// docs/mcp-troubleshooting.md); skips the backend/config checks above.
        #[arg(long)]
        mcp: bool,
    },
    /// Update Artesian via Homebrew, unify shadowed binaries, refresh native harness plugins,
    /// deduplicate overlapping manual MCP entries, restart stale servers/LaunchAgents, and prune
    /// unused plugin caches. Config, credentials, and stored memory are untouched.
    Update {
        /// Accepted for backward compatibility (restarting verified stale MCP servers is now default).
        #[arg(long)]
        restart_stale: bool,
        /// Do not terminate stale stdio MCP servers or restart LaunchAgents.
        #[arg(long, conflicts_with = "restart_stale")]
        no_restart_stale: bool,
        /// Inspect installed versions, shadows, plugins, duplicates, and live processes without modifying anything.
        #[arg(long, conflicts_with = "restart_stale")]
        report_only: bool,
        /// Internal flag used after Homebrew upgrades to run reconciliation from the new binary.
        #[arg(long, hide = true)]
        skip_brew: bool,
    },
    /// Run the built-in Artesian MCP server (stdio or HTTP; alias for `artesian-mcp`).
    #[command(disable_help_flag = true)]
    Mcp {
        /// Arguments forwarded verbatim to `artesian-mcp` (run `artesian mcp --help`).
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<OsString>,
    },
}

#[derive(Debug, Subcommand)]
enum MigrateCommand {
    /// Rebuild a Qdrant collection from a headwater markdown bundle (atomic alias swap).
    #[command(
        alias = "okf-bundle",
        after_help = "Deprecated alias: `artesian migrate okf-bundle` was renamed to `artesian migrate headwater-bundle`."
    )]
    HeadwaterBundle {
        headwater_root: PathBuf,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long)]
        new_collection: Option<String>,
        #[arg(long, default_value_t = 30)]
        retention_days: u32,
    },
    /// Re-chunk oversized whole-file records in a SQLite-vec collection.
    ///
    /// Scans all records in the configured collection. Records whose content exceeds
    /// the chunk size limit and that were stored before chunking was introduced (no
    /// `parent_node` metadata) are re-stored as bounded chunks and the originals deleted.
    Rechunk {
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
    },
}

#[derive(Debug, Subcommand)]
#[command(
    after_help = "Deprecated alias: `artesian okf` was renamed to `artesian headwater`. For Google OKF 0.3 use `artesian memory export-okf` or `artesian memory import-okf`."
)]
enum HeadwaterCommand {
    Verify { root: PathBuf },
    Export { source: PathBuf, target: PathBuf },
}

#[derive(Debug, Subcommand)]
enum AgentsCommand {
    Refresh {
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long)]
        cache: Option<PathBuf>,
    },
}

#[derive(Debug, Subcommand)]
enum RunsCommand {
    Watch {
        run_id: Option<String>,
        #[arg(long)]
        root: Option<PathBuf>,
    },
}

#[derive(Debug, Subcommand)]
enum HooksCommand {
    /// Install native agent hooks and skills.
    Install {
        /// Install Claude Code hooks (default when no harness flag is given).
        #[arg(long)]
        claude: bool,
        /// Install OpenAI Codex hooks (SessionStart[compact] + PreCompact).
        #[arg(long)]
        codex: bool,
        /// Install Google Antigravity hooks (SessionStart + Stop).
        #[arg(long)]
        antigravity: bool,
        #[arg(long, value_enum, default_value_t = HookScope::Project)]
        scope: HookScope,
        /// Explicit Artesian config path to embed in generated hook commands.
        #[arg(long)]
        config: Option<PathBuf>,
    },
    #[command(hide = true)]
    Claude {
        #[command(subcommand)]
        command: HarnessHookCommand,
    },
    #[command(hide = true)]
    Codex {
        #[command(subcommand)]
        command: HarnessHookCommand,
    },
    #[command(hide = true)]
    Antigravity {
        #[command(subcommand)]
        command: AntigravityHookCommand,
    },
}

#[derive(Debug, Subcommand)]
enum HarnessHookCommand {
    SessionStart {
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
    },
    PromptSubmit {
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
    },
    PreCompact {
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
    },
    Stop {
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
    },
}

#[derive(Debug, Subcommand)]
enum AntigravityHookCommand {
    SessionStart {
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
    },
    PromptSubmit {
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
    },
    PreCompact {
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
    },
    Stop {
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum HookScope {
    User,
    Project,
}

#[derive(Debug, Subcommand)]
enum TeamCommand {
    Create {
        name: String,
        #[arg(long)]
        id: Option<String>,
        #[arg(long)]
        max_teammates: Option<usize>,
        #[arg(long)]
        plan_approval_required: bool,
        #[arg(long = "plan-approval-role")]
        plan_approval_roles: Vec<String>,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
    },
    Spawn {
        team_id: String,
        definition: String,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
    },
    Task {
        #[command(subcommand)]
        command: TeamTaskCommand,
    },
    Message {
        team_id: String,
        #[arg(long)]
        from: String,
        #[arg(long)]
        to: Option<String>,
        #[arg(long, value_enum, default_value_t = TeamMessageKindArg::Ask)]
        kind: TeamMessageKindArg,
        content: String,
        #[arg(long)]
        task_id: Option<String>,
        #[arg(long)]
        approved: Option<bool>,
        #[arg(long)]
        execute: bool,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
    },
    Status {
        team_id: String,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
    },
    Cleanup {
        team_id: String,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
    },
    /// Garbage-collect orphaned, expired, or hung teammate process groups across the registry
    /// (not scoped to one team). Reclaims spawns whose owner exited, whose age exceeds --ttl-secs,
    /// or whose last heartbeat is older than --heartbeat-timeout-secs.
    Gc {
        #[arg(long)]
        ttl_secs: Option<u64>,
        #[arg(long)]
        heartbeat_timeout_secs: Option<u64>,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
    },
    /// Show live presence: which lane/agent is active on what task, current load vs. global cap.
    Presence {
        team_id: String,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
    },
}

#[derive(Debug, Subcommand)]
enum TeamTaskCommand {
    Add {
        team_id: String,
        title: String,
        #[arg(long, default_value = "")]
        description: String,
        #[arg(long)]
        definition: Option<String>,
        #[arg(long = "blocker")]
        blockers: Vec<String>,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
    },
    Claim {
        team_id: String,
        #[arg(long)]
        task_id: Option<String>,
        #[arg(long)]
        teammate: String,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
    },
    Complete {
        team_id: String,
        task_id: String,
        #[arg(long)]
        reviewer: String,
        #[arg(long)]
        approved: bool,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
    },
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum TeamMessageKindArg {
    Ask,
    Result,
    Review,
    Done,
}

impl From<TeamMessageKindArg> for TeamMessageKind {
    fn from(value: TeamMessageKindArg) -> Self {
        match value {
            TeamMessageKindArg::Ask => Self::Ask,
            TeamMessageKindArg::Result => Self::Result,
            TeamMessageKindArg::Review => Self::Review,
            TeamMessageKindArg::Done => Self::Done,
        }
    }
}

#[derive(Debug, Subcommand)]
enum SessionCommand {
    /// List resumable cross-agent sessions.
    List {
        #[arg(long = "user")]
        user_id: Option<String>,
        #[arg(long = "session")]
        session_id: Option<String>,
        #[arg(long = "task")]
        task_id: Option<String>,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
    },
    /// Write a keyed (user, session, task) OCF checkpoint — symmetric with the MCP
    /// memory.session.checkpoint tool so any agent can checkpoint from the CLI.
    Checkpoint {
        #[arg(long)]
        project: Option<String>,
        #[arg(long = "user")]
        user_id: Option<String>,
        #[arg(long = "session")]
        session_id: Option<String>,
        #[arg(long = "task")]
        task_id: Option<String>,
        #[arg(long)]
        agent_id: String,
        #[arg(long)]
        current_task: Option<String>,
        #[arg(long)]
        next_step: Option<String>,
        #[arg(long = "decision")]
        last_decisions: Vec<String>,
        #[arg(long)]
        plan_pointer: Option<String>,
        #[arg(long)]
        last_failed_check: Option<String>,
        /// Stable operation ID for a governed checkpoint. Reuse it for retries.
        #[arg(long)]
        request_id: Option<String>,
        /// Branch name. Defaults to main for a governed checkpoint.
        #[arg(long, requires = "request_id")]
        branch: Option<String>,
        #[arg(long, requires = "request_id")]
        expected_revision: Option<String>,
        #[arg(long, requires = "request_id")]
        max_tokens: Option<usize>,
        /// Submit one complete working-state entry instead of recalling a handoff packet.
        #[arg(long, requires_all = ["request_id", "entry_content"])]
        entry_id: Option<String>,
        #[arg(long, requires = "entry_id")]
        entry_content: Option<String>,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
    },
    /// Resume a session by fuzzy task query (case-insensitive substring, most-recent tiebreak).
    /// Prints the full resume packet so the operator does not need to know the session_id.
    Resume {
        /// Substring to match against session task ids (e.g. "DPT-4477").
        task_query: String,
        #[arg(long = "user")]
        user_id: Option<String>,
        /// Select the latest accepted working-state revision on this branch.
        #[arg(long)]
        branch: Option<String>,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
    },
    /// Close, archive or restore the exact accepted revision of a working session.
    Lifecycle {
        #[arg(value_enum)]
        action: SessionLifecycleArg,
        #[arg(long = "user")]
        user_id: Option<String>,
        #[arg(long = "session")]
        session_id: String,
        #[arg(long = "task")]
        task_id: Option<String>,
        #[arg(long)]
        branch: String,
        #[arg(long)]
        request_id: String,
        #[arg(long)]
        expected_revision: String,
        /// Configure a reversible archive deadline when closing the session.
        #[arg(long)]
        archive_after_seconds: Option<i64>,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
    },
    /// Promote one fact backed by an admitted checkpoint entry.
    Promote {
        #[arg(long = "user")]
        user_id: Option<String>,
        #[arg(long = "session")]
        session_id: String,
        #[arg(long = "task")]
        task_id: Option<String>,
        #[arg(long)]
        branch: String,
        #[arg(long)]
        expected_checkpoint_revision: String,
        #[arg(long)]
        entry_id: String,
        #[arg(long)]
        slot: String,
        #[arg(long)]
        node_id: String,
        #[arg(long)]
        content: String,
        #[arg(long)]
        request_id: String,
        #[arg(long)]
        expected_generation_id: Option<String>,
        #[arg(long)]
        reason: Option<String>,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
    },
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum SessionLifecycleArg {
    Close,
    Archive,
    Restore,
}

#[derive(Debug, Subcommand)]
enum TaskCommand {
    Add {
        title: String,
        #[arg(long)]
        id: Option<String>,
        #[arg(long, default_value = "")]
        description: String,
        #[arg(long = "blocker")]
        blockers: Vec<String>,
        #[arg(long, value_enum, default_value_t = TaskKindArg::Primitive)]
        kind: TaskKindArg,
        #[arg(long, default_value = "worker")]
        role: String,
        #[arg(long)]
        project: Option<String>,
        #[arg(long)]
        user_id: Option<String>,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
    },
    List {
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
    },
    Claim {
        id: Option<String>,
        #[arg(long, default_value = "worker")]
        claimant: String,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
    },
    Done {
        id: String,
        #[arg(long = "verify-command")]
        verify_commands: Vec<String>,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
    },
    Find {
        query: String,
        #[arg(long)]
        project: Option<String>,
        #[arg(long)]
        user_id: Option<String>,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
    },
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum TaskKindArg {
    Compound,
    Primitive,
}

impl From<TaskKindArg> for TaskKind {
    fn from(value: TaskKindArg) -> Self {
        match value {
            TaskKindArg::Compound => Self::Compound,
            TaskKindArg::Primitive => Self::Primitive,
        }
    }
}

#[derive(Debug, clap::Args)]
struct MemoryTagArgs {
    /// Require every listed exact tag. Repeat for more tags.
    #[arg(long = "tags-all", value_name = "TAG")]
    all: Vec<String>,
    /// Require at least one of these exact tags. Repeat for more alternatives.
    #[arg(long = "tags-any", value_name = "TAG")]
    any: Vec<String>,
}

#[derive(Debug, Subcommand)]
enum MemoryCommand {
    /// Reconcile one Qdrant project into a private OKF staging directory.
    DeliverOkf {
        #[command(flatten)]
        args: okf::DeliveryArgs,
    },
    /// Preview or reconcile an explicitly approved public OKF projection.
    PublishOkf {
        #[command(flatten)]
        args: okf::PublishArgs,
    },
    /// Print the approval digest of one exact record in a private OKF source.
    PublicationSource {
        id: String,
        #[arg(long)]
        source: PathBuf,
        #[arg(long)]
        project: String,
    },
    /// Export portable concepts from Qdrant to an OKF 0.3 bundle.
    ExportOkf {
        #[command(flatten)]
        args: okf::ExchangeArgs,
        /// Also transfer raw fragments, archived/retracted records and session/task/agent memory.
        #[arg(long)]
        include_history: bool,
    },
    /// Import OKF concepts into Qdrant, preserving existing records and reporting conflicts.
    ImportOkf {
        #[command(flatten)]
        args: okf::ExchangeArgs,
        /// Keep the conflicting record and add the edited form as a linked revision. Repeat per ID.
        #[arg(long = "new-revision", value_name = "CONFLICTING_ID")]
        new_revisions: Vec<String>,
    },
    /// Validate and import allowlisted concepts from a Knowledge Compiler vault.
    CompileOkf {
        #[command(flatten)]
        args: compile_okf::Args,
    },
    /// Compile a Qdrant corpus into OKF v0.3 metadata, deduplicated active state, and curated links.
    CompileCorpus {
        #[command(flatten)]
        args: compile_corpus::Args,
    },
    /// Verify the pinned OKF upstream lockfile against a local candidate specification.
    CheckOkfUpstream {
        #[command(flatten)]
        args: okf_upstream::Args,
    },
    /// Plan or apply idempotent Qdrant v2 schema migrations (payload indexes, mentions -> entity_refs, schema-aware tenant_partition).
    MigrateV2 {
        #[command(flatten)]
        args: migrate_v2::Args,
    },
    Store {
        content: String,
        /// OKF concept type, such as Decision or Runbook.
        #[arg(long = "okf-type", alias = "concept-type")]
        concept_type: Option<String>,
        /// Display title for the concept.
        #[arg(long)]
        title: Option<String>,
        /// Knowledge layer: state, history, or record.
        #[arg(long, value_parser = parse_record_kind)]
        record_kind: Option<aquifer::RecordKind>,
        /// Non-blank evidence reference (required when --record-kind record).
        #[arg(long)]
        evidence_ref: Option<String>,
        /// Record or node ID that this memory supersedes.
        #[arg(long)]
        supersedes_id: Option<String>,
        /// Stable state key for latest-wins supersession tracking.
        #[arg(long)]
        state_key: Option<String>,
        /// Text production mode stored in metadata["artesian.v2.ext"] (extract or verbatim).
        #[arg(long, value_enum)]
        infer_mode: Option<InferModeArg>,
        /// RFC 3339 expiration timestamp stored in metadata["expires_at"].
        #[arg(long)]
        expires_at: Option<String>,
        /// RFC 3339 event start timestamp stored in metadata["event_start"].
        #[arg(long)]
        event_start: Option<String>,
        /// Typed edge as JSON with subject, predicate and object. Repeat for multiple edges.
        #[arg(long = "relation", value_parser = parse_relation)]
        relations: Vec<aquifer::Relation>,
        #[arg(long = "tag")]
        tags: Vec<String>,
        #[arg(long)]
        node_id: Option<String>,
        #[arg(long)]
        source: Option<String>,
        #[arg(long = "author")]
        author_id: Option<String>,
        #[arg(long, value_parser = parse_confidence)]
        confidence: Option<f32>,
        #[arg(long, value_enum)]
        scope: Option<ScopeArg>,
        #[arg(long)]
        agent_id: Option<String>,
        #[arg(long)]
        session_id: Option<String>,
        #[arg(long)]
        task_id: Option<String>,
        #[arg(long)]
        user_id: Option<String>,
        #[arg(long)]
        project: Option<String>,
        /// Override the configured memory collection for this invocation without modifying config files.
        #[arg(long)]
        collection: Option<String>,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
    },
    /// Replace the current text of an exact logical memory.
    Revise {
        #[command(flatten)]
        target: RevisionTargetArgs,
        content: String,
        /// The currently accepted generation ID.
        #[arg(long)]
        expected: String,
        /// Stable operation ID for an identical retry.
        #[arg(long)]
        request_id: String,
        #[arg(long)]
        reason: Option<String>,
    },
    /// Read accepted versions of an exact logical memory.
    History {
        #[command(flatten)]
        target: RevisionTargetArgs,
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },
    Answer {
        question: String,
        #[arg(long, default_value_t = 10)]
        limit: usize,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
    },
    /// List exact stored tags and counts within the project recall scope.
    Tags {
        #[arg(long)]
        project: Option<String>,
        #[arg(long)]
        user_id: Option<String>,
        /// Override the configured memory collection for this invocation without modifying config files.
        #[arg(long)]
        collection: Option<String>,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
    },
    Find {
        query: String,
        #[command(flatten)]
        tags: MemoryTagArgs,
        #[arg(long, default_value_t = 10)]
        limit: usize,
        #[arg(long)]
        node_id: Option<String>,
        #[arg(long, value_enum)]
        scope: Option<ScopeArg>,
        #[arg(long)]
        agent_id: Option<String>,
        #[arg(long)]
        session_id: Option<String>,
        #[arg(long)]
        task_id: Option<String>,
        #[arg(long)]
        user_id: Option<String>,
        #[arg(long)]
        project: Option<String>,
        /// Filter to this exact knowledge layer: state, history, or record.
        #[arg(long, value_parser = parse_record_kind)]
        record_kind: Option<aquifer::RecordKind>,
        /// Filter to records with this exact evidence reference.
        #[arg(long)]
        evidence_ref: Option<String>,
        /// Filter to records superseding this ID.
        #[arg(long)]
        supersedes_id: Option<String>,
        /// Filter to records with this OKF concept type (case-insensitive).
        #[arg(long = "okf-type", alias = "concept-type")]
        okf_type: Option<String>,
        /// Filter to records with this exact state_key metadata value.
        #[arg(long)]
        state_key: Option<String>,
        /// Filter to records with this infer_mode (extract or verbatim).
        #[arg(long, value_enum)]
        infer_mode: Option<InferModeArg>,
        /// Filter to records with this exact expires_at timestamp.
        #[arg(long)]
        expires_at: Option<String>,
        /// Filter to records with this exact event_start timestamp.
        #[arg(long)]
        event_start: Option<String>,
        /// GraphRAG retrieval mode (hybrid, local, global, drift).
        #[arg(long, value_enum, default_value_t = SearchModeArg::Hybrid)]
        mode: SearchModeArg,
        /// Expand results one hop through explicit entity-relation links.
        #[arg(long)]
        expand: bool,
        /// Diversify results with Maximal Marginal Relevance to drop near-duplicates (fetches a
        /// larger pool, then re-ranks to --limit).
        #[arg(long)]
        mmr: bool,
        /// MMR relevance/novelty trade-off in [0,1] (1 = pure relevance). Implies --mmr.
        #[arg(long)]
        mmr_lambda: Option<f32>,
        /// Minimum candidate-pool size before MMR applies. Smaller pools keep relevance order.
        #[arg(long, default_value_t = aquifer::MMR_MIN_CANDIDATES)]
        mmr_min_candidates: usize,
        /// Include Archived records in results (excluded by default).
        #[arg(long, default_value_t = false)]
        include_archived: bool,
        /// Include Retracted records in results (excluded by default).
        #[arg(long, default_value_t = false)]
        include_retracted: bool,
        /// Perform a strictly read-only recall without updating access_count/last_access.
        #[arg(long, default_value_t = false)]
        no_track_access: bool,
        /// Override the configured memory collection for this invocation without modifying config files.
        #[arg(long)]
        collection: Option<String>,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
    },
    /// Mark a recalled memory as actually used downstream.
    MarkUsed {
        node_id: String,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
    },
    /// Add a direct node:<from> -(predicate)-> node:<to> link without re-embedding.
    Link {
        from_node_id: String,
        predicate: String,
        to_node_id: String,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
    },
    /// Update tags on an exact logical memory without changing content or re-embedding.
    Retag {
        #[command(flatten)]
        target: RevisionTargetArgs,
        /// Currently accepted generation ID.
        #[arg(long)]
        expected: String,
        /// Stable operation ID for idempotent retries.
        #[arg(long)]
        request_id: String,
        #[arg(long = "add")]
        add_tags: Vec<String>,
        #[arg(long = "remove")]
        remove_tags: Vec<String>,
        #[arg(long = "set")]
        set_tags: Option<Vec<String>>,
        #[arg(long)]
        reason: Option<String>,
    },
    /// Permanently delete a specific memory node (all chunks/revisions) with a content-free audit log entry.
    Forget {
        node_id: String,
        #[arg(long)]
        reason: String,
        #[arg(long, default_value_t = false)]
        confirm: bool,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
    },
    /// Read-only lint scan for degraded text and tag schema violations on active records.
    Lint {
        #[arg(long)]
        project: Option<String>,
        #[arg(long, default_value_t = 200)]
        limit: usize,
        #[arg(long, default_value_t = false)]
        json: bool,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
    },
    /// Retract a memory without hard-deleting it; emits an auditable supersede record.
    Retract {
        node_id: String,
        #[arg(long)]
        reason: Option<String>,
        #[arg(long)]
        superseded_by: Option<String>,
        #[arg(long, default_value_t = false)]
        confirm: bool,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
    },
    Context {
        query: String,
        #[command(flatten)]
        tags: MemoryTagArgs,
        #[arg(long, default_value_t = 10)]
        limit: usize,
        #[arg(long, default_value_t = 4000)]
        index_chars: usize,
        /// Assemble a goal-scoped packet (goal + invariants + relevant memory) for this goal
        /// instead of a flat index + hit list. Invariants are memories tagged `invariant`.
        #[arg(long)]
        goal: Option<String>,
        /// Expand memory hits one hop through explicit entity-relation links.
        #[arg(long)]
        expand: bool,
        /// Perform a strictly read-only recall without updating access_count/last_access.
        #[arg(long, default_value_t = false)]
        no_track_access: bool,
        #[arg(long)]
        project: Option<String>,
        /// Override the configured memory collection for this invocation without modifying config files.
        #[arg(long)]
        collection: Option<String>,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
    },
    /// Distill raw text into self-contained atomic facts via an LLM (resolve coreferences, anchor
    /// relative dates), optionally storing each as a memory atom. Needs an `[acc.compressor]` or
    /// `[acc.judge]` LLM endpoint (point it at a local Ollama / LM Studio for zero token cost) and
    /// a build with `--features llm`.
    Distill {
        /// Raw text to distill. Omit and pass --file to read from a file instead.
        text: Option<String>,
        #[arg(long)]
        file: Option<PathBuf>,
        /// Reference date for anchoring relative time references (defaults to today).
        #[arg(long)]
        reference_date: Option<String>,
        /// Store each extracted fact as a memory atom (tagged `fact`).
        #[arg(long)]
        store: bool,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
    },
    /// Add records from headwater files to the configured backend. Existing records stay in place.
    Rebuild {
        /// headwater source directory to re-index (defaults to the configured memory root).
        #[arg(long)]
        from: Option<PathBuf>,
        /// Compare the headwater projection with the configured live Qdrant collection without writing.
        #[arg(long)]
        check_coverage: bool,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
    },
    /// Run one ACC commit-loop cycle: recall, qualify-gate, and admit into the bounded
    /// committed context state; print the committed context and the cycle metrics. Defaults
    /// come from the `[acc]` block of artesian.toml; flags override per invocation.
    Commit {
        query: String,
        #[arg(long)]
        budget_tokens: Option<usize>,
        #[arg(long)]
        recall_limit: Option<usize>,
        #[arg(long)]
        min_score: Option<f32>,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
    },
    Anchor {
        #[command(subcommand)]
        command: AnchorCommand,
    },
    /// Commit a curated SKILL memory record with provenance and governance.
    ///
    /// Unlike flat-file skill stores (e.g. Hermes /learn, deepagents Skills), Artesian skill
    /// records carry provenance (`source`), usage signals (`access_count`), and participate in
    /// the normal decay/eviction lifecycle — making them governed, portable, and auditable.
    ///
    /// DISCIPLINE: commit a CURATED skill — clear title, polished body, explicit source paths.
    /// Do not dump raw conversation output; distill it first (`artesian memory distill`).
    ///
    /// Re-learning the same title + body is idempotent (content-hash dedup via `node_id`).
    /// Supplying `--step` stores an ordered guarded procedure for `artesian skill replay`.
    Learn {
        /// Short human-readable title for this skill (used as a stable lookup key in listings).
        title: String,
        /// Inline body text for the skill. May be combined with --from.
        #[arg(long)]
        content: Option<String>,
        /// File path (or URL recorded as provenance) contributing to the skill body.
        /// For local paths the file is read and appended to the body; URLs are recorded as
        /// provenance metadata only (no network fetch in the CLI).
        /// Repeat to combine multiple sources.
        #[arg(long = "from")]
        from: Vec<String>,
        /// Extra tags to attach (the `skill` tag is always present).
        #[arg(long = "tag")]
        tags: Vec<String>,
        /// Add a replayable shell command/action step. Repeat for ordered procedures.
        #[arg(long = "step")]
        steps: Vec<String>,
        /// Attach a precondition check to the preceding --step. Exit 0 means the guard holds.
        #[arg(long = "guard")]
        guards: Vec<String>,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
    },
    /// List learned skills (memories tagged `skill`) with title, usage, provenance, last access.
    ///
    /// Shows both manually learned skills (`artesian learn`) and skills auto-committed by the
    /// autonomous loop on verified goal success.
    Skills {
        /// Sort by usage (access_count descending) rather than the default relevance order.
        #[arg(long)]
        by_usage: bool,
        /// Maximum number of skills to return (default 20).
        #[arg(long, default_value_t = 20)]
        limit: usize,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
    },
    /// Print the temporal profile (facts ordered by time) for a named entity.
    ///
    /// Fetches all records mentioning `entity` (matched case-insensitively against tags and
    /// extracted named entities in content) and prints them oldest-first. Useful for tracing
    /// how knowledge about a specific component, acronym, or concept has evolved over time.
    ///
    /// Examples:
    ///   artesian memory timeline RateLimit
    ///   artesian memory timeline BackgroundJobRetryPolicy --limit 50
    Timeline {
        /// Entity name to look up (a tag, CamelCase identifier, or ALL-CAPS acronym).
        entity: String,
        /// Maximum number of records to display (oldest N after entity filtering).
        #[arg(long, default_value_t = 20)]
        limit: usize,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
    },
    /// Evict memories: soft-archive (default) or hard-delete (--hard) by TTL, LRU, or score.
    ///
    /// Soft-archive sets `state=archived` — records remain stored and retrievable via
    /// `get_node` or `--include-archived`, but are excluded from default `find` results.
    /// Use `--hard` to permanently delete records that are already archived (two-pass safety).
    /// Every archive/delete decision is appended to `~/.artesian/eviction.jsonl`.
    Evict {
        /// Archive records whose last-access (or created_at) is older than N days.
        #[arg(long)]
        ttl_days: Option<f32>,
        /// Archive records with the lowest retrieval strength (bottom 50% by default).
        #[arg(long, default_value_t = false)]
        lru: bool,
        /// Archive records whose decay-adjusted retrieval strength is below this threshold.
        #[arg(long)]
        min_strength: Option<f32>,
        /// After other policies, archive lowest-strength records until at most N Active remain.
        #[arg(long)]
        max_keep: Option<usize>,
        /// Permanently delete already-Archived records (does NOT archive additional records).
        /// Combine with a prior `evict` run that used --ttl-days / --lru.
        #[arg(long, default_value_t = false)]
        hard: bool,
        /// Dry-run: print what would be archived/deleted without changing any data.
        #[arg(long, default_value_t = false)]
        dry_run: bool,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
    },
}

#[derive(Debug, clap::Args)]
struct RevisionTargetArgs {
    node_id: String,
    #[arg(long)]
    project: Option<String>,
    #[arg(long, value_enum)]
    scope: Option<ScopeArg>,
    #[arg(long)]
    agent_id: Option<String>,
    #[arg(long)]
    session_id: Option<String>,
    #[arg(long)]
    task_id: Option<String>,
    #[arg(long)]
    user_id: Option<String>,
    /// Override the configured memory collection for this invocation without modifying config files.
    #[arg(long)]
    collection: Option<String>,
    #[arg(long, default_value = DEFAULT_CONFIG)]
    config: PathBuf,
    #[arg(long, default_value = ".artesian")]
    root: PathBuf,
    #[arg(long, value_enum)]
    backend: Option<BackendArg>,
}

impl RevisionTargetArgs {
    fn resolve(self) -> Result<(aquifer::revision::QualifiedNode, MemoryConfig)> {
        let mut config = memory_config_for_command(&self.config, self.root, self.backend)?;
        apply_collection_override(&mut config, self.collection)?;
        let node = aquifer::revision::QualifiedNode {
            node_id: self.node_id,
            project: Some(effective_project(self.project, &config)),
            scope: self.scope.map(Into::into),
            agent_id: self.agent_id,
            session_id: self.session_id,
            task_id: self.task_id,
            user_id: self.user_id,
        };
        Ok((node, config))
    }
}

#[derive(Debug, Subcommand)]
enum SkillCommand {
    /// Replay a learned skill's guarded procedure.
    Replay {
        /// Skill title to replay.
        title: String,
        /// Print the plan without running guards or step commands. This is the default.
        #[arg(long, conflicts_with = "execute")]
        dry_run: bool,
        /// Execute the guarded replay. Each guard must pass before its step command runs.
        #[arg(long, conflicts_with = "dry_run")]
        execute: bool,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
    },
}

#[derive(Debug, Subcommand)]
enum AnchorCommand {
    Get {
        #[command(flatten)]
        scope: AnchorScopeArgs,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
    },
    Set {
        #[command(flatten)]
        scope: AnchorScopeArgs,
        #[arg(long)]
        current_task: String,
        #[arg(long)]
        next_step: String,
        #[arg(long)]
        plan_pointer: Option<String>,
        #[arg(long = "decision")]
        last_decisions: Vec<String>,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
    },
    Recover {
        #[command(flatten)]
        scope: AnchorScopeArgs,
        #[arg(long, default_value_t = 1_000)]
        budget_tokens: usize,
        #[arg(long, default_value_t = 5)]
        limit: usize,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,
    },
}

#[derive(Debug, clap::Args)]
struct AnchorScopeArgs {
    #[arg(long)]
    project: Option<String>,
    #[arg(long = "session", default_value = "default")]
    session: String,
    #[arg(long, default_value = "main")]
    branch: String,
    #[arg(long, default_value = "default")]
    agent_id: String,
}

impl AnchorScopeArgs {
    fn resolve(
        self,
        default_project: Option<&str>,
    ) -> Result<Option<(aquifer::ResolvedScope, SessionKey)>> {
        let project = self
            .project
            .as_deref()
            .or(default_project)
            .unwrap_or_default();
        let Some(scope) = aquifer::ResolvedScope::for_project(project)? else {
            return Ok(None);
        };
        let key = aquifer::scoped_anchor_key(&scope, &self.session, &self.branch, &self.agent_id)?;
        Ok(Some((scope, key)))
    }
}

#[derive(Debug, Subcommand)]
enum KitCommand {
    /// Initialize the loop memory kit in the memory root: writes vision.md, agents.md, and
    /// kit/index.md so a new session or a different model can load context in one step.
    Init {
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        /// One-line description of the project vision (written to vision.md).
        #[arg(long)]
        vision: Option<String>,
    },
    /// Print the current kit: vision summary + most-recent session anchor.
    Status {
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
    },
    /// Export the kit: a single markdown file (default), or a portable working-context bundle
    /// directory (`--format bundle`) another runtime can import to resume.
    Export {
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = KitFormat::Markdown)]
        format: KitFormat,
    },
    /// Import a portable working-context bundle directory: validate it and print the committed
    /// working context an agent would resume from.
    Import {
        /// Bundle directory written by `kit export --format bundle`.
        input: PathBuf,
        #[arg(long, default_value = ".artesian")]
        root: PathBuf,
    },
    /// Validate a bundle (OCF or native); with `--against <other>`, check schema compatibility for
    /// a resume — the pre-import check the OCF spec describes.
    Validate {
        /// Bundle directory to validate.
        input: PathBuf,
        /// Another bundle whose schema/budget this one must be compatible with to resume into.
        #[arg(long)]
        against: Option<PathBuf>,
    },
}

/// Output shape for `kit export`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum KitFormat {
    /// A single human-readable markdown file (anchors concatenated).
    Markdown,
    /// A portable working-context bundle directory (manifest + snapshot + lifecycle log).
    Bundle,
    /// An Open Cognitive Format (OCF) bundle directory (manifest + schema + snapshot + qualify).
    Ocf,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum BackendArg {
    Files,
    Okf,
    SqliteVec,
    Qdrant,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum HarnessArg {
    Hermes,
    ClaudeCode,
    Codex,
}

impl From<HarnessArg> for aquifer::HarnessKind {
    fn from(value: HarnessArg) -> Self {
        match value {
            HarnessArg::Hermes => Self::Hermes,
            HarnessArg::ClaudeCode => Self::ClaudeCode,
            HarnessArg::Codex => Self::Codex,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum ScopeArg {
    Shared,
    Agent,
    Session,
    Task,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum SearchModeArg {
    Hybrid,
    Local,
    Global,
    Drift,
}

impl From<SearchModeArg> for aquifer::SearchMode {
    fn from(value: SearchModeArg) -> Self {
        match value {
            SearchModeArg::Hybrid => Self::Hybrid,
            SearchModeArg::Local => Self::Local,
            SearchModeArg::Global => Self::Global,
            SearchModeArg::Drift => Self::Drift,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum InferModeArg {
    Extract,
    Verbatim,
}

impl From<InferModeArg> for aquifer::InferMode {
    fn from(value: InferModeArg) -> Self {
        match value {
            InferModeArg::Extract => Self::Extract,
            InferModeArg::Verbatim => Self::Verbatim,
        }
    }
}

impl From<ScopeArg> for MemoryScope {
    fn from(value: ScopeArg) -> Self {
        match value {
            ScopeArg::Shared => Self::Shared,
            ScopeArg::Agent => Self::Agent,
            ScopeArg::Session => Self::Session,
            ScopeArg::Task => Self::Task,
        }
    }
}

impl From<BackendArg> for MemoryBackendKind {
    fn from(value: BackendArg) -> Self {
        match value {
            BackendArg::Files => Self::Files,
            BackendArg::Okf => Self::Okf,
            BackendArg::SqliteVec => Self::SqliteVec,
            BackendArg::Qdrant => Self::Qdrant,
        }
    }
}

/// Normalize an executable basename for multi-call dispatch, stripping `.exe` case-insensitively.
fn normalize_invoked_name(arg0: &std::ffi::OsStr) -> Option<String> {
    let name = std::path::Path::new(arg0).file_name()?.to_string_lossy();
    let stripped =
        if name.len() >= 4 && name.as_bytes()[name.len() - 4..].eq_ignore_ascii_case(b".exe") {
            &name[..name.len() - 4]
        } else {
            &name
        };
    if stripped.eq_ignore_ascii_case("artesian-mcp") {
        Some("artesian-mcp".to_string())
    } else if stripped.eq_ignore_ascii_case("artesiand") {
        Some("artesiand".to_string())
    } else {
        Some(stripped.to_string())
    }
}

/// The basename this binary was invoked as, for multi-call dispatch.
fn invoked_as() -> Option<String> {
    std::env::args_os()
        .next()
        .and_then(|arg0| normalize_invoked_name(&arg0))
}

fn unknown_subcommand_hint(raw_args: &[OsString]) -> Option<&'static str> {
    match raw_args.get(1).and_then(|s| s.to_str()) {
        Some("import" | "index" | "sync") => Some(
            "hint: use `artesian backfill` to index/import existing files, or `artesian onboard` for initial setup",
        ),
        _ => None,
    }
}

fn warn_deprecated_cli_aliases(args: &[OsString]) {
    let arg = |index: usize| args.get(index).and_then(|value| value.to_str());
    match (arg(1), arg(2)) {
        (Some("okf"), _) => {
            eprintln!("warning: `artesian okf` is deprecated; use `artesian headwater`");
        }
        (Some("migrate"), Some("okf-bundle")) => {
            eprintln!(
                "warning: `artesian migrate okf-bundle` is deprecated; use `artesian migrate headwater-bundle`"
            );
        }
        _ => {}
    }
}

static PRELOADED_HOOK_INPUT: std::sync::Mutex<Option<HookInput>> = std::sync::Mutex::new(None);

fn parse_fast_hook_harness(args: &[OsString]) -> Option<&'static str> {
    if args.get(1)?.to_str()? != "hooks" {
        return None;
    }
    let harness = match args.get(2)?.to_str()? {
        "claude" => "claude-code",
        "codex" => "codex",
        "antigravity" => "antigravity",
        _ => return None,
    };
    if args.get(3)?.to_str()? != "prompt-submit" {
        return None;
    }
    let mut seen_config = false;
    let mut seen_root = false;
    let mut seen_backend = false;
    let mut i = 4;
    while i < args.len() {
        match args[i].to_str()? {
            "--config" => {
                let value = args.get(i + 1)?.to_str()?;
                if seen_config || value.is_empty() || value.starts_with('-') {
                    return None;
                }
                seen_config = true;
                i += 2;
            }
            "--root" => {
                let value = args.get(i + 1)?.to_str()?;
                if seen_root || value.is_empty() || value.starts_with('-') {
                    return None;
                }
                seen_root = true;
                i += 2;
            }
            "--backend" => {
                if seen_backend || i + 1 >= args.len() {
                    return None;
                }
                match args[i + 1].to_str()? {
                    "files" | "okf" | "sqlite-vec" | "qdrant" => {}
                    _ => return None,
                }
                seen_backend = true;
                i += 2;
            }
            _ => return None,
        }
    }
    Some(harness)
}

fn try_fast_prompt_submit_skip(raw_args: &[OsString]) -> Result<bool> {
    let Some(harness_name) = parse_fast_hook_harness(raw_args) else {
        return Ok(false);
    };
    let started = std::time::Instant::now();
    let input = read_hook_input().unwrap_or_default();
    let should_skip =
        should_debounce_pre_invocation(harness_name, &input) || is_subagent_input(&input) || {
            let raw_prompt = input.last_user_input.as_deref().unwrap_or("");
            let cleaned = hook_filters::strip_host_prompt_wrappers(raw_prompt);
            cleaned.is_empty()
                || hook_filters::is_trivial_ack(&cleaned)
                || hook_filters::is_non_anchor_prompt(&cleaned)
        };
    if should_skip {
        record_hook_telemetry(
            harness_name,
            "prompt-submit",
            None,
            false,
            true,
            hook_elapsed_ms(started),
        );
        println!("{{}}");
        return Ok(true);
    }
    if let Ok(mut slot) = PRELOADED_HOOK_INPUT.lock() {
        *slot = Some(input);
    }
    Ok(false)
}

fn main() -> Result<()> {
    #[cfg(unix)]
    if std::env::args_os()
        .skip(1)
        .eq([std::ffi::OsStr::new(aquifer::INFERENCE_WORKER_ARG)])
    {
        return Ok(aquifer::run_inference_worker(headgate::count_tokens)?);
    }
    let raw_args: Vec<OsString> = std::env::args_os().collect();
    if !matches!(invoked_as().as_deref(), Some("artesian-mcp" | "artesiand"))
        && try_fast_prompt_submit_skip(&raw_args)?
    {
        return Ok(());
    }
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?
        .block_on(async_main(raw_args))
}

async fn async_main(raw_args: Vec<OsString>) -> Result<()> {
    aquifer::enable_shared_inference();
    // Multi-call binary: a single executable installed once and symlinked, so the MCP server and
    // the daemon don't each ship a second copy of the runtime (and ONNX Runtime).
    match invoked_as().as_deref() {
        Some("artesian-mcp") => return artesian_mcp::cli::run().await,
        Some("artesiand") => return artesiand::run().await,
        _ => {}
    }
    warn_deprecated_cli_aliases(&raw_args);
    let cli = match Cli::try_parse_from(raw_args.clone()) {
        Ok(cli) => cli,
        Err(err) => {
            let _ = err.print();
            if err.kind() == clap::error::ErrorKind::InvalidSubcommand
                && let Some(hint) = unknown_subcommand_hint(&raw_args)
            {
                eprintln!("{hint}");
            }
            std::process::exit(err.exit_code());
        }
    };
    match cli.command {
        Command::Init {
            memory_root,
            project,
            projects,
            backend,
            collection,
            qdrant_url,
            qdrant_rest_url,
            qdrant_api_key_env,
            qdrant_api_key_file,
            non_interactive,
            register_mcp,
            no_register_mcp,
            claude_desktop,
            force,
        } => {
            let explicit_project = project.is_some();
            let project = project_or_shared(project);
            let projects = normalize_known_projects(projects, &project);
            let memory_root = project_memory_root(memory_root, None);
            let collection = project_collection(collection, None);
            init(
                InitOptions {
                    config_path: PathBuf::from(DEFAULT_CONFIG),
                    memory_root,
                    backend,
                    force_edge: false,
                    collection,
                    project,
                    explicit_project,
                    projects,
                    qdrant_url,
                    qdrant_rest_url,
                    qdrant_api_key_env,
                    qdrant_api_key_file,
                    register_mcp: register_mcp && !no_register_mcp,
                    mcp_harnesses: None,
                    write_routing_snippets: true,
                    tracker: None,
                    claude_desktop,
                    force,
                },
                non_interactive,
            )
            .await
        }
        Command::Upkeep {
            command,
            collection,
            project,
            dry_run,
            force,
            json,
            config,
            root,
            backend,
        } => {
            if let Some(sub) = command {
                upkeep_subcommand(sub).await
            } else {
                upkeep_command(UpkeepCommandArgs {
                    collection,
                    project,
                    dry_run,
                    force,
                    as_json: json,
                    config_path: config,
                    root,
                    backend_override: backend,
                })
                .await
            }
        }
        Command::Spawn {
            role,
            agent,
            args,
            model,
            timeout_seconds,
        } => spawn(&role, &agent, args, model, timeout_seconds).await,
        Command::Agents { command } => agents(command).await,
        Command::Hooks { command } => hooks(command).await,
        Command::Run {
            config,
            root,
            dry_run,
            once,
        }
        | Command::Orchestrate {
            config,
            root,
            dry_run,
            once,
        } => run_orchestrator(config, root, dry_run, once).await,
        Command::Runs { root, command } => match command {
            Some(RunsCommand::Watch {
                run_id,
                root: watch_root,
            }) => runs::watch(&runs_root(watch_root.or(root))?, run_id.as_deref()).await,
            None => runs::list(&runs_root(root)?),
        },
        Command::Watch { run_id, root } => runs::watch(&runs_root(root)?, run_id.as_deref()).await,
        Command::Memory { command } => memory(command, &raw_args).await,
        Command::Qualify {
            candidate,
            goal,
            json,
            config,
            root,
            backend,
        } => qualify(candidate, goal, json, config, root, backend).await,
        Command::Skill { command } => skill(command).await,
        Command::Handoff {
            session_id,
            user_id,
            task_id,
            config,
            root,
            backend,
        } => handoff(session_id, user_id, task_id, config, root, backend).await,
        Command::Session { command } => session(command).await,
        Command::Task { command } => task(command).await,
        Command::Team { command } => team(command).await,
        Command::Projects {
            config,
            root,
            backend,
        } => projects(config, root, backend).await,
        Command::Backfill {
            directory,
            config,
            root,
            backend,
            user_id,
            project,
            no_link,
            consolidate,
        } => {
            backfill(
                directory,
                config,
                root,
                backend,
                BackfillRunOptions {
                    user_id,
                    project,
                    no_link,
                    run_consolidate: consolidate,
                },
            )
            .await
        }
        Command::ImportHarness {
            harness,
            path,
            project,
            config,
            root,
            backend,
            user_id,
        } => import_harness_command(harness, path, project, config, root, backend, user_id).await,
        Command::Onboard {
            project_or_directory,
            directory,
            default_project,
            projects,
            backend,
            memory_root,
            collection,
            qdrant_url,
            qdrant_rest_url,
            qdrant_api_key_env,
            qdrant_api_key_file,
            user_id,
            config,
            no_link,
            consolidate,
            guided,
            storage,
            harness,
            onboard_mode,
            splice,
            tracker,
            autonomy,
            dry_run,
        } => {
            let wizard_requested = guided
                || storage.is_some()
                || harness.is_some()
                || onboard_mode.is_some()
                || splice.is_some()
                || tracker.is_some()
                || autonomy.is_some()
                || dry_run;
            let implicit_preview = !wizard_requested && project_or_directory.is_none();
            if implicit_preview {
                eprintln!(
                    "note: no target specified; running non-destructive guided preview (`artesian onboard --guided --dry-run`). Pass --guided to apply or <PROJECT_OR_DIRECTORY> to onboard a repo."
                );
            }
            if wizard_requested || implicit_preview {
                let raw_target = project_or_directory.unwrap_or_else(|| ".".to_string());
                let target = onboard_target(raw_target, directory, default_project);
                let cfg = onboard_wizard::resolve_wizard_config(onboard_wizard::WizardInputs {
                    project: target.project.clone(),
                    directory: target.directory.clone(),
                    guided: guided || implicit_preview,
                    storage,
                    harness,
                    branch: onboard_mode,
                    splice,
                    tracker,
                    autonomy,
                    dry_run: dry_run || implicit_preview,
                })?;
                // Pre-validate the actual config merge BEFORE any wizard splice_files side effects
                // and during --dry-run whenever an existing config exists at the resolved path.
                let prevalidated_opts = match cfg.branch {
                    onboard_wizard::OnboardBranch::New
                    | onboard_wizard::OnboardBranch::Brownfield
                    | onboard_wizard::OnboardBranch::Ci => {
                        let resolved_projects =
                            normalize_known_projects(projects.clone(), &cfg.project);
                        let resolved_memory_root = project_memory_root(memory_root.clone(), None);
                        let resolved_collection = project_collection(collection.clone(), None);
                        let (
                            effective_backend,
                            effective_qdrant_url,
                            effective_qdrant_rest_url,
                            force_edge,
                        ) = resolve_onboard_storage_options(
                            cfg.storage,
                            qdrant_url.clone(),
                            qdrant_rest_url.clone(),
                        );
                        let existing_raw = if config.exists() {
                            Some(fs::read_to_string(&config).with_context(|| {
                                format!("read existing config {}", config.display())
                            })?)
                        } else {
                            None
                        };
                        if !cfg.dry_run || existing_raw.is_some() {
                            let candidate = build_candidate_onboard_config(
                                effective_backend,
                                &resolved_memory_root,
                                resolved_collection.clone(),
                                &cfg.project,
                                force_edge,
                                effective_qdrant_url.clone(),
                                effective_qdrant_rest_url.clone(),
                                &qdrant_api_key_env,
                                qdrant_api_key_file.clone(),
                            );
                            merge_config_toml(
                                &config,
                                existing_raw.as_deref(),
                                &candidate,
                                force_edge,
                                Some(cfg.tracker),
                                &cfg.project,
                            )?;
                        }
                        Some((
                            resolved_projects,
                            resolved_memory_root,
                            resolved_collection,
                            effective_backend,
                            effective_qdrant_url,
                            effective_qdrant_rest_url,
                            force_edge,
                        ))
                    }
                    onboard_wizard::OnboardBranch::Existing => {
                        if cfg.dry_run && config.exists() {
                            let raw = fs::read_to_string(&config).with_context(|| {
                                format!("read existing config {}", config.display())
                            })?;
                            ArtesianConfig::from_toml_validated(&raw).map_err(|e| {
                                anyhow::anyhow!(
                                    "existing config {} is invalid: {e}",
                                    config.display()
                                )
                            })?;
                        }
                        None
                    }
                    onboard_wizard::OnboardBranch::Migrate => None,
                };
                let report = onboard_wizard::run_wizard(&cfg)?;
                println!("{report}");
                if !cfg.dry_run {
                    match cfg.branch {
                        onboard_wizard::OnboardBranch::Migrate => {
                            // Strictly read-only inventory (already printed above).
                        }
                        onboard_wizard::OnboardBranch::Existing => {
                            attach_existing_config(&config, &cfg.project, &cfg.directory)?;
                        }
                        onboard_wizard::OnboardBranch::New
                        | onboard_wizard::OnboardBranch::Brownfield
                        | onboard_wizard::OnboardBranch::Ci => {
                            let (
                                projects,
                                memory_root,
                                collection,
                                effective_backend,
                                effective_qdrant_url,
                                effective_qdrant_rest_url,
                                force_edge,
                            ) = prevalidated_opts
                                .expect("prevalidated opts set for New/Brownfield/Ci");
                            let register_mcp = !cfg.harnesses.is_empty();
                            let mcp_harnesses = Some(cfg.harnesses.clone());
                            let write_routing_snippets =
                                should_write_routing_snippets(&cfg.harnesses, &cfg.splice_targets);
                            onboard(
                                cfg.project.clone(),
                                cfg.directory,
                                InitOptions {
                                    config_path: config.clone(),
                                    memory_root,
                                    backend: effective_backend,
                                    force_edge,
                                    collection,
                                    qdrant_url: effective_qdrant_url,
                                    qdrant_rest_url: effective_qdrant_rest_url,
                                    qdrant_api_key_env,
                                    qdrant_api_key_file,
                                    register_mcp,
                                    mcp_harnesses,
                                    write_routing_snippets,
                                    tracker: Some(cfg.tracker),
                                    claude_desktop: false,
                                    force: false,
                                    project: cfg.project,
                                    explicit_project: true,
                                    projects,
                                },
                                config,
                                user_id,
                                no_link,
                                consolidate,
                            )
                            .await?;
                        }
                    }
                }
                Ok(())
            } else {
                let project_or_directory = project_or_directory
                    .expect("bare onboard without target handled as implicit preview");
                let target = onboard_target(project_or_directory, directory, default_project);
                let projects = normalize_known_projects(projects, &target.project);
                let memory_root = project_memory_root(memory_root, None);
                let collection = project_collection(collection, None);
                onboard(
                    target.project.clone(),
                    target.directory,
                    InitOptions {
                        config_path: config.clone(),
                        memory_root,
                        backend,
                        force_edge: false,
                        collection,
                        qdrant_url,
                        qdrant_rest_url,
                        qdrant_api_key_env,
                        qdrant_api_key_file,
                        register_mcp: true,
                        mcp_harnesses: None,
                        write_routing_snippets: true,
                        tracker: None,
                        claude_desktop: false,
                        force: false,
                        project: target.project,
                        explicit_project: true,
                        projects,
                    },
                    config,
                    user_id,
                    no_link,
                    consolidate,
                )
                .await
            }
        }
        Command::Consolidate {
            config,
            root,
            allow_llm,
            apply,
        } => consolidate(config, root, allow_llm, apply).await,
        Command::Dream {
            config,
            root,
            collection,
            out,
            diary,
            admit_threshold,
            similarity_threshold,
        } => {
            arm_dream_watchdog();
            dream_command(
                config,
                root,
                collection,
                out,
                diary,
                admit_threshold,
                similarity_threshold,
            )
            .await
        }
        Command::Migrate { command } => match command {
            MigrateCommand::HeadwaterBundle {
                headwater_root,
                config,
                new_collection,
                retention_days,
            } => migrate_headwater(headwater_root, config, new_collection, retention_days).await,
            MigrateCommand::Rechunk { config } => migrate_rechunk(config).await,
        },
        Command::Snapshot {
            config,
            output_dir,
            collection,
        } => snapshot(config, output_dir, collection).await,
        Command::Headwater { command } => headwater(command),
        Command::Kit { command } => kit(command).await,
        Command::Perf {
            config,
            root,
            budget_tokens,
        } => perf(config, root, budget_tokens).await,
        Command::Tokens {
            json,
            since,
            by_op,
            v2,
        } => tokens_command(json, since, by_op, v2),
        Command::Quota { json } => quota_command(json),
        Command::Loop {
            goal,
            worker_cmd,
            max_turns,
            max_wall_secs,
            poll,
            no_learn,
            max_remediation_attempts,
            quota_warn_pct,
            checkpoint_on_quota,
            root,
            config,
        } => {
            run_loop(LoopCliOptions {
                goal,
                worker_cmd,
                max_turns,
                max_wall_secs,
                poll,
                learn: !no_learn,
                max_remediation_attempts,
                quota_warn_pct,
                checkpoint_on_quota,
                root,
                config,
            })
            .await
        }
        Command::Replicate {
            from_url,
            to_url,
            from_key,
            to_key,
            collection,
            to_collection,
            status,
            full,
            incremental: _,
            prune,
            batch,
        } => {
            run_replicate(
                from_url,
                to_url,
                from_key,
                to_key,
                collection,
                to_collection,
                status,
                full,
                prune,
                batch,
            )
            .await
        }
        Command::Doctor {
            config,
            root,
            backend,
            mcp,
        } => doctor(config, root, backend, mcp).await,
        Command::Update {
            restart_stale: _,
            no_restart_stale,
            report_only,
            skip_brew,
        } => update::update(!no_restart_stale, report_only, skip_brew),
        Command::Mcp { args } => {
            artesian_mcp::cli::run_with_args(
                std::iter::once(OsString::from("artesian-mcp")).chain(args),
            )
            .await
        }
    }
}

// LoopCommands, LoopCommandFuture, LoopRunOptions are imported from flume::loop_core above.

fn runs_root(root: Option<PathBuf>) -> Result<PathBuf> {
    root.map_or_else(loop_run_log_dir, Ok)
}

struct ShellLoopCommands;

impl LoopCommands for ShellLoopCommands {
    fn run_worker<'a>(
        &'a mut self,
        cmd: &'a str,
        env: Vec<(String, String)>,
        timeout: Option<Duration>,
    ) -> LoopCommandFuture<'a, bool> {
        Box::pin(async move {
            let (success, _) = run_shell_capture_with_env(cmd, env, timeout).await?;
            Ok(success)
        })
    }

    fn verify_goal<'a>(
        &'a mut self,
        cmd: &'a str,
        timeout: Option<Duration>,
    ) -> LoopCommandFuture<'a, (bool, String)> {
        Box::pin(async move { run_shell_capture_with_env(cmd, Vec::new(), timeout).await })
    }
}

/// Run a shell command with extra environment variables, capturing combined stdout+stderr so a
/// failing verifier's detail can be surfaced as the next turn's "last failed check". `kill_on_drop`
/// keeps wall-clock caps from leaving a hung child behind when timeout aborts the future.
async fn run_shell_capture_with_env(
    cmd: &str,
    env: Vec<(String, String)>,
    timeout: Option<Duration>,
) -> Result<(bool, String)> {
    let mut command = TokioCommand::new("sh");
    command
        .arg("-c")
        .arg(cmd)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    for (key, value) in env {
        command.env(key, value);
    }
    let output = match timeout {
        Some(timeout) => tokio::time::timeout(timeout, command.output())
            .await
            .with_context(|| {
                format!("loop exceeded wall-clock budget while running command: {cmd}")
            })?
            .with_context(|| format!("run command: {cmd}"))?,
        None => command
            .output()
            .await
            .with_context(|| format!("run command: {cmd}"))?,
    };
    let mut text = String::from_utf8_lossy(&output.stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(&output.stderr));
    Ok((output.status.success(), text.trim().to_string()))
}

struct LoopCliOptions {
    goal: String,
    worker_cmd: Option<String>,
    max_turns: u32,
    max_wall_secs: Option<u64>,
    poll: bool,
    learn: bool,
    max_remediation_attempts: u32,
    quota_warn_pct: f64,
    checkpoint_on_quota: bool,
    root: PathBuf,
    config: PathBuf,
}

async fn run_loop(options: LoopCliOptions) -> Result<()> {
    // Use the project's configured memory backend when present; otherwise a local files backend
    // under the loop root. Recall/commit degrade to a no-op if the backend cannot be opened.
    // No-config fallback: a files backend rooted at `--root`, the same memory root the other
    // `memory` subcommands use for that root, so invariants stored via `memory store` are visible.
    let memory_config = load_config(&options.config)
        .map(|cfg| cfg.memory)
        .unwrap_or_else(|_| {
            ArtesianConfig::memory_files(options.root.display().to_string(), Vec::new()).memory
        });
    let anchor_store = if memory_config.backend == MemoryBackendKind::Okf {
        open_anchor_store(&memory_config)
    } else {
        AnchorAnchorStore::new(&options.root)
    };
    let backend = match open_memory_backend(&memory_config) {
        Ok(backend) => Some(backend),
        Err(error) => {
            eprintln!("  note: memory recall/commit disabled ({error})");
            None
        }
    };
    let run_options = LoopRunOptions {
        goal: options.goal,
        worker_cmd: options.worker_cmd,
        max_turns: options.max_turns,
        max_wall: options.max_wall_secs.map(Duration::from_secs),
        poll: options.poll,
        learn: options.learn,
        run_id: loop_run_id(),
        run_log_dir: loop_run_log_dir()?,
        stop_file: loop_stop_file()?,
        collection: memory_config.collection.clone(),
        track_savings: memory_config.track_savings,
        max_remediation_attempts: options.max_remediation_attempts,
        cancel: Default::default(),
        on_progress: None,
        quota: QuotaLoopConfig {
            warn_pct: options.quota_warn_pct,
            checkpoint_on_quota: options.checkpoint_on_quota,
            ..QuotaLoopConfig::default()
        },
    };
    let mut commands = ShellLoopCommands;
    let report = run_loop_core(
        run_options,
        backend.as_deref(),
        &anchor_store,
        &mut commands,
    )
    .await?;
    if report.outcome != "success" {
        bail!("{}", report.why_stopped);
    }
    Ok(())
}

/// Distill raw text into self-contained atomic facts via an LLM, optionally storing each as an atom.
#[cfg(feature = "llm")]
#[allow(clippy::too_many_arguments)]
async fn distill(
    text: Option<String>,
    file: Option<PathBuf>,
    reference_date: Option<String>,
    store: bool,
    config: PathBuf,
    root: PathBuf,
    backend: Option<BackendArg>,
) -> Result<()> {
    let raw = match (text, file) {
        (Some(text), _) => text,
        (None, Some(file)) => {
            fs::read_to_string(&file).with_context(|| format!("read {}", file.display()))?
        }
        (None, None) => bail!("provide text to distill, or --file <path>"),
    };
    let acc = load_config(&config)
        .map(|loaded| loaded.acc)
        .unwrap_or_default();
    let llm = acc
        .compressor
        .as_ref()
        .or(acc.judge.as_ref())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "distill needs an LLM endpoint; configure [acc.compressor] or [acc.judge] in {}",
                config.display()
            )
        })?;
    let client = headgate::llm_client_from_config(llm)?;
    let reference_date =
        reference_date.unwrap_or_else(|| chrono::Utc::now().format("%Y-%m-%d").to_string());
    let facts = headgate::extract_atomic_facts(client.as_ref(), &raw, &reference_date).await?;
    if facts.is_empty() {
        println!("(no durable facts extracted)");
        return Ok(());
    }
    for (index, fact) in facts.iter().enumerate() {
        println!("{}. {fact}", index + 1);
    }
    if store {
        let memory_config = memory_config_for_command(&config, root, backend)?;
        let backend = open_memory_backend(&memory_config)?;
        let mut stored = 0usize;
        for fact in &facts {
            let mut memory = StoreMemory::atom(fact.clone());
            memory.tags = vec!["fact".to_string()];
            if backend.store(memory).await.is_ok() {
                stored += 1;
            }
        }
        println!("\nstored {stored} fact atom(s)");
    }
    Ok(())
}

/// `memory distill` is unavailable without the LLM layer compiled in.
#[cfg(not(feature = "llm"))]
#[allow(clippy::too_many_arguments)]
async fn distill(
    _text: Option<String>,
    _file: Option<PathBuf>,
    _reference_date: Option<String>,
    _store: bool,
    _config: PathBuf,
    _root: PathBuf,
    _backend: Option<BackendArg>,
) -> Result<()> {
    bail!("`memory distill` requires the `llm` feature; rebuild with --features llm")
}

/// Replicate a Qdrant collection from one endpoint to another (scroll + upsert; merges by id).
#[cfg(feature = "qdrant")]
#[allow(clippy::too_many_arguments)]
async fn run_replicate(
    from_url: String,
    to_url: String,
    from_key: Option<String>,
    to_key: Option<String>,
    collection: String,
    to_collection: Option<String>,
    status: bool,
    full: bool,
    prune: bool,
    batch: u32,
) -> Result<()> {
    use aquifer::{
        QdrantVectorStore, QdrantVectorStoreConfig, replicate_collection,
        replicate_collection_incremental,
    };
    let target_collection = to_collection.unwrap_or_else(|| collection.clone());
    let mut from_cfg = QdrantVectorStoreConfig::new(from_url);
    from_cfg.api_key = from_key;
    let mut to_cfg = QdrantVectorStoreConfig::new(to_url);
    to_cfg.api_key = to_key;
    let source =
        QdrantVectorStore::connect(from_cfg).map_err(|error| anyhow::anyhow!("source: {error}"))?;
    let target =
        QdrantVectorStore::connect(to_cfg).map_err(|error| anyhow::anyhow!("target: {error}"))?;
    source
        .client()
        .health_check()
        .await
        .map_err(|error| anyhow::anyhow!("source unreachable: {error}"))?;
    target
        .client()
        .health_check()
        .await
        .map_err(|error| anyhow::anyhow!("target unreachable: {error}"))?;
    if status {
        println!("both Qdrant endpoints reachable; collection = {collection}");
        return Ok(());
    }
    if full {
        let copied = replicate_collection(&source, &target, &collection, &target_collection, batch)
            .await
            .map_err(|error| anyhow::anyhow!("replicate (full): {error}"))?;
        println!("replicated {copied} points (full): {collection} -> {target_collection}");
    } else {
        let report = replicate_collection_incremental(
            &source,
            &target,
            &collection,
            &target_collection,
            prune,
            batch,
        )
        .await
        .map_err(|error| anyhow::anyhow!("replicate (incremental): {error}"))?;
        println!(
            "replicated incremental: upserted={} deleted={} unchanged={} ({collection} -> {target_collection})",
            report.upserted, report.deleted, report.unchanged,
        );
    }
    Ok(())
}

/// Replicate is unavailable without the Qdrant backend compiled in.
#[cfg(not(feature = "qdrant"))]
#[allow(clippy::too_many_arguments)]
async fn run_replicate(
    _from_url: String,
    _to_url: String,
    _from_key: Option<String>,
    _to_key: Option<String>,
    _collection: String,
    _to_collection: Option<String>,
    _status: bool,
    _full: bool,
    _prune: bool,
    _batch: u32,
) -> Result<()> {
    bail!("`replicate` requires the `qdrant` feature; rebuild with --features qdrant")
}

/// Whether `path` contains `needle` (a cheap "is this registered?" check for config files).
fn file_mentions(path: &Path, needle: &str) -> bool {
    fs::read_to_string(path)
        .map(|text| text.contains(needle))
        .unwrap_or(false)
}

/// Which agent surfaces have the `artesian-memory` MCP server registered.
pub(crate) fn mcp_registration_status() -> Vec<(&'static str, bool)> {
    let claude_user = home_dir().ok().map(|home| home.join(".claude.json"));
    let codex = home_dir()
        .ok()
        .map(|home| home.join(".codex").join("config.toml"));
    let zed = zed_settings_path().ok();
    vec![
        (
            "Claude Code (project .mcp.json)",
            file_mentions(Path::new(".mcp.json"), MCP_SERVER_NAME),
        ),
        (
            "Claude Code (user ~/.claude.json)",
            claude_user.is_some_and(|path| file_mentions(&path, MCP_SERVER_NAME)),
        ),
        (
            "Codex",
            codex.is_some_and(|path| file_mentions(&path, MCP_SERVER_NAME)),
        ),
        (
            "Zed",
            zed.is_some_and(|path| file_mentions(&path, MCP_SERVER_NAME)),
        ),
        (
            mcp_doctor::ANTIGRAVITY_LABEL,
            home_dir().is_ok_and(|home| {
                file_mentions(
                    &home
                        .join(mcp_doctor::ANTIGRAVITY_CONFIG_DIR)
                        .join("mcp_config.json"),
                    MCP_SERVER_NAME,
                )
            }),
        ),
    ]
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DoctorDiagnostic {
    summary: String,
    fix: String,
}

fn qdrant_backend_diagnostic(config: &MemoryConfig, error_text: &str) -> Option<DoctorDiagnostic> {
    qdrant_backend_diagnostic_with_key_state(
        config,
        error_text,
        config.resolve_qdrant_api_key().is_some(),
    )
}

fn qdrant_backend_diagnostic_with_key_state(
    config: &MemoryConfig,
    error_text: &str,
    api_key_set: bool,
) -> Option<DoctorDiagnostic> {
    if config.backend != MemoryBackendKind::Qdrant {
        return None;
    }
    if qdrant_error_looks_auth(error_text) {
        let env_name = qdrant_api_key_env_name(config);
        let key_state = if api_key_set {
            "Qdrant rejected the configured API key"
        } else {
            "the API key is not set"
        };
        return Some(DoctorDiagnostic {
            summary: format!(
                "Qdrant authentication failed — {key_state}. The key env for this config is `{env_name}` (from qdrant_api_key_env)."
            ),
            fix: qdrant_api_key_fix(config),
        });
    }
    if qdrant_error_looks_connection(error_text) || error_text.contains("backend error:") {
        return Some(DoctorDiagnostic {
            summary: format!("Qdrant backend failed — {error_text}"),
            fix: "check qdrant_url/qdrant_rest_url, the configured API key, and that the Qdrant server is reachable".to_string(),
        });
    }
    None
}

fn qdrant_error_looks_auth(error_text: &str) -> bool {
    let lower = error_text.to_ascii_lowercase();
    lower.contains("unauthenticated")
        || lower.contains("unauthorized")
        || lower.contains("forbidden")
        || lower.contains("401")
        || lower.contains("403")
        || lower.contains("api key")
}

fn qdrant_error_looks_connection(error_text: &str) -> bool {
    let lower = error_text.to_ascii_lowercase();
    lower.contains("connection refused")
        || lower.contains("failed to connect")
        || lower.contains("tcp connect")
        || lower.contains("timeout")
        || lower.contains("deadline")
        || lower.contains("unavailable")
        || lower.contains("transport error")
        || lower.contains("qdrant grpc preflight failed")
        || lower.contains("qdrant rest preflight failed")
}

fn qdrant_api_key_env_name(config: &MemoryConfig) -> &str {
    config
        .qdrant_api_key_env
        .as_deref()
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .unwrap_or("QDRANT_API_KEY")
}

fn qdrant_api_key_config_warnings(config: &MemoryConfig) -> Vec<String> {
    if config.backend != MemoryBackendKind::Qdrant {
        return Vec::new();
    }
    let mut warnings = Vec::new();
    let has_env = config
        .qdrant_api_key_env
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty());
    let key_file = config
        .qdrant_api_key_file
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    match key_file {
        None if has_env => warnings.push(
            "qdrant_api_key_env is set without qdrant_api_key_file; GUI/plugin launchers (Claude/Codex/AGY) do not inherit shell rc exports — store the key in a chmod 0600 file such as ~/.config/artesian/qdrant.env and set qdrant_api_key_file"
                .to_string(),
        ),
        Some(file) => {
            let file_name = Path::new(file)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("");
            if matches!(
                file_name,
                ".zshrc" | ".bashrc" | ".zprofile" | ".bash_profile" | ".profile"
            ) {
                warnings.push(format!(
                    "qdrant_api_key_file points to shell rc file `{file}`; move the key into a dedicated chmod 0600 file such as ~/.config/artesian/qdrant.env"
                ));
            }
        }
        None => {}
    }
    warnings
}

fn qdrant_api_key_fix(config: &MemoryConfig) -> String {
    let env_name = qdrant_api_key_env_name(config);
    if let Some(file) = config
        .qdrant_api_key_file
        .as_deref()
        .map(str::trim)
        .filter(|file| !file.is_empty())
    {
        format!(
            "export `{env_name}`, or make `qdrant_api_key_file = \"{file}\"` readable and contain `{env_name}=...`"
        )
    } else {
        format!("export `{env_name}`, or set `qdrant_api_key_file` in artesian.toml")
    }
}

#[cfg(feature = "qdrant")]
async fn doctor_qdrant(config: &MemoryConfig) -> usize {
    let qdrant = match runtime::qdrant_config_from(config) {
        Ok(config) => config,
        Err(error) => {
            println!("  qdrant:  misconfigured — {error}");
            return 1;
        }
    };
    let probe = match aquifer::preflight_qdrant_collection(qdrant.clone(), &config.collection).await
    {
        Ok(probe) => probe,
        Err(error) => {
            println!("  qdrant:  ERROR — {error}");
            return 1;
        }
    };
    let problems = report_qdrant_endpoints(probe.endpoints);
    let Some(collection_exists) = report_qdrant_access(probe.collection_exists) else {
        return problems + 1;
    };
    let memory = runtime::probe_qdrant_memory(config, qdrant, collection_exists).await;
    if matches!(memory, Ok((true, false))) {
        println!(
            "  embedding:  stored metadata is absent; the collection's embedding model could not be verified"
        );
    }
    problems + report_memory_probe(config, memory.map(|(has_entries, _)| has_entries))
}

#[cfg(feature = "qdrant")]
fn report_qdrant_endpoints(probe: aquifer::MemoryResult<aquifer::QdrantPreflightReport>) -> usize {
    let mut problems = 0;
    match probe {
        Ok(report) => println!(
            "  qdrant:  reachable (gRPC {}, REST {})",
            report.grpc_url, report.rest_status
        ),
        Err(error) => {
            problems += 1;
            println!("  qdrant:  ERROR — {error}");
            println!("           settings: qdrant_url (gRPC), qdrant_rest_url (REST)");
        }
    }
    problems
}

#[cfg(feature = "qdrant")]
fn report_qdrant_access(result: aquifer::MemoryResult<bool>) -> Option<bool> {
    let collection_exists = match result {
        Ok(exists) => exists,
        Err(error) => {
            println!("  qdrant access:  ERROR — {error}");
            println!(
                "           fix: check reachability and read permissions for this gRPC collection"
            );
            return None;
        }
    };
    if collection_exists {
        println!("  qdrant access:  collection check permitted (gRPC)");
    } else {
        println!("  qdrant access:  collection check permitted (gRPC); collection is absent");
    }
    Some(collection_exists)
}

#[cfg(feature = "qdrant")]
async fn doctor_qdrant_collections(
    config: &MemoryConfig,
    entries: &[ResolvedCollectionConfig],
) -> usize {
    use aquifer::VectorStore as _;

    let qdrant = match runtime::qdrant_config_from(config) {
        Ok(config) => config,
        Err(error) => {
            println!("  qdrant:  misconfigured — {error}");
            return 1;
        }
    };
    let mut problems = report_qdrant_endpoints(aquifer::preflight_qdrant(qdrant.clone()).await);
    let store = match aquifer::QdrantVectorStore::connect(qdrant) {
        Ok(store) => store,
        Err(error) => {
            println!("  qdrant:  ERROR — {error}");
            return problems + 1;
        }
    };
    for entry in entries {
        report_collection_config(entry, "configured");
        let exists = report_qdrant_access(store.collection_present(&entry.name).await);
        match exists {
            Some(true) => {
                let slot_config = config.for_collection(entry);
                let probe = runtime::probe_existing_qdrant_memory(&slot_config, &store).await;
                match probe {
                    Ok((_, true)) => println!("  embedding:  stored metadata is compatible"),
                    Ok((_, false)) => println!(
                        "  embedding:  stored metadata is absent; the collection's embedding model could not be verified"
                    ),
                    Err(_) => {}
                }
                problems +=
                    report_memory_probe(&slot_config, probe.map(|(has_entries, _)| has_entries));
            }
            Some(false) => {
                println!("  memory:  ERROR — configured collection does not exist");
                problems += 1;
            }
            None => problems += 1,
        }
    }
    if config.collections_discovery.enabled {
        let discovery = &config.collections_discovery;
        let exclude = if discovery.exclude.is_empty() {
            "none".to_string()
        } else {
            discovery.exclude.join(", ")
        };
        println!(
            "  discovery:  enabled (default_access={}, refresh_interval_secs={}, exclude={exclude})",
            discovery.default_access.as_str(),
            discovery.refresh_interval_secs
        );
        let static_names: BTreeSet<&str> =
            entries.iter().map(|entry| entry.name.as_str()).collect();
        match store.list_collections().await {
            Ok(listed) => {
                let mut compatible_count = 0usize;
                let mut excluded_count = 0usize;
                let mut skipped_count = 0usize;
                for name in listed {
                    if static_names.contains(name.as_str()) {
                        continue;
                    }
                    if discovery.matches_exclude(&name) || name.is_empty() || name.trim() != name {
                        excluded_count += 1;
                        continue;
                    }
                    let discovered_entry = ResolvedCollectionConfig {
                        name: name.clone(),
                        default_project: None,
                        root: None,
                        access: discovery.default_access,
                        isolation: Default::default(),
                        project_isolations: Default::default(),
                    };
                    let vector_cfg = aquifer::VectorMemoryConfig::new(&name);
                    match aquifer::inspect_collection_compatibility(&store, &vector_cfg).await {
                        Ok(aquifer::CollectionCompatibility::Compatible { verified_metadata }) => {
                            compatible_count += 1;
                            report_collection_config(&discovered_entry, "discovered");
                            if verified_metadata {
                                println!("  embedding:  stored metadata is compatible");
                            } else {
                                println!(
                                    "  embedding:  stored metadata is absent; the collection's embedding model could not be verified"
                                );
                            }
                            let slot_config = config.for_collection(&discovered_entry);
                            let probe =
                                runtime::probe_existing_qdrant_memory(&slot_config, &store).await;
                            problems += report_memory_probe(
                                &slot_config,
                                probe.map(|(has_entries, _)| has_entries),
                            );
                        }
                        Ok(aquifer::CollectionCompatibility::Incompatible { reason }) => {
                            skipped_count += 1;
                            println!(
                                "  discovery:  skipped incompatible collection {name:?} — {reason}"
                            );
                        }
                        Err(error) => {
                            skipped_count += 1;
                            println!(
                                "  discovery:  skipped unreadable collection {name:?} — {error}"
                            );
                        }
                    }
                }
                println!(
                    "  discovery summary:  {compatible_count} compatible, {skipped_count} incompatible skipped, {excluded_count} excluded"
                );
            }
            Err(error) => {
                println!("  discovery:  ERROR listing collections — {error}");
                problems += 1;
            }
        }
    }
    problems
}

fn report_collection_config(entry: &ResolvedCollectionConfig, source: &str) {
    println!(
        "  collection: {:?} — access={}, default_project={}, source={source}",
        entry.name,
        entry.access.as_str(),
        entry.default_project.as_deref().unwrap_or(SHARED_PROJECT),
    );
}

async fn doctor_local_memory(config: &MemoryConfig, access: CollectionAccess) -> usize {
    let backend = match access {
        CollectionAccess::ReadOnly => artesian_mcp::open_memory_backend_with_access(config, access),
        CollectionAccess::ReadWrite => open_memory_backend(config),
    };
    match backend {
        Ok(backend) => report_memory_probe(
            config,
            backend
                .find(MemoryQuery::new("artesian doctor probe").with_limit(1))
                .await
                .map(|hits| !hits.is_empty()),
        ),
        Err(error) => {
            if let Some(diagnostic) = qdrant_backend_diagnostic(config, &error.to_string()) {
                println!("  backend: ERROR opening — {}", diagnostic.summary);
                println!("           fix: {}", diagnostic.fix);
            } else {
                println!("  backend: ERROR opening — {error}");
            }
            1
        }
    }
}

async fn doctor_collections(config: &MemoryConfig) -> usize {
    let entries = match config.resolved_collections() {
        Ok(entries) => entries,
        Err(error) => {
            println!("  config:  ERROR — {error}");
            return 1;
        }
    };
    #[cfg(feature = "qdrant")]
    if config.backend == MemoryBackendKind::Qdrant && config.resolve_qdrant_url().is_some() {
        return doctor_qdrant_collections(config, &entries).await;
    }
    let mut problems = 0;
    for entry in entries {
        report_collection_config(&entry, "configured");
        problems += doctor_local_memory(&config.for_collection(&entry), entry.access).await;
    }
    problems
}

fn report_memory_probe(config: &MemoryConfig, probe: aquifer::MemoryResult<bool>) -> usize {
    match probe {
        Ok(has_entries) => {
            println!(
                "  memory:  responsive ({})",
                if has_entries {
                    "has entries"
                } else {
                    "reachable"
                }
            );
            0
        }
        Err(error) => {
            if error.is_inference_worker_deadline() {
                println!("  memory:  ERROR — local inference worker timed out — {error}");
                println!(
                    "           fix: wait for the local model to load or finish its request, then rerun the same doctor command"
                );
            } else if let Some(diagnostic) = qdrant_backend_diagnostic(config, &error.to_string()) {
                println!("  memory:  ERROR — {}", diagnostic.summary);
                println!("           fix: {}", diagnostic.fix);
            } else {
                println!("  memory:  ERROR — {error}");
                println!(
                    "           fix: `artesian memory rebuild` (or `artesian migrate` if the embedding model changed)"
                );
            }
            1
        }
    }
}

/// Health check: binary, config, backend reachability, collection compatibility, and MCP
/// registrations — printing the exact fix for anything that drifted (e.g. after an upgrade).
async fn doctor(
    config_path: Option<PathBuf>,
    root: PathBuf,
    backend: Option<BackendArg>,
    mcp: bool,
) -> Result<()> {
    if mcp {
        return mcp_doctor::run(&env::current_dir()?, config_path.as_deref()).await;
    }
    println!("artesian doctor (v{})", env!("CARGO_PKG_VERSION"));
    println!("[binary]");
    if let Ok(exe) = env::current_exe() {
        println!(
            "  exe:     {} (v{})",
            exe.display(),
            env!("CARGO_PKG_VERSION")
        );
    }

    let explicit = config_path.is_some();
    let config_path = config_path.unwrap_or_else(|| PathBuf::from(DEFAULT_CONFIG));
    let file = match load_config(&config_path) {
        Ok(config) => Some(config),
        Err(error)
            if !explicit
                && error
                    .downcast_ref::<std::io::Error>()
                    .is_some_and(|error| error.kind() == std::io::ErrorKind::NotFound) =>
        {
            None
        }
        Err(error) => return Err(error),
    };
    let using_defaults = file.is_none();
    let source = if using_defaults {
        "defaults and command-line overrides (no artesian.toml)".to_string()
    } else {
        config_path.display().to_string()
    };
    let memory_config = resolve_command_memory_config(file, root, backend)?;
    println!("[config]");
    println!(
        "  config:  {source} — backend={:?}, root={}, collection={}",
        memory_config.backend, memory_config.root, memory_config.collection
    );

    if using_defaults {
        println!(
            "  scope:  local settings only; use `artesian doctor --config <registered-config>` to check a registered MCP backend"
        );
    }
    for warning in qdrant_api_key_config_warnings(&memory_config) {
        println!("  warning: {warning}");
    }

    println!("[backend-probe]");
    let problems =
        if memory_config.collections.is_empty() && !memory_config.collections_discovery.enabled {
            match memory_config.backend {
                #[cfg(feature = "qdrant")]
                MemoryBackendKind::Qdrant if memory_config.resolve_qdrant_url().is_some() => {
                    doctor_qdrant(&memory_config).await
                }
                _ => doctor_local_memory(&memory_config, CollectionAccess::ReadWrite).await,
            }
        } else {
            doctor_collections(&memory_config).await
        };

    println!("[registrations]");
    let registrations = mcp_registration_status();
    let registered: Vec<&str> = registrations
        .iter()
        .filter(|(_, ok)| *ok)
        .map(|(name, _)| *name)
        .collect();
    if registered.is_empty() {
        println!("  mcp:     not registered for any agent");
        println!(
            "           fix: `artesian init --register-mcp` (or `artesian onboard …`); on a headless server, verify remote clients with tools/list over SSH stdio"
        );
    } else {
        println!("  mcp:     registered for {}", registered.join(", "));
    }
    println!(
        "           hint: run `artesian doctor --mcp` for full MCP registration, path, version, and handshake diagnostics"
    );
    let v2 = load_telemetry_v2_rollup();
    let ratio_label = format_optional_ratio(v2.recall_to_use_ratio);
    let p50_label = format_optional_ms(v2.hook_latency_ms_p50);
    let p95_label = format_optional_ms(v2.hook_latency_ms_p95);
    println!(
        "  telemetry: reads={} hits={} writes={} mark_used={} ratio={} hook_p50={} hook_p95={}",
        v2.read_calls,
        v2.read_calls_with_hits,
        v2.write_calls,
        v2.mark_used_calls,
        ratio_label,
        p50_label,
        p95_label
    );
    let backlog = candidate_queue_backlog();
    println!(
        "  candidates: backlog={} queues={} dir={}",
        backlog.pending_entries,
        backlog.queue_files,
        backlog.dir.as_deref().unwrap_or("unavailable"),
    );
    let caps = detect_host_capabilities();
    let cap_summary = caps
        .iter()
        .map(|c| format!("{}={}", c.host, if c.available { "ok" } else { "missing" }))
        .collect::<Vec<_>>()
        .join(" ");
    println!("  hosts:     {cap_summary}");
    if let Some(state_path) = aquifer::default_upkeep_state_path() {
        let state = aquifer::load_upkeep_state(&state_path);
        if state.last_run_at.is_some() || state.last_error.is_some() || memory_config.upkeep.enabled
        {
            println!(
                "  upkeep:  enabled={} last_run={} last_success={} last_error={}",
                memory_config.upkeep.enabled,
                state
                    .last_run_at
                    .map_or_else(|| "never".to_string(), |dt| dt.to_rfc3339()),
                state
                    .last_success_at
                    .map_or_else(|| "never".to_string(), |dt| dt.to_rfc3339()),
                state.last_error.as_deref().unwrap_or("none"),
            );
        }
    }

    println!();
    if problems == 0 {
        if using_defaults {
            println!("✓ checks passed for local defaults and command-line overrides");
        } else {
            println!("✓ all checks passed");
        }
        Ok(())
    } else {
        bail!("{problems} problem(s) found — see the fixes above")
    }
}

async fn task(command: TaskCommand) -> Result<()> {
    match command {
        TaskCommand::Add {
            title,
            id,
            description,
            blockers,
            kind,
            role,
            project,
            user_id,
            config,
            root,
            backend,
        } => {
            let memory_config = memory_config_for_command(&config, root.clone(), backend)?;
            let source = FilesTaskStore::new(&root);
            let memory = open_memory_backend(&memory_config)?;
            let store = open_scoped_task_store(
                source,
                memory,
                &memory_config,
                project.as_deref(),
                user_id.as_deref(),
            )?;
            let mut task = NewTask::primitive(title);
            task.id = id;
            task.description = description;
            task.blockers = blockers;
            task.kind = kind.into();
            task.role = Role::from_str(&role)?;
            let task = store.create(task).await?;
            println!("created task id={} status=todo", task.id);
        }
        TaskCommand::List { root } => {
            let store = FilesTaskStore::new(root);
            for task in store.list().await? {
                println!("{}\t{:?}\t{}", task.id, task.status, task.title);
            }
        }
        TaskCommand::Claim { id, claimant, root } => {
            let store = FilesTaskStore::new(root);
            match store
                .claim(ClaimRequest {
                    task_id: id,
                    claimant,
                })
                .await?
            {
                Some(task) => println!(
                    "claimed task id={} claimant={}",
                    task.id,
                    task.claimed_by.unwrap_or_default()
                ),
                None => println!("no dispatch-eligible task"),
            }
        }
        TaskCommand::Done {
            id,
            verify_commands,
            root,
        } => {
            let store = FilesTaskStore::new(root);
            let verifiers: Vec<Arc<dyn Verifier>> = verify_commands
                .into_iter()
                .map(|command| Arc::new(CommandVerifier::new(command.clone(), command)) as _)
                .collect();
            let gate = VerifierGate::new(verifiers);
            let task = gate.mark_done(&store, &id).await?;
            println!("completed task id={} status=done", task.id);
        }
        TaskCommand::Find {
            query,
            project,
            user_id,
            config,
            root,
            backend,
        } => {
            let memory_config = memory_config_for_command(&config, root.clone(), backend)?;
            let source = FilesTaskStore::new(&root);
            let memory = open_memory_backend(&memory_config)?;
            let store = open_scoped_task_store(
                source,
                memory,
                &memory_config,
                project.as_deref(),
                user_id.as_deref(),
            )?;
            for task in store.find(&query).await? {
                println!("{}\t{:?}\t{}", task.id, task.status, task.title);
            }
        }
    }
    Ok(())
}

async fn team(command: TeamCommand) -> Result<()> {
    match command {
        TeamCommand::Create {
            name,
            id,
            max_teammates,
            plan_approval_required,
            plan_approval_roles,
            config,
        } => {
            let mut runtime = team_runtime(&config).await?;
            let team = runtime.create_team(TeamCreate {
                id,
                name,
                max_teammates,
                plan_approval_required,
                plan_approval_roles,
            });
            println!("{}", serde_json::to_string_pretty(&team)?);
        }
        TeamCommand::Spawn {
            team_id,
            definition,
            config,
        } => {
            let mut runtime = team_runtime(&config).await?;
            ensure_ephemeral_team(&mut runtime, &team_id);
            let teammate = runtime
                .spawn_teammate(TeamSpawn {
                    team_id,
                    definition,
                })
                .await?;
            println!("{}", serde_json::to_string_pretty(&teammate)?);
        }
        TeamCommand::Task { command } => team_task(command).await?,
        TeamCommand::Message {
            team_id,
            from,
            to,
            kind,
            content,
            task_id,
            approved,
            execute,
            config,
        } => {
            let mut runtime = team_runtime(&config).await?;
            ensure_ephemeral_team(&mut runtime, &team_id);
            let (event_sender, event_printer) = if execute {
                let (sender, mut receiver) =
                    tokio::sync::mpsc::unbounded_channel::<TeamWorkerEvent>();
                let printer = tokio::spawn(async move {
                    while let Some(event) = receiver.recv().await {
                        for line in event.text.lines().filter(|line| !line.trim().is_empty()) {
                            eprintln!("[worker:{}] {}", event.teammate, line);
                        }
                    }
                });
                (Some(sender), Some(printer))
            } else {
                (None, None)
            };
            let outcome = runtime
                .message_with_worker_events(
                    TeamMessage {
                        team_id,
                        from,
                        to,
                        kind: kind.into(),
                        content,
                        task_id,
                        approved,
                        execute,
                        resume_packet: None,
                    },
                    event_sender,
                )
                .await;
            if let Some(printer) = event_printer {
                let _ = printer.await;
            }
            let outcome = outcome?;
            println!("{}", serde_json::to_string_pretty(&outcome)?);
        }
        TeamCommand::Status { team_id, config } => {
            let mut runtime = team_runtime(&config).await?;
            ensure_ephemeral_team(&mut runtime, &team_id);
            println!(
                "{}",
                serde_json::to_string_pretty(&runtime.status(&team_id)?)?
            );
        }
        TeamCommand::Cleanup { team_id, config } => {
            let mut runtime = team_runtime(&config).await?;
            ensure_ephemeral_team(&mut runtime, &team_id);
            println!(
                "{}",
                serde_json::to_string_pretty(&runtime.cleanup(&team_id)?)?
            );
        }
        TeamCommand::Gc {
            ttl_secs,
            heartbeat_timeout_secs,
            config,
        } => {
            let runtime = team_runtime(&config).await?;
            let mut options = TeamGcOptions::default();
            if let Some(secs) = ttl_secs {
                options = options.with_ttl(Duration::from_secs(secs));
            }
            if let Some(secs) = heartbeat_timeout_secs {
                options = options.with_heartbeat_timeout(Duration::from_secs(secs));
            }
            let report = runtime.gc(options)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "scanned": report.scanned,
                    "terminated": report.terminated,
                    "removed": report.removed,
                    "expired": report.expired,
                    "skipped_unverified": report.skipped_unverified,
                }))?
            );
        }
        TeamCommand::Presence { team_id, config } => {
            let mut runtime = team_runtime(&config).await?;
            ensure_ephemeral_team(&mut runtime, &team_id);
            let snapshot = runtime.presence(&team_id)?;
            println!("{}", serde_json::to_string_pretty(&snapshot)?);
        }
    }
    Ok(())
}

async fn team_task(command: TeamTaskCommand) -> Result<()> {
    match command {
        TeamTaskCommand::Add {
            team_id,
            title,
            description,
            definition,
            blockers,
            config,
        } => {
            let mut runtime = team_runtime(&config).await?;
            ensure_ephemeral_team(&mut runtime, &team_id);
            let task = runtime
                .add_task(TeamTaskAdd {
                    team_id,
                    title,
                    description,
                    definition,
                    blockers,
                })
                .await?;
            println!("{}", serde_json::to_string_pretty(&task)?);
        }
        TeamTaskCommand::Claim {
            team_id,
            task_id,
            teammate,
            config,
        } => {
            let mut runtime = team_runtime(&config).await?;
            ensure_ephemeral_team(&mut runtime, &team_id);
            let task = runtime
                .claim_task(TeamTaskClaim {
                    team_id,
                    task_id,
                    teammate,
                })
                .await?;
            println!("{}", serde_json::to_string_pretty(&task)?);
        }
        TeamTaskCommand::Complete {
            team_id,
            task_id,
            reviewer,
            approved,
            config,
        } => {
            let mut runtime = team_runtime(&config).await?;
            ensure_ephemeral_team(&mut runtime, &team_id);
            let task = runtime
                .complete_task(TeamTaskComplete {
                    team_id,
                    task_id,
                    reviewer,
                    approved,
                })
                .await?;
            println!("{}", serde_json::to_string_pretty(&task)?);
        }
    }
    Ok(())
}

async fn team_runtime(config_path: &Path) -> Result<TeamRuntime> {
    let config = load_config(config_path)?;
    if !matches!(config.mode, Mode::Orchestrate | Mode::Full) {
        bail!(
            "team tools require mode orchestrate or full, got {:?}",
            config.mode
        );
    }
    let repo_root = env::current_dir()?;
    let definitions = load_role_definitions(&repo_root)?;
    let mut catalog = fallback_agent_catalog(&config.agents);
    catalog.roles = role_summaries(&definitions);
    let process_defaults = process_supervisor_from_config(&config, &repo_root);
    Ok(TeamRuntime::new(TeamRuntimeConfig {
        repo_root,
        task_root: PathBuf::from(&config.memory.root).join("tasks"),
        registry_dir: process_defaults.registry_dir().to_path_buf(),
        bindings: config.agents,
        catalog,
        definitions,
        max_teammates: config
            .coordination
            .max_concurrent_spawns
            .unwrap_or(4)
            .max(1),
        max_concurrent_spawns: config
            .coordination
            .max_concurrent_spawns
            .unwrap_or(4)
            .max(1),
        max_lifetime: Duration::from_secs(
            config
                .coordination
                .spawn_max_lifetime_seconds
                .unwrap_or(30 * 60),
        ),
        termination_grace: Duration::from_millis(
            config
                .coordination
                .spawn_shutdown_grace_millis
                .unwrap_or(2_000),
        ),
    }))
}

fn ensure_ephemeral_team(runtime: &mut TeamRuntime, team_id: &str) {
    if runtime.status(team_id).is_ok() {
        return;
    }
    let _ = runtime.create_team(TeamCreate {
        id: Some(team_id.to_string()),
        name: team_id.to_string(),
        max_teammates: None,
        plan_approval_required: false,
        plan_approval_roles: Vec::new(),
    });
}

fn resolve_onboard_storage_options(
    storage: onboard_wizard::StorageChoice,
    qdrant_url: Option<String>,
    qdrant_rest_url: Option<String>,
) -> (BackendArg, Option<String>, Option<String>, bool) {
    match storage {
        onboard_wizard::StorageChoice::Local => (BackendArg::Files, None, None, false),
        onboard_wizard::StorageChoice::Edge => {
            // Explicitly ignore inherited QDRANT_URL / QDRANT_REST_URL env vars.
            (BackendArg::Qdrant, None, None, true)
        }
        onboard_wizard::StorageChoice::Docker | onboard_wizard::StorageChoice::Server => {
            (BackendArg::Qdrant, qdrant_url, qdrant_rest_url, false)
        }
    }
}

fn backend_kind_toml_str(kind: MemoryBackendKind) -> &'static str {
    match kind {
        MemoryBackendKind::Files => "files",
        MemoryBackendKind::Okf => "okf",
        MemoryBackendKind::SqliteVec => "sqlite-vec",
        MemoryBackendKind::Qdrant => "qdrant",
        MemoryBackendKind::TencentDb => "tencent-db",
    }
}

fn should_write_routing_snippets(harnesses: &[String], splice_targets: &[PathBuf]) -> bool {
    !harnesses.is_empty() || !splice_targets.is_empty()
}

fn open_options_restrictive_new() -> fs::OpenOptions {
    let mut opts = fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.mode(0o600);
    }
    opts
}

fn atomic_write_config_file(path: &Path, content: &str) -> Result<()> {
    use std::io::Write as _;
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    if let Some(p) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(p)
            .with_context(|| format!("create config directory {}", p.display()))?;
    }
    let orig_perms = match fs::metadata(path) {
        Ok(meta) => Some(meta.permissions()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
        Err(err) => {
            return Err(err)
                .with_context(|| format!("stat existing config file {}", path.display()));
        }
    };
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("artesian.toml");
    let mut opened = None;
    for _ in 0..1024 {
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".{name}.{}.{seq}.tmp", std::process::id()));
        match open_options_restrictive_new().open(&candidate) {
            Ok(file) => {
                opened = Some((candidate, file));
                break;
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(err).with_context(|| {
                    format!("create temporary config file {}", candidate.display())
                });
            }
        }
    }
    let (tmp, mut file) =
        opened.with_context(|| format!("allocate unique temporary file for {}", path.display()))?;
    let write_res = file.write_all(content.as_bytes()).and_then(|()| {
        if let Some(ref perms) = orig_perms {
            file.set_permissions(perms.clone())?;
        }
        file.sync_all()
    });
    if let Err(err) = write_res {
        drop(file);
        let _ = fs::remove_file(&tmp);
        return Err(err).with_context(|| format!("write temporary config file {}", tmp.display()));
    }
    drop(file);
    if let Err(err) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(err).with_context(|| format!("replace config file {}", path.display()));
    }
    qdrant_ops::sync_parent_dir(parent)
        .with_context(|| format!("sync config parent directory {}", parent.display()))?;
    Ok(())
}

fn ensure_config_backup(config_path: &Path) -> Result<Option<PathBuf>> {
    use std::io::Write as _;
    let backup = PathBuf::from(format!("{}.bak", config_path.display()));
    if backup.exists() {
        return Ok(None);
    }
    let orig_perms = fs::metadata(config_path)
        .with_context(|| format!("stat existing config {} for backup", config_path.display()))?
        .permissions();
    let raw = fs::read(config_path)
        .with_context(|| format!("read existing config {} for backup", config_path.display()))?;
    match open_options_restrictive_new().open(&backup) {
        Ok(mut file) => {
            let write_res = file.write_all(&raw).and_then(|()| {
                file.set_permissions(orig_perms)?;
                file.sync_all()
            });
            if let Err(err) = write_res {
                drop(file);
                let _ = fs::remove_file(&backup);
                return Err(err)
                    .with_context(|| format!("write config backup {}", backup.display()));
            }
            drop(file);
            let parent = backup
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            qdrant_ops::sync_parent_dir(parent)
                .with_context(|| format!("sync backup directory {}", parent.display()))?;
            Ok(Some(backup))
        }
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => Ok(None),
        Err(err) => Err(err).with_context(|| format!("create config backup {}", backup.display())),
    }
}

/// Ensure `parent[key]` exists as a standard `toml_edit::Table`, converting inline tables
/// losslessly (preserving all existing keys/values) and rejecting non-table values.
fn ensure_table_mut<'a>(
    parent: &'a mut toml_edit::Table,
    key: &str,
    label: &str,
) -> Result<&'a mut toml_edit::Table> {
    if !parent.contains_key(key) {
        parent.insert(key, toml_edit::Item::Table(toml_edit::Table::new()));
    }
    let item = parent
        .get_mut(key)
        .ok_or_else(|| anyhow::anyhow!("{label} missing after insert"))?;
    if item.is_inline_table() {
        let converted = item
            .as_inline_table()
            .expect("checked is_inline_table")
            .clone()
            .into_table();
        *item = toml_edit::Item::Table(converted);
    }
    item.as_table_mut()
        .ok_or_else(|| anyhow::anyhow!("{label} must be a table or inline table"))
}

#[allow(clippy::too_many_arguments)]
fn build_candidate_onboard_config(
    backend: BackendArg,
    memory_root: &Path,
    collection: String,
    project: &str,
    force_edge: bool,
    qdrant_url: Option<String>,
    qdrant_rest_url: Option<String>,
    qdrant_api_key_env: &str,
    qdrant_api_key_file: Option<String>,
) -> ArtesianConfig {
    let mut agents = detect_agents();
    prefill_models_from_catalog(&mut agents);
    ArtesianConfig {
        mode: artesian_core::Mode::Memory,
        plugin_toolset: None,
        projects: std::collections::BTreeMap::new(),
        memory: MemoryConfig {
            backend: backend.into(),
            root: memory_root.display().to_string(),
            collection,
            collections: std::collections::BTreeMap::new(),
            collections_discovery: Default::default(),
            project: Some(project.to_string()),
            qdrant_url: if force_edge {
                Some(String::new())
            } else {
                qdrant_url
            },
            qdrant_rest_url: if force_edge { None } else { qdrant_rest_url },
            qdrant_fallback_url: if force_edge {
                None
            } else {
                env::var("QDRANT_FALLBACK_URL").ok()
            },
            qdrant_fallback_rest_url: if force_edge {
                None
            } else {
                env::var("QDRANT_FALLBACK_REST_URL").ok()
            },
            qdrant_api_key_env: Some(qdrant_api_key_env.to_string()),
            qdrant_api_key_file,
            qdrant_no_proxy: false,
            local_rerank_enabled: true,
            hyde_enabled: false,
            multi_query_enabled: false,
            debate_enabled: false,
            llm_consolidation_enabled: false,
            rerank: false,
            rerank_candidates: 0,
            semantic_cache: Default::default(),
            track_access: true,
            track_savings: true,
            require_user_id: false,
            require_tags_prefix: Vec::new(),
            projects: std::collections::BTreeMap::new(),
            tag_schema: Default::default(),
            guards: Default::default(),
            degraded_text_policy: Default::default(),
            upkeep: Default::default(),
        },
        agents,
        coordination: Default::default(),
        acc: Default::default(),
        dream_on_compact: false,
        stop_memory_nudge: false,
    }
}

fn merge_config_toml(
    config_path: &Path,
    existing_raw: Option<&str>,
    candidate: &ArtesianConfig,
    force_edge: bool,
    tracker: Option<onboard_wizard::TrackerChoice>,
    project: &str,
) -> Result<(String, ArtesianConfig)> {
    let rendered = if let Some(existing_raw) = existing_raw {
        let mut doc = existing_raw
            .parse::<toml_edit::DocumentMut>()
            .with_context(|| format!("parse existing config {}", config_path.display()))?;
        let memory_label = format!("[memory] in {}", config_path.display());
        let memory_tbl = ensure_table_mut(doc.as_table_mut(), "memory", &memory_label)?;
        memory_tbl.insert(
            "backend",
            toml_edit::value(backend_kind_toml_str(candidate.memory.backend)),
        );
        memory_tbl.insert("root", toml_edit::value(candidate.memory.root.as_str()));
        memory_tbl.insert(
            "collection",
            toml_edit::value(candidate.memory.collection.as_str()),
        );
        if let Some(proj) = candidate.memory.project.as_deref() {
            memory_tbl.insert("project", toml_edit::value(proj));
        }
        if force_edge {
            // Persist explicit empty string so subsequent opens override ambient QDRANT_URL.
            memory_tbl.insert("qdrant_url", toml_edit::value(""));
            memory_tbl.remove("qdrant_rest_url");
            memory_tbl.remove("qdrant_fallback_url");
            memory_tbl.remove("qdrant_fallback_rest_url");
        } else {
            if let Some(url) = candidate.memory.qdrant_url.as_deref() {
                memory_tbl.insert("qdrant_url", toml_edit::value(url));
            }
            if let Some(rest_url) = candidate.memory.qdrant_rest_url.as_deref() {
                memory_tbl.insert("qdrant_rest_url", toml_edit::value(rest_url));
            }
        }
        if let Some(choice) = tracker {
            let tracker_cfg = onboard_wizard::build_tracker_config(choice, project, None)?;
            let serialized = toml::to_string_pretty(&tracker_cfg)?;
            let tracker_doc = serialized.parse::<toml_edit::DocumentMut>()?;
            let projects_label = format!("[projects] in {}", config_path.display());
            let projects_tbl = ensure_table_mut(doc.as_table_mut(), "projects", &projects_label)?;
            let project_label = format!("[projects.{project}] in {}", config_path.display());
            let project_tbl = ensure_table_mut(projects_tbl, project, &project_label)?;
            // Validate existing tracker shape BEFORE replacing it so invalid scalars fail loudly.
            if let Some(existing_tracker) = project_tbl.get("tracker")
                && !existing_tracker.is_table()
                && !existing_tracker.is_inline_table()
            {
                bail!(
                    "[projects.{project}.tracker] in {} must be a table or inline table",
                    config_path.display()
                );
            }
            project_tbl.insert(
                "tracker",
                toml_edit::Item::Table(tracker_doc.as_table().clone()),
            );
        }
        let rendered = doc.to_string();
        ArtesianConfig::from_toml_validated(&rendered).map_err(|e| {
            anyhow::anyhow!(
                "merged config {} failed validation: {e}",
                config_path.display()
            )
        })?;
        rendered
    } else {
        let mut fresh = candidate.clone();
        if let Some(choice) = tracker {
            let tracker_cfg = onboard_wizard::build_tracker_config(choice, project, None)?;
            fresh.projects.insert(
                project.to_string(),
                artesian_core::ProjectConfig {
                    tracker: Some(tracker_cfg),
                },
            );
        }
        let rendered = fresh.to_toml()?;
        ArtesianConfig::from_toml_validated(&rendered).map_err(|e| {
            anyhow::anyhow!(
                "new config {} failed validation: {e}",
                config_path.display()
            )
        })?;
        rendered
    };
    let parsed = ArtesianConfig::from_toml_validated(&rendered)
        .map_err(|e| anyhow::anyhow!("config validation failed: {e}"))?;
    Ok((rendered, parsed))
}

fn merge_and_write_config(
    config_path: &Path,
    candidate: &ArtesianConfig,
    force_edge: bool,
    tracker: Option<onboard_wizard::TrackerChoice>,
    project: &str,
) -> Result<ArtesianConfig> {
    let existing_raw = if config_path.exists() {
        Some(
            fs::read_to_string(config_path)
                .with_context(|| format!("read existing config {}", config_path.display()))?,
        )
    } else {
        None
    };
    let had_existing = existing_raw.is_some();
    let (merged_toml, parsed) = merge_config_toml(
        config_path,
        existing_raw.as_deref(),
        candidate,
        force_edge,
        tracker,
        project,
    )?;
    if had_existing {
        ensure_config_backup(config_path)?;
    }
    atomic_write_config_file(config_path, &merged_toml)?;
    Ok(parsed)
}

fn attach_existing_config(config_path: &Path, project: &str, directory: &Path) -> Result<()> {
    if !config_path.is_file() {
        bail!(
            "--mode existing requires an existing config at {}; pass --config <path> or use --mode brownfield/new",
            config_path.display()
        );
    }
    let cfg = ArtesianConfig::from_toml_validated(
        &fs::read_to_string(config_path)
            .with_context(|| format!("read config {}", config_path.display()))?,
    )
    .map_err(|e| anyhow::anyhow!("existing config {} is invalid: {e}", config_path.display()))?;
    println!(
        "attached existing config {} (project={project} dir={} backend={} collection={})",
        config_path.display(),
        directory.display(),
        backend_kind_toml_str(cfg.memory.backend),
        cfg.memory.collection
    );
    Ok(())
}

async fn init(options: InitOptions, _non_interactive: bool) -> Result<()> {
    if options.backend != BackendArg::Okf {
        fs::create_dir_all(options.memory_root.join("memory"))
            .with_context(|| format!("create memory root {}", options.memory_root.display()))?;
    }
    let config = build_candidate_onboard_config(
        options.backend,
        &options.memory_root,
        options.collection,
        &options.project,
        options.force_edge,
        options.qdrant_url,
        options.qdrant_rest_url,
        &options.qdrant_api_key_env,
        options.qdrant_api_key_file,
    );
    if !options.force_edge && config.memory.backend == MemoryBackendKind::Qdrant {
        preflight_qdrant_memory(&config.memory).await?;
    }
    let config_path = options.config_path.as_path();
    let effective_config = if !config_path.exists() || options.explicit_project {
        merge_and_write_config(
            config_path,
            &config,
            options.force_edge,
            options.tracker,
            &options.project,
        )?
    } else {
        ArtesianConfig::from_toml_validated(&fs::read_to_string(config_path)?).map_err(|e| {
            anyhow::anyhow!("existing config {} is invalid: {e}", config_path.display())
        })?
    };
    if options.force_edge {
        ensure_qdrant_edge_collection(&effective_config.memory).await?;
    } else {
        ensure_memory_collection(&effective_config.memory).await?;
    }
    let resolved_config_path = if config_path.is_absolute() {
        config_path.to_path_buf()
    } else {
        env::current_dir()?.join(config_path)
    };
    if options.register_mcp {
        write_mcp_registrations(
            &resolved_config_path,
            &effective_config.memory,
            options.mcp_harnesses.as_deref(),
        )?;
        println!(
            "           tip: see docs/mcp-troubleshooting.md#recommended-client-tool-approvals for Codex/Claude approval presets"
        );
    }
    if options.claude_desktop {
        register_claude_desktop(
            &resolved_config_path,
            &effective_config.memory,
            options.force,
        )?;
    }
    if options.write_routing_snippets {
        let cwd = env::current_dir()?;
        write_memory_routing_snippets(&cwd, &options.project, &options.projects)?;
    }
    let allow_claude_hooks = match options.mcp_harnesses.as_deref() {
        Some(hs) => hs.iter().any(|h| h == "claude"),
        None => true,
    };
    if allow_claude_hooks && claude_code_detected(&effective_config.agents) {
        let report = install_claude_hooks(HookScope::Project, None)?;
        print_claude_hooks_report(&report)?;
    }
    write_master_role_skill(&options.memory_root)?;
    println!(
        "initialized Artesian memory mode at {} collection={} project={}",
        options.memory_root.display(),
        effective_config.memory.collection,
        options.project
    );
    println!(
        "project routing: default project={} (recall returns project ∪ shared; discover with `artesian projects` or MCP `memory.projects`)",
        options.project
    );
    if !options.projects.is_empty() {
        println!("known projects: {}", options.projects.join(","));
    }
    Ok(())
}

fn claude_code_detected(agents: &[AgentBinding]) -> bool {
    agents
        .iter()
        .any(|binding| matches!(binding.agent.as_str(), "claude" | "claude-code"))
}

fn prefill_models_from_catalog(agents: &mut [AgentBinding]) {
    let catalog = fallback_agent_catalog(agents);
    for binding in agents {
        if binding.model.is_some() {
            continue;
        }
        binding.model = catalog
            .agents
            .iter()
            .find(|entry| entry.agent == binding.agent)
            .and_then(|entry| entry.models.iter().find(|model| model.reachable))
            .map(|model| model.id.clone());
    }
}

fn write_master_role_skill(memory_root: &Path) -> Result<()> {
    let path = memory_root.join("master-role.md");
    if path.exists() {
        return Ok(());
    }
    fs::write(
        path,
        "<!-- SPDX-License-Identifier: Apache-2.0 -->\n\n# Artesian Lead Role Skill\n\nWhen Artesian is running in `orchestrate` or `full` mode, inspect `agents.list` for reachable agents, models, and role definitions. Use `memory.context` for compact project recall. For multi-teammate work, create a Flume with `team.create`, admit definitions with `team.spawn`, coordinate through `team.task.*` and `team.message`, and gate accepted outcomes through the judge/master path before marking work done. For a single bounded subtask, `orchestrate.delegate(worker)` is still sufficient.\n",
    )?;
    Ok(())
}

fn write_memory_routing_snippets(
    directory: &Path,
    project: &str,
    _known_projects: &[String],
) -> Result<()> {
    let snippet = memory_routing_snippet(project);
    for file in ["CLAUDE.md", "AGENTS.md"] {
        append_memory_routing_snippet(&directory.join(file), &snippet)?;
    }
    Ok(())
}

fn append_memory_routing_snippet(path: &Path, snippet: &str) -> Result<()> {
    let mut text = fs::read_to_string(path).unwrap_or_default();
    if text.contains(ROUTING_SNIPPET_MARKER) {
        return Ok(());
    }
    if !text.is_empty() && !text.ends_with('\n') {
        text.push('\n');
    }
    if !text.trim().is_empty() {
        text.push('\n');
    }
    text.push_str(snippet.trim_end());
    text.push('\n');
    fs::write(path, text)
        .with_context(|| format!("write memory routing snippet to {}", path.display()))
}

fn memory_routing_snippet(project: &str) -> String {
    // The routing snippet is embedded in the binary (no external template file dependency).
    embedded_routing_snippet().replace("__PROJECT__", project)
}

fn embedded_routing_snippet() -> String {
    "## Memory & Context — via Artesian (project: __PROJECT__)\n\n\
Long-term memory and context for this project live in **Artesian**. Markdown memory files are \
legacy/reference; Artesian is the source of truth. This project routes to **`__PROJECT__`**.\n\n\
- **Before non-trivial work** — recall: `artesian memory context \"<task>\" --project __PROJECT__` \
(or the `memory.context` / `memory.find` MCP tool with `project: \"__PROJECT__\"`). Recall returns \
this project's memory **∪ `shared`**.\n\
- **After a durable learning** — store it with `artesian memory store \"<fact>\" --project __PROJECT__` \
(or `memory.store` with `project`). Use `--project shared` for cross-cutting facts.\n\
- **Discover projects** — `artesian projects` / the `memory.projects` MCP tool. Never hard-code names.\n\
- Recall responses carry a `scope_applied` block so you can verify the project∪shared filter that ran.\n"
        .to_string()
}

struct OnboardTarget {
    project: String,
    directory: PathBuf,
}

fn onboard_target(
    project_or_directory: String,
    directory: Option<PathBuf>,
    requested_project: Option<String>,
) -> OnboardTarget {
    match directory {
        Some(directory) => {
            let legacy_project = project_or_shared(Some(project_or_directory));
            let project = requested_project
                .and_then(normalize_project)
                .unwrap_or(legacy_project);
            OnboardTarget { project, directory }
        }
        None => OnboardTarget {
            project: project_or_shared(requested_project),
            directory: PathBuf::from(project_or_directory),
        },
    }
}

fn project_or_shared(project: Option<String>) -> String {
    project
        .and_then(normalize_project)
        .unwrap_or_else(|| SHARED_PROJECT.to_string())
}

fn normalize_known_projects(projects: Vec<String>, selected_project: &str) -> Vec<String> {
    if projects.is_empty() {
        return Vec::new();
    }
    let mut seen = BTreeSet::new();
    let mut normalized = Vec::new();
    for project in std::iter::once(selected_project.to_string()).chain(projects) {
        let Some(project) = normalize_project(project) else {
            continue;
        };
        if seen.insert(project.clone()) {
            normalized.push(project);
        }
    }
    normalized
}

fn project_memory_root(memory_root: Option<PathBuf>, project: Option<&str>) -> PathBuf {
    memory_root.unwrap_or_else(|| {
        project
            .map(|project| PathBuf::from(".artesian").join(project))
            .unwrap_or_else(|| PathBuf::from(".artesian"))
    })
}

fn project_collection(collection: Option<String>, project: Option<&str>) -> String {
    collection
        .or_else(|| project.map(sanitize_project_name))
        .unwrap_or_else(|| "artesian-memory".to_string())
}

fn sanitize_project_name(project: &str) -> String {
    project
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || matches!(character, '-' | '_') {
                character.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect::<String>()
        .trim_matches('-')
        .to_string()
}

async fn agents(command: AgentsCommand) -> Result<()> {
    match command {
        AgentsCommand::Refresh { config, cache } => {
            let config = load_config(&config)?;
            let cache =
                cache.unwrap_or_else(|| PathBuf::from(&config.memory.root).join("agents.json"));
            let mut catalog = refresh_agent_catalog(&config.agents, &cache).await?;
            catalog.roles = role_summaries(&load_role_definitions(env::current_dir()?)?);
            println!("{}", serde_json::to_string_pretty(&catalog)?);
        }
    }
    Ok(())
}

async fn hooks(command: HooksCommand) -> Result<()> {
    match command {
        HooksCommand::Install {
            claude,
            codex,
            antigravity,
            scope,
            config,
        } => {
            let install_claude = claude || (!codex && !antigravity);
            if install_claude {
                let report = install_claude_hooks(scope, config.as_deref())?;
                print_claude_hooks_report(&report)?;
            }
            if codex {
                let path = codex_hooks_path(scope)?;
                let changed = install_codex_hooks_at(&path, config.as_deref())?;
                println!(
                    "Codex hooks {}: {}",
                    if changed {
                        "written"
                    } else {
                        "already present"
                    },
                    path.display()
                );
            }
            if antigravity {
                let path = antigravity_hooks_path(scope)?;
                let changed = install_antigravity_hooks_at(&path, config.as_deref())?;
                println!(
                    "Antigravity hooks {}: {}",
                    if changed {
                        "written"
                    } else {
                        "already present"
                    },
                    path.display()
                );
            }
        }
        HooksCommand::Claude { command } => match command {
            HarnessHookCommand::SessionStart {
                config,
                root,
                backend,
            } => harness_session_start("claude-code", config, root, backend).await?,
            HarnessHookCommand::PromptSubmit {
                config,
                root,
                backend,
            } => harness_prompt_submit("claude-code", config, root, backend).await?,
            HarnessHookCommand::PreCompact {
                config,
                root,
                backend,
            } => harness_pre_compact("claude-code", config, root, backend).await?,
            HarnessHookCommand::Stop {
                config,
                root,
                backend,
            } => harness_stop("claude-code", config, root, backend).await?,
        },
        HooksCommand::Codex { command } => match command {
            HarnessHookCommand::SessionStart {
                config,
                root,
                backend,
            } => harness_session_start("codex", config, root, backend).await?,
            HarnessHookCommand::PromptSubmit {
                config,
                root,
                backend,
            } => harness_prompt_submit("codex", config, root, backend).await?,
            HarnessHookCommand::PreCompact {
                config,
                root,
                backend,
            } => harness_pre_compact("codex", config, root, backend).await?,
            HarnessHookCommand::Stop {
                config,
                root,
                backend,
            } => harness_stop("codex", config, root, backend).await?,
        },
        HooksCommand::Antigravity { command } => match command {
            AntigravityHookCommand::SessionStart {
                config,
                root,
                backend,
            } => antigravity_session_start(config, root, backend).await?,
            AntigravityHookCommand::PromptSubmit {
                config,
                root,
                backend,
            } => harness_prompt_submit("antigravity", config, root, backend).await?,
            AntigravityHookCommand::PreCompact {
                config,
                root,
                backend,
            } => harness_pre_compact("antigravity", config, root, backend).await?,
            AntigravityHookCommand::Stop {
                config,
                root,
                backend,
            } => antigravity_stop(config, root, backend).await?,
        },
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ClaudeHooksInstallReport {
    settings_path: PathBuf,
    skill_path: PathBuf,
    settings_changed: bool,
    skill_created: bool,
}

fn build_hook_command(harness: &str, event: &str, config: Option<&Path>) -> String {
    let cfg = config
        .map(|path| path.display().to_string())
        .unwrap_or_else(|| DEFAULT_CONFIG.to_string());
    format!("artesian hooks {harness} {event} --config {cfg} --root .artesian")
}

fn install_claude_hooks(
    scope: HookScope,
    config: Option<&Path>,
) -> Result<ClaudeHooksInstallReport> {
    let settings_path = claude_settings_path(scope)?;
    let skill_path = claude_skill_path(scope)?;
    install_claude_hooks_with_config_at(settings_path, skill_path, config)
}

#[cfg(test)]
fn install_claude_hooks_at(
    settings_path: PathBuf,
    skill_path: PathBuf,
) -> Result<ClaudeHooksInstallReport> {
    install_claude_hooks_with_config_at(settings_path, skill_path, None)
}

fn install_claude_hooks_with_config_at(
    settings_path: PathBuf,
    skill_path: PathBuf,
    config: Option<&Path>,
) -> Result<ClaudeHooksInstallReport> {
    if let Some(parent) = settings_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut root = read_json_object(&settings_path)?;
    let original = root.clone();
    let start_cmd = build_hook_command("claude", "session-start", config);
    let prompt_cmd = build_hook_command("claude", "prompt-submit", config);
    let compact_cmd = build_hook_command("claude", "pre-compact", config);
    let stop_cmd = build_hook_command("claude", "stop", config);
    ensure_hook_command_with_matcher(
        &mut root,
        "SessionStart",
        Some("compact"),
        "artesian hooks claude session-start",
        &start_cmd,
    )?;
    ensure_hook_command_with_matcher(
        &mut root,
        "UserPromptSubmit",
        None,
        "artesian hooks claude prompt-submit",
        &prompt_cmd,
    )?;
    ensure_hook_command_with_matcher(
        &mut root,
        "PreCompact",
        None,
        "artesian hooks claude pre-compact",
        &compact_cmd,
    )?;
    ensure_hook_command_with_matcher(
        &mut root,
        "Stop",
        None,
        "artesian hooks claude stop",
        &stop_cmd,
    )?;
    let settings_changed = root != original;
    if settings_changed {
        write_json(&settings_path, &root)?;
    }

    let skill_created = write_claude_artesian_loop_skill(&skill_path)?;
    Ok(ClaudeHooksInstallReport {
        settings_path,
        skill_path,
        settings_changed,
        skill_created,
    })
}

fn install_codex_hooks_at(hooks_path: &Path, config: Option<&Path>) -> Result<bool> {
    if let Some(parent) = hooks_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut root = read_json_object(hooks_path)?;
    let original = root.clone();
    let start_cmd = build_hook_command("codex", "session-start", config);
    let prompt_cmd = build_hook_command("codex", "prompt-submit", config);
    let compact_cmd = build_hook_command("codex", "pre-compact", config);
    let stop_cmd = build_hook_command("codex", "stop", config);
    ensure_hook_command_with_matcher(
        &mut root,
        "SessionStart",
        Some("startup|compact|clear"),
        "artesian hooks codex session-start",
        &start_cmd,
    )?;
    ensure_hook_command_with_matcher(
        &mut root,
        "UserPromptSubmit",
        None,
        "artesian hooks codex prompt-submit",
        &prompt_cmd,
    )?;
    ensure_hook_command_with_matcher(
        &mut root,
        "PreCompact",
        None,
        "artesian hooks codex pre-compact",
        &compact_cmd,
    )?;
    ensure_hook_command_with_matcher(
        &mut root,
        "Stop",
        None,
        "artesian hooks codex stop",
        &stop_cmd,
    )?;
    let changed = root != original;
    if changed {
        write_json(hooks_path, &root)?;
    }
    Ok(changed)
}

fn resolve_hook_binary_path() -> String {
    let resolved = env::current_exe()
        .ok()
        .filter(|p| p.is_absolute())
        .map(|exe| {
            const CELLAR_STABLE_BIN: &str = "/opt/homebrew/opt/artesian/bin/artesian";
            if exe
                .display()
                .to_string()
                .contains(mcp_doctor::CELLAR_MARKER)
                && Path::new(CELLAR_STABLE_BIN).is_file()
            {
                PathBuf::from(CELLAR_STABLE_BIN)
            } else {
                exe
            }
        });
    match resolved {
        Some(path) => {
            let s = path.display().to_string();
            if s.contains(' ') {
                format!("\"{s}\"")
            } else {
                s
            }
        }
        None => "artesian".to_string(),
    }
}

fn build_antigravity_hook_command(event: &str, config: Option<&Path>) -> String {
    let bin = resolve_hook_binary_path();
    match config {
        Some(path) => {
            let cfg = path.display().to_string();
            let cfg = if cfg.contains(' ') {
                format!("\"{cfg}\"")
            } else {
                cfg
            };
            format!("{bin} hooks antigravity {event} --config {cfg}")
        }
        None => format!("{bin} hooks antigravity {event}"),
    }
}

fn remove_legacy_artesian_wrapper_hooks(root: &mut Value) {
    let Some(hooks_obj) = root.get_mut("hooks").and_then(Value::as_object_mut) else {
        return;
    };
    let events: Vec<String> = hooks_obj.keys().cloned().collect();
    for event in events {
        let Some(groups) = hooks_obj.get_mut(&event).and_then(Value::as_array_mut) else {
            continue;
        };
        groups.retain_mut(|group| {
            let Some(handlers) = group.get_mut("hooks").and_then(Value::as_array_mut) else {
                return true;
            };
            handlers.retain(|h| {
                !h.get("command")
                    .and_then(Value::as_str)
                    .is_some_and(|cmd| cmd.contains("hooks antigravity"))
            });
            !handlers.is_empty()
        });
        if groups.is_empty() {
            hooks_obj.remove(&event);
        }
    }
    if hooks_obj.is_empty() {
        root.as_object_mut().map(|m| m.remove("hooks"));
    }
}

fn install_antigravity_hooks_at(hooks_path: &Path, config: Option<&Path>) -> Result<bool> {
    if let Some(parent) = hooks_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut root = read_json_object(hooks_path)?;
    let original = root.clone();
    if !root.is_object() {
        root = json!({});
    }
    // Remove legacy Claude-wrapped "hooks" entries emitted by older releases for Antigravity.
    remove_legacy_artesian_wrapper_hooks(&mut root);
    let start_cmd = build_antigravity_hook_command("session-start", config);
    let prompt_cmd = build_antigravity_hook_command("prompt-submit", config);
    let stop_cmd = build_antigravity_hook_command("stop", config);
    if let Some(map) = root.as_object_mut() {
        map.insert(
            "artesian-memory".to_string(),
            json!({
                "SessionStart": [
                    { "type": "command", "command": start_cmd, "timeout": 10 }
                ],
                "PreInvocation": [
                    { "type": "command", "command": prompt_cmd, "timeout": 5 }
                ],
                "Stop": [
                    { "type": "command", "command": stop_cmd, "timeout": 10 }
                ]
            }),
        );
    }
    let changed = root != original;
    if changed {
        write_json(hooks_path, &root)?;
    }
    Ok(changed)
}

fn codex_hooks_path(scope: HookScope) -> Result<PathBuf> {
    match scope {
        HookScope::User => Ok(home_dir()?.join(".codex").join("hooks.json")),
        HookScope::Project => Ok(PathBuf::from(".codex").join("hooks.json")),
    }
}

fn antigravity_hooks_path(scope: HookScope) -> Result<PathBuf> {
    match scope {
        HookScope::User => Ok(home_dir()?
            .join(".gemini")
            .join("config")
            .join("hooks.json")),
        HookScope::Project => Ok(PathBuf::from(".agents").join("hooks.json")),
    }
}

fn print_claude_hooks_report(report: &ClaudeHooksInstallReport) -> Result<()> {
    println!(
        "Claude Code hooks {}: {}",
        if report.settings_changed {
            "written"
        } else {
            "already present"
        },
        report.settings_path.display()
    );
    println!("SessionStart command: {CLAUDE_SESSION_START_COMMAND}");
    println!("PreCompact command: {CLAUDE_PRE_COMPACT_COMMAND}");
    println!(
        "Claude Code skill {}: {}",
        if report.skill_created {
            "written"
        } else {
            "already present"
        },
        report.skill_path.display()
    );
    println!(
        "hooks JSON:\n{}",
        serde_json::to_string_pretty(&claude_hooks_json())?
    );
    println!("skill content:\n{CLAUDE_ARTESIAN_LOOP_SKILL}");
    Ok(())
}

fn claude_settings_path(scope: HookScope) -> Result<PathBuf> {
    match scope {
        HookScope::User => Ok(home_dir()?.join(".claude").join("settings.json")),
        HookScope::Project => Ok(PathBuf::from(".claude").join("settings.json")),
    }
}

fn claude_skill_path(scope: HookScope) -> Result<PathBuf> {
    match scope {
        HookScope::User => Ok(home_dir()?
            .join(".claude")
            .join("skills")
            .join("artesian-loop")
            .join("SKILL.md")),
        HookScope::Project => Ok(PathBuf::from(".claude")
            .join("skills")
            .join("artesian-loop")
            .join("SKILL.md")),
    }
}

fn claude_hooks_json() -> Value {
    json!({
        "hooks": {
            "SessionStart": [
                {
                    "matcher": "compact",
                    "hooks": [
                        command_hook(CLAUDE_SESSION_START_COMMAND)
                    ]
                }
            ],
            "PreCompact": [
                {
                    "hooks": [
                        command_hook(CLAUDE_PRE_COMPACT_COMMAND)
                    ]
                }
            ]
        }
    })
}

fn command_hook(command: &str) -> Value {
    json!({
        "type": "command",
        "command": command
    })
}

fn ensure_hook_command_with_matcher(
    root: &mut Value,
    event: &str,
    matcher: Option<&str>,
    replace_prefix: &str,
    command: &str,
) -> Result<bool> {
    if !root.is_object() {
        *root = json!({});
    }
    let hooks = ensure_object(root, "hooks")?;
    let event_value = hooks
        .entry(event.to_string())
        .or_insert_with(|| Value::Array(Vec::new()));
    let event_groups = event_value
        .as_array_mut()
        .with_context(|| format!("hooks.{event} must be a JSON array"))?;

    let mut changed = false;
    let mut existing_groups_to_remove = Vec::new();
    let mut has_exact_isolated_group = false;

    for (idx, group) in event_groups.iter().enumerate() {
        let Some(handlers) = group.get("hooks").and_then(Value::as_array) else {
            continue;
        };
        if handlers.is_empty() {
            continue;
        }
        let matcher_matches = group
            .as_object()
            .and_then(|object| object.get("matcher"))
            .and_then(Value::as_str)
            == matcher;
        let is_artesian_cmd = |handler: &Value| {
            handler
                .get("type")
                .and_then(Value::as_str)
                .is_some_and(|hook_type| hook_type == "command")
                && handler
                    .get("command")
                    .and_then(Value::as_str)
                    .is_some_and(|existing| {
                        existing == command || existing.starts_with(replace_prefix)
                    })
        };
        // Only touch groups owned exclusively by Artesian; never mutate third-party
        // (e.g. Orca / piaduct-guard) hook groups.
        let owned_by_artesian = handlers.iter().all(is_artesian_cmd);
        if !owned_by_artesian {
            continue;
        }
        if matcher_matches
            && handlers.len() == 1
            && handlers[0].get("command").and_then(Value::as_str) == Some(command)
            && !has_exact_isolated_group
        {
            has_exact_isolated_group = true;
        } else {
            existing_groups_to_remove.push(idx);
        }
    }

    if !existing_groups_to_remove.is_empty() {
        for idx in existing_groups_to_remove.into_iter().rev() {
            event_groups.remove(idx);
        }
        changed = true;
    }

    if !has_exact_isolated_group {
        let handler = command_hook(command);
        let group = if let Some(matcher_value) = matcher {
            json!({ "matcher": matcher_value, "hooks": [handler] })
        } else {
            json!({ "hooks": [handler] })
        };
        event_groups.push(group);
        changed = true;
    }
    Ok(changed)
}

fn write_claude_artesian_loop_skill(path: &Path) -> Result<bool> {
    if path.exists() {
        return Ok(false);
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, CLAUDE_ARTESIAN_LOOP_SKILL)?;
    Ok(true)
}

async fn spawn(
    role: &str,
    agent: &str,
    args: Vec<String>,
    model: Option<String>,
    timeout_seconds: u64,
) -> Result<()> {
    let role = Role::from_str(role)?;
    let cwd = env::current_dir()?;
    let supervisor = ProcessSupervisor::default_for_current_dir();
    let reaped = supervisor.reap_stale()?;
    if reaped.terminated > 0 {
        eprintln!(
            "reaped stale process groups before spawn: terminated={}",
            reaped.terminated
        );
    }
    let request = SpawnRequest {
        role,
        agent: agent.to_string(),
        model,
        working_dir: Some(cwd.display().to_string()),
        resume_packet: None,
    };
    let process = ProcessAgent::new(
        ProcessAgentConfig::new(agent)
            .with_agent_id(agent)
            .with_args(args)
            .with_working_dir(cwd)
            .with_registry_dir(supervisor.registry_dir().to_path_buf())
            .with_timeout(Duration::from_secs(timeout_seconds)),
    );
    let session = process.spawn(request.clone()).await?;
    let response = process
        .send(
            &session,
            artesian_core::AgentMessage {
                content: String::new(),
            },
        )
        .await?;
    println!(
        "spawn completed: role={} agent={} cwd={}",
        request.role.canonical_alias(),
        request.agent,
        request.working_dir.as_deref().unwrap_or(".")
    );
    if !response.content.is_empty() {
        print!("{}", response.content);
    }
    Ok(())
}

async fn run_orchestrator(
    config_path: PathBuf,
    root: Option<PathBuf>,
    dry_run: bool,
    once: bool,
) -> Result<()> {
    let config = load_config(&config_path)?;
    if !matches!(config.mode, Mode::Orchestrate | Mode::Full) {
        bail!(
            "orchestration is disabled for mode {:?}; use orchestrate or full",
            config.mode
        );
    }
    let root = root.unwrap_or_else(|| PathBuf::from(&config.memory.root));
    let repo_root = env::current_dir()?;
    let supervisor = process_supervisor_from_config(&config, &repo_root);
    let reaped = supervisor.reap_stale()?;
    if reaped.terminated > 0 {
        eprintln!(
            "reaped stale process groups before orchestration: terminated={}",
            reaped.terminated
        );
    }
    let mut orchestrator = build_orchestrator(config, root, repo_root, dry_run)?;
    if once {
        let report = tokio::select! {
            report = orchestrator.run_once() => report?,
            signal = shutdown_signal() => {
                let signal = signal?;
                let report = supervisor.terminate_current_owner()?;
                eprintln!(
                    "orchestrator received {signal}; terminated tracked process groups={}",
                    report.terminated
                );
                return Ok(());
            }
        };
        println!(
            "orchestrator tick: dispatched={} completed={} blocked={} idle={}",
            report.dispatched, report.completed, report.blocked, report.idle
        );
    } else {
        let report = tokio::select! {
            report = orchestrator.run_until_idle(100) => report?,
            signal = shutdown_signal() => {
                let signal = signal?;
                let report = supervisor.terminate_current_owner()?;
                eprintln!(
                    "orchestrator received {signal}; terminated tracked process groups={}",
                    report.terminated
                );
                return Ok(());
            }
        };
        println!(
            "orchestrator stopped: ticks={} completed={} blocked={} events={}",
            report.ticks,
            report.completed,
            report.blocked,
            orchestrator.run_log().events.len()
        );
    }
    Ok(())
}

async fn qualify(
    candidate: String,
    goal: Option<String>,
    json_output: bool,
    config: PathBuf,
    root: PathBuf,
    backend: Option<BackendArg>,
) -> Result<()> {
    let acc = load_config(&config)
        .map(|loaded| loaded.acc)
        .unwrap_or_default();
    let backend = open_backend_for_command(&config, root, backend)?;
    let response =
        qualify_memory_candidate(backend.as_ref(), &acc, &candidate, goal.as_deref()).await?;
    if json_output {
        println!("{}", serde_json::to_string_pretty(&response)?);
    } else {
        print_qualify_response(&response);
    }
    Ok(())
}

fn print_qualify_response(response: &QualifyResponse) {
    println!("admitted: {}", response.admitted);
    println!("reason: {}", response.reason);
    if let Some(slot) = &response.slot {
        println!("slot: {slot}");
    }
    println!("score: {:.3}", response.score);
    println!("agreement: {:.3}", response.agreement);
    match response.chance_corrected_agreement {
        Some(value) => println!("chance_corrected_agreement: {value:.3}"),
        None => println!("chance_corrected_agreement: n/a"),
    }
    println!("confidence: {:.3}", response.confidence);
    println!("signals:");
    for signal in &response.signals {
        println!(
            "  {} value={:.3} threshold={:.3} passed={} margin={:.3}",
            signal.name, signal.value, signal.threshold, signal.passed, signal.margin
        );
    }
}

fn parse_record_kind(value: &str) -> std::result::Result<aquifer::RecordKind, String> {
    value
        .trim()
        .to_ascii_lowercase()
        .parse::<aquifer::RecordKind>()
        .map_err(|e| e.to_string())
}

fn parse_relation(json: &str) -> Result<aquifer::Relation, String> {
    let edge: artesian_mcp::RelationRequest =
        serde_json::from_str(json).map_err(|e| format!("invalid relation: {e}"))?;
    if [&edge.subject, &edge.predicate, &edge.object]
        .iter()
        .any(|v| v.trim().is_empty())
    {
        return Err("relation needs nonempty subject, predicate and object".into());
    }
    Ok(edge.into())
}

async fn memory(command: MemoryCommand, raw_args: &[OsString]) -> Result<()> {
    match command {
        MemoryCommand::DeliverOkf { args } => okf::deliver(args).await?,
        MemoryCommand::PublishOkf { args } => okf::publish(args)?,
        MemoryCommand::PublicationSource {
            id,
            source,
            project,
        } => {
            println!(
                "{}",
                aquifer::okf_publication::source_digest(&source, &project, &id)?
            );
        }
        MemoryCommand::ExportOkf {
            args,
            include_history,
        } => okf::exchange(args, okf::Direction::Export { include_history }).await?,
        MemoryCommand::ImportOkf {
            args,
            new_revisions,
        } => okf::exchange(args, okf::Direction::Import { new_revisions }).await?,
        MemoryCommand::CompileOkf { args } => compile_okf::run(args).await?,
        MemoryCommand::CompileCorpus { args } => compile_corpus::run(args).await?,
        MemoryCommand::CheckOkfUpstream { args } => okf_upstream::run(args)?,
        MemoryCommand::MigrateV2 { args } => migrate_v2::run(args).await?,
        MemoryCommand::Store {
            content,
            concept_type,
            title,
            record_kind,
            evidence_ref,
            supersedes_id,
            state_key,
            infer_mode,
            expires_at,
            event_start,
            relations,
            tags,
            node_id,
            source,
            author_id,
            confidence,
            scope,
            agent_id,
            session_id,
            task_id,
            user_id,
            project,
            collection,
            config,
            root,
            backend,
        } => {
            let mut memory_config = memory_config_for_command(&config, root, backend)?;
            apply_collection_override(&mut memory_config, collection)?;
            let project = effective_project(project, &memory_config);
            let backend = open_memory_backend(&memory_config)?;
            let mut tags = tags;
            if let Some(schema) = effective_cli_tag_schema(&memory_config, &project) {
                let outcome = aquifer::apply_tag_schema(&tags, &schema)?;
                for warning in outcome.warnings {
                    eprintln!("warning: {warning}");
                }
                tags = outcome.tags;
            }
            let text_warnings = aquifer::enforce_text_quality(
                &content,
                to_cli_text_policy(memory_config.degraded_text_policy),
            )?;
            for warning in text_warnings {
                eprintln!("warning: {warning}");
            }
            aquifer::enforce_memory_hygiene(
                &content,
                matches!(infer_mode, Some(InferModeArg::Verbatim)),
                evidence_ref.as_deref(),
            )?;
            let mut metadata = std::collections::BTreeMap::new();
            aquifer::stamp_provenance(
                &mut metadata,
                aquifer::WriteProvenance::new("cli:memory.store", None, None),
            );
            apply_v2_store_metadata(
                &mut metadata,
                state_key.as_deref(),
                infer_mode.map(Into::into),
                expires_at.as_deref(),
                event_start.as_deref(),
            )?;
            let memory = qualify_session_store(
                StoreMemory {
                    content,
                    tags,
                    metadata,
                    tier: MemoryTier::L1Atom,
                    node_id,
                    created_at: None,
                    scope: scope.map(Into::into),
                    agent_id,
                    session_id,
                    task_id,
                    user_id,
                    project: Some(project),
                    source,
                    author_id,
                    confidence,
                    relations,
                    record_kind,
                    evidence_ref,
                    supersedes_id,
                }
                .with_concept_fields(concept_type, title),
            )?;
            memory.validate_record_semantics()?;
            validate_cli_store_two_layer(&memory)?;
            let record = aquifer::revision::store_canonical(backend.as_ref(), memory).await?;
            println!("stored memory id={} node_id={}", record.id, record.node_id);
        }
        MemoryCommand::Revise {
            target,
            content,
            expected,
            request_id,
            reason,
        } => {
            let (node, config) = target.resolve()?;
            let text_warnings = aquifer::enforce_text_quality(
                &content,
                to_cli_text_policy(config.degraded_text_policy),
            )?;
            for warning in text_warnings {
                eprintln!("warning: {warning}");
            }
            let backend = open_memory_backend(&config)?;
            let receipt = revise_memory(
                backend.as_ref(),
                aquifer::revision::RevisionIntent {
                    node,
                    expected_generation_id: aquifer::MemoryId::new(expected),
                    request_id,
                    content,
                    preserve_content: false,
                    reason,
                    evidence: None,
                    tag_guard: None,
                    tags: None,
                    add_tags: Vec::new(),
                    remove_tags: Vec::new(),
                    title: None,
                    confidence: None,
                    record_kind: None,
                    evidence_ref: None,
                },
            )
            .await?;
            println!("{}", serde_json::to_string(&receipt)?);
        }
        MemoryCommand::History { target, limit } => {
            let (node, config) = target.resolve()?;
            let backend = open_memory_backend(&config)?;
            let history = aquifer::revision::history(backend.as_ref(), &node, limit).await?;
            println!("{}", serde_json::to_string(&history)?);
        }
        MemoryCommand::Answer {
            question,
            limit,
            config,
            root,
            backend,
        } => {
            let acc = load_config(&config)
                .map(|loaded| loaded.acc)
                .unwrap_or_default();
            let backend = open_backend_for_command(&config, root, backend)?;
            let response =
                artesian_mcp::answer_memory(backend.as_ref(), &acc, &question, limit).await?;
            println!("{}", serde_json::to_string_pretty(&response)?);
        }
        MemoryCommand::Tags {
            project,
            user_id,
            collection,
            config,
            root,
            backend,
        } => {
            let mut memory_config = memory_config_for_command(&config, root, backend)?;
            apply_collection_override(&mut memory_config, collection)?;
            let project = effective_project(project, &memory_config);
            let mut query = MemoryQuery::new("");
            apply_project_scope(&mut query, &project);
            query.user_id.clone_from(&user_id);
            let tags = open_memory_backend(&memory_config)?
                .tag_counts(query)
                .await?;
            let report = serde_json::json!({
                "tags": tags,
                "scope_applied": scope_applied_value(&project, user_id.as_deref(), &memory_config.collection)
            });
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        MemoryCommand::Find {
            query,
            tags,
            limit,
            node_id,
            scope,
            agent_id,
            session_id,
            task_id,
            user_id,
            project,
            record_kind,
            evidence_ref,
            supersedes_id,
            okf_type,
            state_key,
            infer_mode,
            expires_at,
            event_start,
            mode,
            expand,
            mmr,
            mmr_lambda,
            mmr_min_candidates,
            include_archived,
            include_retracted,
            no_track_access,
            collection,
            config,
            root,
            backend,
        } => {
            // Use memory_config_for_command (instead of the one-shot open_backend_for_command)
            // so we have access to collection + track_savings for savings recording.
            let mut memory_config = memory_config_for_command(&config, root, backend)?;
            apply_collection_override(&mut memory_config, collection)?;
            let backend = open_memory_backend(&memory_config)?;
            let diversify = mmr || mmr_lambda.is_some();
            let infer_mode_filter: Option<aquifer::InferMode> = infer_mode.map(Into::into);
            let has_post_filter = evidence_ref.is_some()
                || supersedes_id.is_some()
                || okf_type.is_some()
                || state_key.is_some()
                || infer_mode_filter.is_some()
                || expires_at.is_some()
                || event_start.is_some();
            // For MMR or post-filters, fetch a larger pool so re-ranking/filtering retains hits.
            let fetch_limit = if has_post_filter {
                limit.saturating_mul(8).max(256).max(limit)
            } else if diversify {
                limit.saturating_mul(3).max(mmr_min_candidates).max(limit)
            } else {
                limit
            };
            let mut memory_query = MemoryQuery::new(query)
                .with_limit(fetch_limit)
                .with_tags(tags.all, tags.any);
            memory_query.node_id = node_id;
            memory_query.scope = scope.map(Into::into);
            memory_query.agent_id = agent_id;
            memory_query.session_id = session_id;
            memory_query.task_id = task_id;
            memory_query.record_kind = record_kind;
            if has_post_filter
                && memory_query.text.trim().is_empty()
                && memory_query.sort_by.is_none()
            {
                memory_query.sort_by = Some(aquifer::MemorySort::CreatedDesc);
            }
            let user_id_for_scope = user_id.clone();
            memory_query.user_id = user_id;
            let project = effective_project(project, &memory_config);
            apply_project_scope(&mut memory_query, &project);
            if no_track_access {
                memory_query.track_access = Some(false);
            }
            memory_query.include_archived = include_archived;
            memory_query.include_retracted = include_retracted;
            let search_mode: aquifer::SearchMode = mode.into();
            memory_query.mode = search_mode;
            let expansion_filter = (expand && search_mode == aquifer::SearchMode::Hybrid)
                .then(|| memory_query.clone());
            let mut hits =
                aquifer::find_with_mode(backend.as_ref(), memory_query, search_mode).await?;
            if let Some(ref expected) = evidence_ref {
                hits.retain(|hit| hit.record.evidence_ref.as_deref() == Some(expected.as_str()));
            }
            if let Some(ref expected) = supersedes_id {
                hits.retain(|hit| hit.record.supersedes_id.as_deref() == Some(expected.as_str()));
            }
            if let Some(ref expected) = okf_type {
                hits.retain(|hit| {
                    hit.record
                        .metadata
                        .get("okf_type")
                        .is_some_and(|v| v.eq_ignore_ascii_case(expected))
                });
            }
            if let Some(ref expected) = state_key {
                hits.retain(|hit| {
                    hit.record
                        .metadata
                        .get(aquifer::STATE_KEY_METADATA_KEY)
                        .is_some_and(|v| v == expected.trim())
                });
            }
            if let Some(expected) = infer_mode_filter {
                hits.retain(|hit| {
                    let actual = aquifer::V2Ext::from_metadata(&hit.record.metadata)
                        .ok()
                        .flatten()
                        .and_then(|ext| ext.infer_mode)
                        .unwrap_or(aquifer::InferMode::Extract);
                    actual == expected
                });
            }
            if let Some(ref expected) = expires_at {
                hits.retain(|hit| {
                    hit.record
                        .metadata
                        .get(aquifer::EXPIRES_AT_METADATA_KEY)
                        .is_some_and(|v| timestamps_match(v, expected))
                });
            }
            if let Some(ref expected) = event_start {
                hits.retain(|hit| {
                    hit.record
                        .metadata
                        .get(aquifer::EVENT_START_METADATA_KEY)
                        .is_some_and(|v| timestamps_match(v, expected))
                });
            }
            if has_post_filter && !diversify {
                hits.truncate(limit);
            }
            if diversify {
                hits = aquifer::mmr_diversify_when_large(
                    hits,
                    limit,
                    mmr_lambda.unwrap_or(aquifer::MMR_DEFAULT_LAMBDA),
                    mmr_min_candidates,
                );
            }
            if let Some(filter) = expansion_filter {
                hits = aquifer::expand_scoped_neighbors(
                    backend.as_ref(),
                    hits,
                    aquifer::DEFAULT_GRAPH_HOPS,
                    &filter,
                )
                .await?;
            }
            // ── Token-savings accounting (best-effort, respects track_savings) ──────────
            // CLI `memory find` returns full record content (no truncation), so
            // baseline == returned and saved ≈ 0 — matching the MCP memory.find behaviour.
            // Recording the call still lets `artesian tokens --by-op` show the recall count.
            let baseline_tokens: usize = hits.iter().map(|h| count_tokens(&h.record.content)).sum();
            println!("# scope_applied");
            println!(
                "{}",
                serde_json::to_string(&scope_applied_value(
                    &project,
                    user_id_for_scope.as_deref(),
                    &memory_config.collection
                ))?
            );
            for hit in &hits {
                println!(
                    "{}",
                    format_memory_hit(hit, memory_config.backend == MemoryBackendKind::Okf)
                );
            }
            if !no_track_access {
                record_savings(
                    "memory.find",
                    &memory_config.collection,
                    baseline_tokens,
                    baseline_tokens,
                    memory_config.track_savings,
                );
            }
        }
        MemoryCommand::MarkUsed {
            node_id,
            config,
            root,
            backend,
        } => {
            let memory_config = memory_config_for_command(&config, root, backend)?;
            let backend = open_memory_backend(&memory_config)?;
            match backend.mark_used(&node_id).await? {
                Some(record) => println!(
                    "marked used node_id={} useful_count={}",
                    record.node_id, record.useful_count
                ),
                None => bail!("memory node not found: {node_id}"),
            }
        }
        MemoryCommand::Link {
            from_node_id,
            predicate,
            to_node_id,
            config,
            root,
            backend,
        } => {
            let memory_config = memory_config_for_command(&config, root, backend)?;
            let backend = open_memory_backend(&memory_config)?;
            let record =
                cli_link_memory(backend.as_ref(), &from_node_id, &predicate, &to_node_id).await?;
            println!(
                "linked node_id={} predicate={} target={}",
                record.node_id, predicate, to_node_id
            );
        }
        MemoryCommand::Retag {
            target,
            expected,
            request_id,
            add_tags,
            remove_tags,
            set_tags,
            reason,
        } => {
            let (node, config) = target.resolve()?;
            let project_name = node
                .project
                .clone()
                .unwrap_or_else(|| SHARED_PROJECT.to_string());
            let (add_tags, remove_tags, set_tags) =
                if let Some(schema) = effective_cli_tag_schema(&config, &project_name) {
                    let add = aquifer::apply_tag_schema(&add_tags, &schema)?;
                    for warning in add.warnings {
                        eprintln!("warning: {warning}");
                    }
                    let mut remove_schema = schema.clone();
                    remove_schema.mode = aquifer::TagSchemaMode::Warn;
                    let rem = aquifer::apply_tag_schema(&remove_tags, &remove_schema)?;
                    let set = if let Some(tags) = set_tags {
                        let applied = aquifer::apply_tag_schema(&tags, &schema)?;
                        for warning in applied.warnings {
                            eprintln!("warning: {warning}");
                        }
                        Some(applied.tags)
                    } else {
                        None
                    };
                    (add.tags, rem.tags, set)
                } else {
                    (add_tags, remove_tags, set_tags)
                };
            if !config.require_tags_prefix.is_empty() {
                if let Some(ref tags) = set_tags {
                    for prefix in &config.require_tags_prefix {
                        if !tags.iter().any(|t| t.starts_with(prefix)) {
                            bail!("retag set_tags must retain a tag with prefix {prefix:?}");
                        }
                    }
                } else {
                    for prefix in &config.require_tags_prefix {
                        let removes_prefix = remove_tags.iter().any(|t| t.starts_with(prefix));
                        let adds_prefix = add_tags.iter().any(|t| t.starts_with(prefix));
                        if removes_prefix && !adds_prefix {
                            bail!(
                                "retag remove_tags must not drop required prefix {prefix:?} without a replacement"
                            );
                        }
                    }
                }
            }
            let backend = open_memory_backend(&config)?;
            let receipt = revise_memory(
                backend.as_ref(),
                aquifer::revision::RevisionIntent {
                    node,
                    expected_generation_id: aquifer::MemoryId::new(expected),
                    request_id,
                    content: String::new(),
                    preserve_content: true,
                    reason,
                    evidence: None,
                    tag_guard: None,
                    tags: set_tags,
                    add_tags,
                    remove_tags,
                    title: None,
                    confidence: None,
                    record_kind: None,
                    evidence_ref: None,
                },
            )
            .await?;
            println!(
                "retagged node_id={} generation_id={} request_id={}",
                receipt.node.node_id, receipt.generation_id, receipt.request_id
            );
        }
        MemoryCommand::Forget {
            node_id,
            reason,
            confirm,
            config,
            root,
            backend,
        } => {
            let memory_config = memory_config_for_command(&config, root, backend)?;
            if !memory_config.guards.allow_forget {
                bail!("forget is disabled by [memory.guards].allow_forget = false");
            }
            if memory_config.guards.require_confirm_forget && !confirm {
                bail!("forget on {node_id} requires --confirm");
            }
            let backend = open_memory_backend(&memory_config)?;
            let report = backend.forget(&node_id, &reason).await?;
            println!(
                "forgot node_id={} deleted_points={} scrubbed_artifacts={} audit_recorded={}",
                report.node_id,
                report.deleted_points,
                report.scrubbed_artifacts,
                report.audit_recorded
            );
        }
        MemoryCommand::Lint {
            project,
            limit,
            json: as_json,
            config,
            root,
            backend,
        } => {
            let memory_config = memory_config_for_command(&config, root, backend)?;
            let project = effective_project(project, &memory_config);
            let backend = open_memory_backend(&memory_config)?;
            let mut query = MemoryQuery::new("").with_limit(limit);
            query.track_access = Some(false);
            apply_project_scope(&mut query, &project);
            let hits = backend.find(query).await?;
            let schema = effective_cli_tag_schema(&memory_config, &project);
            let mut issues = Vec::new();
            for hit in hits {
                let mut reasons: Vec<String> = aquifer::inspect_text_quality(&hit.record.content)
                    .into_iter()
                    .map(|f| f.reason)
                    .collect();
                if let Some(ref schema) = schema {
                    let mut warn_schema = schema.clone();
                    warn_schema.mode = aquifer::TagSchemaMode::Warn;
                    if let Ok(outcome) = aquifer::apply_tag_schema(&hit.record.tags, &warn_schema) {
                        reasons.extend(outcome.warnings);
                    }
                }
                if !reasons.is_empty() {
                    issues.push(json!({
                        "node_id": hit.record.node_id,
                        "project": hit.record.project,
                        "reasons": reasons,
                        "preview": hit.record.content.chars().take(120).collect::<String>(),
                    }));
                }
            }
            if as_json {
                println!("{}", serde_json::to_string_pretty(&issues)?);
            } else if issues.is_empty() {
                println!("lint: no issues found (project={project})");
            } else {
                for issue in &issues {
                    println!(
                        "lint: node_id={} reasons={}",
                        issue["node_id"].as_str().unwrap_or(""),
                        issue["reasons"]
                            .as_array()
                            .map(|arr| arr
                                .iter()
                                .filter_map(Value::as_str)
                                .collect::<Vec<_>>()
                                .join("; "))
                            .unwrap_or_default()
                    );
                }
                println!("lint: {} record(s) flagged", issues.len());
            }
        }
        MemoryCommand::Retract {
            node_id,
            reason,
            superseded_by,
            confirm,
            config,
            root,
            backend,
        } => {
            let memory_config = memory_config_for_command(&config, root, backend)?;
            let backend = open_memory_backend(&memory_config)?;
            let Some(existing) = backend.get_node(&node_id).await? else {
                bail!("memory node not found: {node_id}");
            };
            if memory_config.guards.require_confirm_retract_invariant
                && existing.tags.iter().any(|t| t == "invariant")
                && !confirm
            {
                bail!("retracting invariant-tagged node {node_id} requires --confirm");
            }
            if memory_config.guards.require_confirm_cross_agent_retract
                && let Some(owner) = existing.agent_id.as_deref()
                && !confirm
            {
                bail!("retracting node {node_id} owned by agent {owner:?} requires --confirm");
            }
            match backend
                .retract_with_details(&node_id, reason.as_deref(), superseded_by.as_deref())
                .await?
            {
                Some(report) => println!(
                    "retracted node_id={} state={:?} supersede_node_id={}",
                    report.retracted.node_id, report.retracted.state, report.supersede.node_id
                ),
                None => bail!("memory node not found: {node_id}"),
            }
        }
        MemoryCommand::Context {
            query,
            tags,
            limit,
            index_chars,
            goal,
            expand,
            no_track_access,
            project,
            collection,
            config,
            root,
            backend,
        } => {
            let mut memory_config = memory_config_for_command(&config, root, backend)?;
            apply_collection_override(&mut memory_config, collection)?;
            let index = if memory_config.backend == MemoryBackendKind::Okf {
                None // The bundle index can list concepts from other projects.
            } else {
                read_index_slice(&memory_config.root, index_chars)?
            };
            let backend = open_memory_backend(&memory_config)?;
            let project = effective_project(project, &memory_config);
            let mut memory_query = MemoryQuery::new(query)
                .with_limit(limit)
                .with_tags(tags.all, tags.any);
            apply_project_scope(&mut memory_query, &project);
            if no_track_access {
                memory_query.track_access = Some(false);
            }
            // `--goal` returns the bounded goal packet (goal + invariants + relevant memory);
            // otherwise the flat index + hit list.
            if let Some(goal) = goal {
                memory_query.text = goal;
                let recall = loop_recall_for_query(backend.as_ref(), memory_query.clone()).await;
                let packet = assemble_goal_packet_for_query(
                    Some(backend.as_ref()),
                    None,
                    &recall,
                    &memory_query,
                )
                .await;
                println!("# scope_applied");
                println!(
                    "{}",
                    serde_json::to_string(&scope_applied_value(
                        &project,
                        None,
                        &memory_config.collection,
                    ))?
                );
                println!("{packet}");
                return Ok(());
            }
            let expansion_filter = expand.then(|| memory_query.clone());
            let mut hits = backend.find(memory_query).await?;
            if let Some(filter) = expansion_filter {
                hits = aquifer::expand_scoped_neighbors(
                    backend.as_ref(),
                    hits,
                    aquifer::DEFAULT_GRAPH_HOPS,
                    &filter,
                )
                .await?;
            }
            // ── Token-savings accounting (best-effort, respects track_savings) ──────────
            // Baseline = full index.md content + full hit record content.
            // Returned = truncated index slice (`index_chars`) + full hit content.
            // The savings come from index truncation when index.md > index_chars characters.
            let index_baseline_tokens = {
                let full_path = PathBuf::from(&memory_config.root)
                    .join("memory")
                    .join("index.md");
                if index.is_some() && full_path.exists() {
                    count_tokens(&fs::read_to_string(&full_path).unwrap_or_default())
                } else {
                    0
                }
            };
            let index_returned_tokens = index.as_deref().map(count_tokens).unwrap_or(0);
            // CLI context returns full record content (no per-hit truncation).
            let hits_baseline: usize = hits.iter().map(|h| count_tokens(&h.record.content)).sum();
            if let Some(index) = &index {
                println!("# index.md\n{index}");
            }
            println!("# scope_applied");
            println!(
                "{}",
                serde_json::to_string(&scope_applied_value(
                    &project,
                    None,
                    &memory_config.collection
                ))?
            );
            println!("# memory.find");
            for hit in &hits {
                println!(
                    "{}",
                    format_memory_hit(hit, memory_config.backend == MemoryBackendKind::Okf)
                );
            }
            if !no_track_access {
                let metadata = TokenSavingsMetadata::default()
                    .with_project(&project)
                    .with_hits(hits.len());
                record_savings_with_metadata(
                    "memory.context",
                    &memory_config.collection,
                    index_returned_tokens + hits_baseline,
                    index_baseline_tokens + hits_baseline,
                    metadata,
                    memory_config.track_savings,
                );
            }
        }
        MemoryCommand::Distill {
            text,
            file,
            reference_date,
            store,
            config,
            root,
            backend,
        } => distill(text, file, reference_date, store, config, root, backend).await?,
        MemoryCommand::Rebuild {
            from,
            check_coverage,
            config,
            root,
            backend,
        } => {
            let memory_config = memory_config_for_command(&config, root, backend)?;
            let source = from.unwrap_or_else(|| PathBuf::from(&memory_config.root));
            rebuild::run(&memory_config, &source, check_coverage).await?;
        }
        MemoryCommand::Commit {
            query,
            budget_tokens,
            recall_limit,
            min_score,
            config,
            root,
            backend,
        } => {
            let acc = load_config(&config)
                .map(|loaded| loaded.acc)
                .unwrap_or_default();
            let mut headgate_config = HeadgateConfig::from(&acc);
            if let Some(budget) = budget_tokens {
                headgate_config.budget_tokens = budget;
            }
            if let Some(limit) = recall_limit {
                headgate_config.recall_limit = limit;
            }
            if let Some(score) = min_score {
                headgate_config.min_score = score;
            }
            let budget_tokens = headgate_config.budget_tokens;
            let backend = open_backend_for_command(&config, root, backend)?;
            let recall: Arc<dyn RecallStore> = Arc::new(MemoryRecallStore::new(backend));
            let mut headgate = Headgate::new(recall, headgate_config);
            #[cfg(feature = "llm")]
            {
                if let Some(judge) = &acc.judge {
                    let client = headgate::llm_client_from_config(judge)?;
                    headgate =
                        headgate.with_gate(Arc::new(headgate::JudgeQualifyGate::new(client)));
                }
                if let Some(compressor) = &acc.compressor {
                    let client = headgate::llm_client_from_config(compressor)?;
                    headgate =
                        headgate.with_compressor(Arc::new(headgate::LlmCompressor::new(client)));
                }
            }
            let metrics = headgate.cycle(&query).await?;
            println!("# committed context (budget {budget_tokens} tokens)");
            let rendered = headgate.render();
            if rendered.is_empty() {
                println!("(nothing qualified)");
            } else {
                println!("{rendered}");
            }
            println!("\n# metrics");
            println!("{}", serde_json::to_string_pretty(&metrics)?);
        }
        MemoryCommand::Anchor { command } => anchor(command).await?,
        MemoryCommand::Learn {
            title,
            content,
            from,
            tags,
            steps,
            guards,
            config,
            root,
            backend,
        } => {
            let backend = open_backend_for_command(&config, root, backend)?;
            let procedure = learn_procedure_from_args(steps, guards, raw_args)?;

            // Assemble the skill body from --content text and --from file reads.
            let mut body_parts: Vec<String> = Vec::new();
            if let Some(text) = content {
                body_parts.push(text);
            }
            let mut provenance_sources: Vec<String> = Vec::new();
            for src in &from {
                provenance_sources.push(src.clone());
                // Read local files; URLs are recorded as provenance metadata only (no fetch).
                if !src.starts_with("http://") && !src.starts_with("https://") {
                    let text = fs::read_to_string(src)
                        .with_context(|| format!("read --from file {src}"))?;
                    body_parts.push(text.trim().to_string());
                }
            }

            if body_parts.is_empty() {
                bail!(
                    "`artesian learn` requires --content and/or --from <PATH> \
                     to provide the skill body"
                );
            }

            // Canonical body: title as a heading followed by the assembled content.
            let raw_body = body_parts.join("\n\n");
            let body = format!("# {title}\n\n{raw_body}");

            // Stable node_id for idempotency. A procedure participates in identity so adding
            // guarded replay steps to an existing prose skill creates a procedural variant.
            let identity = artesian_mcp::skill_identity_material(&title, &raw_body, &procedure)?;
            let hash = stable_content_hash(&identity);
            let node_id = format!("skill:{hash}");

            // Source provenance: join multiple --from values; fall back to "artesian-learn".
            let source = if provenance_sources.is_empty() {
                Some("artesian-learn".to_string())
            } else {
                Some(provenance_sources.join(", "))
            };

            // Metadata: explicit title key (for structured listing) + sources list when multiple.
            let mut metadata = BTreeMap::<String, String>::new();
            metadata.insert("title".to_string(), title.clone());
            if provenance_sources.len() > 1 {
                metadata.insert("sources".to_string(), provenance_sources.join(", "));
            }
            insert_skill_procedure_metadata(&mut metadata, &procedure)?;

            // Tags: always include "skill"; append caller-supplied extras.
            let mut all_tags = vec![LOOP_SKILL_TAG.to_string()];
            for t in tags {
                if t != LOOP_SKILL_TAG {
                    all_tags.push(t);
                }
            }

            let record = backend
                .store(StoreMemory {
                    content: body,
                    tags: all_tags,
                    metadata,
                    tier: MemoryTier::L2Scenario,
                    node_id: Some(node_id),
                    created_at: None,
                    scope: None,
                    agent_id: None,
                    session_id: None,
                    task_id: None,
                    user_id: None,
                    project: None,
                    source,
                    author_id: None,
                    confidence: None,
                    record_kind: None,
                    evidence_ref: None,
                    supersedes_id: None,
                    relations: Vec::new(),
                })
                .await?;
            println!("learned skill id={} node_id={}", record.id, record.node_id);
        }
        MemoryCommand::Skills {
            by_usage,
            limit,
            config,
            root,
            backend,
        } => {
            let backend = open_backend_for_command(&config, root, backend)?;

            // Tag-only query: fetch all active records tagged "skill".
            // Empty query text with a non-empty tag filter returns all tag-matched records
            // with score 1.0 (see files backend score_record behaviour).
            let mut query = MemoryQuery::new("").with_limit(limit);
            query.tags = vec![LOOP_SKILL_TAG.to_string()];
            let mut hits = backend.find(query).await?;

            if by_usage {
                hits.sort_by_key(|h| std::cmp::Reverse(h.record.access_count));
            }

            if hits.is_empty() {
                println!("no skills found");
            } else {
                for hit in &hits {
                    let title = hit
                        .record
                        .metadata
                        .get("title")
                        .cloned()
                        .unwrap_or_else(|| hit.record.node_id.clone());
                    let last = hit
                        .record
                        .last_access
                        .map(|dt| dt.format("%Y-%m-%d").to_string())
                        .unwrap_or_else(|| "-".to_string());
                    let source = hit.record.source.as_deref().unwrap_or("-");
                    println!(
                        "{}\tusage={}\tsource={}\tlast_access={}",
                        title, hit.record.access_count, source, last
                    );
                }
            }
        }
        MemoryCommand::Evict {
            ttl_days,
            lru,
            min_strength,
            max_keep,
            hard,
            dry_run,
            config,
            root,
            backend,
        } => {
            memory_evict(EvictArgs {
                ttl_days,
                lru,
                min_strength,
                max_keep,
                hard,
                dry_run,
                config,
                root,
                backend,
            })
            .await?
        }
        MemoryCommand::Timeline {
            entity,
            limit,
            config,
            root,
            backend,
        } => {
            let backend = open_backend_for_command(&config, root, backend)?;

            // Gather candidates from both the relation graph (by_entity) and text/vector find.
            // Most records are stored without explicit relations, so find() is the primary path.
            let by_entity_records: Vec<MemoryRecord> = backend.by_entity(&entity).await?;
            let fetch_limit = limit.saturating_mul(5).max(50);
            let find_hits = backend
                .find(MemoryQuery::new(entity.clone()).with_limit(fetch_limit))
                .await?;

            // Merge the two result sets; deduplicate by node_id
            let mut seen: std::collections::HashSet<String> = by_entity_records
                .iter()
                .map(|r| r.node_id.clone())
                .collect();
            let mut all_records: Vec<MemoryRecord> = by_entity_records;
            for hit in find_hits {
                if seen.insert(hit.record.node_id.clone()) {
                    all_records.push(hit.record);
                }
            }

            // Filter to records actually mentioning the entity, sort oldest-first
            let timeline: Vec<MemoryRecord> = entity_timeline(&all_records, &entity)
                .into_iter()
                .take(limit)
                .collect();

            if timeline.is_empty() {
                println!("(no records found for entity: {entity})");
            } else {
                println!("timeline for: {entity}  ({} records)", timeline.len());
                println!("{:-<60}", "");
                for record in &timeline {
                    let date = record.created_at.format("%Y-%m-%d %H:%M:%S UTC");
                    let snippet = if record.content.len() > 120 {
                        format!("{}…", &record.content[..120])
                    } else {
                        record.content.clone()
                    };
                    println!("  {date}  [{}]\n    {snippet}", record.node_id);
                }
            }
        }
    }
    Ok(())
}

async fn skill(command: SkillCommand) -> Result<()> {
    match command {
        SkillCommand::Replay {
            title,
            dry_run,
            execute,
            config,
            root,
            backend,
        } => {
            let memory_config = memory_config_for_command(&config, root, backend)?;
            let backend = open_memory_backend(&memory_config)?;
            let response = artesian_mcp::replay_skill_procedure(
                backend.as_ref(),
                &title,
                execute && !dry_run,
                &memory_config.collection,
                memory_config.track_savings,
            )
            .await?;
            print_skill_replay_response(&response);
        }
    }
    Ok(())
}

fn print_skill_replay_response(response: &artesian_mcp::SkillReplayResponse) {
    println!("# skill replay: {}", response.title);
    if let Some(node_id) = &response.node_id {
        println!("node_id={node_id}");
    }
    println!(
        "status={} execute={} fallback={}",
        response.status, response.execute, response.fallback
    );
    println!("{}", response.message);
    for step in &response.steps {
        println!("step {}:", step.index);
        if let Some(guard) = &step.guard {
            println!("  guard: {guard}");
            println!("  guard_status={}", step.guard_status);
            print_replay_output("guard_output", step.guard_output.as_deref());
        } else {
            println!("  guard_status=not-run");
        }
        println!("  run: {}", step.run);
        println!("  run_status={}", step.run_status);
        print_replay_output("run_output", step.run_output.as_deref());
    }
}

fn print_replay_output(label: &str, output: Option<&str>) {
    let Some(output) = output.filter(|output| !output.is_empty()) else {
        return;
    };
    let indented = output.replace('\n', "\n    ");
    println!("  {label}: {indented}");
}

fn learn_procedure_from_args(
    steps: Vec<String>,
    guards: Vec<String>,
    raw_args: &[OsString],
) -> Result<Vec<ProcedureStep>> {
    let procedure = match parse_learn_procedure_from_raw_args(raw_args)? {
        Some(procedure) => procedure,
        None => procedure_from_ordinal_args(steps, guards)?,
    };
    artesian_mcp::normalize_skill_procedure(procedure)
}

fn parse_learn_procedure_from_raw_args(
    raw_args: &[OsString],
) -> Result<Option<Vec<ProcedureStep>>> {
    let Some(start) = raw_args
        .windows(2)
        .position(|pair| pair[0].to_str() == Some("memory") && pair[1].to_str() == Some("learn"))
    else {
        return Ok(None);
    };

    let mut procedure = Vec::<ProcedureStep>::new();
    let mut current_step: Option<usize> = None;
    let mut index = start + 2;
    while index < raw_args.len() {
        let arg = os_arg_to_string(&raw_args[index], "argument")?;
        if arg == "--step" {
            let run = raw_value_after(raw_args, index, "--step")?;
            procedure.push(ProcedureStep::new(run, None));
            current_step = Some(procedure.len() - 1);
            index += 2;
            continue;
        }
        if let Some(run) = arg.strip_prefix("--step=") {
            procedure.push(ProcedureStep::new(run.to_string(), None));
            current_step = Some(procedure.len() - 1);
            index += 1;
            continue;
        }
        if arg == "--guard" {
            let guard = raw_value_after(raw_args, index, "--guard")?;
            let Some(step_index) = current_step else {
                bail!("--guard must follow a preceding --step");
            };
            attach_guard(&mut procedure, step_index, guard)?;
            index += 2;
            continue;
        }
        if let Some(guard) = arg.strip_prefix("--guard=") {
            let Some(step_index) = current_step else {
                bail!("--guard must follow a preceding --step");
            };
            attach_guard(&mut procedure, step_index, guard.to_string())?;
            index += 1;
            continue;
        }
        index += 1;
    }

    if procedure.is_empty() {
        Ok(None)
    } else {
        Ok(Some(procedure))
    }
}

fn procedure_from_ordinal_args(
    steps: Vec<String>,
    guards: Vec<String>,
) -> Result<Vec<ProcedureStep>> {
    if guards.len() > steps.len() {
        bail!("--guard requires a preceding --step");
    }
    Ok(steps
        .into_iter()
        .enumerate()
        .map(|(index, run)| ProcedureStep::new(run, guards.get(index).cloned()))
        .collect())
}

fn attach_guard(procedure: &mut [ProcedureStep], step_index: usize, guard: String) -> Result<()> {
    let step = procedure
        .get_mut(step_index)
        .with_context(|| format!("missing procedure step {}", step_index + 1))?;
    if step.guard.is_some() {
        bail!("procedure step {} already has a guard", step_index + 1);
    }
    step.guard = Some(guard);
    Ok(())
}

fn raw_value_after(raw_args: &[OsString], index: usize, option: &str) -> Result<String> {
    let value = raw_args
        .get(index + 1)
        .with_context(|| format!("{option} requires a value"))?;
    os_arg_to_string(value, option)
}

fn os_arg_to_string(value: &OsString, label: &str) -> Result<String> {
    value
        .to_str()
        .map(str::to_string)
        .with_context(|| format!("{label} is not valid UTF-8"))
}

/// Bundled arguments for the `memory evict` sub-command (avoids a 9-arg function).
struct EvictArgs {
    ttl_days: Option<f32>,
    lru: bool,
    min_strength: Option<f32>,
    max_keep: Option<usize>,
    hard: bool,
    dry_run: bool,
    config: std::path::PathBuf,
    root: PathBuf,
    backend: Option<BackendArg>,
}

async fn collect_records_for_eviction(
    backend: &dyn MemoryBackend,
    default_project: Option<&str>,
) -> Result<Vec<MemoryRecord>> {
    let mut projects = BTreeSet::new();
    projects.insert(SHARED_PROJECT.to_string());
    if let Some(proj) = default_project.and_then(normalize_project) {
        projects.insert(proj);
    }
    if let Ok(discovered) = backend.projects().await {
        for proj in discovered {
            if let Some(norm) = normalize_project(proj) {
                projects.insert(norm);
            }
        }
    }
    let mut seen = BTreeSet::new();
    let mut records = Vec::new();
    for project in projects {
        let mut q = MemoryQuery::new("").with_limit(usize::MAX);
        q.project = Some(project);
        q.include_archived = true;
        q.include_retracted = false;
        q.track_access = Some(false);
        q.sort_by = Some(aquifer::MemorySort::CreatedDesc);
        for hit in backend.find(q).await? {
            if seen.insert(hit.record.id.to_string()) {
                records.push(hit.record);
            }
        }
    }
    Ok(records)
}

fn unwrap_cli_node_endpoint(endpoint: &str) -> &str {
    let mut current = endpoint.trim();
    while let Some(stripped) = aquifer::graph::direct_target_node_id(current) {
        current = stripped.trim();
    }
    current
}

fn validate_cli_evidence_ref(evidence_ref: Option<&str>) -> Result<()> {
    if let Some(raw) = evidence_ref {
        let trimmed = raw.trim();
        let unwrapped = unwrap_cli_node_endpoint(trimmed);
        if aquifer::task_ref::is_work_item_or_task_target(unwrapped) {
            bail!(
                "evidence_ref {trimmed:?} is forbidden: evidence references must be external evidence (doc:<id>, immutable commit/PR URL, SHA-256 digest), never logical work_item: or task: nodes"
            );
        }
    }
    Ok(())
}

fn validate_cli_two_layer_relation(
    entity_kind: Option<&str>,
    asserting_node_id: &str,
    relation: &aquifer::Relation,
    target_is_work_item: bool,
) -> Result<()> {
    let unwrapped = aquifer::Relation::new(
        unwrap_cli_node_endpoint(&relation.subject),
        relation.predicate.trim(),
        unwrap_cli_node_endpoint(&relation.object),
        relation.source_node_id.trim(),
    );
    let asserting = unwrap_cli_node_endpoint(asserting_node_id);
    if unwrapped.predicate == "evidenced_by" && target_is_work_item {
        bail!(
            "evidenced_by target {:?} is forbidden: evidenced_by is reserved for validated external evidence references, never logical work_item records",
            relation.object
        );
    }
    aquifer::graph::validate_two_layer_relation(entity_kind, asserting, &unwrapped)?;
    Ok(())
}

fn validate_cli_store_two_layer(memory: &StoreMemory) -> Result<()> {
    validate_cli_evidence_ref(memory.evidence_ref.as_deref())?;
    let entity_kind = memory.metadata.get("entity_kind").map(String::as_str);
    let asserting = memory.node_id.as_deref().unwrap_or("");
    for rel in &memory.relations {
        validate_cli_two_layer_relation(entity_kind, asserting, rel, false)?;
    }
    Ok(())
}

async fn cli_link_memory(
    backend: &dyn MemoryBackend,
    from_node_id: &str,
    predicate: &str,
    to_node_id: &str,
) -> Result<MemoryRecord> {
    let raw_from = unwrap_cli_node_endpoint(from_node_id);
    let raw_to = unwrap_cli_node_endpoint(to_node_id);
    let source_record = backend.get_node(raw_from).await?;
    let target_record = backend.get_node(raw_to).await?;
    let entity_kind = source_record
        .as_ref()
        .and_then(|r| r.metadata.get("entity_kind"))
        .map(String::as_str);
    let asserting = source_record
        .as_ref()
        .map(|r| r.node_id.as_str())
        .unwrap_or(raw_from);
    let target_is_work_item = target_record
        .as_ref()
        .is_some_and(aquifer::graph::is_work_item_record);
    let rel = aquifer::Relation::new(asserting, predicate, raw_to, asserting);
    validate_cli_two_layer_relation(entity_kind, asserting, &rel, target_is_work_item)?;
    Ok(backend.link(from_node_id, predicate, to_node_id).await?)
}

async fn run_evict_on_backend(
    backend: &dyn MemoryBackend,
    policy: &EvictionPolicy,
    default_project: Option<&str>,
    dry_run: bool,
) -> Result<(
    aquifer::EvictionReport,
    usize,
    usize,
    Vec<aquifer::EvictionLogEntry>,
)> {
    let all_records = collect_records_for_eviction(backend, default_project).await?;
    let report = evict(&all_records, policy);
    if dry_run {
        return Ok((report, 0, 0, Vec::new()));
    }
    let records_by_id: BTreeMap<String, &MemoryRecord> = all_records
        .iter()
        .map(|rec| (rec.id.to_string(), rec))
        .collect();
    let mut archived_count = 0usize;
    let mut deleted_count = 0usize;
    let mut deleted_ids = BTreeSet::new();
    let mut pending_log = Vec::new();

    for entry in &report.log_entries {
        match entry.action {
            aquifer::EvictionAction::Archive => {
                let Some(record) = records_by_id.get(&entry.record_id) else {
                    continue;
                };
                let node = aquifer::revision::QualifiedNode::from_record(record);
                match backend
                    .transition_revision(
                        node,
                        vec![record.id.clone()],
                        aquifer::revision::ProjectionChange::Retire,
                    )
                    .await
                {
                    Ok(updated) => {
                        if updated.iter().any(|r| r.state == MemoryState::Archived) {
                            archived_count += 1;
                            pending_log.push(entry.clone());
                        }
                    }
                    Err(error) => {
                        eprintln!(
                            "warning: failed to archive id={} node={}: {error}",
                            entry.record_id, entry.node_id
                        );
                    }
                }
            }
            aquifer::EvictionAction::Delete => {
                let Some(record) = records_by_id.get(&entry.record_id) else {
                    eprintln!(
                        "warning: skipping delete for missing record id={} node={}",
                        entry.record_id, entry.node_id
                    );
                    continue;
                };
                if record.state != MemoryState::Archived {
                    eprintln!(
                        "warning: refusing to hard-delete non-archived record id={} node={} state={:?}",
                        entry.record_id, entry.node_id, record.state
                    );
                    continue;
                }
                if !deleted_ids.insert(record.id.to_string()) {
                    continue;
                }
                // P0 #3: delegate verification and deletion to the backend's single-lock
                // atomic `forget_archived_record` so colliding active/sibling records can
                // never be deleted across separate check-then-delete lock windows.
                match backend.forget_archived_record(&record.id).await {
                    Ok(true) => {
                        deleted_count += 1;
                        pending_log.push(entry.clone());
                    }
                    Ok(false) => {
                        eprintln!(
                            "warning: archived record id={} node={} was already absent",
                            entry.record_id, entry.node_id
                        );
                    }
                    Err(error) => {
                        eprintln!(
                            "warning: refusing atomic hard-delete for id={} node={}: {error}",
                            entry.record_id, entry.node_id
                        );
                    }
                }
            }
        }
    }
    Ok((report, archived_count, deleted_count, pending_log))
}

async fn memory_evict(args: EvictArgs) -> Result<()> {
    let EvictArgs {
        ttl_days,
        lru,
        min_strength,
        max_keep,
        hard,
        dry_run,
        config,
        root,
        backend,
    } = args;
    let memory_config = memory_config_for_command(&config, root, backend)?;
    let backend_handle = open_memory_backend(&memory_config)?;

    let policy = EvictionPolicy {
        ttl_days,
        lru,
        min_strength,
        max_keep,
        hard,
        decay_config: DecayConfig::default(),
    };

    let (report, archived_count, deleted_count, pending_log) = run_evict_on_backend(
        backend_handle.as_ref(),
        &policy,
        memory_config.project.as_deref(),
        dry_run,
    )
    .await?;

    if dry_run {
        println!(
            "dry-run: would archive {} record(s), would delete {} record(s)",
            report.archived, report.deleted
        );
        for entry in &report.log_entries {
            println!(
                "  {:?} id={} node={} strength={:.3} reason={}",
                entry.action,
                entry.record_id,
                entry.node_id,
                entry.retrieval_strength,
                entry.reason
            );
        }
        return Ok(());
    }

    if !pending_log.is_empty()
        && let Err(error) = append_eviction_log(&pending_log)
    {
        eprintln!("warning: failed to write eviction log: {error}");
    }

    println!(
        "eviction complete: archived={archived_count} deleted={deleted_count} (log: ~/.artesian/eviction.jsonl)"
    );
    Ok(())
}

async fn handoff(
    session_id: String,
    user_id: Option<String>,
    task_id: Option<String>,
    config: PathBuf,
    root: PathBuf,
    backend: Option<BackendArg>,
) -> Result<()> {
    let backend = open_backend_for_command(&config, root, backend)?;
    let key = SessionKey::new(user_id, Some(session_id), task_id);
    let store = SessionStore::new(backend);
    let Some(session) = store.load(&key).await? else {
        bail!(
            "no resumable session for user_id={} session_id={} task_id={}",
            key.user_id,
            key.session_id,
            key.task_id
        );
    };
    let packet = WorkingContextBundle::resume_packet_from_session(&session)?;
    println!("{}", serde_json::to_string_pretty(&packet)?);
    Ok(())
}

#[derive(Debug, Default, Deserialize)]
struct HookInput {
    #[serde(alias = "conversationId")]
    session_id: Option<String>,
    #[serde(alias = "rootConversationId")]
    root_session_id: Option<String>,
    cwd: Option<String>,
    source: Option<String>,
    #[serde(alias = "transcriptPath")]
    transcript_path: Option<String>,
    #[serde(alias = "prompt", alias = "lastUserInput")]
    last_user_input: Option<String>,
    #[serde(alias = "assistantMessage")]
    assistant_message: Option<serde_json::Value>,
    #[serde(alias = "lastAssistantMessage")]
    last_assistant_message: Option<serde_json::Value>,
    response: Option<serde_json::Value>,
    #[serde(alias = "invocationNum")]
    invocation_num: Option<u64>,
    #[serde(alias = "continuationActive")]
    continuation_active: Option<bool>,
    #[serde(alias = "terminationReason")]
    termination_reason: Option<String>,
    #[cfg(test)]
    #[serde(alias = "artifactDirectoryPath")]
    artifact_dir: Option<String>,
}

impl HookInput {
    fn assistant_message_text(&self) -> Option<String> {
        [
            self.assistant_message.as_ref(),
            self.last_assistant_message.as_ref(),
            self.response.as_ref(),
        ]
        .into_iter()
        .flatten()
        .filter_map(extract_assistant_text_from_value)
        .find(|text| !text.trim().is_empty())
    }
}

fn extract_assistant_text_from_value(value: &Value) -> Option<String> {
    match value {
        Value::String(s) => {
            let trimmed = s.trim();
            (!trimmed.is_empty()).then(|| s.clone())
        }
        Value::Array(items) => {
            let parts: Vec<String> = items
                .iter()
                .filter_map(extract_assistant_text_from_value)
                .filter(|s| !s.trim().is_empty())
                .collect();
            (!parts.is_empty()).then(|| parts.join("\n"))
        }
        Value::Object(map) => {
            for key in ["text", "content", "message", "parts"] {
                if let Some(val) = map.get(key)
                    && let Some(text) = extract_assistant_text_from_value(val)
                {
                    return Some(text);
                }
            }
            None
        }
        _ => None,
    }
}

fn hook_elapsed_ms(started: std::time::Instant) -> u64 {
    started.elapsed().as_millis().min(u64::MAX as u128) as u64
}

fn hook_state_dir() -> Option<PathBuf> {
    if let Some(override_dir) = env::var_os("ARTESIAN_HOOK_STATE_DIR")
        && !override_dir.is_empty()
    {
        return Some(PathBuf::from(override_dir));
    }
    home_dir().ok().map(|h| h.join(".artesian/hook-state"))
}

fn should_debounce_pre_invocation(harness_name: &str, input: &HookInput) -> bool {
    harness_name == "antigravity" && input.invocation_num.unwrap_or(0) > 0
}

fn is_subagent_input(input: &HookInput) -> bool {
    match (
        input.session_id.as_deref().map(str::trim),
        input.root_session_id.as_deref().map(str::trim),
    ) {
        (Some(sid), Some(rid)) if !sid.is_empty() && !rid.is_empty() => sid != rid,
        _ => false,
    }
}

use hook_filters::is_non_anchor_prompt;

fn apply_v2_store_metadata(
    metadata: &mut BTreeMap<String, String>,
    state_key: Option<&str>,
    infer_mode: Option<aquifer::InferMode>,
    expires_at: Option<&str>,
    event_start: Option<&str>,
) -> Result<()> {
    if let Some(key) = state_key.map(str::trim).filter(|s| !s.is_empty()) {
        metadata.insert(aquifer::STATE_KEY_METADATA_KEY.to_string(), key.to_string());
    }
    if let Some(raw) = event_start.map(str::trim).filter(|s| !s.is_empty()) {
        let parsed = aquifer::v2_ext::validate_rfc3339(aquifer::EVENT_START_METADATA_KEY, raw)?;
        metadata.insert(
            aquifer::EVENT_START_METADATA_KEY.to_string(),
            parsed.to_rfc3339(),
        );
    }
    if let Some(raw) = expires_at.map(str::trim).filter(|s| !s.is_empty()) {
        let parsed = aquifer::v2_ext::validate_rfc3339(aquifer::EXPIRES_AT_METADATA_KEY, raw)?;
        metadata.insert(
            aquifer::EXPIRES_AT_METADATA_KEY.to_string(),
            parsed.to_rfc3339(),
        );
    }
    if let Some(mode) = infer_mode {
        let mut ext = aquifer::V2Ext::from_metadata(metadata)?.unwrap_or_default();
        ext.infer_mode = Some(mode);
        ext.apply_to_metadata(metadata)?;
    }
    Ok(())
}

fn timestamps_match(stored: &str, expected: &str) -> bool {
    if stored.trim() == expected.trim() {
        return true;
    }
    match (
        chrono::DateTime::parse_from_rfc3339(stored.trim()),
        chrono::DateTime::parse_from_rfc3339(expected.trim()),
    ) {
        (Ok(a), Ok(b)) => a.with_timezone(&chrono::Utc) == b.with_timezone(&chrono::Utc),
        _ => false,
    }
}

fn bound_hook_text(text: &str, max_chars: usize) -> String {
    let normalized = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if max_chars == 0 {
        return String::new();
    }
    if normalized.chars().count() <= max_chars {
        return normalized;
    }
    let keep = max_chars.saturating_sub(3);
    let mut out: String = normalized.chars().take(keep).collect();
    out.push_str("...");
    out
}

fn extract_user_text_from_json(value: &Value) -> Option<String> {
    let role = value.get("role").and_then(Value::as_str);
    let entry_type = value.get("type").and_then(Value::as_str);
    let content = if role == Some("user") {
        value.get("content")
    } else if entry_type == Some("user") || entry_type == Some("userMessage") {
        value
            .get("content")
            .or_else(|| value.get("message").and_then(|msg| msg.get("content")))
            .or_else(|| value.get("text"))
    } else if let Some(m) = value.get("message")
        && m.get("role").and_then(Value::as_str) == Some("user")
    {
        m.get("content")
    } else {
        None
    }?;
    if let Some(s) = content.as_str() {
        return Some(s.to_string());
    }
    if let Some(blocks) = content.as_array() {
        let joined = blocks
            .iter()
            .filter_map(|block| {
                let kind = block.get("type").and_then(Value::as_str);
                if kind.is_none() || kind == Some("text") || kind == Some("input_text") {
                    block.get("text").and_then(Value::as_str)
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .join(" ");
        if !joined.trim().is_empty() {
            return Some(joined);
        }
    }
    None
}

fn extract_last_user_prompt_from_transcript(path: &Path) -> Option<String> {
    let mut file = fs::File::open(path).ok()?;
    let len = file.metadata().ok()?.len();
    let start = len.saturating_sub(HOOK_TRANSCRIPT_TAIL_BYTES);
    file.seek(SeekFrom::Start(start)).ok()?;
    let mut buf = Vec::new();
    file.read_to_end(&mut buf).ok()?;
    let text = String::from_utf8_lossy(&buf);
    for line in text.lines().rev() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(value) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        if let Some(candidate) = extract_user_text_from_json(&value)
            && !is_non_anchor_prompt(&candidate)
        {
            return Some(bound_hook_text(&candidate, 240));
        }
    }
    None
}

fn anchor_from_session(session: &Session) -> Option<SessionAnchor> {
    let entries = session.snapshot.get("entries")?.as_array()?;
    let find = |ids: &[&str]| -> Option<String> {
        entries.iter().find_map(|entry| {
            let id = entry.get("id").and_then(Value::as_str)?;
            if ids.contains(&id) {
                entry
                    .get("content")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string)
            } else {
                None
            }
        })
    };
    let task = find(&["anchor-current-task", "anchor-task"])?;
    let next = find(&["anchor-next-step", "anchor-next"])
        .unwrap_or_else(|| "continue from current task".to_string());
    let mut anchor = SessionAnchor::new(task, next);
    anchor.plan_pointer = find(&["anchor-plan-pointer", "anchor-plan"]);
    anchor.last_decisions = entries
        .iter()
        .filter_map(|entry| {
            let id = entry.get("id").and_then(Value::as_str)?;
            if id.starts_with("anchor-decision-") {
                entry
                    .get("content")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string)
            } else {
                None
            }
        })
        .take(3)
        .collect();
    anchor.updated_at = session.updated_at;
    Some(anchor)
}

fn is_fresh_anchor(anchor: &SessionAnchor) -> bool {
    let age_secs = chrono::Utc::now()
        .signed_duration_since(anchor.updated_at)
        .num_seconds();
    age_secs <= HOOK_WORKSPACE_ANCHOR_MAX_AGE_SECS
}

fn format_compact_recovery_markdown(anchor: &SessionAnchor, max_chars: usize) -> String {
    let mut lines = vec!["[Artesian compaction recovery]".to_string()];
    let task = bound_hook_text(&anchor.current_task, 320);
    if !task.is_empty() {
        lines.push(format!("- Task: {task}"));
    }
    let next = bound_hook_text(&anchor.next_step, 240);
    if !next.is_empty() {
        lines.push(format!("- Next: {next}"));
    }
    if let Some(plan) = anchor.plan_pointer.as_deref() {
        let bounded = bound_hook_text(plan, 180);
        if !bounded.is_empty() {
            lines.push(format!("- Plan: {bounded}"));
        }
    }
    let decisions: Vec<String> = anchor
        .last_decisions
        .iter()
        .filter(|d| !d.trim().is_empty())
        .take(3)
        .map(|d| bound_hook_text(d, 140))
        .collect();
    if !decisions.is_empty() {
        lines.push(format!("- Decisions: {}", decisions.join("; ")));
    }
    let joined = lines.join("\n");
    if joined.chars().count() <= max_chars {
        return joined;
    }
    let keep = max_chars.saturating_sub(3);
    let mut out: String = joined.chars().take(keep).collect();
    out.push_str("...");
    out
}

async fn resolve_hook_recovery_anchor(
    anchor_store: &AnchorAnchorStore,
    backend: Option<&Arc<dyn MemoryBackend>>,
    key: &SessionKey,
    allow_workspace_fallback: bool,
) -> Option<SessionAnchor> {
    if !key.is_default() {
        if let Ok(Some(anchor)) = anchor_store.get_for_session(key).await
            && !is_non_anchor_prompt(&anchor.current_task)
        {
            return Some(anchor);
        }
        if let Some(backend) = backend {
            let store = SessionStore::new(backend.clone());
            if let Ok(Some(session)) = store.load(key).await
                && let Some(anchor) = anchor_from_session(&session)
                && !is_non_anchor_prompt(&anchor.current_task)
            {
                return Some(anchor);
            }
        }
    }
    if allow_workspace_fallback
        && let Ok(Some(anchor)) = anchor_store.get().await
        && is_fresh_anchor(&anchor)
        && !is_non_anchor_prompt(&anchor.current_task)
    {
        return Some(anchor);
    }
    None
}

async fn harness_session_start(
    harness_name: &str,
    config: PathBuf,
    root: PathBuf,
    backend: Option<BackendArg>,
) -> Result<()> {
    let started = std::time::Instant::now();
    let input = read_hook_input()?;
    let source = input.source.as_deref().unwrap_or("");
    let is_recovery = source == "compact" || source == "clear";
    let is_fresh = source.is_empty() || source == "startup";
    if (!is_recovery && !is_fresh) || is_subagent_input(&input) {
        record_hook_telemetry(
            harness_name,
            "session-start",
            None,
            false,
            true,
            hook_elapsed_ms(started),
        );
        println!("{{}}");
        return Ok(());
    }
    let session_id = input
        .session_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    if source == "clear" && session_id.is_none() {
        record_hook_telemetry(
            harness_name,
            "session-start",
            None,
            false,
            true,
            hook_elapsed_ms(started),
        );
        println!("{{}}");
        return Ok(());
    }
    enter_hook_cwd(&input)?;
    let hook_cfg = resolve_hook_config_path_for_cwd(config, input.cwd.as_deref().map(Path::new));
    let memory = memory_config_for_command(&hook_cfg, root, backend)?;
    let project = effective_project(None, &memory);
    let backend_handle = open_memory_backend(&memory).ok();
    if is_recovery {
        let anchor_store = open_anchor_store(&memory);
        let key = SessionKey::new(None, input.session_id.clone(), None);
        let allow_fallback = source == "compact";
        let Some(anchor) = resolve_hook_recovery_anchor(
            &anchor_store,
            backend_handle.as_ref(),
            &key,
            allow_fallback,
        )
        .await
        else {
            record_hook_telemetry(
                harness_name,
                "session-start",
                Some(&project),
                false,
                true,
                hook_elapsed_ms(started),
            );
            println!("{{}}");
            return Ok(());
        };
        let context = format_compact_recovery_markdown(&anchor, HOOK_RECOVERY_MAX_CHARS);
        record_hook_telemetry_with_tokens(
            harness_name,
            "session-start",
            Some(&project),
            true,
            false,
            hook_elapsed_ms(started),
            count_tokens(&context),
        );
        println!(
            "{}",
            serde_json::to_string(&json!({
                "hookSpecificOutput": {
                    "hookEventName": "SessionStart",
                    "additionalContext": context
                }
            }))?
        );
        return Ok(());
    }

    // Fresh startup session: inject up to 5 compact invariant / recent state memories once.
    let now = chrono::Utc::now().timestamp();
    let state_dir = hook_state_dir();
    let mut state = match (state_dir.as_deref(), session_id) {
        (Some(dir), Some(sid)) => hook_filters::load_hook_session_state(dir, sid, now),
        _ => hook_filters::HookSessionState::default(),
    };
    let baseline = match backend_handle.as_ref() {
        Some(bh) => fetch_startup_project_memory(bh, &project, &mut state).await,
        None => None,
    };
    let Some(context) = baseline else {
        record_hook_telemetry(
            harness_name,
            "session-start",
            Some(&project),
            false,
            true,
            hook_elapsed_ms(started),
        );
        println!("{{}}");
        return Ok(());
    };
    if let (Some(dir), Some(sid)) = (state_dir.as_deref(), session_id) {
        hook_filters::save_hook_session_state(dir, sid, &mut state, now);
    }
    record_hook_telemetry_with_tokens(
        harness_name,
        "session-start",
        Some(&project),
        true,
        false,
        hook_elapsed_ms(started),
        count_tokens(&context),
    );
    println!(
        "{}",
        serde_json::to_string(&json!({
            "hookSpecificOutput": {
                "hookEventName": "SessionStart",
                "additionalContext": context
            }
        }))?
    );
    Ok(())
}

async fn harness_pre_compact(
    harness_name: &str,
    config: PathBuf,
    root: PathBuf,
    backend: Option<BackendArg>,
) -> Result<()> {
    let input = read_hook_input()?;
    enter_hook_cwd(&input)?;
    let config = resolve_hook_config_path_for_cwd(config, input.cwd.as_deref().map(Path::new));
    let memory = memory_config_for_command(&config, root.clone(), backend)?;
    let key = SessionKey::new(None, input.session_id.clone(), None);
    let anchor_store = open_anchor_store(&memory);

    let existing = if !key.is_default() {
        anchor_store.get_for_session(&key).await.ok().flatten()
    } else {
        None
    };
    let existing = match existing {
        Some(anchor) => Some(anchor),
        None => match anchor_store.get().await {
            Ok(Some(anchor)) if is_fresh_anchor(&anchor) => Some(anchor),
            _ => None,
        },
    };

    let anchor = if let Some(anchor) = existing {
        if is_non_anchor_prompt(&anchor.current_task) {
            println!("{{}}");
            return Ok(());
        }
        anchor
    } else {
        let prompt = input
            .last_user_input
            .as_deref()
            .filter(|s| !is_non_anchor_prompt(s))
            .map(|s| bound_hook_text(s, 240))
            .or_else(|| {
                input
                    .transcript_path
                    .as_deref()
                    .map(Path::new)
                    .and_then(extract_last_user_prompt_from_transcript)
            });
        let Some(task) = prompt else {
            println!("{{}}");
            return Ok(());
        };
        SessionAnchor::new(task, "continue after compaction")
    };

    // Anchor-only snapshot: avoid burning tokens replaying 8 vector hits into compaction state.
    let _ = anchor_store.set_for_session(&key, anchor.clone()).await;
    if let Ok(backend_handle) = open_memory_backend(&memory) {
        let bundle = hook_recovery_bundle(&anchor, &[]);
        if let Ok(session) = qualify_legacy_checkpoint(bundle, &key, harness_name) {
            let _ = SessionStore::new(backend_handle).store(session).await;
        }
    }
    enqueue_hook_candidate(
        &memory,
        harness_name,
        "pre-compact",
        &anchor.current_task,
        input.session_id.as_deref(),
    );

    println!("{{}}");

    let env_override = env::var("ARTESIAN_DREAM_ON_COMPACT").ok();
    let storm_broken = {
        let now_secs = chrono::Utc::now().timestamp();
        let gov = aquifer::governor::HookGovernor::default();
        let mut gov_state = aquifer::governor::HookGovernorState::default();
        let state_path = hook_state_dir()
            .zip(
                input
                    .session_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty()),
            )
            .map(|(dir, sid)| dir.join(format!("gov-{sid}.json")));
        if let Some(ref p) = state_path
            && let Ok(raw) = fs::read_to_string(p)
            && let Ok(loaded) = serde_json::from_str(&raw)
        {
            gov_state = loaded;
        }
        let verdict = gov.record_compaction(&mut gov_state, now_secs);
        gov.pin_working_set(
            &mut gov_state,
            std::slice::from_ref(&anchor.current_task),
            8,
        );
        if let Some(ref p) = state_path {
            if let Some(parent) = p.parent() {
                let _ = fs::create_dir_all(parent);
            }
            if let Ok(bytes) = serde_json::to_vec(&gov_state) {
                let _ = fs::write(p, bytes);
            }
        }
        matches!(verdict, aquifer::governor::GovernorVerdict::Break { .. })
    };
    if !storm_broken && pre_compact_dream_enabled(&config, env_override.as_deref()) {
        spawn_detached_dream(&config, &root);
    }

    Ok(())
}

fn enqueue_hook_candidate(
    memory: &MemoryConfig,
    harness_name: &str,
    event: &str,
    raw_text: &str,
    session_id: Option<&str>,
) {
    let Ok(queue_dir) = candidate_queue::resolve_queue_dir() else {
        return;
    };
    let project = memory.project.as_deref().unwrap_or(SHARED_PROJECT);
    let boundary = env::var("ARTESIAN_BOUNDARY_ID")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "default".to_string());
    let scope = candidate_queue::QueueScope::new(&memory.collection, project, boundary);
    let _ = candidate_queue::enqueue_candidate(
        &queue_dir,
        &scope,
        harness_name,
        event,
        raw_text,
        session_id,
        chrono::Utc::now(),
        None,
    );
}

fn format_bounded_recall_with_dedup(
    header: &str,
    hits: &[SearchHit],
    max_items: usize,
    max_tokens: usize,
    state: &mut hook_filters::HookSessionState,
) -> Option<String> {
    if hits.is_empty() || max_items == 0 || max_tokens == 0 {
        return None;
    }
    let mut lines = vec![header.to_string()];
    let mut pending: Vec<(String, String)> = Vec::new();
    for hit in hits {
        if pending.len() >= max_items {
            break;
        }
        if hook_filters::is_noise_memory_record(&hit.record)
            || state.injected_node_ids.contains(&hit.record.node_id)
            || pending.iter().any(|(id, _)| id == &hit.record.node_id)
        {
            continue;
        }
        let snippet = bound_hook_text(&hit.record.content, 240);
        if snippet.is_empty() {
            continue;
        }
        let line = format!("- [{}] {snippet}", hit.record.node_id);
        lines.push(line);
        if count_tokens(&lines.join("\n")) > max_tokens {
            lines.pop();
            continue;
        }
        pending.push((hit.record.node_id.clone(), hit.record.content.clone()));
    }
    if pending.is_empty() {
        return None;
    }
    let joined = lines.join("\n");
    if count_tokens(&joined) > max_tokens {
        return None;
    }
    for (node_id, content) in pending {
        state.record_injected(&node_id, &content);
    }
    Some(joined)
}

#[cfg(test)]
fn format_bounded_prompt_recall(hits: &[SearchHit], max_tokens: usize) -> Option<String> {
    let mut ephemeral = hook_filters::HookSessionState::default();
    format_bounded_recall_with_dedup(
        "[Artesian memory context]",
        hits,
        4,
        max_tokens,
        &mut ephemeral,
    )
}

async fn fetch_startup_project_memory(
    backend: &Arc<dyn MemoryBackend>,
    project: &str,
    state: &mut hook_filters::HookSessionState,
) -> Option<String> {
    let deadline =
        tokio::time::Instant::now() + Duration::from_millis(HOOK_STARTUP_MEMORY_TIMEOUT_MS);
    let mut merged: Vec<SearchHit> = Vec::new();
    let mut seen: BTreeSet<String> = state.injected_node_ids.clone();

    let mut inv_query = MemoryQuery::new("invariant").with_limit(5);
    inv_query.tags = vec!["invariant".to_string()];
    inv_query.track_access = Some(false);
    inv_query.latest_only = true;
    inv_query.sort_by = Some(aquifer::MemorySort::UpdatedDesc);
    apply_project_scope(&mut inv_query, project);
    if let Ok(Ok(hits)) = tokio::time::timeout_at(deadline, backend.find(inv_query)).await {
        for hit in hits {
            if !hook_filters::is_noise_memory_record(&hit.record)
                && seen.insert(hit.record.node_id.clone())
            {
                merged.push(hit);
            }
        }
    }

    if merged.len() < 5 && tokio::time::Instant::now() < deadline {
        let mut state_query = MemoryQuery::new("state").with_limit(5);
        state_query.record_kind = Some(aquifer::RecordKind::State);
        state_query.track_access = Some(false);
        state_query.latest_only = true;
        state_query.sort_by = Some(aquifer::MemorySort::UpdatedDesc);
        apply_project_scope(&mut state_query, project);
        if let Ok(Ok(hits)) = tokio::time::timeout_at(deadline, backend.find(state_query)).await {
            for hit in hits {
                if merged.len() >= 5 {
                    break;
                }
                if !hook_filters::is_noise_memory_record(&hit.record)
                    && seen.insert(hit.record.node_id.clone())
                {
                    merged.push(hit);
                }
            }
        }
    }

    format_bounded_recall_with_dedup(
        "[Artesian project memory]",
        &merged,
        5,
        HOOK_STARTUP_MEMORY_MAX_TOKENS,
        state,
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PassiveMarkUsedOutcome {
    Skipped,
    Marked(usize),
    TimedOut,
    Errored,
}

async fn passive_mark_used_from_matched(
    backend: Option<&Arc<dyn MemoryBackend>>,
    state: &mut hook_filters::HookSessionState,
    matched: &[String],
) -> PassiveMarkUsedOutcome {
    if matched.is_empty() {
        return PassiveMarkUsedOutcome::Skipped;
    }
    let Some(backend) = backend else {
        return PassiveMarkUsedOutcome::Errored;
    };
    let deadline =
        tokio::time::Instant::now() + Duration::from_millis(HOOK_STOP_MARK_USED_TIMEOUT_MS);
    let mut marked_count = 0usize;
    let mut timed_out = false;
    let mut errored = false;
    for node_id in matched {
        if tokio::time::Instant::now() >= deadline {
            timed_out = true;
            break;
        }
        match tokio::time::timeout_at(deadline, backend.mark_used(node_id)).await {
            Ok(Ok(Some(_))) => {
                if let Some(hint) = state
                    .recalled_hints
                    .iter_mut()
                    .find(|h| h.node_id == *node_id)
                {
                    hint.used = true;
                }
                marked_count += 1;
            }
            Ok(Ok(None)) => {}
            Ok(Err(_)) => errored = true,
            Err(_) => {
                timed_out = true;
                break;
            }
        }
    }
    if marked_count > 0 {
        PassiveMarkUsedOutcome::Marked(marked_count)
    } else if timed_out {
        PassiveMarkUsedOutcome::TimedOut
    } else if errored {
        PassiveMarkUsedOutcome::Errored
    } else {
        PassiveMarkUsedOutcome::Skipped
    }
}

#[cfg(test)]
async fn passive_mark_used_from_turn(
    backend: Option<&Arc<dyn MemoryBackend>>,
    state: &mut hook_filters::HookSessionState,
    assistant_text: &str,
) -> usize {
    let matched = hook_filters::match_recalled_hints(&state.recalled_hints, assistant_text);
    match passive_mark_used_from_matched(backend, state, &matched).await {
        PassiveMarkUsedOutcome::Marked(count) => count,
        _ => 0,
    }
}

async fn harness_prompt_submit(
    harness_name: &str,
    config: PathBuf,
    root: PathBuf,
    backend: Option<BackendArg>,
) -> Result<()> {
    let started = std::time::Instant::now();
    let input = read_hook_input().unwrap_or_default();
    if should_debounce_pre_invocation(harness_name, &input) || is_subagent_input(&input) {
        record_hook_telemetry(
            harness_name,
            "prompt-submit",
            None,
            false,
            true,
            hook_elapsed_ms(started),
        );
        println!("{{}}");
        return Ok(());
    }
    let raw_prompt = input.last_user_input.as_deref().unwrap_or("");
    let cleaned = hook_filters::strip_host_prompt_wrappers(raw_prompt);
    if cleaned.is_empty()
        || hook_filters::is_trivial_ack(&cleaned)
        || hook_filters::is_non_anchor_prompt(&cleaned)
    {
        record_hook_telemetry(
            harness_name,
            "prompt-submit",
            None,
            false,
            true,
            hook_elapsed_ms(started),
        );
        println!("{{}}");
        return Ok(());
    }
    let _ = enter_hook_cwd(&input);
    let hook_cfg = resolve_hook_config_path_for_cwd(config, input.cwd.as_deref().map(Path::new));
    let Ok(memory) = memory_config_for_command(&hook_cfg, root, backend) else {
        record_hook_telemetry(
            harness_name,
            "prompt-submit",
            None,
            false,
            true,
            hook_elapsed_ms(started),
        );
        println!("{{}}");
        return Ok(());
    };
    let project = effective_project(None, &memory);
    enqueue_hook_candidate(
        &memory,
        harness_name,
        "prompt-submit",
        &cleaned,
        input.session_id.as_deref(),
    );

    let now = chrono::Utc::now().timestamp();
    let session_id = input
        .session_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let state_dir = hook_state_dir();
    let mut state = match (state_dir.as_deref(), session_id) {
        (Some(dir), Some(sid)) => hook_filters::load_hook_session_state(dir, sid, now),
        _ => hook_filters::HookSessionState::default(),
    };

    // Bounded, deduped, empty-suppressed recall; fail open to `{}` on timeout or backend error.
    let recall_context = match open_memory_backend(&memory) {
        Ok(backend_handle) => {
            let mut query = MemoryQuery::new(bound_hook_text(&cleaned, 240)).with_limit(8);
            query.track_access = Some(false);
            apply_project_scope(&mut query, &project);
            match tokio::time::timeout(
                Duration::from_millis(HOOK_PROMPT_RECALL_TIMEOUT_MS),
                backend_handle.find(query),
            )
            .await
            {
                Ok(Ok(hits)) => format_bounded_recall_with_dedup(
                    "[Artesian memory context]",
                    &hits,
                    4,
                    HOOK_PROMPT_RECALL_MAX_TOKENS,
                    &mut state,
                ),
                _ => None,
            }
        }
        Err(_) => None,
    };

    let Some(context) = recall_context else {
        record_hook_telemetry(
            harness_name,
            "prompt-submit",
            Some(&project),
            false,
            true,
            hook_elapsed_ms(started),
        );
        println!("{{}}");
        return Ok(());
    };
    if let (Some(dir), Some(sid)) = (state_dir.as_deref(), session_id) {
        hook_filters::save_hook_session_state(dir, sid, &mut state, now);
    }
    record_hook_telemetry_with_tokens(
        harness_name,
        "prompt-submit",
        Some(&project),
        true,
        false,
        hook_elapsed_ms(started),
        count_tokens(&context),
    );
    if harness_name == "antigravity" {
        println!(
            "{}",
            serde_json::to_string(&json!({
                "injectSteps": [{ "systemMessage": { "systemMessage": context } }]
            }))?
        );
    } else {
        println!(
            "{}",
            serde_json::to_string(&json!({
                "hookSpecificOutput": {
                    "hookEventName": "UserPromptSubmit",
                    "additionalContext": context
                }
            }))?
        );
    }
    Ok(())
}

async fn run_smart_stop(
    harness_name: &str,
    config: PathBuf,
    root: PathBuf,
    backend: Option<BackendArg>,
    update_anchor: bool,
) -> Result<Option<String>> {
    let started = std::time::Instant::now();
    let input = read_hook_input().unwrap_or_default();
    if is_subagent_input(&input) {
        record_hook_telemetry(
            harness_name,
            "stop",
            None,
            false,
            true,
            hook_elapsed_ms(started),
        );
        return Ok(None);
    }
    let prompt = input.last_user_input.as_deref().unwrap_or("");
    let _ = enter_hook_cwd(&input);
    let hook_cfg = resolve_hook_config_path_for_cwd(config, input.cwd.as_deref().map(Path::new));
    let Ok(memory) = memory_config_for_command(&hook_cfg, root, backend) else {
        record_hook_telemetry(
            harness_name,
            "stop",
            None,
            false,
            true,
            hook_elapsed_ms(started),
        );
        return Ok(None);
    };
    let project = effective_project(None, &memory);
    let now = chrono::Utc::now().timestamp();
    let session_id = input
        .session_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let state_dir = hook_state_dir();
    let mut state = match (state_dir.as_deref(), session_id) {
        (Some(dir), Some(sid)) => hook_filters::load_hook_session_state(dir, sid, now),
        _ => hook_filters::HookSessionState::default(),
    };
    let mut state_dirty = false;

    let (transcript_assistant_text, has_memory_write) = input
        .transcript_path
        .as_deref()
        .map(Path::new)
        .and_then(|p| {
            hook_filters::read_transcript_tail(p, hook_filters::HOOK_STOP_TRANSCRIPT_TAIL_BYTES)
        })
        .map(|tail| hook_filters::extract_assistant_turn_from_transcript_tail(&tail))
        .unwrap_or_default();
    let assistant_text = if transcript_assistant_text.trim().is_empty() {
        input.assistant_message_text().unwrap_or_default()
    } else {
        transcript_assistant_text
    };

    // Match recalled hints BEFORE opening the memory backend so non-matching turns stay zero-RPC.
    let matched_hints = if !state.recalled_hints.is_empty() && !assistant_text.trim().is_empty() {
        hook_filters::match_recalled_hints(&state.recalled_hints, &assistant_text)
    } else {
        Vec::new()
    };
    let mark_outcome = if matched_hints.is_empty() {
        PassiveMarkUsedOutcome::Skipped
    } else {
        let backend_handle = open_memory_backend(&memory).ok();
        passive_mark_used_from_matched(backend_handle.as_ref(), &mut state, &matched_hints).await
    };
    let marked_count = match mark_outcome {
        PassiveMarkUsedOutcome::Marked(count) => count,
        _ => 0,
    };
    if marked_count > 0 {
        state_dirty = true;
        record_mark_used_telemetry(
            harness_name,
            "memory.mark_used",
            Some(&project),
            marked_count,
        );
    }

    if update_anchor && !is_non_anchor_prompt(prompt) {
        let anchor_store = open_anchor_store(&memory);
        let key = SessionKey::new(None, input.session_id.clone(), None);
        let mut anchor = anchor_store
            .get_for_session(&key)
            .await
            .ok()
            .flatten()
            .unwrap_or_else(|| SessionAnchor::new("", "continue from last user task"));
        anchor.current_task = bound_hook_text(prompt, 240);
        let _ = anchor_store.set_for_session(&key, anchor).await;
    }

    let salience_text = if !assistant_text.trim().is_empty() {
        assistant_text.as_str()
    } else {
        prompt
    };
    let salience = hook_filters::detect_salience(salience_text).or_else(|| {
        (!is_non_anchor_prompt(prompt))
            .then(|| hook_filters::detect_salience(prompt))
            .flatten()
    });
    if !is_non_anchor_prompt(prompt) || salience.is_some() {
        enqueue_hook_candidate(
            &memory,
            harness_name,
            "stop",
            salience_text,
            input.session_id.as_deref(),
        );
    }

    let env_nudge = env::var("ARTESIAN_STOP_MEMORY_NUDGE").ok();
    let nudge_enabled = stop_memory_nudge_enabled(&hook_cfg, env_nudge.as_deref());
    let emit_nudge = hook_filters::should_emit_stop_memory_nudge(
        nudge_enabled,
        input.continuation_active,
        input.termination_reason.as_deref(),
        salience.is_some(),
        has_memory_write,
        state.nudge_emitted,
    );
    if emit_nudge {
        state.nudge_emitted = true;
        state_dirty = true;
    }
    if state_dirty && let (Some(dir), Some(sid)) = (state_dir.as_deref(), session_id) {
        hook_filters::save_hook_session_state(dir, sid, &mut state, now);
    }
    let acted = emit_nudge || marked_count > 0;
    let nudge_tokens = if emit_nudge {
        count_tokens(hook_filters::HOOK_STOP_NUDGE_REASON)
    } else {
        0
    };
    let kind = if acted {
        headgate::TelemetryEventKind::Hook
    } else {
        match mark_outcome {
            PassiveMarkUsedOutcome::TimedOut => headgate::TelemetryEventKind::HookTimeout,
            PassiveMarkUsedOutcome::Errored => headgate::TelemetryEventKind::HookError,
            _ => headgate::TelemetryEventKind::HookNoop,
        }
    };
    headgate::record_hook_outcome(
        harness_name,
        "stop",
        Some(&project),
        kind,
        acted,
        hook_elapsed_ms(started),
        nudge_tokens,
    );
    Ok(emit_nudge.then(|| hook_filters::HOOK_STOP_NUDGE_REASON.to_string()))
}

async fn harness_stop(
    harness_name: &str,
    config: PathBuf,
    root: PathBuf,
    backend: Option<BackendArg>,
) -> Result<()> {
    if let Some(reason) = run_smart_stop(harness_name, config, root, backend, false).await? {
        println!(
            "{}",
            serde_json::to_string(&json!({ "decision": "continue", "reason": reason }))?
        );
    } else {
        println!("{{}}");
    }
    Ok(())
}

async fn antigravity_session_start(
    config: PathBuf,
    root: PathBuf,
    backend: Option<BackendArg>,
) -> Result<()> {
    let started = std::time::Instant::now();
    let input = read_hook_input()?;
    let session_id = input
        .session_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    if is_subagent_input(&input) || session_id.is_none() {
        record_hook_telemetry(
            "antigravity",
            "session-start",
            None,
            false,
            true,
            hook_elapsed_ms(started),
        );
        println!("{{}}");
        return Ok(());
    }
    let sid = session_id.unwrap_or_default();
    enter_hook_cwd(&input)?;
    let hook_cfg = resolve_hook_config_path_for_cwd(config, input.cwd.as_deref().map(Path::new));
    let memory = memory_config_for_command(&hook_cfg, root, backend)?;
    let project = effective_project(None, &memory);
    let anchor_store = open_anchor_store(&memory);
    let key = SessionKey::new(None, input.session_id.clone(), None);
    let message = if let Some(anchor) =
        resolve_hook_recovery_anchor(&anchor_store, None, &key, false).await
    {
        Some(format_compact_recovery_markdown(
            &anchor,
            HOOK_RECOVERY_MAX_CHARS,
        ))
    } else {
        let now = chrono::Utc::now().timestamp();
        let state_dir = hook_state_dir();
        let mut state = state_dir
            .as_deref()
            .map(|dir| hook_filters::load_hook_session_state(dir, sid, now))
            .unwrap_or_default();
        let baseline = match open_memory_backend(&memory).ok().as_ref() {
            Some(bh) => fetch_startup_project_memory(bh, &project, &mut state).await,
            None => None,
        };
        if baseline.is_some()
            && let Some(dir) = state_dir.as_deref()
        {
            hook_filters::save_hook_session_state(dir, sid, &mut state, now);
        }
        baseline
    };
    let Some(message) = message else {
        record_hook_telemetry(
            "antigravity",
            "session-start",
            Some(&project),
            false,
            true,
            hook_elapsed_ms(started),
        );
        println!("{{}}");
        return Ok(());
    };
    record_hook_telemetry_with_tokens(
        "antigravity",
        "session-start",
        Some(&project),
        true,
        false,
        hook_elapsed_ms(started),
        count_tokens(&message),
    );
    println!(
        "{}",
        serde_json::to_string(&json!({
            "injectSteps": [
                {
                    "systemMessage": {
                        "systemMessage": message
                    }
                }
            ]
        }))?
    );
    Ok(())
}

async fn antigravity_stop(
    config: PathBuf,
    root: PathBuf,
    backend: Option<BackendArg>,
) -> Result<()> {
    if let Some(reason) = run_smart_stop("antigravity", config, root, backend, true).await? {
        println!(
            "{}",
            serde_json::to_string(&json!({ "decision": "continue", "reason": reason }))?
        );
    } else {
        println!("{{\"decision\":\"\"}}");
    }
    Ok(())
}

fn stop_memory_nudge_enabled(config: &Path, env_override: Option<&str>) -> bool {
    match env_override {
        Some("1") | Some("true") | Some("yes") => return true,
        Some("0") | Some("false") | Some("no") => return false,
        _ => {}
    }
    if config.exists()
        && let Ok(text) = fs::read_to_string(config)
        && let Ok(ac) = ArtesianConfig::from_toml(&text)
    {
        return ac.stop_memory_nudge;
    }
    false
}

/// Returns `true` when the detached dream should run after the pre-compact checkpoint.
///
/// Precedence (highest first):
/// 1. `env_override = Some("1" | "true" | "yes")` → enabled.
/// 2. `env_override = Some("0" | "false" | "no")` → disabled (explicit opt-out).
/// 3. `dream_on_compact = true` in `artesian.toml` → enabled.
/// 4. Default → disabled.
///
/// The caller is responsible for reading `ARTESIAN_DREAM_ON_COMPACT` from the environment
/// and passing it as `env_override`; this keeps the function pure and easily testable.
fn pre_compact_dream_enabled(config: &Path, env_override: Option<&str>) -> bool {
    match env_override {
        Some("1") | Some("true") | Some("yes") => return true,
        Some("0") | Some("false") | Some("no") => return false,
        _ => {}
    }
    // Fall back to the config file flag.
    if config.exists()
        && let Ok(text) = fs::read_to_string(config)
        && let Ok(ac) = ArtesianConfig::from_toml(&text)
    {
        return ac.dream_on_compact;
    }
    false
}

/// Spawn `artesian dream` as a fully detached background process (fire-and-forget).
///
/// # Coexistence guarantees
///
/// - The synchronous checkpoint has already completed and its output has been printed
///   before this function is called.  A spawn failure here is logged to stderr and
///   silently swallowed — it never affects the checkpoint result or the hook return.
/// - The dream writes to a timestamped subdirectory of `~/.artesian/dreams/` and
///   never mutates the live store, anchor, or any session file.
/// - The child process runs with inherited stdio redirected to `/dev/null` so it
///   cannot interfere with the hook's stdout (which Claude Code has already read).
fn spawn_detached_dream(config: &Path, root: &Path) {
    let ts = chrono::Utc::now().format("%Y%m%dT%H%M%SZ");
    let dreams_base = dirs_dream_base();
    let out_dir = dreams_base.join(ts.to_string());

    // Resolve the current executable so the child reuses the same binary.
    let exe = env::current_exe().unwrap_or_else(|_| PathBuf::from("artesian"));

    let mut cmd = std::process::Command::new(&exe);
    cmd.arg("dream")
        .arg("--config")
        .arg(config)
        .arg("--root")
        .arg(root)
        .arg("--out")
        .arg(&out_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    // Nothing waits on this child and nothing reaps it, so hand it a deadline it enforces on
    // itself. Without one, a dream that wedges holds its memory backend — embedding model and all
    // — for as long as the machine stays up. Inherited when already set, so operators can tune it.
    if env::var_os(DREAM_MAX_RUNTIME_ENV).is_none() {
        cmd.env(
            DREAM_MAX_RUNTIME_ENV,
            DEFAULT_DREAM_MAX_RUNTIME_SECS.to_string(),
        );
    }

    // Detach on Unix: new process group so the child outlives the hook process.
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }

    match cmd.spawn() {
        Ok(_child) => {
            // Drop the Child handle immediately — we do not wait for it.
            eprintln!(
                "artesian: dream-on-compact: spawned background dream → {}",
                out_dir.display()
            );
        }
        Err(e) => {
            // Non-fatal: the checkpoint already succeeded.
            eprintln!("artesian: dream-on-compact: failed to spawn background dream: {e}");
        }
    }
}

/// Environment variable carrying the dream's self-imposed wall-clock ceiling, in seconds.
const DREAM_MAX_RUNTIME_ENV: &str = "ARTESIAN_DREAM_MAX_RUNTIME_SECS";

/// Ceiling handed to a detached dream. Generous: a large corpus legitimately takes a while, and
/// this is a runaway guard, not a deadline.
const DEFAULT_DREAM_MAX_RUNTIME_SECS: u64 = 3600;

/// Exit if this dream outruns the ceiling its spawner set.
///
/// Only detached dreams get one; a foreground `artesian dream` is left alone unless the operator
/// sets the variable, because someone is watching that one and can stop it themselves.
fn arm_dream_watchdog() {
    let Some(raw) = env::var_os(DREAM_MAX_RUNTIME_ENV) else {
        return;
    };
    let Some(secs) = raw.to_str().and_then(|v| v.trim().parse::<u64>().ok()) else {
        return;
    };
    if secs == 0 {
        return;
    }
    std::thread::Builder::new()
        .name("artesian-dream-watchdog".to_string())
        .spawn(move || {
            std::thread::sleep(std::time::Duration::from_secs(secs));
            eprintln!("artesian: dream exceeded {secs}s; exiting so it cannot linger");
            std::process::exit(1);
        })
        .ok();
}

/// Default directory for dreams written by the pre-compact hook.
fn dirs_dream_base() -> PathBuf {
    dirs_home()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".artesian")
        .join("dreams")
}

/// Portable home-directory resolution (no extra crate dependency).
fn dirs_home() -> Option<PathBuf> {
    env::var_os("HOME")
        .or_else(|| env::var_os("USERPROFILE"))
        .map(PathBuf::from)
}

fn read_hook_input() -> Result<HookInput> {
    if let Ok(mut slot) = PRELOADED_HOOK_INPUT.lock()
        && let Some(input) = slot.take()
    {
        return Ok(input);
    }
    let mut text = String::new();
    std::io::stdin().read_to_string(&mut text)?;
    if text.trim().is_empty() {
        return Ok(HookInput::default());
    }
    Ok(serde_json::from_str(&text).unwrap_or_default())
}

fn enter_hook_cwd(input: &HookInput) -> Result<()> {
    let Some(cwd) = input.cwd.as_deref().filter(|cwd| !cwd.trim().is_empty()) else {
        return Ok(());
    };
    let path = Path::new(cwd);
    if path.is_dir() {
        env::set_current_dir(path).with_context(|| format!("enter hook cwd {cwd}"))?;
    }
    Ok(())
}

fn hook_recovery_bundle(anchor: &SessionAnchor, hits: &[SearchHit]) -> WorkingContextBundle {
    let mut entries = vec![
        SnapshotEntry::now(
            "anchor-current-task",
            "task-state",
            anchor.current_task.clone(),
            1.0,
        ),
        SnapshotEntry::now(
            "anchor-next-step",
            "task-state",
            anchor.next_step.clone(),
            1.0,
        ),
    ];
    if let Some(plan_pointer) = anchor
        .plan_pointer
        .as_ref()
        .filter(|value| !value.is_empty())
    {
        entries.push(SnapshotEntry::now(
            "anchor-plan-pointer",
            "task-state",
            plan_pointer.clone(),
            1.0,
        ));
    }
    for (index, decision) in anchor.last_decisions.iter().enumerate() {
        if decision.trim().is_empty() {
            continue;
        }
        entries.push(SnapshotEntry::now(
            format!("anchor-decision-{index}"),
            "decision",
            decision.clone(),
            1.0,
        ));
    }
    for (index, hit) in hits.iter().enumerate() {
        let mut entry = SnapshotEntry::now(
            format!("memory-hit-{index}"),
            "fact",
            hit.record.content.clone(),
            hit.score,
        );
        entry.unit_ref = Some(hit.record.node_id.clone());
        entries.push(entry);
    }
    let token_count = entries.iter().map(|entry| entry.tokens).sum();
    let lifecycle = entries
        .iter()
        .map(|entry| LifecycleEntry::commit(entry.id.as_str()))
        .collect();
    WorkingContextBundle::new(
        WorkingContextSnapshot {
            schema: vec![
                "decision".to_string(),
                "constraint".to_string(),
                "fact".to_string(),
                "task-state".to_string(),
            ],
            budget_tokens: 4096,
            token_count,
            entries,
        },
        lifecycle,
    )
}

async fn session(command: SessionCommand) -> Result<()> {
    match command {
        SessionCommand::List {
            user_id,
            session_id,
            task_id,
            config,
            root,
            backend,
        } => {
            let memory = memory_config_for_command(&config, root, backend)?;
            let backend = open_memory_backend(&memory)?;
            let summaries = SessionStore::new(backend)
                .with_namespace(memory.project.as_deref())?
                .list(SessionListFilter {
                    namespace: None,
                    user_id,
                    session_id,
                    task_id,
                })
                .await?;
            println!("{}", serde_json::to_string_pretty(&summaries)?);
        }
        SessionCommand::Checkpoint {
            project,
            user_id,
            session_id,
            task_id,
            agent_id,
            current_task,
            next_step,
            last_decisions,
            plan_pointer,
            last_failed_check,
            request_id,
            branch,
            expected_revision,
            max_tokens,
            entry_id,
            entry_content,
            config,
            root,
            backend,
        } => {
            let memory = memory_config_for_command(&config, root, backend)?;
            let backend = open_memory_backend(&memory)?;
            let anchor_store = open_anchor_store(&memory);
            let project = effective_project(project, &memory);
            let scope = aquifer::ResolvedScope::for_project(&project)?;
            let key = SessionKey::new(
                user_id.or_else(|| scope.as_ref().map(|scope| scope.owner.clone())),
                session_id,
                task_id,
            );
            let request = SessionCheckpointRequest {
                collection: None,
                agent_id,
                user_id: Some(key.user_id.clone()),
                session_id: Some(key.session_id.clone()),
                task_id: Some(key.task_id.clone()),
                current_task,
                next_step,
                last_decisions: if last_decisions.is_empty() {
                    None
                } else {
                    Some(last_decisions)
                },
                plan_pointer,
                goal: None,
                last_failed_check,
                limit: None,
                tags_all: Vec::new(),
                tags_any: Vec::new(),
            };
            if let Some(request_id) = request_id {
                let working = WorkingSessionWrite {
                    request_id,
                    branch: branch.unwrap_or_else(|| "main".to_owned()),
                    expected_revision,
                    max_tokens,
                    entry: entry_id
                        .zip(entry_content)
                        .map(|(id, content)| WorkingSessionEntry { id, content }),
                };
                let outcome =
                    governed_checkpoint(backend.as_ref(), &project, &request, &working).await?;
                println!("{}", serde_json::to_string_pretty(&outcome)?);
                return Ok(());
            }
            let anchor_key = match &scope {
                Some(scope) => aquifer::scoped_anchor_key(
                    scope,
                    &key.session_id,
                    &key.task_id,
                    &request.agent_id,
                )?,
                None => key.clone(),
            };
            let anchor =
                prepare_checkpoint_anchor_for_cli(&anchor_store, &anchor_key, &request).await?;
            let session_hits = if let Some(scope) = &scope {
                let mut query =
                    MemoryQuery::new(format!("{} {}", anchor.current_task, anchor.next_step))
                        .with_project(&scope.namespace_path)
                        .with_limit(8);
                query.scope = Some(MemoryScope::Session);
                query.user_id = Some(key.user_id.clone());
                query.session_id = Some(key.session_id.clone());
                query.task_id = Some(key.task_id.clone());
                backend
                    .find(query)
                    .await?
                    .into_iter()
                    .filter(|hit| !aquifer::is_session_record(&hit.record))
                    .collect()
            } else {
                session_scoped_hits_for_cli(backend.as_ref(), &key, 8).await?
            };
            let mut bundle = build_session_bundle_for_cli(
                Some(&anchor),
                &session_hits,
                &[],
                request.last_failed_check.as_deref(),
            );
            bundle.manifest.default_namespace = scope.map(|scope| scope.namespace_path);
            let session = qualify_legacy_checkpoint(bundle, &key, &request.agent_id)?;
            anchor_store.set_for_session(&anchor_key, anchor).await?;
            let summary = SessionStore::new(backend).store(session).await?;
            println!("{}", serde_json::to_string_pretty(&summary)?);
        }
        SessionCommand::Resume {
            task_query,
            user_id,
            branch,
            config,
            root,
            backend,
        } => {
            let memory = memory_config_for_command(&config, root, backend)?;
            let backend = open_memory_backend(&memory)?;
            if let Some(branch) = branch {
                let project = effective_project(None, &memory);
                let Some(matched) = governed_resume_by_task(
                    backend.as_ref(),
                    &project,
                    user_id,
                    &task_query,
                    &WorkingSessionTaskRead { branch },
                )
                .await?
                else {
                    bail!("no admitted checkpoint matched on the requested branch");
                };
                println!("{}", serde_json::to_string_pretty(&matched)?);
                return Ok(());
            }
            let Some(matched) = SessionStore::new(backend)
                .with_namespace(memory.project.as_deref())?
                .load_by_task(&task_query, user_id)
                .await?
            else {
                bail!("no session matched task query {:?}", task_query);
            };
            if !matched.alternatives.is_empty() {
                let alternatives: Vec<_> = matched
                    .alternatives
                    .iter()
                    .map(|(key, updated_at)| {
                        format!(
                            "  {} / {} (updated {})",
                            key.session_id,
                            key.task_id,
                            updated_at.format("%Y-%m-%dT%H:%M:%SZ")
                        )
                    })
                    .collect();
                eprintln!(
                    "note: {} session(s) matched {:?}; resuming most recent ({} / {}). Alternatives:\n{}",
                    matched.alternatives.len() + 1,
                    task_query,
                    matched.session.key.session_id,
                    matched.session.key.task_id,
                    alternatives.join("\n")
                );
            }
            let packet = WorkingContextBundle::resume_packet_from_session(&matched.session)
                .with_context(|| {
                    format!(
                        "restore checkpoint for user_id={} session_id={} task_id={}",
                        matched.session.key.user_id,
                        matched.session.key.session_id,
                        matched.session.key.task_id
                    )
                })?;
            println!("{}", serde_json::to_string_pretty(&packet)?);
        }
        SessionCommand::Lifecycle {
            action,
            user_id,
            session_id,
            task_id,
            branch,
            request_id,
            expected_revision,
            archive_after_seconds,
            config,
            root,
            backend,
        } => {
            let memory = memory_config_for_command(&config, root, backend)?;
            let backend = open_memory_backend(&memory)?;
            let key = SessionKey::new(user_id, Some(session_id), task_id);
            let action = match action {
                SessionLifecycleArg::Close => SessionLifecycleAction::Close,
                SessionLifecycleArg::Archive => SessionLifecycleAction::Archive,
                SessionLifecycleArg::Restore => SessionLifecycleAction::Restore,
            };
            let request = SessionLifecycleRequest {
                action,
                branch: &branch,
                request_id: &request_id,
                expected_revision: &expected_revision,
                archive_after_seconds,
            };
            let project = effective_project(None, &memory);
            let result = change_session_phase(backend.as_ref(), &project, &key, &request).await?;
            println!("{}", serde_json::to_string_pretty(&result)?);
        }
        SessionCommand::Promote {
            user_id,
            session_id,
            task_id,
            branch,
            expected_checkpoint_revision,
            entry_id,
            slot,
            node_id,
            content,
            request_id,
            expected_generation_id,
            reason,
            config,
            root,
            backend,
        } => {
            let memory = memory_config_for_command(&config, root, backend)?;
            let project = effective_project(None, &memory);
            let backend = open_memory_backend(&memory)?;
            let request = SessionPromotionRequest {
                collection: None,
                user_id,
                session_id: Some(session_id),
                task_id,
                branch,
                expected_checkpoint_revision,
                entry_id,
                slot,
                node_id,
                content,
                request_id,
                expected_generation_id,
                reason,
            };
            let outcome = promote_session_entry(backend.as_ref(), &project, &request).await?;
            println!("{}", serde_json::to_string_pretty(&outcome)?);
        }
    }
    Ok(())
}

fn parse_confidence(value: &str) -> std::result::Result<f32, String> {
    let confidence = value
        .parse::<f32>()
        .map_err(|error| format!("confidence must be a number in 0.0..=1.0: {error}"))?;
    if !(0.0..=1.0).contains(&confidence) {
        return Err(format!(
            "confidence must be within 0.0..=1.0, got {confidence}"
        ));
    }
    Ok(confidence)
}

fn format_memory_hit(hit: &SearchHit, native_okf: bool) -> String {
    let mut fields = vec![
        format!("{:.4}", hit.score),
        hit.record.id.to_string(),
        hit.record.node_id.clone(),
        hit.record.content.clone(),
    ];
    if let Some(source) = &hit.record.source {
        fields.push(format!("source={source}"));
    }
    if let Some(author_id) = &hit.record.author_id {
        fields.push(format!("author={author_id}"));
    }
    if hit.record.useful_count > 0 {
        fields.push(format!("useful_count={}", hit.record.useful_count));
    }
    if let Some(session_distance) = hit.telemetry.session_distance {
        fields.push(format!("session_distance={session_distance}"));
    }
    if let Some(confidence) = hit.record.confidence {
        fields.push(format!("confidence={confidence}"));
    }
    if let Some(okf) = aquifer::okf_context(&hit.record, native_okf)
        && let Ok(value) = serde_json::to_string(&okf)
    {
        fields.push(format!("okf={value}"));
    }
    fields.join("\t")
}

async fn anchor(command: AnchorCommand) -> Result<()> {
    match command {
        AnchorCommand::Get {
            scope,
            config,
            root,
        } => {
            let memory = memory_config_for_command(&config, root, None)?;
            let store = open_anchor_store(&memory);
            let anchor = match scope.resolve(memory.project.as_deref())? {
                Some((_, key)) => store.get_for_session(&key).await?,
                None => store.get().await?,
            };
            println!("{}", serde_json::to_string_pretty(&anchor)?);
        }
        AnchorCommand::Set {
            scope,
            current_task,
            next_step,
            plan_pointer,
            last_decisions,
            config,
            root,
        } => {
            let memory = memory_config_for_command(&config, root, None)?;
            let store = open_anchor_store(&memory);
            let mut anchor = SessionAnchor::new(current_task, next_step);
            anchor.plan_pointer = plan_pointer;
            anchor.last_decisions = last_decisions;
            let written = match scope.resolve(memory.project.as_deref())? {
                Some((_, key)) => store.set_for_session(&key, anchor).await?,
                None => store.set(anchor).await?,
            };
            println!("{}", serde_json::to_string_pretty(&written)?);
        }
        AnchorCommand::Recover {
            scope,
            budget_tokens,
            limit,
            config,
            root,
            backend,
        } => {
            let memory = memory_config_for_command(&config, root, backend)?;
            let anchor_store = open_anchor_store(&memory);
            let backend = open_memory_backend(&memory)?;
            let recovered = match scope.resolve(memory.project.as_deref())? {
                Some((scope, key)) => {
                    aquifer::recover_scoped_anchor(
                        &anchor_store,
                        backend.as_ref(),
                        &key,
                        &scope,
                        limit,
                        budget_tokens,
                    )
                    .await?
                }
                None => recover_after_compaction(&anchor_store, backend.as_ref(), limit).await?,
            };
            println!("{}", serde_json::to_string_pretty(&recovered)?);
        }
    }
    Ok(())
}

async fn kit(command: KitCommand) -> Result<()> {
    match command {
        KitCommand::Init { root, vision } => {
            let kit_dir = root.join("kit");
            fs::create_dir_all(&kit_dir).context("create kit directory")?;

            let vision_text = vision
                .as_deref()
                .unwrap_or("(describe the project vision here)");
            let vision_path = kit_dir.join("vision.md");
            if !vision_path.exists() {
                fs::write(
                    &vision_path,
                    format!(
                        "<!-- SPDX-License-Identifier: Apache-2.0 -->\n\n\
# Vision\n\n{vision_text}\n\n\
## Goals\n\n- (list goals here)\n\n\
## Current Phase\n\n- (describe current phase)\n"
                    ),
                )
                .context("write vision.md")?;
            }

            let agents_path = kit_dir.join("agents.md");
            if !agents_path.exists() {
                fs::write(
                    &agents_path,
                    "<!-- SPDX-License-Identifier: Apache-2.0 -->\n\n\
# Agent Roster\n\n\
| Role | Agent | Capabilities |\n\
|---|---|---|\n\
| master | (name) | orchestrate, plan |\n\
| worker | (name) | implement, test |\n\
| judge  | (name) | verify, review |\n",
                )
                .context("write agents.md")?;
            }

            let index_path = kit_dir.join("index.md");
            fs::write(
                &index_path,
                "<!-- SPDX-License-Identifier: Apache-2.0 -->\n\n\
# Loop Memory Kit\n\n\
This kit is the portable anchor-set for this agent loop. Load it at the start of any session.\n\n\
## Contents\n\n\
- [vision.md](vision.md) — project purpose, goals, current phase\n\
- [agents.md](agents.md) — agent roster, roles, capabilities\n\n\
## At session start\n\n\
```sh\n\
artesian memory anchor recover   # restore last anchor + targeted recall\n\
artesian kit status              # print vision + anchor summary\n\
```\n\n\
## Portable across agents\n\n\
This kit works identically in Codex and Claude Code: the MCP tools (`memory.anchor.get`,\n\
`memory.find`) are agent-agnostic. Swap the model; keep the kit.\n",
            )
            .context("write kit/index.md")?;

            println!("kit initialized at {}", kit_dir.display());
            println!("  {}", vision_path.display());
            println!("  {}", agents_path.display());
            println!("  {}", index_path.display());
        }
        KitCommand::Status { root } => {
            let kit_dir = root.join("kit");
            let index_path = kit_dir.join("index.md");
            let vision_path = kit_dir.join("vision.md");
            if vision_path.exists() {
                let text = fs::read_to_string(&vision_path)?;
                let summary: String = text.lines().take(5).collect::<Vec<_>>().join("\n");
                println!("=== vision ===\n{summary}");
            } else {
                println!("kit not initialized — run: artesian kit init");
                return Ok(());
            }
            if index_path.exists() {
                println!("\n=== kit index ===");
                println!("{}", index_path.display());
            }
            let anchor_store = AnchorAnchorStore::new(&root);
            if let Some(anchor) = anchor_store.get().await? {
                println!(
                    "\n=== last anchor ===\ntask: {}\nnext: {}",
                    anchor.current_task, anchor.next_step
                );
            } else {
                println!("\n=== last anchor ===\n(none set)");
            }
        }
        KitCommand::Export {
            root,
            output,
            format,
        } => match format {
            KitFormat::Markdown => {
                let kit_dir = root.join("kit");
                let mut bundle = String::new();
                for name in &["index.md", "vision.md", "agents.md"] {
                    let path = kit_dir.join(name);
                    if path.exists() {
                        bundle.push_str(&format!("# {name}\n\n"));
                        bundle.push_str(&fs::read_to_string(&path)?);
                        bundle.push_str("\n\n---\n\n");
                    }
                }
                let anchor_store = AnchorAnchorStore::new(&root);
                if let Some(anchor) = anchor_store.get().await? {
                    bundle.push_str("# last-anchor\n\n");
                    bundle.push_str(&serde_json::to_string_pretty(&anchor)?);
                    bundle.push('\n');
                }
                match output {
                    Some(path) => {
                        fs::write(&path, &bundle)
                            .with_context(|| format!("write kit bundle to {}", path.display()))?;
                        println!("kit exported to {}", path.display());
                    }
                    None => print!("{bundle}"),
                }
            }
            KitFormat::Bundle => {
                let kit_dir = root.join("kit");
                let anchor = AnchorAnchorStore::new(&root).get().await?;
                let wc_bundle = build_kit_bundle(&kit_dir, anchor.as_ref())?;
                wc_bundle
                    .validate()
                    .context("built an invalid working-context bundle")?;
                let out = output.context("--output <dir> is required for --format bundle")?;
                wc_bundle.write_dir(&out).with_context(|| {
                    format!("write working-context bundle to {}", out.display())
                })?;
                println!(
                    "working-context bundle written to {} ({} entries, {} tokens)",
                    out.display(),
                    wc_bundle.snapshot.entries.len(),
                    wc_bundle.snapshot.token_count
                );
            }
            KitFormat::Ocf => {
                let kit_dir = root.join("kit");
                let anchor = AnchorAnchorStore::new(&root).get().await?;
                let wc_bundle = build_kit_bundle(&kit_dir, anchor.as_ref())?;
                wc_bundle
                    .validate()
                    .context("built an invalid working-context bundle")?;
                let out = output.context("--output <dir> is required for --format ocf")?;
                wc_bundle
                    .write_ocf_dir(&out)
                    .with_context(|| format!("write OCF bundle to {}", out.display()))?;
                println!(
                    "OCF bundle written to {} ({} entries, {} tokens)",
                    out.display(),
                    wc_bundle.snapshot.entries.len(),
                    wc_bundle.snapshot.token_count
                );
            }
        },
        KitCommand::Import { input, root: _root } => {
            let wc_bundle = read_kit_bundle(&input)?;
            println!(
                "=== bundle: {} v{} (units: {}) ===",
                wc_bundle.manifest.format,
                wc_bundle.manifest.version,
                wc_bundle.manifest.unit_source
            );
            println!(
                "committed working context: {} entries, {} / {} tokens, {} lifecycle event(s)\n",
                wc_bundle.snapshot.entries.len(),
                wc_bundle.snapshot.token_count,
                wc_bundle.snapshot.budget_tokens,
                wc_bundle.lifecycle.len()
            );
            println!("{}", wc_bundle.snapshot.render_markdown());
        }
        KitCommand::Validate { input, against } => {
            let wc_bundle = read_kit_bundle(&input)?;
            let mut problems = wc_bundle.schema_issues();
            if let Some(other) = &against {
                let target = read_kit_bundle(other)?;
                problems.extend(
                    wc_bundle.compatibility_issues(
                        &target.snapshot.schema,
                        target.snapshot.budget_tokens,
                    ),
                );
            }
            if problems.is_empty() {
                println!(
                    "OK: {} v{} — {} entries, {} / {} tokens, schema {:?}{}",
                    wc_bundle.manifest.format,
                    wc_bundle.manifest.version,
                    wc_bundle.snapshot.entries.len(),
                    wc_bundle.snapshot.token_count,
                    wc_bundle.snapshot.budget_tokens,
                    wc_bundle.snapshot.schema,
                    if against.is_some() {
                        " — compatible with target"
                    } else {
                        ""
                    }
                );
            } else {
                eprintln!("INCOMPATIBLE ({} issue(s)):", problems.len());
                for problem in &problems {
                    eprintln!("  - {problem}");
                }
                bail!("bundle validation failed");
            }
        }
    }
    Ok(())
}

/// Read a kit bundle from a directory, auto-detecting the OCF four-file layout (`schema.json`
/// present) versus the native working-context bundle layout.
fn read_kit_bundle(dir: &Path) -> Result<WorkingContextBundle> {
    if dir.join("schema.json").exists() {
        WorkingContextBundle::read_ocf_dir(dir)
            .with_context(|| format!("read/validate OCF bundle at {}", dir.display()))
    } else {
        WorkingContextBundle::read_dir(dir)
            .with_context(|| format!("read/validate bundle at {}", dir.display()))
    }
}

/// Build a portable working-context bundle from the on-disk kit (anchors + last session anchor).
/// This is the reference path that turns Artesian's loop memory into the portable layer other
/// runtimes can import; a live ACC session can produce a richer snapshot via
/// `WorkingContextSnapshot::from_ccs`.
fn build_kit_bundle(
    kit_dir: &Path,
    anchor: Option<&SessionAnchor>,
) -> Result<WorkingContextBundle> {
    let mut entries: Vec<SnapshotEntry> = Vec::new();
    for (name, id, slot) in [
        ("vision.md", "vision", "decision"),
        ("agents.md", "agents", "constraint"),
        ("index.md", "index", "task-state"),
    ] {
        let path = kit_dir.join(name);
        if path.exists() {
            let content = fs::read_to_string(&path)
                .with_context(|| format!("read {}", path.display()))?
                .trim()
                .to_string();
            if !content.is_empty() {
                entries.push(SnapshotEntry::now(id, slot, content, 1.0));
            }
        }
    }
    if let Some(anchor) = anchor {
        let task = anchor.current_task.trim();
        if !task.is_empty() {
            entries.push(SnapshotEntry::now("anchor-task", "task-state", task, 1.0));
        }
        let next = anchor.next_step.trim();
        if !next.is_empty() {
            entries.push(SnapshotEntry::now("anchor-next", "task-state", next, 1.0));
        }
    }
    let token_count = entries.iter().map(|entry| entry.tokens).sum();
    let lifecycle = entries
        .iter()
        .map(|entry| LifecycleEntry::commit(entry.id.as_str()))
        .collect();
    let snapshot = WorkingContextSnapshot {
        schema: vec![
            "decision".to_string(),
            "constraint".to_string(),
            "fact".to_string(),
            "task-state".to_string(),
        ],
        budget_tokens: 4096,
        token_count,
        entries,
    };
    Ok(WorkingContextBundle::new(snapshot, lifecycle))
}

fn resolve_cli_task_scope(
    memory: &MemoryConfig,
    requested_project: Option<&str>,
    requested_owner: Option<&str>,
) -> Result<(String, String, String)> {
    let project = requested_project
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            memory
                .project
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
        })
        .ok_or_else(|| {
            anyhow::anyhow!("task scope is unresolved: pass --project or configure memory.project")
        })?;
    let owner_from_flag_or_env = requested_owner
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| {
            std::env::var("ARTESIAN_USER_ID")
                .ok()
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
        });
    if let Some(ns) = aquifer::ResolvedScope::for_project(project)? {
        if ns.boundary_id.is_none() {
            bail!("task namespace {project:?} is ambiguous: missing organization boundary");
        }
        if let Some(explicit_owner) = owner_from_flag_or_env.as_deref()
            && explicit_owner != ns.owner
        {
            bail!(
                "task owner {explicit_owner:?} does not match namespace owner {:?}",
                ns.owner
            );
        }
        let configured_collection = memory.collection.trim();
        if !configured_collection.is_empty() && configured_collection != ns.collection {
            bail!(
                "task collection {configured_collection:?} does not match namespace collection {:?}",
                ns.collection
            );
        }
        return Ok((ns.collection, ns.namespace_path, ns.owner));
    }
    let owner = owner_from_flag_or_env.ok_or_else(|| {
        anyhow::anyhow!(
            "task owner is unresolved for project {project:?}: pass --user-id, set ARTESIAN_USER_ID, or use a canonical namespace (<collection>/<owner>/...)"
        )
    })?;
    let collection = memory.collection.trim();
    if collection.is_empty() {
        bail!("task collection must not be empty");
    }
    Ok((collection.to_string(), project.to_string(), owner))
}

fn open_scoped_task_store(
    source: FilesTaskStore,
    memory_backend: Arc<dyn MemoryBackend>,
    memory_config: &MemoryConfig,
    requested_project: Option<&str>,
    requested_owner: Option<&str>,
) -> Result<VectorTaskStore> {
    let (collection, project, owner) =
        resolve_cli_task_scope(memory_config, requested_project, requested_owner)?;
    VectorTaskStore::scoped(source, memory_backend, collection, project, owner)
        .map_err(|e| anyhow::anyhow!("{e}"))
}

fn open_import_task_store(
    source: FilesTaskStore,
    memory_backend: Arc<dyn MemoryBackend>,
    memory_config: &MemoryConfig,
    project: &str,
    user_id: Option<&str>,
) -> Result<VectorTaskStore> {
    // Reject invalid/ambiguous canonical namespaces or conflicting owners/collections immediately.
    if let Some(ns) = aquifer::ResolvedScope::for_project(project)? {
        if ns.boundary_id.is_none() {
            bail!("task namespace {project:?} is ambiguous: missing organization boundary");
        }
        return open_scoped_task_store(
            source,
            memory_backend,
            memory_config,
            Some(project),
            user_id,
        );
    }
    let has_owner = user_id.is_some_and(|u| !u.trim().is_empty())
        || std::env::var("ARTESIAN_USER_ID").is_ok_and(|u| !u.trim().is_empty());
    if has_owner {
        return open_scoped_task_store(
            source,
            memory_backend,
            memory_config,
            Some(project),
            user_id,
        );
    }
    // For memory-only imports without an owner, leave the task store unbound;
    // `headrace::VectorTaskStore::import_task` fails closed if any task is encountered.
    Ok(VectorTaskStore::new(source, memory_backend))
}

struct BackfillRunOptions {
    user_id: Option<String>,
    project: Option<String>,
    run_consolidate: bool,
    no_link: bool,
}

async fn backfill(
    directory: PathBuf,
    config: PathBuf,
    root: PathBuf,
    backend: Option<BackendArg>,
    options: BackfillRunOptions,
) -> Result<()> {
    let artesian_root = root.clone();
    let memory = memory_config_for_command(&config, root, backend)?;
    let project = effective_project(options.project, &memory);
    if memory.backend == MemoryBackendKind::Qdrant {
        preflight_qdrant_memory(&memory).await?;
    }
    // Deterministic relation extraction is on by default: cheap, no LLM, and makes
    // `neighbors`/`by_entity` return links immediately after import.  Pass `--no-link` to opt out.
    let backend = if options.no_link {
        open_memory_backend(&memory)?
    } else {
        open_memory_backend_with_relations(&memory)?
    };
    let task_store = open_import_task_store(
        FilesTaskStore::new(&memory.root),
        backend.clone(),
        &memory,
        &project,
        options.user_id.as_deref(),
    )?;
    let report = import_directory(
        ImportOptions {
            directory,
            headwater_root: PathBuf::from(&memory.root),
            user_id: options.user_id,
            project: Some(project),
            progress: true,
        },
        backend,
        memory.backend != MemoryBackendKind::Files,
        &task_store,
    )
    .await?;
    let imported = report.memory_imported + report.task_imported;
    let skipped_duplicates = report.memory_skipped_duplicates + report.task_skipped_duplicates;
    let link_note = if options.no_link {
        " (relation extraction disabled via --no-link)"
    } else {
        " (entity relations extracted)"
    };
    println!(
        "backfill scanned={} imported={} skipped_duplicates={} failed={}{}",
        report.scanned,
        imported,
        skipped_duplicates,
        report.failed.len(),
        link_note,
    );
    println!("{}", serde_json::to_string_pretty(&report)?);
    if options.run_consolidate {
        println!("running consolidation pass (--consolidate)…");
        consolidate_after_import(&config, artesian_root).await;
    } else {
        println!(
            "next: run `artesian consolidate --allow-llm` to build higher-tier linked memory with an LLM\n\
             (entity relations were extracted automatically; consolidate adds LLM semantic grouping)"
        );
    }
    Ok(())
}

async fn import_harness_command(
    harness: HarnessArg,
    path: PathBuf,
    project: String,
    config: PathBuf,
    root: PathBuf,
    backend: Option<BackendArg>,
    user_id: Option<String>,
) -> Result<()> {
    let project = normalize_project(project).ok_or_else(|| {
        anyhow::anyhow!("--project is required and must not be empty for import-harness")
    })?;
    let memory = memory_config_for_command(&config, root, backend)?;
    if memory.backend == MemoryBackendKind::Qdrant {
        preflight_qdrant_memory(&memory).await?;
    }
    let backend = open_memory_backend(&memory)?;
    let acc = load_config(&config)
        .map(|loaded| loaded.acc)
        .unwrap_or_default();
    let report = import_harness(
        HarnessImportOptions {
            harness: harness.into(),
            path: path.clone(),
            project,
            user_id,
            gate: HeadgateConfig::from(&acc),
        },
        backend.as_ref(),
    )
    .await?;
    if report.scanned == 0 {
        eprintln!(
            "warning: import-harness scanned 0 files under {} — check the path and layout (Codex: memories/ or sessions/ or flat *.jsonl/*.md; Claude Code: MEMORY.md, memory/*.md, or projects/**/*.jsonl)",
            path.display()
        );
    }
    println!(
        "import-harness harness={} project={} scanned={} candidates={} admitted={} rejected={} imported={} skipped_duplicates={} failed={}",
        report.harness,
        report.project,
        report.scanned,
        report.candidates,
        report.admitted,
        report.rejected,
        report.imported,
        report.skipped_duplicates,
        report.failed.len()
    );
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

async fn onboard(
    project: String,
    directory: PathBuf,
    options: InitOptions,
    config_path: PathBuf,
    user_id: Option<String>,
    no_link: bool,
    run_consolidate: bool,
) -> Result<()> {
    let force_edge = options.force_edge;
    init(options, true).await?;
    let memory = load_config(&config_path)
        .with_context(|| format!("load config {}", config_path.display()))?
        .memory;
    // Deterministic relation extraction is on by default (cheap, no LLM).  --no-link opts out.
    let backend = if force_edge {
        open_qdrant_edge_backend(&memory, !no_link)?
    } else if no_link {
        open_memory_backend(&memory)?
    } else {
        open_memory_backend_with_relations(&memory)?
    };
    let effective_onboard_project = memory.project.clone().unwrap_or_else(|| project.clone());
    let task_store = open_import_task_store(
        FilesTaskStore::new(&memory.root),
        backend.clone(),
        &memory,
        &effective_onboard_project,
        user_id.as_deref(),
    )?;
    let report = import_directory(
        ImportOptions {
            directory,
            headwater_root: PathBuf::from(&memory.root),
            user_id,
            project: Some(effective_onboard_project),
            progress: true,
        },
        backend.clone(),
        memory.backend != MemoryBackendKind::Files,
        &task_store,
    )
    .await?;
    let verification_hits = backend
        .find(MemoryQuery::new("").with_limit(1))
        .await
        .map(|hits| hits.len())
        .unwrap_or_default();
    let link_note = if no_link {
        " (relation extraction disabled via --no-link)"
    } else {
        " (entity relations extracted)"
    };
    println!(
        "onboard project={} collection={} root={} verification_hits={}{}",
        project, memory.collection, memory.root, verification_hits, link_note
    );
    println!("{}", serde_json::to_string_pretty(&report)?);
    if run_consolidate {
        println!("running consolidation pass (--consolidate)…");
        // Use the memory root as the artesian root; consolidate reads it from config anyway.
        consolidate_after_import(&config_path, PathBuf::from(&memory.root)).await;
    } else {
        println!(
            "next: run `artesian consolidate --allow-llm` to build higher-tier linked memory with an LLM\n\
             (entity relations were extracted automatically; consolidate adds LLM semantic grouping)"
        );
    }
    Ok(())
}

async fn migrate_headwater(
    headwater_root: PathBuf,
    config_path: PathBuf,
    new_collection: Option<String>,
    retention_days: u32,
) -> Result<()> {
    let config = load_config(&config_path)?;
    if config.memory.backend != MemoryBackendKind::Qdrant {
        bail!(
            "artesian migrate headwater-bundle currently requires backend = qdrant for atomic alias swap"
        );
    }
    let vector_config = VectorMemoryConfig::new(&config.memory.collection);
    let compat = CollectionCompat::from_config(&vector_config);
    let plan = MigrationPlan {
        headwater_root,
        alias: config.memory.collection.clone(),
        new_collection: new_collection
            .unwrap_or_else(|| default_migration_collection(&config.memory.collection, &compat)),
        retention_days,
        config: vector_config,
    };
    let report = migrate_qdrant(&config.memory, plan).await?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[cfg(not(feature = "sqlite-vec"))]
async fn migrate_rechunk(_config_path: PathBuf) -> Result<()> {
    bail!("artesian migrate rechunk requires building artesian-cli with the sqlite-vec feature")
}

#[cfg(feature = "sqlite-vec")]
async fn migrate_rechunk(config_path: PathBuf) -> Result<()> {
    let config = load_config(&config_path)?;
    if config.memory.backend != MemoryBackendKind::SqliteVec {
        bail!(
            "artesian migrate rechunk currently requires backend = sqlite-vec; for Qdrant use artesian migrate headwater-bundle"
        );
    }
    use aquifer::{SqliteVecVectorStore, SqliteVecVectorStoreConfig, rechunk_oversized_sqlite};
    use std::path::PathBuf as SPath;
    let db_path =
        SPath::from(&config.memory.root).join(format!("{}.sqlite", config.memory.collection));
    let store =
        SqliteVecVectorStore::open(SqliteVecVectorStoreConfig::new(&db_path)).map_err(|e| {
            anyhow::anyhow!(
                "failed to open sqlite-vec store at {}: {e}",
                db_path.display()
            )
        })?;
    let backend = store.clone().memory_backend(&config.memory.collection)?;
    let report = rechunk_oversized_sqlite(&store, &backend, &config.memory.collection).await?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    println!(
        "rechunked {}/{} oversized records in collection '{}'",
        report.rechunked, report.oversized, config.memory.collection
    );
    Ok(())
}

async fn snapshot(
    config_path: PathBuf,
    output_dir: PathBuf,
    collection: Option<String>,
) -> Result<()> {
    let config = load_config(&config_path)?;
    if config.memory.backend != MemoryBackendKind::Qdrant {
        bail!(
            "artesian snapshot currently requires backend = qdrant; use artesian headwater export for files"
        );
    }
    let collection = collection.unwrap_or_else(|| config.memory.collection.clone());
    let report = snapshot_qdrant(&config.memory, &collection, &output_dir).await?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn headwater(command: HeadwaterCommand) -> Result<()> {
    match command {
        HeadwaterCommand::Verify { root } => {
            let report = verify_headwater_bundle(root)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        HeadwaterCommand::Export { source, target } => {
            let report = export_headwater_bundle(source, target)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
    }
    Ok(())
}

async fn consolidate(
    config_path: PathBuf,
    root: PathBuf,
    allow_llm: bool,
    apply: bool,
) -> Result<()> {
    let memory_config = memory_config_for_command(&config_path, root, None)?;
    let memory_root = PathBuf::from(&memory_config.root);
    let log_path = memory_root.join("memory").join("log.md");
    fs::create_dir_all(memory_root.join("memory"))?;

    // --- Consolidation pass: scoped paginated scan with track_access = false ---
    let backend = open_memory_backend(&memory_config)?;
    let mut query = MemoryQuery::new("");
    query.project = memory_config.project.clone();
    query.track_access = Some(false);
    let records = backend
        .scan_scoped_records(query, 256)
        .await
        .unwrap_or_default();

    let options = ConsolidationOptions::default();
    let report = consolidation_pass(&records, &options);

    let mut applied_retracted = 0usize;
    let mut skipped_same_node = 0usize;
    let mut apply_errors = 0usize;

    if apply && report.dedup_removed > 0 {
        let by_id: std::collections::HashMap<String, &MemoryRecord> =
            records.iter().map(|r| (r.id.to_string(), r)).collect();
        for claim in &report.claims {
            if claim.source_ids.len() <= 1 {
                continue;
            }
            let Some(canonical) = by_id.get(&claim.canonical_id) else {
                continue;
            };
            for src_id in &claim.source_ids {
                if src_id == &claim.canonical_id {
                    continue;
                }
                let Some(dup) = by_id.get(src_id) else {
                    continue;
                };
                if dup.node_id == canonical.node_id {
                    skipped_same_node += 1;
                    continue;
                }
                let reason = format!(
                    "exact duplicate consolidated into {} ({})",
                    canonical.node_id, canonical.id
                );
                match backend
                    .retract_with_details(&dup.node_id, Some(&reason), Some(&canonical.node_id))
                    .await
                {
                    Ok(Some(_)) => applied_retracted += 1,
                    Ok(None) => {}
                    Err(err) => {
                        apply_errors += 1;
                        eprintln!(
                            "warning: failed to retract duplicate {} ({}): {err}",
                            dup.node_id, dup.id
                        );
                    }
                }
            }
        }
    }

    println!("# artesian consolidate");
    println!();
    println!("  Input records (sampled): {}", report.input_records);
    println!("  Output canonical claims: {}", report.output_claims);
    println!("  Near-duplicates removed: {}", report.dedup_removed);
    println!(
        "  Token footprint:         {} → {} tokens (estimated)",
        report.footprint_tokens_before, report.footprint_tokens_after
    );
    println!();
    if apply {
        println!(
            "  Applied exact deduplication: retracted={applied_retracted}, skipped_same_node={skipped_same_node}, errors={apply_errors}."
        );
    } else if report.dedup_removed > 0 {
        println!(
            "  {} exact duplicate records can be consolidated. Run `artesian consolidate --apply` to retract redundant copies.",
            report.dedup_removed
        );
    } else if report.input_records == 0 {
        println!("  No memories found. Run `artesian memory store` to populate.");
    } else {
        println!("  No exact duplicates found.");
    }

    if allow_llm {
        println!();
        println!(
            "  LLM semantic consolidation is opt-in. Wire a provider in artesian.toml \
             and the consolidation pass will call it to rephrase claims — no-op today."
        );
    }

    // Append a consolidation log entry for audit.
    let mode = match (apply, allow_llm) {
        (true, true) => "apply+llm-semantic-requested",
        (true, false) => "apply",
        (false, true) => "llm-semantic-requested",
        (false, false) => "structural",
    };
    let entry = format!(
        "\n- {} consolidate mode={mode} input={} claims={} dedup={} applied={applied_retracted}\n",
        chrono_like_timestamp(),
        report.input_records,
        report.output_claims,
        report.dedup_removed,
    );
    fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(&log_path)?
        .write_all(entry.as_bytes())?;

    Ok(())
}

/// Bundle-to-bundle OCF memory consolidation.
///
/// Reads committed records, scores them by access signals (access_count / last_access /
/// creation freshness / content richness), and writes a new OCF bundle to `--out`.
/// The source collection is NEVER mutated. Every admit/reject/merge/supersede/decay
/// decision is logged as a line in `qualify.jsonl`.
///
/// Recommended usage: schedule with cron (`0 3 * * * artesian dream --out …`) or
/// trigger at compaction boundaries.
#[allow(clippy::too_many_arguments)]
async fn dream_command(
    config_path: PathBuf,
    root: PathBuf,
    collection: Option<String>,
    out: PathBuf,
    diary: bool,
    admit_threshold: f32,
    similarity_threshold: f32,
) -> Result<()> {
    let mut memory_config = memory_config_for_command(&config_path, root, None)?;
    // If the caller specified a collection override, apply it before opening the backend.
    if let Some(col) = collection {
        memory_config.collection = col;
    }
    let collection_name = memory_config.collection.clone();

    // Read all scoped records via paginated scan with track_access = false (no silent cap).
    let backend = open_memory_backend(&memory_config)?;
    let mut query = MemoryQuery::new("");
    query.track_access = Some(false);
    query.project = memory_config.project.clone();
    let records = backend.scan_scoped_records(query, 256).await?;

    let record_count = records.len();
    let opts = aquifer::DreamOptions {
        default_namespace: memory_config.project.clone(),
        admit_threshold,
        similarity_threshold,
        diary,
        source_label: collection_name.clone(),
        ..Default::default()
    };

    // No LLM merge callback wired in the CLI (opt-in, see artesian.toml [acc.compressor]).
    let result = aquifer::dream(&records, &opts, None)?;

    println!("# artesian dream");
    println!();
    println!("  Source collection: {collection_name}");
    println!("  Records read:      {record_count}");
    println!("  Admitted:          {}", result.admitted);
    println!("  Rejected:          {}", result.rejected);
    println!(
        "  LLM synthesis:     {}",
        if result.llm_ran {
            "yes"
        } else {
            "no (deterministic only)"
        }
    );
    println!();

    aquifer::write_dream_bundle(&result, &opts, &out, &collection_name)?;

    println!("  Bundle written to: {}", out.display());
    for file in [
        "manifest.json",
        "schema.json",
        "snapshot.json",
        "qualify.jsonl",
    ] {
        println!("    {}", out.join(file).display());
    }
    if diary {
        println!("    {}", out.join("DREAMS.md").display());
    }
    println!();
    println!("  Inspect qualify.jsonl for admit/reject/merge/supersede/decay decisions.");
    println!(
        "  To promote this bundle, review and run `artesian memory store` on accepted entries."
    );

    Ok(())
}

/// Run a consolidation pass after import (`--consolidate` flag on backfill/onboard).
///
/// `artesian_root` is the `--root` value (`.artesian` by default), the same parameter that the
/// standalone `artesian consolidate` command accepts.
///
/// Never fails: if the config is missing, the backend can't be opened, or no LLM is wired, we
/// print a clear note and return normally.  The caller (backfill/onboard) must not propagate
/// any error from here — import already succeeded.
async fn consolidate_after_import(config_path: &Path, artesian_root: PathBuf) {
    // Check whether an LLM is configured; if not, print a note and return.
    let acc = load_config(config_path)
        .map(|cfg| cfg.acc)
        .unwrap_or_default();
    let llm_available = acc.compressor.is_some() || acc.judge.is_some();
    if !llm_available {
        println!(
            "note: --consolidate skipped — no LLM configured under [acc.compressor] or \
             [acc.judge] in artesian.toml.\n\
             To enable LLM consolidation, add an endpoint and re-run \
             `artesian consolidate --allow-llm`."
        );
        return;
    }

    // Run the same structural pass as `artesian consolidate --allow-llm`.
    if let Err(error) = consolidate(config_path.to_path_buf(), artesian_root, true, false).await {
        println!("note: --consolidate pass encountered an error (import succeeded): {error}");
    }
}

fn read_index_slice(root: &str, index_chars: usize) -> Result<Option<String>> {
    let path = PathBuf::from(root).join("memory").join("index.md");
    if !path.exists() {
        return Ok(None);
    }
    let text = fs::read_to_string(path)?;
    Ok(Some(text.chars().take(index_chars).collect()))
}

fn chrono_like_timestamp() -> String {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_secs().to_string())
        .unwrap_or_else(|_| "0".to_string())
}

#[cfg(feature = "qdrant")]
async fn migrate_qdrant(
    memory: &MemoryConfig,
    plan: MigrationPlan,
) -> Result<aquifer::MigrationReport> {
    use aquifer::{QdrantVectorStore, migrate_headwater_bundle};

    let store = QdrantVectorStore::connect(qdrant_config(memory)?)?;
    Ok(migrate_headwater_bundle(&store, plan, aquifer::runtime_embedder()).await?)
}

#[cfg(not(feature = "qdrant"))]
async fn migrate_qdrant(
    _memory: &MemoryConfig,
    _plan: MigrationPlan,
) -> Result<aquifer::MigrationReport> {
    bail!("artesian migrate requires building artesian-cli with the qdrant feature")
}

#[cfg(feature = "qdrant")]
async fn snapshot_qdrant(
    memory: &MemoryConfig,
    collection: &str,
    output_dir: &Path,
) -> Result<aquifer::SnapshotReport> {
    use aquifer::{QdrantVectorStore, VectorCollectionAdmin};

    let store = QdrantVectorStore::connect(qdrant_config(memory)?)?;
    Ok(store.snapshot_collection(collection, output_dir).await?)
}

#[cfg(not(feature = "qdrant"))]
async fn snapshot_qdrant(
    _memory: &MemoryConfig,
    _collection: &str,
    _output_dir: &Path,
) -> Result<aquifer::SnapshotReport> {
    bail!("artesian snapshot requires building artesian-cli with the qdrant feature")
}

#[cfg(feature = "qdrant")]
fn qdrant_config(memory: &MemoryConfig) -> Result<aquifer::QdrantVectorStoreConfig> {
    runtime::qdrant_config_from(memory)
}

async fn preflight_qdrant_memory(memory: &MemoryConfig) -> Result<()> {
    if memory.resolve_qdrant_url().is_none() {
        #[cfg(feature = "qdrant-edge")]
        return Ok(());
        #[cfg(not(feature = "qdrant-edge"))]
        bail!(
            "embedded Qdrant requires building artesian-cli with the qdrant-edge feature, or configure a remote Qdrant URL"
        );
    }
    #[cfg(feature = "qdrant")]
    {
        let report = aquifer::preflight_qdrant(qdrant_config(memory)?).await?;
        eprintln!(
            "Qdrant preflight ok: grpc={} rest={} version={}",
            report.grpc_url, report.rest_url, report.grpc_version
        );
        let _ = std::io::Write::flush(&mut std::io::stderr());
        let _ = std::io::Write::flush(&mut std::io::stdout());
        Ok(())
    }
    #[cfg(not(feature = "qdrant"))]
    bail!("remote Qdrant preflight requires building artesian-cli with the qdrant feature")
}

fn open_backend_for_command(
    config_path: &Path,
    root: PathBuf,
    backend: Option<BackendArg>,
) -> Result<Arc<dyn MemoryBackend>> {
    let config = memory_config_for_command(config_path, root, backend)?;
    open_memory_backend(&config)
}

fn resolve_hook_config_path_with(
    config: PathBuf,
    cwd: Option<&Path>,
    env_config: Option<&Path>,
    xdg_config_home: Option<&Path>,
    home: Option<&Path>,
) -> PathBuf {
    // 1. Explicit --config always wins.
    if config != Path::new(DEFAULT_CONFIG) {
        return config;
    }
    // 2. $ARTESIAN_CONFIG takes precedence over project-local files so hooks never shadow Qdrant.
    if let Some(explicit) = env_config
        && explicit.exists()
    {
        return explicit.to_path_buf();
    }
    // 3-4. Canonical cross-platform config search paths via artesian-pal.
    for candidate in artesian_pal::PlatformDefaults::config_search_paths_with(
        cwd,
        None,
        xdg_config_home,
        None,
        home,
    ) {
        if candidate.is_file() {
            return candidate;
        }
    }
    // 5. Fallback to default path (only then does the caller fall back to local .artesian/).
    config
}

fn resolve_hook_config_path_for_cwd(config: PathBuf, payload_cwd: Option<&Path>) -> PathBuf {
    let current = env::current_dir().ok();
    let cwd = payload_cwd
        .filter(|p| !p.as_os_str().is_empty())
        .or(current.as_deref());
    let env_config = env::var_os("ARTESIAN_CONFIG")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from);
    let xdg_config_home = env::var_os("XDG_CONFIG_HOME")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from);
    let home = home_dir().ok();
    resolve_hook_config_path_with(
        config,
        cwd,
        env_config.as_deref(),
        xdg_config_home.as_deref(),
        home.as_deref(),
    )
}

fn apply_collection_override(config: &mut MemoryConfig, collection: Option<String>) -> Result<()> {
    if let Some(collection) = collection {
        let trimmed = collection.trim();
        if trimmed.is_empty() {
            bail!("--collection must not be empty");
        }
        config.collection = trimmed.to_string();
    }
    Ok(())
}

fn memory_config_for_command(
    config_path: &Path,
    root: PathBuf,
    backend: Option<BackendArg>,
) -> Result<MemoryConfig> {
    let file = config_path
        .exists()
        .then(|| load_config(config_path))
        .transpose()?;
    resolve_command_memory_config(file, root, backend)
}

fn resolve_command_memory_config(
    file: Option<ArtesianConfig>,
    root: PathBuf,
    backend: Option<BackendArg>,
) -> Result<MemoryConfig> {
    let config = if let Some(config) = file {
        if config.mode != Mode::Memory {
            bail!("memory commands require mode = memory");
        }
        config.memory
    } else {
        MemoryConfig {
            backend: backend.unwrap_or(BackendArg::Files).into(),
            root: root.display().to_string(),
            collection: "artesian-memory".to_string(),
            collections: std::collections::BTreeMap::new(),
            collections_discovery: Default::default(),
            project: None,
            qdrant_url: env::var("QDRANT_URL").ok(),
            qdrant_rest_url: env::var("QDRANT_REST_URL").ok(),
            qdrant_fallback_url: env::var("QDRANT_FALLBACK_URL").ok(),
            qdrant_fallback_rest_url: env::var("QDRANT_FALLBACK_REST_URL").ok(),
            qdrant_api_key_env: Some("QDRANT_API_KEY".to_string()),
            qdrant_api_key_file: None,
            qdrant_no_proxy: false,
            local_rerank_enabled: true,
            hyde_enabled: false,
            multi_query_enabled: false,
            debate_enabled: false,
            llm_consolidation_enabled: false,
            rerank: false,
            rerank_candidates: 0,
            semantic_cache: Default::default(),
            track_access: true,
            track_savings: true,
            require_user_id: false,
            require_tags_prefix: Vec::new(),
            projects: std::collections::BTreeMap::new(),
            tag_schema: Default::default(),
            guards: Default::default(),
            degraded_text_policy: Default::default(),
            upkeep: Default::default(),
        }
    };
    let config = if let Some(backend) = backend {
        MemoryConfig {
            backend: backend.into(),
            ..config
        }
    } else {
        config
    };
    Ok(config)
}

fn effective_project(requested: Option<String>, config: &MemoryConfig) -> String {
    artesian_mcp::effective_project(requested, config.project.as_deref())
}

fn apply_project_scope(query: &mut MemoryQuery, project: &str) {
    query.project = Some(project.to_string());
}

fn scope_applied_value(project: &str, user_id: Option<&str>, collection: &str) -> Value {
    json!({
        "project": project,
        "union": aquifer::project_union_labels(project),
        "user_id": user_id,
        "collection": collection,
    })
}

async fn projects(config: PathBuf, root: PathBuf, backend: Option<BackendArg>) -> Result<()> {
    let memory_config = memory_config_for_command(&config, root, backend)?;
    let backend = open_memory_backend(&memory_config)?;
    let projects = backend.projects().await?;
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "collection": memory_config.collection,
            "projects": projects,
        }))?
    );
    Ok(())
}

fn to_cli_text_policy(
    policy: artesian_core::DegradedTextPolicyConfig,
) -> aquifer::DegradedTextPolicy {
    match policy {
        artesian_core::DegradedTextPolicyConfig::Off => aquifer::DegradedTextPolicy::Off,
        artesian_core::DegradedTextPolicyConfig::Warn => aquifer::DegradedTextPolicy::Warn,
        artesian_core::DegradedTextPolicyConfig::Reject => aquifer::DegradedTextPolicy::Reject,
    }
}

fn effective_cli_tag_schema(config: &MemoryConfig, project: &str) -> Option<aquifer::TagSchema> {
    let mut merged = config.tag_schema.clone();
    if let Some(proj) = config.projects.get(project) {
        merged = merged.merged_with(&proj.tag_schema);
    }
    if merged.is_empty() {
        return None;
    }
    Some(aquifer::TagSchema {
        allowed_namespaces: merged.allowed_namespaces,
        normalize_case: merged.normalize_case,
        normalize_separators: merged.normalize_separators.map(|style| match style {
            artesian_core::TagSeparatorStyleConfig::Kebab => aquifer::TagSeparatorStyle::Kebab,
            artesian_core::TagSeparatorStyleConfig::Snake => aquifer::TagSeparatorStyle::Snake,
        }),
        trim_whitespace: merged.trim_whitespace,
        aliases: merged.aliases,
        patterns: merged.patterns,
        mode: match merged.mode {
            artesian_core::TagSchemaModeConfig::Warn => aquifer::TagSchemaMode::Warn,
            artesian_core::TagSchemaModeConfig::Reject => aquifer::TagSchemaMode::Reject,
        },
    })
}

struct UpkeepCommandArgs {
    collection: Option<String>,
    project: Option<String>,
    dry_run: bool,
    force: bool,
    as_json: bool,
    config_path: PathBuf,
    root: PathBuf,
    backend_override: Option<BackendArg>,
}

#[derive(Debug, Subcommand)]
enum UpkeepSubcommand {
    /// Manage the OS-native scheduled upkeep job (launchd / systemd --user / Task Scheduler).
    Schedule {
        #[command(subcommand)]
        action: UpkeepScheduleAction,
    },
}

#[derive(Debug, Subcommand)]
enum UpkeepScheduleAction {
    /// Install or refresh the daily OS-native upkeep job.
    Install {
        #[arg(long, default_value = artesian_pal::DEFAULT_SCHEDULE_TIME)]
        time: String,
        #[arg(long, default_value = DEFAULT_CONFIG)]
        config: PathBuf,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Show OS-native upkeep scheduler status.
    Status {
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Remove the OS-native scheduled upkeep job.
    Uninstall {
        #[arg(long, default_value_t = false)]
        json: bool,
    },
}

async fn upkeep_subcommand(sub: UpkeepSubcommand) -> Result<()> {
    use artesian_pal::{NativePlatform, PlatformDefaults, PlatformScheduler, SchedulerSpec};

    let pal = NativePlatform::new();
    match sub {
        UpkeepSubcommand::Schedule { action } => match action {
            UpkeepScheduleAction::Install { time, config, json } => {
                let abs_config = fs::canonicalize(&config).unwrap_or_else(|_| {
                    if config.is_absolute() {
                        config
                    } else {
                        env::current_dir()
                            .map(|cwd| cwd.join(&config))
                            .unwrap_or(config)
                    }
                });
                let program = env::current_exe().unwrap_or_else(|_| PathBuf::from("artesian"));
                let log_dir = PlatformDefaults::log_dir().unwrap_or_else(env::temp_dir);
                let spec = SchedulerSpec {
                    program,
                    args: vec![
                        "upkeep".into(),
                        "--config".into(),
                        abs_config.display().to_string(),
                    ],
                    schedule_time: time,
                    label: PlatformDefaults::launch_agent_label().to_string(),
                    log_dir,
                    memory_high_mb: 1024,
                };
                let status = pal.install(&spec)?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&status)?);
                } else {
                    println!(
                        "upkeep schedule installed: platform={} active={} time={} unit={}",
                        status.platform,
                        status.active,
                        status.schedule_time.as_deref().unwrap_or("-"),
                        status
                            .unit_path
                            .as_ref()
                            .map(|p| p.display().to_string())
                            .unwrap_or_else(|| "-".into())
                    );
                }
            }
            UpkeepScheduleAction::Status { json } => {
                let status = pal.status()?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&status)?);
                } else {
                    println!(
                        "upkeep schedule status: platform={} installed={} active={} time={}",
                        status.platform,
                        status.installed,
                        status.active,
                        status.schedule_time.as_deref().unwrap_or("-")
                    );
                }
            }
            UpkeepScheduleAction::Uninstall { json } => {
                let status = pal.uninstall()?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&status)?);
                } else {
                    println!(
                        "upkeep schedule uninstalled: platform={} detail={}",
                        status.platform,
                        status.detail.as_deref().unwrap_or("ok")
                    );
                }
            }
        },
    }
    Ok(())
}

async fn upkeep_command(args: UpkeepCommandArgs) -> Result<()> {
    let UpkeepCommandArgs {
        collection,
        project,
        dry_run,
        force,
        as_json,
        config_path,
        root,
        backend_override,
    } = args;
    let mut memory_config = memory_config_for_command(&config_path, root, backend_override)?;
    let requested_collection = collection.unwrap_or_else(|| memory_config.collection.clone());
    let resolved = memory_config
        .resolved_collections()
        .map_err(|e| anyhow::anyhow!(e))?
        .into_iter()
        .find(|c| c.name == requested_collection)
        .ok_or_else(|| anyhow::anyhow!("unknown collection: {requested_collection}"))?;
    if !dry_run && resolved.access == artesian_core::CollectionAccess::ReadOnly {
        bail!(
            "collection {:?} is read-only; run upkeep with --dry-run",
            resolved.name
        );
    }
    memory_config.collection = resolved.name.clone();
    if let Some(ref resolved_root) = resolved.root {
        memory_config.root = resolved_root.clone();
    }
    let effective_project = project.or(resolved.default_project.clone());
    let backend = open_memory_backend(&memory_config)?;
    let base_state_path = aquifer::default_upkeep_state_path()
        .ok_or_else(|| anyhow::anyhow!("could not determine upkeep state path"))?;
    let state_path = aquifer::upkeep_state_path_for(
        &base_state_path,
        &resolved.name,
        effective_project.as_deref(),
    );
    let policy = artesian_mcp::to_aquifer_upkeep_policy(&memory_config.upkeep);
    let headwater_root =
        (!memory_config.root.trim().is_empty()).then(|| PathBuf::from(&memory_config.root));
    let outcome = aquifer::run_upkeep(
        backend.as_ref(),
        &policy,
        &state_path,
        aquifer::UpkeepRunOptions {
            collection: resolved.name,
            project: effective_project,
            headwater_root,
            dry_run,
            force,
            lock_root: None,
        },
    )
    .await?;
    if as_json {
        println!("{}", serde_json::to_string_pretty(&outcome)?);
    } else if outcome.ran {
        let report = outcome.state.last_report.unwrap_or_default();
        println!(
            "upkeep ran: dream_entries={} consolidated={} evicted_candidates={} session_expired={}",
            report.dream_entries,
            report.consolidated_count,
            report.evicted_candidates,
            report.session_expired_candidates
        );
    } else {
        println!("upkeep skipped: {:?}", outcome.skipped);
    }
    Ok(())
}

fn resolve_mcp_registration_command(memory: &MemoryConfig) -> Result<String> {
    // Register the binary directly when embedded qdrant-edge is used or when Qdrant reads its key
    // from a file; only generate the rc-sourcing wrapper when remote Qdrant relies on a shell env.
    let needs_env_wrapper = memory.backend == MemoryBackendKind::Qdrant
        && memory.resolve_qdrant_url().is_some()
        && memory
            .qdrant_api_key_file
            .as_deref()
            .is_none_or(|value| value.trim().is_empty());
    let command = if needs_env_wrapper {
        return Ok(write_mcp_wrapper(&home_dir()?)?.display().to_string());
    } else {
        "artesian-mcp".to_string()
    };
    Ok(mcp_doctor::resolve_registration_command(&command))
}

fn register_claude_desktop(config_path: &Path, memory: &MemoryConfig, force: bool) -> Result<()> {
    let desktop_path = mcp_doctor::claude_desktop_config_path()
        .ok_or_else(|| anyhow::anyhow!("unable to determine Claude Desktop config path"))?;
    #[cfg(unix)]
    if !force
        && std::process::Command::new("pgrep")
            .args(["-x", "Claude"])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|status| status.success())
    {
        bail!(
            "Claude Desktop appears to be running; quit it before updating {} (or pass --force)",
            desktop_path.display()
        );
    }
    let config_path = config_path
        .canonicalize()
        .unwrap_or_else(|_| config_path.to_path_buf());
    let command = resolve_mcp_registration_command(memory)?;
    let source = mcp_doctor::RegistrationSource {
        kind: mcp_doctor::RegistrationKind::ClaudeDesktop,
        label: "Claude Desktop",
        path: desktop_path.clone(),
    };
    if !force {
        let existing = mcp_doctor::existing_command_for(&source, MCP_SERVER_NAME);
        if let mcp_doctor::RegistrationAction::Skip { existing_command } =
            mcp_doctor::plan_registration(existing.as_deref(), &command)
        {
            println!(
                "mcp: Claude Desktop: existing registration ({existing_command}) differs from resolved command ({command}); leaving it in place (pass --force to overwrite)"
            );
            return Ok(());
        }
    }
    write_mcp_servers_json(&desktop_path, &command, &config_path)?;
    println!(
        "mcp: Claude Desktop: registered {MCP_SERVER_NAME} in {}",
        desktop_path.display()
    );
    Ok(())
}

fn registration_matches_harnesses(
    kind: mcp_doctor::RegistrationKind,
    harnesses: Option<&[String]>,
) -> bool {
    let Some(selected) = harnesses else {
        return true;
    };
    if selected.is_empty() {
        return false;
    }
    match kind {
        mcp_doctor::RegistrationKind::ClaudeProject | mcp_doctor::RegistrationKind::ClaudeUser => {
            selected.iter().any(|h| h == "claude")
        }
        mcp_doctor::RegistrationKind::Codex => selected.iter().any(|h| h == "codex"),
        mcp_doctor::RegistrationKind::Antigravity => selected.iter().any(|h| h == "antigravity"),
        mcp_doctor::RegistrationKind::Zed | mcp_doctor::RegistrationKind::ClaudeDesktop => false,
    }
}

fn write_mcp_registrations(
    config_path: &Path,
    memory: &MemoryConfig,
    harnesses: Option<&[String]>,
) -> Result<()> {
    if matches!(harnesses, Some(selected) if selected.is_empty()) {
        return Ok(());
    }
    let config_path = config_path
        .canonicalize()
        .unwrap_or_else(|_| config_path.to_path_buf());
    let command = resolve_mcp_registration_command(memory)?;
    // Project-scoped .mcp.json is not auto-loaded by Claude Code; user scope (among the sources
    // below) is what makes the server available without copying .mcp.json per project.
    // Claude Desktop is opt-in via `--claude-desktop` and never touched silently.
    for source in mcp_doctor::registration_sources() {
        if source.kind == mcp_doctor::RegistrationKind::ClaudeDesktop {
            continue;
        }
        if !registration_matches_harnesses(source.kind, harnesses) {
            continue;
        }
        apply_registration_hygiene(&source, &command, config_path.as_path())?;
    }
    Ok(())
}

/// Idempotently (re)write one MCP registration, but never silently clobber an existing,
/// still-working registration that points at a *different* binary — print a drift warning and
/// leave it in place instead (see docs/mcp-troubleshooting.md).
fn apply_registration_hygiene(
    source: &mcp_doctor::RegistrationSource,
    command: &str,
    config_path: &Path,
) -> Result<()> {
    let existing = mcp_doctor::existing_command_for(source, MCP_SERVER_NAME);
    match mcp_doctor::plan_registration(existing.as_deref(), command) {
        mcp_doctor::RegistrationAction::Write { replaced_stale } => {
            write_registration(source, command, config_path)?;
            if replaced_stale && let Some(previous) = existing {
                println!(
                    "mcp: {}: repointed stale registration ({previous} -> {command})",
                    source.label
                );
            }
        }
        mcp_doctor::RegistrationAction::Skip { existing_command } => {
            println!(
                "mcp: {}: existing registration ({existing_command}, v{}) differs from the resolved command ({command}, v{}); leaving it in place — drift warning",
                source.label,
                mcp_doctor::probe_version_label(&existing_command),
                mcp_doctor::probe_version_label(command),
            );
        }
    }
    Ok(())
}

fn write_registration(
    source: &mcp_doctor::RegistrationSource,
    command: &str,
    config_path: &Path,
) -> Result<()> {
    match source.kind {
        mcp_doctor::RegistrationKind::ClaudeProject
        | mcp_doctor::RegistrationKind::ClaudeDesktop
        | mcp_doctor::RegistrationKind::Antigravity => {
            write_mcp_servers_json(&source.path, command, config_path)
        }
        mcp_doctor::RegistrationKind::Codex => write_codex_mcp(config_path, command),
        mcp_doctor::RegistrationKind::Zed => write_zed_mcp(config_path, command),
        mcp_doctor::RegistrationKind::ClaudeUser => {
            register_claude_user_scope(command, config_path);
            Ok(())
        }
    }
}

/// Generate `~/artesian/run-artesian-mcp.sh`: a shim the MCP clients launch instead
/// of the bare server, so a missing `QDRANT_API_KEY` is recovered from the user's
/// shell rc. The API key is never written into this file or any MCP config.
fn write_mcp_wrapper(home: &Path) -> Result<PathBuf> {
    let dir = home.join("artesian");
    fs::create_dir_all(&dir)?;
    let path = dir.join("run-artesian-mcp.sh");
    let target_bin = mcp_doctor::resolve_registration_command("artesian-mcp");
    let exec_bin = if target_bin
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'/' | b':' | b'-'))
    {
        target_bin
    } else {
        format!("'{}'", target_bin.replace('\'', "'\\''"))
    };
    let script = format!(
        "#!/bin/sh\n\
# Generated by `artesian init`. MCP clients launch this server directly, without\n\
# the user's login shell, so QDRANT_API_KEY may be missing. Load the shell rc when\n\
# absent, then exec the real server. The API key is never stored in this file.\n\
if [ -z \"${{QDRANT_API_KEY:-}}\" ]; then\n\
  [ -r \"$HOME/.zshrc\" ] && . \"$HOME/.zshrc\" >/dev/null 2>&1 || true\n\
  [ -r \"$HOME/.bashrc\" ] && . \"$HOME/.bashrc\" >/dev/null 2>&1 || true\n\
fi\n\
exec {exec_bin} \"$@\"\n"
    );
    fs::write(&path, script)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755))?;
    }
    Ok(path)
}

fn command_on_path(cmd: &str) -> bool {
    env::var_os("PATH")
        .map(|paths| env::split_paths(&paths).any(|dir| dir.join(cmd).is_file()))
        .unwrap_or(false)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ClaudeUserRegistrationStrategy {
    ExternalCli,
    DirectFile,
}

fn claude_user_registration_strategy() -> ClaudeUserRegistrationStrategy {
    let artesian_home = env::var_os("ARTESIAN_HOME").map(PathBuf::from);
    let real_home = env::var_os("HOME").map(PathBuf::from);
    claude_user_registration_strategy_for(
        artesian_home.as_deref(),
        real_home.as_deref(),
        command_on_path("claude"),
    )
}

fn claude_user_registration_strategy_for(
    artesian_home: Option<&Path>,
    real_home: Option<&Path>,
    claude_on_path: bool,
) -> ClaudeUserRegistrationStrategy {
    let sandboxed_home = artesian_home.is_some_and(|home| {
        real_home
            .map(|real_home| paths_resolve_differently(home, real_home))
            .unwrap_or(true)
    });
    if sandboxed_home || !claude_on_path {
        ClaudeUserRegistrationStrategy::DirectFile
    } else {
        ClaudeUserRegistrationStrategy::ExternalCli
    }
}

fn paths_resolve_differently(left: &Path, right: &Path) -> bool {
    resolved_home_path(left) != resolved_home_path(right)
}

fn resolved_home_path(path: &Path) -> PathBuf {
    path.canonicalize().unwrap_or_else(|_| {
        if path.is_absolute() {
            path.to_path_buf()
        } else {
            env::current_dir()
                .map(|current_dir| current_dir.join(path))
                .unwrap_or_else(|_| path.to_path_buf())
        }
    })
}

/// Register the server at Claude Code **user scope** (project `.mcp.json` is not
/// auto-loaded). Prefer the `claude` CLI; fall back to editing `~/.claude.json`.
/// Best-effort: never fail `init` if Claude Code is absent.
fn register_claude_user_scope(command: &str, config_path: &Path) {
    let config_arg = config_path.display().to_string();
    // ARTESIAN_HOME is the test/sandbox home. The external `claude` CLI ignores it
    // and writes to the real HOME, so sandboxed runs must use the direct writer.
    if claude_user_registration_strategy() == ClaudeUserRegistrationStrategy::ExternalCli {
        // Idempotent: drop any prior entry, then add fresh.
        let _ = std::process::Command::new("claude")
            .args(["mcp", "remove", "--scope", "user", MCP_SERVER_NAME])
            .output();
        let added = std::process::Command::new("claude")
            .args([
                "mcp",
                "add",
                "--scope",
                "user",
                MCP_SERVER_NAME,
                "--",
                command,
                "--config",
                &config_arg,
            ])
            .status()
            .map(|status| status.success())
            .unwrap_or(false);
        if added {
            return;
        }
    }
    let _ = write_claude_user_json(command, config_path);
}

fn write_claude_user_json(command: &str, config_path: &Path) -> Result<()> {
    write_mcp_servers_json(&home_dir()?.join(".claude.json"), command, config_path)
}

fn write_mcp_servers_json(path: &Path, command: &str, config_path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut root = read_json_object(path)?;
    anyhow::ensure!(root.is_object(), "{} must be a JSON object", path.display());
    let servers = ensure_object(&mut root, "mcpServers")?;
    let mut entry = servers
        .get(MCP_SERVER_NAME)
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    entry.insert("command".to_string(), json!(command));
    entry.insert("args".to_string(), json!(mcp_args(config_path)));
    let mut env_map = entry
        .get("env")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    env_map.insert("ARTESIAN_MCP_TOOL_HINT".to_string(), json!(MCP_TOOL_HINT));
    entry.insert("env".to_string(), Value::Object(env_map));
    servers.insert(MCP_SERVER_NAME.to_string(), Value::Object(entry));
    write_json(path, &root)
}

fn mcp_args(config_path: &Path) -> Vec<String> {
    vec!["--config".to_string(), config_path.display().to_string()]
}

fn write_codex_mcp(config_path: &Path, command: &str) -> Result<()> {
    let path = home_dir()?.join(".codex").join("config.toml");
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let text = fs::read_to_string(&path).unwrap_or_default();
    let mut document = text.parse::<DocumentMut>().unwrap_or_default();
    ensure_toml_table(&mut document, "mcp_servers");
    document["mcp_servers"][MCP_SERVER_NAME]["command"] = value(command);
    let mut args = Array::new();
    for arg in mcp_args(config_path) {
        args.push(arg);
    }
    document["mcp_servers"][MCP_SERVER_NAME]["args"] = value(args);
    document["mcp_servers"][MCP_SERVER_NAME]["env"]["ARTESIAN_MCP_TOOL_HINT"] =
        value(MCP_TOOL_HINT);
    fs::write(path, document.to_string())?;
    Ok(())
}

fn write_zed_mcp(config_path: &Path, command: &str) -> Result<()> {
    use jsonc_parser::{cst::CstRootNode, json};
    use std::io::Write;

    let settings = zed_settings_path()?;
    // Managed dotfiles can link to the real settings file. Keep the link intact.
    let target = match settings.canonicalize() {
        Ok(target) => target,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound && !settings.is_symlink() => {
            settings
        }
        Err(error) => return Err(error).with_context(|| format!("resolve {}", settings.display())),
    };
    let original = match fs::read_to_string(&target) {
        Ok(contents) => contents,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => "{}\n".to_string(),
        Err(error) => return Err(error).with_context(|| format!("read {}", target.display())),
    };
    let document = CstRootNode::parse(&original, &Default::default())
        .with_context(|| format!("parse {}", target.display()))?;
    let root = if document.value().is_none() {
        document.object_value_or_set()
    } else {
        document
            .object_value()
            .with_context(|| format!("Zed settings must be an object: {}", target.display()))?
    };
    let servers = root
        .get("context_servers")
        .unwrap_or_else(|| root.append("context_servers", json!({})))
        .object_value()
        .context("Zed context_servers must be an object")?;
    let server = servers
        .get(MCP_SERVER_NAME)
        .unwrap_or_else(|| servers.append(MCP_SERVER_NAME, json!({})))
        .object_value()
        .context("Zed Artesian MCP registration must be an object")?;
    if server.get("url").is_some() {
        println!("mcp: Zed: leaving the existing remote {MCP_SERVER_NAME} registration in place");
        return Ok(());
    }
    let environment = if let Some(environment) = server.get("env") {
        environment
    } else {
        let legacy = server
            .object_value("command")
            .and_then(|command| command.object_value("env"));
        let fields = legacy
            .map(|environment| {
                jsonc_parser::parse_to_serde_value::<std::collections::BTreeMap<String, String>>(
                    &environment.to_string(),
                    &Default::default(),
                )
            })
            .transpose()
            .context("parse legacy Zed MCP environment")?
            .unwrap_or_default()
            .into_iter()
            .map(|(key, value)| (key, value.into()))
            .collect::<Vec<_>>();
        server.append("env", fields.into())
    }
    .object_value()
    .context("Zed Artesian MCP env must be an object")?;
    set_zed_property(&server, "command", command);
    set_zed_property(&server, "args", mcp_args(config_path));
    set_zed_property(&environment, "ARTESIAN_MCP_TOOL_HINT", MCP_TOOL_HINT);
    let updated = document.to_string();
    if updated != original {
        let parent = target
            .parent()
            .context("Zed settings must have a parent directory")?;
        fs::create_dir_all(parent)?;
        let mut temporary = tempfile::NamedTempFile::new_in(parent)?;
        if let Ok(metadata) = fs::metadata(&target) {
            let permissions = metadata.permissions();
            anyhow::ensure!(
                !permissions.readonly(),
                "Zed settings are read-only: {}",
                target.display()
            );
            temporary.as_file().set_permissions(permissions)?;
        }
        temporary.write_all(updated.as_bytes())?;
        temporary.persist(target)?;
    }
    Ok(())
}

fn set_zed_property(
    object: &jsonc_parser::cst::CstObject,
    name: &str,
    value: impl Into<jsonc_parser::cst::CstInputValue>,
) {
    if let Some(property) = object.get(name) {
        property.set_value(value.into());
    } else {
        object.append(name, value.into());
    }
}

fn read_json_object(path: &Path) -> Result<Value> {
    if !path.exists() {
        return Ok(json!({}));
    }
    let value = serde_json::from_str(&fs::read_to_string(path)?)
        .with_context(|| format!("parse {}", path.display()))?;
    Ok(value)
}

fn write_json(path: &Path, value: &Value) -> Result<()> {
    use std::io::Write;
    let payload = serde_json::to_string_pretty(value)? + "\n";
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("config.json");
    let nanos = chrono::Utc::now().timestamp_nanos_opt().unwrap_or_default();
    let tmp = path.with_file_name(format!(".{file_name}.{}.{nanos}.tmp", std::process::id()));
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)?;
    let write_res = file
        .write_all(payload.as_bytes())
        .and_then(|()| file.sync_all());
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(err.into());
    }
    if let Err(err) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(err.into());
    }
    Ok(())
}

fn ensure_object<'a>(
    root: &'a mut Value,
    key: &str,
) -> Result<&'a mut serde_json::Map<String, Value>> {
    if !root.is_object() {
        *root = json!({});
    }
    let object = root.as_object_mut().expect("root object ensured");
    object.entry(key).or_insert_with(|| json!({}));
    object
        .get_mut(key)
        .and_then(Value::as_object_mut)
        .with_context(|| format!("{key} must be a JSON object"))
}

fn ensure_toml_table(document: &mut DocumentMut, key: &str) {
    if !document.as_table().contains_key(key) {
        document[key] = Item::Table(Table::new());
    }
}

pub(crate) fn home_dir() -> Result<PathBuf> {
    artesian_pal::home_dir().context("HOME/USERPROFILE is not set")
}

fn zed_settings_path() -> Result<PathBuf> {
    let home = home_dir()?;
    if cfg!(any(target_os = "linux", target_os = "freebsd"))
        && env::var_os("ARTESIAN_HOME").is_none()
        && let Some(config_home) = env::var_os("FLATPAK_XDG_CONFIG_HOME")
            .or_else(|| env::var_os("XDG_CONFIG_HOME"))
            .map(PathBuf::from)
            .filter(|path| path.is_absolute())
    {
        return Ok(config_home.join("zed/settings.json"));
    }
    Ok(home.join(".config/zed/settings.json"))
}

fn detect_agents() -> Vec<AgentBinding> {
    let detected = [
        "claude",
        "claude-code",
        "codex",
        "gemini",
        "opencode",
        "ollama",
    ]
    .into_iter()
    .filter(|name| agent_detected(name))
    .map(str::to_string)
    .collect::<Vec<_>>();

    let master = pick(&detected, &["claude-code", "claude", "codex"]);
    let worker = pick(&detected, &["codex", "opencode", "claude"]);
    let judge = pick(&detected, &["claude-code", "claude", "gemini", "codex"]);

    [
        (Role::Master, master),
        (Role::Worker, worker),
        (Role::Judge, judge),
    ]
    .into_iter()
    .filter_map(|(role, agent)| {
        agent.map(|agent| AgentBinding {
            role,
            command: Some(agent.clone()),
            agent,
            model: None,
            args: Vec::new(),
            timeout_seconds: Some(120),
        })
    })
    .collect()
}

fn agent_detected(name: &str) -> bool {
    command_exists(name)
        || agent_config_locations(name)
            .iter()
            .any(|path| path.exists())
}

fn agent_config_locations(name: &str) -> Vec<PathBuf> {
    let Ok(home) = home_dir() else {
        return Vec::new();
    };
    match name {
        "claude" | "claude-code" => vec![home.join(".claude")],
        "codex" => vec![home.join(".codex")],
        "gemini" => vec![home.join(".gemini"), home.join(".config").join("gemini")],
        "opencode" => vec![home.join(".config").join("opencode")],
        "ollama" => vec![home.join(".ollama")],
        _ => Vec::new(),
    }
}

fn pick(detected: &[String], preferred: &[&str]) -> Option<String> {
    preferred
        .iter()
        .find_map(|candidate| detected.iter().find(|agent| agent == candidate).cloned())
}

fn command_exists(command: &str) -> bool {
    let Some(path) = env::var_os("PATH") else {
        return false;
    };
    env::split_paths(&path).any(|dir| dir.join(command).is_file())
}

/// Print cumulative token-savings statistics collected by Artesian's targeted recall.
///
/// The baseline assumption is documented in `docs/token-savings.md`: `baseline_tokens` is the
/// sum of `count_tokens(record.content)` for each source record that contributed a hit.
/// `saved_tokens = max(0, baseline_tokens - returned_tokens)`.
#[derive(Debug, Clone, serde::Serialize)]
struct HostCapabilityStatus {
    host: &'static str,
    available: bool,
}

#[derive(Debug, Clone, Default, serde::Serialize)]
struct CandidateQueueBacklog {
    dir: Option<String>,
    queue_files: usize,
    pending_entries: usize,
}

fn format_optional_ratio(ratio: Option<f64>) -> String {
    ratio.map_or_else(|| "N/A".to_string(), |r| format!("{r:.3}"))
}

fn format_optional_ms(ms: Option<f64>) -> String {
    ms.map_or_else(|| "N/A".to_string(), |v| format!("{v:.1}ms"))
}

fn detect_host_capabilities() -> Vec<HostCapabilityStatus> {
    let hosts = [
        ("claude", "claude"),
        ("codex", "codex"),
        ("gemini", "gemini"),
        ("opencode", "opencode"),
    ];
    let path_var = env::var_os("PATH").unwrap_or_default();
    let dirs: Vec<_> = env::split_paths(&path_var).collect();
    hosts
        .into_iter()
        .map(|(host, bin)| {
            let available = dirs.iter().any(|dir| dir.join(bin).is_file());
            HostCapabilityStatus { host, available }
        })
        .collect()
}

fn candidate_queue_backlog() -> CandidateQueueBacklog {
    let Ok(dir) = candidate_queue::resolve_queue_dir() else {
        return CandidateQueueBacklog::default();
    };
    let mut queue_files = 0usize;
    let mut pending_entries = 0usize;
    if let Ok(entries) = fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("jsonl") {
                continue;
            }
            queue_files += 1;
            if let Ok(text) = fs::read_to_string(&path) {
                pending_entries += text.lines().filter(|l| !l.trim().is_empty()).count();
            }
        }
    }
    CandidateQueueBacklog {
        dir: Some(dir.display().to_string()),
        queue_files,
        pending_entries,
    }
}

fn format_telemetry_v2_report(
    rollup: &TelemetryV2Rollup,
    caps: &[HostCapabilityStatus],
    backlog: &CandidateQueueBacklog,
) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let _ = writeln!(out, "Artesian Telemetry v2");
    let _ = writeln!(
        out,
        "  read_calls: {} (with_hits: {})  write_calls: {} (rejected_qualify: {})  mark_used: {}",
        rollup.read_calls,
        rollup.read_calls_with_hits,
        rollup.write_calls,
        rollup.write_rejected_qualify,
        rollup.mark_used_calls
    );
    let _ = writeln!(
        out,
        "  recall_to_use_ratio: {}",
        format_optional_ratio(rollup.recall_to_use_ratio)
    );
    let _ = writeln!(
        out,
        "  hooks: invocations={} noop={} skipped={} errors={} timeouts={} latency_p50={} latency_p95={}",
        rollup.hook_invocations,
        rollup.hook_noop,
        rollup.hook_skipped,
        rollup.hook_errors,
        rollup.hook_timeouts,
        format_optional_ms(rollup.hook_latency_ms_p50),
        format_optional_ms(rollup.hook_latency_ms_p95)
    );
    if !rollup.by_skip_reason.is_empty() {
        let reasons: Vec<String> = rollup
            .by_skip_reason
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        let _ = writeln!(out, "  skip_reasons: {}", reasons.join(" "));
    }
    if let Some(count) = rollup.by_skip_reason.get("fallback_empty_backend")
        && *count > 0
    {
        let _ = writeln!(
            out,
            "  WARNING: fallback_empty_backend={count} — hooks fell back to an empty local backend; check ARTESIAN_CONFIG / default config discovery"
        );
    }
    let _ = writeln!(
        out,
        "  tokens: returned={} baseline={} saved={}",
        rollup.tokens_returned, rollup.tokens_corpus_baseline, rollup.tokens_saved_vs_baseline
    );
    let _ = writeln!(out);
    let _ = writeln!(out, "By harness:");
    let _ = writeln!(
        out,
        "  {:<12} {:>6} {:>6} {:>7} {:>9} {:>8} {:>6}",
        "harness", "reads", "hits", "writes", "mark_used", "ratio", "hooks"
    );
    if rollup.by_harness.is_empty() {
        let _ = writeln!(out, "  (none recorded yet)");
    } else {
        for (harness, stats) in &rollup.by_harness {
            let _ = writeln!(
                out,
                "  {:<12} {:>6} {:>6} {:>7} {:>9} {:>8} {:>6}",
                harness,
                stats.read_calls,
                stats.read_calls_with_hits,
                stats.write_calls,
                stats.mark_used_calls,
                format_optional_ratio(stats.recall_to_use_ratio),
                stats.hook_invocations,
            );
        }
    }
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "Host capabilities: {}",
        caps.iter()
            .map(|c| format!("{}={}", c.host, if c.available { "ok" } else { "missing" }))
            .collect::<Vec<_>>()
            .join("  ")
    );
    let _ = writeln!(
        out,
        "Candidate queue backlog: {} pending entries across {} queue file(s) (dir={})",
        backlog.pending_entries,
        backlog.queue_files,
        backlog.dir.as_deref().unwrap_or("unavailable"),
    );
    out
}

fn tokens_command(json: bool, since: Option<String>, by_op: bool, v2: bool) -> Result<()> {
    if v2 {
        let rollup = load_telemetry_v2_rollup();
        let caps = detect_host_capabilities();
        let backlog = candidate_queue_backlog();
        if json {
            let payload = serde_json::json!({
                "telemetry_v2": rollup,
                "host_capabilities": caps,
                "candidate_queue_backlog": backlog,
            });
            println!("{}", serde_json::to_string_pretty(&payload)?);
            return Ok(());
        }
        print!("{}", format_telemetry_v2_report(&rollup, &caps, &backlog));
        return Ok(());
    }

    let since_dt = since
        .as_deref()
        .map(|s| {
            chrono::DateTime::parse_from_rfc3339(s)
                .with_context(|| format!("invalid --since timestamp: {s}"))
                .map(|dt| dt.with_timezone(&chrono::Utc))
        })
        .transpose()?;

    let rollup = load_savings_rollup(since_dt);

    if json {
        println!("{}", serde_json::to_string_pretty(&rollup)?);
        return Ok(());
    }

    if rollup.calls == 0 {
        println!("No token-savings data recorded yet. Run some recalls first.");
        return Ok(());
    }

    let pct = if rollup.baseline_total > 0 {
        100.0 * rollup.saved_total as f64 / rollup.baseline_total as f64
    } else {
        0.0
    };
    println!(
        "Artesian saved ~{} tokens across {} recalls (~{:.0}% vs loading the source records)",
        rollup.saved_total, rollup.calls, pct
    );

    if by_op && !rollup.by_op.is_empty() {
        println!();
        println!("By operation:");
        let mut ops: Vec<_> = rollup.by_op.iter().collect();
        ops.sort_by_key(|(name, _)| name.as_str());
        for (op, stats) in ops {
            let op_pct = if stats.baseline_total > 0 {
                100.0 * stats.saved_total as f64 / stats.baseline_total as f64
            } else {
                0.0
            };
            println!(
                "  {op}: saved {saved} tokens / {calls} recalls ({pct:.0}%)",
                saved = stats.saved_total,
                calls = stats.calls,
                pct = op_pct,
            );
        }
    }

    Ok(())
}

fn quota_command(json: bool) -> Result<()> {
    let statuses = read_local_quota();
    if json {
        println!("{}", serde_json::to_string_pretty(&statuses)?);
        return Ok(());
    }

    println!(
        "{:<8} {:<8} {:<9} {:>7} {:>11} source",
        "agent", "window", "status", "used", "resets"
    );
    for status in statuses {
        let used = status
            .pct
            .map(|pct| format!("{pct:.1}%"))
            .unwrap_or_else(|| "-".to_string());
        let resets = status
            .resets_at
            .map(|value| value.format("%Y-%m-%dT%H:%MZ").to_string())
            .unwrap_or_else(|| "-".to_string());
        let source = status
            .source
            .as_ref()
            .map(|path| path.display().to_string())
            .or(status.message)
            .unwrap_or_else(|| "-".to_string());
        let status_label = match status.status {
            QuotaStatusKind::Known => "known",
            QuotaStatusKind::Unknown => "unknown",
        };
        println!(
            "{:<8} {:<8} {:<9} {:>7} {:>11} {}",
            status.agent, status.window, status_label, used, resets, source
        );
    }
    Ok(())
}

async fn perf(config_path: PathBuf, root: PathBuf, budget_tokens: Option<usize>) -> Result<()> {
    let memory_config = memory_config_for_command(&config_path, root.clone(), None)?;
    let backend = open_memory_backend(&memory_config)?;

    // --- (1) Estimate full-replay cost ---
    let hits = backend
        .find(MemoryQuery::new("").with_limit(2000))
        .await
        .unwrap_or_default();

    let total_tokens: usize = hits.iter().map(|h| count_tokens(&h.record.content)).sum();
    let stored_count = hits.len();

    // --- (2) CCS budget ---
    let ccs_budget = budget_tokens.unwrap_or(2048);
    let saving_pct = if total_tokens > 0 {
        let saved = total_tokens.saturating_sub(ccs_budget);
        100.0 * saved as f64 / total_tokens as f64
    } else {
        0.0
    };

    println!("# artesian perf");
    println!();
    println!("  Stored memories (sampled): {stored_count}");
    println!("  Estimated full-replay cost: {total_tokens} tokens");
    println!("  ACC committed-context budget: {ccs_budget} tokens");
    if total_tokens > ccs_budget {
        println!("  Saving vs full replay: {saving_pct:.1}%");
    } else if total_tokens == 0 {
        println!("  (No memories stored yet — run `artesian memory store` to populate.)");
    } else {
        println!("  Memory fits in CCS budget ({total_tokens} ≤ {ccs_budget} tokens).");
    }
    println!();

    // --- (3) Compaction-survival check ---
    println!("## Compaction-survival check");
    let temp_dir = std::env::temp_dir().join(format!("artesian-perf-{}", std::process::id()));
    std::fs::create_dir_all(&temp_dir)?;
    let anchor_store = AnchorAnchorStore::from_log_path(temp_dir.join("perf-log.md"));

    let test_anchor = SessionAnchor::new(
        "perf-check: compaction-survival probe",
        "verify: plan and next-step are intact after simulated compaction",
    );
    anchor_store.set(test_anchor.clone()).await?;

    // Simulate compaction: fresh recovery from the written anchor.
    let context = recover_after_compaction(&anchor_store, backend.as_ref(), 3).await?;
    std::fs::remove_dir_all(&temp_dir).ok();

    match context {
        Some(ctx) if ctx.anchor.current_task == test_anchor.current_task => {
            println!("  PASS  plan + next-step intact after simulated compaction");
            println!("  anchor.current_task = {:?}", ctx.anchor.current_task);
            println!("  anchor.next_step    = {:?}", ctx.anchor.next_step);
        }
        Some(ctx) => {
            anyhow::bail!(
                "compaction-survival FAIL: recovered task {:?} ≠ expected {:?}",
                ctx.anchor.current_task,
                test_anchor.current_task
            );
        }
        None => {
            anyhow::bail!("compaction-survival FAIL: no anchor found after write + recover");
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use flume::loop_core::{
        LOOP_INVARIANT_TAG as INVARIANT_TAG, LOOP_SKILL_TAG as SKILL_TAG, LOOP_SPEC_TAG as SPEC_TAG,
    };
    use std::collections::VecDeque;

    #[test]
    fn qdrant_auth_failure_diagnostic_names_key_env_without_rebuild_hint() {
        let config = MemoryConfig {
            backend: MemoryBackendKind::Qdrant,
            root: ".artesian".to_string(),
            collection: "artesian-memory".to_string(),
            collections: std::collections::BTreeMap::new(),
            collections_discovery: Default::default(),
            project: None,
            qdrant_url: Some("http://127.0.0.1:6334".to_string()),
            qdrant_rest_url: None,
            qdrant_fallback_url: None,
            qdrant_fallback_rest_url: None,
            qdrant_api_key_env: Some("QDRANT__SERVICE__API_KEY".to_string()),
            qdrant_api_key_file: Some("~/.macray/qdrant.env".to_string()),
            qdrant_no_proxy: false,
            local_rerank_enabled: true,
            hyde_enabled: false,
            multi_query_enabled: false,
            debate_enabled: false,
            llm_consolidation_enabled: false,
            rerank: false,
            rerank_candidates: 0,
            semantic_cache: Default::default(),
            track_access: true,
            track_savings: true,
            require_user_id: false,
            require_tags_prefix: Vec::new(),
            projects: std::collections::BTreeMap::new(),
            tag_schema: Default::default(),
            guards: Default::default(),
            degraded_text_policy: Default::default(),
            upkeep: Default::default(),
        };

        let diagnostic = qdrant_backend_diagnostic_with_key_state(
            &config,
            "backend error: status: Unauthenticated, message: invalid API key",
            false,
        )
        .expect("auth failures should produce a Qdrant diagnostic");

        assert!(diagnostic.summary.contains("QDRANT__SERVICE__API_KEY"));
        assert!(diagnostic.fix.contains("QDRANT__SERVICE__API_KEY"));
        assert!(diagnostic.fix.contains("qdrant_api_key_file"));
        assert!(!diagnostic.summary.contains("not available in this build"));
        assert!(!diagnostic.fix.contains("memory rebuild"));
    }

    #[test]
    fn claude_registration_strategy_uses_file_for_sandboxed_artesian_home() {
        let tmp = temp_path("artesian-claude-home-strategy");
        let real_home = tmp.join("real-home");
        let artesian_home = tmp.join("artesian-home");
        fs::create_dir_all(&real_home).expect("create real home");
        fs::create_dir_all(&artesian_home).expect("create artesian home");

        assert_eq!(
            claude_user_registration_strategy_for(Some(&artesian_home), Some(&real_home), true),
            ClaudeUserRegistrationStrategy::DirectFile
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn claude_registration_strategy_prefers_cli_without_artesian_home() {
        assert_eq!(
            claude_user_registration_strategy_for(None, Some(Path::new("/home/user")), true),
            ClaudeUserRegistrationStrategy::ExternalCli
        );
    }

    struct ScriptedLoopCommands {
        verify_results: VecDeque<(bool, String)>,
        worker_results: VecDeque<bool>,
        worker_calls: u32,
    }

    impl ScriptedLoopCommands {
        fn new<I, S>(verify_results: I) -> Self
        where
            I: IntoIterator<Item = (bool, S)>,
            S: Into<String>,
        {
            Self {
                verify_results: verify_results
                    .into_iter()
                    .map(|(passed, output)| (passed, output.into()))
                    .collect(),
                worker_results: VecDeque::new(),
                worker_calls: 0,
            }
        }

        fn with_workers(mut self, worker_results: impl IntoIterator<Item = bool>) -> Self {
            self.worker_results = worker_results.into_iter().collect();
            self
        }
    }

    impl LoopCommands for ScriptedLoopCommands {
        fn run_worker<'a>(
            &'a mut self,
            _cmd: &'a str,
            _env: Vec<(String, String)>,
            _timeout: Option<Duration>,
        ) -> LoopCommandFuture<'a, bool> {
            self.worker_calls += 1;
            let result = self.worker_results.pop_front().unwrap_or(true);
            Box::pin(async move { Ok(result) })
        }

        fn verify_goal<'a>(
            &'a mut self,
            _cmd: &'a str,
            _timeout: Option<Duration>,
        ) -> LoopCommandFuture<'a, (bool, String)> {
            let result = self
                .verify_results
                .pop_front()
                .unwrap_or((false, "script exhausted".to_string()));
            Box::pin(async move { Ok(result) })
        }
    }

    fn loop_options(tmp: &Path, run_id: &str) -> LoopRunOptions {
        LoopRunOptions {
            goal: "cargo test".to_string(),
            worker_cmd: Some("fix-it".to_string()),
            max_turns: 2,
            max_wall: None,
            poll: false,
            learn: true,
            run_id: run_id.to_string(),
            run_log_dir: tmp.join("runs"),
            stop_file: tmp.join("STOP"),
            collection: String::new(),
            track_savings: false,
            max_remediation_attempts: flume::loop_core::LOOP_REMEDIATION_ATTEMPTS_DEFAULT,
            cancel: Default::default(),
            on_progress: None,
            quota: QuotaLoopConfig {
                reader: flume::quota::QuotaReadOptions {
                    codex_home: Some(tmp.join("missing-codex")),
                    claude_roots: vec![tmp.join("missing-claude")],
                },
                ..QuotaLoopConfig::default()
            },
        }
    }

    async fn run_scripted_loop(
        tmp: &Path,
        run_id: &str,
        backend: Option<&dyn MemoryBackend>,
        commands: &mut ScriptedLoopCommands,
        mut options: LoopRunOptions,
    ) -> anyhow::Result<flume::loop_core::LoopRunReport> {
        options.run_id = run_id.to_string();
        options.run_log_dir = tmp.join("runs");
        options.stop_file = tmp.join("STOP");
        let anchor_store = AnchorAnchorStore::new(tmp.join("anchors"));
        run_loop_core(options, backend, &anchor_store, commands).await
    }

    #[tokio::test]
    async fn loop_run_log_writes_turn_and_summary_jsonl() {
        let tmp = temp_path("artesian-loop-log");
        fs::create_dir_all(&tmp).expect("tmp should be created");
        let mut commands =
            ScriptedLoopCommands::new([(false, "initial fail"), (false, "still failing")])
                .with_workers([true]);
        let mut options = loop_options(&tmp, "run-log");
        options.max_turns = 1;
        options.learn = false;

        let result = run_scripted_loop(&tmp, "run-log", None, &mut commands, options)
            .await
            .expect("run_scripted_loop should not error");
        assert_eq!(result.outcome, "max-turns", "loop should stop at max-turns");
        let log_path = tmp.join("runs").join("run-log.jsonl");
        let lines: Vec<String> = fs::read_to_string(&log_path)
            .expect("run-log should exist")
            .lines()
            .map(str::to_string)
            .collect();
        assert_eq!(lines.len(), 2);
        let turn: Value = serde_json::from_str(&lines[0]).expect("turn should be JSON");
        assert_eq!(turn["type"], "turn");
        assert_eq!(turn["turn"], 1);
        assert_eq!(turn["verify_result"], "failed");
        let summary: Value = serde_json::from_str(&lines[1]).expect("summary should be JSON");
        assert_eq!(summary["type"], "summary");
        assert_eq!(summary["outcome"], "max-turns");
        assert_eq!(summary["turns"], 1);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn loop_success_stores_verified_skill_and_spec() {
        let tmp = temp_path("artesian-loop-learn");
        fs::create_dir_all(&tmp).expect("tmp should be created");
        let backend = aquifer::FilesBackend::new(tmp.join("memory"));
        let mut commands =
            ScriptedLoopCommands::new([(false, "initial fail"), (true, "ok")]).with_workers([true]);
        let options = loop_options(&tmp, "learn-success");

        let report = run_scripted_loop(
            &tmp,
            "learn-success",
            Some(&backend),
            &mut commands,
            options,
        )
        .await
        .expect("loop should succeed");
        assert_eq!(report.turns, 1);
        assert!(report.run_log_path.exists());

        let mut skill_query = MemoryQuery::new("cargo test").with_limit(10);
        skill_query.tags = vec![SKILL_TAG.to_string()];
        let skills = backend.find(skill_query).await.expect("find skills");
        assert!(
            skills
                .iter()
                .any(|hit| hit.record.content.contains("verified approach"))
        );

        let mut spec_query = MemoryQuery::new("cargo test").with_limit(10);
        spec_query.tags = vec![SPEC_TAG.to_string()];
        let specs = backend.find(spec_query).await.expect("find specs");
        assert!(
            specs
                .iter()
                .any(|hit| hit.record.content.contains("sharper spec"))
        );
        let _ = fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn loop_corrected_failed_check_stores_deduplicated_invariant() {
        let tmp = temp_path("artesian-loop-invariant");
        fs::create_dir_all(&tmp).expect("tmp should be created");
        let backend = aquifer::FilesBackend::new(tmp.join("memory"));

        for run_id in ["invariant-one", "invariant-two"] {
            let mut commands = ScriptedLoopCommands::new([
                (false, "initial fail"),
                (false, "missing required fixture"),
                (true, "ok"),
            ])
            .with_workers([true, true]);
            let options = loop_options(&tmp, run_id);
            run_scripted_loop(&tmp, run_id, Some(&backend), &mut commands, options)
                .await
                .expect("loop should succeed after correction");
        }

        let mut invariant_query = MemoryQuery::new("missing required fixture").with_limit(10);
        invariant_query.tags = vec![INVARIANT_TAG.to_string()];
        let invariants = backend
            .find(invariant_query)
            .await
            .expect("find invariants");
        let learned: Vec<_> = invariants
            .iter()
            .filter(|hit| hit.record.tags.iter().any(|tag| tag == "auto-invariant"))
            .collect();
        assert_eq!(learned.len(), 1);
        assert!(learned[0].record.content.contains("turn 1"));
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn format_compact_recovery_markdown_is_bounded_and_concise() {
        let mut anchor = SessionAnchor::new("x".repeat(500), "y".repeat(400));
        anchor.plan_pointer = Some("plan/path.md".to_string());
        anchor.last_decisions = vec![
            "decision one".to_string(),
            "decision two".to_string(),
            "decision three".to_string(),
            "decision four".to_string(),
        ];
        let rendered = format_compact_recovery_markdown(&anchor, HOOK_RECOVERY_MAX_CHARS);
        assert!(rendered.starts_with("[Artesian compaction recovery]"));
        assert!(rendered.chars().count() <= HOOK_RECOVERY_MAX_CHARS);
        assert!(rendered.contains("decision three"));
        assert!(!rendered.contains("decision four"));
    }

    #[test]
    fn is_non_anchor_prompt_filters_utility_and_orchestration_noise() {
        assert!(is_non_anchor_prompt(""));
        assert!(is_non_anchor_prompt("ok"));
        assert!(is_non_anchor_prompt("NO_REPLY"));
        assert!(is_non_anchor_prompt("Tidy-up: tidy your memory now"));
        assert!(is_non_anchor_prompt(
            "[Orca sent this automation run.] check"
        ));
        assert!(is_non_anchor_prompt("[Routine:api] daily check"));
        assert!(!is_non_anchor_prompt(
            "Fix boolean outputSchema in artesian-mcp"
        ));
    }

    #[test]
    fn extract_last_user_prompt_from_transcript_reads_tail_and_skips_noise() {
        let tmp = temp_path("artesian-transcript-tail");
        fs::create_dir_all(&tmp).expect("create tmp");
        let transcript = tmp.join("session.jsonl");
        let content = [
            r#"{"role":"user","content":"Implement multi-harness compact hooks"}"#,
            r#"{"role":"assistant","content":"working"}"#,
            r#"{"role":"user","content":"ok"}"#,
            r#"{"role":"user","content":"[Routine:codex] ignored"}"#,
        ]
        .join("\n");
        fs::write(&transcript, content).expect("write transcript");
        assert_eq!(
            extract_last_user_prompt_from_transcript(&transcript).as_deref(),
            Some("Implement multi-harness compact hooks")
        );
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn codex_and_antigravity_hooks_install_merges_and_is_idempotent() {
        let tmp = temp_path("artesian-multi-harness-hooks");
        let codex_hooks = tmp.join(".codex").join("hooks.json");
        let agy_hooks = tmp.join(".gemini").join("config").join("hooks.json");
        fs::create_dir_all(codex_hooks.parent().unwrap()).expect("create codex dir");
        fs::create_dir_all(agy_hooks.parent().unwrap()).expect("create agy dir");
        fs::write(
            &codex_hooks,
            serde_json::to_string_pretty(&json!({
                "hooks": {
                    "PreToolUse": [{
                        "matcher": "Bash",
                        "hooks": [{"type": "command", "command": "guard"}]
                    }]
                }
            }))
            .unwrap(),
        )
        .unwrap();
        fs::write(
            &agy_hooks,
            serde_json::to_string_pretty(&json!({
                "orca-status": {"Stop": [{"type": "command", "command": "orca-hook"}]}
            }))
            .unwrap(),
        )
        .unwrap();

        let cfg = Path::new("/tmp/test-artesian.toml");
        assert!(install_codex_hooks_at(&codex_hooks, Some(cfg)).unwrap());
        assert!(!install_codex_hooks_at(&codex_hooks, Some(cfg)).unwrap());
        let codex_val: Value =
            serde_json::from_str(&fs::read_to_string(&codex_hooks).unwrap()).unwrap();
        assert_eq!(count_hook_command(&codex_val, "PreToolUse", "guard"), 1);
        assert_eq!(
            codex_val["hooks"]["SessionStart"][0]["matcher"],
            "startup|compact|clear"
        );
        // P0-3: structured assistantMessage arrays/objects parse cleanly.
        let structured: HookInput = serde_json::from_value(json!({
            "assistantMessage": [
                { "type": "text", "text": "Used node:abc123 for the fix." },
                { "content": [{ "text": "Verified." }] }
            ]
        }))
        .unwrap();
        let extracted = structured
            .assistant_message_text()
            .expect("structured assistant text");
        assert!(extracted.contains("node:abc123"), "{extracted}");
        assert!(extracted.contains("Verified."), "{extracted}");

        // P1-2: warn when qdrant_api_key_env lacks qdrant_api_key_file or points to shell rc.
        let mut qcfg = artesian_core::ArtesianConfig::from_toml(
            "mode = \"memory\"\nagents = []\n[memory]\nbackend = \"qdrant\"\nroot = \".artesian\"\ncollection = \"demo\"\nqdrant_api_key_env = \"QDRANT_API_KEY\"\n",
        )
        .unwrap()
        .memory;
        let env_only_warnings = qdrant_api_key_config_warnings(&qcfg);
        assert_eq!(env_only_warnings.len(), 1);
        assert!(env_only_warnings[0].contains("chmod 0600"));
        qcfg.qdrant_api_key_file = Some("/Users/demo/.zshrc".to_string());
        let rc_warnings = qdrant_api_key_config_warnings(&qcfg);
        assert_eq!(rc_warnings.len(), 1);
        assert!(rc_warnings[0].contains("shell rc file"));
        qcfg.qdrant_api_key_file = Some("/Users/demo/.config/artesian/qdrant.env".to_string());
        assert!(qdrant_api_key_config_warnings(&qcfg).is_empty());
        assert_eq!(
            count_hook_command(
                &codex_val,
                "SessionStart",
                "artesian hooks codex session-start --config /tmp/test-artesian.toml --root .artesian"
            ),
            1
        );
        assert_eq!(
            count_hook_command(
                &codex_val,
                "UserPromptSubmit",
                "artesian hooks codex prompt-submit --config /tmp/test-artesian.toml --root .artesian"
            ),
            1
        );
        assert_eq!(
            count_hook_command(
                &codex_val,
                "Stop",
                "artesian hooks codex stop --config /tmp/test-artesian.toml --root .artesian"
            ),
            1
        );

        assert!(install_antigravity_hooks_at(&agy_hooks, Some(cfg)).unwrap());
        assert!(!install_antigravity_hooks_at(&agy_hooks, Some(cfg)).unwrap());
        let agy_val: Value =
            serde_json::from_str(&fs::read_to_string(&agy_hooks).unwrap()).unwrap();
        assert!(agy_val.get("orca-status").is_some());
        assert!(agy_val.get("artesian-memory").is_some());
        mcp_doctor::validate_hooks_json_schema(&agy_val)
            .expect("installed antigravity hooks.json must match Antigravity named-hook schema");
        let start_cmd = agy_val["artesian-memory"]["SessionStart"][0]["command"]
            .as_str()
            .expect("SessionStart command string");
        let prompt_cmd = agy_val["artesian-memory"]["PreInvocation"][0]["command"]
            .as_str()
            .expect("PreInvocation command string");
        let stop_cmd = agy_val["artesian-memory"]["Stop"][0]["command"]
            .as_str()
            .expect("Stop command string");
        assert!(
            start_cmd.starts_with('/') || start_cmd.starts_with("\"/"),
            "expected absolute binary path: {start_cmd}"
        );
        assert!(
            start_cmd.contains("hooks antigravity session-start --config /tmp/test-artesian.toml")
        );
        assert!(!start_cmd.contains("--root .artesian"));
        assert!(
            prompt_cmd.contains("hooks antigravity prompt-submit --config /tmp/test-artesian.toml")
        );
        assert!(stop_cmd.contains("hooks antigravity stop --config /tmp/test-artesian.toml"));
        assert!(!stop_cmd.contains("--root .artesian"));
        assert_eq!(agy_val["artesian-memory"]["SessionStart"][0]["timeout"], 10);
        assert_eq!(agy_val["artesian-memory"]["PreInvocation"][0]["timeout"], 5);
        assert_eq!(agy_val["artesian-memory"]["Stop"][0]["timeout"], 10);

        // Legacy Claude-wrapped artesian antigravity entries are migrated away without losing
        // orca-status or unrelated handlers inside hooks.Stop.
        fs::write(
            &agy_hooks,
            serde_json::to_string_pretty(&json!({
                "orca-status": {"Stop": [{"type": "command", "command": "orca-hook"}]},
                "hooks": {
                    "SessionStart": [{"hooks": [{"type": "command", "command": "artesian hooks antigravity session-start"}]}],
                    "Stop": [{"hooks": [{"type": "command", "command": "echo keep-me"}]}]
                }
            }))
            .unwrap(),
        )
        .unwrap();
        assert!(install_antigravity_hooks_at(&agy_hooks, None).unwrap());
        let migrated: Value =
            serde_json::from_str(&fs::read_to_string(&agy_hooks).unwrap()).unwrap();
        assert!(migrated.get("orca-status").is_some());
        assert!(migrated.get("artesian-memory").is_some());
        assert_eq!(count_hook_command(&migrated, "Stop", "echo keep-me"), 1);
        assert!(migrated["hooks"].get("SessionStart").is_none());
        let migrated_start = migrated["artesian-memory"]["SessionStart"][0]["command"]
            .as_str()
            .unwrap();
        assert!(migrated_start.ends_with("hooks antigravity session-start"));
        assert!(!migrated_start.contains("--root .artesian"));
        assert!(
            migrated["artesian-memory"]["Stop"][0]["command"]
                .as_str()
                .unwrap()
                .ends_with("hooks antigravity stop")
        );
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn claude_hooks_install_merges_and_is_idempotent() {
        let tmp = temp_path("artesian-claude-hooks");
        let settings = tmp.join(".claude").join("settings.json");
        let skill = tmp
            .join(".claude")
            .join("skills")
            .join("artesian-loop")
            .join("SKILL.md");
        fs::create_dir_all(settings.parent().expect("settings parent")).expect("create settings");
        fs::write(
            &settings,
            serde_json::to_string_pretty(&json!({
                "theme": "dark",
                "hooks": {
                    "PostToolUse": [
                        {
                            "matcher": "Edit|Write",
                            "hooks": [
                                {
                                    "type": "command",
                                    "command": "prettier --write"
                                }
                            ]
                        }
                    ],
                    "SessionStart": [
                        {
                            "hooks": [
                                {
                                    "type": "command",
                                    "command": "echo existing"
                                }
                            ]
                        }
                    ]
                }
            }))
            .expect("settings should encode"),
        )
        .expect("settings should write");

        let first =
            install_claude_hooks_at(settings.clone(), skill.clone()).expect("hooks should install");
        assert!(first.settings_changed);
        assert!(first.skill_created);
        let value: Value =
            serde_json::from_str(&fs::read_to_string(&settings).expect("settings should read"))
                .expect("settings should parse");
        assert_eq!(value["theme"], "dark");
        assert_eq!(
            count_hook_command(&value, "PostToolUse", "prettier --write"),
            1
        );
        assert_eq!(
            count_hook_command(&value, "SessionStart", CLAUDE_SESSION_START_COMMAND),
            1
        );
        assert_eq!(
            count_hook_command(&value, "PreCompact", CLAUDE_PRE_COMPACT_COMMAND),
            1
        );

        let second = install_claude_hooks_at(settings.clone(), skill.clone())
            .expect("second install should be clean");
        assert!(!second.settings_changed);
        assert!(!second.skill_created);
        let rerun: Value = serde_json::from_str(
            &fs::read_to_string(&settings).expect("settings should read after rerun"),
        )
        .expect("settings should parse after rerun");
        assert_eq!(value, rerun);
        assert_eq!(
            count_hook_command(&rerun, "SessionStart", CLAUDE_SESSION_START_COMMAND),
            1
        );
        assert_eq!(
            count_hook_command(&rerun, "PreCompact", CLAUDE_PRE_COMPACT_COMMAND),
            1
        );
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn claude_artesian_loop_skill_has_valid_frontmatter() {
        let tmp = temp_path("artesian-claude-skill");
        let skill = tmp.join("SKILL.md");
        assert!(write_claude_artesian_loop_skill(&skill).expect("skill should write"));
        let text = fs::read_to_string(&skill).expect("skill should read");
        let (header, body) = text
            .strip_prefix("---\n")
            .and_then(|rest| rest.split_once("\n---\n"))
            .expect("skill should have YAML frontmatter");
        assert!(header.lines().any(|line| line == "name: artesian-loop"));
        assert!(header.lines().any(|line| line.starts_with("description: ")));
        assert!(body.contains("memory.session.resume"));
        assert!(!write_claude_artesian_loop_skill(&skill).expect("existing skill should stay"));
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn mcp_wrapper_sources_shell_rc_and_execs_server() {
        let tmp = std::env::temp_dir().join(format!("artesian-wrapper-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let path = write_mcp_wrapper(&tmp).expect("write wrapper");
        assert_eq!(path, tmp.join("artesian").join("run-artesian-mcp.sh"));
        let body = fs::read_to_string(&path).expect("read wrapper");
        assert!(
            body.contains("exec artesian-mcp \"$@\""),
            "wrapper must exec the real server: {body}"
        );
        assert!(
            body.contains("QDRANT_API_KEY"),
            "wrapper must recover the key from the shell rc"
        );
        assert!(
            body.contains(".zshrc"),
            "wrapper must source the login shell rc"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&path).expect("stat").permissions().mode();
            assert_eq!(mode & 0o777, 0o755, "wrapper must be executable");
        }
        let _ = fs::remove_dir_all(&tmp);
    }

    fn count_hook_command(value: &Value, event: &str, command: &str) -> usize {
        value["hooks"][event]
            .as_array()
            .into_iter()
            .flatten()
            .flat_map(|group| {
                group
                    .get("hooks")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
            })
            .filter(|handler| {
                handler.get("type").and_then(Value::as_str) == Some("command")
                    && handler.get("command").and_then(Value::as_str) == Some(command)
            })
            .count()
    }

    fn temp_path(name: &str) -> PathBuf {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!("{name}-{}-{unique}", std::process::id()))
    }

    // ── dream-on-compact unit tests ──────────────────────────────────────────

    /// Helper: write a minimal artesian.toml with `dream_on_compact` set.
    fn write_compact_config(dir: &Path, dream_on_compact: bool) -> PathBuf {
        let config = dir.join("artesian.toml");
        let toml = format!(
            r#"mode = "memory"
dream_on_compact = {dream_on_compact}

[memory]
backend = "files"
root = ".artesian"
collection = "artesian-memory"

[[agents]]
role = "master"
agent = "claude-code"
"#
        );
        fs::write(&config, toml).expect("write test config");
        config
    }

    /// With no config file and no env override, the dream is disabled (default = off).
    #[test]
    fn dream_on_compact_defaults_to_off() {
        // Use a path that definitely does not exist so config-file fallback is skipped.
        let nonexistent = PathBuf::from("/tmp/artesian-no-such-config-xyz.toml");
        assert!(!pre_compact_dream_enabled(&nonexistent, None));
    }

    /// `dream_on_compact = false` in the config file keeps the dream disabled.
    #[test]
    fn dream_on_compact_false_in_config_stays_disabled() {
        let tmp = temp_path("doc-false");
        fs::create_dir_all(&tmp).expect("create tmp");
        let config = write_compact_config(&tmp, false);
        assert!(!pre_compact_dream_enabled(&config, None));
        let _ = fs::remove_dir_all(&tmp);
    }

    /// `dream_on_compact = true` in the config file enables the dream.
    #[test]
    fn dream_on_compact_true_in_config_enables_dream() {
        let tmp = temp_path("doc-true");
        fs::create_dir_all(&tmp).expect("create tmp");
        let config = write_compact_config(&tmp, true);
        assert!(pre_compact_dream_enabled(&config, None));
        let _ = fs::remove_dir_all(&tmp);
    }

    /// `env_override = "1"` enables the dream even when the config says false.
    #[test]
    fn dream_on_compact_env_var_overrides_config_enabled() {
        let tmp = temp_path("doc-env-on");
        fs::create_dir_all(&tmp).expect("create tmp");
        let config = write_compact_config(&tmp, false);
        assert!(
            pre_compact_dream_enabled(&config, Some("1")),
            "env override=1 must override config false"
        );
        let _ = fs::remove_dir_all(&tmp);
    }

    /// `env_override = "0"` disables the dream even when the config says true.
    #[test]
    fn dream_on_compact_env_var_overrides_config_disabled() {
        let tmp = temp_path("doc-env-off");
        fs::create_dir_all(&tmp).expect("create tmp");
        let config = write_compact_config(&tmp, true);
        assert!(
            !pre_compact_dream_enabled(&config, Some("0")),
            "env override=0 must override config true"
        );
        let _ = fs::remove_dir_all(&tmp);
    }

    /// `spawn_detached_dream` with a non-existent executable must not panic and must not
    /// return an error (errors are swallowed — the checkpoint already succeeded).
    #[test]
    fn spawn_detached_dream_error_is_non_fatal() {
        let tmp = temp_path("spawn-nonfatal");
        let config = tmp.join("artesian.toml");
        let root = tmp.join(".artesian");
        // spawn_detached_dream resolves via current_exe() which exists; but since the
        // dream target dir does not need to actually run, we only verify the function
        // returns without panicking. We can't intercept the child process in a unit test,
        // so we use a config path that guarantees the dream binary's `dream` subcommand
        // will immediately exit with an error (config does not exist) — which should be
        // silently swallowed.
        // Just call the function; the test passes if it does not panic.
        spawn_detached_dream(&config, &root);
    }

    #[test]
    fn write_mcp_servers_json_preserves_existing_env_and_unknown_fields() {
        let tmp = temp_path("desktop-preserve");
        fs::create_dir_all(&tmp).expect("create tmp");
        let target = tmp.join("claude_desktop_config.json");
        let initial = json!({
            "mcpServers": {
                MCP_SERVER_NAME: {
                    "command": "/old/artesian-mcp",
                    "args": ["--old"],
                    "customField": "keep-me",
                    "env": {
                        "QDRANT_API_KEY": "from-env",
                        "CUSTOM_VAR": "123"
                    }
                }
            }
        });
        write_json(&target, &initial).expect("seed json");
        write_mcp_servers_json(
            &target,
            "/new/artesian-mcp",
            Path::new("/cfg/artesian.toml"),
        )
        .expect("update json");
        let parsed: Value =
            serde_json::from_str(&fs::read_to_string(&target).expect("read json")).expect("parse");
        let entry = &parsed["mcpServers"][MCP_SERVER_NAME];
        assert_eq!(entry["command"], "/new/artesian-mcp");
        assert_eq!(entry["customField"], "keep-me");
        assert_eq!(entry["env"]["QDRANT_API_KEY"], "from-env");
        assert_eq!(entry["env"]["CUSTOM_VAR"], "123");
        assert_eq!(entry["env"]["ARTESIAN_MCP_TOOL_HINT"], MCP_TOOL_HINT);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn plugins_artesian_hooks_json_uses_valid_hooks_schema() {
        let plugin_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../plugins/artesian");
        let hooks_path = plugin_root.join("hooks.json");
        let text = fs::read_to_string(&hooks_path).expect("read plugins/artesian/hooks.json");
        let val: Value = serde_json::from_str(&text).expect("parse hooks.json");
        mcp_doctor::validate_hooks_json_schema(&val).expect("valid hooks.json schema");
        assert!(val.get("hooks").is_none());
        for (event, expected_subcmd) in [
            ("SessionStart", "session-start"),
            ("PreInvocation", "prompt-submit"),
            ("Stop", "stop"),
        ] {
            let cmd = val["artesian-memory"][event][0]["command"]
                .as_str()
                .expect("command string");
            assert_eq!(
                cmd,
                format!("node bin/run-launcher.mjs artesian hooks antigravity {expected_subcmd}")
            );
            assert!(!cmd.contains("--root .artesian"));
        }
    }

    #[test]
    fn plugins_artesian_version_parity() {
        let plugin_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../plugins/artesian");
        let read_ver = |rel: &str| {
            let val: Value =
                serde_json::from_str(&fs::read_to_string(plugin_root.join(rel)).unwrap()).unwrap();
            val["version"].as_str().unwrap().to_string()
        };
        let manifest_ver = read_ver("plugin.json");
        let claude_ver = read_ver(".claude-plugin/plugin.json");
        let launcher = fs::read_to_string(plugin_root.join("bin/artesian-mcp")).unwrap();
        let launcher_ver =
            mcp_doctor::extract_launcher_version(&launcher).expect("VERSION in bin/artesian-mcp");
        assert_eq!(manifest_ver, claude_ver);
        assert_eq!(manifest_ver, launcher_ver);
    }

    #[test]
    fn hook_input_aliases_and_antigravity_debounce() {
        let codex: HookInput =
            serde_json::from_str(r#"{"prompt":"Fix codex hook","session_id":"s1"}"#).unwrap();
        assert_eq!(codex.last_user_input.as_deref(), Some("Fix codex hook"));
        assert!(!should_debounce_pre_invocation("codex", &codex));

        let agy_first: HookInput = serde_json::from_str(
            r#"{"lastUserInput":"Run audit","invocationNum":0,"continuationActive":false,"terminationReason":"NO_TOOL_CALL","artifactDirectoryPath":"/tmp/art"}"#,
        )
        .unwrap();
        assert_eq!(agy_first.last_user_input.as_deref(), Some("Run audit"));
        assert_eq!(agy_first.invocation_num, Some(0));
        assert_eq!(agy_first.continuation_active, Some(false));
        assert_eq!(
            agy_first.termination_reason.as_deref(),
            Some("NO_TOOL_CALL")
        );
        assert_eq!(agy_first.artifact_dir.as_deref(), Some("/tmp/art"));
        assert!(!should_debounce_pre_invocation("antigravity", &agy_first));

        let agy_follow: HookInput =
            serde_json::from_str(r#"{"lastUserInput":"Run audit","invocationNum":3}"#).unwrap();
        assert!(should_debounce_pre_invocation("antigravity", &agy_follow));
        assert!(!should_debounce_pre_invocation("claude-code", &agy_follow));
    }

    #[test]
    fn hook_recall_dedups_and_formats_node_id() {
        let mut state = hook_filters::HookSessionState::default();
        let make_hit = |id: &str, content: &str| {
            SearchHit::keyword(
                MemoryRecord::new(
                    aquifer::MemoryId::new(id),
                    id,
                    content,
                    vec![],
                    BTreeMap::new(),
                    MemoryTier::L1Atom,
                ),
                1.0,
            )
        };
        let hits = vec![
            make_hit("node:11111111", "Always keep Cargo target dir on t7_ssd."),
            make_hit("node:22222222", "Use curated 8 predicates for graph edges."),
        ];
        let first = format_bounded_recall_with_dedup(
            "[Artesian memory context]",
            &hits,
            4,
            HOOK_PROMPT_RECALL_MAX_TOKENS,
            &mut state,
        )
        .expect("first recall");
        assert!(first.contains("- [node:11111111] Always keep Cargo target dir on t7_ssd."));
        assert!(first.contains("- [node:22222222] Use curated 8 predicates for graph edges."));

        let second = format_bounded_recall_with_dedup(
            "[Artesian memory context]",
            &hits,
            4,
            HOOK_PROMPT_RECALL_MAX_TOKENS,
            &mut state,
        );
        assert!(second.is_none(), "already-injected IDs must be deduped");
    }

    #[tokio::test]
    async fn startup_project_memory_and_passive_stop_mark_used() {
        let tmp = temp_path("hook-startup-mark-used");
        let files = Arc::new(aquifer::FilesBackend::new(&tmp));
        let backend: Arc<dyn MemoryBackend> = files.clone();
        let mut inv = StoreMemory::atom("Never run cargo build on internal SSD root.")
            .with_record_kind(aquifer::RecordKind::State);
        inv.tags = vec!["invariant".to_string()];
        inv.project = Some("artesian".to_string());
        let stored_inv = backend.store(inv).await.expect("store invariant");

        let mut st = hook_filters::HookSessionState::default();
        let baseline = fetch_startup_project_memory(&backend, "artesian", &mut st)
            .await
            .expect("startup baseline");
        assert!(baseline.starts_with("[Artesian project memory]"));
        assert!(baseline.contains(&stored_inv.node_id));
        assert!(count_tokens(&baseline) <= HOOK_STARTUP_MEMORY_MAX_TOKENS);
        assert!(st.injected_node_ids.contains(&stored_inv.node_id));

        let marked = passive_mark_used_from_turn(
            Some(&backend),
            &mut st,
            &format!(
                "Verified invariant {} kept target dir off internal SSD.",
                stored_inv.node_id
            ),
        )
        .await;
        assert_eq!(marked, 1);
        let updated = backend
            .get_node(&stored_inv.node_id)
            .await
            .expect("get_node")
            .expect("exists");
        assert_eq!(updated.useful_count, 1);

        let marked_again = passive_mark_used_from_turn(
            Some(&backend),
            &mut st,
            &format!("Still respecting {}.", stored_inv.node_id),
        )
        .await;
        assert_eq!(
            marked_again, 0,
            "already consumed hint must not double-count"
        );
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn hook_input_handles_structured_response_and_duplicate_assistant_fields() {
        let structured: HookInput = serde_json::from_str(
            r#"{"session_id":"s1","rootConversationId":"r1","cwd":"/work","response":{"text":"ignored"}}"#,
        )
        .expect("structured response object must not drop HookInput");
        assert_eq!(structured.session_id.as_deref(), Some("s1"));
        assert_eq!(structured.root_session_id.as_deref(), Some("r1"));
        assert_eq!(structured.cwd.as_deref(), Some("/work"));
        assert_eq!(
            structured.assistant_message_text().as_deref(),
            Some("ignored")
        );

        let dup: HookInput = serde_json::from_str(
            r#"{"session_id":"s2","assistantMessage":"inline text","response":"fallback text"}"#,
        )
        .expect("duplicate assistant aliases must not drop HookInput");
        assert_eq!(dup.session_id.as_deref(), Some("s2"));
        assert_eq!(dup.assistant_message_text().as_deref(), Some("inline text"));
    }

    #[test]
    fn stop_memory_nudge_defaults_off_and_env_overrides() {
        let tmp = temp_path("stop-nudge-cfg");
        fs::create_dir_all(&tmp).unwrap();
        let cfg = tmp.join("artesian.toml");
        let base = |val: bool| {
            format!(
                "mode = \"memory\"\nstop_memory_nudge = {val}\n\n[memory]\nbackend = \"files\"\nroot = \".artesian\"\ncollection = \"artesian-memory\"\n\n[[agents]]\nrole = \"master\"\nagent = \"claude-code\"\n"
            )
        };
        fs::write(&cfg, base(false)).unwrap();
        assert!(!stop_memory_nudge_enabled(&cfg, None));
        assert!(stop_memory_nudge_enabled(&cfg, Some("1")));
        fs::write(&cfg, base(true)).unwrap();
        assert!(stop_memory_nudge_enabled(&cfg, None));
        assert!(!stop_memory_nudge_enabled(&cfg, Some("0")));
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn resolve_hook_config_path_precedence_and_no_shadowing() {
        let tmp = temp_path("hook-cfg-resolve");
        let nested_cwd = tmp.join("repo/packages/app");
        let repo_cfg = tmp.join("repo/artesian.toml");
        let explicit_cfg = tmp.join("explicit.toml");
        let env_cfg = tmp.join("env.toml");
        let xdg_dir = tmp.join("xdg");
        let xdg_cfg = xdg_dir.join("artesian/artesian.toml");
        let home_dir = tmp.join("home");
        let home_cfg = home_dir.join(".config/artesian/artesian.toml");
        let unconfigured_cwd = Path::new("/tmp");

        fs::create_dir_all(&nested_cwd).unwrap();
        fs::create_dir_all(xdg_cfg.parent().unwrap()).unwrap();
        fs::create_dir_all(home_cfg.parent().unwrap()).unwrap();
        fs::write(&repo_cfg, "mode = \"memory\"\n").unwrap();
        fs::write(&explicit_cfg, "mode = \"memory\"\n").unwrap();
        fs::write(&env_cfg, "mode = \"memory\"\n").unwrap();
        fs::write(&xdg_cfg, "mode = \"memory\"\n").unwrap();
        fs::write(&home_cfg, "mode = \"memory\"\n").unwrap();

        // 1. Explicit --config wins over everything.
        assert_eq!(
            resolve_hook_config_path_with(
                explicit_cfg.clone(),
                Some(&nested_cwd),
                Some(&env_cfg),
                Some(&xdg_dir),
                Some(&home_dir),
            ),
            explicit_cfg
        );
        // 2. $ARTESIAN_CONFIG wins even from /tmp or when ancestor artesian.toml exists.
        assert_eq!(
            resolve_hook_config_path_with(
                PathBuf::from(DEFAULT_CONFIG),
                Some(unconfigured_cwd),
                Some(&env_cfg),
                Some(&xdg_dir),
                Some(&home_dir),
            ),
            env_cfg
        );
        assert_eq!(
            resolve_hook_config_path_with(
                PathBuf::from(DEFAULT_CONFIG),
                Some(&nested_cwd),
                Some(&env_cfg),
                Some(&xdg_dir),
                Some(&home_dir),
            ),
            env_cfg
        );
        // 3. Nearest ancestor artesian.toml from payload cwd wins over XDG/home.
        assert_eq!(
            resolve_hook_config_path_with(
                PathBuf::from(DEFAULT_CONFIG),
                Some(&nested_cwd),
                None,
                Some(&xdg_dir),
                Some(&home_dir),
            ),
            repo_cfg
        );
        // 4. From /tmp (no ancestor artesian.toml), resolves XDG then ~/.config.
        assert_eq!(
            resolve_hook_config_path_with(
                PathBuf::from(DEFAULT_CONFIG),
                Some(unconfigured_cwd),
                None,
                Some(&xdg_dir),
                Some(&home_dir),
            ),
            xdg_cfg
        );
        assert_eq!(
            resolve_hook_config_path_with(
                PathBuf::from(DEFAULT_CONFIG),
                Some(unconfigured_cwd),
                None,
                None,
                Some(&home_dir),
            ),
            home_cfg
        );
        // 5. Only falls back to default (local .artesian/) when no config exists anywhere.
        assert_eq!(
            resolve_hook_config_path_with(
                PathBuf::from(DEFAULT_CONFIG),
                Some(unconfigured_cwd),
                None,
                None,
                Some(&tmp.join("empty-home")),
            ),
            PathBuf::from(DEFAULT_CONFIG)
        );
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn cli_memory_collection_override_parses_and_applies_in_memory() {
        std::thread::Builder::new()
            .stack_size(8 * 1024 * 1024)
            .spawn(|| {
                let store_cli = Cli::try_parse_from([
                    "artesian",
                    "memory",
                    "store",
                    "--collection",
                    "bots",
                    "--project",
                    "ops",
                    "--",
                    "hello world",
                ])
                .expect("parse store --collection");
                match store_cli.command {
                    Command::Memory {
                        command:
                            MemoryCommand::Store {
                                collection,
                                content,
                                ..
                            },
                    } => {
                        assert_eq!(collection.as_deref(), Some("bots"));
                        assert_eq!(content, "hello world");
                    }
                    _ => panic!("expected MemoryCommand::Store"),
                }

                let revise_cli = Cli::try_parse_from([
                    "artesian",
                    "memory",
                    "revise",
                    "--collection",
                    "homelab",
                    "--expected",
                    "gen-1",
                    "--request-id",
                    "req-1",
                    "--",
                    "node-1",
                    "updated body",
                ])
                .expect("parse revise --collection");
                match revise_cli.command {
                    Command::Memory {
                        command:
                            MemoryCommand::Revise {
                                target, content, ..
                            },
                    } => {
                        assert_eq!(target.collection.as_deref(), Some("homelab"));
                        assert_eq!(target.node_id, "node-1");
                        assert_eq!(content, "updated body");
                    }
                    _ => panic!("expected MemoryCommand::Revise"),
                }

                let find_cli = Cli::try_parse_from([
                    "artesian",
                    "memory",
                    "find",
                    "query",
                    "--collection",
                    "personal",
                ])
                .expect("parse find --collection");
                match find_cli.command {
                    Command::Memory {
                        command: MemoryCommand::Find { collection, .. },
                    } => assert_eq!(collection.as_deref(), Some("personal")),
                    _ => panic!("expected MemoryCommand::Find"),
                }

                let context_cli = Cli::try_parse_from([
                    "artesian",
                    "memory",
                    "context",
                    "query",
                    "--collection",
                    "personal",
                ])
                .expect("parse context --collection");
                match context_cli.command {
                    Command::Memory {
                        command: MemoryCommand::Context { collection, .. },
                    } => assert_eq!(collection.as_deref(), Some("personal")),
                    _ => panic!("expected MemoryCommand::Context"),
                }

                let mut cfg = resolve_command_memory_config(None, PathBuf::from(".artesian"), None)
                    .expect("default config");
                assert_eq!(cfg.collection, "artesian-memory");
                apply_collection_override(&mut cfg, Some("bots".to_string())).expect("override");
                assert_eq!(cfg.collection, "bots");
                assert!(apply_collection_override(&mut cfg, Some("   ".to_string())).is_err());
            })
            .expect("spawn test thread")
            .join()
            .expect("test thread panicked");
    }

    #[test]
    fn cli_memory_store_and_find_parse_record_semantics_flags() {
        // Large clap Command trees exceed the default 2MB debug test-thread stack.
        std::thread::Builder::new()
            .stack_size(8 * 1024 * 1024)
            .spawn(|| {
                let store_cli = Cli::try_parse_from([
                    "artesian",
                    "memory",
                    "store",
                    "hello world",
                    "--record-kind",
                    "record",
                    "--evidence-ref",
                    "commit:abc123",
                    "--supersedes-id",
                    "node-old",
                    "--okf-type",
                    "Decision",
                ])
                .expect("parse store flags");
                match store_cli.command {
                    Command::Memory {
                        command:
                            MemoryCommand::Store {
                                record_kind,
                                evidence_ref,
                                supersedes_id,
                                concept_type,
                                ..
                            },
                    } => {
                        assert_eq!(record_kind, Some(aquifer::RecordKind::Record));
                        assert_eq!(evidence_ref.as_deref(), Some("commit:abc123"));
                        assert_eq!(supersedes_id.as_deref(), Some("node-old"));
                        assert_eq!(concept_type.as_deref(), Some("Decision"));
                    }
                    _ => panic!("expected MemoryCommand::Store"),
                }

                let find_cli = Cli::try_parse_from([
                    "artesian",
                    "memory",
                    "find",
                    "decision",
                    "--record-kind",
                    "state",
                    "--evidence-ref",
                    "file:README.md",
                    "--supersedes-id",
                    "node-prev",
                    "--okf-type",
                    "Runbook",
                ])
                .expect("parse find flags");
                match find_cli.command {
                    Command::Memory {
                        command:
                            MemoryCommand::Find {
                                record_kind,
                                evidence_ref,
                                supersedes_id,
                                okf_type,
                                ..
                            },
                    } => {
                        assert_eq!(record_kind, Some(aquifer::RecordKind::State));
                        assert_eq!(evidence_ref.as_deref(), Some("file:README.md"));
                        assert_eq!(supersedes_id.as_deref(), Some("node-prev"));
                        assert_eq!(okf_type.as_deref(), Some("Runbook"));
                    }
                    _ => panic!("expected MemoryCommand::Find"),
                }
            })
            .expect("spawn test thread")
            .join()
            .expect("test thread panicked");
    }

    #[test]
    fn cli_v2_flags_and_four_hook_parity_and_onboard_positional_regression() {
        std::thread::Builder::new()
            .stack_size(8 * 1024 * 1024)
            .spawn(|| {
                // ART-04b: store & find accept --state-key, --infer-mode, --expires-at, --event-start.
                let store_cli = Cli::try_parse_from([
                    "artesian",
                    "memory",
                    "store",
                    "deploy region pinned",
                    "--state-key",
                    "deploy.region",
                    "--infer-mode",
                    "verbatim",
                    "--expires-at",
                    "2027-01-01T00:00:00Z",
                    "--event-start",
                    "2026-01-01T00:00:00Z",
                ])
                .expect("parse v2 store flags");
                match store_cli.command {
                    Command::Memory {
                        command:
                            MemoryCommand::Store {
                                state_key,
                                infer_mode,
                                expires_at,
                                event_start,
                                ..
                            },
                    } => {
                        assert_eq!(state_key.as_deref(), Some("deploy.region"));
                        assert_eq!(infer_mode, Some(InferModeArg::Verbatim));
                        assert_eq!(expires_at.as_deref(), Some("2027-01-01T00:00:00Z"));
                        assert_eq!(event_start.as_deref(), Some("2026-01-01T00:00:00Z"));
                        let mut md = BTreeMap::new();
                        apply_v2_store_metadata(
                            &mut md,
                            state_key.as_deref(),
                            infer_mode.map(Into::into),
                            expires_at.as_deref(),
                            event_start.as_deref(),
                        )
                        .expect("apply v2 metadata");
                        assert_eq!(
                            md.get(aquifer::STATE_KEY_METADATA_KEY).map(String::as_str),
                            Some("deploy.region")
                        );
                        let ext = aquifer::V2Ext::from_metadata(&md).unwrap().unwrap();
                        assert_eq!(ext.infer_mode, Some(aquifer::InferMode::Verbatim));
                    }
                    _ => panic!("expected MemoryCommand::Store"),
                }

                // Omitting v2 flags leaves artesian.v2.ext omitted (frozen fingerprint contract).
                let mut empty_md = BTreeMap::new();
                apply_v2_store_metadata(&mut empty_md, None, None, None, None).unwrap();
                assert!(!empty_md.contains_key(aquifer::V2_EXT_METADATA_KEY));

                let find_cli = Cli::try_parse_from([
                    "artesian",
                    "memory",
                    "find",
                    "region",
                    "--mode",
                    "drift",
                    "--state-key",
                    "deploy.region",
                    "--infer-mode",
                    "extract",
                    "--expires-at",
                    "2027-01-01T00:00:00Z",
                    "--event-start",
                    "2026-01-01T00:00:00Z",
                ])
                .expect("parse v2 find flags");
                match find_cli.command {
                    Command::Memory {
                        command:
                            MemoryCommand::Find {
                                mode,
                                state_key,
                                infer_mode,
                                expires_at,
                                event_start,
                                ..
                            },
                    } => {
                        assert_eq!(mode, SearchModeArg::Drift);
                        assert_eq!(state_key.as_deref(), Some("deploy.region"));
                        assert_eq!(infer_mode, Some(InferModeArg::Extract));
                        assert_eq!(expires_at.as_deref(), Some("2027-01-01T00:00:00Z"));
                        assert_eq!(event_start.as_deref(), Some("2026-01-01T00:00:00Z"));
                    }
                    _ => panic!("expected MemoryCommand::Find"),
                }

                // TRIG-03: 4 hook events parse cleanly for claude, codex, and antigravity.
                for harness in ["claude", "codex", "antigravity"] {
                    for event in ["session-start", "prompt-submit", "pre-compact", "stop"] {
                        Cli::try_parse_from(["artesian", "hooks", harness, event])
                            .unwrap_or_else(|e| panic!("parse {harness} {event}: {e}"));
                    }
                }

                // TRIG-03: Orca-preserving ~/.codex/hooks.json merge.
                let tmp = temp_path("codex-orca-preserve");
                let codex_path = tmp.join(".codex/hooks.json");
                fs::create_dir_all(codex_path.parent().unwrap()).unwrap();
                fs::write(
                    &codex_path,
                    serde_json::to_string_pretty(&json!({
                        "hooks": {
                            "UserPromptSubmit": [{
                                "hooks": [{"type": "command", "command": "orca hook prompt-submit"}]
                            }],
                            "Stop": [{
                                "hooks": [{"type": "command", "command": "orca hook stop"}]
                            }]
                        }
                    }))
                    .unwrap(),
                )
                .unwrap();
                assert!(install_codex_hooks_at(&codex_path, None).unwrap());
                assert!(!install_codex_hooks_at(&codex_path, None).unwrap());
                let merged: Value =
                    serde_json::from_str(&fs::read_to_string(&codex_path).unwrap()).unwrap();
                assert_eq!(
                    count_hook_command(&merged, "UserPromptSubmit", "orca hook prompt-submit"),
                    1
                );
                assert_eq!(count_hook_command(&merged, "Stop", "orca hook stop"), 1);
                assert_eq!(
                    count_hook_command(
                        &merged,
                        "UserPromptSubmit",
                        "artesian hooks codex prompt-submit --config artesian.toml --root .artesian"
                    ),
                    1
                );
                assert_eq!(
                    count_hook_command(
                        &merged,
                        "Stop",
                        "artesian hooks codex stop --config artesian.toml --root .artesian"
                    ),
                    1
                );
                let _ = fs::remove_dir_all(&tmp);

                // TRIG-03: empty suppression & <=350-token cap.
                assert!(format_bounded_prompt_recall(&[], HOOK_PROMPT_RECALL_MAX_TOKENS).is_none());
                let long_hits: Vec<SearchHit> = (0..6)
                    .map(|i| {
                        let rec = MemoryRecord::new(
                            aquifer::MemoryId::new(format!("id-{i}")),
                            format!("node-{i}"),
                            format!("decision {i}: ").repeat(40),
                            vec!["invariant".to_string()],
                            BTreeMap::new(),
                            MemoryTier::L1Atom,
                        );
                        SearchHit::keyword(rec, 1.0)
                    })
                    .collect();
                let formatted =
                    format_bounded_prompt_recall(&long_hits, HOOK_PROMPT_RECALL_MAX_TOKENS)
                        .expect("bounded recall text");
                assert!(
                    count_tokens(&formatted) <= HOOK_PROMPT_RECALL_MAX_TOKENS,
                    "recall exceeded {} tokens: {}",
                    HOOK_PROMPT_RECALL_MAX_TOKENS,
                    count_tokens(&formatted)
                );

                // ONB-01: positional regression `artesian onboard <PROJECT_OR_DIRECTORY> [DIRECTORY]`.
                let pos_cli = Cli::try_parse_from(["artesian", "onboard", "myproj", "./docs"])
                    .expect("parse positional onboard");
                match pos_cli.command {
                    Command::Onboard {
                        project_or_directory,
                        directory,
                        guided,
                        dry_run,
                        ..
                    } => {
                        assert_eq!(project_or_directory.as_deref(), Some("myproj"));
                        assert_eq!(directory.as_deref(), Some(Path::new("./docs")));
                        assert!(!guided);
                        assert!(!dry_run);
                    }
                    _ => panic!("expected Command::Onboard"),
                }
                let guided_cli = Cli::try_parse_from([
                    "artesian",
                    "onboard",
                    "--guided",
                    "--storage",
                    "edge",
                    "--harness",
                    "claude,codex",
                    "--mode",
                    "ci",
                    "--splice",
                    "AGENTS.md",
                    "--tracker",
                    "local",
                    "--autonomy",
                    "advisory",
                    "--dry-run",
                ])
                .expect("parse guided onboard flags");
                match guided_cli.command {
                    Command::Onboard {
                        guided,
                        storage,
                        harness,
                        onboard_mode,
                        splice,
                        tracker,
                        autonomy,
                        dry_run,
                        ..
                    } => {
                        assert!(guided);
                        assert_eq!(storage, Some(onboard_wizard::StorageChoice::Edge));
                        assert_eq!(harness.as_deref(), Some("claude,codex"));
                        assert_eq!(onboard_mode, Some(onboard_wizard::OnboardBranch::Ci));
                        assert_eq!(splice.as_deref(), Some("AGENTS.md"));
                        assert_eq!(tracker, Some(onboard_wizard::TrackerChoice::Local));
                        assert_eq!(autonomy, Some(onboard_splice::AutonomyProfile::Advisory));
                        assert!(dry_run);
                    }
                    _ => panic!("expected Command::Onboard"),
                }
            })
            .expect("spawn test thread")
            .join()
            .expect("test thread panicked");
    }

    #[tokio::test]
    async fn memory_evict_dispatches_via_configured_backend() {
        use std::{future::Future, pin::Pin, sync::Mutex};

        type BoxFut<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

        struct MockEvictBackend {
            records: Mutex<Vec<MemoryRecord>>,
            archived_ids: Mutex<Vec<String>>,
            forgotten_nodes: Mutex<Vec<String>>,
        }

        impl MemoryBackend for MockEvictBackend {
            fn find(
                &self,
                query: MemoryQuery,
            ) -> BoxFut<'_, aquifer::MemoryResult<Vec<SearchHit>>> {
                let records = self.records.lock().unwrap().clone();
                Box::pin(async move {
                    Ok(records
                        .into_iter()
                        .filter(|r| {
                            r.project.as_deref().unwrap_or(SHARED_PROJECT)
                                == query.effective_project()
                                && (query.include_archived || r.state == MemoryState::Active)
                        })
                        .map(|r| SearchHit::keyword(r, 1.0))
                        .collect())
                })
            }
            fn store(&self, _m: StoreMemory) -> BoxFut<'_, aquifer::MemoryResult<MemoryRecord>> {
                Box::pin(async { unimplemented!() })
            }
            fn get_node(
                &self,
                _id: &str,
            ) -> BoxFut<'_, aquifer::MemoryResult<Option<MemoryRecord>>> {
                Box::pin(async { Ok(None) })
            }
            fn projects(&self) -> BoxFut<'_, aquifer::MemoryResult<Vec<String>>> {
                Box::pin(async { Ok(vec!["alpha".to_string()]) })
            }
            fn transition_revision(
                &self,
                _node: aquifer::revision::QualifiedNode,
                ids: Vec<aquifer::MemoryId>,
                change: aquifer::revision::ProjectionChange,
            ) -> BoxFut<'_, aquifer::MemoryResult<Vec<MemoryRecord>>> {
                let mut records = self.records.lock().unwrap();
                let mut archived = self.archived_ids.lock().unwrap();
                let mut out = Vec::new();
                for id in ids {
                    if let Some(rec) = records.iter_mut().find(|r| r.id == id) {
                        if matches!(change, aquifer::revision::ProjectionChange::Retire) {
                            rec.state = MemoryState::Archived;
                            archived.push(rec.id.to_string());
                        }
                        out.push(rec.clone());
                    }
                }
                Box::pin(async move { Ok(out) })
            }
            fn forget(
                &self,
                node_id: &str,
                _reason: &str,
            ) -> BoxFut<'_, aquifer::MemoryResult<aquifer::ForgetReport>> {
                panic!(
                    "hard eviction must use atomic forget_archived_record, never forget({node_id})"
                );
            }
            fn forget_archived_record(
                &self,
                record_id: &aquifer::MemoryId,
            ) -> BoxFut<'_, aquifer::MemoryResult<bool>> {
                let record_id = record_id.clone();
                let mut records = self.records.lock().unwrap();
                let Some(pos) = records.iter().position(|r| r.id == record_id) else {
                    return Box::pin(async { Ok(false) });
                };
                if records[pos].state != MemoryState::Archived {
                    return Box::pin(async {
                        Err(aquifer::MemoryError::InvalidFile(
                            "record is not archived".into(),
                        ))
                    });
                }
                let node_id = records[pos].node_id.clone();
                let removed = records.remove(pos);
                self.forgotten_nodes.lock().unwrap().push(node_id);
                let _ = removed;
                Box::pin(async { Ok(true) })
            }
        }

        let old_ts = chrono::Utc::now() - chrono::Duration::days(120);
        let mut stale = MemoryRecord::new(
            aquifer::MemoryId::new("id-stale"),
            "node-stale",
            "old alpha note",
            Vec::new(),
            BTreeMap::new(),
            MemoryTier::L1Atom,
        );
        stale.project = Some("alpha".to_string());
        stale.created_at = old_ts;
        let mut archived = MemoryRecord::new(
            aquifer::MemoryId::new("id-arch"),
            "node-arch",
            "already archived",
            Vec::new(),
            BTreeMap::new(),
            MemoryTier::L1Atom,
        );
        archived.project = Some("shared".to_string());
        archived.state = MemoryState::Archived;
        archived.created_at = old_ts;

        let mock = MockEvictBackend {
            records: Mutex::new(vec![stale, archived]),
            archived_ids: Mutex::new(Vec::new()),
            forgotten_nodes: Mutex::new(Vec::new()),
        };

        // Soft-archive pass dispatches via transition_revision across all discovered projects.
        let soft_policy = EvictionPolicy {
            ttl_days: Some(30.0),
            lru: false,
            min_strength: None,
            max_keep: None,
            hard: false,
            decay_config: DecayConfig::default(),
        };
        let (_report, archived_count, deleted_count, pending_log) =
            run_evict_on_backend(&mock, &soft_policy, None, false)
                .await
                .unwrap();
        assert_eq!(archived_count, 1);
        assert_eq!(deleted_count, 0);
        assert_eq!(pending_log.len(), 1);
        assert_eq!(
            *mock.archived_ids.lock().unwrap(),
            vec!["id-stale".to_string()]
        );

        // Hard-delete pass dispatches strictly via atomic forget_archived_record.
        let hard_policy = EvictionPolicy {
            ttl_days: None,
            lru: false,
            min_strength: None,
            max_keep: None,
            hard: true,
            decay_config: DecayConfig::default(),
        };
        let (_report, archived_count, deleted_count, pending_log) =
            run_evict_on_backend(&mock, &hard_policy, None, false)
                .await
                .unwrap();
        assert_eq!(archived_count, 0);
        assert_eq!(deleted_count, 2);
        assert_eq!(pending_log.len(), 2);
        let forgotten = mock.forgotten_nodes.lock().unwrap().clone();
        assert!(forgotten.contains(&"node-stale".to_string()));
        assert!(forgotten.contains(&"node-arch".to_string()));
    }

    #[tokio::test]
    async fn memory_evict_hard_delete_refuses_node_with_active_legacy_sibling() {
        use std::{future::Future, pin::Pin, sync::Mutex};

        type BoxFut<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

        struct SiblingMockBackend {
            records: Mutex<Vec<MemoryRecord>>,
            live_override_state: Option<MemoryState>,
            deleted_ids: Mutex<Vec<String>>,
        }

        impl MemoryBackend for SiblingMockBackend {
            fn find(
                &self,
                query: MemoryQuery,
            ) -> BoxFut<'_, aquifer::MemoryResult<Vec<SearchHit>>> {
                let records = self.records.lock().unwrap().clone();
                Box::pin(async move {
                    Ok(records
                        .into_iter()
                        .filter(|r| {
                            r.project.as_deref().unwrap_or(SHARED_PROJECT)
                                == query.effective_project()
                                && (query.include_archived || r.state == MemoryState::Active)
                        })
                        .map(|r| SearchHit::keyword(r, 1.0))
                        .collect())
                })
            }
            fn store(&self, _m: StoreMemory) -> BoxFut<'_, aquifer::MemoryResult<MemoryRecord>> {
                Box::pin(async { unimplemented!() })
            }
            fn get_node(
                &self,
                _id: &str,
            ) -> BoxFut<'_, aquifer::MemoryResult<Option<MemoryRecord>>> {
                Box::pin(async { Ok(None) })
            }
            fn projects(&self) -> BoxFut<'_, aquifer::MemoryResult<Vec<String>>> {
                Box::pin(async { Ok(vec!["alpha".to_string()]) })
            }
            fn forget(
                &self,
                node_id: &str,
                _reason: &str,
            ) -> BoxFut<'_, aquifer::MemoryResult<aquifer::ForgetReport>> {
                panic!("P0 #3 regression: hard eviction must NEVER call forget({node_id})");
            }
            fn forget_archived_record(
                &self,
                record_id: &aquifer::MemoryId,
            ) -> BoxFut<'_, aquifer::MemoryResult<bool>> {
                let record_id = record_id.clone();
                let mut records = self.records.lock().unwrap();
                let Some(pos) = records.iter().position(|r| r.id == record_id) else {
                    return Box::pin(async { Ok(false) });
                };
                let target_state = self.live_override_state.unwrap_or(records[pos].state);
                if target_state != MemoryState::Archived {
                    return Box::pin(async {
                        Err(aquifer::MemoryError::InvalidFile(
                            "refusing non-archived record".into(),
                        ))
                    });
                }
                let node_id = records[pos].node_id.clone();
                let has_collision = records.iter().enumerate().any(|(i, other)| {
                    i != pos
                        && (other.node_id == node_id
                            || other.id.as_str() == node_id
                            || other.metadata.get("parent_node").map(String::as_str)
                                == Some(node_id.as_str()))
                });
                if has_collision {
                    return Box::pin(async {
                        Err(aquifer::MemoryError::InvalidFile(
                            "refusing colliding sibling or storage-id record".into(),
                        ))
                    });
                }
                records.remove(pos);
                self.deleted_ids.lock().unwrap().push(record_id.to_string());
                Box::pin(async { Ok(true) })
            }
        }

        let old_ts = chrono::Utc::now() - chrono::Duration::days(120);
        let mut archived_old = MemoryRecord::new(
            aquifer::MemoryId::new("id-arch-old"),
            "node-shared",
            "old archived sibling",
            Vec::new(),
            BTreeMap::new(),
            MemoryTier::L1Atom,
        );
        archived_old.project = Some("alpha".to_string());
        archived_old.state = MemoryState::Archived;
        archived_old.created_at = old_ts;

        let mut active_sibling = MemoryRecord::new(
            aquifer::MemoryId::new("id-active-sibling"),
            "node-shared",
            "active legacy sibling that must survive",
            Vec::new(),
            BTreeMap::new(),
            MemoryTier::L1Atom,
        );
        active_sibling.project = Some("alpha".to_string());
        active_sibling.state = MemoryState::Active;
        active_sibling.created_at = old_ts;

        let mock = SiblingMockBackend {
            records: Mutex::new(vec![archived_old.clone(), active_sibling.clone()]),
            live_override_state: None,
            deleted_ids: Mutex::new(Vec::new()),
        };

        let hard_policy = EvictionPolicy {
            ttl_days: None,
            lru: false,
            min_strength: None,
            max_keep: None,
            hard: true,
            decay_config: DecayConfig::default(),
        };
        let (_report, archived_count, deleted_count, _pending_log) =
            run_evict_on_backend(&mock, &hard_policy, None, false)
                .await
                .unwrap();
        assert_eq!(archived_count, 0);
        assert_eq!(deleted_count, 0);
        assert!(mock.deleted_ids.lock().unwrap().is_empty());
        assert_eq!(mock.records.lock().unwrap().len(), 2);

        // Archived record whose node_id collides with an active record's storage ID must be refused.
        let mut colliding_active = MemoryRecord::new(
            aquifer::MemoryId::new("node-shared"),
            "node-other",
            "active record whose storage id equals archived node_id",
            Vec::new(),
            BTreeMap::new(),
            MemoryTier::L1Atom,
        );
        colliding_active.project = Some("alpha".to_string());
        colliding_active.state = MemoryState::Active;
        colliding_active.created_at = old_ts;
        let mock_collision = SiblingMockBackend {
            records: Mutex::new(vec![archived_old.clone(), colliding_active]),
            live_override_state: None,
            deleted_ids: Mutex::new(Vec::new()),
        };
        let (_report, _, deleted_collision, _) =
            run_evict_on_backend(&mock_collision, &hard_policy, None, false)
                .await
                .unwrap();
        assert_eq!(deleted_collision, 0);
        assert!(mock_collision.deleted_ids.lock().unwrap().is_empty());
        assert_eq!(mock_collision.records.lock().unwrap().len(), 2);

        // Even when scan only sees one archived record, atomic backend check flipping to Active must refuse.
        let mock_flipped = SiblingMockBackend {
            records: Mutex::new(vec![archived_old.clone()]),
            live_override_state: Some(MemoryState::Active),
            deleted_ids: Mutex::new(Vec::new()),
        };
        let (_report, _, deleted_flipped, _) =
            run_evict_on_backend(&mock_flipped, &hard_policy, None, false)
                .await
                .unwrap();
        assert_eq!(deleted_flipped, 0);
        assert!(mock_flipped.deleted_ids.lock().unwrap().is_empty());
        assert_eq!(mock_flipped.records.lock().unwrap().len(), 1);

        // Sole still-archived record is deleted cleanly by exact MemoryId.
        let mock_sole = SiblingMockBackend {
            records: Mutex::new(vec![archived_old]),
            live_override_state: None,
            deleted_ids: Mutex::new(Vec::new()),
        };
        let (_report, _, deleted_sole, _) =
            run_evict_on_backend(&mock_sole, &hard_policy, None, false)
                .await
                .unwrap();
        assert_eq!(deleted_sole, 1);
        assert_eq!(
            *mock_sole.deleted_ids.lock().unwrap(),
            vec!["id-arch-old".to_string()]
        );
        assert!(mock_sole.records.lock().unwrap().is_empty());
    }

    #[test]
    fn p1_9_cli_task_scope_resolution_binds_canonical_owner_and_fails_closed() {
        let mut cfg =
            resolve_command_memory_config(None, PathBuf::from(".artesian"), None).unwrap();
        cfg.collection = "personal".to_string();

        // Org-scoped canonical namespace resolves cleanly without redundant --user-id.
        let (col, proj, owner) =
            resolve_cli_task_scope(&cfg, Some("personal/alice/work/acme"), None).unwrap();
        assert_eq!(col, "personal");
        assert_eq!(proj, "personal/alice/work/acme/general");
        assert_eq!(owner, "alice");

        // Bare work route lacking org boundary fails closed.
        assert!(resolve_cli_task_scope(&cfg, Some("personal/alice/work"), None).is_err());

        // Conflicting explicit owner fails closed.
        assert!(
            resolve_cli_task_scope(&cfg, Some("personal/alice/work/acme"), Some("bob")).is_err()
        );

        // Conflicting collection fails closed.
        let mut wrong_col = cfg.clone();
        wrong_col.collection = "other".to_string();
        assert!(
            resolve_cli_task_scope(&wrong_col, Some("personal/alice/work/acme"), None).is_err()
        );

        // Unresolved scope fails closed (missing project or missing owner on flat project).
        assert!(resolve_cli_task_scope(&cfg, None, None).is_err());
        let had_env = std::env::var_os("ARTESIAN_USER_ID");
        if had_env.is_none() {
            assert!(resolve_cli_task_scope(&cfg, Some("flatproj"), None).is_err());
        }

        // Valid flat project + explicit owner binds cleanly.
        let (col, proj, owner) =
            resolve_cli_task_scope(&cfg, Some("flatproj"), Some("alice")).unwrap();
        assert_eq!(
            (col.as_str(), proj.as_str(), owner.as_str()),
            ("personal", "flatproj", "alice")
        );
    }

    #[tokio::test]
    async fn p1_8_cli_link_and_store_enforce_two_layer_graph_gate() {
        use std::{future::Future, pin::Pin, sync::Mutex};

        type BoxFut<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

        struct LinkGateMockBackend {
            records: Mutex<Vec<MemoryRecord>>,
            linked: Mutex<Vec<(String, String, String)>>,
        }

        impl MemoryBackend for LinkGateMockBackend {
            fn find(
                &self,
                _query: MemoryQuery,
            ) -> BoxFut<'_, aquifer::MemoryResult<Vec<SearchHit>>> {
                Box::pin(async { Ok(Vec::new()) })
            }
            fn store(&self, _m: StoreMemory) -> BoxFut<'_, aquifer::MemoryResult<MemoryRecord>> {
                Box::pin(async { unimplemented!() })
            }
            fn get_node(
                &self,
                id: &str,
            ) -> BoxFut<'_, aquifer::MemoryResult<Option<MemoryRecord>>> {
                let id = id.to_string();
                let found = self
                    .records
                    .lock()
                    .unwrap()
                    .iter()
                    .find(|r| r.node_id == id)
                    .cloned();
                Box::pin(async move { Ok(found) })
            }
            fn link(
                &self,
                from_node_id: &str,
                predicate: &str,
                to_node_id: &str,
            ) -> BoxFut<'_, aquifer::MemoryResult<MemoryRecord>> {
                self.linked.lock().unwrap().push((
                    from_node_id.to_string(),
                    predicate.to_string(),
                    to_node_id.to_string(),
                ));
                let rec = MemoryRecord::new(
                    aquifer::MemoryId::new("linked-id"),
                    from_node_id,
                    "linked",
                    Vec::new(),
                    BTreeMap::new(),
                    MemoryTier::L1Atom,
                );
                Box::pin(async move { Ok(rec) })
            }
        }

        let mem_node = MemoryRecord::new(
            aquifer::MemoryId::new("id-mem"),
            "mem:alpha",
            "memory fact",
            Vec::new(),
            BTreeMap::new(),
            MemoryTier::L1Atom,
        );
        let mut wi_meta = BTreeMap::new();
        wi_meta.insert("entity_kind".to_string(), "work_item".to_string());
        let wi_node = MemoryRecord::new(
            aquifer::MemoryId::new("id-wi"),
            "opaque-wi-node",
            "work item record",
            Vec::new(),
            wi_meta,
            MemoryTier::L1Atom,
        );
        let mock = LinkGateMockBackend {
            records: Mutex::new(vec![mem_node, wi_node]),
            linked: Mutex::new(Vec::new()),
        };

        // evidenced_by rejects work_item:, task:, node:-wrapped targets, and entity_kind=work_item records.
        for bad_target in [
            "work_item:local:T-001",
            "task:local:T-001",
            "node:work_item:local:T-001",
            "node:node:task:local:T-001",
            "opaque-wi-node",
        ] {
            let err = cli_link_memory(&mock, "mem:alpha", "evidenced_by", bad_target)
                .await
                .expect_err("must reject work_item/task target on evidenced_by");
            assert!(
                err.to_string().contains("evidenced_by"),
                "unexpected error for {bad_target}: {err}"
            );
        }

        // Layer 2 predicates are rejected on non-work_item nodes.
        for pred in [
            "blocks",
            "parent_of",
            "relates_to",
            "duplicates",
            "implemented_by",
        ] {
            let err = cli_link_memory(&mock, "mem:alpha", pred, "work_item:local:T-002")
                .await
                .expect_err("must reject Layer 2 predicate on memory node");
            assert!(
                err.to_string().contains("non-work_item"),
                "unexpected error for {pred}: {err}"
            );
        }

        // Nothing rejected reached backend.link().
        assert!(mock.linked.lock().unwrap().is_empty());

        // Valid external evidenced_by and part_of bridge succeed.
        cli_link_memory(&mock, "mem:alpha", "evidenced_by", "doc:spec-v2")
            .await
            .unwrap();
        cli_link_memory(&mock, "mem:alpha", "part_of", "work_item:local:T-001")
            .await
            .unwrap();
        assert_eq!(mock.linked.lock().unwrap().len(), 2);

        // Store-time gate rejects work_item:/task: evidence_ref even when node:-wrapped.
        let bad_store = StoreMemory {
            content: "fact".into(),
            tags: Vec::new(),
            metadata: BTreeMap::new(),
            tier: MemoryTier::L1Atom,
            node_id: Some("mem:beta".into()),
            created_at: None,
            scope: None,
            agent_id: None,
            session_id: None,
            task_id: None,
            user_id: None,
            project: None,
            source: None,
            author_id: None,
            confidence: None,
            record_kind: None,
            evidence_ref: Some("node:work_item:local:T-001".into()),
            supersedes_id: None,
            relations: Vec::new(),
        };
        assert!(validate_cli_store_two_layer(&bad_store).is_err());
    }

    #[test]
    fn tokens_v2_renders_na_for_null_ratio_and_per_harness_table() {
        let mut rollup = TelemetryV2Rollup {
            read_calls: 5,
            read_calls_with_hits: 0,
            recall_to_use_ratio: None,
            ..Default::default()
        };
        rollup.by_harness.insert(
            "claude".to_string(),
            headgate::HarnessTelemetry {
                read_calls: 3,
                read_calls_with_hits: 0,
                recall_to_use_ratio: None,
                ..Default::default()
            },
        );
        rollup.by_harness.insert(
            "codex".to_string(),
            headgate::HarnessTelemetry {
                read_calls: 2,
                read_calls_with_hits: 2,
                mark_used_calls: 1,
                recall_to_use_ratio: Some(0.5),
                hook_invocations: 4,
                ..Default::default()
            },
        );
        let caps = vec![
            HostCapabilityStatus {
                host: "claude",
                available: true,
            },
            HostCapabilityStatus {
                host: "codex",
                available: false,
            },
        ];
        let backlog = CandidateQueueBacklog {
            dir: Some("/tmp/.artesian/candidates".to_string()),
            queue_files: 2,
            pending_entries: 7,
        };
        let rendered = format_telemetry_v2_report(&rollup, &caps, &backlog);
        assert!(rendered.contains("recall_to_use_ratio: N/A"), "{rendered}");
        assert!(rendered.contains("latency_p50=N/A"), "{rendered}");
        assert!(rendered.contains("latency_p95=N/A"), "{rendered}");
        assert!(rendered.contains("claude"), "{rendered}");
        assert!(rendered.contains("N/A"), "{rendered}");
        assert!(rendered.contains("codex"), "{rendered}");
        assert!(rendered.contains("0.500"), "{rendered}");
        assert!(rendered.contains("claude=ok"), "{rendered}");
        assert!(rendered.contains("codex=missing"), "{rendered}");
        assert!(rendered.contains("7 pending entries"), "{rendered}");
    }

    #[test]
    fn fast_hook_parser_rejects_empty_config_and_root_values() {
        let with_empty_root: Vec<OsString> =
            ["artesian", "hooks", "claude", "prompt-submit", "--root", ""]
                .into_iter()
                .map(OsString::from)
                .collect();
        assert_eq!(parse_fast_hook_harness(&with_empty_root), None);

        let with_empty_config: Vec<OsString> = [
            "artesian",
            "hooks",
            "codex",
            "prompt-submit",
            "--config",
            "",
        ]
        .into_iter()
        .map(OsString::from)
        .collect();
        assert_eq!(parse_fast_hook_harness(&with_empty_config), None);

        let valid: Vec<OsString> = [
            "artesian",
            "hooks",
            "claude",
            "prompt-submit",
            "--root",
            ".artesian",
            "--config",
            "artesian.toml",
        ]
        .into_iter()
        .map(OsString::from)
        .collect();
        assert_eq!(parse_fast_hook_harness(&valid), Some("claude-code"));
    }

    #[test]
    fn merge_and_write_config_preserves_existing_sections_creates_bak_and_persists_tracker() {
        let dir = artesian_test_support::TempDir::new("onboard-merge-config");
        let cfg_path = dir.path().join("custom.toml");
        let bak_path = PathBuf::from(format!("{}.bak", cfg_path.display()));
        let original = r#"mode = "memory"
agents = []

[memory]
backend = "files"
root = ".existing-root"
collection = "existing-col"
qdrant_url = "http://stale-remote:6334"
qdrant_rest_url = "http://stale-remote:6333"
require_user_id = true

[memory.collections.shared]
root = ".shared"
access = "read-only"

[custom_section]
keep_me = "preserved"
"#;
        fs::write(&cfg_path, original).unwrap();

        let candidate = ArtesianConfig::from_toml_validated(
            r#"mode = "memory"
agents = []
[memory]
backend = "qdrant"
root = ".artesian"
collection = "new-col"
project = "demo"
"#,
        )
        .unwrap();

        // Force edge removes qdrant_url/qdrant_rest_url and persists [projects.demo.tracker].
        let merged = merge_and_write_config(
            &cfg_path,
            &candidate,
            true,
            Some(onboard_wizard::TrackerChoice::Github),
            "demo",
        )
        .unwrap();
        assert_eq!(merged.memory.backend, MemoryBackendKind::Qdrant);
        assert_eq!(merged.memory.qdrant_url.as_deref(), Some(""));
        assert_eq!(merged.memory.resolve_qdrant_url(), None);
        assert_eq!(merged.memory.qdrant_rest_url, None);
        assert!(merged.memory.require_user_id);
        assert!(merged.memory.collections.contains_key("shared"));
        assert_eq!(
            merged
                .projects
                .get("demo")
                .and_then(|p| p.tracker.as_ref())
                .map(|t| t.provider.as_str()),
            Some("gh")
        );

        let disk = fs::read_to_string(&cfg_path).unwrap();
        assert!(disk.contains("[custom_section]"), "{disk}");
        assert!(disk.contains("keep_me = \"preserved\""), "{disk}");
        assert!(disk.contains("qdrant_url = \"\""), "{disk}");
        assert!(!disk.contains("qdrant_rest_url"), "{disk}");
        assert!(disk.contains("[projects.demo.tracker]"), "{disk}");
        assert!(bak_path.exists());
        assert_eq!(fs::read_to_string(&bak_path).unwrap(), original);

        // Second write must preserve the original .bak file.
        merge_and_write_config(
            &cfg_path,
            &candidate,
            true,
            Some(onboard_wizard::TrackerChoice::Linear),
            "demo",
        )
        .unwrap();
        assert_eq!(fs::read_to_string(&bak_path).unwrap(), original);

        // cwd artesian.toml was never touched.
        assert!(!dir.path().join("artesian.toml").exists());
    }

    #[test]
    fn merge_and_write_config_preserves_inline_tables_and_rejects_non_tables() {
        let dir = artesian_test_support::TempDir::new("onboard-merge-inline");
        let cfg_path = dir.path().join("inline.toml");
        let original = r#"mode = "memory"
agents = []
memory = { backend = "files", root = ".r", collection = "c", require_user_id = true, require_tags_prefix = ["team:"], collections = { shared = { root = ".s", access = "read-only" } } }
projects = { other = { tracker = { provider = "jira", base_url = "https://jira.example.com" } }, demo = { tracker = { provider = "local" } } }
"#;
        fs::write(&cfg_path, original).unwrap();

        let candidate = ArtesianConfig::from_toml_validated(
            r#"mode = "memory"
agents = []
[memory]
backend = "qdrant"
root = ".artesian"
collection = "new-col"
project = "demo"
"#,
        )
        .unwrap();

        let merged = merge_and_write_config(
            &cfg_path,
            &candidate,
            true,
            Some(onboard_wizard::TrackerChoice::Github),
            "demo",
        )
        .unwrap();
        assert!(merged.memory.require_user_id);
        assert_eq!(merged.memory.require_tags_prefix, vec!["team:".to_string()]);
        assert!(merged.memory.collections.contains_key("shared"));
        assert_eq!(merged.memory.qdrant_url.as_deref(), Some(""));
        assert_eq!(
            merged
                .projects
                .get("other")
                .and_then(|p| p.tracker.as_ref())
                .map(|t| t.provider.as_str()),
            Some("jira")
        );
        assert_eq!(
            merged
                .projects
                .get("demo")
                .and_then(|p| p.tracker.as_ref())
                .map(|t| t.provider.as_str()),
            Some("gh")
        );

        // Non-table memory/projects must fail before writing or creating a backup.
        let bad_path = dir.path().join("bad.toml");
        let bad_raw = "mode = \"memory\"\nagents = []\nmemory = \"not-a-table\"\n";
        fs::write(&bad_path, bad_raw).unwrap();
        assert!(merge_and_write_config(&bad_path, &candidate, true, None, "demo").is_err());
        assert_eq!(fs::read_to_string(&bad_path).unwrap(), bad_raw);
        assert!(!PathBuf::from(format!("{}.bak", bad_path.display())).exists());

        // Non-table existing [projects.<project>.tracker] (e.g. scalar 42) must fail BEFORE replacement.
        let bad_tracker_path = dir.path().join("bad-tracker.toml");
        let bad_tracker_raw = "mode = \"memory\"\nagents = []\n[memory]\nbackend = \"files\"\nroot = \".r\"\n[projects.demo]\ntracker = 42\n";
        fs::write(&bad_tracker_path, bad_tracker_raw).unwrap();
        let err = merge_and_write_config(
            &bad_tracker_path,
            &candidate,
            true,
            Some(onboard_wizard::TrackerChoice::Github),
            "demo",
        )
        .unwrap_err();
        assert!(err.to_string().contains("tracker"), "{err}");
        assert_eq!(
            fs::read_to_string(&bad_tracker_path).unwrap(),
            bad_tracker_raw
        );
        assert!(!PathBuf::from(format!("{}.bak", bad_tracker_path.display())).exists());
    }

    #[cfg(unix)]
    #[test]
    fn merge_and_write_config_preserves_restrictive_unix_permissions() {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = artesian_test_support::TempDir::new("onboard-merge-perms");
        let cfg_path = dir.path().join("secret.toml");
        let bak_path = PathBuf::from(format!("{}.bak", cfg_path.display()));
        fs::write(
            &cfg_path,
            "mode = \"memory\"\nagents = []\n[memory]\nbackend = \"files\"\nroot = \".r\"\n",
        )
        .unwrap();
        fs::set_permissions(&cfg_path, fs::Permissions::from_mode(0o600)).unwrap();

        let candidate = ArtesianConfig::from_toml_validated(
            "mode = \"memory\"\nagents = []\n[memory]\nbackend = \"qdrant\"\nroot = \".artesian\"\ncollection = \"c\"\n",
        )
        .unwrap();
        merge_and_write_config(&cfg_path, &candidate, true, None, "demo").unwrap();

        let cfg_mode = fs::metadata(&cfg_path).unwrap().permissions().mode() & 0o777;
        let bak_mode = fs::metadata(&bak_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(cfg_mode, 0o600, "config permissions widened: {cfg_mode:o}");
        assert_eq!(bak_mode, 0o600, "backup permissions widened: {bak_mode:o}");
    }

    #[test]
    fn should_write_routing_snippets_respects_harness_and_splice_none() {
        assert!(!should_write_routing_snippets(&[], &[]));
        assert!(should_write_routing_snippets(&["claude".into()], &[]));
        assert!(should_write_routing_snippets(
            &[],
            &[PathBuf::from("AGENTS.md")]
        ));
    }

    #[test]
    fn registration_matches_harnesses_scopes_correctly() {
        use mcp_doctor::RegistrationKind;
        let none: Vec<String> = Vec::new();
        assert!(!registration_matches_harnesses(
            RegistrationKind::ClaudeUser,
            Some(&none)
        ));
        assert!(!registration_matches_harnesses(
            RegistrationKind::Codex,
            Some(&none)
        ));
        let codex_only = vec!["codex".to_string()];
        assert!(!registration_matches_harnesses(
            RegistrationKind::ClaudeProject,
            Some(&codex_only)
        ));
        assert!(registration_matches_harnesses(
            RegistrationKind::Codex,
            Some(&codex_only)
        ));
        assert!(!registration_matches_harnesses(
            RegistrationKind::Antigravity,
            Some(&codex_only)
        ));
        assert!(registration_matches_harnesses(
            RegistrationKind::ClaudeUser,
            None
        ));
    }

    #[test]
    fn attach_existing_config_requires_valid_file_without_mutating() {
        let dir = artesian_test_support::TempDir::new("onboard-existing-attach");
        let missing = dir.path().join("missing.toml");
        assert!(attach_existing_config(&missing, "proj", dir.path()).is_err());

        let existing = dir.path().join("artesian.toml");
        let raw =
            "mode = \"memory\"\nagents = []\n[memory]\nbackend = \"files\"\nroot = \".artesian\"\n";
        fs::write(&existing, raw).unwrap();
        assert!(attach_existing_config(&existing, "proj", dir.path()).is_ok());
        assert_eq!(fs::read_to_string(&existing).unwrap(), raw);
    }

    #[test]
    fn resolve_onboard_storage_options_edge_ignores_qdrant_url() {
        let (backend, url, rest, force_edge) = resolve_onboard_storage_options(
            onboard_wizard::StorageChoice::Edge,
            Some("http://inherited-env:6334".to_string()),
            Some("http://inherited-env:6333".to_string()),
        );
        assert_eq!(backend, BackendArg::Qdrant);
        assert_eq!(url, None);
        assert_eq!(rest, None);
        assert!(force_edge);

        let (local_backend, local_url, local_rest, local_edge) = resolve_onboard_storage_options(
            onboard_wizard::StorageChoice::Local,
            Some("http://ignored:6334".to_string()),
            None,
        );
        assert_eq!(local_backend, BackendArg::Files);
        assert_eq!(local_url, None);
        assert_eq!(local_rest, None);
        assert!(!local_edge);

        let (srv_backend, srv_url, srv_rest, srv_edge) = resolve_onboard_storage_options(
            onboard_wizard::StorageChoice::Server,
            Some("http://remote:6334".to_string()),
            Some("http://remote:6333".to_string()),
        );
        assert_eq!(srv_backend, BackendArg::Qdrant);
        assert_eq!(srv_url.as_deref(), Some("http://remote:6334"));
        assert_eq!(srv_rest.as_deref(), Some("http://remote:6333"));
        assert!(!srv_edge);
    }

    #[test]
    fn normalize_invoked_name_strips_exe_case_insensitively() {
        assert_eq!(
            normalize_invoked_name(std::ffi::OsStr::new("artesian-mcp.exe")).as_deref(),
            Some("artesian-mcp")
        );
        assert_eq!(
            normalize_invoked_name(std::ffi::OsStr::new("ARTESIAN-MCP.EXE")).as_deref(),
            Some("artesian-mcp")
        );
        assert_eq!(
            normalize_invoked_name(std::ffi::OsStr::new("artesiand.exe")).as_deref(),
            Some("artesiand")
        );
        assert_eq!(
            normalize_invoked_name(std::ffi::OsStr::new("ARTESIAND.EXE")).as_deref(),
            Some("artesiand")
        );
        assert_eq!(
            normalize_invoked_name(std::ffi::OsStr::new("/usr/local/bin/artesian-mcp")).as_deref(),
            Some("artesian-mcp")
        );
        assert_eq!(
            normalize_invoked_name(std::ffi::OsStr::new("artesian.exe")).as_deref(),
            Some("artesian")
        );
    }

    #[test]
    fn unknown_subcommand_hints_guide_guessed_commands() {
        std::thread::Builder::new()
            .stack_size(8 * 1024 * 1024)
            .spawn(|| {
                for guessed in ["import", "index", "sync"] {
                    let args = vec![OsString::from("artesian"), OsString::from(guessed)];
                    let hint = unknown_subcommand_hint(&args).expect("expected hint");
                    assert!(hint.contains("artesian backfill"), "{hint}");
                    assert!(hint.contains("artesian onboard"), "{hint}");
                    let err = Cli::try_parse_from(&args).unwrap_err();
                    assert_eq!(err.kind(), clap::error::ErrorKind::InvalidSubcommand);
                    assert_ne!(err.exit_code(), 0);
                }
                let other = vec![OsString::from("artesian"), OsString::from("frobnicate")];
                assert_eq!(unknown_subcommand_hint(&other), None);
            })
            .expect("spawn cli parser test thread")
            .join()
            .expect("cli parser test thread panicked");
    }

    #[test]
    fn codex_hooks_merge_isolates_artesian_from_third_party_and_upgrades_compact_matcher() {
        let mut root = json!({
            "hooks": {
                "SessionStart": [
                    {
                        "matcher": "startup|compact|clear",
                        "hooks": [
                            { "type": "command", "command": "orca hook session-start" },
                            { "type": "command", "command": "piaduct-guard --check" }
                        ]
                    },
                    {
                        "matcher": "compact",
                        "hooks": [
                            { "type": "command", "command": "artesian hooks codex session-start --old" }
                        ]
                    },
                    {
                        "matcher": "compact",
                        "hooks": [
                            { "type": "command", "command": "artesian hooks codex session-start --dup" }
                        ]
                    }
                ]
            }
        });

        let changed = ensure_hook_command_with_matcher(
            &mut root,
            "SessionStart",
            Some("startup|compact|clear"),
            "artesian hooks codex session-start",
            "artesian hooks codex session-start --config /etc/artesian.toml",
        )
        .expect("merge");
        assert!(changed);

        let groups = root["hooks"]["SessionStart"].as_array().expect("groups");
        assert_eq!(
            groups.len(),
            2,
            "must have 1 untouched third-party + 1 isolated Artesian group"
        );

        // Third-party group must remain completely unmodified.
        let orca_group = &groups[0];
        let orca_hooks = orca_group["hooks"].as_array().expect("orca hooks");
        assert_eq!(orca_hooks.len(), 2);
        assert_eq!(orca_hooks[0]["command"], "orca hook session-start");
        assert_eq!(orca_hooks[1]["command"], "piaduct-guard --check");

        // Artesian group must have upgraded matcher and no duplicates.
        let art_group = &groups[1];
        assert_eq!(art_group["matcher"], "startup|compact|clear");
        let art_hooks = art_group["hooks"].as_array().expect("artesian hooks");
        assert_eq!(art_hooks.len(), 1);
        assert_eq!(
            art_hooks[0]["command"],
            "artesian hooks codex session-start --config /etc/artesian.toml"
        );

        // Second run must be idempotent.
        let changed_again = ensure_hook_command_with_matcher(
            &mut root,
            "SessionStart",
            Some("startup|compact|clear"),
            "artesian hooks codex session-start",
            "artesian hooks codex session-start --config /etc/artesian.toml",
        )
        .expect("second merge");
        assert!(!changed_again);
    }
}
