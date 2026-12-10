// SPDX-License-Identifier: Apache-2.0
//! `artesian-mcp` command-line entry point, in the library so the unified `artesian` multi-call
//! binary can dispatch to it (invoked as `artesian-mcp`) without a second copy of the runtime.

use std::{env, fs, path::PathBuf};

use artesian_core::{ArtesianConfig, MemoryBackendKind, MemoryConfig, Mode};
use clap::{Parser, ValueEnum};

use crate::compat::ToolNames;

#[derive(Debug, Parser)]
#[command(name = "artesian-mcp", about = "Artesian MCP memory server", version)]
struct Args {
    #[arg(long)]
    config: Option<PathBuf>,
    /// Serve only memory.find and memory.store over stdio for a host plugin.
    #[arg(long)]
    plugin_memory: bool,
    /// Style of tool names advertised by tools/list. Auto uses underscores for Antigravity.
    #[arg(
        long,
        value_enum,
        env = "ARTESIAN_MCP_TOOL_NAMES",
        default_value = "auto"
    )]
    tool_names: ToolNames,
    /// Permit stored skill execution in full local stdio mode. Off by default.
    #[arg(long, conflicts_with = "plugin_memory")]
    allow_skill_execution: bool,
    #[arg(long, env = "ARTESIAN_MEMORY_ROOT", default_value = ".artesian")]
    root: PathBuf,
    #[arg(long, value_enum, default_value_t = BackendArg::Files)]
    backend: BackendArg,
    #[arg(long, default_value = "artesian-memory")]
    collection: String,
    #[arg(long)]
    project: Option<String>,
    #[arg(long, env = "QDRANT_URL")]
    qdrant_url: Option<String>,
    #[arg(long, env = "QDRANT_REST_URL")]
    qdrant_rest_url: Option<String>,
    #[arg(long, default_value = "QDRANT_API_KEY")]
    qdrant_api_key_env: String,
    #[arg(long)]
    qdrant_api_key_file: Option<String>,
    /// Transport: `stdio` (default, for one local client) or `http` (streamable HTTP, for shared /
    /// networked memory; requires a build with `--features http`).
    #[arg(long, value_enum, default_value_t = TransportArg::Stdio)]
    transport: TransportArg,
    /// Address to bind when `--transport http`. Bind to a trusted interface only.
    #[arg(long, default_value = "127.0.0.1:8080")]
    bind: String,
    /// Append plain-text startup/shutdown/error lines here (disconnect evidence — see
    /// docs/mcp-troubleshooting.md). This flag wins over `ARTESIAN_MCP_LOG`; when neither is set,
    /// defaults to `~/.artesian/logs/mcp.log` if `~/.artesian` already exists. Best-effort: a
    /// failure to open the log never stops the server from starting.
    #[arg(long, env = "ARTESIAN_MCP_LOG")]
    log_file: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum TransportArg {
    Stdio,
    Http,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum BackendArg {
    Files,
    Okf,
    SqliteVec,
    Qdrant,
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

/// Parse `artesian-mcp` arguments and serve the configured transport.
pub async fn run() -> anyhow::Result<()> {
    #[cfg(unix)]
    if std::env::args_os()
        .skip(1)
        .eq([std::ffi::OsString::from(aquifer::INFERENCE_WORKER_ARG)])
    {
        return Ok(aquifer::run_inference_worker(headgate::count_tokens)?);
    }
    aquifer::enable_shared_inference();
    let args = Args::parse();
    anyhow::ensure!(
        !args.allow_skill_execution || matches!(args.transport, TransportArg::Stdio),
        "--allow-skill-execution requires stdio"
    );
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_writer(std::io::stderr)
        .init();

    let log = crate::mcplog::McpLog::init(args.log_file.clone());
    if let Some(log) = &log {
        log.startup(
            env!("CARGO_PKG_VERSION"),
            std::process::id(),
            args.config.as_deref(),
        );
    }

    let (config, routing) = load_runtime_config(&args)?;
    let result = match args.transport {
        TransportArg::Stdio if args.plugin_memory => {
            let mut server = crate::plugin_memory_server(&config.memory)?;
            server.tool_names = args.tool_names;
            crate::stdio::serve_stdio(server).await
        }
        TransportArg::Http if args.plugin_memory => anyhow::bail!("--plugin-memory requires stdio"),
        TransportArg::Stdio => {
            crate::serve_artesian_stdio(
                config,
                routing,
                args.allow_skill_execution,
                args.tool_names,
            )
            .await
        }
        TransportArg::Http => {
            run_http_transport(config, routing, &args.bind, args.tool_names).await
        }
    };
    if let Some(log) = &log {
        match &result {
            Ok(()) => log.shutdown_clean(),
            Err(error) => log.transport_error(error),
        }
    }
    result
}

#[cfg(feature = "http")]
async fn run_http_transport(
    config: ArtesianConfig,
    routing: flume::RoutingConfig,
    bind: &str,
    tool_names: ToolNames,
) -> anyhow::Result<()> {
    let addr: std::net::SocketAddr = bind
        .parse()
        .map_err(|error| anyhow::anyhow!("invalid --bind {bind:?}: {error}"))?;
    crate::serve_artesian_http(config, routing, addr, tool_names).await
}

#[cfg(not(feature = "http"))]
async fn run_http_transport(
    _config: ArtesianConfig,
    _routing: flume::RoutingConfig,
    _bind: &str,
    _tool_names: ToolNames,
) -> anyhow::Result<()> {
    anyhow::bail!("--transport http requires building artesian-mcp with --features http")
}

fn load_runtime_config(args: &Args) -> anyhow::Result<(ArtesianConfig, flume::RoutingConfig)> {
    if let Some(path) = &args.config {
        let text = fs::read_to_string(path)?;
        let routing = crate::routing_config_from_toml(&text)?;
        return Ok((ArtesianConfig::from_toml(&text)?, routing));
    }

    Ok((
        ArtesianConfig {
            mode: Mode::Memory,
            memory: MemoryConfig {
                backend: args.backend.into(),
                root: args.root.display().to_string(),
                collection: args.collection.clone(),
                project: args.project.clone(),
                qdrant_url: args
                    .qdrant_url
                    .clone()
                    .or_else(|| env::var("QDRANT_URL").ok()),
                qdrant_rest_url: args
                    .qdrant_rest_url
                    .clone()
                    .or_else(|| env::var("QDRANT_REST_URL").ok()),
                qdrant_fallback_url: env::var("QDRANT_FALLBACK_URL").ok(),
                qdrant_fallback_rest_url: env::var("QDRANT_FALLBACK_REST_URL").ok(),
                qdrant_api_key_env: Some(args.qdrant_api_key_env.clone()),
                qdrant_api_key_file: args.qdrant_api_key_file.clone(),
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
            },
            agents: Vec::new(),
            coordination: Default::default(),
            acc: Default::default(),
            dream_on_compact: false,
        },
        flume::RoutingConfig::default(),
    ))
}
