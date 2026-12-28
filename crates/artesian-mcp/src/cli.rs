// SPDX-License-Identifier: Apache-2.0
//! `artesian-mcp` command-line entry point, in the library so the unified `artesian` multi-call
//! binary can dispatch to it (invoked as `artesian-mcp`) without a second copy of the runtime.

use std::{env, fs, path::PathBuf};

use anyhow::Context;
use artesian_core::{ArtesianConfig, MemoryBackendKind, MemoryConfig, Mode, PluginToolset};
use clap::{Parser, ValueEnum};

use crate::compat::ToolNames;

#[derive(Debug, Parser)]
#[command(name = "artesian-mcp", about = "Artesian MCP memory server", version)]
struct Args {
    #[arg(long)]
    config: Option<PathBuf>,
    /// Serve the plugin toolset over stdio for a host plugin.
    #[arg(long)]
    plugin_memory: bool,
    /// Select the toolset for --plugin-memory. Defaults to memory when unconfigured.
    #[arg(long, value_enum, env = "ARTESIAN_PLUGIN_TOOLSET")]
    plugin_toolset: Option<PluginToolsetArg>,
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
enum PluginToolsetArg {
    Minimal,
    Core,
    Memory,
    Full,
}

impl From<PluginToolsetArg> for PluginToolset {
    fn from(value: PluginToolsetArg) -> Self {
        match value {
            PluginToolsetArg::Minimal => Self::Minimal,
            PluginToolsetArg::Core => Self::Core,
            PluginToolsetArg::Memory => Self::Memory,
            PluginToolsetArg::Full => Self::Full,
        }
    }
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

/// Parse `artesian-mcp` arguments from the process environment and serve the configured transport.
pub async fn run() -> anyhow::Result<()> {
    run_with_args(env::args_os()).await
}

/// Parse `artesian-mcp` arguments from `raw_args` (including `argv[0]`) and serve the configured transport.
pub async fn run_with_args<I, T>(raw_args: I) -> anyhow::Result<()>
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString> + Clone,
{
    let raw_args: Vec<std::ffi::OsString> = raw_args.into_iter().map(Into::into).collect();
    #[cfg(unix)]
    if raw_args
        .iter()
        .skip(1)
        .eq([&std::ffi::OsString::from(aquifer::INFERENCE_WORKER_ARG)])
    {
        return Ok(aquifer::run_inference_worker(headgate::count_tokens)?);
    }
    aquifer::enable_shared_inference();
    let args = Args::parse_from(raw_args);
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
            let toolset = resolve_plugin_toolset(args.plugin_toolset, config.plugin_toolset)?;
            let mut server = crate::plugin_server(&config, routing, toolset).await?;
            server.tool_names = args.tool_names;
            crate::serve_stdio_with_upkeep(server).await
        }
        TransportArg::Http if args.plugin_memory => {
            let toolset = resolve_plugin_toolset(args.plugin_toolset, config.plugin_toolset)?;
            run_http_plugin_transport(config, routing, toolset, &args.bind, args.tool_names).await
        }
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
    match &result {
        Ok(()) => {
            if let Some(log) = &log {
                log.shutdown_clean();
            }
            Ok(())
        }
        Err(error) if crate::mcplog::is_pre_init_eof(error) => {
            if let Some(log) = &log {
                log.shutdown_before_init();
            }
            Ok(())
        }
        Err(error) if crate::mcplog::is_pre_init_notification(error) => {
            if let Some(log) = &log {
                log.shutdown_before_init_notification();
            }
            Ok(())
        }
        Err(error) => {
            if let Some(log) = &log {
                log.transport_error(error);
            }
            result
        }
    }
}

fn resolve_plugin_toolset(
    cli: Option<PluginToolsetArg>,
    config: Option<PluginToolset>,
) -> anyhow::Result<PluginToolset> {
    if let Some(toolset) = cli.map(PluginToolset::from).or(config) {
        return Ok(toolset);
    }
    let config_candidates = artesian_pal::PlatformDefaults::config_search_paths(None);
    let Some(toolset_path) = config_candidates
        .iter()
        .find_map(|p| p.parent().map(|d| d.join("plugin-toolset")))
        .filter(|p| p.exists())
        .or_else(|| {
            config_candidates
                .first()
                .and_then(|p| p.parent().map(|d| d.join("plugin-toolset")))
        })
    else {
        return Ok(PluginToolset::default());
    };
    let path = toolset_path;
    let expected = || {
        format!(
            "expected minimal, core, memory, or full in {}",
            path.display()
        )
    };
    let value = match fs::read_to_string(&path) {
        Ok(value) => value,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(PluginToolset::default());
        }
        Err(error) => return Err(error).with_context(expected),
    };
    match value.trim() {
        "" => Ok(PluginToolset::default()),
        value => PluginToolsetArg::from_str(value, false)
            .map(PluginToolset::from)
            .map_err(|_| anyhow::anyhow!(expected())),
    }
}

#[cfg(feature = "http")]
async fn run_http_plugin_transport(
    config: ArtesianConfig,
    routing: flume::RoutingConfig,
    toolset: PluginToolset,
    bind: &str,
    tool_names: ToolNames,
) -> anyhow::Result<()> {
    let addr: std::net::SocketAddr = bind
        .parse()
        .map_err(|error| anyhow::anyhow!("invalid --bind {bind:?}: {error}"))?;
    anyhow::ensure!(
        addr.ip().is_loopback(),
        "--plugin-memory --transport http requires a loopback bind address"
    );
    let mut server = crate::plugin_server(&config, routing, toolset).await?;
    server.tool_names = tool_names;
    crate::serve_artesian_http_server(server, addr).await
}

#[cfg(not(feature = "http"))]
async fn run_http_plugin_transport(
    _config: ArtesianConfig,
    _routing: flume::RoutingConfig,
    _toolset: PluginToolset,
    _bind: &str,
    _tool_names: ToolNames,
) -> anyhow::Result<()> {
    anyhow::bail!("--transport http requires building artesian-mcp with --features http")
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
            plugin_toolset: None,
            memory: MemoryConfig {
                backend: args.backend.into(),
                root: args.root.display().to_string(),
                collection: args.collection.clone(),
                collections: std::collections::BTreeMap::new(),
                collections_discovery: Default::default(),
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
            agents: Vec::new(),
            coordination: Default::default(),
            acc: Default::default(),
            projects: Default::default(),
            dream_on_compact: false,
            stop_memory_nudge: false,
        },
        flume::RoutingConfig::default(),
    ))
}
