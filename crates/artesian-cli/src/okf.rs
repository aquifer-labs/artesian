// SPDX-License-Identifier: Apache-2.0

use std::path::PathBuf;

use clap::Args;

#[derive(Debug, Args)]
pub(super) struct PublishArgs {
    /// Existing team OKF directory to update.
    destination: PathBuf,
    /// Existing private native or archival OKF source.
    #[arg(long)]
    source: PathBuf,
    /// Private TOML file containing the explicit approvals.
    #[arg(long)]
    manifest: PathBuf,
    /// Publication state directory outside both bundles.
    #[arg(long)]
    state_dir: PathBuf,
    /// Report selected paths, file changes and conflicts without writing.
    #[arg(long)]
    dry_run: bool,
}

pub(super) fn publish(args: PublishArgs) -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    let destination = args.destination.canonicalize()?;
    let manifest = args.manifest.canonicalize()?;
    ensure!(
        !manifest.starts_with(&destination),
        "keep the approval manifest outside the publication destination"
    );
    let approved = toml::from_str(&std::fs::read_to_string(manifest)?)
        .context("invalid publication approval manifest")?;
    let report = aquifer::okf_publication::publish(
        &args.source,
        &args.destination,
        &args.state_dir,
        &approved,
        args.dry_run,
    )?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    ensure!(
        report.conflicts.is_empty(),
        "publication has {} conflicting paths",
        report.conflicts.len()
    );
    Ok(())
}

/// Exchange one Qdrant partition with an OKF directory.
#[derive(Debug, Args)]
pub(super) struct ExchangeArgs {
    /// Root of the Open Knowledge Format bundle.
    pub(super) bundle: PathBuf,
    /// Configured Qdrant endpoint and collection.
    #[arg(long, default_value = super::DEFAULT_CONFIG)]
    config: PathBuf,
    /// Exact project to transfer. Defaults to the project in the configuration.
    #[arg(long, conflicts_with = "all_projects")]
    project: Option<String>,
    /// Transfer all projects in the configured collection.
    #[arg(long)]
    all_projects: bool,
    /// Report planned writes and conflicts without changing either store.
    #[arg(long)]
    dry_run: bool,
}

#[cfg_attr(not(feature = "qdrant"), allow(dead_code))]
pub(super) enum Direction {
    Export { include_history: bool },
    Import { new_revisions: Vec<String> },
}

#[cfg(feature = "qdrant")]
pub(super) async fn exchange(args: ExchangeArgs, direction: Direction) -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use aquifer::{OkfBackend, QdrantVectorStore, normalize_project, okf_exchange};
    use artesian_core::MemoryBackendKind;

    let config = super::runtime::load_config(&args.config)?.memory;
    ensure!(
        config.backend == MemoryBackendKind::Qdrant,
        "OKF exchange requires a Qdrant configuration"
    );
    let project = if args.all_projects {
        None
    } else {
        Some(
            args.project
                .or(config.project.clone())
                .and_then(normalize_project)
                .context("select an exact --project or use --all-projects")?,
        )
    };
    let store = QdrantVectorStore::connect(super::runtime::qdrant_config_from(&config)?)?;
    let bundle = OkfBackend::new(args.bundle);
    let report = match direction {
        Direction::Export { include_history } => {
            okf_exchange::export_qdrant_okf(
                &store,
                &config.collection,
                &bundle,
                project.as_deref(),
                include_history,
                args.dry_run,
            )
            .await?
        }
        Direction::Import { new_revisions } => {
            okf_exchange::import_qdrant_okf_with_revisions(
                &store,
                &config.collection,
                &bundle,
                project.as_deref(),
                args.dry_run,
                &new_revisions,
            )
            .await?
        }
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    ensure!(
        report.conflicts.is_empty(),
        "exchange has {} conflicting records",
        report.conflicts.len()
    );
    Ok(())
}

#[cfg(not(feature = "qdrant"))]
pub(super) async fn exchange(_args: ExchangeArgs, _: Direction) -> anyhow::Result<()> {
    anyhow::bail!("OKF exchange requires an Artesian build with the qdrant feature")
}
