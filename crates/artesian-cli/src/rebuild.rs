// SPDX-License-Identifier: Apache-2.0

use std::path::Path;

use anyhow::{Result, bail};
use artesian_core::{MemoryBackendKind, MemoryConfig};

use crate::runtime::open_memory_backend;

pub(crate) async fn run(memory: &MemoryConfig, source: &Path, check_coverage: bool) -> Result<()> {
    if check_coverage {
        if memory.backend != MemoryBackendKind::Qdrant {
            bail!("--check-coverage requires a configured Qdrant collection");
        }
        return check_qdrant(memory, source).await;
    }

    if memory.backend == MemoryBackendKind::Qdrant {
        eprintln!(
            "warning: this adds headwater records, and Qdrant-only memories cannot be recovered from these files. Check coverage against the original collection or restore a Qdrant snapshot."
        );
    }
    let backend = open_memory_backend(memory)?;
    let report = aquifer::sync_headwater_directory(source, backend.as_ref()).await?;
    println!(
        "reindexed headwater from {}: files_scanned={} records_indexed={} parse_failures={}",
        source.display(),
        report.files_scanned,
        report.records_indexed,
        report.parse_failures
    );
    Ok(())
}

#[cfg(feature = "qdrant")]
async fn check_qdrant(memory: &MemoryConfig, source: &Path) -> Result<()> {
    use anyhow::Context;
    use aquifer::{QdrantVectorStore, check_headwater_coverage};

    let store = QdrantVectorStore::connect(crate::runtime::qdrant_config_from(memory)?)?;
    let coverage = check_headwater_coverage(source, &store, &memory.collection)
        .await
        .with_context(|| {
            format!(
                "could not check headwater coverage for {}",
                memory.collection
            )
        })?;
    let status = coverage.status();
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "status": status,
            "collection": memory.collection,
            "scope": "configured collection",
            "comparison": "stored record IDs, text, tags, identity fields and lifecycle state",
            "coverage": coverage,
        }))?
    );
    if status != "complete" {
        bail!("headwater coverage is {status}");
    }
    Ok(())
}

#[cfg(not(feature = "qdrant"))]
async fn check_qdrant(_memory: &MemoryConfig, _source: &Path) -> Result<()> {
    bail!("--check-coverage requires building artesian-cli with the qdrant feature")
}
