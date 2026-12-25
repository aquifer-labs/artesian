// SPDX-License-Identifier: Apache-2.0

//! Explicit editorial publication from a private OKF source. The archival codec is independent.

mod state;

use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

use pulldown_cmark::{Event, Parser, Tag};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{
    codec::{MAX_DOCUMENT_BYTES, MAX_HEADER_BYTES},
    disk, links,
};
use crate::{MemoryRecord, MemoryResult, MemoryScope, MemoryState, MemoryTier};

/// Private editorial input for one exact project. No source fields are copied to the output.
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PublicationManifest {
    project: String,
    #[serde(default)]
    concepts: Vec<Approval>,
    #[serde(default)]
    withdraw: BTreeSet<String>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Approval {
    source_id: String,
    source_digest: String,
    path: String,
    title: String,
    #[serde(rename = "type")]
    kind: String,
    body: String,
    sources: Vec<Evidence>,
    #[serde(default)]
    related: BTreeSet<String>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Evidence {
    resource: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    title: Option<String>,
}

#[derive(Serialize)]
struct PublicHeader<'a> {
    #[serde(rename = "type")]
    kind: &'a str,
    title: &'a str,
    sources: &'a [Evidence],
}

/// Only public relative paths are present in a report.
#[derive(Serialize)]
pub struct PublicationReport {
    entries: Vec<PublicationEntry>,
    /// A conflicting path prevents the entire apply plan from starting.
    pub conflicts: Vec<String>,
}

#[derive(Serialize)]
struct PublicationEntry {
    path: String,
    action: &'static str,
    reason: &'static str,
}

/// Calculate the exact approval digest of a complete, active source record in one project.
/// The backend is an existing private OKF directory and this call does not mutate it.
pub fn source_digest(source: &Path, project: &str, id: &str) -> MemoryResult<String> {
    let records = read_source(source)?;
    review_digest(eligible(&records, project, id)?)
}

/// Preview or reconcile the approved projection against an existing destination directory.
/// Keep the publication state directory private and separate from both OKF directories.
/// A dry run performs no filesystem writes. A partially applied plan can resume from its journal.
pub fn publish(
    source: &Path,
    destination: &Path,
    state_dir: &Path,
    manifest: &PublicationManifest,
    dry_run: bool,
) -> MemoryResult<PublicationReport> {
    let source = state::directory(source)?;
    let destination = state::directory(destination)?;
    let state_dir = state::state_path(state_dir)?;
    if overlaps(&source, &destination)
        || overlaps(&source, &state_dir)
        || overlaps(&destination, &state_dir)
    {
        return Err(disk::invalid(
            "publication source, destination and private state must be separate directories",
        ));
    }
    let prepared = prepare(&read_source(&source)?, manifest)?;
    state::reconcile(&destination, &state_dir, &prepared, dry_run)
}

fn overlaps(left: &Path, right: &Path) -> bool {
    left.starts_with(right) || right.starts_with(left)
}

fn read_source(source: &Path) -> MemoryResult<disk::Catalog> {
    let dir = disk::open_root(source, false)?
        .ok_or_else(|| disk::invalid("publication source has no OKF directory"))?;
    let raw = disk::consistent_read(Some(&dir), || disk::scan(&dir, None, disk::Intent::Read))?;
    let mut path_by_id: BTreeMap<crate::MemoryId, std::path::PathBuf> = raw
        .iter()
        .map(|(path, record)| (record.id.clone(), path.clone()))
        .collect();
    let (reconstructed, _) = super::bundle::reconstruct_parent_chunks(raw.into_values().collect());
    let mut catalog = disk::Catalog::new();
    for record in reconstructed {
        if let Some(path) = path_by_id.remove(&record.id) {
            catalog.insert(path, record);
        }
    }
    Ok(catalog)
}

fn eligible<'a>(
    records: &'a disk::Catalog,
    project: &str,
    id: &str,
) -> MemoryResult<&'a MemoryRecord> {
    let record = records.values().find(|record| {
        record.id.as_str() == id
            || (record.metadata.get("reconstructed").map(String::as_str) == Some("true")
                && record.node_id == id)
    });
    record
        .filter(|record| {
            let reconstructed =
                record.metadata.get("reconstructed").map(String::as_str) == Some("true");
            !project.is_empty()
                && record.project.as_deref() == Some(project)
                && record.state == MemoryState::Active
                && record.tier != MemoryTier::L0Raw
                && matches!(record.scope, None | Some(MemoryScope::Shared))
                && !record.metadata.contains_key("parent_node")
                && (reconstructed
                    || record
                        .metadata
                        .get("chunk_count")
                        .and_then(|count| count.parse::<usize>().ok())
                        .is_none_or(|count| count <= 1))
        })
        .ok_or_else(|| {
            disk::invalid("selection must identify a complete, active record in the exact project")
        })
}

fn review_digest(record: &MemoryRecord) -> MemoryResult<String> {
    let mut snapshot = record.clone();
    snapshot.last_access = None;
    snapshot.access_count = 0;
    snapshot.useful_count = 0;
    Ok(digest(&serde_json::to_string(&snapshot)?))
}

fn digest(text: &str) -> String {
    format!("{:x}", Sha256::digest(text.as_bytes()))
}

struct Prepared<'a> {
    project: &'a str,
    manifest_digest: String,
    pages: BTreeMap<String, String>,
    index_links: String,
    withdraw: &'a BTreeSet<String>,
}

fn prepare<'a>(
    records: &disk::Catalog,
    manifest: &'a PublicationManifest,
) -> MemoryResult<Prepared<'a>> {
    if manifest.project.trim().is_empty() || manifest.project.trim() != manifest.project {
        return Err(disk::invalid(
            "publication manifest requires an exact project",
        ));
    }
    let mut approvals = BTreeMap::new();
    for path in &manifest.withdraw {
        public_path(path)?;
    }
    for approval in &manifest.concepts {
        public_path(&approval.path)?;
        if manifest.withdraw.contains(&approval.path)
            || approvals.insert(approval.path.as_str(), approval).is_some()
        {
            return Err(disk::invalid(format!(
                "conflicting publication selection for {}",
                approval.path
            )));
        }
        let source = eligible(records, &manifest.project, &approval.source_id)
            .map_err(|error| disk::invalid(format!("{}: {error}", approval.path)))?;
        if review_digest(source)? != approval.source_digest {
            return Err(disk::invalid(format!(
                "{}: approved source digest changed",
                approval.path
            )));
        }
    }
    let mut pages = BTreeMap::new();
    let mut index_links = String::new();
    for (&path, approval) in &approvals {
        let (page, index_link) = render(approval, &approvals, &manifest.withdraw)?;
        pages.insert(path.to_owned(), page);
        index_links.push_str(&index_link);
    }
    Ok(Prepared {
        project: &manifest.project,
        manifest_digest: digest(&serde_json::to_string(manifest)?),
        pages,
        index_links,
        withdraw: &manifest.withdraw,
    })
}

fn public_path(path: &str) -> MemoryResult<()> {
    let stem = path.strip_suffix(".md").unwrap_or_default();
    let clean = stem.split('/').all(|segment| {
        !segment.is_empty()
            && segment
                .bytes()
                .all(|byte| matches!(byte, b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_'))
    });
    if !clean {
        return Err(disk::invalid(format!("invalid publication path {path}")));
    }
    disk::validate_target(None, Path::new(path))
}

fn public_https(url: &str) -> bool {
    let Some(rest) = url.strip_prefix("https://") else {
        return false;
    };
    let host = rest.split(['/', '?', '#']).next().unwrap_or_default();
    host.contains('.')
        && host
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-'))
        && rest
            .bytes()
            .all(|byte| !byte.is_ascii_control() && !byte.is_ascii_whitespace() && byte != b'\\')
}

fn single_line(text: &str) -> bool {
    !text.trim().is_empty() && !text.chars().any(char::is_control)
}

fn render(
    approval: &Approval,
    approvals: &BTreeMap<&str, &Approval>,
    withdraw: &BTreeSet<String>,
) -> MemoryResult<(String, String)> {
    if !single_line(&approval.title)
        || !single_line(&approval.kind)
        || approval.body.trim().is_empty()
        || approval.sources.is_empty()
        || approval.sources.iter().any(|source| {
            !public_https(&source.resource)
                || source
                    .title
                    .as_deref()
                    .is_some_and(|title| !single_line(title))
        })
    {
        return Err(disk::invalid(format!(
            "{} requires a title, type, text and direct HTTPS evidence",
            approval.path
        )));
    }
    if approval.kind == "Attested Computation" {
        return Err(disk::invalid(format!(
            "{} requires computation metadata outside this publication profile",
            approval.path
        )));
    }
    for event in Parser::new(&approval.body) {
        let dest_url = match event {
            Event::Html(_) | Event::InlineHtml(_) => {
                return Err(disk::invalid(format!(
                    "{} contains raw HTML. Use Markdown links and images for publication.",
                    approval.path
                )));
            }
            Event::Start(Tag::Link { dest_url, .. } | Tag::Image { dest_url, .. }) => dest_url,
            _ => continue,
        };
        if dest_url.starts_with('#') || public_https(&dest_url) {
            continue;
        }
        let approved_link = !dest_url.starts_with('/')
            && links::local_target(Path::new(&approval.path), &dest_url)
                .and_then(|target| target.to_str().map(str::to_owned))
                .is_some_and(|target| approvals.contains_key(target.as_str()));
        if !approved_link {
            return Err(disk::invalid(format!(
                "{} contains a link outside the approved public pages",
                approval.path
            )));
        }
    }
    let header = serde_yaml::to_string(&PublicHeader {
        kind: &approval.kind,
        title: &approval.title,
        sources: &approval.sources,
    })?;
    if header.len() + 4 > MAX_HEADER_BYTES {
        return Err(disk::invalid(format!(
            "{} exceeds the OKF frontmatter limit",
            approval.path
        )));
    }
    let mut page = format!("---\n{header}---\n\n{}", approval.body);
    let mut related = String::new();
    for target in &approval.related {
        if withdraw.contains(target) {
            continue;
        }
        let other = approvals.get(target.as_str()).ok_or_else(|| {
            disk::invalid(format!(
                "{} has a related page outside the approved selection",
                approval.path
            ))
        })?;
        related.push_str(&link(
            &other.title,
            &relative_target(&approval.path, &other.path),
        ));
    }
    if !related.is_empty() {
        page.push_str("\n\n## Related\n\n");
        page.push_str(&related);
    } else if !page.ends_with('\n') {
        page.push('\n');
    }
    if page.len() > MAX_DOCUMENT_BYTES {
        return Err(disk::invalid(format!(
            "{} exceeds the OKF document limit",
            approval.path
        )));
    }
    Ok((page, link(&approval.title, &approval.path)))
}

fn relative_target(source: &str, target: &str) -> String {
    let (parent, _) = source.rsplit_once('/').unwrap_or(("", source));
    let source = parent
        .split('/')
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>();
    let target = target.split('/').collect::<Vec<_>>();
    let common = source
        .iter()
        .zip(&target)
        .take_while(|(left, right)| left == right)
        .count();
    std::iter::repeat_n("..", source.len() - common)
        .chain(target[common..].iter().copied())
        .collect::<Vec<_>>()
        .join("/")
}

fn link(title: &str, path: &str) -> String {
    let title = title
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('\\', "\\\\")
        .replace('[', "\\[")
        .replace(']', "\\]");
    format!("- [{title}]({path})\n")
}

#[cfg(test)]
mod tests;
