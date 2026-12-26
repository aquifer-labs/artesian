// SPDX-License-Identifier: Apache-2.0

//! Reusable OKF 0.3 bundle validation, export, import, verification, and
//! deterministic multi-chunk parent reconstruction helpers.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs, io,
    path::Path,
};

use chrono::Utc;
use pulldown_cmark::{Event, Parser, Tag};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    MemoryError, MemoryId, MemoryRecord, MemoryResult, MemoryState, chunking::ChunkConfig,
};

use super::{
    OkfBackend, codec,
    disk::{self, Catalog, invalid},
    links, plan, snapshot,
};

/// Result of validating an OKF 0.3 bundle directory.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct OkfBundleValidationReport {
    pub valid: bool,
    pub root: String,
    pub concept_count: usize,
    pub current_count: usize,
    pub deprecated_count: usize,
    pub unknown_status_count: usize,
    pub trust_tier_counts: BTreeMap<String, usize>,
    pub freshness_counts: BTreeMap<String, usize>,
    pub symlink_violations: Vec<String>,
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
}

/// Result of exporting records into an OKF 0.3 bundle directory.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct OkfBundleExportReport {
    pub written: usize,
    pub unchanged: usize,
    pub reconstructed_parents: usize,
    pub skipped_chunks: usize,
    pub conflicts: Vec<String>,
}

/// Result of reading and preparing concepts from an OKF 0.3 bundle directory for import.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct OkfBundleImportReport {
    pub imported: usize,
    pub unchanged: usize,
    pub reconstructed_parents: usize,
    pub skipped_chunks: usize,
    pub conflicts: Vec<String>,
}

/// Verification details for a single concept document in an OKF 0.3 bundle.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct OkfConceptVerification {
    pub path: String,
    pub valid: bool,
    pub concept_type: String,
    pub status: String,
    pub trust: String,
    pub freshness: Option<String>,
    pub stale_after: Option<String>,
    pub superseded_by: Option<String>,
    pub current: bool,
    pub errors: Vec<String>,
}

/// Summary statistics from reconstructing multi-chunk parent documents.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ChunkReconstructStats {
    pub reconstructed_parents: usize,
    pub skipped_chunks: usize,
    pub skipped_chunk_parents: BTreeMap<String, usize>,
}

type ChunkGroupKey = (
    Option<String>,
    Option<String>,
    Option<u8>,
    Option<String>,
    Option<String>,
    Option<String>,
    String,
);

fn scope_key(scope: Option<crate::MemoryScope>) -> Option<u8> {
    scope.map(|s| match s {
        crate::MemoryScope::Shared => 0,
        crate::MemoryScope::Agent => 1,
        crate::MemoryScope::Session => 2,
        crate::MemoryScope::Task => 3,
    })
}

fn chunk_index_of(record: &MemoryRecord) -> Option<usize> {
    record
        .metadata
        .get("chunk_index")
        .and_then(|v| v.trim().parse::<usize>().ok())
}

fn chunk_count_of(record: &MemoryRecord) -> Option<usize> {
    record
        .metadata
        .get("chunk_count")
        .and_then(|v| v.trim().parse::<usize>().ok())
}

fn is_multi_chunk_member(record: &MemoryRecord) -> bool {
    record.metadata.contains_key("parent_node")
        || (record.metadata.contains_key("chunk_index")
            && chunk_count_of(record).is_some_and(|n| n > 1))
}

fn chunk_group_key(record: &MemoryRecord) -> Option<ChunkGroupKey> {
    if !is_multi_chunk_member(record) {
        return None;
    }
    let parent = record
        .metadata
        .get("parent_node")
        .map(String::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_owned)?;
    Some((
        record.project.clone(),
        record.user_id.clone(),
        scope_key(record.scope),
        record.agent_id.clone(),
        record.session_id.clone(),
        record.task_id.clone(),
        parent,
    ))
}

fn append_with_overlap(acc: &mut String, next: &str, max_overlap: usize) {
    if acc.is_empty() {
        acc.push_str(next);
        return;
    }
    let next_chars: Vec<char> = next.chars().collect();
    let max_k = max_overlap.min(next_chars.len());
    let mut best = 0;
    for k in (1..=max_k).rev() {
        let prefix: String = next_chars[..k].iter().collect();
        if acc.ends_with(&prefix) {
            best = k;
            break;
        }
    }
    let rest: String = next_chars[best..].iter().collect();
    if best == 0 && !rest.is_empty() {
        append_disjoint_separator(acc, &rest);
    }
    acc.push_str(&rest);
}

fn append_disjoint_separator(acc: &mut String, rest: &str) {
    if acc.ends_with(char::is_whitespace) || rest.starts_with(char::is_whitespace) {
        return;
    }
    if rest.starts_with('#') {
        acc.push_str("\n\n");
        return;
    }
    let last_token = acc.split_whitespace().last().unwrap_or("");
    if last_token.contains("://") || last_token.contains('/') || last_token.contains('\\') {
        return;
    }
    let prev_joinable = acc.chars().last().is_some_and(|c| {
        c.is_alphanumeric() || matches!(c, '.' | '!' | '?' | ':' | ';' | ')' | ']')
    });
    let next_joinable = rest.chars().next().is_some_and(char::is_alphanumeric);
    if prev_joinable && next_joinable {
        acc.push(' ');
    }
}

fn assemble_parent_record(
    parent_node: &str,
    mut siblings: Vec<MemoryRecord>,
) -> Option<MemoryRecord> {
    if siblings.len() < 2 {
        return None;
    }
    let expected_count = chunk_count_of(&siblings[0])?;
    if expected_count != siblings.len() {
        return None;
    }
    if siblings
        .iter()
        .any(|r| chunk_count_of(r) != Some(expected_count))
    {
        return None;
    }
    // Every chunk must parse to a valid integer index forming contiguous 1..=N or 0..N.
    let mut indexed: Vec<(usize, MemoryRecord)> = siblings
        .drain(..)
        .map(|r| Some((chunk_index_of(&r)?, r)))
        .collect::<Option<Vec<_>>>()?;
    indexed.sort_by(|(ai, ar), (bi, br)| ai.cmp(bi).then_with(|| ar.id.cmp(&br.id)));
    let one_based = indexed
        .iter()
        .enumerate()
        .all(|(pos, (idx, _))| *idx == pos + 1);
    let zero_based = indexed
        .iter()
        .enumerate()
        .all(|(pos, (idx, _))| *idx == pos);
    if !one_based && !zero_based {
        return None;
    }

    let max_overlap = ChunkConfig::default().overlap_chars;
    let mut content = String::new();
    let mut tags = Vec::new();
    let mut seen_tags = BTreeSet::new();
    let mut relations = Vec::new();
    let mut seen_relations = BTreeSet::new();
    let mut ordered = Vec::with_capacity(indexed.len());
    for (_, sibling) in indexed {
        append_with_overlap(&mut content, &sibling.content, max_overlap);
        for tag in &sibling.tags {
            if seen_tags.insert(tag.clone()) {
                tags.push(tag.clone());
            }
        }
        for rel in &sibling.relations {
            if seen_relations.insert(rel.clone()) {
                relations.push(rel.clone());
            }
        }
        ordered.push(sibling);
    }

    let first = ordered.remove(0);
    let mut metadata = first.metadata;
    metadata.remove("chunk_index");
    metadata.remove("parent_node");
    metadata.insert("chunk_count".to_owned(), expected_count.to_string());
    metadata.insert("reconstructed".to_owned(), "true".to_owned());

    Some(MemoryRecord {
        id: first.id,
        node_id: parent_node.to_owned(),
        content,
        tags,
        metadata,
        tier: first.tier,
        created_at: first.created_at,
        scope: first.scope,
        agent_id: first.agent_id,
        session_id: first.session_id,
        task_id: first.task_id,
        user_id: first.user_id,
        project: first.project,
        source: first.source,
        author_id: first.author_id,
        confidence: first.confidence,
        record_kind: first.record_kind,
        evidence_ref: first.evidence_ref,
        supersedes_id: first.supersedes_id,
        relations,
        last_access: first.last_access,
        access_count: first.access_count,
        useful_count: first.useful_count,
        state: first.state,
    })
}

/// Reconstruct complete multi-chunk parent documents from ordered sibling chunks.
/// Standalone records pass through unchanged. Incomplete or orphan chunk groups are
/// excluded and counted in `ChunkReconstructStats` so partial fragments never masquerade
/// as complete parent concepts.
pub fn reconstruct_parent_chunks(
    records: Vec<MemoryRecord>,
) -> (Vec<MemoryRecord>, ChunkReconstructStats) {
    let mut output = Vec::new();
    let mut groups: BTreeMap<ChunkGroupKey, Vec<MemoryRecord>> = BTreeMap::new();
    let mut stats = ChunkReconstructStats::default();

    for record in records {
        if let Some(key) = chunk_group_key(&record) {
            groups.entry(key).or_default().push(record);
        } else if is_multi_chunk_member(&record) {
            let parent = record
                .metadata
                .get("parent_node")
                .cloned()
                .unwrap_or_else(|| record.node_id.clone());
            stats.skipped_chunks += 1;
            *stats.skipped_chunk_parents.entry(parent).or_default() += 1;
        } else {
            output.push(record);
        }
    }

    for (key, siblings) in groups {
        let parent_node = key.6;
        let sibling_count = siblings.len();
        if let Some(parent) = assemble_parent_record(&parent_node, siblings) {
            stats.reconstructed_parents += 1;
            output.push(parent);
        } else {
            stats.skipped_chunks += sibling_count;
            *stats.skipped_chunk_parents.entry(parent_node).or_default() += sibling_count;
        }
    }

    (output, stats)
}

/// Walk `root` without following symlinks and record every non-hidden symlink path found.
fn collect_symlinks_nonhidden(root: &Path, dir: &Path, out: &mut Vec<String>) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        if name.as_encoded_bytes().starts_with(b".") {
            continue;
        }
        let path = entry.path();
        let meta = fs::symlink_metadata(&path)?;
        let rel = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .to_string_lossy()
            .into_owned();
        if meta.file_type().is_symlink() {
            out.push(rel);
            continue;
        }
        if meta.is_dir() {
            collect_symlinks_nonhidden(root, &path, out)?;
        }
    }
    Ok(())
}

fn check_local_references(
    root: &Path,
    rel_path: &Path,
    record: &MemoryRecord,
    symlink_violations: &mut Vec<String>,
    errors: &mut Vec<String>,
) {
    let Ok(fields) = codec::path_fields(record) else {
        errors.push(format!("{}: invalid OKF path fields", rel_path.display()));
        return;
    };
    let mut references: Vec<String> = fields.into_iter().map(|(_, target)| target).collect();
    if record.content.contains('[') {
        for event in Parser::new(&record.content) {
            if let Event::Start(Tag::Link { dest_url, .. } | Tag::Image { dest_url, .. }) = event {
                references.push(dest_url.to_string());
            }
        }
    }
    for reference in references {
        if is_external_uri(&reference) || reference.starts_with('#') || reference.is_empty() {
            continue;
        }
        match links::local_target_contained(root, rel_path, &reference) {
            Ok(Some(_)) => {}
            Ok(None) => {
                errors.push(format!(
                    "{}: local reference escapes bundle root: {reference}",
                    rel_path.display()
                ));
            }
            Err(err) => {
                symlink_violations.push(format!("{}: {reference}: {err}", rel_path.display()));
            }
        }
    }
}

fn is_external_uri(reference: &str) -> bool {
    let Some(first) = reference.split(['/', '?', '#']).next() else {
        return false;
    };
    if let Some((scheme, _)) = first.split_once(':') {
        !scheme.is_empty()
            && scheme.bytes().enumerate().all(|(i, b)| {
                if i == 0 {
                    b.is_ascii_alphabetic()
                } else {
                    b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.')
                }
            })
    } else {
        false
    }
}

/// Validate an OKF 0.3 bundle directory strictly without mutating it.
/// Enforces RFC 3986 path containment, rejects symlinks inside the bundle, validates
/// root/nested reserved headers, and summarizes trust tiers, freshness, and statuses.
pub fn okf_validate_bundle(root: &Path) -> MemoryResult<OkfBundleValidationReport> {
    let mut report = OkfBundleValidationReport {
        valid: false,
        root: root.display().to_string(),
        concept_count: 0,
        current_count: 0,
        deprecated_count: 0,
        unknown_status_count: 0,
        trust_tier_counts: BTreeMap::new(),
        freshness_counts: BTreeMap::new(),
        symlink_violations: Vec::new(),
        errors: Vec::new(),
        warnings: Vec::new(),
    };

    let meta = match fs::symlink_metadata(root) {
        Ok(meta) => meta,
        Err(err) => {
            report
                .errors
                .push(format!("cannot inspect bundle root: {err}"));
            return Ok(report);
        }
    };
    if meta.file_type().is_symlink() {
        report
            .symlink_violations
            .push("bundle root must not be a symlink".to_owned());
        return Ok(report);
    }
    if !meta.is_dir() {
        report
            .errors
            .push("OKF bundle root must be a directory".to_owned());
        return Ok(report);
    }

    if let Err(err) = collect_symlinks_nonhidden(root, root, &mut report.symlink_violations) {
        report.errors.push(format!("symlink scan failed: {err}"));
    }

    let dir = match disk::open_root(root, false) {
        Ok(Some(dir)) => dir,
        Ok(None) => {
            report.errors.push("OKF bundle root disappeared".to_owned());
            return Ok(report);
        }
        Err(err) => {
            report.errors.push(err.to_string());
            return Ok(report);
        }
    };

    if let Err(err) = disk::read_index(Some(&dir)) {
        report.errors.push(err.to_string());
    }

    let catalog: Catalog = match snapshot(Some(&dir), disk::Intent::Write) {
        Ok(catalog) => catalog,
        Err(err) => {
            report.errors.push(err.to_string());
            return Ok(report);
        }
    };

    let now = Utc::now();
    report.concept_count = catalog.len();
    for (rel_path, record) in &catalog {
        check_local_references(
            root,
            rel_path,
            record,
            &mut report.symlink_violations,
            &mut report.errors,
        );
        if let Some(ctx) = codec::okf_context_at(record, now, true) {
            match ctx.status.as_str() {
                "stable" => report.current_count += 1,
                "deprecated" => report.deprecated_count += 1,
                "draft" => {}
                _ => {
                    report.unknown_status_count += 1;
                    report.warnings.push(format!(
                        "{}: unrecognized status '{}' excluded from current knowledge",
                        rel_path.display(),
                        ctx.status
                    ));
                }
            }
            *report.trust_tier_counts.entry(ctx.trust).or_default() += 1;
            if let Some(freshness) = ctx.freshness {
                if freshness == "malformed" {
                    report.warnings.push(format!(
                        "{}: malformed stale_after deadline is never treated as fresh",
                        rel_path.display()
                    ));
                }
                *report.freshness_counts.entry(freshness).or_default() += 1;
            }
        }
    }

    report.valid = report.errors.is_empty() && report.symlink_violations.is_empty();
    Ok(report)
}

/// Export records into an OKF 0.3 bundle directory, reconstructing complete multi-chunk
/// parent documents from ordered chunks before writing.
pub fn okf_export_bundle(
    root: &Path,
    records: &[MemoryRecord],
    dry_run: bool,
) -> MemoryResult<OkfBundleExportReport> {
    let (prepared, stats) = reconstruct_parent_chunks(records.to_vec());
    let backend = OkfBackend::new(root);
    let write_report = if dry_run {
        let dir = disk::open_root(backend.root(), false)?;
        disk::consistent_read(dir.as_ref(), || {
            plan(
                dir.as_ref(),
                snapshot(dir.as_ref(), disk::Intent::Write)?,
                &prepared,
                &disk::Revisions::new(),
                true,
            )
        })?
    } else {
        let dir = disk::open_root(backend.root(), true)?
            .ok_or_else(|| invalid("missing OKF bundle root"))?;
        let _lock = disk::lock(&dir).map_err(|e| invalid(format!("could not lock bundle: {e}")))?;
        plan(
            Some(&dir),
            snapshot(Some(&dir), disk::Intent::Write)?,
            &prepared,
            &disk::Revisions::new(),
            false,
        )?
    };

    Ok(OkfBundleExportReport {
        written: write_report.written,
        unchanged: write_report.unchanged,
        reconstructed_parents: stats.reconstructed_parents,
        skipped_chunks: stats.skipped_chunks,
        conflicts: write_report.conflicts,
    })
}

fn scope_imported_record(mut record: MemoryRecord, project: Option<&str>) -> Option<MemoryRecord> {
    let Some(project) = project else {
        return Some(record);
    };
    let scope = crate::ResolvedScope::for_project(project).ok()?;
    let target_project = scope
        .as_ref()
        .map_or(project, |scope| scope.namespace_path.as_str());
    if let Some(assigned) = &record.project {
        return (assigned == target_project
            && scope
                .as_ref()
                .is_none_or(|scope| record.user_id.as_deref() == Some(&scope.owner)))
        .then_some(record);
    }
    if !codec::is_manual_concept_any(&record) {
        return None;
    }
    if let Some(scope) = scope {
        record.id = MemoryId::new(scope.point_digest(record.id.as_str()).ok()?);
        record.project = Some(scope.namespace_path);
        record.user_id = Some(scope.owner);
        record
            .metadata
            .insert("entity_kind".into(), "okf_concept".into());
        return Some(record);
    }
    let mut hash = Sha256::new();
    hash.update(b"artesian:okf:project:v1\0");
    hash.update((target_project.len() as u64).to_be_bytes());
    hash.update(target_project.as_bytes());
    hash.update(record.id.as_str().as_bytes());
    record.id = MemoryId::new(format!("{:x}", hash.finalize()));
    record.project = Some(target_project.to_owned());
    Some(record)
}

/// Read and validate concepts from an OKF 0.3 bundle directory, reconstructing complete
/// multi-chunk parent documents from ordered chunks before returning records to import.
pub fn okf_import_bundle(
    root: &Path,
    project: Option<&str>,
) -> MemoryResult<(Vec<MemoryRecord>, OkfBundleImportReport)> {
    if project.is_some_and(|p| p.trim().is_empty()) {
        return Err(invalid("project name must be nonempty when specified"));
    }
    let dir = disk::open_root(root, false)?.ok_or_else(|| {
        MemoryError::InvalidFile(format!("OKF bundle does not exist: {}", root.display()))
    })?;
    let raw: Vec<MemoryRecord> = disk::consistent_read(Some(&dir), || {
        Ok(snapshot(Some(&dir), disk::Intent::Read)?
            .into_values()
            .collect())
    })?;
    let (reconstructed, stats) = reconstruct_parent_chunks(raw);
    let mut records = Vec::new();
    let mut ids = BTreeSet::new();
    let mut conflicts = Vec::new();
    for record in reconstructed {
        let Some(scoped) = scope_imported_record(record, project) else {
            continue;
        };
        if !ids.insert(scoped.id.clone()) {
            conflicts.push(scoped.id.to_string());
            continue;
        }
        records.push(scoped);
    }
    let report = OkfBundleImportReport {
        imported: records.len(),
        unchanged: 0,
        reconstructed_parents: stats.reconstructed_parents,
        skipped_chunks: stats.skipped_chunks,
        conflicts,
    };
    Ok((records, report))
}

/// Verify a single concept document inside an OKF 0.3 bundle.
/// Rejects escaping paths and symlinks, preserves original-case `okf_type`, and reports
/// trust tier, freshness (`malformed` is never fresh), status, and `superseded_by`.
pub fn okf_verify_concept(
    bundle_root: &Path,
    relative_path: &Path,
) -> MemoryResult<OkfConceptVerification> {
    if !codec::concept_path(relative_path)? {
        return Err(invalid(format!(
            "reserved, hidden, or non-concept OKF path: {}",
            relative_path.display()
        )));
    }
    let dir = disk::open_root(bundle_root, false)?.ok_or_else(|| {
        invalid(format!(
            "OKF bundle does not exist: {}",
            bundle_root.display()
        ))
    })?;
    disk::validate_target(Some(&dir), relative_path)?;

    let canonical_root = fs::canonicalize(bundle_root)?;
    let full = bundle_root.join(relative_path);
    let canonical_full = fs::canonicalize(&full)?;
    if !canonical_full.starts_with(&canonical_root) {
        return Err(invalid(format!(
            "OKF concept path escapes bundle root: {}",
            relative_path.display()
        )));
    }

    let text =
        disk::original(&dir, relative_path, codec::MAX_DOCUMENT_BYTES)?.ok_or_else(|| {
            invalid(format!(
                "OKF concept not found: {}",
                relative_path.display()
            ))
        })?;
    let record = codec::parse_record(relative_path, &text)?.ok_or_else(|| {
        invalid(format!(
            "{} is not a typed OKF concept",
            relative_path.display()
        ))
    })?;
    let ctx = codec::okf_context_at(&record, Utc::now(), true).ok_or_else(|| {
        invalid(format!(
            "missing OKF context for {}",
            relative_path.display()
        ))
    })?;

    let mut symlink_violations = Vec::new();
    let mut errors = Vec::new();
    check_local_references(
        bundle_root,
        relative_path,
        &record,
        &mut symlink_violations,
        &mut errors,
    );
    errors.extend(symlink_violations);

    let current = ctx.status == "stable" && record.state == MemoryState::Active;
    let valid = errors.is_empty();
    Ok(OkfConceptVerification {
        path: relative_path.to_string_lossy().into_owned(),
        valid,
        concept_type: ctx.concept_type,
        status: ctx.status,
        trust: ctx.trust,
        freshness: ctx.freshness,
        stale_after: ctx.stale_after,
        superseded_by: ctx.superseded_by,
        current,
        errors,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MemoryTier;
    use artesian_test_support::TempDir;

    fn chunk(parent: &str, idx: usize, count: usize, text: &str) -> MemoryRecord {
        let mut r = MemoryRecord::new(
            MemoryId::new(format!("{parent}-c{idx}")),
            format!("{parent}-c{idx}"),
            text,
            vec!["doc".into(), format!("t{idx}")],
            BTreeMap::from([
                ("parent_node".into(), parent.into()),
                ("chunk_index".into(), idx.to_string()),
                ("chunk_count".into(), count.to_string()),
                ("okf_type".into(), "Attested Computation".into()),
            ]),
            MemoryTier::L3Project,
        );
        r.project = Some("team".into());
        r
    }

    #[test]
    fn multi_chunk_reconstruction_roundtrips_through_export_and_import_without_loss() {
        let tmp = TempDir::new("okf-multichunk");
        let c2 = chunk(
            "node:guide",
            2,
            3,
            "overlap-one. Middle section body. overlap-two.",
        );
        let c1 = chunk("node:guide", 1, 3, "Intro section. overlap-one.");
        let c3 = chunk("node:guide", 3, 3, "overlap-two. Closing section.");
        let standalone = MemoryRecord::new(
            MemoryId::new("solo"),
            "node:solo",
            "Standalone note.",
            vec!["solo".into()],
            BTreeMap::new(),
            MemoryTier::L1Atom,
        );
        let mut solo = standalone;
        solo.project = Some("team".into());

        // Export out-of-order chunks plus a standalone record.
        let export = okf_export_bundle(tmp.path(), &[c3, solo, c1, c2], false).unwrap();
        assert_eq!(export.reconstructed_parents, 1);
        assert_eq!(export.skipped_chunks, 0);
        assert!(export.conflicts.is_empty());
        assert_eq!(export.written, 2);

        // Import back and verify single intact parent with preserved original-case type.
        let (imported, import_report) = okf_import_bundle(tmp.path(), Some("team")).unwrap();
        assert!(import_report.conflicts.is_empty());
        assert_eq!(imported.len(), 2);
        let parent = imported
            .iter()
            .find(|r| r.node_id == "node:guide")
            .expect("reconstructed parent missing");
        assert_eq!(
            parent.content,
            "Intro section. overlap-one. Middle section body. overlap-two. Closing section."
        );
        assert_eq!(
            parent.metadata.get("okf_type").map(String::as_str),
            Some("Attested Computation")
        );
        assert_eq!(
            parent.metadata.get("reconstructed").map(String::as_str),
            Some("true")
        );
        assert!(!parent.metadata.contains_key("parent_node"));
        assert!(!parent.metadata.contains_key("chunk_index"));
        assert_eq!(
            parent.metadata.get("chunk_count").map(String::as_str),
            Some("3")
        );

        // Re-exporting an incomplete chunk group skips it instead of emitting partial text.
        let incomplete_tmp = TempDir::new("okf-incomplete-chunks");
        let missing = okf_export_bundle(
            incomplete_tmp.path(),
            &[chunk("node:partial", 1, 3, "only part one")],
            false,
        )
        .unwrap();
        assert_eq!(missing.reconstructed_parents, 0);
        assert_eq!(missing.skipped_chunks, 1);
        assert_eq!(missing.written, 0);
    }

    #[test]
    fn validate_and_verify_check_types_trust_freshness_and_status() {
        let tmp = TempDir::new("okf-validate-verify");
        let doc = concat!(
            "---\n",
            "type: Attested Computation\n",
            "status: stable\n",
            "stale_after: 'not-a-date'\n",
            "generated: {by: 'team:etl', at: '2025-01-01T00:00:00Z'}\n",
            "verified:\n",
            "  - {by: 'human:alice', at: '2025-01-02T00:00:00Z', x-review-note: 'ok'}\n",
            "sources:\n",
            "  - {resource: 'https://example.org/spec', x-tier: 1}\n",
            "executor: {resource: 'https://example.org/exec', x-runner: 'local'}\n",
            "attester: {resource: 'https://example.org/att', x-mode: 'none'}\n",
            "---\n",
            "Verified metric definition.\n"
        );
        fs::write(tmp.join("metric.md"), doc).unwrap();
        fs::write(
            tmp.join("future.md"),
            "---\ntype: Policy\nstatus: experimental-v9\n---\nFuture status.\n",
        )
        .unwrap();

        let report = okf_validate_bundle(tmp.path()).unwrap();
        assert!(report.valid, "{report:?}");
        assert_eq!(report.concept_count, 2);
        assert_eq!(report.current_count, 1);
        assert_eq!(report.unknown_status_count, 1);
        assert_eq!(report.trust_tier_counts.get("human-reviewed"), Some(&1));
        assert_eq!(report.freshness_counts.get("malformed"), Some(&1));

        let verified = okf_verify_concept(tmp.path(), Path::new("metric.md")).unwrap();
        assert!(verified.valid);
        assert_eq!(verified.concept_type, "Attested Computation");
        assert_eq!(verified.trust, "human-reviewed");
        assert_eq!(verified.freshness.as_deref(), Some("malformed"));
        assert!(verified.current);

        let future = okf_verify_concept(tmp.path(), Path::new("future.md")).unwrap();
        assert_eq!(future.status, "experimental-v9");
        assert!(!future.current);

        // Escaping path rejected.
        assert!(okf_verify_concept(tmp.path(), Path::new("../outside.md")).is_err());
    }

    #[test]
    fn nested_extension_keys_and_unknown_status_exclusion_hold() {
        let tmp = TempDir::new("okf-nested-ext-status");
        let doc = concat!(
            "---\n",
            "type: Attested Computation\n",
            "status: future-draft\n",
            "stale_after: 'bad-timestamp'\n",
            "sources:\n",
            "  - {resource: 'https://example.org/a', x-src: {k: 'v'}}\n",
            "verified:\n",
            "  - {by: 'human:bob', at: '2025-05-01T00:00:00Z', x-ver: 42}\n",
            "executor: {resource: 'https://example.org/e', x-exec: true}\n",
            "attester: {resource: 'https://example.org/t', x-att: 'local'}\n",
            "---\n",
            "Original body.\n"
        );
        fs::write(tmp.join("comp.md"), doc).unwrap();
        let (records, _) = okf_import_bundle(tmp.path(), None).unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].metadata["okf_type"], "Attested Computation");
        assert_eq!(records[0].state, MemoryState::Archived);
        let ctx = crate::okf_context(&records[0], true).unwrap();
        assert_eq!(ctx.status, "future-draft");
        assert_eq!(ctx.freshness.as_deref(), Some("malformed"));

        // Re-render and verify all nested x-* survive untouched.
        let rendered = codec::render_record(Path::new("comp.md"), &records[0]).unwrap();
        assert!(rendered.contains("x-src"));
        assert!(rendered.contains("x-ver"));
        assert!(rendered.contains("x-exec"));
        assert!(rendered.contains("x-att"));
        assert!(rendered.contains("Attested Computation"));
    }

    #[cfg(unix)]
    #[test]
    fn validate_and_verify_reject_escaping_symlinks() {
        use std::os::unix::fs::symlink;
        let bundle = TempDir::new("okf-symlink-bundle");
        let outside = TempDir::new("okf-symlink-outside");
        fs::write(outside.join("secret.md"), "---\ntype: Secret\n---\nleak").unwrap();
        symlink(outside.join("secret.md"), bundle.join("escape.md")).unwrap();
        fs::write(
            bundle.join("ref.md"),
            "---\ntype: Note\n---\nSee [escape](escape.md).\n",
        )
        .unwrap();

        let report = okf_validate_bundle(bundle.path()).unwrap();
        assert!(!report.valid);
        assert!(!report.symlink_violations.is_empty());
        assert!(okf_verify_concept(bundle.path(), Path::new("escape.md")).is_err());
        let ref_check = okf_verify_concept(bundle.path(), Path::new("ref.md")).unwrap();
        assert!(!ref_check.valid);
        assert!(!ref_check.errors.is_empty());
    }
}
