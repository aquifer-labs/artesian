// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{BTreeMap, BTreeSet},
    fs, io,
    path::{Path, PathBuf},
};

use cap_std::fs::Dir;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use sha2::{Digest, Sha256};

use super::{REVISION_PARENT_ID, codec, disk};
use crate::{
    MemoryError, MemoryId, MemoryRecord, MemoryResult, MemoryState, okf_exchange::Address,
};

#[cfg(test)]
mod tests;

const PROFILE: &str = "delivery.json";
const PENDING: &str = "pending.json";
const RECEIPT_LIMIT: usize = codec::MAX_HEADER_BYTES;
// JSON can use up to six escaped bytes for each document byte.
const PENDING_LIMIT: usize = 6 * codec::MAX_DOCUMENT_BYTES + RECEIPT_LIMIT;

type Checksum = [u8; 32];

/// Result of comparing one Qdrant project with its private delivery directory.
#[derive(Default, Debug, Serialize)]
pub struct DeliveryReport {
    pub pending: usize,
    pub delivered: usize,
    pub conflicting: Vec<String>,
    pub skipped: BTreeMap<&'static str, usize>,
    pub skipped_chunk_parents: BTreeMap<String, usize>,
    pub unavailable: Option<String>,
}

/// Compact scroll result. The bounded Markdown body is fetched again only for changed records.
#[derive(PartialEq, Eq)]
pub(crate) struct SourceRecord {
    pub(crate) address: Address,
    pub(crate) id: MemoryId,
    path: PathBuf,
    created_at: DateTime<Utc>,
    predecessor: Option<String>,
    content: Checksum,
    /// Accepted pre-upgrade checksums so existing delivery receipts remain valid:
    /// - exact pre-branch (`703baa2`) checksum keeping `retracted_reason` and custom `superseded_by`
    /// - transition-normalized checksum for active records that transitioned to retracted
    legacy_contents: Vec<Checksum>,
    state: MemoryState,
}

impl SourceRecord {
    fn matches_content(&self, checksum: Checksum) -> bool {
        self.content == checksum || self.legacy_contents.contains(&checksum)
    }
}

pub(crate) type ArchivedRecords = BTreeMap<MemoryId, Option<SourceRecord>>;

/// Keep archives already under management and those needed for retained ancestry.
fn retain_archived_predecessors<'a>(
    records: &mut BTreeMap<MemoryId, SourceRecord>,
    mut archived: ArchivedRecords,
    known: impl IntoIterator<Item = &'a MemoryId>,
) -> Result<usize, String> {
    let mut required: Vec<_> = records
        .values()
        .filter_map(|record| record.predecessor.as_deref().map(MemoryId::new))
        .chain(known.into_iter().cloned())
        .collect();
    let mut retained = 0;
    while let Some(id) = required.pop() {
        if records.contains_key(&id) {
            continue;
        }
        let Some(candidate) = archived.remove(&id) else {
            continue;
        };
        let record =
            candidate.ok_or_else(|| format!("{id}: duplicate archived revision predecessor"))?;
        if let Some(parent) = record.predecessor.as_deref() {
            required.push(MemoryId::new(parent));
        }
        records.insert(id, record);
        retained += 1;
    }
    Ok(retained)
}

pub(crate) fn resolve_archives<'a>(
    records: &mut BTreeMap<MemoryId, SourceRecord>,
    archived: ArchivedRecords,
    known: impl IntoIterator<Item = &'a MemoryId>,
    report: &mut DeliveryReport,
) {
    match retain_archived_predecessors(records, archived, known) {
        Ok(retained) if retained > 0 => {
            if let Some(count) = report.skipped.get_mut("lifecycle") {
                *count -= retained;
                if *count == 0 {
                    report.skipped.remove("lifecycle");
                }
            }
        }
        Ok(_) => (),
        Err(conflict) => report.conflicting.push(conflict),
    }
    report.pending = records.len();
}

impl SourceRecord {
    pub(crate) fn new(address: Address, record: &MemoryRecord) -> MemoryResult<Self> {
        let content = content_revision(record)?;
        let mut legacy_contents = Vec::new();
        for legacy in [
            legacy_content_revision_v0(record)?,
            legacy_content_revision_transition(record)?,
        ] {
            if legacy != content && !legacy_contents.contains(&legacy) {
                legacy_contents.push(legacy);
            }
        }
        Ok(Self {
            address,
            id: record.id.clone(),
            path: codec::record_path(record)?,
            created_at: record.created_at,
            predecessor: record.metadata.get(REVISION_PARENT_ID).cloned(),
            content,
            legacy_contents,
            state: record.state,
        })
    }
}

#[derive(Deserialize, Serialize)]
struct Profile {
    version: u8,
    source: String,
    destination: PathBuf,
}

#[derive(Deserialize, Serialize, PartialEq, Eq)]
struct Receipt {
    id: MemoryId,
    path: PathBuf,
    content: Checksum,
    file: Checksum,
    state: MemoryState,
}

impl Receipt {
    fn name(&self) -> String {
        format!("receipt-{:x}.json", Sha256::digest(self.id.as_str()))
    }
}

#[derive(Deserialize, Serialize)]
struct Pending {
    receipt: Receipt,
    before: Option<Checksum>,
    body: String,
}

impl Pending {
    fn path(&self) -> &Path {
        &self.receipt.path
    }

    fn backup(&self) -> Option<PathBuf> {
        self.before.map(|_| {
            let id = Sha256::digest(self.path().as_os_str().as_encoded_bytes());
            self.path()
                .with_file_name(format!(".artesian-delivery-{id:x}.undo"))
        })
    }
}

pub(crate) struct DeliveryTarget {
    target: Dir,
    destination: PathBuf,
    private: Option<Dir>,
    _private_lock: Option<fs::File>,
    _target_lock: Option<fs::File>,
    dry_run: bool,
}

impl DeliveryTarget {
    pub(crate) fn open(
        destination: &Path,
        state_dir: &Path,
        dry_run: bool,
    ) -> MemoryResult<Result<Self, String>> {
        let target = match disk::open_root(destination, false) {
            Ok(Some(target)) => target,
            Ok(None) => return Ok(Err("delivery destination is missing".into())),
            Err(error) => return Ok(Err(error.to_string())),
        };
        let destination = match fs::canonicalize(destination) {
            Ok(destination) => destination,
            Err(error) => return Ok(Err(error.to_string())),
        };
        let state_dir = private_path(state_dir)?;
        if destination.starts_with(&state_dir) || state_dir.starts_with(&destination) {
            return Err(disk::invalid(
                "delivery state must be outside the OKF directory",
            ));
        }
        let private = open_private(&state_dir, !dry_run)?;
        let (private_lock, target_lock) = if dry_run {
            (None, None)
        } else {
            let private_lock = private.as_ref().map(disk::lock).transpose()?;
            let target_lock = match disk::lock(&target) {
                Ok(guard) => guard,
                Err(error) => return Ok(Err(error.to_string())),
            };
            (private_lock, Some(target_lock))
        };
        Ok(Ok(Self {
            target,
            destination,
            private,
            _private_lock: private_lock,
            _target_lock: target_lock,
            dry_run,
        }))
    }

    pub(crate) async fn reconcile(
        self,
        source: &str,
        mut records: BTreeMap<MemoryId, SourceRecord>,
        archived: ArchivedRecords,
        mut report: DeliveryReport,
        mut load: impl AsyncFnMut(&SourceRecord) -> MemoryResult<MemoryRecord>,
    ) -> MemoryResult<DeliveryReport> {
        report.pending = records.len();
        if !report.conflicting.is_empty() {
            return Ok(report);
        }
        let mut receipts = BTreeMap::new();
        let mut pending = None;
        let mut work = None;
        if let Some(private) = self.private.as_ref() {
            receipts = read_receipts(private)?;
            work = read_json::<Pending>(private, Path::new(PENDING), PENDING_LIMIT)?;
            if let Some(profile) = read_json::<Profile>(private, Path::new(PROFILE), RECEIPT_LIMIT)?
            {
                if profile.version != 1
                    || profile.source != source
                    || profile.destination != self.destination
                {
                    return Err(disk::invalid(
                        "delivery state belongs to another source or destination",
                    ));
                }
            } else if !receipts.is_empty() || work.is_some() {
                return Err(disk::invalid(
                    "delivery profile is missing from existing state",
                ));
            } else if !self.dry_run {
                save_json(
                    private,
                    Path::new(PROFILE),
                    &Profile {
                        version: 1,
                        source: source.to_owned(),
                        destination: self.destination.clone(),
                    },
                    RECEIPT_LIMIT,
                    None,
                )?;
            }
        }
        resolve_archives(
            &mut records,
            archived,
            receipts
                .keys()
                .chain(work.as_ref().map(|pending| &pending.receipt.id)),
            &mut report,
        );
        if !report.conflicting.is_empty() {
            return Ok(report);
        }
        if let (Some(private), Some(work)) = (self.private.as_ref(), work) {
            let recoverable = records.get(&work.receipt.id).is_some_and(|source| {
                source.matches_content(work.receipt.content) && source.path == work.receipt.path
            });
            if !recoverable {
                report.conflicting.push(format!(
                    "{}: pending source record disappeared or changed",
                    work.receipt.id
                ));
                pending = Some(work.receipt);
            } else if receipts.get(&work.receipt.id) == Some(&work.receipt) {
                if !read(&self.target, work.path()).is_ok_and(|text| {
                    text.as_deref().map(disk::revision) == Some(work.receipt.file)
                }) {
                    report.conflicting.push(format!(
                        "{}: managed file changed after delivery",
                        work.path().display()
                    ));
                    pending = Some(work.receipt);
                } else if !self.dry_run {
                    clear_pending(private)?;
                }
            } else if apply_pending(&self.target, &work, &mut report, self.dry_run)? {
                finish(private, &work.receipt)?;
                receipts.insert(work.receipt.id.clone(), work.receipt);
            } else {
                pending = Some(work.receipt);
            }
        }
        let ordered = match causal(&records) {
            Ok(ordered) => ordered,
            Err(conflict) => {
                report.conflicting.push(conflict);
                return Ok(report);
            }
        };
        let mut paths: BTreeSet<_> = receipts
            .values()
            .map(|receipt| receipt.path.clone())
            .collect();
        let mut damaged = BTreeSet::new();
        for (id, receipt) in &receipts {
            if !records.contains_key(id) {
                report
                    .conflicting
                    .push(format!("{id}: delivered source record disappeared"));
            }
            if pending.as_ref().is_some_and(|item| item.id == *id) {
                continue;
            }
            if !read(&self.target, &receipt.path)
                .is_ok_and(|text| text.as_deref().map(disk::revision) == Some(receipt.file))
            {
                damaged.insert(id);
                report
                    .conflicting
                    .push(format!("{}: managed file changed", receipt.path.display()));
            }
        }
        let mut changed = Vec::new();
        for record in ordered {
            if pending.as_ref().is_some_and(|item| item.id == record.id) {
                paths.insert(record.path.clone());
                continue;
            }
            match receipts.get(&record.id) {
                Some(receipt)
                    if !record.matches_content(receipt.content)
                        || record.path != receipt.path
                        || (receipt.state == MemoryState::Retracted
                            && record.state != receipt.state) =>
                {
                    report.conflicting.push(format!(
                        "{}: source changed without an additive revision",
                        record.id
                    ));
                }
                Some(receipt) if receipt.state == record.state => {
                    report.delivered += usize::from(!damaged.contains(&record.id));
                }
                Some(receipt) => changed.push((record, Some(receipt.file))),
                None => {
                    if !paths.insert(record.path.clone())
                        || !read(&self.target, &record.path).is_ok_and(|text| text.is_none())
                    {
                        report
                            .conflicting
                            .push(format!("{}: path is occupied", record.path.display()));
                    }
                    changed.push((record, None));
                }
            }
        }
        report.pending = records.len() - report.delivered;
        if changed.is_empty() || !report.conflicting.is_empty() {
            return Ok(report);
        }
        if pending.is_none() {
            disk::visit_records(&self.target, disk::Intent::Read, |path, record, _| {
                if records
                    .get(&record.id)
                    .is_some_and(|item| item.path != path)
                {
                    report.conflicting.push(format!(
                        "{}: record is present at {}",
                        record.id,
                        path.display()
                    ));
                }
                paths.insert(path);
                Ok(())
            })?;
        }
        report.conflicting.extend(disk::namespace_conflicts(
            Some(&self.target),
            paths.iter().map(PathBuf::as_path),
        )?);
        if self.dry_run || !report.conflicting.is_empty() {
            return Ok(report);
        }
        let private = self
            .private
            .as_ref()
            .ok_or_else(|| disk::invalid("delivery state is missing"))?;
        for (summary, before) in changed {
            let record = load(summary).await?;
            if SourceRecord::new(summary.address.clone(), &record)? != *summary {
                report
                    .conflicting
                    .push(format!("{}: source changed during this poll", summary.id));
                break;
            }
            let mut deliverable = normalized(&record);
            crate::v2_ext::strip_annotations_from_metadata(&mut deliverable.metadata);
            let body = codec::render_record_for_export(&summary.path, &deliverable)?;
            if body.len() > codec::MAX_DOCUMENT_BYTES {
                return Err(disk::invalid(
                    "delivery document exceeds the OKF size limit",
                ));
            }
            let work = Pending {
                receipt: Receipt {
                    id: summary.id.clone(),
                    path: summary.path.clone(),
                    content: summary.content,
                    file: disk::revision(&body),
                    state: summary.state,
                },
                before,
                body,
            };
            save_json(private, Path::new(PENDING), &work, PENDING_LIMIT, None)?;
            if !apply_pending(&self.target, &work, &mut report, false)? {
                break;
            }
            finish(private, &work.receipt)?;
            report.delivered += 1;
            report.pending -= 1;
        }
        Ok(report)
    }
}

fn causal(records: &BTreeMap<MemoryId, SourceRecord>) -> Result<Vec<&SourceRecord>, String> {
    let by_id: BTreeMap<_, _> = records
        .values()
        .map(|record| (record.id.as_str(), record))
        .collect();
    let mut children = BTreeMap::<&str, Vec<&SourceRecord>>::new();
    let mut ready = BTreeSet::new();
    for record in records.values() {
        if let Some(parent) = &record.predecessor {
            if !by_id.contains_key(parent.as_str()) {
                return Err(format!("{}: revision predecessor missing", record.id));
            }
            children.entry(parent).or_default().push(record);
        } else {
            ready.insert((record.created_at, record.id.as_str()));
        }
    }
    let mut ordered = Vec::with_capacity(records.len());
    while let Some((_, id)) = ready.pop_first() {
        ordered.push(by_id[id]);
        ready.extend(
            children
                .remove(id)
                .into_iter()
                .flatten()
                .map(|r| (r.created_at, r.id.as_str())),
        );
    }
    if ordered.len() != records.len() {
        return Err("Qdrant revision predecessors form a cycle".into());
    }
    Ok(ordered)
}

fn normalized(record: &MemoryRecord) -> MemoryRecord {
    let mut record = record.clone();
    record.last_access = None;
    record.access_count = 0;
    record.useful_count = 0;
    record
}

/// Exact pre-branch (`703baa2`) checksum algorithm: preserves `retracted_reason` and custom
/// `superseded_by` metadata verbatim so historical retracted receipts remain valid.
fn legacy_content_revision_v0(record: &MemoryRecord) -> MemoryResult<Checksum> {
    let mut record = normalized(record);
    record
        .metadata
        .remove(crate::v2_ext::LIFECYCLE_STATE_METADATA_KEY);
    if record.state == MemoryState::Retracted {
        record.state = MemoryState::Active;
        record.metadata.remove("retracted_at");
        let logical_retraction = format!("retract:{}", record.node_id);
        let stored_retraction = format!("retract:{}", record.id);
        record.relations.retain(|edge| {
            edge.predicate != "superseded_by"
                || (edge.object != logical_retraction && edge.object != stored_retraction)
        });
    } else if record.state == MemoryState::Archived {
        record.state = MemoryState::Active;
    }
    Ok(disk::revision(&serde_json::to_string(&record)?))
}

/// Transition-normalized legacy checksum for pre-upgrade active receipts that transitioned to
/// retracted (stripping transition-added retraction keys and bounded edges).
fn legacy_content_revision_transition(record: &MemoryRecord) -> MemoryResult<Checksum> {
    let mut record = normalized(record);
    record
        .metadata
        .remove(crate::v2_ext::LIFECYCLE_STATE_METADATA_KEY);
    if record.state == MemoryState::Retracted {
        record.state = MemoryState::Active;
        record.metadata.remove("retracted_at");
        record.metadata.remove("retracted_reason");
        let custom_successor = record.metadata.remove("superseded_by");
        strip_retraction_relations(&mut record, custom_successor.as_deref());
    } else if record.state == MemoryState::Archived {
        record.state = MemoryState::Active;
    }
    Ok(disk::revision(&serde_json::to_string(&record)?))
}

fn bounded_endpoint(value: &str) -> String {
    value.chars().take(crate::graph::MAX_ENTITY_CHARS).collect()
}

fn strip_retraction_relations(record: &mut MemoryRecord, custom_successor: Option<&str>) {
    let logical_retraction = format!("retract:{}", record.node_id);
    let logical_retraction_bounded = bounded_endpoint(&logical_retraction);
    let stored_retraction = format!("retract:{}", record.id);
    let stored_retraction_bounded = bounded_endpoint(&stored_retraction);
    record.relations.retain(|edge| {
        if edge.predicate != "superseded_by" {
            return true;
        }
        if edge.object == logical_retraction
            || edge.object == logical_retraction_bounded
            || edge.object == stored_retraction
            || edge.object == stored_retraction_bounded
        {
            return false;
        }
        if let Some(target) = custom_successor {
            let target_trimmed = target.trim();
            let target_bounded = bounded_endpoint(target_trimmed);
            let node_prefixed = format!("node:{target_trimmed}");
            let node_prefixed_bounded = bounded_endpoint(&node_prefixed);
            let stripped = target_trimmed.strip_prefix("node:");
            let stripped_bounded = stripped.map(bounded_endpoint);
            if edge.object == target_trimmed
                || edge.object == target_bounded
                || edge.object == node_prefixed
                || edge.object == node_prefixed_bounded
                || stripped == Some(edge.object.as_str())
                || stripped_bounded.as_deref() == Some(edge.object.as_str())
            {
                return false;
            }
        }
        true
    });
}

fn content_revision(record: &MemoryRecord) -> MemoryResult<Checksum> {
    let mut record = normalized(record);
    // The receipt compares and journals lifecycle independently. Keep the content
    // checksum stable so a lifecycle-only change can replace the managed file.
    record
        .metadata
        .remove(crate::v2_ext::LIFECYCLE_STATE_METADATA_KEY);
    record.metadata.remove(crate::constants::ARCHIVE_REASON_KEY);
    record
        .metadata
        .remove(crate::constants::CONSOLIDATED_INTO_KEY);
    if let Some(raw_ext) = record.metadata.get(crate::v2_ext::V2_EXT_METADATA_KEY)
        && let Ok(mut value) = serde_json::from_str::<serde_json::Value>(raw_ext)
        && let Some(obj) = value.as_object_mut()
        && obj
            .remove(crate::v2_ext::LIFECYCLE_STATE_METADATA_KEY)
            .is_some()
    {
        if obj.is_empty() || (obj.len() == 1 && obj.contains_key("v")) {
            record.metadata.remove(crate::v2_ext::V2_EXT_METADATA_KEY);
        } else {
            record.metadata.insert(
                crate::v2_ext::V2_EXT_METADATA_KEY.into(),
                serde_json::to_string(&value)?,
            );
        }
    }
    if record.state == MemoryState::Retracted {
        record.state = MemoryState::Active;
        record.metadata.remove("retracted_at");
        record.metadata.remove("retracted_reason");
        let custom_successor = record.metadata.remove("superseded_by");
        strip_retraction_relations(&mut record, custom_successor.as_deref());
    } else if record.state == MemoryState::Archived {
        record.state = MemoryState::Active;
        record.metadata.remove("retracted_reason");
        record.metadata.remove("superseded_by");
    }
    Ok(disk::revision(&serde_json::to_string(&record)?))
}

fn private_path(path: &Path) -> MemoryResult<PathBuf> {
    let name = path
        .file_name()
        .ok_or_else(|| disk::invalid("delivery state directory is required"))?;
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    Ok(fs::canonicalize(parent)?.join(name))
}

fn open_private(path: &Path, create: bool) -> MemoryResult<Option<Dir>> {
    if create {
        match create_private(path) {
            Ok(()) => (),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => (),
            Err(error) => return Err(error.into()),
        }
    }
    let Some(dir) = disk::open_root(path, false)? else {
        return Ok(None);
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if fs::metadata(path)?.permissions().mode() & 0o077 != 0 {
            return Err(disk::invalid(
                "delivery state directory must have mode 0700",
            ));
        }
    }
    Ok(Some(dir))
}

fn create_private(path: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        fs::DirBuilder::new().mode(0o700).create(path)
    }
    #[cfg(not(unix))]
    fs::create_dir(path)
}

fn read(dir: &Dir, path: &Path) -> MemoryResult<Option<String>> {
    disk::validate_target(Some(dir), path)?;
    disk::original(dir, path, codec::MAX_DOCUMENT_BYTES)
}

fn restore(dir: &Dir, backup: &Path, path: &Path) -> MemoryResult<()> {
    match dir.hard_link(backup, dir, path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => Ok(()),
        Err(error) => Err(error.into()),
    }
}

fn backup_conflict(path: &Path, backup: &Path) -> String {
    format!(
        "{} changed during delivery. Prior bytes retained at {}",
        path.display(),
        backup.display()
    )
}

fn apply_pending(
    dir: &Dir,
    work: &Pending,
    report: &mut DeliveryReport,
    dry_run: bool,
) -> MemoryResult<bool> {
    if work.body.len() > codec::MAX_DOCUMENT_BYTES
        || disk::revision(&work.body) != work.receipt.file
    {
        return Err(disk::invalid(
            "delivery journal content does not match the receipt",
        ));
    }
    let path = work.path();
    // M-06: Enforce the current export policy on recovered pending documents before publishing so
    // a pre-C3 journal cannot publish unstripped annotations or malformed extension metadata.
    let parsed = codec::parse_record(path, &work.body)?
        .ok_or_else(|| disk::invalid("pending delivery journal body is not a valid OKF record"))?;
    crate::v2_ext::validate_v2_ext_for_export(&parsed.metadata)?;
    let current = match read(dir, path) {
        Ok(current) => current,
        Err(error) => {
            report
                .conflicting
                .push(format!("{}: {error}", path.display()));
            return Ok(false);
        }
    };
    let mut backup = work.backup();
    if let Some(saved) = &backup {
        if !disk::exists(dir, saved)? {
            backup = None;
        } else if !disk::original(dir, saved, codec::MAX_DOCUMENT_BYTES)
            .is_ok_and(|text| text.as_deref().map(disk::revision) == work.before)
        {
            if current.is_none() && !dry_run {
                restore(dir, saved, path)?;
            }
            report.conflicting.push(backup_conflict(path, saved));
            return Ok(false);
        }
    }
    let installed = current.as_deref() == Some(work.body.as_str());
    let ready = match &backup {
        Some(_) => current.is_none(),
        None => current.as_deref().map(disk::revision) == work.before,
    };
    if !installed && !ready {
        report.conflicting.push(format!(
            "{}: changed during pending delivery",
            path.display()
        ));
        return Ok(false);
    }
    if dry_run {
        return Ok(false);
    }
    if !installed {
        match install(dir, work, current.as_deref(), &mut backup) {
            Ok(()) => (),
            Err(MemoryError::InvalidFile(message)) => {
                report.conflicting.push(message);
                return Ok(false);
            }
            Err(MemoryError::Io(error)) if error.kind() == io::ErrorKind::AlreadyExists => {
                report
                    .conflicting
                    .push(format!("{} was created during delivery", path.display()));
                return Ok(false);
            }
            Err(error) => return Err(error),
        }
    }
    if !read(dir, path).is_ok_and(|text| text.as_deref() == Some(work.body.as_str())) {
        report
            .conflicting
            .push(format!("{} changed during delivery", path.display()));
        return Ok(false);
    }
    if let Some(saved) = backup {
        if !disk::original(dir, &saved, codec::MAX_DOCUMENT_BYTES)
            .is_ok_and(|text| text.as_deref().map(disk::revision) == work.before)
        {
            report.conflicting.push(backup_conflict(path, &saved));
            return Ok(false);
        }
        dir.remove_file(saved)?;
    }
    sync_parent(dir, path)?;
    Ok(true)
}

fn install(
    dir: &Dir,
    work: &Pending,
    before: Option<&str>,
    backup: &mut Option<PathBuf>,
) -> MemoryResult<()> {
    if let (Some(saved), Some(expected)) = (work.backup(), before) {
        // Move the existing inode before comparing, then install without overwriting.
        dir.rename(work.path(), dir, &saved)?;
        if !disk::original(dir, &saved, codec::MAX_DOCUMENT_BYTES)
            .is_ok_and(|text| text.as_deref() == Some(expected))
        {
            restore(dir, &saved, work.path())?;
            return Err(disk::invalid(backup_conflict(work.path(), &saved)));
        }
        *backup = Some(saved);
    }
    disk::publish(dir, work.path(), &work.body, None)
}

fn sync_parent(dir: &Dir, path: &Path) -> MemoryResult<()> {
    #[cfg(unix)]
    for parent in path.ancestors().skip(1) {
        let parent = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        dir.open(parent)?.sync_all()?;
    }
    #[cfg(not(unix))]
    let _ = (dir, path);
    Ok(())
}

fn read_json<T: DeserializeOwned>(dir: &Dir, path: &Path, limit: usize) -> MemoryResult<Option<T>> {
    disk::original(dir, path, limit)?
        .as_deref()
        .map(serde_json::from_str)
        .transpose()
        .map_err(Into::into)
}

fn read_receipts(dir: &Dir) -> MemoryResult<BTreeMap<MemoryId, Receipt>> {
    let mut receipts = BTreeMap::new();
    for entry in dir.entries()? {
        let name = entry?.file_name();
        if !name
            .to_str()
            .is_some_and(|name| name.starts_with("receipt-") && name.ends_with(".json"))
        {
            continue;
        }
        if let Some(receipt) = read_json::<Receipt>(dir, Path::new(&name), RECEIPT_LIMIT)?
            && (name != receipt.name().as_str()
                || receipts.insert(receipt.id.clone(), receipt).is_some())
        {
            return Err(disk::invalid("invalid delivery receipt identity"));
        }
    }
    Ok(receipts)
}

fn save_json(
    dir: &Dir,
    path: &Path,
    value: &impl Serialize,
    limit: usize,
    before: Option<&str>,
) -> MemoryResult<()> {
    let text = serde_json::to_string(value)?;
    if text.len() > limit {
        return Err(disk::invalid(
            "delivery receipt or journal entry exceeds its size limit",
        ));
    }
    if before != Some(text.as_str()) {
        disk::publish(dir, path, &text, before)?;
        sync_parent(dir, path)?;
    }
    Ok(())
}

fn finish(dir: &Dir, receipt: &Receipt) -> MemoryResult<()> {
    let name = receipt.name();
    let path = Path::new(&name);
    let previous = disk::original(dir, path, RECEIPT_LIMIT)?;
    save_json(dir, path, receipt, RECEIPT_LIMIT, previous.as_deref())?;
    clear_pending(dir)
}

fn clear_pending(dir: &Dir) -> MemoryResult<()> {
    let pending = Path::new(PENDING);
    dir.remove_file(pending)?;
    sync_parent(dir, pending)
}

#[cfg(test)]
mod delivery_compat_tests {
    use super::*;
    use crate::{MemoryTier, Relation};

    #[test]
    fn long_custom_successor_and_legacy_receipt_checksum_match() {
        let mut active = MemoryRecord::new(
            MemoryId::new("deliv-1"),
            "node:deliv-1",
            "original body",
            vec![],
            BTreeMap::new(),
            MemoryTier::L1Atom,
        );
        let baseline = content_revision(&active).unwrap();

        let long_target = format!("node:{}", "s".repeat(160));
        let mut retracted = active.clone();
        retracted.state = MemoryState::Retracted;
        retracted
            .metadata
            .insert("retracted_at".into(), "2026-12-27T00:00:00Z".into());
        retracted
            .metadata
            .insert("retracted_reason".into(), "replaced".into());
        retracted
            .metadata
            .insert("superseded_by".into(), long_target.clone());
        let bounded: String = long_target
            .chars()
            .take(crate::graph::MAX_ENTITY_CHARS)
            .collect();
        retracted.relations.push(Relation::new(
            "node:deliv-1",
            "superseded_by",
            bounded,
            "node:deliv-1",
        ));
        assert_eq!(
            content_revision(&retracted).unwrap(),
            baseline,
            "truncated >128-char custom successor must match baseline content_revision"
        );

        active
            .metadata
            .insert(crate::constants::ARCHIVE_REASON_KEY.into(), "aged".into());
        let legacy = legacy_content_revision_v0(&active).unwrap();
        let src = SourceRecord::new(
            Address::Uuid("00000000-0000-0000-0000-000000000001".into()),
            &active,
        )
        .unwrap();
        assert!(src.legacy_contents.contains(&legacy));
    }

    #[test]
    fn m06_apply_pending_rejects_annotated_or_malformed_extension() {
        let tmp = artesian_test_support::TempDir::new("okf-m06-pending");
        let dest = tmp.join("dest");
        std::fs::create_dir_all(&dest).unwrap();
        let target = disk::open_root(&dest, false).unwrap().unwrap();

        let mut annotated = MemoryRecord::new(
            MemoryId::new("m06-ann"),
            "node:m06-ann",
            "body text",
            vec![],
            BTreeMap::from([(
                crate::v2_ext::V2_EXT_METADATA_KEY.into(),
                r#"{"v":2,"annotations":[{"body":"private note"}]}"#.into(),
            )]),
            MemoryTier::L1Atom,
        );
        annotated.project = Some("team".into());
        let path = codec::record_path(&annotated).unwrap();
        let body = codec::render_record(&path, &annotated).unwrap();
        let work = Pending {
            receipt: Receipt {
                id: annotated.id.clone(),
                path: path.clone(),
                content: content_revision(&annotated).unwrap(),
                file: disk::revision(&body),
                state: annotated.state,
            },
            before: None,
            body,
        };
        let mut report = DeliveryReport::default();
        assert!(
            apply_pending(&target, &work, &mut report, false).is_err(),
            "M-06: apply_pending must reject pending body containing unstripped annotations"
        );
        assert!(!dest.join(&path).exists());

        let mut malformed = annotated;
        malformed.metadata.insert(
            crate::v2_ext::V2_EXT_METADATA_KEY.into(),
            "{not-json".into(),
        );
        let bad_body = codec::render_record(&path, &malformed).unwrap();
        let bad_work = Pending {
            receipt: Receipt {
                id: malformed.id.clone(),
                path: path.clone(),
                content: content_revision(&malformed).unwrap(),
                file: disk::revision(&bad_body),
                state: malformed.state,
            },
            before: None,
            body: bad_body,
        };
        let mut report2 = DeliveryReport::default();
        assert!(
            apply_pending(&target, &bad_work, &mut report2, false).is_err(),
            "M-06: apply_pending must reject pending body containing malformed artesian.v2.ext"
        );
        assert!(!dest.join(&path).exists());
    }
}
