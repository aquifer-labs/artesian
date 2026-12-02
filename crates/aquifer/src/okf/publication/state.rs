// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{BTreeMap, BTreeSet},
    fs, io,
    path::{Path, PathBuf},
};

use cap_std::fs::Dir;
use serde::{Deserialize, Serialize};

use super::{Prepared, PublicationEntry, PublicationReport, digest, public_path};
use crate::{
    MemoryResult,
    okf::{codec::MAX_DOCUMENT_BYTES, disk},
};

const STATE: &str = "publication.json";
const INDEX: &str = "index.md";
const BEGIN: &str = "<!-- okf:publication begin -->";
const END: &str = "<!-- okf:publication end -->";
const INITIAL_INDEX: &str = "---\nokf_version: '0.3'\n---\n\n# Knowledge bundle\n";
const MAX_STATE_BYTES: usize = 8 * 1024 * 1024;

#[derive(Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Generation {
    pages: BTreeMap<String, String>,
    index: Option<String>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Pending {
    manifest: String,
    generation: Generation,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct State {
    version: u8,
    project: String,
    destination: PathBuf,
    current: Generation,
    pending: Option<Pending>,
}

impl State {
    fn open(saved: Option<&str>, destination: &Path, project: &str) -> MemoryResult<Self> {
        let state = match saved {
            Some(text) => serde_json::from_str::<Self>(text)?,
            None => Self {
                version: 1,
                project: project.to_owned(),
                destination: destination.to_owned(),
                current: Generation::default(),
                pending: None,
            },
        };
        if state.version != 1 || state.project != project || state.destination != destination {
            return Err(disk::invalid(
                "private publication state is for a different version, project or destination",
            ));
        }
        validate_generation(&state.current)?;
        if let Some(pending) = &state.pending {
            validate_generation(&pending.generation)?;
            if !valid_digest(&pending.manifest) {
                return Err(disk::invalid(
                    "invalid manifest digest in publication journal",
                ));
            }
        }
        Ok(state)
    }
}

fn validate_generation(generation: &Generation) -> MemoryResult<()> {
    for (path, checksum) in &generation.pages {
        public_path(path)?;
        if !valid_digest(checksum) {
            return Err(disk::invalid("invalid page digest in publication state"));
        }
    }
    if generation
        .index
        .as_deref()
        .is_some_and(|checksum| !valid_digest(checksum))
        || (generation.index.is_none() && !generation.pages.is_empty())
    {
        return Err(disk::invalid("invalid index digest in publication state"));
    }
    Ok(())
}

fn valid_digest(text: &str) -> bool {
    text.len() == 64
        && text
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

pub(super) fn directory(path: &Path) -> MemoryResult<PathBuf> {
    if !fs::symlink_metadata(path)?.is_dir() {
        return Err(disk::invalid("publication path must be a directory"));
    }
    Ok(fs::canonicalize(path)?)
}

pub(super) fn state_path(path: &Path) -> MemoryResult<PathBuf> {
    let name = path
        .file_name()
        .ok_or_else(|| disk::invalid("private publication state needs its own directory"))?;
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    Ok(fs::canonicalize(parent)?.join(name))
}

fn open_private(path: &Path, create: bool) -> MemoryResult<Option<Dir>> {
    if create {
        match create_private_directory(path) {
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
                "private publication state directory must have mode 0700",
            ));
        }
    }
    Ok(Some(dir))
}

fn create_private_directory(path: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        fs::DirBuilder::new().mode(0o700).create(path)
    }
    #[cfg(not(unix))]
    fs::create_dir(path)
}

struct Change {
    path: String,
    before: Option<String>,
    after: Option<String>,
}

impl Change {
    fn action(&self) -> &'static str {
        if self.before == self.after {
            "unchanged"
        } else {
            match (&self.before, &self.after) {
                (None, Some(_)) => "create",
                (Some(_), None) => "remove",
                _ => "update",
            }
        }
    }
}

pub(super) fn reconcile(
    destination: &Path,
    state_dir: &Path,
    prepared: &Prepared<'_>,
    dry_run: bool,
) -> MemoryResult<PublicationReport> {
    let target = disk::open_root(destination, false)?
        .ok_or_else(|| disk::invalid("publication destination is missing"))?;
    let private = open_private(state_dir, !dry_run)?;
    let _guard = if dry_run {
        None
    } else {
        private.as_ref().map(disk::lock).transpose()?
    };
    let saved = private
        .as_ref()
        .map(|dir| disk::original(dir, Path::new(STATE), MAX_STATE_BYTES))
        .transpose()?
        .flatten();
    let mut state = State::open(saved.as_deref(), destination, prepared.project)?;
    let block = format!(
        "{BEGIN}\n## Published concepts\n\n{}{END}",
        prepared.index_links
    );
    let next = Generation {
        pages: prepared
            .pages
            .iter()
            .map(|(path, text)| (path.clone(), digest(text)))
            .collect(),
        index: Some(digest(&block)),
    };
    if state.pending.as_ref().is_some_and(|pending| {
        pending.manifest != prepared.manifest_digest || pending.generation != next
    }) {
        return Err(disk::invalid(
            "resume the pending publication with the same approved manifest",
        ));
    }
    let resuming = state.pending.is_some();
    let mut report = PublicationReport {
        entries: Vec::new(),
        conflicts: Vec::new(),
    };
    let mut changes = Vec::new();
    let paths = state
        .current
        .pages
        .keys()
        .chain(prepared.pages.keys())
        .chain(prepared.withdraw)
        .collect::<BTreeSet<_>>();
    for path in paths {
        let relative = Path::new(path);
        disk::validate_target(Some(&target), relative)?;
        let before = disk::original(&target, relative, MAX_DOCUMENT_BYTES)?;
        let after = prepared.pages.get(path).cloned();
        let observed = before.as_deref().map(digest);
        let omitted = after.is_none() && !prepared.withdraw.contains(path);
        let changed = !matches_generation(
            observed.as_ref(),
            state.current.pages.get(path),
            next.pages.get(path),
            resuming,
        );
        record(
            &mut report,
            &mut changes,
            Change {
                path: path.clone(),
                before,
                after,
            },
            if omitted {
                "withdrawal-required"
            } else if changed {
                "edited-or-unmanaged"
            } else if prepared.withdraw.contains(path) {
                "withdrawn"
            } else {
                "approved"
            },
            omitted || changed,
        );
    }
    let before = disk::read_index(Some(&target))?;
    let parts = index_parts(before.as_deref().unwrap_or_default())?;
    let observed = parts.map(|(_, block, _)| digest(block));
    let after = match parts {
        Some((prefix, _, suffix)) => format!("{prefix}{block}{suffix}"),
        None => {
            let human = before.as_deref().unwrap_or(INITIAL_INDEX);
            let sep = if human.ends_with('\n') { "\n" } else { "\n\n" };
            format!("{human}{sep}{block}\n")
        }
    };
    if after.len() > disk::MAX_INDEX_BYTES {
        return Err(disk::invalid(
            "publication index exceeds the OKF size limit",
        ));
    }
    let changed = !matches_generation(
        observed.as_ref(),
        state.current.index.as_ref(),
        next.index.as_ref(),
        resuming,
    );
    record(
        &mut report,
        &mut changes,
        Change {
            path: INDEX.to_owned(),
            before,
            after: Some(after),
        },
        if changed {
            "edited-or-unmanaged"
        } else {
            "index"
        },
        changed,
    );

    if dry_run || !report.conflicts.is_empty() || (changes.is_empty() && !resuming) {
        return Ok(report);
    }
    let private = private
        .as_ref()
        .ok_or_else(|| disk::invalid("private publication state is missing"))?;
    state.pending = Some(Pending {
        manifest: prepared.manifest_digest.clone(),
        generation: next,
    });
    let pending = write_state(private, &state, saved.as_deref())?;
    for change in changes.iter().filter(|change| change.after.is_some()) {
        disk::publish(
            &target,
            Path::new(&change.path),
            change.after.as_deref().unwrap(),
            change.before.as_deref(),
        )?;
    }
    for change in changes.iter().filter(|change| change.after.is_none()) {
        let path = Path::new(&change.path);
        if disk::original(&target, path, MAX_DOCUMENT_BYTES)? != change.before {
            return Err(disk::invalid(format!(
                "{} changed before withdrawal",
                change.path
            )));
        }
        target.remove_file(path)?;
    }
    state.current = state.pending.take().unwrap().generation;
    write_state(private, &state, Some(&pending))?;
    Ok(report)
}

fn matches_generation(
    observed: Option<&String>,
    current: Option<&String>,
    desired: Option<&String>,
    resuming: bool,
) -> bool {
    observed == current || (resuming && observed == desired)
}

fn record(
    report: &mut PublicationReport,
    changes: &mut Vec<Change>,
    change: Change,
    reason: &'static str,
    conflict: bool,
) {
    let action = if conflict {
        report.conflicts.push(change.path.clone());
        "conflict"
    } else {
        change.action()
    };
    report.entries.push(PublicationEntry {
        path: change.path.clone(),
        action,
        reason,
    });
    if action != "unchanged" && !conflict {
        changes.push(change);
    }
}

fn write_state(dir: &Dir, state: &State, old: Option<&str>) -> MemoryResult<String> {
    let text = serde_json::to_string(state)?;
    if text.len() > MAX_STATE_BYTES {
        return Err(disk::invalid("publication state exceeds the size limit"));
    }
    disk::publish(dir, Path::new(STATE), &text, old)?;
    Ok(text)
}

fn index_parts(index: &str) -> MemoryResult<Option<(&str, &str, &str)>> {
    let invalid = || disk::invalid("invalid publication index markers");
    let Some((prefix, rest)) = index.split_once(BEGIN) else {
        return if index.contains(END) {
            Err(invalid())
        } else {
            Ok(None)
        };
    };
    let (body, suffix) = rest.split_once(END).ok_or_else(invalid)?;
    if (!prefix.is_empty() && !prefix.ends_with('\n'))
        || !body.starts_with(['\r', '\n'])
        || !body.ends_with('\n')
        || (!suffix.is_empty() && !suffix.starts_with(['\r', '\n']))
        || body.contains(BEGIN)
        || suffix.contains(BEGIN)
        || suffix.contains(END)
    {
        return Err(invalid());
    }
    let end = index.len() - suffix.len();
    Ok(Some((prefix, &index[prefix.len()..end], suffix)))
}
