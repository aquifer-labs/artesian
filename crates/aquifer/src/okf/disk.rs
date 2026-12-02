// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{self, BufRead, BufReader, Read, Write},
    path::{Component, Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use super::codec::{self, MAX_DOCUMENT_BYTES};
use crate::{MemoryError, MemoryId, MemoryRecord, MemoryResult};
use cap_std::{
    ambient_authority,
    fs::{Dir, File, OpenOptions},
};
use fs2::FileExt;

pub(super) type Catalog = BTreeMap<PathBuf, MemoryRecord>;
const INDEX: &str = "index.md";
const LOCK: &str = ".artesian-okf.lock";
pub(super) const MAX_INDEX_BYTES: usize = 64 * 1024 * 1024;
const BEGIN: &str = "<!-- artesian:concepts begin -->";
const END: &str = "<!-- artesian:concepts end -->";
const NEW_INDEX: &str = "---\nokf_version: \"0.3\"\n---\n\n# Knowledge bundle\n";
static TEMP_ID: AtomicU64 = AtomicU64::new(0);

pub(super) fn invalid(message: impl Into<String>) -> MemoryError {
    MemoryError::InvalidFile(message.into())
}

pub(super) fn open_root(path: &Path, create: bool) -> MemoryResult<Option<Dir>> {
    match fs::symlink_metadata(path) {
        Ok(meta) if !meta.is_dir() => return Err(invalid("OKF root must be a directory")),
        Ok(_) => (),
        Err(e) if e.kind() == io::ErrorKind::NotFound && create => fs::create_dir_all(path)?,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    }
    Ok(Some(Dir::open_ambient_dir(path, ambient_authority())?))
}

pub(super) fn lock(dir: &Dir) -> MemoryResult<fs::File> {
    // Make first use atomic across concurrent git clients. cap-std may race
    // an ordinary create(true) with another creator on Apple filesystems.
    let file = match dir.open_with(
        LOCK,
        OpenOptions::new().create_new(true).write(true).read(true),
    ) {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => open_regular(dir, Path::new(LOCK))?,
        Err(e) => return Err(e.into()),
    }
    .into_std();
    FileExt::lock_exclusive(&file)?;
    Ok(file)
}

fn read_lock(dir: &Dir) -> MemoryResult<Option<fs::File>> {
    if metadata(dir, Path::new(LOCK))?.is_none() {
        return Ok(None);
    }
    let guard = open_regular(dir, Path::new(LOCK))?.into_std();
    FileExt::lock_shared(&guard)?;
    Ok(Some(guard))
}

/// An unmanaged source can be read without creating a lock in it. If the first
/// writer created the permanent lock during that read, obtain it and retry once.
pub(super) fn consistent_read<T>(
    dir: Option<&Dir>,
    mut read: impl FnMut() -> MemoryResult<T>,
) -> MemoryResult<T> {
    let Some(dir) = dir else {
        return read();
    };
    if let Some(_guard) = read_lock(dir)? {
        return read();
    }
    let initial = read();
    if let Some(_guard) = read_lock(dir)? {
        return read();
    }
    initial
}

fn metadata(dir: &Dir, path: &Path) -> MemoryResult<Option<cap_std::fs::Metadata>> {
    match dir.symlink_metadata(path) {
        Ok(meta) => Ok(Some(meta)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

pub(super) fn read_utf8(file: impl Read, path: &Path, limit: usize) -> MemoryResult<String> {
    let mut bytes = Vec::new();
    file.take((limit + 1) as u64).read_to_end(&mut bytes)?;
    if bytes.len() > limit {
        return Err(invalid(format!(
            "{} exceeds {} bytes",
            path.display(),
            limit
        )));
    }
    String::from_utf8(bytes).map_err(|_| invalid(format!("{} is not UTF-8", path.display())))
}

pub(super) fn open_regular(dir: &Dir, path: &Path) -> MemoryResult<File> {
    if !dir.symlink_metadata(path)?.is_file() {
        return Err(invalid(format!(
            "expected regular file at {}",
            path.display()
        )));
    }
    let file = dir.open(path)?;
    if !file.metadata()?.is_file() {
        return Err(invalid(format!("changed file type at {}", path.display())));
    }
    Ok(file)
}

pub(super) fn original(dir: &Dir, path: &Path, limit: usize) -> MemoryResult<Option<String>> {
    match metadata(dir, path)? {
        None => Ok(None),
        Some(_) => read_utf8(open_regular(dir, path)?, path, limit).map(Some),
    }
}

pub(super) type Revisions = BTreeMap<MemoryId, [u8; 32]>;

pub(super) fn revision(text: &str) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    Sha256::digest(text.as_bytes()).into()
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Intent {
    Read,
    Write,
}

pub(super) fn scan(
    root: &Dir,
    mut revisions: Option<&mut Revisions>,
    intent: Intent,
) -> MemoryResult<Catalog> {
    let mut catalog = Catalog::new();
    visit_records(root, intent, |path, record, text| {
        if let Some(hashes) = revisions.as_deref_mut() {
            hashes.insert(record.id.clone(), revision(text));
        }
        catalog.insert(path, record);
        Ok(())
    })?;
    Ok(catalog)
}

pub(super) fn visit_records(
    root: &Dir,
    intent: Intent,
    mut visit: impl FnMut(PathBuf, MemoryRecord, &str) -> MemoryResult<()>,
) -> MemoryResult<()> {
    let mut ids = BTreeSet::<MemoryId>::new();
    let mut dirs = vec![PathBuf::new()];
    while let Some(prefix) = dirs.pop() {
        let dir = if prefix.as_os_str().is_empty() {
            root.try_clone()?
        } else {
            root.open_dir(&prefix)?
        };
        for entry in dir.entries()? {
            let entry = entry?;
            let name = entry.file_name();
            if name.as_encoded_bytes().starts_with(b".") {
                continue;
            }
            let path = prefix.join(&name);
            let kind = entry.file_type()?;
            if kind.is_dir() {
                dirs.push(path);
            } else if kind.is_file() && path.extension().is_some_and(|ext| ext == "md") {
                let reserved = name == INDEX || name == "log.md";
                if reserved && (intent == Intent::Read || path == Path::new(INDEX)) {
                    // Reads only discover concepts. The root index is checked
                    // separately against its exact bytes before any rewrite.
                    continue;
                }
                let mut reader = BufReader::new(open_regular(&dir, Path::new(&name))?);
                let prefix = reader.fill_buf()?;
                if !prefix.starts_with(b"---\n") && !prefix.starts_with(b"---\r\n") {
                    continue;
                }
                if reserved {
                    return Err(invalid(format!(
                        "{}: OKF permits frontmatter only in the bundle-root index.md",
                        path.display()
                    )));
                }
                let text = read_utf8(reader, &path, MAX_DOCUMENT_BYTES)?;
                if let Some(record) = codec::parse_record(&path, &text)
                    .map_err(|e| invalid(format!("{}: {e}", path.display())))?
                {
                    if !ids.insert(record.id.clone()) {
                        return Err(invalid(format!(
                            "duplicate record id {} at {}",
                            record.id,
                            path.display()
                        )));
                    }
                    visit(path, record, &text)?;
                }
            }
        }
    }
    Ok(())
}

pub(super) fn validate_target(root: Option<&Dir>, path: &Path) -> MemoryResult<()> {
    if path.as_os_str().is_empty()
        || path.components().any(
            |c| !matches!(c, Component::Normal(name) if !name.as_encoded_bytes().starts_with(b".")),
        )
        || path.extension().is_none_or(|ext| ext != "md")
        || path
            .file_name()
            .is_none_or(|name| name == INDEX || name == "log.md")
        || path
            .to_str()
            .is_none_or(|p| p.contains('\\') || p.chars().any(char::is_control))
    {
        return Err(invalid(format!(
            "invalid OKF concept path {}",
            path.display()
        )));
    }
    if let Some(dir) = root {
        let mut prefix = PathBuf::new();
        for part in path.components() {
            prefix.push(part.as_os_str());
            if let Some(meta) = metadata(dir, &prefix)? {
                if (prefix == path && !meta.is_file()) || (prefix != path && !meta.is_dir()) {
                    return Err(invalid(format!(
                        "refusing non-regular OKF path {}",
                        prefix.display()
                    )));
                }
            } else {
                break;
            }
        }
    }
    Ok(())
}

/// Detect contradictions in a proposed namespace before publishing any concepts.
/// An alternate spelling that resolves on disk, yet has no directory entry of
/// its own, demonstrates a case-insensitive destination without a probe write.
pub(super) fn namespace_conflicts<'a>(
    root: Option<&Dir>,
    files: impl IntoIterator<Item = &'a Path>,
) -> MemoryResult<Vec<String>> {
    let mut paths = BTreeMap::new();
    let mut folded = BTreeMap::new();
    let mut conflicts = BTreeSet::new();
    let mut case_conflicts = BTreeSet::new();
    for file in files.into_iter().chain([Path::new(INDEX)]) {
        for path in file.ancestors().take_while(|p| !p.as_os_str().is_empty()) {
            let is_file = path == file;
            if let Some(previous) = paths.insert(path, is_file) {
                if previous != is_file {
                    conflicts.insert(format!(
                        "{} is required as both a file and directory",
                        path.display()
                    ));
                }
                continue;
            }
            if let Some(other) = folded.insert(path.to_string_lossy().to_ascii_lowercase(), path) {
                case_conflicts.insert(format!(
                    "{} and {} differ only in case",
                    other.display(),
                    path.display()
                ));
            }
        }
    }
    if !case_conflicts.is_empty() {
        if let Some(dir) = root {
            let entries = dir
                .entries()?
                .map(|e| e.map(|e| e.file_name()))
                .collect::<io::Result<BTreeSet<_>>>()?;
            for name in &entries {
                let Some(name) = name.to_str() else { continue };
                let alternate = if name == name.to_ascii_uppercase() {
                    name.to_ascii_lowercase()
                } else {
                    name.to_ascii_uppercase()
                };
                if alternate != name {
                    if !entries.contains(std::ffi::OsStr::new(&alternate))
                        && metadata(dir, Path::new(&alternate))?.is_some()
                    {
                        conflicts.extend(case_conflicts);
                    }
                    break;
                }
            }
        }
    }
    Ok(conflicts.into_iter().collect())
}

pub(super) fn exists(dir: &Dir, path: &Path) -> MemoryResult<bool> {
    Ok(metadata(dir, path)?.is_some())
}

/// Publish only complete, synced files. A hard-link installation cannot overwrite a
/// file an editor created after preflight. Existing managed files use atomic rename.
pub(super) fn publish(
    root: &Dir,
    path: &Path,
    text: &str,
    previous: Option<&str>,
) -> MemoryResult<()> {
    let parent = path.parent().unwrap_or(Path::new(""));
    let dir = if parent.as_os_str().is_empty() {
        root.try_clone()?
    } else {
        root.create_dir_all(parent)?;
        root.open_dir(parent)?
    };
    let name = Path::new(
        path.file_name()
            .ok_or_else(|| invalid("missing file name"))?,
    );
    let options = {
        let mut opt = OpenOptions::new();
        opt.create_new(true).write(true);
        opt
    };
    let (temp, mut file) = loop {
        let name = format!(
            ".artesian-tmp-{}-{}",
            std::process::id(),
            TEMP_ID.fetch_add(1, Ordering::Relaxed)
        );
        match dir.open_with(&name, &options) {
            Ok(file) => break (name, file),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    };
    let result = (|| -> MemoryResult<()> {
        if previous.is_some() {
            file.set_permissions(dir.metadata(name)?.permissions())?;
        }
        file.write_all(text.as_bytes())?;
        file.sync_all()?;
        drop(file);
        if let Some(before) = previous {
            if original(&dir, name, before.len())?.as_deref() != Some(before) {
                return Err(invalid(format!(
                    "file changed during OKF write: {}",
                    path.display()
                )));
            }
            dir.rename(&temp, &dir, name)?;
        } else {
            dir.hard_link(&temp, &dir, name)?;
        }
        Ok(())
    })();
    match dir.remove_file(&temp) {
        Ok(()) => (),
        Err(e) if e.kind() == io::ErrorKind::NotFound => (),
        Err(e) if result.is_ok() => return Err(e.into()),
        Err(_) => (),
    }
    result
}

fn encode_link(path: &Path) -> String {
    let path = path
        .iter()
        .map(|p| p.to_string_lossy())
        .collect::<Vec<_>>()
        .join("/");
    let mut out = String::new();
    for b in path.bytes() {
        if b.is_ascii_alphanumeric() || b"-._~/".contains(&b) {
            out.push(char::from(b));
        } else {
            use std::fmt::Write;
            let _ = write!(out, "%{b:02X}");
        }
    }
    out
}

fn label(record: &MemoryRecord) -> String {
    let line = record
        .metadata
        .get("heading")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            record
                .content
                .lines()
                .map(|s| s.trim().trim_start_matches('#').trim())
                .find(|s| !s.is_empty())
        })
        .unwrap_or(&record.node_id);
    let mut out = String::new();
    for c in line.chars().take(100) {
        match c {
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '&' => out.push_str("&amp;"),
            '\\' | '[' | ']' | '\u{60}' | '*' | '_' => {
                out.push('\\');
                out.push(c);
            }
            c if c.is_control() => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

fn index_prefix(text: &str) -> MemoryResult<&str> {
    let mut lines = text.split_inclusive('\n');
    let delimiter = |line: &str| matches!(line, "---" | "---\r\n" | "---\n");
    let Some(open) = lines.next().filter(|line| delimiter(line)) else {
        return Ok("");
    };
    let mut end = open.len();
    for line in lines {
        end += line.len();
        if delimiter(line) {
            return Ok(&text[..end]);
        }
    }
    Err(invalid("index.md: unclosed OKF frontmatter"))
}

pub(super) fn read_index(root: Option<&Dir>) -> MemoryResult<Option<String>> {
    let Some(dir) = root else { return Ok(None) };
    let Some(index) = original(dir, Path::new(INDEX), MAX_INDEX_BYTES)? else {
        return Ok(None);
    };
    for entry in dir.entries()? {
        if entry?.file_name() == INDEX {
            codec::validate_root_metadata(index_prefix(&index)?)
                .map_err(|err| invalid(format!("index.md: {err}")))?;
            return Ok(Some(index));
        }
    }
    Err(invalid(
        "index.md resolves to a differently named file; refusing to rewrite it",
    ))
}

pub(super) fn index_text(previous: Option<&str>, entries: &Catalog) -> MemoryResult<String> {
    let prev = previous.unwrap_or(NEW_INDEX);
    let nl = if prev.contains("\r\n") { "\r\n" } else { "\n" };
    let mut body = format!("{BEGIN}{nl}## Concepts{nl}{nl}");
    for (path, record) in entries {
        body.push_str(&format!("- [{}]({}){nl}", label(record), encode_link(path)));
    }
    body.push_str(END);
    let prefix = index_prefix(prev)?;
    let document = &prev[prefix.len()..];
    let starts: Vec<_> = document.match_indices(BEGIN).collect();
    let ends: Vec<_> = document.match_indices(END).collect();
    let output = match (starts.as_slice(), ends.as_slice()) {
        ([], []) => {
            let sep = if prev.ends_with('\n') { nl } else { "\n\n" };
            format!("{prev}{sep}{body}{nl}")
        }
        ([(begin, _)], [(end, _)])
            if begin < end
                && marker_line(document, *begin, BEGIN)
                && marker_line(document, *end, END) =>
        {
            format!(
                "{prefix}{}{body}{}",
                &document[..*begin],
                &document[*end + END.len()..]
            )
        }
        _ => {
            return Err(invalid(
                "invalid Artesian managed index markers; repair index.md before writing",
            ));
        }
    };
    if output.len() > MAX_INDEX_BYTES {
        return Err(invalid("OKF index exceeds size limit"));
    }
    Ok(output)
}

fn marker_line(text: &str, offset: usize, marker: &str) -> bool {
    let before = &text[..offset];
    let after = &text[offset + marker.len()..];
    (before.is_empty() || before.ends_with('\n'))
        && (after.is_empty() || after.starts_with('\n') || after.starts_with("\r\n"))
}

pub(super) fn write_index(dir: &Dir, content: &str, previous: Option<&str>) -> MemoryResult<()> {
    if Some(content) != previous {
        publish(dir, Path::new(INDEX), content, previous)?;
    }
    Ok(())
}
