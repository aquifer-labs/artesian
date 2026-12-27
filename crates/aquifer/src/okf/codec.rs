// SPDX-License-Identifier: Apache-2.0

//! OKF 0.3 concept documents. The Markdown body remains the memory content.
//! The private source capsule travels with a record across backend transfers.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};

use chrono::{DateTime, NaiveDate, Utc};
use serde::{Deserialize, Serialize};
use serde_yaml::{Mapping, Value};
use sha2::{Digest, Sha256};

use crate::{MemoryError, MemoryId, MemoryRecord, MemoryResult, MemoryState, MemoryTier};

mod budget;
mod context;
pub(super) use context::okf_context_at;
pub use context::{OkfContext, okf_context};
mod render;
#[cfg(any(test, feature = "qdrant"))]
mod revision;
#[cfg(feature = "qdrant")]
pub(crate) use render::render_record_for_export;
use render::{canonical, record_title, record_type};
pub(crate) use render::{render_record, render_record_with_links};
#[cfg(any(test, feature = "qdrant"))]
pub(crate) use revision::{rehome_revision, revision_digest};
#[cfg(test)]
mod tests;

pub(crate) const MAX_DOCUMENT_BYTES: usize = 8 * 1024 * 1024;
pub(super) const MAX_HEADER_BYTES: usize = 256 * 1024;
const EXT: &str = "x-artesian-record";
const SCHEMA: &str = "artesian.memory/1";
pub(crate) const SOURCE: &str = "artesian.okf.original.v1";

/// Rehome an authored OKF document onto a distinct sibling revision path instead of
/// detaching its original frontmatter and extension metadata.
/// Prior `verified[]` events are preserved in `x-artesian-prior-verified` on render
/// because `body_sha256` is cleared so old verification cannot vouch for the new revision.
pub(super) fn rehome_previous_document(memory: &mut crate::StoreMemory, new_id: &MemoryId) {
    let Some(raw) = memory.metadata.get(SOURCE) else {
        return;
    };
    let Ok(mut authored) = serde_json::from_str::<Original>(raw) else {
        return;
    };
    if authored.synthetic {
        authored.inferred.clear();
        if let Ok(encoded) = serde_json::to_string(&authored) {
            memory.metadata.insert(SOURCE.into(), encoded);
        }
        return;
    }
    let old_path = PathBuf::from(&authored.path);
    let leaf = format!("revision-{}", digest(new_id.as_str().as_bytes()));
    let mut sibling = old_path.with_file_name(format!("{leaf}.md"));
    if sibling == old_path {
        sibling = old_path.with_file_name(format!("{leaf}-new.md"));
    }
    if let Some(path) = sibling.to_str() {
        authored.path = path.to_owned();
    }
    authored.suffix.clear();
    authored.inferred.clear();
    authored.body_sha256.clear();
    if let Ok(encoded) = serde_json::to_string(&authored) {
        memory.metadata.insert(SOURCE.into(), encoded);
    }
}

#[derive(Serialize, Deserialize)]
struct Original {
    path: String,
    prefix: String,
    body_sha256: String,
    manual: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    synthetic: bool,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    inferred: BTreeSet<crate::Relation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    displaced_metadata: Option<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    suffix: String,
}

fn invalid(message: impl Into<String>) -> MemoryError {
    MemoryError::InvalidFile(message.into())
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

pub(super) fn concept_path(path: &Path) -> MemoryResult<bool> {
    let path = path.to_str().ok_or_else(|| invalid("non-UTF-8 OKF path"))?;
    if path.len() > 4096
        || path.contains('\\')
        || path.chars().any(char::is_control)
        || path.split('/').any(|p| matches!(p, "" | "." | ".."))
        || path.split('/').next().is_some_and(|p| p.ends_with(':'))
    {
        return Err(invalid("expected a relative, normalized OKF path"));
    }
    Ok(path.ends_with(".md")
        && !path.split('/').any(|p| p.starts_with('.'))
        && !matches!(path.rsplit('/').next(), Some("index.md" | "log.md")))
}

fn default_path(record: &MemoryRecord) -> PathBuf {
    PathBuf::from("concepts").join(format!("{}.md", digest(record.id.as_str().as_bytes())))
}

fn original(record: &MemoryRecord) -> Option<Original> {
    record
        .metadata
        .get(SOURCE)
        .and_then(|v| serde_json::from_str(v).ok())
}

/// Sanitize `artesian.okf.original.v1` on default recall hits (`!query.with_annotations`).
/// Drops `x-artesian-record`, `displaced_metadata`, `suffix`, `inferred`, and all non-allowlisted
/// front-matter keys so untrusted annotations can never leak through retained source capsules,
/// while preserving the allowlisted OKF presentation headers read by `okf_context`.
/// Removes the key completely when malformed, synthetic, or lacking allowlisted headers.
pub(crate) fn sanitize_source_for_recall(metadata: &mut BTreeMap<String, String>) {
    let Some(raw) = metadata.get(SOURCE) else {
        return;
    };
    let Ok(source) = serde_json::from_str::<Original>(raw) else {
        metadata.remove(SOURCE);
        return;
    };
    if source.synthetic {
        metadata.remove(SOURCE);
        return;
    }
    let Ok(Some(doc)) = document(&source.prefix) else {
        metadata.remove(SOURCE);
        return;
    };
    let mut safe = Mapping::new();
    for key in [
        "type",
        "title",
        "status",
        "superseded_by",
        "verified",
        "stale_after",
        "generated",
    ] {
        if let Some(value) = doc.fields.get(key) {
            safe.insert(Value::String(key.to_owned()), value.clone());
        }
    }
    if safe.is_empty() {
        metadata.remove(SOURCE);
        return;
    }
    let Ok(yaml) = serde_yaml::to_string(&safe) else {
        metadata.remove(SOURCE);
        return;
    };
    let yaml_nl = if yaml.ends_with('\n') {
        yaml
    } else {
        format!("{yaml}\n")
    };
    let sanitized = Original {
        path: source.path,
        prefix: format!("---\n{yaml_nl}---\n"),
        body_sha256: source.body_sha256,
        manual: source.manual,
        synthetic: false,
        inferred: BTreeSet::new(),
        displaced_metadata: None,
        suffix: String::new(),
    };
    match serde_json::to_string(&sanitized) {
        Ok(encoded) => {
            metadata.insert(SOURCE.into(), encoded);
        }
        Err(_) => {
            metadata.remove(SOURCE);
        }
    }
}

fn restore_metadata(record: &mut MemoryRecord, source: &Original) {
    match &source.displaced_metadata {
        Some(value) => {
            record.metadata.insert(SOURCE.into(), value.clone());
        }
        None => {
            record.metadata.remove(SOURCE);
        }
    }
}

pub(super) fn inferred_relations(record: &MemoryRecord) -> BTreeSet<crate::Relation> {
    original(record).map(|s| s.inferred).unwrap_or_default()
}

/// Derived graph edges are kept beside the transport metadata. No user metadata key or explicit
/// assertion is repurposed, and native documents need no second copy of their Markdown or YAML.
pub(super) fn add_inferred_relations(
    record: &mut MemoryRecord,
    mut inferred: BTreeSet<crate::Relation>,
) -> MemoryResult<()> {
    inferred.retain(|edge| !record.relations.contains(edge));
    if inferred.is_empty() {
        return Ok(());
    }
    let mut source = original(record).unwrap_or_else(|| Original {
        path: default_path(record)
            .to_str()
            .expect("native path is ASCII")
            .to_owned(),
        prefix: String::new(),
        body_sha256: String::new(),
        manual: false,
        synthetic: true,
        inferred: BTreeSet::new(),
        displaced_metadata: record.metadata.get(SOURCE).cloned(),
        suffix: String::new(),
    });
    source.inferred.extend(inferred.iter().cloned());
    let transport = serde_json::to_string(&source)?;
    record.metadata.insert(SOURCE.into(), transport);
    record.relations.extend(inferred);
    Ok(())
}

fn remove_inferred(record: &mut MemoryRecord, source: &Original) {
    record
        .relations
        .retain(|edge| !source.inferred.contains(edge));
}

fn comparable(record: &MemoryRecord) -> MemoryRecord {
    let mut clean = record.clone();
    if let Some(source) = original(record) {
        restore_metadata(&mut clean, &source);
        remove_inferred(&mut clean, &source);
    }
    clean
}

/// Whether a retained OKF source supplied its identity solely through its relative path.
#[cfg(any(test, feature = "qdrant"))]
pub(crate) fn is_manual_concept(record: &MemoryRecord) -> bool {
    is_manual_concept_any(record)
}

/// Feature-independent check for whether a retained OKF source was manually authored.
pub(super) fn is_manual_concept_any(record: &MemoryRecord) -> bool {
    original(record).is_some_and(|source| source.manual)
}

/// Compare transferred records after projecting each retained source capsule into its published
/// document. Explicit identity, provenance, counters, metadata, Markdown and paths must match.
pub fn same_okf_record(a: &MemoryRecord, b: &MemoryRecord) -> MemoryResult<bool> {
    if a == b {
        return Ok(true);
    }
    if comparable(a) != comparable(b) {
        return Ok(false);
    }
    let path = record_path(a)?;
    if path != record_path(b)? {
        return Ok(false);
    }
    let text_a = render_record(&path, a)?;
    let text_b = render_record(&path, b)?;
    if text_a == text_b {
        return Ok(true);
    }
    let Some(mut doc_a) = document(&text_a)? else {
        return Ok(false);
    };
    let Some(mut doc_b) = document(&text_b)? else {
        return Ok(false);
    };
    let (a_body, a_links) = intact_suffix(&doc_a.fields, doc_a.body);
    let (b_body, b_links) = intact_suffix(&doc_b.fields, doc_b.body);
    if a_body != b_body || (a_links.is_empty() && b_links.is_empty()) {
        return Ok(false);
    }
    clear_generated_links(&mut doc_a.fields);
    clear_generated_links(&mut doc_b.fields);
    Ok(doc_a.fields == doc_b.fields)
}

pub(crate) fn record_path(record: &MemoryRecord) -> MemoryResult<PathBuf> {
    if let Some(source) = original(record) {
        let path = PathBuf::from(source.path);
        if !concept_path(&path)? {
            return Err(invalid("reserved or hidden OKF concept path"));
        }
        Ok(path)
    } else {
        Ok(default_path(record))
    }
}

struct Document<'a> {
    fields: Mapping,
    prefix: &'a str,
    body: &'a str,
}

fn document(text: &str) -> MemoryResult<Option<Document<'_>>> {
    if text.len() > MAX_DOCUMENT_BYTES {
        return Err(invalid("OKF document exceeds 8 MiB"));
    }
    let mut lines = text.split_inclusive('\n');
    let delimiter = |line: &str| matches!(line, "---" | "---\n" | "---\r\n");
    let Some(open) = lines.next().filter(|s| delimiter(s)) else {
        return Ok(None);
    };
    let mut offset = open.len();
    for line in lines {
        if offset - open.len() > MAX_HEADER_BYTES {
            return Err(invalid("OKF frontmatter exceeds 256 KiB"));
        }
        if delimiter(line) {
            let yaml = &text[open.len()..offset];
            // serde_yaml bounds recursion. Check expanded work before materializing an alias tree.
            if yaml.contains('&') && yaml.contains('*') {
                budget::check(yaml)?;
            }
            let fields: Mapping = serde_yaml::from_str(yaml)
                .map_err(|error| invalid(format!("invalid OKF frontmatter: {error}")))?;
            let end = offset + line.len();
            return Ok(Some(Document {
                fields,
                prefix: &text[..end],
                body: &text[end..],
            }));
        }
        offset += line.len();
    }
    Err(invalid("unclosed OKF frontmatter"))
}

pub(super) fn validate_root_metadata(prefix: &str) -> MemoryResult<()> {
    let Some(doc) = document(prefix)? else {
        return Ok(());
    };
    for key in ["okf_version", "title", "description", "license"] {
        if let Some(value) = doc.fields.get(key)
            && !matches!(value, Value::Null | Value::String(_))
            && !value.as_sequence().is_some_and(Vec::is_empty)
        {
            return Err(invalid(format!("bundle index {key} must be a string")));
        }
    }
    Ok(())
}

fn string(value: Option<&Value>) -> Option<&str> {
    value
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
}

fn items(value: Option<&Value>) -> impl Iterator<Item = &Value> {
    value.into_iter().flat_map(|value| match value {
        Value::Sequence(items) => items.as_slice(),
        _ => std::slice::from_ref(value),
    })
}

fn tags(fields: &Mapping) -> Vec<String> {
    items(fields.get("tags"))
        .filter_map(|v| string(Some(v)).map(str::to_owned))
        .collect()
}

fn generated_time(value: &Value) -> Option<DateTime<Utc>> {
    let s = value.as_str()?;
    let bytes = s.as_bytes();
    if bytes.len() < 10
        || bytes[..10].iter().enumerate().any(|(i, b)| {
            if i == 4 || i == 7 {
                *b != b'-'
            } else {
                !b.is_ascii_digit()
            }
        })
        || (bytes.len() > 10 && !matches!(bytes[10], b'T' | b't'))
    {
        return None;
    }
    DateTime::parse_from_rfc3339(s)
        .map(|d| d.to_utc())
        .ok()
        .or_else(|| {
            NaiveDate::parse_from_str(s, "%Y-%m-%d")
                .ok()?
                .and_hms_opt(0, 0, 0)
                .map(|d| d.and_utc())
        })
}

fn native_entry(fields: &Mapping) -> Option<(&Value, &Mapping)> {
    fields.iter().find_map(|(key, value)| {
        let name = key.as_str()?;
        let suffix = name.strip_prefix(EXT)?;
        if !suffix.is_empty()
            && !suffix
                .strip_prefix('-')
                .is_some_and(|s| !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit()))
        {
            return None;
        }
        let native = value.as_mapping()?;
        (string(native.get("schema")) == Some(SCHEMA)).then_some((key, native))
    })
}

fn native_fields(fields: &Mapping) -> Option<&Mapping> {
    native_entry(fields).map(|(_, m)| m)
}

fn available_key(fields: &Mapping, preferred: &str) -> String {
    if !fields.contains_key(preferred) {
        return preferred.to_string();
    }
    (1..)
        .map(|i| format!("{preferred}-{i}"))
        .find(|name| !fields.contains_key(name.as_str()))
        .expect("bounded frontmatter")
}

fn primary_source(fields: &Mapping) -> Option<&str> {
    items(fields.get("sources")).find_map(|s| string(s.get("resource")))
}

fn generation_actor(fields: &Mapping) -> Option<&str> {
    fields.get("generated").and_then(|g| string(g.get("by")))
}

/// Native records historically allow Some("") and whitespace. They are invisible in standard
/// OKF, but survive a roundtrip unless the author supplies an actual public value.
fn use_public_value(stored: &mut Option<String>, public: Option<&str>) {
    if public.is_some() || stored.as_deref().is_some_and(|s| !s.trim().is_empty()) {
        *stored = public.map(str::to_owned);
    }
}

fn decode(path: &Path, fields: &Mapping, body: &str) -> MemoryResult<MemoryRecord> {
    let mut parsed_tags = tags(fields);
    let native = native_fields(fields);
    let mut record = if let Some(properties) = native {
        if let Some(values) = fields.get("tags").and_then(Value::as_sequence) {
            // A native record may have preserved empty tag strings in its original list.
            if let Some(raw) = values.iter().map(Value::as_str).collect::<Option<Vec<_>>>() {
                parsed_tags = raw.into_iter().map(str::to_owned).collect();
            }
        }
        let mut properties = properties.clone();
        properties.remove("schema");
        properties.insert("content".into(), Value::String(body.to_string()));
        properties.insert("tags".into(), serde_yaml::to_value(&parsed_tags)?);
        let mut rec: MemoryRecord = serde_yaml::from_value(Value::Mapping(properties))
            .map_err(|e| invalid(format!("invalid {EXT}: {e}")))?;
        if rec.id.as_str().trim().is_empty()
            || rec.node_id.trim().is_empty()
            || rec.confidence.is_some_and(|c| !(0.0..=1.0).contains(&c))
        {
            return Err(invalid("invalid Artesian record identity or confidence"));
        }
        use_public_value(&mut rec.source, primary_source(fields));
        use_public_value(&mut rec.author_id, generation_actor(fields));
        if let Some(kind) = string(fields.get("type")).filter(|kind| *kind != record_type(&rec)) {
            rec.metadata.insert("okf_type".into(), kind.to_owned());
        }
        let title = string(fields.get("title"));
        if record_title(&rec).as_deref() != title {
            if let Some(title) = title {
                rec.metadata.insert("heading".into(), title.to_owned());
            } else {
                rec.metadata.remove("heading");
            }
        }
        rec
    } else {
        let path = path.to_str().ok_or_else(|| invalid("non-UTF-8 OKF path"))?;
        let id = digest(format!("okf:concept\0{path}").as_bytes());
        let mut rec = MemoryRecord::new(
            MemoryId::new(id.clone()),
            id,
            body,
            parsed_tags,
            BTreeMap::new(),
            MemoryTier::L1Atom,
        );
        rec.metadata.insert(
            "okf_type".into(),
            string(fields.get("type")).unwrap_or("Memory").to_owned(),
        );
        if let Some(title) = string(fields.get("title")) {
            rec.metadata.insert("heading".into(), title.to_owned());
        }
        let generated = fields.get("generated").unwrap_or(&Value::Null);
        rec.author_id = generation_actor(fields).map(str::to_owned);
        rec.created_at = rec
            .author_id
            .as_ref()
            .and_then(|_| generated_time(&generated["at"]))
            .unwrap_or(DateTime::UNIX_EPOCH);
        rec.source = primary_source(fields).map(str::to_owned);
        rec
    };
    match context::declared_status(fields) {
        "stable" | "draft" => record.state = MemoryState::Active,
        _ if record.state == MemoryState::Active => record.state = MemoryState::Archived,
        _ => (),
    }
    Ok(record)
}

fn intact_suffix<'a>(fields: &Mapping, body: &'a str) -> (&'a str, &'a str) {
    let Some(proof) = native_fields(fields).and_then(|native| native.get("generated_links")) else {
        return (body, "");
    };
    let len = proof
        .get("bytes")
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok());
    if let Some((content, tail)) = len
        .and_then(|n| body.len().checked_sub(n))
        .and_then(|start| body.split_at_checked(start))
        && string(proof.get("sha256")) == Some(&digest(tail.as_bytes()))
    {
        return (content, tail);
    }
    (body, "")
}

/// Link lists are derived from currently available neighbors. Their rendering is not a new claim.
fn clear_generated_links(fields: &mut Mapping) {
    let Some((key, native)) = native_entry(fields) else {
        return;
    };
    let (key, mut native) = (key.clone(), native.clone());
    if let Some(proof) = native.remove("generated_links") {
        if string(proof.get("superseded_by"))
            .is_some_and(|s| Some(s) == string(fields.get("superseded_by")))
        {
            fields.remove("superseded_by");
        }
        fields.insert(key, Value::Mapping(native));
    }
}

pub(super) fn path_fields(record: &MemoryRecord) -> MemoryResult<Vec<(String, String)>> {
    let Some(source) = original(record).filter(|s| !s.synthetic) else {
        return Ok(record
            .source
            .iter()
            .map(|s| ("references".into(), s.clone()))
            .collect());
    };
    let Some(doc) = document(&source.prefix)? else {
        return Err(invalid("missing original OKF header"));
    };
    let fields = doc.fields;
    let mut references: Vec<&str> = ["resource", "computation"]
        .into_iter()
        .filter_map(|key| string(fields.get(key)))
        .chain(
            ["executor", "attester"]
                .into_iter()
                .filter_map(|key| fields.get(key).and_then(|v| string(v.get("resource")))),
        )
        .collect();
    if let Some(primary) = record.source.as_deref().filter(|s| !s.trim().is_empty()) {
        references.extend(items(fields.get("sources")).filter_map(|s| string(s.get("resource"))));
        if !references.contains(&primary) {
            references.push(primary);
        }
    }
    let mut paths: Vec<_> = references
        .into_iter()
        .map(|s| ("references".into(), s.to_owned()))
        .collect();
    if string(fields.get("status")) == Some("deprecated")
        && let Some(target) = string(fields.get("superseded_by"))
    {
        paths.push(("superseded_by".into(), target.to_owned()));
    }
    Ok(paths)
}

pub(crate) fn parse_record(path: &Path, text: &str) -> MemoryResult<Option<MemoryRecord>> {
    if !concept_path(path)? {
        return Ok(None);
    }
    let Some(doc) = document(text)? else {
        return Ok(None);
    };
    if string(doc.fields.get("type")).is_none() {
        return Ok(None);
    }
    let manual = native_fields(&doc.fields).is_none();
    let (body, suffix) = intact_suffix(&doc.fields, doc.body);
    let mut record = decode(path, &doc.fields, body)?;
    let replacement = native_fields(&doc.fields)
        .and_then(|native| native.get("generated_links"))
        .and_then(|proof| string(proof.get("superseded_by")));
    if manual
        || original(&record).is_some()
        || path != default_path(&record)
        || canonical(&record, suffix, replacement)? != text
    {
        let source = Original {
            path: path.to_str().expect("path validated").to_string(),
            prefix: doc.prefix.to_string(),
            body_sha256: digest(body.as_bytes()),
            manual,
            synthetic: false,
            inferred: BTreeSet::new(),
            displaced_metadata: record.metadata.remove(SOURCE),
            suffix: suffix.to_owned(),
        };
        record
            .metadata
            .insert(SOURCE.into(), serde_json::to_string(&source)?);
    }
    Ok(Some(record))
}
