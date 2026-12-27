// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, path::Path};

use serde_yaml::{Mapping, Value};

use crate::{MemoryRecord, MemoryResult, MemoryState};

use super::{
    EXT, MAX_DOCUMENT_BYTES, MAX_HEADER_BYTES, SCHEMA, available_key, concept_path, decode, digest,
    document, invalid, items, native_entry, native_fields, original, remove_inferred,
    restore_metadata, string,
};

fn properties(record: &MemoryRecord) -> MemoryResult<Mapping> {
    let Value::Mapping(mut value) = serde_yaml::to_value(record)? else {
        unreachable!("MemoryRecord serializes as a struct")
    };
    value.remove("tags");
    value.remove("content");
    value.insert("schema".into(), SCHEMA.into());
    Ok(value)
}

fn source_entry(resource: &str) -> Value {
    Value::Mapping(Mapping::from_iter([(
        "resource".into(),
        Value::String(resource.to_owned()),
    )]))
}

pub(super) fn record_type(record: &MemoryRecord) -> &str {
    record
        .metadata
        .get("okf_type")
        .map(String::as_str)
        .filter(|v| !v.trim().is_empty())
        .unwrap_or("Memory")
}

pub(super) fn record_title(record: &MemoryRecord) -> Option<String> {
    let heading = record
        .metadata
        .get("heading")
        .map(String::as_str)
        .filter(|v| !v.trim().is_empty())
        .or_else(|| {
            record
                .content
                .lines()
                .map(str::trim)
                .find(|line| !line.is_empty())
        })?;
    let title: String = heading
        .trim_start_matches('#')
        .trim_start()
        .chars()
        .take(120)
        .collect();
    (!title.is_empty()).then_some(title)
}

pub(super) fn canonical(
    record: &MemoryRecord,
    suffix: &str,
    replacement: Option<&str>,
) -> MemoryResult<String> {
    let mut fields = Mapping::new();
    fields.insert("type".into(), record_type(record).into());
    if let Some(title) = record_title(record) {
        fields.insert("title".into(), title.into());
    }
    if !record.tags.is_empty() {
        fields.insert("tags".into(), serde_yaml::to_value(&record.tags)?);
    }
    if let Some(source) = record.source.as_deref().filter(|s| !s.trim().is_empty()) {
        fields.insert(
            "sources".into(),
            Value::Sequence(vec![source_entry(source)]),
        );
    }
    if let Some(author) = record.author_id.as_deref().filter(|s| !s.trim().is_empty()) {
        fields.insert(
            "generated".into(),
            serde_yaml::to_value(BTreeMap::from([
                ("by", author.to_owned()),
                ("at", record.created_at.to_rfc3339()),
            ]))?,
        );
    }
    if record.state != MemoryState::Active {
        fields.insert("status".into(), "deprecated".into());
    }
    let mut native = properties(record)?;
    if !suffix.is_empty() {
        let mut proof = Mapping::from_iter([
            ("bytes".into(), Value::from(suffix.len())),
            ("sha256".into(), digest(suffix.as_bytes()).into()),
        ]);
        if let Some(replacement) = replacement {
            fields.insert("superseded_by".into(), replacement.into());
            proof.insert("superseded_by".into(), replacement.into());
        }
        native.insert("generated_links".into(), Value::Mapping(proof));
    }
    fields.insert(EXT.into(), Value::Mapping(native));
    serialize(&fields, &record.content, suffix)
}

pub(super) fn serialize(fields: &Mapping, body: &str, suffix: &str) -> MemoryResult<String> {
    let yaml = serde_yaml::to_string(fields)?;
    if yaml.len() > MAX_HEADER_BYTES {
        return Err(invalid("OKF frontmatter exceeds 256 KiB"));
    }
    assemble(&format!("---\n{yaml}---\n"), body, suffix)
}

pub(super) fn assemble(prefix: &str, body: &str, suffix: &str) -> MemoryResult<String> {
    let separator = if !prefix.ends_with('\n') && (!body.is_empty() || !suffix.is_empty()) {
        "\n"
    } else {
        ""
    };
    if prefix.len() + separator.len() + body.len() + suffix.len() > MAX_DOCUMENT_BYTES {
        return Err(invalid("OKF document exceeds 8 MiB"));
    }
    Ok(format!("{prefix}{separator}{body}{suffix}"))
}

/// Add or replace the final native extension when the author's YAML stayed untouched. Flow
/// mappings and other layouts fall back to normal YAML serialization after a semantic check.
pub(super) fn native_only_header(
    prefix: &str,
    before: &Mapping,
    after: &Mapping,
) -> MemoryResult<Option<String>> {
    let Some((key, native)) = native_entry(after) else {
        return Ok(None);
    };
    let same_others = before
        .iter()
        .all(|(k, v)| k == key || after.get(k) == Some(v))
        && after.keys().all(|k| k == key || before.contains_key(k));
    if !same_others {
        return Ok(None);
    }
    let close = prefix.trim_end_matches(['\r', '\n']).len() - 3;
    let mut at = close;
    if before.contains_key(key) {
        let marker = format!("{}:", key.as_str().expect("native extension key"));
        let Some(pos) = prefix[..close]
            .match_indices(&marker)
            .find_map(|(i, _)| (i > 0 && prefix.as_bytes()[i - 1] == b'\n').then_some(i))
        else {
            return Ok(None);
        };
        at = pos;
    }
    let extension = serde_yaml::to_string(&Mapping::from_iter([(
        key.clone(),
        Value::Mapping(native.clone()),
    )]))?;
    let extension = if prefix.starts_with("---\r\n") {
        extension.replace('\n', "\r\n")
    } else {
        extension
    };
    let candidate = format!("{}{}{}", &prefix[..at], extension, &prefix[close..]);
    if document(&candidate)
        .ok()
        .flatten()
        .is_some_and(|doc| doc.fields == *after)
    {
        Ok(Some(candidate))
    } else {
        Ok(None)
    }
}

fn link_section(links: &[(String, String)]) -> MemoryResult<String> {
    let mut suffix = String::new();
    if !links.is_empty() {
        suffix.push_str("\n\n## Related concepts\n");
        for (predicate, target) in links {
            if !target.starts_with('/')
                || target.starts_with("//")
                || target
                    .chars()
                    .any(|c| c.is_control() || c.is_whitespace() || "<>()\\\"".contains(c))
            {
                return Err(invalid("expected a root-relative escaped OKF link target"));
            }
            suffix.push_str("\n- [");
            for c in predicate.chars() {
                if c.is_ascii_punctuation() {
                    suffix.push('\\');
                }
                suffix.push(if c.is_control() { ' ' } else { c });
            }
            suffix.push_str("](");
            suffix.push_str(target);
            suffix.push(')');
            if suffix.len() > MAX_DOCUMENT_BYTES {
                return Err(invalid("generated OKF links exceed document limit"));
            }
        }
        suffix.push('\n');
    }
    Ok(suffix)
}

fn replacement_path<'a>(links: &'a [(String, String)], record: &MemoryRecord) -> Option<&'a str> {
    let mut targets = links
        .iter()
        .filter(|(predicate, _)| predicate == "superseded_by")
        .map(|(_, target)| target.as_str());
    targets
        .next()
        .filter(|_| targets.next().is_none() && record.state != MemoryState::Active)
}

pub(crate) fn render_record(path: &Path, record: &MemoryRecord) -> MemoryResult<String> {
    render_record_with_links(path, record, &[])
}

#[cfg(feature = "qdrant")]
pub(crate) fn render_record_for_export(path: &Path, record: &MemoryRecord) -> MemoryResult<String> {
    // M-14: Enforce export-time annotation stripping and extension validation only on external
    // export/delivery boundaries, leaving trusted local OKF persistence free to mutate existing
    // annotated records.
    crate::v2_ext::validate_v2_ext_for_export(&record.metadata)?;
    render_record_with_links(path, record, &[])
}

pub(crate) fn render_record_with_links(
    path: &Path,
    record: &MemoryRecord,
    links: &[(String, String)],
) -> MemoryResult<String> {
    if record.content.len() > MAX_DOCUMENT_BYTES {
        return Err(invalid("OKF document exceeds 8 MiB"));
    }
    if !concept_path(path)? {
        return Err(invalid("reserved or hidden OKF concept path"));
    }
    let source = original(record);
    let Some(source) = source.filter(|s| !s.synthetic) else {
        let clean;
        let record = if record.metadata.contains_key(super::SOURCE) {
            clean = super::comparable(record);
            &clean
        } else {
            record
        };
        let suffix = link_section(links)?;
        let replacement = replacement_path(links, record);
        return canonical(record, &suffix, replacement);
    };
    let authored = render_authored(record, &source)?;
    if links.is_empty() {
        return Ok(authored);
    }
    let doc = document(&authored)?.ok_or_else(|| invalid("missing authored header"))?;
    let Some((key, native)) = native_entry(&doc.fields) else {
        return Ok(authored);
    };
    if native.get("revision_links").and_then(Value::as_bool) != Some(true) {
        return Ok(authored);
    }
    let (body, _) = super::intact_suffix(&doc.fields, doc.body);
    let mut fields = doc.fields.clone();
    let mut properties = native.clone();
    let suffix = link_section(links)?;
    let mut proof = Mapping::from_iter([
        ("bytes".into(), Value::from(suffix.len())),
        ("sha256".into(), digest(suffix.as_bytes()).into()),
    ]);
    if let Some(target) = replacement_path(links, record) {
        fields.insert("superseded_by".into(), target.into());
        proof.insert("superseded_by".into(), target.into());
    }
    properties.insert("generated_links".into(), Value::Mapping(proof));
    fields.insert(key.clone(), Value::Mapping(properties));
    if let Some(prefix) = native_only_header(doc.prefix, &doc.fields, &fields)? {
        return assemble(&prefix, body, &suffix);
    }
    serialize(&fields, body, &suffix)
}

fn archive_family(fields: &mut Mapping, key: &str, history_key: &str) {
    if let Some(value) = fields.remove(key) {
        let name = available_key(fields, history_key);
        fields.insert(name.into(), value);
    }
}

fn render_authored(record: &MemoryRecord, source: &super::Original) -> MemoryResult<String> {
    let doc = document(&source.prefix)?.ok_or_else(|| invalid("missing original OKF header"))?;
    if !doc.body.is_empty() || string(doc.fields.get("type")).is_none() {
        return Err(invalid("invalid original OKF header"));
    }
    let base = decode(Path::new(&source.path), &doc.fields, &record.content)?;
    let mut updated = record.clone();
    restore_metadata(&mut updated, source);
    remove_inferred(&mut updated, source);
    let content_changed = source.body_sha256 != digest(record.content.as_bytes());
    if base == updated && !(content_changed && doc.fields.contains_key("verified")) {
        return assemble(&source.prefix, &record.content, &source.suffix);
    }
    let mut fields = doc.fields.clone();
    if base.metadata.get("okf_type") != updated.metadata.get("okf_type") {
        fields.insert("type".into(), record_type(&updated).into());
    }
    if base.metadata.get("heading") != updated.metadata.get("heading") {
        if let Some(title) = updated.metadata.get("heading") {
            fields.insert("title".into(), title.as_str().into());
        } else {
            fields.remove("title");
        }
    }
    if base.tags != updated.tags {
        fields.insert("tags".into(), serde_yaml::to_value(&updated.tags)?);
    }
    if base.state != updated.state {
        fields.insert(
            "status".into(),
            if updated.state == MemoryState::Active {
                "stable"
            } else {
                "deprecated"
            }
            .into(),
        );
    }
    if base.source != updated.source {
        if let Some(resource) = updated.source.as_deref().filter(|s| !s.trim().is_empty()) {
            let mut sources: Vec<Value> = items(fields.get("sources")).cloned().collect();
            // Keep citation IDs, nested keys and secondary evidence attached to the right source.
            let primary = sources
                .iter()
                .position(|v| string(v.get("resource")) == Some(resource))
                .map(|i| sources.remove(i))
                .unwrap_or_else(|| source_entry(resource));
            sources.insert(0, primary);
            fields.insert("sources".into(), Value::Sequence(sources));
        } else {
            archive_family(&mut fields, "sources", "x-artesian-prior-sources");
        }
    }
    let actor_changed = base.author_id != updated.author_id;
    if actor_changed {
        if let Some(actor) = updated
            .author_id
            .as_deref()
            .filter(|s| !s.trim().is_empty())
        {
            let mut generated = fields
                .get("generated")
                .and_then(Value::as_mapping)
                .cloned()
                .unwrap_or_default();
            if fields.get("generated").is_some_and(|g| !g.is_mapping()) {
                archive_family(&mut fields, "generated", "x-artesian-prior-generated");
            }
            generated.insert("by".into(), actor.into());
            fields.insert("generated".into(), Value::Mapping(generated));
        } else {
            archive_family(&mut fields, "generated", "x-artesian-prior-generated");
        }
    }
    // Changing the writer or removing a generation cutoff does not reverify the claim.
    if content_changed || actor_changed {
        archive_family(&mut fields, "verified", "x-artesian-prior-verified");
    }
    let old = properties(&base)?;
    let new = properties(&updated)?;
    if old != new {
        let key = native_entry(&fields)
            .map(|(k, _)| k.clone())
            .unwrap_or_else(|| available_key(&fields, EXT).into());
        let mut merged = native_fields(&fields).cloned().unwrap_or_default();
        for key in old.keys() {
            if !new.contains_key(key) {
                merged.remove(key);
            }
        }
        if merged.is_empty() {
            merged.extend(new);
        } else {
            for (k, v) in new {
                if old.get(&k) != Some(&v) {
                    merged.insert(k, v);
                }
            }
        }
        fields.insert(key, Value::Mapping(merged));
    }
    if let Some(prefix) = native_only_header(&source.prefix, &doc.fields, &fields)? {
        return assemble(&prefix, &record.content, &source.suffix);
    }
    serialize(&fields, &record.content, &source.suffix)
}
