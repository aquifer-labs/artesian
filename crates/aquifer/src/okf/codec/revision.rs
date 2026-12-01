// SPDX-License-Identifier: Apache-2.0

use serde_yaml::Value;
use sha2::{Digest, Sha256};

use crate::{MemoryId, MemoryRecord, MemoryResult, Relation};

use super::{
    SOURCE, clear_generated_links, digest, document, intact_suffix, invalid, native_entry,
    original, parse_record, record_path,
    render::{assemble, native_only_header, serialize},
    render_record,
};

// YAML mapping order and presentation do not distinguish two claims. Keep sequence order and
// tags, including those on extension keys, before hashing the deterministic serialization.
fn ordered(value: Value) -> MemoryResult<Value> {
    Ok(match value {
        Value::Mapping(map) => {
            let mut rows = Vec::with_capacity(map.len());
            for (key, value) in map {
                let key = ordered(key)?;
                rows.push((serde_yaml::to_string(&key)?, key, ordered(value)?));
            }
            rows.sort_by(|a, b| a.0.cmp(&b.0));
            Value::Mapping(rows.into_iter().map(|(_, k, v)| (k, v)).collect())
        }
        Value::Sequence(items) => Value::Sequence(
            items
                .into_iter()
                .map(ordered)
                .collect::<MemoryResult<_>>()?,
        ),
        Value::Tagged(mut tagged) => {
            tagged.value = ordered(tagged.value)?;
            Value::Tagged(tagged)
        }
        other => other,
    })
}

pub(crate) fn revision_digest(record: &MemoryRecord) -> MemoryResult<String> {
    let mut snapshot = record.clone();
    snapshot.last_access = None;
    snapshot.access_count = 0;
    snapshot.useful_count = 0;
    let path = record_path(&snapshot)?;
    let text = render_record(&path, &snapshot)?;
    let doc = document(&text)?.ok_or_else(|| invalid("missing revision frontmatter"))?;
    let (body, _) = intact_suffix(&doc.fields, doc.body);
    let mut fields = doc.fields;
    clear_generated_links(&mut fields);
    let yaml = serde_yaml::to_string(&ordered(Value::Mapping(fields))?)?;
    let mut hash = Sha256::new();
    hash.update(b"artesian:okf:revision-content:v1\0");
    for part in [path.to_str().expect("codec checked path"), &yaml, body] {
        hash.update((part.len() as u64).to_be_bytes());
        hash.update(part.as_bytes());
    }
    Ok(format!("{:x}", hash.finalize()))
}

pub(crate) fn rehome_revision(
    source: &MemoryRecord,
    id: MemoryId,
    node_id: String,
    previous: &str,
) -> MemoryResult<MemoryRecord> {
    if id.as_str().trim().is_empty()
        || id == source.id
        || node_id.trim().is_empty()
        || node_id == previous
        || previous.is_empty()
    {
        return Err(invalid(
            "a revision needs a distinct new identity and a parent node",
        ));
    }
    let old_path = record_path(source)?;
    let mut next = super::comparable(source);
    next.id = id;
    next.node_id = node_id;
    next.last_access = None;
    next.access_count = 0;
    next.useful_count = 0;
    let is_self = |value: &str| value == source.node_id || value == source.id.as_str();
    // A child's only immediate parent is the preceding revision. Independently asserted
    // ancestry stays about the original subjects and endpoints.
    next.relations.retain(|edge| {
        !(edge.predicate == "revision_of"
            && is_self(&edge.subject)
            && is_self(&edge.source_node_id))
    });
    for edge in &mut next.relations {
        if edge.predicate == "revision_of" {
            continue;
        }
        for who in [
            &mut edge.subject,
            &mut edge.object,
            &mut edge.source_node_id,
        ] {
            if *who == source.node_id {
                who.clone_from(&next.node_id);
            } else if *who == source.id.as_str() {
                *who = next.id.to_string();
            }
        }
    }
    let parent = Relation::new(&next.node_id, "revision_of", previous, &next.node_id);
    if !next.relations.contains(&parent) {
        next.relations.push(parent);
    }
    let Some(mut authored) = original(source).filter(|s| !s.synthetic) else {
        return Ok(next);
    };
    // Keep references such as "../tables/orders.md" relative to their original directory.
    let leaf = format!("revision-{}", digest(next.id.as_str().as_bytes()));
    let mut sibling = old_path.with_file_name(format!("{leaf}.md"));
    if sibling == old_path {
        sibling = old_path.with_file_name(format!("{leaf}-new.md"));
    }
    authored.path = sibling.to_str().expect("sibling name is UTF-8").to_owned();
    authored.suffix.clear();
    authored.inferred.clear();
    // A verification for an existing identity cannot vouch for a new revision. Rendering moves
    // earlier events to history, preserving their independent source and extension keys.
    authored.body_sha256.clear();
    next.metadata
        .insert(SOURCE.into(), serde_json::to_string(&authored)?);
    let rendered = render_record(&sibling, &next)?;
    let doc = document(&rendered)?.ok_or_else(|| invalid("missing revision frontmatter"))?;
    let mut fields = doc.fields.clone();
    clear_generated_links(&mut fields);
    let native_key = native_entry(&fields)
        .ok_or_else(|| invalid("missing native revision identity"))?
        .0
        .clone();
    fields[&native_key]
        .as_mapping_mut()
        .expect("native record mapping")
        .insert("revision_links".into(), Value::Bool(true));
    let text = match native_only_header(doc.prefix, &doc.fields, &fields)? {
        Some(prefix) => assemble(&prefix, &next.content, "")?,
        None => serialize(&fields, &next.content, "")?,
    };
    parse_record(&sibling, &text)?.ok_or_else(|| invalid("revision did not produce an OKF concept"))
}
