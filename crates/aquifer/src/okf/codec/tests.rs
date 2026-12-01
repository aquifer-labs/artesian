// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::{MemoryScope, Relation};

fn native() -> MemoryRecord {
    let mut record = MemoryRecord::new(
        MemoryId::new("source-record/with separators"),
        "node:metric",
        "# Cost\n\nA whole paragraph.\n\n## Examples\n\n```sql\nSELECT 1;\n```\n",
        vec!["a,b".into(), "true".into()],
        BTreeMap::new(),
        MemoryTier::L3Project,
    );
    record.created_at = "2024-01-02T03:04:05.123456789Z".parse().unwrap();
    record.scope = Some(MemoryScope::Task);
    record.agent_id = Some("agent".into());
    record.session_id = Some("session".into());
    record.task_id = Some("task".into());
    record.user_id = Some("user".into());
    record.project = Some("finance".into());
    record.source = Some("ledger".into());
    record.author_id = Some("team:finance".into());
    record.confidence = Some(0.625);
    record.relations = vec![Relation::new(
        "node:metric",
        "arbitrary, predicate",
        "node:source",
        "node:evidence",
    )];
    record.last_access = Some(record.created_at);
    record.useful_count = 3;
    record.access_count = 5;
    record.state = MemoryState::Retracted;
    record
        .metadata
        .insert("okf_type".into(), "Future Type".into());
    record.metadata.insert("heading".into(), "A heading".into());
    record
        .metadata
        .insert("source_path".into(), "warehouse/table.sql".into());
    record
}

#[test]
fn native_is_one_human_readable_concept_with_lossless_identity() {
    let record = native();
    let path = record_path(&record).unwrap();
    let text = render_record(&path, &record).unwrap();
    let doc = document(&text).unwrap().unwrap();
    assert_eq!(doc.fields["type"], "Future Type");
    assert_eq!(doc.fields["title"], "A heading");
    assert_eq!(doc.fields["status"], "deprecated");
    assert!(!doc.fields.contains_key("verified"));
    assert_eq!(doc.body, record.content);
    assert!(
        !doc.fields[EXT]
            .as_mapping()
            .unwrap()
            .contains_key("content")
    );
    assert_eq!(parse_record(&path, &text).unwrap(), Some(record.clone()));
    assert_eq!(record_path(&record).unwrap(), path);
}

#[test]
fn foreign_header_roundtrips_exactly_across_json_and_user_edits() {
    let path = Path::new("metrics/This metric.md");
    let source = "---\r\n# author formatting\r\ntype: Future Widget\r\ntags: 'x,y'\r\nsources: {resource: '../ledger.md', x-custom: [a, b]}\r\ngenerated: {at: 2020-07-12, by: 'team:ops'}\r\nverified: {by: 'human:a', at: 2020-07-13, x-nested: VALUE}\r\nx-new: {more: {fields: 123}}\r\n---\r\n\r\n# Nested **Markdown**[^source]\r\n\r\n[^source]: Free form";
    let record = parse_record(path, source).unwrap().unwrap();
    assert!(is_manual_concept(&record));
    assert_eq!(record_path(&record).unwrap(), path);
    assert_eq!(record.tags, ["x,y"]);
    assert_eq!(record.created_at.to_rfc3339(), "2020-07-12T00:00:00+00:00");
    assert_eq!(
        path_fields(&record).unwrap(),
        [("references".to_owned(), "../ledger.md".to_owned())]
    );
    let mut again: MemoryRecord =
        serde_json::from_slice(&serde_json::to_vec(&record).unwrap()).unwrap();
    assert_eq!(render_record(path, &again).unwrap(), source);
    again.content.push_str("\nA changed claim.\n");
    let edited = render_record(path, &again).unwrap();
    let fields = document(&edited).unwrap().unwrap().fields;
    assert!(!fields.contains_key("verified"));
    assert_eq!(fields["x-artesian-prior-verified"]["x-nested"], "VALUE");
    assert_eq!(fields["x-new"]["more"]["fields"], 123);
    assert_eq!(parse_record(path, &edited).unwrap().unwrap().id, record.id);
}

#[test]
fn manual_metadata_mutations_keep_unrecognized_fields_and_do_not_embed_original_capsule() {
    let p = Path::new("ops.md");
    let source = "---\ntype: Service\ntitle: 'Hand-written'\nx-tree: {a: [1, 2]}\nstatus: future-status\n---\nbody";
    let mut record = parse_record(p, source).unwrap().unwrap();
    assert_eq!(record.state, MemoryState::Archived);
    record.useful_count = 7;
    record.tags = vec!["new tag".to_owned()];
    record.project = Some("example".into());
    let first = render_record(p, &record).unwrap();
    assert!(!first.contains(SOURCE));
    let imported = parse_record(p, &first).unwrap().unwrap();
    assert_eq!(imported.id, record.id);
    assert_eq!(imported.useful_count, 7);
    assert_eq!(imported.project, record.project);
    assert_eq!(imported.tags, record.tags);
    assert_eq!(render_record(p, &imported).unwrap(), first);
    let doc = document(&first).unwrap().unwrap();
    assert_eq!(doc.fields["status"], "future-status");
    assert_eq!(doc.fields["x-tree"]["a"][1], 2);
}

#[test]
fn reserved_paths_invalid_headers_and_nonconcepts() {
    let minimal = "---\ntype: Unknown Kind\n---\ntext";
    for path in [
        "index.md",
        "nested/log.md",
        ".git/tools.md",
        "normal/.hidden.md",
        "image.png",
    ] {
        assert!(parse_record(Path::new(path), minimal).unwrap().is_none());
    }
    for path in [
        "/escape.md",
        "../escape.md",
        "sub/../escape.md",
        "nested\\escape.md",
    ] {
        assert!(parse_record(Path::new(path), minimal).is_err());
    }
    let p = Path::new("README.md");
    for text in [
        "ordinary Markdown",
        "---\ntitle: hello\n---\n",
        "---\ntype: null\n---\n",
        "---\ntype: ''\n---\n",
    ] {
        assert!(parse_record(p, text).unwrap().is_none());
    }
    for text in [
        "---\ntype: a\ntype: b\n---\n",
        "---\ntype: a\n",
        "---\n[invalid]\n---\n",
    ] {
        assert!(parse_record(p, text).is_err());
    }
    let a = parse_record(p, minimal).unwrap().unwrap();
    let b = parse_record(p, &minimal.replace("text", "different text"))
        .unwrap()
        .unwrap();
    assert_eq!(a.id, b.id);
    assert_ne!(
        a.id,
        parse_record(Path::new("sub/README.md"), minimal)
            .unwrap()
            .unwrap()
            .id
    );
}

#[test]
fn generated_links_are_readable_but_only_intact_suffix_is_removed() {
    let record = native();
    let p = record_path(&record).unwrap();
    let links = vec![(
        "uses [source]".to_string(),
        "/concepts/safe%20name.md".to_string(),
    )];
    let doc = render_record_with_links(&p, &record, &links).unwrap();
    assert!(doc.contains(r"\[source\]](/concepts/safe%20name.md)"));
    assert_eq!(parse_record(&p, &doc).unwrap(), Some(record));
    let amended = doc.replace("safe%20name.md", "human.md");
    let parsed = parse_record(&p, &amended).unwrap().unwrap();
    assert!(parsed.content.contains("human.md"));
    assert_eq!(render_record(&p, &parsed).unwrap(), amended);
}

#[test]
fn bounds_headers_and_alias_expansion_before_materialization() {
    let p = Path::new("doc.md");
    let bounded = "---\ntype: Note\nx-anchor: &x [one, two]\nx-reuse: *x\n---\ntext";
    assert!(parse_record(p, bounded).unwrap().is_some());
    let many = format!(
        "---\ntype: T\nx-one: &a {}\nx-more: [{}]\n---\n",
        "a".repeat(32000),
        ["*a"; 100].join(",")
    );
    assert!(parse_record(p, &many).is_err());
    let large = format!("---\ntype: T\nx: {}\n---\n", "a".repeat(MAX_HEADER_BYTES));
    assert!(parse_record(p, &large).is_err());
}

#[test]
fn scoped_manual_roundtrip_verifies_without_recursive_source_snapshots() {
    let path = Path::new("one.md");
    let bare =
        "---\ntype: Note\nx-artesian-record: {schema: future/v3, unknown: retain}\n---\ntext";
    let mut scoped = parse_record(path, bare).unwrap().unwrap();
    scoped.project = Some("scoped".into());
    scoped.id = MemoryId::new("project-scoped-id");
    let first = render_record(path, &scoped).unwrap();
    let mut next = parse_record(path, &first).unwrap().unwrap();
    assert!(!is_manual_concept(&next));
    assert!(same_okf_record(&scoped, &next).unwrap());
    assert_eq!(
        document(&first).unwrap().unwrap().fields[EXT]["unknown"],
        "retain"
    );
    for _ in 0..4 {
        let written = render_record(path, &next).unwrap();
        assert_eq!(written, first);
        assert!(!written.contains(SOURCE));
        next = parse_record(path, &written).unwrap().unwrap();
    }
    next.confidence = Some(0.1);
    assert!(!same_okf_record(&scoped, &next).unwrap());
}

#[test]
fn inferred_relations_never_rewrite_authored_pages() {
    let path = Path::new("other.md");
    let bare = "---\ntype: Note\n---\n[link](one.md)";
    let mut rec = parse_record(path, bare).unwrap().unwrap();
    let inferred = Relation::new("source", "references", "target", "source");
    add_inferred_relations(&mut rec, BTreeSet::from([inferred])).unwrap();
    assert_eq!(
        render_record_with_links(path, &rec, &[("references".into(), "/one.md".into())]).unwrap(),
        bare
    );
    rec.relations
        .push(Relation::new("source", "custom", "target", "evidence"));
    let reparsed = parse_record(path, &render_record(path, &rec).unwrap())
        .unwrap()
        .unwrap();
    assert_eq!(
        reparsed.relations,
        [Relation::new("source", "custom", "target", "evidence")]
    );
}

#[test]
fn standard_supersession_requires_one_direct_replacement_and_a_retired_source() {
    let mut rec = native();
    let path = record_path(&rec).unwrap();
    let own = ("superseded_by".to_owned(), "/new.md".to_owned());
    let foreign = ("asserts superseded_by".to_owned(), "/third.md".to_owned());
    let linked = render_record_with_links(&path, &rec, &[foreign.clone(), own.clone()]).unwrap();
    assert_eq!(
        document(&linked).unwrap().unwrap().fields["superseded_by"],
        "/new.md"
    );
    assert_eq!(parse_record(&path, &linked).unwrap().unwrap(), rec);
    for links in [
        vec![foreign],
        vec![own.clone(), ("superseded_by".into(), "/another.md".into())],
    ] {
        let text = render_record_with_links(&path, &rec, &links).unwrap();
        assert!(
            !document(&text)
                .unwrap()
                .unwrap()
                .fields
                .contains_key("superseded_by")
        );
    }
    rec.state = MemoryState::Active;
    let active = render_record_with_links(&path, &rec, &[own]).unwrap();
    assert!(
        !document(&active)
            .unwrap()
            .unwrap()
            .fields
            .contains_key("superseded_by")
    );

    for (status, projected) in [("deprecated", true), ("future", false), ("stable", false)] {
        let text = format!("---\ntype: Note\nstatus: {status}\nsuperseded_by: other.md\n---\n");
        let external = parse_record(Path::new("old.md"), &text).unwrap().unwrap();
        assert_eq!(
            path_fields(&external)
                .unwrap()
                .contains(&("superseded_by".to_owned(), "other.md".to_owned())),
            projected
        );
        assert_eq!(render_record(Path::new("old.md"), &external).unwrap(), text);
    }
}

#[test]
fn hand_edits_to_a_native_document_survive_next_exchange() {
    let rec = native();
    let p = record_path(&rec).unwrap();
    let text = render_record(&p, &rec)
        .unwrap()
        .replacen("title: A heading", "title: New human title", 1)
        .replacen("status: deprecated", "status: stable", 1)
        .replace("- a,b", "- fresh")
        .replace("A whole paragraph.", "Additional **human** detail.");
    let parsed = parse_record(&p, &text).unwrap().unwrap();
    assert_eq!(parsed.id, rec.id);
    assert_eq!(parsed.state, MemoryState::Active);
    assert!(parsed.content.contains("Additional **human** detail."));
    assert!(parsed.tags.iter().any(|tag| tag == "fresh"));
    assert_eq!(render_record(&p, &parsed).unwrap(), text);
}

#[test]
fn bookkeeping_preserves_authored_comments_crlf_and_unknown_values() {
    let path = Path::new("author.md");
    let header = "---\r\n# Keep the rationale.\r\ntype: 'Note'\r\ntitle: An  intentional  title # comment\r\nx-nested: {a: [1, 2]}\r\n";
    let source = format!("{header}---\r\ntext");
    let mut record = parse_record(path, &source).unwrap().unwrap();
    record.useful_count = 1;
    let first = render_record(path, &record).unwrap();
    assert!(first.starts_with(header));
    let mut record = parse_record(path, &first).unwrap().unwrap();
    record.useful_count = 2;
    let second = render_record(path, &record).unwrap();
    assert!(second.starts_with(header));
    assert_eq!(
        parse_record(path, &second).unwrap().unwrap().useful_count,
        2
    );
}

#[test]
fn manual_type_and_title_are_queryable_and_an_unknown_nested_extension_survives() {
    let mut record = native();
    record.tags.extend(["".to_owned(), " ".to_owned()]);
    let p = record_path(&record).unwrap();
    let first = render_record(&p, &record).unwrap();
    assert_eq!(parse_record(&p, &first).unwrap().unwrap(), record);
    let edited = first
        .replacen("type: Future Type", "type: Custom dashboard", 1)
        .replacen("title: A heading", "title: A new title", 1)
        .replacen(
            "  - subject:",
            "  - x-other-tool: {v: keep}\n    subject:",
            1,
        );
    let mut r = parse_record(&p, &edited).unwrap().unwrap();
    assert_eq!(r.metadata["okf_type"], "Custom dashboard");
    assert_eq!(r.metadata["heading"], "A new title");
    r.useful_count += 1;
    let next = render_record(&p, &r).unwrap();
    assert!(edited.contains("x-other-tool"));
    assert_eq!(
        document(&next).unwrap().unwrap().fields[EXT]["relations"][0]["x-other-tool"]["v"],
        "keep"
    );
}

#[test]
fn separate_revision_retains_relative_links_history_and_foreign_fields() {
    let path = Path::new("policies/retention.md");
    let file = "---\ntype: Policy\ntitle: Retention\nstatus: stable\ngenerated: {by: 'team:lifecycle', at: '2025-01-01'}\nverified: {by: 'human:reviewer', at: '2025-01-02', x-quality: {v: high}}\nexecutor: {resource: '../skills/run.md', x-contract: active}\nx-team: {level: 4}\n---\n\nUse [the metric](../metrics/value.md).\n";
    let source = parse_record(path, file).unwrap().unwrap();
    let mut active = source.clone();
    active.project = Some("sample".into());
    let revision = rehome_revision(
        &active,
        MemoryId::new("new-id"),
        "new-node".into(),
        &active.node_id,
    )
    .unwrap();
    let next = record_path(&revision).unwrap();
    assert_eq!(next.parent(), path.parent());
    assert_ne!(next, path);
    assert_eq!(revision.id.as_str(), "new-id");
    assert_eq!(revision.node_id, "new-node");
    assert!(revision.relations.contains(&Relation::new(
        "new-node",
        "revision_of",
        &active.node_id,
        "new-node"
    )));
    assert_eq!(revision.content, source.content);
    assert_eq!(revision.project, active.project);
    assert_eq!(okf_context(&revision, true).unwrap().trust, "unverified");
    let result = render_record_with_links(
        &next,
        &revision,
        &[("revision_of".into(), "/policies/retention.md".into())],
    )
    .unwrap();
    let front = document(&result).unwrap().unwrap();
    assert_eq!(front.fields["x-team"]["level"], 4);
    assert_eq!(
        front.fields["x-artesian-prior-verified"]["x-quality"]["v"],
        "high"
    );
    assert_eq!(front.fields["executor"]["x-contract"], "active");
    assert!(
        front
            .body
            .contains("[revision\\_of](/policies/retention.md)")
    );
    assert_eq!(
        parse_record(&next, &result).unwrap().unwrap().content,
        source.content
    );
    assert_eq!(render_record(path, &source).unwrap(), file);
}

#[test]
fn revision_fingerprint_ignores_map_presentation_and_counters_and_keeps_real_changes() {
    let path = Path::new("one.md");
    let a = "---\ntype: Note\nx-opaque: {x: 1, y: 2}\n---\ntext";
    let b = "---\n# author comment\nx-opaque: {y: 2, x: 1}\ntype: 'Note'\n---\ntext";
    let first = parse_record(path, a).unwrap().unwrap();
    let mut second = parse_record(path, b).unwrap().unwrap();
    second.access_count = 3;
    second.useful_count = 7;
    second.last_access = Some(Utc::now());
    assert_eq!(
        revision_digest(&first).unwrap(),
        revision_digest(&second).unwrap()
    );
    second.content.push_str(" edited");
    assert_ne!(
        revision_digest(&first).unwrap(),
        revision_digest(&second).unwrap()
    );
    let third = parse_record(path, &a.replace("y: 2", "y: 3"))
        .unwrap()
        .unwrap();
    assert_ne!(
        revision_digest(&first).unwrap(),
        revision_digest(&third).unwrap()
    );
}

#[test]
fn public_provenance_edits_override_the_native_snapshot_without_changing_creation_time() {
    let source = native();
    let path = record_path(&source).unwrap();
    let unedited = render_record(&path, &source).unwrap();
    let doc = document(&unedited).unwrap().unwrap();
    let mut fields = doc.fields;
    fields.insert(
        "sources".into(),
        serde_yaml::from_str("{resource: 'other.md', x-custom: [a,b]}").unwrap(),
    );
    fields.insert(
        "generated".into(),
        serde_yaml::from_str("{by: 'team:new', at: '2035-09-10', x-proof: {a: 1}}").unwrap(),
    );
    let text = render::serialize(&fields, doc.body, "").unwrap();
    let edited = parse_record(&path, &text).unwrap().unwrap();
    assert_eq!(edited.source.as_deref(), Some("other.md"));
    assert_eq!(edited.author_id.as_deref(), Some("team:new"));
    assert_eq!(edited.created_at, source.created_at);
    assert_eq!(render_record(&path, &edited).unwrap(), text);
    fields.remove("sources");
    fields.remove("generated");
    let text = render::serialize(&fields, doc.body, "").unwrap();
    let cleared = parse_record(&path, &text).unwrap().unwrap();
    assert_eq!(cleared.source, None);
    assert_eq!(cleared.author_id, None);
    assert_eq!(cleared.created_at, source.created_at);
    let mut blank = source;
    blank.source = Some(" ".to_owned());
    blank.author_id = Some(String::new());
    assert_eq!(
        parse_record(&path, &render_record(&path, &blank).unwrap()).unwrap(),
        Some(blank)
    );
}

#[test]
fn clearing_authored_provenance_keeps_history_and_does_not_restore_old_links_or_verification() {
    let p = Path::new("one.md");
    let source = "---\ntype: Policy\nsources: [{id: first, resource: 'old.md', x-other: [1,2]}, {id: second, resource: 'more.md'}]\ngenerated: {by: 'team:a', at: '2024-01-03', x-keep: yes}\nverified: {by: 'human:h', at: '2024-01-04'}\n---\ntext";
    let mut r = parse_record(p, source).unwrap().unwrap();
    r.author_id = None;
    r.source = None;
    assert_eq!(okf_context(&r, true).unwrap().trust, "unverified");
    assert!(path_fields(&r).unwrap().is_empty());
    let text = render_record(p, &r).unwrap();
    let fields = document(&text).unwrap().unwrap().fields;
    for key in ["sources", "generated", "verified"] {
        assert!(!fields.contains_key(key));
    }
    assert_eq!(fields["x-artesian-prior-sources"][0]["x-other"][1], 2);
    assert_eq!(fields["x-artesian-prior-generated"]["x-keep"], "yes");
    assert_eq!(fields["x-artesian-prior-verified"]["by"], "human:h");
    let actual = parse_record(p, &text).unwrap().unwrap();
    assert_eq!(actual.source, None);
    assert_eq!(actual.author_id, None);
    assert_eq!(okf_context(&actual, true).unwrap().trust, "unverified");
    assert!(path_fields(&actual).unwrap().is_empty());
    let mut promote = parse_record(p, source).unwrap().unwrap();
    promote.source = Some("more.md".into());
    promote.author_id = Some("team:new".into());
    let promoted = render_record(p, &promote).unwrap();
    let fields = document(&promoted).unwrap().unwrap().fields;
    assert_eq!(fields["sources"].as_sequence().unwrap().len(), 2);
    assert_eq!(fields["sources"][0]["id"], "second");
    assert_eq!(fields["sources"][1]["x-other"][1], 2);
    assert_eq!(fields["generated"]["at"], "2024-01-03");
    assert_eq!(fields["generated"]["x-keep"], "yes");
    let reloaded = parse_record(p, &promoted).unwrap().unwrap();
    assert_eq!(reloaded.source, promote.source);
    assert_eq!(reloaded.author_id, promote.author_id);
}

#[test]
fn revision_of_a_revision_has_one_direct_parent_and_keeps_third_party_statements() {
    let mut first = native();
    let foreign = Relation::new("other node", "revision_of", &first.node_id, "other writer");
    let independently_asserted =
        Relation::new(&first.node_id, "revision_of", "other family", "third party");
    first
        .relations
        .extend([foreign.clone(), independently_asserted.clone()]);
    let second =
        rehome_revision(&first, MemoryId::new("id2"), "node2".into(), &first.node_id).unwrap();
    let third = rehome_revision(
        &second,
        MemoryId::new("id3"),
        "node3".into(),
        &second.node_id,
    )
    .unwrap();
    let own: Vec<_> = third
        .relations
        .iter()
        .filter(|r| r.subject == third.node_id && r.predicate == "revision_of")
        .collect();
    assert_eq!(
        own,
        [&Relation::new("node3", "revision_of", "node2", "node3")]
    );
    assert!(third.relations.contains(&foreign));
    assert!(third.relations.contains(&independently_asserted));
    assert!(second.relations.contains(&Relation::new(
        "node2",
        "revision_of",
        &first.node_id,
        "node2"
    )));
}

#[test]
fn canonical_inference_keeps_explicit_graph_and_all_occupied_user_metadata() {
    let mut before = native();
    before
        .metadata
        .insert(SOURCE.into(), "occupied private key".into());
    before.metadata.insert(
        "artesian.okf.inferred_relations.v1".into(),
        serde_json::to_string(&before.relations).unwrap(),
    );
    let path = record_path(&before).unwrap();
    let original_markdown = render_record(&path, &before).unwrap();
    let explicit = before.relations[0].clone();
    let derived = Relation::new(
        &before.node_id,
        "references",
        "body-target",
        &before.node_id,
    );
    let mut read = before.clone();
    add_inferred_relations(
        &mut read,
        BTreeSet::from([explicit.clone(), derived.clone()]),
    )
    .unwrap();
    assert_eq!(inferred_relations(&read), BTreeSet::from([derived.clone()]));
    assert_eq!(read.relations.len(), 2);
    assert_eq!(original(&read).unwrap().prefix, "");
    let transported: MemoryRecord =
        serde_json::from_slice(&serde_json::to_vec(&read).unwrap()).unwrap();
    assert!(same_okf_record(&before, &transported).unwrap());
    assert_eq!(
        render_record(&path, &transported).unwrap(),
        original_markdown
    );
    assert_eq!(
        revision_digest(&read).unwrap(),
        revision_digest(&before).unwrap()
    );
    let linked = render_record_with_links(
        &path,
        &read,
        &[("assertion".into(), "/concepts/explicit.md".into())],
    )
    .unwrap();
    assert_eq!(parse_record(&path, &linked).unwrap(), Some(before.clone()));
    let mut changed = read;
    changed.useful_count += 1;
    let back = parse_record(&path, &render_record(&path, &changed).unwrap())
        .unwrap()
        .unwrap();
    assert_eq!(back.metadata, before.metadata);
    assert_eq!(back.relations, [explicit]);
    assert_eq!(back.useful_count, changed.useful_count);
}
