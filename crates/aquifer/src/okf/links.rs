// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};

use percent_encoding::{AsciiSet, NON_ALPHANUMERIC, percent_decode_str, utf8_percent_encode};
use pulldown_cmark::{Event, Parser, Tag};

use super::codec::{add_inferred_relations, inferred_relations, path_fields, record_path};
use crate::{MemoryId, MemoryRecord, MemoryResult, Relation};

const PATH_CHARS: &AsciiSet = &NON_ALPHANUMERIC
    .remove(b'-')
    .remove(b'.')
    .remove(b'_')
    .remove(b'~')
    .remove(b'/');

/// Resolve an OKF URI reference against known concept paths only. Never fetch the target.
pub(super) fn local_target(source: &Path, reference: &str) -> Option<PathBuf> {
    let path = reference.split(['#', '?']).next()?;
    if path.is_empty() || path.starts_with("//") || path.split('/').next()?.contains(':') {
        return None;
    }
    let decoded = percent_decode_str(path).decode_utf8().ok()?;
    if decoded.contains(['\\', '\0'])
        || decoded.starts_with("//")
        || decoded
            .split('/')
            .next()
            .is_some_and(|segment| segment.contains(':'))
        || decoded.chars().any(char::is_control)
    {
        return None;
    }
    let mut resolved = if path.starts_with('/') {
        PathBuf::new()
    } else {
        source.parent()?.to_owned()
    };
    for part in decoded.split('/') {
        match part {
            "" | "." => (),
            ".." if !resolved.pop() => return None,
            ".." => (),
            segment => resolved.push(segment),
        }
    }
    Some(resolved)
}

/// Resolve an OKF URI reference with RFC 3986 lexical containment AND reject any symlink
/// component or canonical target escaping `root`.
pub(super) fn local_target_contained(
    root: &Path,
    source: &Path,
    reference: &str,
) -> MemoryResult<Option<PathBuf>> {
    let Some(resolved) = local_target(source, reference) else {
        return Ok(None);
    };
    let mut probe = root.to_path_buf();
    for component in resolved.components() {
        probe.push(component.as_os_str());
        match std::fs::symlink_metadata(&probe) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(crate::MemoryError::InvalidFile(format!(
                    "symlink rejected inside OKF bundle: {}",
                    resolved.display()
                )));
            }
            Ok(_) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => break,
            Err(err) => return Err(err.into()),
        }
    }
    if probe.exists() {
        let canonical_root = std::fs::canonicalize(root)?;
        let canonical_target = std::fs::canonicalize(&probe)?;
        if !canonical_target.starts_with(&canonical_root) {
            return Err(crate::MemoryError::InvalidFile(format!(
                "resolved OKF path escapes bundle root: {}",
                resolved.display()
            )));
        }
    }
    Ok(Some(resolved))
}

type LinkedTargets = BTreeMap<MemoryId, Vec<(String, String)>>;

pub(super) fn may_reference(writer: &MemoryRecord, target: &MemoryRecord) -> bool {
    (writer.project == target.project
        || target.project.is_none()
        || target.project.as_deref() == Some(crate::SHARED_PROJECT))
        && (target.user_id.is_none() || writer.user_id == target.user_id)
        && (target.agent_id.is_none() || writer.agent_id == target.agent_id)
        && (target.session_id.is_none() || writer.session_id == target.session_id)
        && (target.task_id.is_none() || writer.task_id == target.task_id)
        && (target.scope.is_none()
            || target.scope == Some(crate::MemoryScope::Shared)
            || writer.scope == target.scope)
}

#[derive(Default)]
struct NodeIndex<'a> {
    logical: BTreeMap<(Option<&'a str>, &'a str), Option<&'a MemoryRecord>>,
    by_id: BTreeMap<&'a str, &'a MemoryRecord>,
}

fn unique_nodes(records: &[MemoryRecord]) -> NodeIndex<'_> {
    let mut nodes = NodeIndex::default();
    for target in records {
        nodes.by_id.insert(target.id.as_str(), target);
        nodes
            .logical
            .entry((target.project.as_deref(), target.node_id.as_str()))
            .and_modify(|v| *v = None)
            .or_insert(Some(target));
    }
    nodes
}

// A portable logical reference must identify one visible document, including shared concepts.
fn resolve_node<'a>(
    nodes: &NodeIndex<'a>,
    writer: &MemoryRecord,
    key: &str,
) -> Option<&'a MemoryRecord> {
    let shared = Some(crate::SHARED_PROJECT);
    let project = writer.project.as_deref().filter(|p| Some(*p) != shared);
    let candidates = project.into_iter().map(Some).chain([shared, None]);
    let mut found = None;
    for candidate in candidates {
        if let Some(record) = nodes.logical.get(&(candidate, key)) {
            let record = (*record)?;
            if may_reference(writer, record) && found.replace(record).is_some() {
                return None;
            }
        }
    }
    found
}

fn resolve_edge<'a>(
    nodes: &NodeIndex<'a>,
    writer: &MemoryRecord,
    edge: &Relation,
) -> Option<&'a MemoryRecord> {
    if edge.predicate == "revision_of"
        && edge.subject == writer.node_id
        && let Some(id) = writer.metadata.get(super::REVISION_PARENT_ID)
    {
        return nodes
            .by_id
            .get(id.as_str())
            .copied()
            .filter(|target| target.node_id == edge.object && may_reference(writer, target));
    }
    resolve_node(nodes, writer, &edge.object)
}

pub(super) fn linked_neighbors(
    records: &[MemoryRecord],
    origin: &MemoryRecord,
    hops: usize,
) -> MemoryResult<Vec<MemoryRecord>> {
    use crate::graph::{GRAPH_EXPANSION_LIMIT, MAX_GRAPH_HOPS, neighbor_node_ids};
    let nodes = unique_nodes(records);
    let mut seen = BTreeSet::from([origin.id.clone()]);
    let mut frontier = vec![origin];
    let mut found = Vec::new();
    for _ in 0..hops.min(MAX_GRAPH_HOPS) {
        let mut next = Vec::new();
        for from in frontier {
            for edge in &from.relations {
                if let Some(target) = resolve_edge(&nodes, from, edge)
                    && seen.insert(target.id.clone())
                {
                    found.push(target.clone());
                    if found.len() == GRAPH_EXPANSION_LIMIT {
                        return Ok(found);
                    }
                    next.push(target);
                }
            }
        }
        if next.is_empty() {
            break;
        }
        frontier = next;
    }
    for key in neighbor_node_ids(records, &origin.node_id, hops) {
        if let Some(target) = resolve_node(&nodes, origin, &key)
            && seen.insert(target.id.clone())
        {
            found.push(target.clone());
            if found.len() == GRAPH_EXPANSION_LIMIT {
                break;
            }
        }
    }
    Ok(found)
}

fn document_targets(
    record: &MemoryRecord,
    source: &Path,
) -> MemoryResult<BTreeSet<(String, PathBuf)>> {
    let mut found: BTreeSet<_> = path_fields(record)?
        .into_iter()
        .filter_map(|(predicate, uri)| Some((predicate, local_target(source, &uri)?)))
        .collect();
    if record.content.contains('[') {
        for event in Parser::new(&record.content) {
            if let Event::Start(Tag::Link { dest_url, .. }) = event
                && let Some(path) = local_target(source, &dest_url)
            {
                found.insert(("references".into(), path));
            }
        }
    }
    Ok(found)
}

pub(super) fn resolved_links(records: &[MemoryRecord]) -> MemoryResult<LinkedTargets> {
    // The logical node may have several revisions. Only link when it identifies one document.
    let nodes = unique_nodes(records);
    let mut links = BTreeMap::new();
    for writer in records {
        if writer.relations.is_empty() {
            continue;
        }
        let mut targets = BTreeSet::new();
        let inferred = inferred_relations(writer);
        let explicit = writer
            .relations
            .iter()
            .filter(|edge| !inferred.contains(edge));
        let declared = if explicit.clone().any(|edge| edge.predicate == "references") {
            document_targets(writer, &record_path(writer)?)?
        } else {
            BTreeSet::new()
        };
        for edge in explicit {
            let Some(target) = resolve_edge(&nodes, writer, edge) else {
                continue;
            };
            if writer.id != target.id {
                let path = record_path(target)?;
                if declared.contains(&(edge.predicate.clone(), path.clone())) {
                    continue;
                }
                let encoded =
                    utf8_percent_encode(path.to_str().expect("codec validates UTF-8"), PATH_CHARS);
                let label = if edge.predicate == "superseded_by"
                    && edge.subject != writer.node_id
                    && edge.subject != writer.id.as_str()
                {
                    "asserts superseded_by"
                } else {
                    &edge.predicate
                };
                targets.insert((label.to_owned(), format!("/{encoded}")));
            }
        }
        if !targets.is_empty() {
            links.insert(writer.id.clone(), targets.into_iter().collect());
        }
    }
    Ok(links)
}

pub(super) fn link_concepts(records: &mut [MemoryRecord]) -> MemoryResult<()> {
    let paths = records
        .iter()
        .map(record_path)
        .collect::<MemoryResult<Vec<_>>>()?;
    let targets: BTreeMap<_, _> = paths.iter().enumerate().map(|(i, p)| (p, i)).collect();
    for i in 0..records.len() {
        let record = &records[i];
        let mut new_edges = BTreeSet::new();
        for (predicate, target) in document_targets(record, &paths[i])? {
            let Some(&j) = targets.get(&target) else {
                continue;
            };
            if i != j && may_reference(record, &records[j]) {
                let edge = Relation::new(
                    &record.node_id,
                    predicate,
                    &records[j].node_id,
                    &record.node_id,
                );
                if !record.relations.contains(&edge) {
                    new_edges.insert(edge);
                }
            }
        }
        if !new_edges.is_empty() {
            add_inferred_relations(&mut records[i], new_edges)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::okf::codec::parse_record;

    #[test]
    fn relative_and_root_references_resolve_inside_bundle_only() {
        let src = Path::new("one/nested/source.md");
        for (reference, expected) in [
            ("../Space%20%23.md#heading", Some("one/Space #.md")),
            ("/Root.md", Some("Root.md")),
            ("../../Root.md", Some("Root.md")),
            ("../../../external.md", None),
            ("../%2E%2E/%2E%2E/private.md", None),
            ("file:///tmp/other.md", None),
            ("file%3A///tmp/other.md", None),
            ("%2F%2Fsome-host/share.md", None),
            ("safe%00.md", None),
            ("https://example.org/doc.md", None),
            ("//some-host/share.md", None),
            ("#heading", None),
        ] {
            assert_eq!(
                local_target(src, reference).as_deref(),
                expected.map(Path::new)
            );
        }
    }

    #[test]
    fn graph_follows_markdown_and_path_fields_and_keeps_scope() {
        fn page(path: &str, doc: &str) -> MemoryRecord {
            parse_record(Path::new(path), doc).unwrap().unwrap()
        }
        let mut records = vec![
            page(
                "nested/a.md",
                "---\ntype: Note\nsources: {resource: /d.md}\n---\n[one][b] [two](/c.md) [broken](missing.md)\n\n[b]: ../b%20file.md\n\n`[code](/e.md)` [foreign](/f.md)",
            ),
            page("b file.md", "---\ntype: Example\n---\nB"),
            page("c.md", "---\ntype: Example\n---\nC"),
            page("d.md", "---\ntype: Example\n---\nD"),
            page("e.md", "---\ntype: Example\n---\nE"),
            page("f.md", "---\ntype: Example\n---\nF"),
        ];
        records[5].project = Some("separate".into());
        records[0].project = Some("manuals".into());
        records[2].project = Some(crate::SHARED_PROJECT.into());
        link_concepts(&mut records).unwrap();
        let expected = records[1..4]
            .iter()
            .map(|r| &r.node_id)
            .collect::<BTreeSet<_>>();
        let got = records[0]
            .relations
            .iter()
            .map(|r| &r.object)
            .collect::<BTreeSet<_>>();
        assert_eq!(got, expected);
        let outgoing = resolved_links(&records).unwrap();
        // The text and header already express these links.
        assert!(!outgoing.contains_key(&records[0].id));
    }

    #[tokio::test]
    async fn stored_markdown_and_source_expand_without_rewriting_or_duplicating_links() {
        use crate::{MemoryBackend, MemoryQuery, OkfBackend, StoreMemory};
        use artesian_test_support::TempDir;
        use std::fs;

        let temp = TempDir::new("okf-native-backlinks");
        let copy = TempDir::new("okf-native-backlinks-copy");
        let backend = OkfBackend::new(temp.path());
        for path in ["handbook.md", "citation.md", "redundant.md", "typed.md"] {
            fs::write(
                temp.join(path),
                format!("---\ntype: Note\n---\nPublic {path}"),
            )
            .unwrap();
        }
        let public = backend.records().unwrap();
        let node = |path: &str| {
            public
                .iter()
                .find(|r| record_path(r).unwrap() == Path::new(path))
                .unwrap()
                .node_id
                .clone()
        };
        let mut restricted = StoreMemory::atom("private to a different person");
        restricted.user_id = Some("other-person".into());
        restricted.project = Some("work".into());
        let restricted = backend.store(restricted).await.unwrap();
        let forbidden = record_path(&restricted).unwrap();
        let mut input = StoreMemory::atom(format!(
            "Use the [handbook](/handbook.md), [reference](/redundant.md) and [unavailable](/{})",
            forbidden.display()
        ));
        input.node_id = Some("decision".into());
        input.source = Some("/citation.md".into());
        input.project = Some("work".into());
        input.user_id = Some("owner".into());
        input.metadata.insert(
            "artesian.okf.inferred_relations.v1".into(),
            "custom operator metadata".into(),
        );
        for (predicate, path) in [("uses", "typed.md"), ("references", "redundant.md")] {
            input
                .relations
                .push(Relation::new("decision", predicate, node(path), "decision"));
        }
        input
            .relations
            .push(Relation::new("decision", "calls", "later", "decision"));
        let plain = backend.store(input.clone()).await.unwrap();
        let file = record_path(&plain).unwrap();
        let before = fs::read_to_string(temp.join(&file)).unwrap();
        let modified = fs::metadata(temp.join(&file)).unwrap().modified().unwrap();
        let hits = backend
            .find(MemoryQuery::new("handbook").with_project("work"))
            .await
            .unwrap();
        let read = &hits
            .iter()
            .find(|hit| hit.record.id == plain.id)
            .unwrap()
            .record;
        assert!(
            !read
                .metadata
                .get(super::super::codec::SOURCE)
                .is_some_and(|raw| raw.contains("x-artesian-record")
                    || raw.contains("annotations")
                    || raw.contains("displaced_metadata")
                    || raw.contains("custom operator metadata")),
            "N-03: default recall must sanitize artesian.okf.original.v1"
        );
        let full = backend.get_node(&plain.node_id).await.unwrap().unwrap();
        assert!(super::super::same_okf_record(&full, &plain).unwrap());
        assert_eq!(read.relations.len(), 5);
        assert!(
            read.relations
                .iter()
                .all(|edge| edge.object != restricted.node_id)
        );
        let reached = backend.neighbors_for_record(read, 1).await.unwrap();
        assert_eq!(
            reached.iter().map(|r| &r.id).collect::<BTreeSet<_>>(),
            public.iter().map(|r| &r.id).collect()
        );
        assert_eq!(
            fs::metadata(temp.join(&file)).unwrap().modified().unwrap(),
            modified
        );
        let body = before.split_once("\n---\n").unwrap().1;
        assert_eq!(body.matches("](/handbook.md)").count(), 1);
        assert_eq!(body.matches("](/redundant.md)").count(), 1);
        assert!(!body.contains("](/citation.md)") && body.contains("](/typed.md)"));

        // An external vector record still has the original explicit triples.
        assert_eq!(backend.store(input).await.unwrap(), plain);
        assert_eq!(
            backend
                .write_records(std::slice::from_ref(&plain), false)
                .unwrap()
                .unchanged,
            1
        );
        assert_eq!(fs::read_to_string(temp.join(&file)).unwrap(), before);
        let all = backend.records().unwrap();
        let fresh = OkfBackend::new(copy.path());
        assert_eq!(fresh.write_records(&all, false).unwrap().written, all.len());
        assert_eq!(fs::read_to_string(copy.join(&file)).unwrap(), before);
        assert_eq!(
            fresh.write_records(&all, false).unwrap().unchanged,
            all.len()
        );
        let mut later = StoreMemory::atom("Available later");
        later.node_id = Some("later".into());
        later.user_id = Some("owner".into());
        later.project = Some("work".into());
        let target = record_path(&backend.store(later).await.unwrap()).unwrap();
        let refreshed = fs::read_to_string(temp.join(file)).unwrap();
        assert!(refreshed.contains(&format!("](/{})", target.display())));
    }

    #[test]
    fn revision_links_use_the_selected_version_of_a_repeated_logical_node() {
        let mut rows: Vec<_> = ["first.md", "second.md", "revision.md"]
            .map(|path| {
                parse_record(Path::new(path), "---\ntype: Decision\n---\nbody")
                    .unwrap()
                    .unwrap()
            })
            .into();
        rows[0].node_id = "decision".into();
        rows[1].node_id = "decision".into();
        rows[2].node_id = "revision".into();
        rows[2].relations.push(Relation::new(
            "revision",
            "revision_of",
            "decision",
            "revision",
        ));
        let selected = rows[1].id.clone();
        rows[2].metadata.insert(
            super::super::REVISION_PARENT_ID.into(),
            selected.to_string(),
        );
        assert_eq!(
            resolved_links(&rows).unwrap()[&rows[2].id],
            [("revision_of".into(), "/second.md".into())]
        );
        let neighbors = linked_neighbors(&rows, &rows[2], 1).unwrap();
        assert_eq!(neighbors.len(), 1);
        assert_eq!(neighbors[0].id, selected);
        rows[1].project = Some("another-project".into());
        assert!(!resolved_links(&rows).unwrap().contains_key(&rows[2].id));
    }
}
