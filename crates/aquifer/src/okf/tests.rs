// SPDX-License-Identifier: Apache-2.0

use super::*;
use artesian_test_support::TempDir;
use std::fs;

fn page(root: &Path, file: &str, text: &str) {
    let path = root.join(file);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, text).unwrap();
}

fn atom(name: &str, project: &str) -> StoreMemory {
    let mut m = StoreMemory::atom(format!("Architecture for {name}"));
    m.node_id = Some(name.into());
    m.project = Some(project.into());
    m.author_id = Some("writer".into());
    m.user_id = Some("person".into());
    m.confidence = Some(0.625);
    m.metadata.insert("source-key".into(), "preserved".into());
    m.tags = vec!["architecture".into()];
    m
}

#[tokio::test]
async fn store_recall_and_graph_keep_tenancy_and_identity() {
    let temp = TempDir::new("okf-native");
    let backend = OkfBackend::new(temp.path());
    let right = backend.store(atom("resolver", "blue")).await.unwrap();
    let mut left = atom("router", "blue");
    left.relations
        .push(Relation::new("router", "calls", "resolver", "router"));
    let first = backend.store(left.clone()).await.unwrap();
    assert_eq!(first, backend.store(left.clone()).await.unwrap());
    let hidden = backend.store(atom("resolver", "red")).await.unwrap();
    assert_ne!(right.id, hidden.id);
    let mut query = MemoryQuery::new("Architecture").with_project("blue");
    query.user_id = Some("person".into());
    query.tags.push("architecture".into());
    let hits = backend.find(query).await.unwrap();
    assert_eq!(hits.len(), 2);
    assert!(
        hits.iter()
            .all(|h| h.record.project.as_deref() == Some("blue"))
    );
    assert_eq!(
        backend.get_node(first.id.as_str()).await.unwrap(),
        Some(first.clone())
    );
    assert!(backend.get_node("resolver").await.is_err());
    let neighbors = backend.neighbors(first.id.as_str(), 1).await.unwrap();
    assert!(
        neighbors
            .iter()
            .all(|r| r.project.as_deref() == Some("blue"))
    );
    assert!(neighbors.iter().any(|r| r.id == right.id));
    assert_eq!(first.author_id.as_deref(), Some("writer"));
    let md = fs::read_to_string(temp.join(codec::record_path(&first).unwrap())).unwrap();
    assert!(md.contains("resolver") && md.contains(".md)"));
    left.metadata
        .insert("source-key".into(), "divergent".into());
    assert!(backend.store(left).await.is_err());
    assert_eq!(backend.projects().await.unwrap(), vec!["blue", "red"]);

    // P1 #13: scan_scoped_records returns >10 records without silent default limit 10.
    for i in 0..12 {
        backend
            .store(atom(&format!("scan-{i:02}"), "blue"))
            .await
            .unwrap();
    }
    let scan_query = MemoryQuery::new("").with_project("blue");
    let scanned = backend.scan_scoped_records(scan_query, 4).await.unwrap();
    assert_eq!(scanned.len(), 14);
    assert!(scanned.iter().all(|r| r.project.as_deref() == Some("blue")));
    assert!(scanned.iter().all(|r| r.access_count == 0));

    // P0 #2: neighbors_scoped excludes foreign nodes before traversal.
    let mut scoped_q = MemoryQuery::new("").with_project("blue");
    scoped_q.user_id = Some("person".into());
    let scoped_neighbors = backend
        .neighbors_scoped(&first, 2, &scoped_q)
        .await
        .unwrap();
    assert!(
        scoped_neighbors
            .iter()
            .all(|r| r.project.as_deref() == Some("blue"))
    );
}

#[test]
fn handwritten_concepts_preserve_bytes_assets_index_and_unknown_fields() {
    let fixture = TempDir::new("okf-foreign");
    let dest = TempDir::new("okf-target");
    let original = "---\r\ntype: custom.playbook\r\ntitle: 'Manual title'\r\nunknown: {nested: [1, two]} # keep\r\n---\r\n\r\nHand-authored text.\r\n";
    page(fixture.path(), "team/play.md", original);
    page(fixture.path(), "README.md", "Untyped instructions");
    page(
        fixture.path(),
        ".private/ignore.md",
        "---\ntype: secret\n---\nsecret",
    );
    page(
        fixture.path(),
        "team/log.md",
        "---\ntype: note\n---\nreserved",
    );
    let manual_index = "---\nokf_version: \"0.3\"\nowner: {team: data}\ncustom-marker: '<!-- artesian:concepts begin -->'\n---\n\n# Reviewed by humans\n";
    page(dest.path(), "index.md", manual_index);
    page(dest.path(), "assets/chart.txt", "owned asset");
    let rows = OkfBackend::new(fixture.path()).records().unwrap();
    assert_eq!(rows.len(), 1);
    let backend = OkfBackend::new(dest.path());
    backend.initialize().unwrap();
    assert_eq!(
        fs::read_to_string(dest.join("index.md")).unwrap(),
        manual_index
    );
    let preview = backend.write_records(&rows, true).unwrap();
    assert_eq!(preview.written, 1);
    assert!(!dest.join("team/play.md").exists());
    let result = backend.write_records(&rows, false).unwrap();
    assert_eq!((result.written, result.unchanged), (1, 0));
    assert_eq!(
        fs::read_to_string(dest.join("team/play.md")).unwrap(),
        original
    );
    assert_eq!(
        fs::read_to_string(dest.join("assets/chart.txt")).unwrap(),
        "owned asset"
    );
    let index = fs::read_to_string(dest.join("index.md")).unwrap();
    assert!(index.starts_with(manual_index) && index.contains("[Manual title](team/play.md)"));
    let again = backend.write_records(&rows, false).unwrap();
    assert_eq!((again.written, again.unchanged), (0, 1));
    assert_eq!(fs::read_to_string(dest.join("index.md")).unwrap(), index);
    assert_eq!(backend.records().unwrap(), rows);
}

#[tokio::test]
async fn conflicts_preflight_whole_batch_and_telemetry_does_not_dirty_git() {
    let dir = TempDir::new("okf-preflight");
    let backend = OkfBackend::new(dir.path());
    let row = backend.store(atom("first", "p")).await.unwrap();
    let native = codec::record_path(&row).unwrap();
    let before = fs::read(dir.join(&native)).unwrap();
    let mut changed = row.clone();
    changed.useful_count += 1;
    changed.last_access = Some(Utc::now());
    assert_eq!(
        backend.write_records(&[changed], false).unwrap().unchanged,
        1
    );
    assert_eq!(fs::read(dir.join(&native)).unwrap(), before);
    let mut conflict = row.clone();
    conflict.content = "local divergence".into();
    let new = as_record(
        StoreMemory::atom("another"),
        MemoryId::new("opaque/id"),
        None,
    )
    .unwrap();
    let result = backend
        .write_records(&[new.clone(), conflict], false)
        .unwrap();
    assert_eq!((result.written, result.conflicts.len()), (0, 1));
    assert!(!dir.join(codec::record_path(&new).unwrap()).exists());
    assert_eq!(fs::read(dir.join(native)).unwrap(), before);
    fs::remove_file(dir.join("index.md")).unwrap();
    assert_eq!(backend.write_records(&[row], false).unwrap().unchanged, 1);
    assert!(dir.join("index.md").is_file());
    page(
        dir.path(),
        "index.md",
        "<!-- artesian:concepts begin -->\nbroken block\n",
    );
    assert!(
        backend
            .write_records(std::slice::from_ref(&new), false)
            .is_err()
    );
    assert!(!dir.join(codec::record_path(&new).unwrap()).exists());
}

#[tokio::test]
async fn manual_usage_and_retraction_are_durable_and_auditable() {
    let dir = TempDir::new("okf-manual-update");
    page(
        dir.path(),
        "manual.md",
        "---\ntype: custom\ntitle: Test\nindependent: {nested: true}\n---\n\nA known fact",
    );
    let backend = OkfBackend::new(dir.path());
    let row = backend.records().unwrap().remove(0);
    let used = backend.mark_used(row.id.as_str()).await.unwrap().unwrap();
    assert_eq!(used.useful_count, 1);
    assert_eq!(
        backend
            .get_node(row.id.as_str())
            .await
            .unwrap()
            .unwrap()
            .useful_count,
        1
    );
    let file = fs::read_to_string(dir.join("manual.md")).unwrap();
    let yaml: serde_yaml::Value = serde_yaml::from_str(file.split("---").nth(1).unwrap()).unwrap();
    assert_eq!(yaml["independent"]["nested"].as_bool(), Some(true));
    let first = backend.retract(row.id.as_str()).await.unwrap().unwrap();
    assert_eq!(first.retracted.state, MemoryState::Retracted);
    let again = backend.retract(row.id.as_str()).await.unwrap().unwrap();
    assert_eq!(again.supersede.id, first.supersede.id);
    assert_eq!(backend.records().unwrap().len(), 2);
    assert!(
        backend
            .find(MemoryQuery::new("known fact"))
            .await
            .unwrap()
            .iter()
            .all(|r| r.record.id != row.id)
    );
}

#[tokio::test]
async fn concurrent_writers_share_one_index_and_duplicate_record() {
    let dir = TempDir::new("okf-concurrent");
    let mut writers = tokio::task::JoinSet::new();
    for i in 0..10 {
        let backend = OkfBackend::new(dir.path());
        writers.spawn(async move {
            backend
                .store(atom(&format!("case-{}", i % 5), "p"))
                .await
                .unwrap()
        });
    }
    while let Some(r) = writers.join_next().await {
        r.unwrap();
    }
    let rows = OkfBackend::new(dir.path()).records().unwrap();
    assert_eq!(rows.len(), 5);
    let index = fs::read_to_string(dir.join("index.md")).unwrap();
    assert_eq!(index.matches("](concepts/").count(), 5);
}

#[cfg(unix)]
#[test]
fn dry_run_creates_nothing_and_a_symlink_never_writes_outside_bundle() {
    use std::os::unix::fs::symlink;
    let input = TempDir::new("okf-symlink-input");
    let dest = TempDir::new("okf-symlink-dest");
    let outside = TempDir::new("okf-outside");
    page(
        input.path(),
        "section/manual.md",
        "---\ntype: reference\n---\nowned",
    );
    let rows = OkfBackend::new(input.path()).records().unwrap();
    let absent = OkfBackend::new(dest.join("absent"));
    assert_eq!(absent.write_records(&rows, true).unwrap().written, 1);
    assert!(!absent.root().exists());
    symlink(outside.path(), dest.join("section")).unwrap();
    let bundle = OkfBackend::new(dest.path());
    assert!(bundle.records().unwrap().is_empty());
    assert!(bundle.write_records(&rows, false).is_err());
    assert!(!outside.join("manual.md").exists());
}

#[tokio::test]
async fn late_or_ambiguous_targets_update_only_the_generated_graph() {
    let dir = TempDir::new("okf-late-graph");
    let backend = OkfBackend::new(dir.path());
    let mut source = atom("writer", "blue");
    source
        .relations
        .push(Relation::new("writer", "uses", "target", "writer"));
    let writer = backend.store(source.clone()).await.unwrap();
    let file = dir.join(codec::record_path(&writer).unwrap());
    assert!(
        !fs::read_to_string(&file)
            .unwrap()
            .contains("## Related concepts")
    );
    let first = backend.store(atom("target", "blue")).await.unwrap();
    let target = codec::record_path(&first).unwrap();
    let link = format!("](/{})", target.display());
    assert!(fs::read_to_string(&file).unwrap().contains(&link));
    fs::remove_file(dir.join(&target)).unwrap();
    backend.store(source).await.unwrap();
    assert!(!fs::read_to_string(&file).unwrap().contains(&link));
    backend.store(atom("target", "blue")).await.unwrap();
    assert!(fs::read_to_string(&file).unwrap().contains(&link));
    let mut another = atom("target", "blue");
    another.content = "A second version".into();
    backend.store(another).await.unwrap();
    assert!(
        !fs::read_to_string(file)
            .unwrap()
            .contains("## Related concepts")
    );
    assert_eq!(
        backend.get_node(writer.id.as_str()).await.unwrap().unwrap(),
        writer
    );
}

#[test]
fn first_writer_during_unlocked_source_read_replays_the_snapshot() {
    let temp = TempDir::new("okf-first-reader");
    let dir = disk::open_root(temp.path(), false).unwrap().unwrap();
    let mut scans = 0;
    let records = disk::consistent_read(Some(&dir), || {
        scans += 1;
        if scans == 1 {
            let _writer = disk::lock(&dir)?;
            // A partial scan could also fail due to concurrent path changes.
            return Err(invalid("snapshot changed"));
        }
        Ok("complete snapshot")
    })
    .unwrap();
    assert_eq!((records, scans), ("complete snapshot", 2));
}

#[test]
fn reserved_headers_do_not_enter_recall_and_block_nonconforming_writes() {
    for (name, data) in [
        ("index.md", "---\nokf_version: [broken\n---\n# Index"),
        ("index.md", "---\nokf_version: 0.3\n---\n# Index"),
        ("index.md", "---\nokf_version: '0.3'\n# Unclosed"),
        ("section/index.md", "---\ntype: note\n---\n# Index"),
        ("log.md", "---\nstatus: [broken\n---\n# Log"),
        ("section/log.md", "---\ntype: event\n---\n# Log"),
    ] {
        let temp = TempDir::new("okf-invalid-navigation");
        page(temp.path(), name, data);
        page(temp.path(), "notes.md", "# Plain Markdown");
        page(
            temp.path(),
            "keep.md",
            "---\ntype: note\n---\nUseful content.",
        );
        let backend = OkfBackend::new(temp.path());
        let rows = backend.records().unwrap();
        assert_eq!(rows.len(), 1);
        assert!(rows[0].content.contains("Useful content."));
        for result in [
            backend.write_records(&rows, true).map(|_| ()),
            backend.initialize(),
            backend.write_records(&rows, false).map(|_| ()),
        ] {
            assert!(result.unwrap_err().to_string().contains(name), "{name}");
        }
        assert_eq!(fs::read_to_string(temp.join(name)).unwrap(), data);
    }
}

#[test]
fn explicit_revision_remains_a_distinct_linked_document_on_repeat_export() {
    let source = TempDir::new("okf-revision-input");
    let dest = TempDir::new("okf-revision-export");
    let previous =
        "---\ntype: decision\ntitle: Settlement\naccounting: {currency: EUR}\n---\nPrevious basis.";
    let changed = previous.replace("Previous basis.", "Revised basis.");
    let authored_path = "accounting/settlement.md";
    page(source.path(), authored_path, previous);
    let source = OkfBackend::new(source.path());
    let original = source.records().unwrap().remove(0);
    page(source.root(), authored_path, &changed);
    let edited = source.records().unwrap().remove(0);
    let digest = codec::revision_digest(&edited).unwrap();
    let revision = codec::rehome_revision(
        &edited,
        MemoryId::new(format!("edit-{digest}")),
        format!("revision-{digest}"),
        &original.node_id,
    )
    .unwrap();
    let revision_path = codec::record_path(&revision).unwrap();
    assert_ne!(revision_path, Path::new(authored_path));
    let backend = OkfBackend::new(dest.path());
    let rows = [original, revision];
    let first = backend.write_records(&rows, false).unwrap();
    assert_eq!((first.written, first.conflicts), (2, Vec::new()));
    let rendered = fs::read_to_string(dest.join(&revision_path)).unwrap();
    assert!(
        rendered.contains("Revised basis.") && rendered.contains("](/accounting/settlement.md)")
    );
    assert_eq!(
        fs::read_to_string(dest.join(authored_path)).unwrap(),
        previous
    );
    let read = backend.records().unwrap();
    assert_eq!(read.len(), 2);
    let again = backend.write_records(&rows, false).unwrap();
    assert_eq!(
        (again.written, again.unchanged, again.conflicts),
        (0, 2, Vec::new())
    );
    assert_eq!(
        fs::read_to_string(dest.join(authored_path)).unwrap(),
        previous
    );
    assert_eq!(
        fs::read_to_string(dest.join(revision_path)).unwrap(),
        rendered
    );
}

#[test]
fn file_directory_and_case_collisions_are_preflighted_on_the_destination() {
    fn record(path: &str) -> MemoryRecord {
        codec::parse_record(Path::new(path), "---\ntype: note\n---\nAuthored here")
            .unwrap()
            .unwrap()
    }
    let temp = TempDir::new("okf-path-collisions");
    let backend = OkfBackend::new(temp.path());
    backend.initialize().unwrap();
    let clash = backend
        .write_records(&[record("notes.md"), record("notes.md/sub.md")], false)
        .unwrap();
    assert_eq!(clash.written, 0);
    assert!(!clash.conflicts.is_empty() && !temp.join("notes.md").exists());
    let folds_case = temp.join("INDEX.MD").exists();
    for preview in [true, false] {
        let result = backend
            .write_records(&[record("A.md"), record("a.md")], preview)
            .unwrap();
        assert_eq!(result.conflicts.is_empty(), !folds_case);
        assert_eq!(result.written, if folds_case { 0 } else { 2 });
    }
    assert_eq!(temp.join("A.md").exists(), !folds_case);
    let another = TempDir::new("okf-aliased-root-index");
    page(
        another.path(),
        "INDEX.md",
        "---\ntype: note\n---\nUser's own concept.",
    );
    let result = OkfBackend::new(another.path()).initialize();
    assert_eq!(result.is_err(), folds_case);
    assert_eq!(
        fs::read_to_string(another.join("INDEX.md")).unwrap(),
        "---\ntype: note\n---\nUser's own concept."
    );
}

#[tokio::test]
async fn m14_local_annotated_okf_doc_can_be_marked_used_and_retracted() {
    let temp = TempDir::new("okf-m14-annotated-local");
    let backend = OkfBackend::new(temp.path());
    backend.initialize().unwrap();

    let mut memory = StoreMemory::atom("Local record with private annotation.");
    memory.node_id = Some("node:m14-local".into());
    memory.metadata.insert(
        crate::v2_ext::V2_EXT_METADATA_KEY.into(),
        r#"{"v":2,"annotations":[{"body":"local note","created_at":"2026-01-01T00:00:00Z","trusted":false}]}"#.into(),
    );
    let stored = backend.store(memory).await.expect("store annotated local");

    let used = backend
        .mark_used(&stored.node_id)
        .await
        .expect("mark_used on annotated local doc must succeed")
        .expect("record exists");
    assert_eq!(used.useful_count, 1);
    assert!(
        used.metadata
            .contains_key(crate::v2_ext::V2_EXT_METADATA_KEY)
    );

    let retracted = backend
        .retract(&stored.node_id)
        .await
        .expect("retract on annotated local doc must succeed")
        .expect("record retracted");
    assert_eq!(retracted.retracted.state, MemoryState::Retracted);
    assert!(
        crate::v2_ext::validate_v2_ext_for_export(&retracted.retracted.metadata).is_err(),
        "export validator must still reject annotated records"
    );
}
