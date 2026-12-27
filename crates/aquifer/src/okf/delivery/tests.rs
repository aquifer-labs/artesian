// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use artesian_test_support::TempDir;
use serde_json::json;

use super::*;
use crate::{
    MemoryBackend, OkfBackend, QdrantVectorStore, QdrantVectorStoreConfig, StoreMemory,
    TextEmbedder, VectorCollectionAdmin, VectorMemoryBackend, VectorMemoryConfig,
    okf_exchange::deliver_qdrant_okf,
};

fn fixture(id: &str, body: &str) -> MemoryRecord {
    serde_json::from_value(json!({
        "id": id, "node_id": id, "content": body, "tier": "l1-atom",
        "created_at": "2026-01-02T03:04:05Z",
        "tags": [], "metadata": {}, "project": "team"
    }))
    .unwrap()
}

fn summary(record: &MemoryRecord) -> SourceRecord {
    SourceRecord::new(Address::Uuid(record.id.to_string()), record).unwrap()
}

fn staged(record: &MemoryRecord, before: Option<Checksum>) -> Pending {
    let source = summary(record);
    let body = codec::render_record(&source.path, record).unwrap();
    Pending {
        receipt: Receipt {
            id: source.id,
            path: source.path,
            content: source.content,
            file: disk::revision(&body),
            state: source.state,
        },
        before,
        body,
    }
}

#[tokio::test]
async fn pending_delivery_resumes_after_file_installation_and_preserves_a_human_edit() {
    let tmp = TempDir::new("okf-pending-delivery");
    let destination = tmp.join("destination");
    let private = tmp.join("receipts");
    fs::create_dir(&destination).unwrap();
    let index = "# Human index\n";
    fs::write(destination.join("index.md"), index).unwrap();
    let src = fixture("original", "Approved synthetic record.");
    let newer = fixture("newer", "A related synthetic record.");
    let pending = staged(&src, None);
    let next = staged(&newer, None);
    let target = disk::open_root(&destination, false).unwrap().unwrap();
    let journal = open_private(&private, true).unwrap().unwrap();
    save_json(
        &journal,
        Path::new(PROFILE),
        &Profile {
            version: 1,
            source: "fixture".into(),
            destination: fs::canonicalize(&destination).unwrap(),
        },
        RECEIPT_LIMIT,
        None,
    )
    .unwrap();
    save_json(&journal, Path::new(PENDING), &pending, PENDING_LIMIT, None).unwrap();
    disk::publish(
        &target,
        pending.path(),
        "Human edit preserved after interruption.",
        None,
    )
    .unwrap();
    let available = BTreeMap::from([(src.id.clone(), src), (newer.id.clone(), newer)]);
    let run = async |dry| {
        let selected = available
            .values()
            .map(|record| (record.id.clone(), summary(record)))
            .collect();
        DeliveryTarget::open(&destination, &private, dry)
            .unwrap()
            .unwrap()
            .reconcile(
                "fixture",
                selected,
                BTreeMap::new(),
                DeliveryReport::default(),
                async |item| Ok(available[&item.id].clone()),
            )
            .await
            .unwrap()
    };
    assert_eq!(run(true).await.conflicting.len(), 1);
    assert_eq!(run(false).await.conflicting.len(), 1);
    assert_eq!(
        fs::read_to_string(destination.join(pending.path())).unwrap(),
        "Human edit preserved after interruption."
    );
    assert!(!destination.join(next.path()).exists());
    assert_eq!(
        fs::read_to_string(destination.join("index.md")).unwrap(),
        index
    );

    fs::write(destination.join(pending.path()), &pending.body).unwrap();
    let previous = fs::metadata(destination.join(pending.path()))
        .unwrap()
        .modified()
        .unwrap();
    assert_eq!(run(false).await.delivered, 2);
    assert_eq!(
        previous,
        fs::metadata(destination.join(pending.path()))
            .unwrap()
            .modified()
            .unwrap()
    );
    assert_eq!(
        fs::read_to_string(destination.join(next.path())).unwrap(),
        next.body
    );
    assert_eq!(
        fs::read_to_string(destination.join("index.md")).unwrap(),
        index
    );
    let retry = run(false).await;
    assert_eq!((retry.pending, retry.delivered), (0, 2));
    assert!(retry.conflicting.is_empty());

    // The receipt committed, then the worker stopped before removing pending.json.
    save_json(&journal, Path::new(PENDING), &pending, PENDING_LIMIT, None).unwrap();
    fs::remove_file(destination.join(pending.path())).unwrap();
    let edited = run(false).await;
    assert_eq!(edited.conflicting.len(), 1);
    assert!(edited.conflicting[0].contains("changed after delivery"));
    assert!(!destination.join(pending.path()).exists());
    assert!(private.join(PENDING).exists());
}

#[test]
fn replacement_preserves_an_unreadable_edit_before_and_after_interruption() {
    let tmp = TempDir::new("okf-concurrent-edit");
    let dir = disk::open_root(tmp.path(), false).unwrap().unwrap();
    let old = staged(&fixture("procedure", "Previously delivered."), None);
    let work = staged(
        &fixture("procedure", "Retracted delivery."),
        Some(old.receipt.file),
    );
    let path = tmp.join(work.path());
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, &old.body).unwrap();
    let backup = work.backup().unwrap();
    let human = [0xff, 0x82, 0x00];
    fs::write(&path, human).unwrap();
    assert!(install(&dir, &work, Some(&old.body), &mut None).is_err());
    assert_eq!(fs::read(&path).unwrap(), human);
    assert_eq!(fs::read(tmp.join(&backup)).unwrap(), human);

    fs::remove_file(&path).unwrap();
    let mut report = DeliveryReport::default();
    assert!(!apply_pending(&dir, &work, &mut report, true).unwrap());
    assert!(!path.exists());
    assert_eq!(report.conflicting.len(), 1);
    report.conflicting.clear();
    assert!(!apply_pending(&dir, &work, &mut report, false).unwrap());
    assert_eq!(report.conflicting.len(), 1);
    assert_eq!(fs::read(&path).unwrap(), human);
    assert_eq!(fs::read(tmp.join(&backup)).unwrap(), human);

    fs::remove_file(&path).unwrap();
    fs::write(tmp.join(&backup), &old.body).unwrap();
    report.conflicting.clear();
    assert!(apply_pending(&dir, &work, &mut report, false).unwrap());
    assert_eq!(fs::read_to_string(&path).unwrap(), work.body);
    assert!(!tmp.join(&backup).exists());
}

#[test]
fn causal_order_uses_predecessors_before_dates() {
    let mut parent = fixture("zzz", "Parent.");
    parent.created_at += chrono::Duration::days(1);
    let mut child = fixture("aaa", "Child.");
    child
        .metadata
        .insert(REVISION_PARENT_ID.into(), parent.id.to_string());
    let active_digest = content_revision(&parent).unwrap();
    parent.state = MemoryState::Archived;
    assert_eq!(content_revision(&parent).unwrap(), active_digest);
    let mut order = BTreeMap::from([(child.id.clone(), summary(&child))]);
    let mut unrelated = fixture("unrelated", "No selected descendant.");
    unrelated.state = MemoryState::Archived;
    let retained = retain_archived_predecessors(
        &mut order,
        BTreeMap::from([
            (parent.id.clone(), Some(summary(&parent))),
            (unrelated.id.clone(), Some(summary(&unrelated))),
        ]),
        std::iter::empty(),
    )
    .unwrap();
    assert_eq!(retained, 1);
    assert!(!order.contains_key(&unrelated.id));
    assert_eq!(
        causal(&order)
            .unwrap()
            .into_iter()
            .map(|item| &item.id)
            .collect::<Vec<_>>(),
        [&parent.id, &child.id]
    );
    assert!(
        causal(&BTreeMap::from([(child.id.clone(), summary(&child))]))
            .err()
            .unwrap()
            .contains("predecessor missing")
    );
    assert!(
        retain_archived_predecessors(
            &mut BTreeMap::from([(child.id.clone(), summary(&child))]),
            BTreeMap::from([(parent.id.clone(), None)]),
            std::iter::empty(),
        )
        .unwrap_err()
        .contains("duplicate archived revision predecessor")
    );
}

struct TestEmbedder;

impl TextEmbedder for TestEmbedder {
    fn embed_query(&self, _: &str) -> MemoryResult<Vec<f32>> {
        Ok(vec![1.0, 0.0, 0.0])
    }

    fn embed_passage(&self, text: &str) -> MemoryResult<Vec<f32>> {
        self.embed_query(text)
    }
}

#[tokio::test]
#[ignore = "requires QDRANT_URL pointing to a disposable server"]
async fn live_qdrant_delivery_recovers_committed_writes_and_retractions() {
    let tmp = TempDir::new("live-qdrant-delivery");
    let destination = tmp.join("staging");
    let journal = tmp.join("receipts");
    let mut config = QdrantVectorStoreConfig::new(std::env::var("QDRANT_URL").unwrap());
    config.rest_url = std::env::var("QDRANT_REST_URL").ok();
    config.api_key = std::env::var("QDRANT_API_KEY").ok();
    let store = QdrantVectorStore::connect(config).unwrap();
    let collection = format!(
        "artesian_delivery_{}_{}",
        std::process::id(),
        chrono::Utc::now().timestamp_micros()
    );
    let backend = VectorMemoryBackend::with_embedder(
        &store,
        VectorMemoryConfig {
            dimensions: 3,
            embedding_model: "delivery-fixture".into(),
            ..VectorMemoryConfig::new(&collection)
        },
        Arc::new(TestEmbedder),
    )
    .unwrap();
    let mut original = StoreMemory::atom("Synthetic original procedure.");
    original.project = Some("team".into());
    original.node_id = Some("procedure".into());
    let original = backend.store(original).await.unwrap();
    let mut revision = StoreMemory::atom("Synthetic revised procedure.");
    revision.project = Some("team".into());
    revision.node_id = Some("revision".into());
    revision
        .metadata
        .insert(REVISION_PARENT_ID.into(), original.id.to_string());
    let revision = backend.store(revision).await.unwrap();
    let mut other = StoreMemory::atom("A different project.");
    other.project = Some("elsewhere".into());
    backend.store(other).await.unwrap();
    let mut fragmented = StoreMemory::atom(
        "A synthetic long procedure contains independent sentences. ".repeat(120),
    );
    fragmented.project = Some("team".into());
    fragmented.node_id = Some("fragmented-procedure".into());
    backend.store(fragmented).await.unwrap();

    // Upsert one incomplete orphan chunk so delivery still proves partial chunk groups are skipped.
    let mut orphan = StoreMemory::atom("Synthetic incomplete orphan fragment.");
    orphan.project = Some("team".into());
    orphan.node_id = Some("orphan-fragmented-0".into());
    orphan
        .metadata
        .insert("parent_node".into(), "orphan-fragmented".into());
    orphan.metadata.insert("chunk_index".into(), "0".into());
    orphan.metadata.insert("chunk_count".into(), "3".into());
    let orphan_record = backend.store(orphan).await.unwrap();
    let _ = orphan_record;

    let run = |dry| deliver_qdrant_okf(&store, &collection, "team", &destination, &journal, dry);
    let unavailable = run(false).await.unwrap();
    assert!(unavailable.unavailable.is_some());
    assert_eq!(unavailable.pending, 3);
    assert_eq!(unavailable.skipped_chunk_parents["orphan-fragmented"], 1);
    assert_eq!(
        unavailable.skipped["chunk"],
        unavailable.skipped_chunk_parents["orphan-fragmented"]
    );
    assert!(!journal.exists());
    fs::create_dir(&destination).unwrap();
    let dry = run(true).await.unwrap();
    assert_eq!((dry.pending, dry.delivered), (3, 0));
    assert_eq!(fs::read_dir(&destination).unwrap().count(), 0);
    assert!(!journal.exists());

    let delivered = run(false).await.unwrap();
    assert_eq!((delivered.pending, delivered.delivered), (0, 3));
    let stage = OkfBackend::new(&destination);
    let staged = stage.get_node(original.id.as_str()).await.unwrap().unwrap();
    assert_eq!(staged.content, original.content);
    assert_eq!(
        stage
            .get_node(revision.id.as_str())
            .await
            .unwrap()
            .unwrap()
            .content,
        revision.content
    );
    let path = destination.join(codec::record_path(&staged).unwrap());
    let valid = fs::read_to_string(&path).unwrap();
    let edited = format!("{valid}\nEdited externally.\n");
    fs::write(&path, &edited).unwrap();
    backend
        .retract(original.id.as_str())
        .await
        .unwrap()
        .unwrap();
    let conflict = run(false).await.unwrap();
    assert_eq!(conflict.conflicting.len(), 1, "{conflict:?}");
    assert_eq!(fs::read_to_string(&path).unwrap(), edited);
    fs::write(&path, valid).unwrap();
    assert_eq!(run(false).await.unwrap().delivered, 3);
    let withdrawn = stage.get_node(original.id.as_str()).await.unwrap().unwrap();
    assert_eq!(withdrawn.state, MemoryState::Retracted);
    assert_eq!(withdrawn.content, original.content);
    assert_eq!(
        backend
            .get_node(revision.id.as_str())
            .await
            .unwrap()
            .unwrap(),
        revision
    );
    backend.retract("procedure").await.unwrap().unwrap();
    assert_eq!(run(false).await.unwrap().pending, 0);
    assert_eq!(
        stage.get_node(original.id.as_str()).await.unwrap().unwrap(),
        withdrawn
    );
    let restored_destination = tmp.join("restored-staging");
    let restored_journal = tmp.join("restored-receipts");
    let catch_up = || {
        deliver_qdrant_okf(
            &store,
            &collection,
            "team",
            &restored_destination,
            &restored_journal,
            false,
        )
    };
    assert_eq!(catch_up().await.unwrap().pending, 3);
    fs::create_dir(&restored_destination).unwrap();
    let (one, two) = tokio::join!(catch_up(), catch_up());
    for delivery in [one.unwrap(), two.unwrap()] {
        assert_eq!((delivery.pending, delivery.delivered), (0, 3));
        assert!(delivery.conflicting.is_empty());
    }
    let restored = OkfBackend::new(&restored_destination);
    assert_eq!(
        restored
            .get_node(original.id.as_str())
            .await
            .unwrap()
            .unwrap()
            .state,
        MemoryState::Retracted
    );
    assert_eq!(
        restored
            .get_node(revision.id.as_str())
            .await
            .unwrap()
            .unwrap()
            .content,
        revision.content
    );
    let archive_target = tmp.join("archived-stage");
    let archive_journal = tmp.join("archived-receipts");
    fs::create_dir(&archive_target).unwrap();
    let archive = |dry| {
        deliver_qdrant_okf(
            &store,
            &collection,
            "archives-fixture",
            &archive_target,
            &archive_journal,
            dry,
        )
    };
    let mut old = StoreMemory::atom("Synthetic checklist A.");
    old.node_id = Some("checklist".into());
    old.project = Some("archives-fixture".into());
    let mut old = backend.store(old).await.unwrap();
    let mut alternative = StoreMemory::atom("Second active checklist left by an older writer.");
    alternative.node_id = Some("checklist".into());
    alternative.project = Some("archives-fixture".into());
    let mut alternative = backend.store(alternative).await.unwrap();
    assert_eq!(archive(false).await.unwrap().delivered, 2);

    let mut excluded = StoreMemory::atom("Unrelated archived fixture.");
    excluded.project = Some("archives-fixture".into());
    let mut excluded = backend.store(excluded).await.unwrap();
    old.state = MemoryState::Archived;
    alternative.state = MemoryState::Archived;
    excluded.state = MemoryState::Archived;
    let rows = [&old, &alternative, &excluded]
        .into_iter()
        .map(|record| crate::VectorPoint {
            id: record.id.to_string(),
            vector: vec![1.0, 0.0, 0.0],
            payload: serde_json::to_value(record).unwrap(),
        })
        .collect();
    crate::VectorStore::upsert(&store, &collection, rows)
        .await
        .unwrap();
    let mut new = StoreMemory::atom("Synthetic checklist B.");
    new.node_id = Some("checklist".into());
    new.project = Some("archives-fixture".into());
    new.metadata
        .insert(REVISION_PARENT_ID.into(), old.id.to_string());
    let new = backend.store(new).await.unwrap();
    let archive_stage = OkfBackend::new(&archive_target);
    let before = archive(true).await.unwrap();
    assert_eq!((before.pending, before.delivered), (3, 0), "{before:?}");
    assert_eq!(
        archive_stage
            .get_node(old.id.as_str())
            .await
            .unwrap()
            .unwrap()
            .state,
        MemoryState::Active
    );
    assert!(
        archive_stage
            .get_node(new.id.as_str())
            .await
            .unwrap()
            .is_none()
    );
    let updated = archive(false).await.unwrap();
    assert_eq!((updated.pending, updated.delivered), (0, 3), "{updated:?}");
    assert_eq!(updated.skipped["lifecycle"], 1);
    assert!(updated.conflicting.is_empty());
    assert_eq!(
        archive_stage
            .get_node(old.id.as_str())
            .await
            .unwrap()
            .unwrap()
            .state,
        MemoryState::Archived
    );
    assert_eq!(
        archive_stage
            .get_node(new.id.as_str())
            .await
            .unwrap()
            .unwrap()
            .state,
        MemoryState::Active
    );
    assert!(
        archive_stage
            .get_node(excluded.id.as_str())
            .await
            .unwrap()
            .is_none()
    );
    let journal_dir = open_private(&archive_journal, false).unwrap().unwrap();
    let receipts = read_receipts(&journal_dir).unwrap();
    assert_eq!(receipts[&old.id].state, MemoryState::Archived);
    assert_eq!(receipts[&alternative.id].state, MemoryState::Archived);
    assert_eq!(receipts[&new.id].state, MemoryState::Active);
    assert_eq!(archive(true).await.unwrap().pending, 0);
    store.delete_collection(&collection).await.unwrap();
}
