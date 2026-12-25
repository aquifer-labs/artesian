// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::BTreeSet,
    process::Command,
    sync::Arc,
};

use aquifer::{FilesBackend, MemoryBackend, MemoryQuery, V2Ext};
use artesian_test_support::TempDir;
use headrace::{
    ClaimRequest, FilesTaskStore, NewTask, TaskKind, TaskStatus, TaskStore, TransitionTask,
    VectorTaskStore, format_obsidian_task_line, parse_obsidian_tasks, publish_file_no_clobber,
};

/// Real 16-process concurrent `local:T-NNN` minting test.
#[tokio::test]
async fn sixteen_processes_mint_unique_local_ids_without_duplicates() {
    if let Ok(root) = std::env::var("HEADRACE_MINT_WORKER_ROOT") {
        let store = FilesTaskStore::new(root);
        let task = store
            .create(NewTask::primitive("parallel child task"))
            .await
            .expect("child process mint should succeed");
        println!("MINTED_ID={}", task.id);
        return;
    }

    let tempdir = TempDir::new("headrace-16proc-mint");
    let exe = std::env::current_exe().expect("test binary path");
    let mut children = Vec::new();
    for _ in 0..16 {
        let child = Command::new(&exe)
            .arg("--exact")
            .arg("sixteen_processes_mint_unique_local_ids_without_duplicates")
            .arg("--nocapture")
            .env("HEADRACE_MINT_WORKER_ROOT", tempdir.path())
            .output();
        children.push(std::thread::spawn(move || child));
    }

    let mut ids = BTreeSet::new();
    for handle in children {
        let output = handle
            .join()
            .expect("thread join")
            .expect("child process spawn");
        assert!(
            output.status.success(),
            "child failed: stdout={} stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        let line = stdout
            .lines()
            .find_map(|l| l.strip_prefix("MINTED_ID="))
            .expect("child printed MINTED_ID");
        assert!(line.starts_with("local:T-"), "expected canonical local id, got {line}");
        assert!(ids.insert(line.to_string()), "duplicate id minted: {line}");
    }
    assert_eq!(ids.len(), 16);

    // Reservation markers remain permanently on disk (never reused).
    let res_dir = tempdir.join("tasks/.reservations");
    for id in &ids {
        let marker = res_dir.join(id.replace(':', "-"));
        assert!(marker.exists(), "missing permanent reservation {marker:?}");
    }
}

#[tokio::test]
async fn link_no_clobber_refuses_to_overwrite_existing_file_and_duplicate_id() {
    let tempdir = TempDir::new("headrace-no-clobber");
    let dest = tempdir.join("tasks/todo/existing.md");
    publish_file_no_clobber(&dest, b"original").expect("initial publish succeeds");

    let err = publish_file_no_clobber(&dest, b"attacker").unwrap_err();
    assert!(err.to_string().contains("clobber"), "{err}");
    assert_eq!(std::fs::read_to_string(&dest).unwrap(), "original");

    // Transition into an occupied destination path fails closed instead of overwriting.
    let store = FilesTaskStore::new(tempdir.path());
    let mut t = NewTask::primitive("no clobber move");
    t.id = Some("local:T-010".into());
    store.create(t).await.unwrap();
    let occupied_done = tempdir.join("tasks/done/T-010.md");
    std::fs::create_dir_all(occupied_done.parent().unwrap()).unwrap();
    std::fs::write(&occupied_done, "sentinel-do-not-overwrite").unwrap();

    let move_err = store
        .transition(TransitionTask {
            id: "local:T-010".into(),
            status: TaskStatus::Done,
        })
        .await
        .unwrap_err();
    assert!(move_err.to_string().contains("clobber"), "{move_err}");
    assert_eq!(
        std::fs::read_to_string(&occupied_done).unwrap(),
        "sentinel-do-not-overwrite"
    );

    // Duplicate ID across a different slug/status dir is rejected.
    let dup = store
        .create({
            let mut n = NewTask::primitive("duplicate local id");
            n.id = Some("local:T-010".into());
            n
        })
        .await;
    assert!(dup.is_err());
}

#[tokio::test]
async fn blocked_blocker_keeps_dependent_non_eligible_until_done() {
    let tempdir = TempDir::new("headrace-blocked-dep");
    let store = FilesTaskStore::new(tempdir.path());

    let mut blocker = NewTask::primitive("blocker");
    blocker.id = Some("local:T-001".into());
    let mut dependent = NewTask::primitive("dependent");
    dependent.id = Some("local:T-002".into());
    dependent.kind = TaskKind::Primitive;
    dependent.blockers = vec!["local:T-001".into()];

    store.create(blocker).await.unwrap();
    store.create(dependent).await.unwrap();

    // Mark blocker as Blocked — dependent MUST NOT become dispatch-eligible!
    store
        .transition(TransitionTask {
            id: "local:T-001".into(),
            status: TaskStatus::Blocked,
        })
        .await
        .unwrap();

    let tasks = store.list().await.unwrap();
    let dep = tasks.iter().find(|t| t.id == "local:T-002").unwrap();
    assert!(!dep.is_dispatch_eligible(&tasks), "Blocked blocker must not unlock dependent");
    assert!(
        store
            .claim(ClaimRequest {
                task_id: Some("local:T-002".into()),
                claimant: "worker".into(),
            })
            .await
            .unwrap()
            .is_none()
    );

    // Once blocker transitions to Done, dependent unlocks.
    store
        .transition(TransitionTask {
            id: "local:T-001".into(),
            status: TaskStatus::Done,
        })
        .await
        .unwrap();
    let claimed = store
        .claim(ClaimRequest {
            task_id: Some("local:T-002".into()),
            claimant: "worker".into(),
        })
        .await
        .unwrap();
    assert_eq!(claimed.map(|t| t.id), Some("local:T-002".into()));
}

#[tokio::test]
async fn crash_pending_sync_recovery_and_work_item_vector_indexing() {
    let tempdir = TempDir::new("headrace-pending-sync");
    let source = FilesTaskStore::new(tempdir.join("source"));
    let memory = Arc::new(FilesBackend::new(tempdir.join("memory")));
    let store = VectorTaskStore::new(source.clone(), memory.clone());

    // Simulate crash: file committed on disk + pending-sync marker left behind, vector store empty.
    let mut t1 = NewTask::primitive("parent epic task");
    t1.id = Some("local:T-001".into());
    t1.description = "epic recovery test".into();
    t1.children = vec!["local:T-002".into()];
    let created_t1 = source.create(t1).await.unwrap();
    source.record_pending_sync(&created_t1).unwrap();

    let mut t2 = NewTask::primitive("child blocked task");
    t2.id = Some("local:T-002".into());
    t2.description = "child depends on epic".into();
    t2.blockers = vec!["local:T-001".into()];
    let created_t2 = source.create(t2).await.unwrap();
    source.record_pending_sync(&created_t2).unwrap();

    assert_eq!(source.pending_sync_entries().unwrap().len(), 2);
    let replayed = store.reconcile_pending_sync().await.unwrap();
    assert_eq!(replayed, 2);
    assert!(source.pending_sync_entries().unwrap().is_empty());

    // Verify indexed work_item node_id, entity_kind, task_id, and Layer 2 edges.
    let rec1 = memory
        .get_node("work_item:local:T-001")
        .await
        .unwrap()
        .expect("T-001 indexed as work_item");
    assert_eq!(rec1.metadata.get("entity_kind").map(String::as_str), Some("work_item"));
    assert_eq!(rec1.task_id.as_deref(), Some("local:T-001"));
    assert!(rec1.relations.iter().any(|r| {
        r.subject == "work_item:local:T-001"
            && r.predicate == "parent_of"
            && r.object == "work_item:local:T-002"
    }));
    let ext1 = V2Ext::from_metadata(&rec1.metadata).unwrap().unwrap();
    assert_eq!(ext1.work_item.unwrap().primary_ref, "local:T-001");

    let rec2 = memory
        .get_node("work_item:local:T-002")
        .await
        .unwrap()
        .expect("T-002 indexed as work_item");
    assert!(rec2.relations.iter().any(|r| {
        r.subject == "work_item:local:T-001"
            && r.predicate == "blocks"
            && r.object == "work_item:local:T-002"
    }));

    // Verify find resolves canonical work_item records.
    let found = store.find("epic recovery").await.unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].id, "local:T-001");
    assert!(memory.find(MemoryQuery::new("epic")).await.is_ok());
}

#[test]
fn obsidian_heading_and_checkbox_parser_round_trips() {
    let md = "\
### T-12 Fix DNS fallback
- [ ] Draft spec ^T-13
- [/] Implement parser ^T-14
- [x] Merge patch ^T-15
- [-] Wait on infra ^T-16
";
    let parsed = parse_obsidian_tasks("projects/foo.md", md);
    assert_eq!(parsed.len(), 5);
    assert_eq!(parsed[0].task_ref, "obs:projects/foo#T-12");
    assert_eq!(parsed[0].status, TaskStatus::Todo);
    assert_eq!(parsed[0].title, "Fix DNS fallback");

    assert_eq!(parsed[1].task_ref, "obs:projects/foo#T-13");
    assert_eq!(parsed[1].status, TaskStatus::Todo);
    assert_eq!(parsed[2].task_ref, "obs:projects/foo#T-14");
    assert_eq!(parsed[2].status, TaskStatus::Doing);
    assert_eq!(parsed[3].task_ref, "obs:projects/foo#T-15");
    assert_eq!(parsed[3].status, TaskStatus::Done);
    assert_eq!(parsed[4].task_ref, "obs:projects/foo#T-16");
    assert_eq!(parsed[4].status, TaskStatus::Blocked);

    // Round-trip checkbox formatting.
    for item in &parsed[1..] {
        let line = format_obsidian_task_line(item);
        let reparsed = parse_obsidian_tasks("projects/foo", &line);
        assert_eq!(reparsed.as_slice(), std::slice::from_ref(item));
    }
}
