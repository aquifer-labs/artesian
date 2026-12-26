// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{BTreeMap, BTreeSet},
    process::Command,
    sync::{Arc, Mutex},
};

use aquifer::{
    FilesBackend, ForgetReport, MemoryBackend, MemoryError, MemoryId, MemoryQuery, MemoryRecord,
    MemoryResult, MemoryScope, SearchHit, StoreMemory, V2Ext,
};
use artesian_test_support::TempDir;
use chrono::Utc;
use futures_util::{FutureExt, future::BoxFuture};
use headrace::{
    ClaimRequest, FilesTaskStore, NewTask, Task, TaskKind, TaskStatus, TaskStore, TransitionTask,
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
        assert!(
            line.starts_with("local:T-"),
            "expected canonical local id, got {line}"
        );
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
    assert!(
        !dep.is_dispatch_eligible(&tasks),
        "Blocked blocker must not unlock dependent"
    );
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
    let store = VectorTaskStore::scoped(
        source.clone(),
        memory.clone(),
        "personal",
        "personal/alice/work/acme/projA",
        "alice",
    )
    .unwrap();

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
    assert_eq!(
        rec1.metadata.get("entity_kind").map(String::as_str),
        Some("work_item")
    );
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

#[derive(Default)]
struct RecordingWorkItemBackend {
    records: Mutex<Vec<(StoreMemory, MemoryRecord)>>,
}

impl RecordingWorkItemBackend {
    fn stored_inputs(&self) -> Vec<StoreMemory> {
        self.records
            .lock()
            .unwrap()
            .iter()
            .map(|(input, _)| input.clone())
            .collect()
    }
}

impl MemoryBackend for RecordingWorkItemBackend {
    fn find(&self, query: MemoryQuery) -> BoxFuture<'_, MemoryResult<Vec<SearchHit>>> {
        let q = query.text.to_ascii_lowercase();
        let records = self.records.lock().unwrap();
        let hits = records
            .iter()
            .filter(|(_, rec)| rec.content.to_ascii_lowercase().contains(&q))
            .filter(|(_, rec)| {
                query
                    .project
                    .as_deref()
                    .is_none_or(|proj| rec.project.as_deref() == Some(proj))
            })
            .filter(|(_, rec)| {
                query
                    .user_id
                    .as_deref()
                    .is_none_or(|owner| rec.user_id.as_deref() == Some(owner))
            })
            .filter(|(_, rec)| query.scope.is_none_or(|s| rec.scope == Some(s)))
            .map(|(_, rec)| SearchHit::keyword(rec.clone(), 1.0))
            .collect();
        async move { Ok(hits) }.boxed()
    }

    fn store(&self, memory: StoreMemory) -> BoxFuture<'_, MemoryResult<MemoryRecord>> {
        let mut records = self.records.lock().unwrap();
        let idx = records.len();
        let id = MemoryId::new(format!(
            "rec-{idx}-{}-{}",
            memory.user_id.as_deref().unwrap_or("none"),
            memory
                .project
                .as_deref()
                .unwrap_or("none")
                .replace('/', "_")
        ));
        let now = memory.created_at.unwrap_or_else(Utc::now);
        let mut record = MemoryRecord::new(
            id.clone(),
            memory.node_id.clone().unwrap_or_else(|| id.to_string()),
            memory.content.clone(),
            memory.tags.clone(),
            memory.metadata.clone(),
            memory.tier,
        );
        record.created_at = now;
        record.scope = memory.scope;
        record.agent_id = memory.agent_id.clone();
        record.session_id = memory.session_id.clone();
        record.task_id = memory.task_id.clone();
        record.user_id = memory.user_id.clone();
        record.project = memory.project.clone();
        record.source = memory.source.clone();
        record.author_id = memory.author_id.clone();
        record.confidence = memory.confidence;
        record.record_kind = memory.record_kind;
        record.evidence_ref = memory.evidence_ref.clone();
        record.supersedes_id = memory.supersedes_id.clone();
        record.relations = memory.relations.clone();
        records.push((memory, record.clone()));
        async move { Ok(record) }.boxed()
    }

    fn get_node(&self, node_id: &str) -> BoxFuture<'_, MemoryResult<Option<MemoryRecord>>> {
        let found = self
            .records
            .lock()
            .unwrap()
            .iter()
            .find(|(_, rec)| rec.node_id == node_id)
            .map(|(_, rec)| rec.clone());
        async move { Ok(found) }.boxed()
    }

    fn forget(&self, _id: &str, _reason: &str) -> BoxFuture<'_, MemoryResult<ForgetReport>> {
        async move { Err(MemoryError::Backend("unsupported in test".into())) }.boxed()
    }
}

/// P1 #9 regression: scoped tasks persist resolved WorkItemKey, project, and owner,
/// identical local:T-001 tasks in separate projects do not overwrite one another,
/// and ambiguous missing/conflicting scope is rejected.
#[tokio::test]
async fn p1_9_vector_task_store_persists_scope_isolates_same_local_id_and_rejects_ambiguous_scope()
{
    let tempdir = TempDir::new("headrace-p1-9-scope");
    let shared_files_memory = Arc::new(FilesBackend::new(tempdir.join("files-memory")));
    let recording_memory = Arc::new(RecordingWorkItemBackend::default());

    let src_a = FilesTaskStore::new(tempdir.join("src-a"));
    let src_b = FilesTaskStore::new(tempdir.join("src-b"));
    let store_a = VectorTaskStore::new(src_a.clone(), shared_files_memory.clone()).with_scope(
        "personal",
        "personal/alice/work/acme/projA",
        "alice",
    );
    let store_b = VectorTaskStore::new(src_b.clone(), shared_files_memory.clone()).with_scope(
        "personal",
        "personal/alice/work/acme/projB",
        "alice",
    );

    // Same local:T-001 ID and identical content across separate projects MUST remain distinct.
    let mut t_a = NewTask::primitive("shared title");
    t_a.id = Some("local:T-001".into());
    t_a.description = "same description".into();
    let mut t_b = NewTask::primitive("shared title");
    t_b.id = Some("local:T-001".into());
    t_b.description = "same description".into();
    store_a.create(t_a.clone()).await.unwrap();
    store_b.create(t_b.clone()).await.unwrap();

    let mut q_a = MemoryQuery::new("").with_project("personal/alice/work/acme/projA");
    q_a.user_id = Some("alice".into());
    let mut q_b = MemoryQuery::new("").with_project("personal/alice/work/acme/projB");
    q_b.user_id = Some("alice".into());
    let recs_dir = tempdir.join("files-memory/memory");
    let stored_files = std::fs::read_dir(&recs_dir)
        .unwrap()
        .filter_map(Result::ok)
        .filter(|e| {
            let name = e.file_name();
            let s = name.to_string_lossy();
            s.ends_with(".md")
                && !matches!(
                    s.as_ref(),
                    "soul.md" | "user.md" | "identity.md" | "memory.md"
                )
        })
        .count();
    assert_eq!(
        stored_files, 2,
        "identical local:T-001 tasks from projA and projB must produce 2 distinct records"
    );

    // Verify full persisted payload and scoped find isolation via RecordingWorkItemBackend.
    let rec_a = VectorTaskStore::new(
        FilesTaskStore::new(tempdir.join("rec-a")),
        recording_memory.clone(),
    )
    .with_scope("personal", "personal/alice/work/acme/projA", "alice");
    let rec_b = VectorTaskStore::new(
        FilesTaskStore::new(tempdir.join("rec-b")),
        recording_memory.clone(),
    )
    .with_scope("personal", "personal/alice/work/acme/projB", "alice");

    let mut task_alpha = NewTask::primitive("alpha task");
    task_alpha.id = Some("local:T-001".into());
    task_alpha.description = "alpha only needle".into();
    let mut task_beta = NewTask::primitive("beta task");
    task_beta.id = Some("local:T-001".into());
    task_beta.description = "beta only needle".into();
    rec_a.create(task_alpha).await.unwrap();
    rec_b.create(task_beta).await.unwrap();

    let inputs = recording_memory.stored_inputs();
    assert_eq!(inputs.len(), 2);
    assert_eq!(
        inputs[0].project.as_deref(),
        Some("personal/alice/work/acme/projA")
    );
    assert_eq!(inputs[0].user_id.as_deref(), Some("alice"));
    assert_eq!(inputs[0].scope, Some(MemoryScope::Task));
    assert_eq!(
        inputs[0].metadata.get("work_item_key").map(String::as_str),
        Some("personal::personal/alice/work/acme/projA::local:T-001")
    );
    assert_eq!(
        inputs[1].project.as_deref(),
        Some("personal/alice/work/acme/projB")
    );
    assert_eq!(inputs[1].user_id.as_deref(), Some("alice"));
    assert_eq!(inputs[1].scope, Some(MemoryScope::Task));
    assert_eq!(
        inputs[1].metadata.get("work_item_key").map(String::as_str),
        Some("personal::personal/alice/work/acme/projB::local:T-001")
    );

    // Scoped find resolves only its own project's local:T-001.
    let found_a = rec_a.find("alpha only needle").await.unwrap();
    assert_eq!(found_a.len(), 1);
    assert_eq!(found_a[0].title, "alpha task");
    let found_cross = rec_a.find("beta only needle").await.unwrap();
    assert!(
        found_cross.is_empty(),
        "projA find must not leak projB task"
    );

    // Ambiguous / missing / conflicting scope must be rejected explicitly.
    let missing_owner = VectorTaskStore::new(
        FilesTaskStore::new(tempdir.join("amb-1")),
        recording_memory.clone(),
    )
    .with_project("flat-proj");
    assert!(missing_owner.create(NewTask::primitive("x")).await.is_err());
    assert!(missing_owner.find("x").await.is_err());

    let missing_project = VectorTaskStore::new(
        FilesTaskStore::new(tempdir.join("amb-2")),
        recording_memory.clone(),
    )
    .with_owner("alice");
    assert!(
        missing_project
            .create(NewTask::primitive("x"))
            .await
            .is_err()
    );
    assert!(missing_project.find("x").await.is_err());

    let missing_org = VectorTaskStore::new(
        FilesTaskStore::new(tempdir.join("amb-3")),
        recording_memory.clone(),
    )
    .with_project("personal/alice/work");
    assert!(missing_org.create(NewTask::primitive("x")).await.is_err());

    let mismatched_owner = VectorTaskStore::new(
        FilesTaskStore::new(tempdir.join("amb-4")),
        recording_memory.clone(),
    )
    .with_project("personal/alice/work/acme/projA")
    .with_owner("bob");
    assert!(
        mismatched_owner
            .create(NewTask::primitive("x"))
            .await
            .is_err()
    );

    // Importing a task with ambiguous missing owner must fail before writing any file.
    let unscoped = VectorTaskStore::new(
        FilesTaskStore::new(tempdir.join("amb-5")),
        recording_memory.clone(),
    );
    let now = Utc::now();
    let mut extra = BTreeMap::new();
    extra.insert(
        "project".to_string(),
        serde_yaml::Value::String("flat-proj".into()),
    );
    let bad_task = Task {
        id: "local:T-099".into(),
        title: "missing owner".into(),
        description: "should fail".into(),
        role: artesian_core::Role::Worker,
        status: TaskStatus::Todo,
        kind: TaskKind::Primitive,
        blockers: Vec::new(),
        children: Vec::new(),
        claimed_by: None,
        verifier_names: Vec::new(),
        created_at: now,
        updated_at: now,
        extra,
    };
    assert!(unscoped.import_task(bad_task).await.is_err());
    assert!(unscoped.source().list().await.unwrap().is_empty());

    // P1 #9 R2: VectorTaskStore::scoped eagerly validates scope, unscoped writes/finds fail
    // closed, and canonical work_item hits missing work_item_key are excluded.
    assert!(
        VectorTaskStore::scoped(
            FilesTaskStore::new(tempdir.join("sc-bad-1")),
            recording_memory.clone(),
            "",
            "personal/alice/work/acme/projA",
            "alice",
        )
        .is_err()
    );
    assert!(
        VectorTaskStore::scoped(
            FilesTaskStore::new(tempdir.join("sc-bad-2")),
            recording_memory.clone(),
            "default",
            "personal/alice/work",
            "alice",
        )
        .is_err()
    );
    assert!(
        unscoped
            .create(NewTask::primitive("unscoped write"))
            .await
            .is_err()
    );
    assert!(unscoped.find("unscoped search").await.is_err());

    let missing_key_mem = Arc::new(RecordingWorkItemBackend::default());
    let mut forged = StoreMemory::atom("forged missing key needle");
    forged.node_id = Some("work_item:local:T-001".into());
    forged.task_id = Some("local:T-001".into());
    forged.project = Some("personal/alice/work/acme/projA".into());
    forged.user_id = Some("alice".into());
    forged.scope = Some(MemoryScope::Task);
    forged
        .metadata
        .insert("entity_kind".into(), "work_item".into());
    missing_key_mem.store(forged).await.unwrap();
    let scoped_src = FilesTaskStore::new(tempdir.join("sc-missing-key"));
    let scoped_store = VectorTaskStore::scoped(
        scoped_src,
        missing_key_mem,
        "personal",
        "personal/alice/work/acme/projA",
        "alice",
    )
    .unwrap();
    assert!(
        scoped_store
            .find("forged missing key needle")
            .await
            .unwrap()
            .is_empty(),
        "canonical work_item hit missing work_item_key must not match"
    );
}

/// P1 #10 regression: unsafe task IDs are rejected before lookup, reservation, and publication.
#[tokio::test]
async fn p1_10_rejects_unsafe_task_id_path_components_before_lookup_and_publication() {
    let tempdir = TempDir::new("headrace-p1-10-sanitize");
    let store_root = tempdir.join("store");
    let store = FilesTaskStore::new(&store_root);
    let now = Utc::now();

    let bad_ids = [
        "../../escape",
        "../escape",
        "/tmp/absolute-escape",
        "sub/dir",
        "..\\escape",
        "a\\b",
        "..",
        ".",
        ".hidden",
        "foo\0bar",
        "",
        "   ",
        "local:../../escape",
        "local:.hidden",
        "local:T-001/../../escape",
        "foo..bar",
    ];

    for bad_id in bad_ids {
        let task = Task {
            id: bad_id.to_string(),
            title: "evil".into(),
            description: "escape attempt".into(),
            role: artesian_core::Role::Worker,
            status: TaskStatus::Todo,
            kind: TaskKind::Primitive,
            blockers: Vec::new(),
            children: Vec::new(),
            claimed_by: None,
            verifier_names: Vec::new(),
            created_at: now,
            updated_at: now,
            extra: BTreeMap::new(),
        };
        assert!(
            store.import_task(task.clone()).await.is_err(),
            "import_task must reject unsafe id {bad_id:?}"
        );
        let mut nt = NewTask::primitive("evil");
        nt.id = Some(bad_id.to_string());
        assert!(
            store.create(nt).await.is_err(),
            "create must reject unsafe id {bad_id:?}"
        );
        assert!(
            store.get(bad_id).await.is_err(),
            "get must reject unsafe id {bad_id:?}"
        );
        assert!(
            store
                .transition(TransitionTask {
                    id: bad_id.to_string(),
                    status: TaskStatus::Done,
                })
                .await
                .is_err(),
            "transition must reject unsafe id {bad_id:?}"
        );
        assert!(
            store
                .claim(ClaimRequest {
                    task_id: Some(bad_id.to_string()),
                    claimant: "worker".into(),
                })
                .await
                .is_err(),
            "claim must reject unsafe id {bad_id:?}"
        );
        assert!(
            store.record_pending_sync(&task).is_err(),
            "record_pending_sync must reject unsafe id {bad_id:?}"
        );
        assert!(
            store.clear_pending_sync(bad_id).is_err(),
            "clear_pending_sync must reject unsafe id {bad_id:?}"
        );
    }

    assert!(!tempdir.join("escape.md").exists());
    assert!(!store_root.join("escape.md").exists());
    assert!(store.list().await.unwrap().is_empty());

    // Front matter with path traversal must also be rejected on import parsing.
    let evil_md = concat!(
        "---\n",
        "type: \"task\"\n",
        "id: \"../../escape\"\n",
        "title: \"evil\"\n",
        "role: \"worker\"\n",
        "status: \"todo\"\n",
        "kind: \"primitive\"\n",
        "blockers: []\n",
        "children: []\n",
        "claimed_by: null\n",
        "verifier_names: []\n",
        "created_at: \"2026-08-12T00:00:00Z\"\n",
        "updated_at: \"2026-08-12T00:00:00Z\"\n",
        "---\n\nbody\n"
    );
    assert!(
        FilesTaskStore::parse_task_like_markdown(&store_root.join("tasks/todo/evil.md"), evil_md)
            .is_err()
    );
}

/// P1 #11 regression: local:T-1 and local:T-001 canonicalize to the same reservation and file identity.
#[tokio::test]
async fn p1_11_canonicalizes_local_task_ids_before_reservation_and_publication() {
    let tempdir = TempDir::new("headrace-p1-11-canon");
    let store = FilesTaskStore::new(tempdir.path());

    let mut t1 = NewTask::primitive("canonical create");
    t1.id = Some("local:T-1".into());
    let created = store.create(t1).await.unwrap();
    assert_eq!(created.id, "local:T-001");
    assert!(tempdir.join("tasks/todo/T-001.md").exists());
    assert!(tempdir.join("tasks/.reservations/local-T-001").exists());
    assert!(!tempdir.join("tasks/.reservations/local-T-1").exists());

    // Equivalent forms must collide against the canonical reservation.
    for alias in ["local:T-001", "LOCAL:t-01", "local:T-0001", "T-1"] {
        let mut dup = NewTask::primitive("duplicate");
        dup.id = Some(alias.into());
        assert!(
            store.create(dup).await.is_err(),
            "alias {alias:?} must collide with local:T-001"
        );
    }

    // Even after deleting the task file, permanent reservation still blocks local:T-001.
    std::fs::remove_file(tempdir.join("tasks/todo/T-001.md")).unwrap();
    let mut recreated = NewTask::primitive("recreated");
    recreated.id = Some("local:T-001".into());
    assert!(store.create(recreated).await.is_err());

    // import_task canonicalizes before lookup, reservation, and publication.
    let now = Utc::now();
    let make_task = |id: &str| Task {
        id: id.into(),
        title: "imported".into(),
        description: "canon test".into(),
        role: artesian_core::Role::Worker,
        status: TaskStatus::Todo,
        kind: TaskKind::Primitive,
        blockers: Vec::new(),
        children: Vec::new(),
        claimed_by: None,
        verifier_names: Vec::new(),
        created_at: now,
        updated_at: now,
        extra: BTreeMap::new(),
    };
    let first = store.import_task(make_task("local:T-2")).await.unwrap();
    assert!(first.imported());
    assert_eq!(first.task().id, "local:T-002");
    assert!(tempdir.join("tasks/.reservations/local-T-002").exists());
    assert!(!tempdir.join("tasks/.reservations/local-T-2").exists());

    let second = store.import_task(make_task("local:T-002")).await.unwrap();
    assert!(!second.imported());
    assert_eq!(second.task().id, "local:T-002");

    // Lookup, claim, transition, and pending-sync all accept non-canonical alias.
    assert_eq!(
        store.get("local:T-2").await.unwrap().unwrap().id,
        "local:T-002"
    );
    let claimed = store
        .claim(ClaimRequest {
            task_id: Some("local:T-2".into()),
            claimant: "worker".into(),
        })
        .await
        .unwrap()
        .unwrap();
    assert_eq!(claimed.id, "local:T-002");
    let done = store
        .transition(TransitionTask {
            id: "local:T-2".into(),
            status: TaskStatus::Done,
        })
        .await
        .unwrap();
    assert_eq!(done.id, "local:T-002");
    assert_eq!(done.status, TaskStatus::Done);

    store.record_pending_sync(&make_task("local:T-3")).unwrap();
    let entries = store.pending_sync_entries().unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].id, "local:T-003");
    store.clear_pending_sync("local:T-003").unwrap();
    assert!(store.pending_sync_entries().unwrap().is_empty());
}

/// P1 #12 regression: only TaskStatus::Done is terminal (Blocked is resumable).
#[test]
fn p1_12_only_done_task_status_is_terminal() {
    assert!(!TaskStatus::Todo.is_terminal());
    assert!(!TaskStatus::Doing.is_terminal());
    assert!(!TaskStatus::Blocked.is_terminal());
    assert!(TaskStatus::Done.is_terminal());
}
