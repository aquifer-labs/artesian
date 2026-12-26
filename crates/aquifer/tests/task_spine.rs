// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use aquifer::{
    FallbackMatchReason, FallbackPageRequest, MemoryBackend, MemoryId, MemoryQuery, MemoryRecord,
    MemoryResult, MemoryTier, Relation, SearchHit, StoreMemory, V2_EXT_METADATA_KEY, V2Ext,
    WorkItemKey, WorkItemRef, WriteHygieneOptions, expand_scoped_neighbors,
    expand_scoped_neighbors_with_options, inverse_work_item_predicate, scan_work_item_refs_page,
    task_ref::TaskRef, validate_two_layer_relation, validate_write_hygiene,
    work_item_edges_for_key,
};
use futures_util::{FutureExt, future::BoxFuture};

fn make_work_item_record(id: &str, project: &str, primary: &str) -> MemoryRecord {
    let parsed = TaskRef::parse(primary).unwrap();
    let wi = WorkItemRef::new(&parsed);
    let ext = V2Ext {
        work_item: Some(wi),
        ..Default::default()
    };
    let mut metadata = BTreeMap::new();
    metadata.insert("entity_kind".into(), "work_item".into());
    ext.apply_to_metadata(&mut metadata).unwrap();

    let mut rec = MemoryRecord::new(
        MemoryId::new(id),
        parsed.node_id(),
        format!("work item {primary}"),
        vec!["task".into()],
        metadata,
        MemoryTier::L1Atom,
    );
    rec.project = Some(project.into());
    rec.task_id = Some(parsed.canonical);
    rec
}

fn make_memory_record(id: &str, project: &str) -> MemoryRecord {
    let mut rec = MemoryRecord::new(
        MemoryId::new(id),
        format!("node:{id}"),
        format!("memory {id}"),
        vec![],
        BTreeMap::new(),
        MemoryTier::L1Atom,
    );
    rec.project = Some(project.into());
    rec
}

#[test]
fn v2_ext_work_item_omits_when_empty_and_rejects_over_256_secondary_refs() {
    let mut meta = BTreeMap::new();
    V2Ext::default().apply_to_metadata(&mut meta).unwrap();
    assert!(!meta.contains_key(V2_EXT_METADATA_KEY));

    let primary = TaskRef::parse("jira:OKDWH-100").unwrap();
    let mut wi = WorkItemRef::new(&primary);
    let refs_257: Vec<String> = (1..=257).map(|i| format!("local:T-{i}")).collect();
    let err = wi.set_secondary_refs(refs_257).unwrap_err();
    assert!(
        err.to_string().contains("256") && err.to_string().contains("truncation"),
        "unexpected error: {err}"
    );
    assert!(wi.secondary_refs.is_empty(), "must not silently truncate");

    let refs_20: Vec<String> = (1..=20).map(|i| format!("local:T-{i}")).collect();
    wi.set_secondary_refs(refs_20).unwrap();
    assert_eq!(wi.secondary_refs.len(), 20);
    assert!(
        wi.has_overflow_refs,
        ">= 16 secondary_refs sets overflow flag"
    );
    wi.validate(Some("jira:OKDWH-100")).unwrap();
    assert!(wi.validate(Some("jira:OKDWH-999")).is_err());

    let ext = V2Ext {
        work_item: Some(wi.clone()),
        ..Default::default()
    };
    ext.apply_to_metadata(&mut meta).unwrap();
    let decoded = V2Ext::from_metadata(&meta).unwrap().unwrap();
    assert_eq!(decoded.work_item, Some(wi));
}

#[test]
fn two_layer_graph_gate_enforces_layer_separation_and_evidenced_by_ban() {
    // evidenced_by strictly rejects logical work_item: and task: targets (both layers).
    for bad_target in [
        "work_item:jira:OKDWH-1",
        "WORK_ITEM:local:T-001",
        "task:T-001",
        "TASK:legacy-1",
    ] {
        let rel = Relation::new("node:mem1", "evidenced_by", bad_target, "node:mem1");
        let err = validate_two_layer_relation(Some("memory"), "node:mem1", &rel).unwrap_err();
        assert!(err.to_string().contains("evidenced_by"), "{err}");
    }
    // External evidence refs remain allowed on semantic memory nodes.
    let good_ev = Relation::new("node:mem1", "evidenced_by", "doc:rfc-42", "node:mem1");
    validate_two_layer_relation(Some("memory"), "node:mem1", &good_ev).unwrap();

    // Layer 2 predicates rejected on non-work_item memory nodes.
    for pred in [
        "blocks",
        "parent_of",
        "relates_to",
        "duplicates",
        "implemented_by",
    ] {
        let rel = Relation::new("node:mem1", pred, "work_item:jira:OKDWH-1", "node:mem1");
        let err = validate_two_layer_relation(Some("memory"), "node:mem1", &rel).unwrap_err();
        assert!(err.to_string().contains(pred), "{err}");
    }

    // Memory -> work_item allowed via part_of with canonical work_item:<task_ref>.
    let part_of = Relation::new(
        "node:mem1",
        "part_of",
        "work_item:jira:OKDWH-1",
        "node:mem1",
    );
    validate_two_layer_relation(Some("memory"), "node:mem1", &part_of).unwrap();
    let bad_part_of = Relation::new("node:mem1", "part_of", "task:T-1", "node:mem1");
    assert!(validate_two_layer_relation(Some("memory"), "node:mem1", &bad_part_of).is_err());

    // work_item nodes allow Layer 2 edges ONLY between canonical work_item endpoints, no self-loops.
    let valid_l2 = Relation::new(
        "work_item:jira:OKDWH-1",
        "blocks",
        "work_item:local:T-002",
        "work_item:jira:OKDWH-1",
    );
    validate_two_layer_relation(Some("work_item"), "work_item:jira:OKDWH-1", &valid_l2).unwrap();

    // Reject self-loop.
    let self_loop = Relation::new(
        "work_item:local:T-001",
        "blocks",
        "work_item:local:T-001",
        "work_item:local:T-001",
    );
    assert!(
        validate_two_layer_relation(Some("work_item"), "work_item:local:T-001", &self_loop)
            .is_err()
    );

    // Reject bare ticket literal endpoint.
    let bare_target = Relation::new(
        "work_item:jira:OKDWH-1",
        "blocks",
        "OKDWH-2",
        "work_item:jira:OKDWH-1",
    );
    assert!(
        validate_two_layer_relation(Some("work_item"), "work_item:jira:OKDWH-1", &bare_target)
            .is_err()
    );

    // Reject Layer 1 predicate on work_item node.
    let l1_on_wi = Relation::new(
        "work_item:jira:OKDWH-1",
        "corroborates",
        "work_item:jira:OKDWH-2",
        "work_item:jira:OKDWH-1",
    );
    assert!(
        validate_two_layer_relation(Some("work_item"), "work_item:jira:OKDWH-1", &l1_on_wi)
            .is_err()
    );

    // Reject via write hygiene gate too.
    let mut mem = StoreMemory::atom("decision about ticket");
    mem.node_id = Some("node:mem-hygiene".into());
    mem.relations = vec![Relation::new(
        "node:mem-hygiene",
        "evidenced_by",
        "work_item:jira:OKDWH-1",
        "node:mem-hygiene",
    )];
    assert!(validate_write_hygiene(&mem, WriteHygieneOptions::default()).is_err());
}

#[test]
fn two_projects_minting_local_t001_stay_isolated_and_inverses_computed_at_read_time() {
    let mut proj_a_t1 = make_work_item_record("a-1", "proj-a", "local:T-001");
    let proj_a_t2 = make_work_item_record("a-2", "proj-a", "local:T-002");
    proj_a_t1.relations = vec![
        Relation::new(
            "work_item:local:T-001",
            "blocks",
            "work_item:local:T-002",
            "work_item:local:T-001",
        ),
        Relation::new(
            "work_item:local:T-001",
            "implemented_by",
            "work_item:gh-pr:owner/repo#42",
            "work_item:local:T-001",
        ),
        Relation::new(
            "work_item:local:T-001",
            "duplicates",
            "work_item:local:T-003",
            "work_item:local:T-001",
        ),
    ];

    // Second project independently mints local:T-001 with different edges.
    let mut proj_b_t1 = make_work_item_record("b-1", "proj-b", "local:T-001");
    proj_b_t1.relations = vec![Relation::new(
        "work_item:local:T-001",
        "parent_of",
        "work_item:local:T-009",
        "work_item:local:T-001",
    )];

    let all = vec![proj_a_t1, proj_a_t2, proj_b_t1];

    let key_a1 = WorkItemKey::new("col", "proj-a", "local:T-001").unwrap();
    let key_a2 = WorkItemKey::new("col", "proj-a", "local:T-002").unwrap();
    let key_a3 = WorkItemKey::new("col", "proj-a", "local:T-003").unwrap();
    let key_apr = WorkItemKey::new("col", "proj-a", "gh-pr:owner/repo#42").unwrap();
    let key_b1 = WorkItemKey::new("col", "proj-b", "local:T-001").unwrap();
    let key_b9 = WorkItemKey::new("col", "proj-b", "local:T-009").unwrap();

    // Verify isolation between proj-a and proj-b local:T-001.
    let edges_a1 = work_item_edges_for_key(&all, &key_a1);
    assert!(
        edges_a1
            .iter()
            .any(|e| e.predicate == "blocks" && e.object == "work_item:local:T-002" && !e.inverse)
    );
    assert!(!edges_a1.iter().any(|e| e.object == "work_item:local:T-009"));

    let edges_b1 = work_item_edges_for_key(&all, &key_b1);
    assert_eq!(edges_b1.len(), 1);
    assert_eq!(edges_b1[0].predicate, "parent_of");
    assert_eq!(edges_b1[0].object, "work_item:local:T-009");

    // Verify read-time inverses without duplicate stored edges.
    assert_eq!(inverse_work_item_predicate("blocks"), Some("blocked_by"));
    assert_eq!(inverse_work_item_predicate("parent_of"), Some("subtask_of"));
    assert_eq!(
        inverse_work_item_predicate("implemented_by"),
        Some("implements")
    );
    assert_eq!(
        inverse_work_item_predicate("duplicates"),
        Some("duplicated_by")
    );

    let edges_a2 = work_item_edges_for_key(&all, &key_a2);
    assert!(
        edges_a2.iter().any(|e| e.predicate == "blocked_by"
            && e.object == "work_item:local:T-001"
            && e.inverse)
    );

    let edges_a3 = work_item_edges_for_key(&all, &key_a3);
    assert!(edges_a3.iter().any(|e| e.predicate == "duplicated_by"
        && e.object == "work_item:local:T-001"
        && e.inverse));

    let edges_apr = work_item_edges_for_key(&all, &key_apr);
    assert!(
        edges_apr.iter().any(|e| e.predicate == "implements"
            && e.object == "work_item:local:T-001"
            && e.inverse)
    );

    let edges_b9 = work_item_edges_for_key(&all, &key_b9);
    assert!(
        edges_b9.iter().any(|e| e.predicate == "subtask_of"
            && e.object == "work_item:local:T-001"
            && e.inverse)
    );
}

#[test]
fn fallback_scan_discovers_secondary_over_16_and_overflow_parent_refs_over_64() {
    let mut records = Vec::new();
    let epic = TaskRef::parse("jira:OKDWH-1").unwrap();
    let key_epic = WorkItemKey::new("col", "oktech", "jira:OKDWH-1").unwrap();

    // Memory carrying > 16 secondary refs where target is the 20th ref.
    let mut sec_mem = make_memory_record("mem-sec-20", "oktech");
    let primary = TaskRef::parse("notion:BOT-1").unwrap();
    let mut wi = WorkItemRef::new(&primary);
    let mut sec_refs: Vec<String> = (1..=20).map(|i| format!("linear:ENG-{i}")).collect();
    sec_refs.push(epic.canonical.clone());
    wi.set_secondary_refs(sec_refs).unwrap();
    assert!(wi.has_overflow_refs);
    let ext = V2Ext {
        work_item: Some(wi),
        ..Default::default()
    };
    ext.apply_to_metadata(&mut sec_mem.metadata).unwrap();
    records.push(sec_mem);

    // 70 child work items carrying parent_ref = jira:OKDWH-1 (beyond MAX_RELATIONS_PER_RECORD = 64).
    for i in 1..=70 {
        let mut child =
            make_work_item_record(&format!("child-{i:03}"), "oktech", &format!("local:T-{i}"));
        let mut ext = V2Ext::from_metadata(&child.metadata).unwrap().unwrap();
        ext.work_item.as_mut().unwrap().parent_ref = Some(epic.canonical.clone());
        ext.apply_to_metadata(&mut child.metadata).unwrap();
        records.push(child);
    }

    // Wrong-scope record and control/compat point must never appear.
    let mut other_scope = make_work_item_record("other-1", "other-proj", "local:T-999");
    let mut o_ext = V2Ext::from_metadata(&other_scope.metadata)
        .unwrap()
        .unwrap();
    o_ext.work_item.as_mut().unwrap().parent_ref = Some(epic.canonical.clone());
    o_ext.apply_to_metadata(&mut other_scope.metadata).unwrap();
    records.push(other_scope);

    let mut compat = make_memory_record("__artesian_compat", "oktech");
    compat.task_id = Some(epic.canonical.clone());
    records.push(compat);

    // Paginate with page_limit = 30 -> expects 71 total (1 secondary + 70 children).
    let mut collected = Vec::new();
    let mut cursor = None;
    let mut saw_incomplete = false;
    loop {
        let page = scan_work_item_refs_page(
            &records,
            &key_epic,
            FallbackPageRequest {
                cursor,
                page_limit: 30,
            },
        );
        if page.incomplete {
            saw_incomplete = true;
            assert!(page.next_cursor.is_some());
        }
        collected.extend(page.items);
        cursor = page.next_cursor;
        if cursor.is_none() {
            break;
        }
    }
    assert!(saw_incomplete);
    assert_eq!(collected.len(), 71);
    assert!(
        collected
            .iter()
            .any(|m| m.record.id.as_str() == "mem-sec-20"
                && m.reasons.contains(&FallbackMatchReason::SecondaryRef))
    );
    assert_eq!(
        collected
            .iter()
            .filter(|m| m.reasons.contains(&FallbackMatchReason::ParentRef))
            .count(),
        70
    );

    // Overflow parent_ref edges also surface via work_item_edges_for_key.
    let edges = work_item_edges_for_key(&records, &key_epic);
    assert_eq!(
        edges
            .iter()
            .filter(|e| e.predicate == "parent_of" && !e.inverse)
            .count(),
        70
    );
}

struct StubBackend(Vec<MemoryRecord>);

impl MemoryBackend for StubBackend {
    fn find(&self, _query: MemoryQuery) -> BoxFuture<'_, MemoryResult<Vec<SearchHit>>> {
        async { Ok(Vec::new()) }.boxed()
    }
    fn store(&self, _memory: StoreMemory) -> BoxFuture<'_, MemoryResult<MemoryRecord>> {
        async { Err(aquifer::MemoryError::BackendUnavailable("stub".into())) }.boxed()
    }
    fn get_node(&self, _node_id: &str) -> BoxFuture<'_, MemoryResult<Option<MemoryRecord>>> {
        async { Ok(None) }.boxed()
    }
    fn neighbors_for_record(
        &self,
        _record: &MemoryRecord,
        _hops: usize,
    ) -> BoxFuture<'_, MemoryResult<Vec<MemoryRecord>>> {
        let recs = self.0.clone();
        async move { Ok(recs) }.boxed()
    }
    fn neighbors_scoped<'a>(
        &'a self,
        record: &'a MemoryRecord,
        hops: usize,
        _query: &'a MemoryQuery,
    ) -> BoxFuture<'a, MemoryResult<Vec<MemoryRecord>>> {
        self.neighbors_for_record(record, hops)
    }
}

#[tokio::test]
async fn expand_scoped_neighbors_excludes_work_items_by_default() {
    let seed = make_memory_record("seed", "proj-a");
    let mem_neighbor = make_memory_record("mem-n", "proj-a");
    let wi_neighbor = make_work_item_record("wi-n", "proj-a", "local:T-001");
    let backend = StubBackend(vec![mem_neighbor, wi_neighbor]);
    let query = MemoryQuery::new("q").with_project("proj-a");

    let default_expanded = expand_scoped_neighbors(
        &backend,
        vec![SearchHit::keyword(seed.clone(), 0.9)],
        1,
        &query,
    )
    .await
    .unwrap();
    assert_eq!(default_expanded.len(), 2, "work_item excluded by default");
    assert!(
        default_expanded
            .iter()
            .all(|h| h.record.id.as_str() != "wi-n")
    );

    let opted_in = expand_scoped_neighbors_with_options(
        &backend,
        vec![SearchHit::keyword(seed, 0.9)],
        1,
        &query,
        true,
    )
    .await
    .unwrap();
    assert_eq!(opted_in.len(), 3, "work_item included when opted in");
    assert!(opted_in.iter().any(|h| h.record.id.as_str() == "wi-n"));
}
