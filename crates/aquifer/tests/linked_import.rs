// SPDX-License-Identifier: Apache-2.0

//! Tests for import-time deterministic relation extraction (`relation_extraction = true`).
//!
//! Relation-extraction tests use the in-memory SQLite-vec backend.

#[cfg(feature = "sqlite-vec")]
use std::sync::Arc;

#[cfg(feature = "sqlite-vec")]
use aquifer::{
    MemoryBackend, MemoryQuery, MemoryResult, MemoryTier, SqliteVecVectorStore, StoreMemory,
    TextEmbedder, VectorMemoryBackend, VectorMemoryConfig,
};

// ── helpers ──────────────────────────────────────────────────────────────────

#[cfg(feature = "sqlite-vec")]
const TEST_DIMS: usize = 8;

#[cfg(feature = "sqlite-vec")]
struct TestEmbedder;

#[cfg(feature = "sqlite-vec")]
impl TextEmbedder for TestEmbedder {
    fn embed_query(&self, text: &str) -> MemoryResult<Vec<f32>> {
        Ok(test_vec(text))
    }
    fn embed_passage(&self, text: &str) -> MemoryResult<Vec<f32>> {
        Ok(test_vec(text))
    }
}

#[cfg(feature = "sqlite-vec")]
fn test_vec(text: &str) -> Vec<f32> {
    let mut v = vec![0.0f32; TEST_DIMS];
    for token in text.split_whitespace() {
        let idx = token
            .bytes()
            .fold(0usize, |h, b| h.wrapping_mul(31).wrapping_add(b as usize))
            % TEST_DIMS;
        v[idx] += 1.0;
    }
    let mag = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if mag > 0.0 {
        for x in &mut v {
            *x /= mag;
        }
    }
    v
}

/// Build a backend with `relation_extraction` set to the given value.
#[cfg(feature = "sqlite-vec")]
fn make_backend(
    collection: &str,
    relation_extraction: bool,
) -> VectorMemoryBackend<SqliteVecVectorStore> {
    let store = SqliteVecVectorStore::in_memory().expect("in-memory sqlite-vec");
    VectorMemoryBackend::with_embedder(
        store,
        VectorMemoryConfig {
            collection: collection.to_string(),
            dimensions: TEST_DIMS,
            ..VectorMemoryConfig::new(collection)
        }
        .with_relation_extraction(relation_extraction),
        Arc::new(TestEmbedder),
    )
    .expect("backend should construct")
}

#[cfg(feature = "sqlite-vec")]
fn atom_with_tags(content: &str, tags: Vec<&str>) -> StoreMemory {
    StoreMemory {
        content: content.to_string(),
        tags: tags.into_iter().map(str::to_string).collect(),
        metadata: Default::default(),
        tier: MemoryTier::L1Atom,
        node_id: None,
        created_at: None,
        scope: None,
        agent_id: None,
        session_id: None,
        task_id: None,
        user_id: None,
        project: None,
        source: None,
        author_id: None,
        confidence: None,
        record_kind: None,
        evidence_ref: None,
        supersedes_id: None,
        relations: Vec::new(),
    }
}

#[cfg(feature = "sqlite-vec")]
fn atom(content: &str) -> StoreMemory {
    atom_with_tags(content, Vec::new())
}

// ── Tests ─────────────────────────────────────────────────────────────────────

/// With `relation_extraction = true`, storing a memory extracts entity references into
/// `metadata["artesian.v2.ext"].entity_refs[]` without fabricating `mentions` edges in
/// `relations[]` (Law 4). Explicit curated relations remain queryable via `by_entity`.
#[cfg(feature = "sqlite-vec")]
#[tokio::test]
async fn import_with_relation_extraction_makes_by_entity_return_links() {
    let backend = make_backend("link-by-entity", true);

    // Content contains `RustLang` (PascalCase entity), tags contain `backend`.
    let memory = atom_with_tags("We use RustLang for all backend systems", vec!["backend"]);
    let stored = backend.store(memory).await.expect("store should succeed");

    // v2 contract: extracted entities go to entity_refs[], NEVER synthetic relations[].
    assert!(stored.relations.is_empty());
    let refs = aquifer::v2_ext::entity_refs_from_metadata(&stored.metadata);
    assert!(refs.contains(&"RustLang".to_string()), "got refs={refs:?}");
    assert!(refs.contains(&"backend".to_string()), "got refs={refs:?}");

    // Uncurated co-occurrences do not pollute semantic graph queries (`by_entity`).
    let by_rust = backend
        .by_entity("RustLang")
        .await
        .expect("by_entity should succeed");
    assert!(by_rust.is_empty());

    // Explicit curated relations are returned by `by_entity`.
    let mut linked = atom_with_tags("Curated link to RustLang runtime", vec!["backend"]);
    linked.relations = vec![aquifer::Relation::new(
        "node:curated",
        "corroborates",
        "RustLang",
        "node:curated",
    )];
    linked.node_id = Some("node:curated".to_string());
    backend.store(linked).await.expect("store linked");
    let by_curated = backend
        .by_entity("RustLang")
        .await
        .expect("by_entity should succeed");
    assert_eq!(by_curated.len(), 1);
    assert_eq!(by_curated[0].node_id, "node:curated");
}

/// With `relation_extraction = true`, records sharing an explicit curated relation entity are
/// reachable via `neighbors`, while uncurated `entity_refs[]` do not fabricate graph hops.
#[cfg(feature = "sqlite-vec")]
#[tokio::test]
async fn import_with_relation_extraction_makes_neighbors_return_linked_records() {
    let backend = make_backend("link-neighbors", true);

    let mut m1 = atom_with_tags("AquiferDB is our primary vector store", vec!["AquiferDB"]);
    m1.node_id = Some("node:r1".to_string());
    m1.relations = vec![aquifer::Relation::new(
        "node:r1",
        "corroborates",
        "AquiferDB",
        "node:r1",
    )];
    let mut m2 = atom_with_tags("AquiferDB supports multi-user tenancy", vec!["AquiferDB"]);
    m2.node_id = Some("node:r2".to_string());
    m2.relations = vec![aquifer::Relation::new(
        "node:r2",
        "extends",
        "AquiferDB",
        "node:r2",
    )];
    let r1 = backend.store(m1).await.expect("store r1");
    let r2 = backend.store(m2).await.expect("store r2");
    assert!(
        aquifer::v2_ext::entity_refs_from_metadata(&r1.metadata).contains(&"AquiferDB".to_string())
    );

    // Neighbors of r1 should include r2 via the explicit curated `AquiferDB` entity edge.
    let neighbors = backend
        .neighbors(&r1.node_id, 1)
        .await
        .expect("neighbors should succeed");
    let neighbor_ids: Vec<_> = neighbors.iter().map(|r| r.node_id.clone()).collect();
    assert!(
        neighbor_ids.contains(&r2.node_id),
        "neighbors of r1 should include r2 via shared curated relation; got {:?}",
        neighbor_ids
    );
}

/// With `relation_extraction = false` (`--no-link`), no deterministic relations are extracted,
/// so `by_entity` returns nothing for entities that were only in the content (not explicit relations).
#[cfg(feature = "sqlite-vec")]
#[tokio::test]
async fn import_without_relation_extraction_by_entity_returns_empty() {
    let backend = make_backend("no-link-by-entity", false);

    // Content has `RustLang` but no explicit relations were attached.
    backend
        .store(atom("We use RustLang for all backend services"))
        .await
        .expect("store should succeed");

    let by_rust = backend
        .by_entity("RustLang")
        .await
        .expect("by_entity should succeed");
    assert!(
        by_rust.is_empty(),
        "by_entity('RustLang') should return nothing when relation_extraction is off"
    );
}

/// Re-importing identical content is idempotent even with relation extraction enabled.
/// The second import must not create duplicate records or spurious relation entries.
#[cfg(feature = "sqlite-vec")]
#[tokio::test]
async fn import_with_relation_extraction_is_idempotent() {
    let backend = make_backend("link-idempotent", true);

    let memory = atom_with_tags("GraphQL powers our API layer", vec!["GraphQL"]);

    // First import.
    let r1 = backend
        .store(memory.clone())
        .await
        .expect("first store should succeed");
    // Second import of identical content.
    let r2 = backend
        .store(memory)
        .await
        .expect("second store should succeed");

    // Content-hash IDs must be the same (idempotent).
    assert_eq!(
        r1.id, r2.id,
        "second import of same content should return the same id"
    );

    // `by_entity` still returns exactly one hit, not two.
    let hits = backend
        .find(MemoryQuery::new("API layer").with_limit(20))
        .await
        .expect("find should succeed");
    let unique_ids: std::collections::BTreeSet<_> =
        hits.iter().map(|h| h.record.node_id.clone()).collect();
    assert_eq!(
        unique_ids.len(),
        1,
        "idempotent re-import should leave exactly one record"
    );
}

/// Bulk import (`bulk_store`) with `relation_extraction = true` extracts `entity_refs[]`
/// without fabricating `mentions` edges in `relations[]`.
#[cfg(feature = "sqlite-vec")]
#[tokio::test]
async fn bulk_import_with_relation_extraction_links_entities() {
    let backend = make_backend("bulk-link", true);

    let memories = vec![
        atom_with_tags("PostgreSQL stores our relational data", vec!["PostgreSQL"]),
        atom_with_tags(
            "PostgreSQL supports JSONB for document storage",
            vec!["PostgreSQL"],
        ),
    ];
    let report = backend.bulk_store(memories, 128).await;
    assert_eq!(report.stored, 2, "both records should be stored");
    assert!(report.failures.is_empty(), "no failures expected");

    let hits = backend
        .find(MemoryQuery::new("PostgreSQL").with_limit(10))
        .await
        .expect("find should succeed");
    assert_eq!(hits.len(), 2);
    for hit in &hits {
        assert!(hit.record.relations.is_empty());
        let refs = aquifer::v2_ext::entity_refs_from_metadata(&hit.record.metadata);
        assert!(
            refs.contains(&"PostgreSQL".to_string()),
            "expected PostgreSQL in entity_refs: {refs:?}"
        );
    }

    // No synthetic relations fabricated for `by_entity`.
    let by_pg = backend
        .by_entity("PostgreSQL")
        .await
        .expect("by_entity should succeed");
    assert!(by_pg.is_empty());
}

/// Guard for the LLM consolidation path: calling `consolidation_pass` with zero records and
/// no LLM must not fail and must produce a zeroed report.  This covers the no-LLM branch
/// that `consolidate_after_import` hits when no [acc.compressor/judge] is configured.
#[test]
fn consolidation_pass_with_no_records_returns_zeroed_report() {
    let records = vec![];
    let report = aquifer::consolidation_pass(&records, &aquifer::ConsolidationOptions::default());
    assert_eq!(report.input_records, 0);
    assert_eq!(report.output_claims, 0);
    assert_eq!(report.dedup_removed, 0);
}
