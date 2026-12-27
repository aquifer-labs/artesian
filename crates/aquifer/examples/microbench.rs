// SPDX-License-Identifier: Apache-2.0

//! Reproducible `--release` microbenchmarks for `aquifer` hot paths.
//!
//! Run:
//! ```bash
//! cargo run --release -p aquifer --no-default-features --features sqlite-vec --example microbench
//! ```

use std::{
    collections::BTreeMap,
    hint::black_box,
    time::{Duration, Instant},
};

use aquifer::{
    ChunkConfig, Distance, FilesBackend, Filter, MemoryBackend, MemoryId, MemoryQuery,
    MemoryRecord, MemoryTier, Relation, RrfOptions, SearchHit, SearchSource, SqliteVecVectorStore,
    SqliteVecVectorStoreConfig, StoreMemory, VectorCollection, VectorPoint, VectorSearch,
    VectorSearchSource, VectorStore, chunk_text,
    graph::{by_entity_node_ids, neighbor_node_ids, records_by_node_ids},
    reciprocal_rank_fusion, reconstruct_parent_chunks,
};
use artesian_test_support::TempDir;
use chrono::{TimeZone, Utc};

struct Stats {
    median_ms: f64,
    p95_ms: f64,
    min_ms: f64,
    max_ms: f64,
}

fn summarize(mut samples: Vec<Duration>) -> Stats {
    samples.sort();
    let n = samples.len();
    let to_ms = |d: Duration| d.as_secs_f64() * 1_000.0;
    let median_ms = if n % 2 == 1 {
        to_ms(samples[n / 2])
    } else {
        (to_ms(samples[n / 2 - 1]) + to_ms(samples[n / 2])) / 2.0
    };
    let p95_idx = ((n - 1) as f64 * 0.95).round() as usize;
    Stats {
        median_ms,
        p95_ms: to_ms(samples[p95_idx.min(n - 1)]),
        min_ms: to_ms(samples[0]),
        max_ms: to_ms(samples[n - 1]),
    }
}

fn print_row(name: &str, detail: &str, stats: &Stats, throughput: &str) {
    println!(
        "| {name} | {detail} | {:.3} | {:.3} | {:.3} | {:.3} | {throughput} |",
        stats.median_ms, stats.p95_ms, stats.min_ms, stats.max_ms
    );
}

fn bench_sync<F: FnMut()>(warmups: usize, iters: usize, mut f: F) -> Stats {
    for _ in 0..warmups {
        f();
    }
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        samples.push(t0.elapsed());
    }
    summarize(samples)
}

async fn bench_async<F, Fut>(warmups: usize, iters: usize, mut f: F) -> Stats
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = ()>,
{
    for _ in 0..warmups {
        f().await;
    }
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f().await;
        samples.push(t0.elapsed());
    }
    summarize(samples)
}

fn make_record(idx: usize, rel_count: usize, total: usize) -> MemoryRecord {
    let base = Utc.with_ymd_and_hms(2026, 6, 1, 12, 0, 0).unwrap();
    let node_id = format!("node:rec-{idx:05}");
    let mut relations = Vec::with_capacity(rel_count);
    for r in 0..rel_count {
        let target = (idx + r * 7 + 1) % total;
        let hub = format!("topic:cluster-{}", (idx + r) % 40);
        if r % 2 == 0 {
            relations.push(Relation::new(
                format!("node:{node_id}"),
                "relates_to",
                format!("node:node:rec-{target:05}"),
                node_id.clone(),
            ));
        } else {
            relations.push(Relation::new(
                format!("node:{node_id}"),
                "part_of",
                hub,
                node_id.clone(),
            ));
        }
    }
    let tag_group = format!("group-{}", idx % 10);
    let mut record = MemoryRecord::new(
        MemoryId::new(format!("rec-{idx:05}")),
        node_id,
        format!(
            "Record {idx} discusses retrieval pipeline latency, caching invariants, \
             vector quantization trade-offs, and deterministic chunk reconstruction \
             for cluster-{}. Примечание #{idx}.",
            idx % 40
        ),
        vec!["bench".to_string(), tag_group],
        BTreeMap::from([("kind".to_string(), "note".to_string())]),
        MemoryTier::L1Atom,
    );
    record.created_at = base + chrono::Duration::seconds(idx as i64);
    record.project = Some("bench".to_string());
    record.session_id = Some(format!("sess-{}", idx % 20));
    record.relations = relations;
    record
}

fn make_unit_vector(seed: usize, dim: usize) -> Vec<f32> {
    let mut vec = Vec::with_capacity(dim);
    let mut norm_sq = 0.0f32;
    let mut state = (seed as u64)
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1);
    for _ in 0..dim {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let val = ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
        norm_sq += val * val;
        vec.push(val);
    }
    let inv = 1.0 / norm_sq.sqrt().max(1e-6);
    for v in &mut vec {
        *v *= inv;
    }
    vec
}

fn make_points(count: usize, dim: usize, prefix: &str) -> Vec<VectorPoint> {
    (0..count)
        .map(|i| {
            let id = format!("{prefix}-{i:05}");
            let tag = format!("group-{}", i % 10);
            VectorPoint {
                id: id.clone(),
                vector: make_unit_vector(i + 1, dim),
                payload: serde_json::json!({
                    "id": id,
                    "node_id": format!("node:{prefix}-{i:05}"),
                    "content": format!(
                        "Benchmark memory {i} covering retrieval latency, FTS5 indexing, \
                         WAL durability, and sqlite-vec search filters in group {tag}."
                    ),
                    "tags": ["bench", tag],
                    "metadata": {},
                    "tier": "l1-atom",
                    "created_at": "2026-06-01T12:00:00Z",
                    "project": "bench",
                    "state": "active",
                }),
            }
        })
        .collect()
}

#[tokio::main]
async fn main() {
    println!("| Workload | N | median ms | p95 ms | min ms | max ms | throughput |");
    println!("|---|---|---:|---:|---:|---:|---:|");

    // 1. FilesBackend (1,000 files)
    let files_dir = TempDir::new("microbench-files");
    let backend = FilesBackend::new(files_dir.path()).with_track_access(false);
    for i in 0..1_000 {
        let mut memory = StoreMemory::atom(format!(
            "Record {i} discusses retrieval latency, caching invariants, and chunking \
             for cluster-{}. Примечание #{i}.",
            i % 40
        ));
        memory.tags = vec!["bench".to_string(), format!("group-{}", i % 10)];
        memory.node_id = Some(format!("node:file-{i:04}"));
        memory.project = Some("bench".to_string());
        memory.session_id = Some(format!("sess-{}", i % 20));
        if i > 0 {
            memory.relations.push(Relation::new(
                format!("node:node:file-{i:04}"),
                "part_of",
                format!("topic:cluster-{}", i % 40),
                format!("node:file-{i:04}"),
            ));
        }
        backend.store(memory).await.expect("store file record");
    }

    let s = bench_async(3, 20, || async {
        let mut q = MemoryQuery::new("retrieval latency cluster-12");
        q.limit = 10;
        q.project = Some("bench".to_string());
        q.track_access = Some(false);
        black_box(backend.find(q).await.expect("find keyword"));
    })
    .await;
    print_row(
        "`FilesBackend::find` (keyword, `track_access=false`)",
        "1,000 files",
        &s,
        &format!("{:.1}/s", 1_000.0 / s.median_ms),
    );

    let s = bench_async(3, 20, || async {
        let mut q = MemoryQuery::new("");
        q.limit = 20;
        q.project = Some("bench".to_string());
        q.tags = vec!["group-3".to_string()];
        q.track_access = Some(false);
        black_box(backend.find(q).await.expect("find tag"));
    })
    .await;
    print_row(
        "`FilesBackend::find` (tag filter / context)",
        "1,000 files",
        &s,
        &format!("{:.1}/s", 1_000.0 / s.median_ms),
    );

    let s = bench_async(3, 20, || async {
        let mut q = MemoryQuery::new("");
        q.limit = 1_000;
        q.project = Some("bench".to_string());
        q.track_access = Some(false);
        black_box(backend.scan_scoped_records(q, 200).await.expect("scan"));
    })
    .await;
    print_row(
        "`FilesBackend::scan_scoped_records` (list)",
        "1,000 files",
        &s,
        &format!("{:.1} rec/s", 1_000_000.0 / s.median_ms),
    );

    let s = bench_async(3, 20, || async {
        black_box(backend.neighbors("node:file-0010", 1).await.expect("n1"));
    })
    .await;
    print_row(
        "`FilesBackend::neighbors` (1-hop)",
        "1,000 files",
        &s,
        &format!("{:.1}/s", 1_000.0 / s.median_ms),
    );

    let s = bench_async(3, 20, || async {
        black_box(backend.neighbors("node:file-0010", 2).await.expect("n2"));
    })
    .await;
    print_row(
        "`FilesBackend::neighbors` (2-hop)",
        "1,000 files",
        &s,
        &format!("{:.1}/s", 1_000.0 / s.median_ms),
    );

    let s = bench_async(3, 20, || async {
        black_box(backend.get_node("node:file-0500").await.expect("get_node"));
    })
    .await;
    print_row(
        "`FilesBackend::get_node`",
        "1,000 files",
        &s,
        &format!("{:.1}/s", 1_000.0 / s.median_ms),
    );

    // 2. Graph (5,000 nodes / 25k edges)
    let records: Vec<MemoryRecord> = (0..5_000).map(|i| make_record(i, 5, 5_000)).collect();
    let s = bench_sync(3, 20, || {
        black_box(neighbor_node_ids(&records, "node:rec-00010", 1));
    });
    print_row(
        "`graph::neighbor_node_ids` (1-hop)",
        "5,000 nodes / 25k edges",
        &s,
        &format!("{:.1}/s", 1_000.0 / s.median_ms),
    );

    let s = bench_sync(3, 20, || {
        black_box(neighbor_node_ids(&records, "node:rec-00010", 2));
    });
    print_row(
        "`graph::neighbor_node_ids` (2-hop)",
        "5,000 nodes / 25k edges",
        &s,
        &format!("{:.1}/s", 1_000.0 / s.median_ms),
    );

    let target_ids: Vec<String> = (0..64)
        .map(|i| format!("node:rec-{:05}", i * 70 + 3))
        .collect();
    let s = bench_sync(3, 50, || {
        black_box(records_by_node_ids(&records, target_ids.clone()));
    });
    print_row(
        "`graph::records_by_node_ids`",
        "64 of 5,000 nodes",
        &s,
        &format!("{:.1} IDs/s", 64_000.0 / s.median_ms),
    );

    let s = bench_sync(3, 50, || {
        black_box(by_entity_node_ids(&records, "topic:cluster-7"));
    });
    print_row(
        "`graph::by_entity_node_ids`",
        "5,000 nodes / 25k edges",
        &s,
        &format!("{:.1}/s", 1_000.0 / s.median_ms),
    );

    // 3. Chunking (mixed UTF-8 Markdown ~104 KB)
    let section = "# Section\nThis paragraph mixes ASCII and UTF-8 (привет, 世界, 🚀) \
                   with URLs like https://example.com/a/b/c and bullet notes.\n\
                   - bullet one with deterministic tokens and metrics\n\
                   - bullet two explaining overlap handling across chunk boundaries.\n\n";
    let mut doc = String::new();
    while doc.len() < 104_500 {
        doc.push_str(section);
    }
    let cfg = ChunkConfig::default();
    let chunk_count = chunk_text(&doc, &cfg).len();
    let s = bench_sync(5, 50, || {
        black_box(chunk_text(&doc, &cfg));
    });
    print_row(
        "`chunking::chunk_text` (mixed UTF-8 Markdown)",
        &format!("{} B -> {chunk_count} chunks", doc.len()),
        &s,
        &format!(
            "{:.1} MiB/s",
            (doc.len() as f64 / (1024.0 * 1024.0)) / (s.median_ms / 1_000.0)
        ),
    );

    // 4. OKF reconstruct_parent_chunks (50 parents x 20 chunks = 1,000)
    let mut chunk_records = Vec::with_capacity(1_000);
    for p in 0..50 {
        let parent = format!("node:parent-{p:03}");
        for c in 1..=20 {
            let content = format!(
                "Parent {p} chunk {c} has distinct prose without overlapping tail words \
                 covering architecture decision {p}-{c}, invariants, and test notes."
            );
            let mut r = MemoryRecord::new(
                MemoryId::new(format!("p{p:03}-c{c:02}")),
                format!("{parent}-c{c:02}"),
                content,
                vec!["okf".to_string()],
                BTreeMap::from([
                    ("parent_node".to_string(), parent.clone()),
                    ("chunk_index".to_string(), c.to_string()),
                    ("chunk_count".to_string(), "20".to_string()),
                    ("okf_type".to_string(), "Reference".to_string()),
                ]),
                MemoryTier::L3Project,
            );
            r.project = Some("bench".to_string());
            chunk_records.push(r);
        }
    }
    let s = bench_sync(3, 20, || {
        black_box(reconstruct_parent_chunks(chunk_records.clone()));
    });
    print_row(
        "`okf::reconstruct_parent_chunks`",
        "50 parents x 20 chunks (1,000)",
        &s,
        &format!("{:.1} chunks/s", 1_000_000.0 / s.median_ms),
    );

    // 5. RRF (2 x 100 hits -> 20)
    let ch1: Vec<SearchHit> = (0..100)
        .map(|i| SearchHit {
            record: records[i].clone(),
            score: 1.0 / (i + 1) as f32,
            source: SearchSource::Keyword,
            telemetry: Default::default(),
        })
        .collect();
    let ch2: Vec<SearchHit> = (50..150)
        .map(|i| SearchHit {
            record: records[i].clone(),
            score: 1.0 / (i + 1) as f32,
            source: SearchSource::Vector,
            telemetry: Default::default(),
        })
        .collect();
    let opts = RrfOptions {
        rank_constant: 60.0,
        limit: 20,
    };
    let s = bench_sync(5, 100, || {
        black_box(reciprocal_rank_fusion(&[ch1.clone(), ch2.clone()], opts));
    });
    print_row(
        "`reciprocal_rank_fusion` (incl. input clone)",
        "2 x 100 hits -> 20",
        &s,
        &format!("{:.1} hits/s", 200_000.0 / s.median_ms),
    );

    // 6. sqlite-vec (384d f32, WAL)
    let db_dir = TempDir::new("microbench-sqlite");
    let db_path = db_dir.path().join("bench.db");
    let store = SqliteVecVectorStore::open(SqliteVecVectorStoreConfig::new(db_path))
        .expect("open sqlite-vec");
    store
        .ensure_collection(VectorCollection {
            name: "bench".to_string(),
            dimensions: 384,
            distance: Distance::Cosine,
            quantization: Default::default(),
        })
        .await
        .expect("ensure collection");

    let pts_200 = make_points(200, 384, "u200");
    let s = bench_async(1, 5, || async {
        store
            .upsert("bench", pts_200.clone())
            .await
            .expect("upsert 200");
    })
    .await;
    print_row(
        "`sqlite_vec::upsert` (384d f32, WAL)",
        "200 pts batch",
        &s,
        &format!("{:.1} pts/s", 200_000.0 / s.median_ms),
    );

    let del_ids: Vec<&str> = pts_200.iter().map(|p| p.id.as_str()).collect();
    let s = bench_async(1, 5, || async {
        store
            .upsert("bench", pts_200.clone())
            .await
            .expect("re-insert for delete");
        let t0 = Instant::now();
        store.delete_records("bench", &del_ids).expect("delete 200");
        black_box(t0.elapsed());
    })
    .await;
    // Measure pure delete_points separately (insert outside timer)
    let mut del_samples = Vec::with_capacity(5);
    for _ in 0..5 {
        store
            .upsert("bench", pts_200.clone())
            .await
            .expect("seed delete");
        let t0 = Instant::now();
        store.delete_records("bench", &del_ids).expect("delete 200");
        del_samples.push(t0.elapsed());
    }
    let del_stats = summarize(del_samples);
    let _ = s;

    let pts_1000 = make_points(1_000, 384, "p");
    let s = bench_async(0, 3, || async {
        store
            .upsert("bench", pts_1000.clone())
            .await
            .expect("upsert 1000");
    })
    .await;
    print_row(
        "`sqlite_vec::upsert` (384d f32, WAL)",
        "1,000 pts batch",
        &s,
        &format!("{:.1} pts/s", 1_000_000.0 / s.median_ms),
    );

    let qvec = make_unit_vector(999_999, 384);
    let s = bench_async(3, 30, || async {
        black_box(
            store
                .search(
                    "bench",
                    VectorSearch {
                        vector: Some(qvec.clone()),
                        text: None,
                        filter: Filter::default(),
                        limit: 10,
                        source: VectorSearchSource::Vector,
                    },
                )
                .await
                .expect("vec search"),
        );
    })
    .await;
    print_row(
        "`sqlite_vec::search` (vector, unfiltered)",
        "1,000 pts, k=10",
        &s,
        &format!("{:.1}/s", 1_000.0 / s.median_ms),
    );

    let mut tag_filter = Filter::default();
    tag_filter.must_eq("tags", "group-3");
    let s = bench_async(3, 30, || async {
        black_box(
            store
                .search(
                    "bench",
                    VectorSearch {
                        vector: Some(qvec.clone()),
                        text: None,
                        filter: tag_filter.clone(),
                        limit: 10,
                        source: VectorSearchSource::Vector,
                    },
                )
                .await
                .expect("vec search filtered"),
        );
    })
    .await;
    print_row(
        "`sqlite_vec::search` (vector + tag filter)",
        "1,000 pts, k=10",
        &s,
        &format!("{:.1}/s", 1_000.0 / s.median_ms),
    );

    let s = bench_async(3, 30, || async {
        black_box(
            store
                .search(
                    "bench",
                    VectorSearch {
                        vector: None,
                        text: Some("retrieval latency".to_string()),
                        filter: Filter::default(),
                        limit: 10,
                        source: VectorSearchSource::Keyword,
                    },
                )
                .await
                .expect("fts search"),
        );
    })
    .await;
    print_row(
        "`sqlite_vec::search` (FTS5 keyword)",
        "1,000 pts, k=10",
        &s,
        &format!("{:.1}/s", 1_000.0 / s.median_ms),
    );

    let s = bench_async(3, 30, || async {
        black_box(
            store
                .search(
                    "bench",
                    VectorSearch {
                        vector: None,
                        text: Some("retrieval latency".to_string()),
                        filter: tag_filter.clone(),
                        limit: 10,
                        source: VectorSearchSource::Keyword,
                    },
                )
                .await
                .expect("fts search filtered"),
        );
    })
    .await;
    print_row(
        "`sqlite_vec::search` (FTS5 + tag filter)",
        "1,000 pts, k=10",
        &s,
        &format!("{:.1}/s", 1_000.0 / s.median_ms),
    );

    let access_hits: Vec<SearchHit> = (0..10)
        .map(|i| SearchHit {
            record: records[i].clone(),
            score: 1.0,
            source: SearchSource::Vector,
            telemetry: Default::default(),
        })
        .collect();
    let now = Utc::now();
    let s = bench_async(3, 30, || async {
        store
            .record_access("bench", &access_hits, now)
            .await
            .expect("record_access");
    })
    .await;
    print_row(
        "`sqlite_vec::record_access` (WAL tx)",
        "10 hits",
        &s,
        &format!("{:.1} hits/s", 10_000.0 / s.median_ms),
    );

    print_row(
        "`sqlite_vec::delete_points` (WAL tx)",
        "200 pts batch",
        &del_stats,
        &format!("{:.1} pts/s", 200_000.0 / del_stats.median_ms),
    );
}
