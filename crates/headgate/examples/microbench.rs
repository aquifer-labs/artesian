// SPDX-License-Identifier: Apache-2.0

//! Reproducible `--release` microbenchmarks for `headgate` hot paths.
//!
//! Run:
//! ```bash
//! cargo run --release -p headgate --example microbench
//! ```

use std::{
    hint::black_box,
    time::{Duration, Instant},
};

use headgate::{Compressor, ExtractiveCompressor, count_tokens};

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

#[tokio::main]
async fn main() {
    println!("| Workload | N | median ms | p95 ms | min ms | max ms | throughput |");
    println!("|---|---|---:|---:|---:|---:|---:|");

    let short = "Deterministic token counting check for Artesian headgate microbenchmark.";
    let t0 = Instant::now();
    let short_toks = black_box(count_tokens(short));
    let cold = t0.elapsed();
    let cold_stats = summarize(vec![cold]);
    print_row(
        "`count_tokens` (**cold init** + short)",
        &format!("1st call ({} B, {short_toks} tok)", short.len()),
        &cold_stats,
        &format!("{:.1}/s", 1_000.0 / cold_stats.median_ms),
    );

    let mut samples = Vec::with_capacity(100);
    for _ in 0..100 {
        let t = Instant::now();
        black_box(count_tokens(short));
        samples.push(t.elapsed());
    }
    let s = summarize(samples);
    print_row(
        "`count_tokens` (warm, short)",
        &format!("{} B", short.len()),
        &s,
        &format!("{:.1}/s", 1_000.0 / s.median_ms),
    );

    let medium =
        "Artesian tracks durable facts across sessions with strict scoping and bounded budgets. "
            .repeat(24);
    let mut samples = Vec::with_capacity(50);
    for _ in 0..50 {
        let t = Instant::now();
        black_box(count_tokens(&medium));
        samples.push(t.elapsed());
    }
    let s = summarize(samples);
    print_row(
        "`count_tokens` (warm, ~2 KB)",
        &format!("{} B", medium.len()),
        &s,
        &format!("{:.1}/s", 1_000.0 / s.median_ms),
    );

    let large = medium.repeat(60);
    let mut samples = Vec::with_capacity(20);
    for _ in 0..20 {
        let t = Instant::now();
        black_box(count_tokens(&large));
        samples.push(t.elapsed());
    }
    let s = summarize(samples);
    print_row(
        "`count_tokens` (warm, ~120 KB)",
        &format!("{} B", large.len()),
        &s,
        &format!(
            "{:.1} KiB/s",
            (large.len() as f64 / 1024.0) / (s.median_ms / 1_000.0)
        ),
    );

    let compressor = ExtractiveCompressor;
    let compress_input = (0..130)
        .map(|i| {
            format!(
                "Sentence {i} records an architectural decision, its latency impact, and rollback notes."
            )
        })
        .collect::<Vec<_>>()
        .join(" ");
    for _ in 0..3 {
        black_box(
            compressor
                .compress(&compress_input, 500)
                .await
                .expect("warmup compress"),
        );
    }
    let mut samples = Vec::with_capacity(30);
    for _ in 0..30 {
        let t = Instant::now();
        let out = black_box(
            compressor
                .compress(&compress_input, 500)
                .await
                .expect("compress"),
        );
        assert!(count_tokens(&out) <= 500);
        samples.push(t.elapsed());
    }
    let s = summarize(samples);
    print_row(
        "`ExtractiveCompressor::compress`",
        &format!("{} B -> 500 tok", compress_input.len()),
        &s,
        &format!("{:.1}/s", 1_000.0 / s.median_ms),
    );
}
