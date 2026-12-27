// SPDX-License-Identifier: Apache-2.0

//! ART-22 evaluation primitives:
//!
//! - **DolphinBench-style action Pareto frontier** — selects non-dominated controller/retriever
//!   arms that maximize `recall_at_k` and `task_success` while minimizing `avg_tokens` and
//!   `p95_latency_ms`.
//! - **`lexical_v1` sparse + dense RRF baseline (`k = 60`)** — deterministic pure-Rust encoder
//!   matching `aquifer::graphrag::sparse_encode_lexical` (SHA-256 token hashing into `u32`
//!   big-endian indices with `1 + ln(tf)` weights), scored with corpus IDF and fused with a
//!   dense ranking channel via reciprocal rank fusion.
//! - **`task_refs[]` OR-gate evaluation** — evaluates exact [`WorkItemKey`] recall, precision,
//!   cross-tenant/cross-scope leak rate, and the two ART-22 index-activation arms
//!   (`multi_ref_ratio > 10%` OR `unindexed_p95_ms > 150 ms`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::{Deserialize, Serialize};

/// Default reciprocal rank fusion constant matching Artesian's retrieval contract.
pub const RRF_K_DEFAULT: f64 = 60.0;

/// ART-22 OR-gate arm 1 threshold: fraction of corpus records carrying `>= 2` canonical refs.
pub const ART22_MULTI_REF_THRESHOLD: f64 = 0.10;

/// ART-22 OR-gate arm 2 threshold: unindexed `task_refs` scan p95 latency in milliseconds.
pub const ART22_UNINDEXED_P95_MS_THRESHOLD: f64 = 150.0;

/// Measured action-level metrics for one evaluation arm (DolphinBench-style trade-off point).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActionArmMetrics {
    pub arm_name: String,
    pub recall_at_k: f64,
    pub task_success: f64,
    pub avg_tokens: f64,
    pub p95_latency_ms: f64,
    pub action_cost_ratio: f64,
}

impl ActionArmMetrics {
    pub fn new(
        arm_name: impl Into<String>,
        recall_at_k: f64,
        task_success: f64,
        avg_tokens: f64,
        p95_latency_ms: f64,
        action_cost_ratio: f64,
    ) -> Self {
        Self {
            arm_name: arm_name.into(),
            recall_at_k,
            task_success,
            avg_tokens,
            p95_latency_ms,
            action_cost_ratio,
        }
    }

    /// Returns `true` when every numeric metric is finite (guards against `NaN`/`Inf`).
    pub fn is_finite(&self) -> bool {
        self.recall_at_k.is_finite()
            && self.task_success.is_finite()
            && self.avg_tokens.is_finite()
            && self.p95_latency_ms.is_finite()
            && self.action_cost_ratio.is_finite()
    }

    /// Strict Pareto dominance: `self` is at least as good on all four primary objectives
    /// (maximize `recall_at_k`/`task_success`, minimize `avg_tokens`/`p95_latency_ms`) and
    /// strictly better on at least one.
    fn dominates(&self, other: &Self) -> bool {
        let no_worse = self.recall_at_k >= other.recall_at_k
            && self.task_success >= other.task_success
            && self.avg_tokens <= other.avg_tokens
            && self.p95_latency_ms <= other.p95_latency_ms;
        let strictly_better = self.recall_at_k > other.recall_at_k
            || self.task_success > other.task_success
            || self.avg_tokens < other.avg_tokens
            || self.p95_latency_ms < other.p95_latency_ms;
        no_worse && strictly_better
    }
}

/// Compute the deterministic non-dominated Pareto frontier over `arms`.
///
/// Points containing `NaN` or `Inf` in any metric are excluded so dominance checks and sorting
/// remain total and deterministic. Returned references are ordered by `recall_at_k` desc,
/// `task_success` desc, `avg_tokens` asc, `p95_latency_ms` asc, `action_cost_ratio` asc,
/// and `arm_name` asc.
pub fn pareto_frontier(arms: &[ActionArmMetrics]) -> Vec<&ActionArmMetrics> {
    let finite: Vec<&ActionArmMetrics> = arms.iter().filter(|arm| arm.is_finite()).collect();
    let mut frontier: Vec<&ActionArmMetrics> = finite
        .iter()
        .copied()
        .filter(|candidate| !finite.iter().any(|other| other.dominates(candidate)))
        .collect();

    frontier.sort_by(|left, right| {
        right
            .recall_at_k
            .total_cmp(&left.recall_at_k)
            .then_with(|| right.task_success.total_cmp(&left.task_success))
            .then_with(|| left.avg_tokens.total_cmp(&right.avg_tokens))
            .then_with(|| left.p95_latency_ms.total_cmp(&right.p95_latency_ms))
            .then_with(|| left.action_cost_ratio.total_cmp(&right.action_cost_ratio))
            .then_with(|| left.arm_name.cmp(&right.arm_name))
    });
    frontier
}

/// Candidate document scored by [`lexical_v1_rrf_rank`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LexicalV1Candidate {
    pub id: String,
    pub content: String,
    pub dense_score: f64,
}

impl LexicalV1Candidate {
    pub fn new(id: impl Into<String>, content: impl Into<String>, dense_score: f64) -> Self {
        Self {
            id: id.into(),
            content: content.into(),
            dense_score,
        }
    }
}

/// Ranked candidate produced by [`lexical_v1_rrf_rank`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RankedCandidate {
    pub id: String,
    pub lexical_score: f64,
    pub dense_score: Option<f64>,
    pub lexical_rank: Option<usize>,
    pub dense_rank: Option<usize>,
    pub rrf_score: f64,
}

/// Tie-breaking policy for equal RRF scores (matching `aquifer::rrf::fuse_channels`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TiePolicy {
    /// Prefer lexical-channel hits on exact RRF score ties (`prefer_keyword = true`).
    #[default]
    PreferLexical,
    /// Order exact RRF score ties deterministically by ascending ID (`prefer_keyword = false`).
    IdAsc,
}

/// Pure-Rust SHA-256 (FIPS 180-4) so `gauge` matches `aquifer::graphrag::sparse_encode_lexical`
/// bit-for-bit without adding a dependency to `crates/gauge/Cargo.toml`.
fn sha256(bytes: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (bytes.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity((bytes.len() + 9).div_ceil(64) * 64);
    padded.extend_from_slice(bytes);
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for block in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, word) in w.iter_mut().take(16).enumerate() {
            let offset = i * 4;
            *word = u32::from_be_bytes([
                block[offset],
                block[offset + 1],
                block[offset + 2],
                block[offset + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    let mut out = [0u8; 32];
    for (i, word) in state.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Deterministic IDF-ready sparse encoding matching Qdrant's `lexical_v1` schema
/// (`aquifer::graphrag::sparse_encode_lexical`).
pub fn lexical_v1_sparse_encode(text: &str) -> Vec<(u32, f32)> {
    let mut counts = BTreeMap::<u32, f32>::new();
    for token in text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|token| !token.is_empty())
    {
        let digest = sha256(token.to_lowercase().as_bytes());
        let index = u32::from_be_bytes([digest[0], digest[1], digest[2], digest[3]]);
        *counts.entry(index).or_default() += 1.0;
    }
    counts
        .into_iter()
        .map(|(index, count)| (index, 1.0 + count.ln()))
        .collect()
}

/// Score candidates with deterministic `lexical_v1` IDF-weighted sparse matching and fuse with
/// the dense score channel using reciprocal rank fusion (`1 / (k + rank_1based)`).
///
/// Convenience wrapper over [`lexical_v1_rrf_rank_with_tie_policy`] using
/// [`TiePolicy::PreferLexical`].
pub fn lexical_v1_rrf_rank(
    query: &str,
    candidates: &[LexicalV1Candidate],
    rrf_k: f64,
    limit: usize,
) -> Vec<RankedCandidate> {
    lexical_v1_rrf_rank_with_tie_policy(query, candidates, rrf_k, limit, TiePolicy::PreferLexical)
}

/// Score candidates with deterministic `lexical_v1` IDF-weighted sparse matching and fuse with
/// the dense score channel using reciprocal rank fusion (`1 / (k + rank_1based)`).
///
/// Deduplicates candidates by `id` before RRF (keeping the highest finite dense score and the
/// highest lexical score per ID), matching `aquifer::rrf::fuse_channels`. Absent or non-finite
/// dense scores are emitted as `None` (never `NaN` in JSON).
pub fn lexical_v1_rrf_rank_with_tie_policy(
    query: &str,
    candidates: &[LexicalV1Candidate],
    rrf_k: f64,
    limit: usize,
    tie_policy: TiePolicy,
) -> Vec<RankedCandidate> {
    if candidates.is_empty() || limit == 0 {
        return Vec::new();
    }
    let k = if rrf_k.is_finite() && rrf_k >= 0.0 {
        rrf_k
    } else {
        RRF_K_DEFAULT
    };

    let query_vec = lexical_v1_sparse_encode(query);
    let doc_vecs: Vec<BTreeMap<u32, f32>> = candidates
        .iter()
        .map(|cand| {
            lexical_v1_sparse_encode(&cand.content)
                .into_iter()
                .collect()
        })
        .collect();

    // Document frequency across the candidate corpus for IDF weighting (`Modifier::Idf`).
    // Deduplicate identical IDs when computing DF so repeated rows do not skew IDF.
    let mut seen_df_ids = BTreeMap::<&str, BTreeSet<u32>>::new();
    for (cand, vec) in candidates.iter().zip(&doc_vecs) {
        let entry = seen_df_ids.entry(cand.id.as_str()).or_default();
        for index in vec.keys() {
            entry.insert(*index);
        }
    }
    let mut df = BTreeMap::<u32, usize>::new();
    for indices in seen_df_ids.values() {
        for index in indices {
            *df.entry(*index).or_default() += 1;
        }
    }
    let corpus_size = seen_df_ids.len() as f64;

    // Deduplicate candidates by ID before ranking, keeping the best score per channel.
    struct DedupEntry<'a> {
        id: &'a str,
        best_lexical_score: f64,
        best_dense_score: Option<f64>,
    }
    let mut dedup_map = BTreeMap::<&str, DedupEntry<'_>>::new();
    for (cand, doc_vec) in candidates.iter().zip(&doc_vecs) {
        let mut lex_sum = 0.0f64;
        for (index, q_weight) in &query_vec {
            if let Some(d_weight) = doc_vec.get(index) {
                let doc_freq = *df.get(index).unwrap_or(&0) as f64;
                let idf = ((corpus_size + 1.0) / (doc_freq + 1.0)).ln() + 1.0;
                lex_sum += f64::from(*q_weight) * f64::from(*d_weight) * idf;
            }
        }
        let finite_dense = cand.dense_score.is_finite().then_some(cand.dense_score);
        dedup_map
            .entry(cand.id.as_str())
            .and_modify(|entry| {
                if lex_sum.is_finite() && lex_sum > entry.best_lexical_score {
                    entry.best_lexical_score = lex_sum;
                }
                if let Some(d) = finite_dense {
                    entry.best_dense_score = Some(match entry.best_dense_score {
                        Some(prev) if prev >= d => prev,
                        _ => d,
                    });
                }
            })
            .or_insert(DedupEntry {
                id: cand.id.as_str(),
                best_lexical_score: if lex_sum.is_finite() { lex_sum } else { 0.0 },
                best_dense_score: finite_dense,
            });
    }
    let dedup: Vec<DedupEntry<'_>> = dedup_map.into_values().collect();

    // 1-based lexical channel ranks (only candidates with positive lexical overlap enter).
    let mut lexical_order: Vec<usize> = (0..dedup.len())
        .filter(|&i| dedup[i].best_lexical_score > 0.0 && dedup[i].best_lexical_score.is_finite())
        .collect();
    lexical_order.sort_by(|&left, &right| {
        dedup[right]
            .best_lexical_score
            .total_cmp(&dedup[left].best_lexical_score)
            .then_with(|| dedup[left].id.cmp(dedup[right].id))
    });
    let mut lexical_ranks = vec![None; dedup.len()];
    for (pos, idx) in lexical_order.into_iter().enumerate() {
        lexical_ranks[idx] = Some(pos + 1);
    }

    // 1-based dense channel ranks (non-finite dense scores are excluded from dense RRF).
    let mut dense_order: Vec<usize> = (0..dedup.len())
        .filter(|&i| dedup[i].best_dense_score.is_some())
        .collect();
    dense_order.sort_by(|&left, &right| {
        dedup[right]
            .best_dense_score
            .unwrap()
            .total_cmp(&dedup[left].best_dense_score.unwrap())
            .then_with(|| dedup[left].id.cmp(dedup[right].id))
    });
    let mut dense_ranks = vec![None; dedup.len()];
    for (pos, idx) in dense_order.into_iter().enumerate() {
        dense_ranks[idx] = Some(pos + 1);
    }

    let mut ranked: Vec<RankedCandidate> = dedup
        .iter()
        .enumerate()
        .filter_map(|(i, entry)| {
            let lex_rank = lexical_ranks[i];
            let den_rank = dense_ranks[i];
            if lex_rank.is_none() && den_rank.is_none() {
                return None;
            }
            let rrf_lex = lex_rank.map_or(0.0, |rank| 1.0 / (k + rank as f64));
            let rrf_den = den_rank.map_or(0.0, |rank| 1.0 / (k + rank as f64));
            Some(RankedCandidate {
                id: entry.id.to_string(),
                lexical_score: entry.best_lexical_score,
                dense_score: entry.best_dense_score,
                lexical_rank: lex_rank,
                dense_rank: den_rank,
                rrf_score: rrf_lex + rrf_den,
            })
        })
        .collect();

    ranked.sort_by(|left, right| {
        right
            .rrf_score
            .total_cmp(&left.rrf_score)
            .then_with(|| match tie_policy {
                TiePolicy::PreferLexical => right
                    .lexical_rank
                    .is_some()
                    .cmp(&left.lexical_rank.is_some()),
                TiePolicy::IdAsc => std::cmp::Ordering::Equal,
            })
            .then_with(|| left.id.cmp(&right.id))
    });
    ranked.truncate(limit);
    ranked
}

/// Qualified identity for a work item matching `aquifer::task_ref::WorkItemKey`.
///
/// Keying by `(collection, resolved_scope, canonical_task_ref)` prevents collisions when two
/// projects or tenants independently mint the same bare `task_ref` (e.g., `local:T-001`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct WorkItemKey {
    pub collection: String,
    pub resolved_scope: String,
    pub canonical_task_ref: String,
}

impl<'de> Deserialize<'de> for WorkItemKey {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct RawWorkItemKey {
            collection: String,
            resolved_scope: String,
            canonical_task_ref: String,
        }
        let raw = RawWorkItemKey::deserialize(deserializer)?;
        WorkItemKey::new(raw.collection, raw.resolved_scope, raw.canonical_task_ref).ok_or_else(
            || {
                serde::de::Error::custom(
                    "invalid WorkItemKey: collection, resolved_scope, and canonical_task_ref must be valid",
                )
            },
        )
    }
}

impl WorkItemKey {
    /// Validate and construct a qualified [`WorkItemKey`].
    ///
    /// Rejects empty `collection`, empty `resolved_scope`, or task refs that are not valid
    /// `<provider>:<key>` pairs (provider normalized to ASCII lowercase).
    pub fn new(
        collection: impl Into<String>,
        resolved_scope: impl Into<String>,
        canonical_task_ref: impl Into<String>,
    ) -> Option<Self> {
        let collection = collection.into().trim().to_string();
        let resolved_scope = resolved_scope.into().trim().to_string();
        let raw_ref = canonical_task_ref.into();
        let canonical_task_ref = normalize_canonical_task_ref(&raw_ref)?;
        if collection.is_empty() || resolved_scope.is_empty() {
            return None;
        }
        Some(Self {
            collection,
            resolved_scope,
            canonical_task_ref,
        })
    }
}

impl fmt::Display for WorkItemKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}::{}::{}",
            self.collection, self.resolved_scope, self.canonical_task_ref
        )
    }
}

fn normalize_canonical_task_ref(raw: &str) -> Option<String> {
    if raw.chars().any(char::is_control) {
        return None;
    }
    let trimmed = raw.trim();
    let (provider_raw, key_raw) = trimmed.split_once(':')?;
    let provider = provider_raw.trim().to_ascii_lowercase();
    if provider.is_empty()
        || !provider.split('-').all(|seg| {
            !seg.is_empty()
                && seg
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
        })
    {
        return None;
    }
    let key = key_raw.trim();
    if key.is_empty()
        || key.chars().any(|ch| {
            ch.is_control()
                || ch.is_ascii_whitespace()
                || matches!(ch, '?' | '&' | '"' | '\'' | '\\')
        })
    {
        return None;
    }
    let normalized_key = match provider.as_str() {
        "jira" | "notion" | "linear" => {
            let upper = key.to_ascii_uppercase();
            if !is_ticket_key(&upper, 10) {
                return None;
            }
            upper
        }
        "asana" => {
            let upper = key.to_ascii_uppercase();
            let all_digits =
                (1..=20).contains(&upper.len()) && upper.bytes().all(|b| b.is_ascii_digit());
            if !all_digits && !is_ticket_key(&upper, 12) {
                return None;
            }
            upper
        }
        "trello" => {
            let upper = key.to_ascii_uppercase();
            let (prefix, digits) = upper.split_once('-')?;
            if !(1..=24).contains(&prefix.len())
                || !prefix
                    .bytes()
                    .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
                || !(1..=10).contains(&digits.len())
                || !digits.bytes().all(|b| b.is_ascii_digit())
            {
                return None;
            }
            upper
        }
        "gh" | "gh-pr" => {
            let lower = key.to_ascii_lowercase();
            let (owner_repo, num) = lower.split_once('#')?;
            let (owner, repo) = owner_repo.split_once('/')?;
            if !(1..=39).contains(&owner.len())
                || !owner
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
                || !(1..=100).contains(&repo.len())
                || !repo.bytes().all(|b| {
                    b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'_' | b'-')
                })
                || !(1..=10).contains(&num.len())
                || !num.bytes().all(|b| b.is_ascii_digit())
            {
                return None;
            }
            lower
        }
        "obs" => {
            if key.starts_with('/') || key.contains('\\') {
                return None;
            }
            let (path_raw, anchor_raw) = key.split_once('#')?;
            let mut path_no_md = path_raw;
            while let Some(stripped) = path_no_md.strip_suffix(".md") {
                path_no_md = stripped;
            }
            if path_no_md.is_empty() {
                return None;
            }
            let mut segs = Vec::new();
            for seg in path_no_md.split('/') {
                if seg.is_empty()
                    || seg == "."
                    || seg == ".."
                    || !seg
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
                {
                    return None;
                }
                segs.push(seg);
            }
            let anchor_trimmed = anchor_raw.trim();
            if anchor_trimmed.is_empty()
                || !anchor_trimmed
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
            {
                return None;
            }
            let anchor_upper = anchor_trimmed.to_ascii_uppercase();
            let anchor = if is_local_t_key(&anchor_upper).is_some() {
                anchor_upper
            } else {
                anchor_trimmed.to_string()
            };
            format!("{}#{anchor}", segs.join("/"))
        }
        "local" => {
            let upper = key.to_ascii_uppercase();
            let digits = is_local_t_key(&upper)?;
            let stripped = digits.trim_start_matches('0');
            let num_str = if stripped.is_empty() { "0" } else { stripped };
            let padded = if num_str.len() < 3 {
                format!("{num_str:0>3}")
            } else {
                num_str.to_string()
            };
            format!("T-{padded}")
        }
        _ => {
            if !key.is_ascii() {
                return None;
            }
            key.to_string()
        }
    };
    let canonical = format!("{provider}:{normalized_key}");
    // Match `aquifer::task_ref::MAX_WORK_ITEM_NODE_CHARS` (`"work_item:".len() + canonical <= 128`).
    if "work_item:".len() + canonical.chars().count() > 128 {
        return None;
    }
    Some(canonical)
}

fn is_ticket_key(upper: &str, max_digits: usize) -> bool {
    let Some((prefix, digits)) = upper.split_once('-') else {
        return false;
    };
    if !(1..=max_digits).contains(&digits.len()) || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    let alpha_prefix_len = prefix
        .bytes()
        .take_while(|b| b.is_ascii_uppercase())
        .count();
    (1..=10).contains(&alpha_prefix_len)
        && prefix
            .bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
}

fn is_local_t_key(upper: &str) -> Option<&str> {
    let rest = upper.strip_prefix("T-")?;
    if (1..=10).contains(&rest.len()) && rest.bytes().all(|b| b.is_ascii_digit()) {
        Some(rest)
    } else {
        None
    }
}

/// Corpus record carrying projected `task_refs[]` inside a single tenant/collection/scope.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskRefRecord {
    pub record_id: String,
    pub tenant_partition: String,
    pub collection: String,
    pub resolved_scope: String,
    pub task_refs: Vec<String>,
}

impl TaskRefRecord {
    pub fn new(
        record_id: impl Into<String>,
        tenant_partition: impl Into<String>,
        collection: impl Into<String>,
        resolved_scope: impl Into<String>,
        task_refs: Vec<String>,
    ) -> Self {
        Self {
            record_id: record_id.into(),
            tenant_partition: tenant_partition.into(),
            collection: collection.into(),
            resolved_scope: resolved_scope.into(),
            task_refs,
        }
    }

    /// Resolve all valid canonical `task_refs` into exact [`WorkItemKey`]s scoped to this record.
    pub fn work_item_keys(&self) -> BTreeSet<WorkItemKey> {
        self.task_refs
            .iter()
            .filter_map(|raw| WorkItemKey::new(&self.collection, &self.resolved_scope, raw))
            .collect()
    }
}

/// One exact-`WorkItemKey` retrieval query for the ART-22 `task_refs[]` OR-gate evaluation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskRefQuery {
    pub query_id: String,
    pub tenant_partition: String,
    pub target: WorkItemKey,
    pub retrieved_record_ids: Vec<String>,
}

impl TaskRefQuery {
    pub fn new(
        query_id: impl Into<String>,
        tenant_partition: impl Into<String>,
        target: WorkItemKey,
        retrieved_record_ids: Vec<String>,
    ) -> Self {
        Self {
            query_id: query_id.into(),
            tenant_partition: tenant_partition.into(),
            target,
            retrieved_record_ids,
        }
    }
}

/// Aggregate report from [`evaluate_task_refs_or_gate`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskRefOrGateReport {
    pub queries: usize,
    pub recall: f64,
    pub precision: f64,
    pub leak_count: usize,
    pub unknown_id_count: usize,
    pub leak_rate: f64,
    pub multi_ref_ratio: f64,
    pub unindexed_p95_ms: Option<f64>,
    pub multi_ref_arm_triggered: bool,
    pub latency_arm_triggered: bool,
    pub activate_task_refs_index: bool,
    pub passed_isolation: bool,
}

/// Qualified corpus identity `(tenant_partition, collection, resolved_scope, record_id)`.
type QualifiedRecordKey<'a> = (&'a str, &'a str, &'a str, &'a str);

/// Strict variant of [`evaluate_task_refs_or_gate`] that rejects duplicate or ambiguous record IDs
/// with an explicit error (order-independent) and treats unknown retrieved IDs as isolation
/// failures (`unknown_id_count > 0` fails `passed_isolation`).
pub fn try_evaluate_task_refs_or_gate(
    corpus: &[TaskRefRecord],
    queries: &[TaskRefQuery],
    unindexed_p95_ms: Option<f64>,
) -> Result<TaskRefOrGateReport, String> {
    let mut qualified_index = BTreeMap::<QualifiedRecordKey<'_>, &TaskRefRecord>::new();
    let mut id_owners = BTreeMap::<&str, BTreeSet<(&str, &str, &str)>>::new();
    let mut duplicate_keys = BTreeSet::<String>::new();
    let mut multi_ref_records = 0usize;

    for record in corpus {
        let collection = record.collection.trim();
        let resolved_scope = record.resolved_scope.trim();
        let qkey: QualifiedRecordKey<'_> = (
            record.tenant_partition.as_str(),
            collection,
            resolved_scope,
            record.record_id.as_str(),
        );
        if qualified_index.insert(qkey, record).is_some() {
            duplicate_keys.insert(format!("{}::{}::{}::{}", qkey.0, qkey.1, qkey.2, qkey.3));
        } else if record.work_item_keys().len() >= 2 {
            multi_ref_records += 1;
        }
        id_owners
            .entry(record.record_id.as_str())
            .or_default()
            .insert((record.tenant_partition.as_str(), collection, resolved_scope));
    }

    if !duplicate_keys.is_empty() {
        return Err(format!(
            "duplicate corpus record key(s): {}",
            duplicate_keys.into_iter().collect::<Vec<_>>().join(", ")
        ));
    }
    let ambiguous_ids: Vec<String> = id_owners
        .iter()
        .filter(|(_, owners)| owners.len() > 1)
        .map(|(id, _)| (*id).to_string())
        .collect();
    if !ambiguous_ids.is_empty() {
        return Err(format!(
            "ambiguous bare record_id(s) shared across tenant/collection/scope boundaries: {}",
            ambiguous_ids.join(", ")
        ));
    }

    let by_id: BTreeMap<&str, &TaskRefRecord> = qualified_index
        .values()
        .map(|rec| (rec.record_id.as_str(), *rec))
        .collect();
    let multi_ref_ratio = if qualified_index.is_empty() {
        0.0
    } else {
        multi_ref_records as f64 / qualified_index.len() as f64
    };

    let mut recall_sum = 0.0f64;
    let mut precision_sum = 0.0f64;
    let mut total_retrieved = 0usize;
    let mut leak_count = 0usize;
    let mut unknown_id_count = 0usize;

    for query in queries {
        let target = WorkItemKey::new(
            &query.target.collection,
            &query.target.resolved_scope,
            &query.target.canonical_task_ref,
        )
        .ok_or_else(|| {
            format!(
                "invalid query target WorkItemKey in query {:?}: {}",
                query.query_id, query.target
            )
        })?;
        let gold: BTreeSet<&str> = qualified_index
            .values()
            .filter(|record| {
                record.tenant_partition == query.tenant_partition
                    && record.collection.trim() == target.collection
                    && record.resolved_scope.trim() == target.resolved_scope
                    && record.work_item_keys().contains(&target)
            })
            .map(|record| record.record_id.as_str())
            .collect();

        let retrieved: BTreeSet<&str> = query
            .retrieved_record_ids
            .iter()
            .map(String::as_str)
            .collect();
        let mut true_positives = 0usize;
        for record_id in &retrieved {
            total_retrieved += 1;
            let Some(record) = by_id.get(record_id) else {
                unknown_id_count += 1;
                continue;
            };
            let same_boundary = record.tenant_partition == query.tenant_partition
                && record.collection.trim() == target.collection
                && record.resolved_scope.trim() == target.resolved_scope;
            if !same_boundary {
                leak_count += 1;
                continue;
            }
            if gold.contains(record_id) {
                true_positives += 1;
            }
        }

        let q_recall = if gold.is_empty() {
            1.0
        } else {
            true_positives as f64 / gold.len() as f64
        };
        let q_precision = if retrieved.is_empty() {
            if gold.is_empty() { 1.0 } else { 0.0 }
        } else {
            true_positives as f64 / retrieved.len() as f64
        };
        recall_sum += q_recall;
        precision_sum += q_precision;
    }

    let (recall, precision) = if queries.is_empty() {
        (0.0, 0.0)
    } else {
        (
            recall_sum / queries.len() as f64,
            precision_sum / queries.len() as f64,
        )
    };
    let leak_rate = if total_retrieved == 0 {
        0.0
    } else {
        leak_count as f64 / total_retrieved as f64
    };

    let clean_p95 = unindexed_p95_ms.filter(|value| value.is_finite());
    let multi_ref_arm_triggered = multi_ref_ratio > ART22_MULTI_REF_THRESHOLD;
    let latency_arm_triggered =
        clean_p95.is_some_and(|value| value > ART22_UNINDEXED_P95_MS_THRESHOLD);
    let activate_task_refs_index = multi_ref_arm_triggered || latency_arm_triggered;

    Ok(TaskRefOrGateReport {
        queries: queries.len(),
        recall,
        precision,
        leak_count,
        unknown_id_count,
        leak_rate,
        multi_ref_ratio,
        unindexed_p95_ms: clean_p95,
        multi_ref_arm_triggered,
        latency_arm_triggered,
        activate_task_refs_index,
        passed_isolation: leak_count == 0 && unknown_id_count == 0,
    })
}

/// Evaluate exact `WorkItemKey` retrieval over `task_refs[]` and check the ART-22 OR-gate.
///
/// Fails closed (`passed_isolation: false`, `recall: 0.0`, `precision: 0.0`) when the corpus or
/// queries are invalid (for example, duplicate or ambiguous record IDs). Prefer
/// [`try_evaluate_task_refs_or_gate`] when callers need the detailed error message.
pub fn evaluate_task_refs_or_gate(
    corpus: &[TaskRefRecord],
    queries: &[TaskRefQuery],
    unindexed_p95_ms: Option<f64>,
) -> TaskRefOrGateReport {
    try_evaluate_task_refs_or_gate(corpus, queries, unindexed_p95_ms).unwrap_or_else(|_err| {
        let clean_p95 = unindexed_p95_ms.filter(|value| value.is_finite());
        let latency_arm_triggered =
            clean_p95.is_some_and(|value| value > ART22_UNINDEXED_P95_MS_THRESHOLD);
        TaskRefOrGateReport {
            queries: queries.len(),
            recall: 0.0,
            precision: 0.0,
            leak_count: 0,
            unknown_id_count: 0,
            leak_rate: 0.0,
            multi_ref_ratio: 0.0,
            unindexed_p95_ms: clean_p95,
            multi_ref_arm_triggered: false,
            latency_arm_triggered,
            activate_task_refs_index: latency_arm_triggered,
            passed_isolation: false,
        }
    })
}

/// JSON input schema for `gauge-pareto --corpus <path.json>`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParetoCorpusInput {
    #[serde(default)]
    pub arms: Vec<ActionArmMetrics>,
    #[serde(default)]
    pub query: Option<String>,
    #[serde(default)]
    pub candidates: Vec<LexicalV1Candidate>,
    #[serde(default = "default_rrf_k")]
    pub rrf_k: f64,
    #[serde(default = "default_limit")]
    pub limit: usize,
    #[serde(default)]
    pub tie_policy: TiePolicy,
    pub corpus: Vec<TaskRefRecord>,
    pub queries: Vec<TaskRefQuery>,
    #[serde(default)]
    pub unindexed_p95_ms: Option<f64>,
}

fn default_rrf_k() -> f64 {
    RRF_K_DEFAULT
}

fn default_limit() -> usize {
    10
}

/// Evaluate an external [`ParetoCorpusInput`] for real corpus certification.
pub fn run_corpus_pareto_eval(input: &ParetoCorpusInput) -> Result<ParetoEvalReport, String> {
    let frontier_arms = pareto_frontier(&input.arms)
        .into_iter()
        .map(|arm| arm.arm_name.clone())
        .collect();
    let lexical_v1_rrf_top = match input.query.as_deref() {
        Some(query) => lexical_v1_rrf_rank_with_tie_policy(
            query,
            &input.candidates,
            input.rrf_k,
            input.limit,
            input.tie_policy,
        ),
        None => Vec::new(),
    };
    let task_refs_or_gate =
        try_evaluate_task_refs_or_gate(&input.corpus, &input.queries, input.unindexed_p95_ms)?;
    Ok(ParetoEvalReport {
        mode: "corpus".to_string(),
        rrf_k: input.rrf_k,
        arms: input.arms.clone(),
        frontier_arms,
        lexical_v1_rrf_top,
        task_refs_or_gate,
    })
}

/// Deterministic combined ART-22 evaluation report (used by `gauge-pareto`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParetoEvalReport {
    pub mode: String,
    pub rrf_k: f64,
    pub arms: Vec<ActionArmMetrics>,
    pub frontier_arms: Vec<String>,
    pub lexical_v1_rrf_top: Vec<RankedCandidate>,
    pub task_refs_or_gate: TaskRefOrGateReport,
}

/// Run the deterministic, zero-network built-in ART-22 smoke suite.
pub fn run_demo_pareto_eval() -> ParetoEvalReport {
    let arms = vec![
        ActionArmMetrics::new("dense-only", 0.88, 0.82, 640.0, 3.2, 0.64),
        ActionArmMetrics::new("lexical-v1-only", 0.79, 0.74, 420.0, 1.9, 0.42),
        ActionArmMetrics::new("hybrid-rrf-k60", 0.96, 0.93, 520.0, 2.71, 0.52),
        ActionArmMetrics::new("hybrid-rrf-bloated", 0.94, 0.90, 980.0, 4.8, 0.98),
        ActionArmMetrics::new("unindexed-task-refs-scan", 0.92, 0.89, 540.0, 160.81, 0.54),
    ];
    let frontier_arms = pareto_frontier(&arms)
        .into_iter()
        .map(|arm| arm.arm_name.clone())
        .collect();

    let candidates = vec![
        LexicalV1Candidate::new(
            "node:hybrid-rrf",
            "Qdrant named dense and sparse lexical_v1 vectors fused with RRF k=60",
            0.91,
        ),
        LexicalV1Candidate::new(
            "node:task-refs-index",
            "ART-22 activates top-level task_refs keyword index when p95 exceeds 150ms",
            0.78,
        ),
        LexicalV1Candidate::new(
            "node:backup-schedule",
            "Daily snapshot replication onto external SSD storage volume",
            0.42,
        ),
    ];
    let lexical_v1_rrf_top = lexical_v1_rrf_rank(
        "lexical_v1 sparse hybrid RRF",
        &candidates,
        RRF_K_DEFAULT,
        3,
    );

    let corpus = vec![
        TaskRefRecord::new(
            "rec-a1",
            "tenant-a",
            "personal",
            "scope:proj-a",
            vec!["local:T-001".into(), "linear:ART-22".into()],
        ),
        TaskRefRecord::new(
            "rec-a2",
            "tenant-a",
            "personal",
            "scope:proj-a",
            vec!["local:T-002".into()],
        ),
        TaskRefRecord::new(
            "rec-b1",
            "tenant-b",
            "personal",
            "scope:proj-b",
            vec!["local:T-001".into()],
        ),
    ];
    let target = WorkItemKey::new("personal", "scope:proj-a", "local:T-001")
        .expect("demo WorkItemKey is valid");
    let queries = vec![TaskRefQuery::new(
        "q-a1",
        "tenant-a",
        target,
        vec!["rec-a1".into()],
    )];
    // Measured live ART-22 baseline from docs/qdrant-schema.md: largest project p95 = 160.81 ms.
    let task_refs_or_gate = evaluate_task_refs_or_gate(&corpus, &queries, Some(160.81));

    ParetoEvalReport {
        mode: "demo".to_string(),
        rrf_k: RRF_K_DEFAULT,
        arms,
        frontier_arms,
        lexical_v1_rrf_top,
        task_refs_or_gate,
    }
}

/// Render a [`ParetoEvalReport`] as concise CI-friendly markdown.
pub fn render_pareto_markdown(report: &ParetoEvalReport) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "# ART-22 Pareto, lexical_v1 RRF & task_refs OR-gate report (mode: {})\n\n",
        report.mode
    ));
    out.push_str(
        "| arm | recall@k | task_success | avg_tokens | p95_ms | cost_ratio | frontier |\n",
    );
    out.push_str("|---|---:|---:|---:|---:|---:|---|\n");
    for arm in &report.arms {
        let on_frontier = if report.frontier_arms.contains(&arm.arm_name) {
            "yes"
        } else {
            "no"
        };
        out.push_str(&format!(
            "| {} | {:.3} | {:.3} | {:.1} | {:.2} | {:.3} | {} |\n",
            arm.arm_name,
            arm.recall_at_k,
            arm.task_success,
            arm.avg_tokens,
            arm.p95_latency_ms,
            arm.action_cost_ratio,
            on_frontier
        ));
    }

    out.push_str(&format!(
        "\n## lexical_v1 RRF (k = {:.0})\n\n| rank | id | rrf | lex_score | dense_score |\n|---:|---|---:|---:|---:|\n",
        report.rrf_k
    ));
    for (idx, hit) in report.lexical_v1_rrf_top.iter().enumerate() {
        let dense = hit
            .dense_score
            .map_or_else(|| "n/a".to_string(), |v| format!("{v:.3}"));
        out.push_str(&format!(
            "| {} | {} | {:.5} | {:.4} | {} |\n",
            idx + 1,
            hit.id,
            hit.rrf_score,
            hit.lexical_score,
            dense
        ));
    }

    let gate = &report.task_refs_or_gate;
    let p95 = gate
        .unindexed_p95_ms
        .map_or_else(|| "n/a".to_string(), |v| format!("{v:.2} ms"));
    out.push_str(&format!(
        "\n## task_refs OR-gate\n\n\
         - recall: {:.3}, precision: {:.3}, leak_count: {}, unknown_id_count: {} (rate: {:.3})\n\
         - multi_ref_ratio: {:.3} (threshold > {:.2}, triggered: {})\n\
         - unindexed_p95_ms: {} (threshold > {:.1} ms, triggered: {})\n\
         - activate_task_refs_index: {}\n\
         - passed_isolation: {}\n",
        gate.recall,
        gate.precision,
        gate.leak_count,
        gate.unknown_id_count,
        gate.leak_rate,
        gate.multi_ref_ratio,
        ART22_MULTI_REF_THRESHOLD,
        gate.multi_ref_arm_triggered,
        p95,
        ART22_UNINDEXED_P95_MS_THRESHOLD,
        gate.latency_arm_triggered,
        gate.activate_task_refs_index,
        gate.passed_isolation
    ));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pareto_frontier_handles_empty_and_non_finite_inputs() {
        assert!(pareto_frontier(&[]).is_empty());

        let arms = vec![
            ActionArmMetrics::new("nan-recall", f64::NAN, 0.9, 100.0, 1.0, 0.1),
            ActionArmMetrics::new("inf-latency", 0.9, 0.9, 100.0, f64::INFINITY, 0.1),
            ActionArmMetrics::new("neg-inf-tok", 0.9, 0.9, f64::NEG_INFINITY, 1.0, 0.1),
            ActionArmMetrics::new("valid", 0.8, 0.7, 300.0, 5.0, 0.3),
        ];
        let frontier = pareto_frontier(&arms);
        assert_eq!(frontier.len(), 1);
        assert_eq!(frontier[0].arm_name, "valid");
    }

    #[test]
    fn pareto_frontier_drops_dominated_and_keeps_incomparable_in_deterministic_order() {
        let arms = vec![
            ActionArmMetrics::new("dominated", 0.80, 0.70, 500.0, 10.0, 0.5),
            ActionArmMetrics::new("fast-cheap", 0.80, 0.75, 250.0, 2.0, 0.25),
            ActionArmMetrics::new("high-recall", 0.96, 0.92, 600.0, 4.0, 0.6),
            ActionArmMetrics::new("tie-b", 0.90, 0.85, 400.0, 3.0, 0.4),
            ActionArmMetrics::new("tie-a", 0.90, 0.85, 400.0, 3.0, 0.4),
        ];
        let names: Vec<&str> = pareto_frontier(&arms)
            .into_iter()
            .map(|arm| arm.arm_name.as_str())
            .collect();
        assert_eq!(names, vec!["high-recall", "tie-a", "tie-b", "fast-cheap"]);

        let mut reversed = arms.clone();
        reversed.reverse();
        let names_reversed: Vec<&str> = pareto_frontier(&reversed)
            .into_iter()
            .map(|arm| arm.arm_name.as_str())
            .collect();
        assert_eq!(names, names_reversed);
    }

    #[test]
    fn sha256_matches_fips_test_vector() {
        let digest = sha256(b"abc");
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            hex,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn lexical_v1_sparse_encode_is_case_insensitive_and_sublinear() {
        let a = lexical_v1_sparse_encode("Qdrant backup, Qdrant!");
        let b = lexical_v1_sparse_encode("qdrant backup qdrant");
        assert_eq!(a, b);
        assert_eq!(a.len(), 2);
        assert!(
            a.iter()
                .any(|&(_, weight)| (weight - (1.0 + 2.0f32.ln())).abs() < 1e-6)
        );
    }

    #[cfg(feature = "ci-eval")]
    #[test]
    fn lexical_v1_sparse_encode_matches_aquifer_schema_bit_for_bit() {
        let samples = [
            "",
            "Qdrant backup, Qdrant!",
            "ART-22 task_refs lexical_v1 hybrid RRF k=60",
            "У Люды есть собака, Влад!",
        ];
        for sample in samples {
            assert_eq!(
                lexical_v1_sparse_encode(sample),
                aquifer::sparse_encode_lexical(sample),
                "mismatch on {sample:?}"
            );
        }
    }

    #[test]
    fn lexical_v1_rrf_is_deterministic_across_permutations() {
        let c1 = LexicalV1Candidate::new("b", "alpha beta gamma", 0.50);
        let c2 = LexicalV1Candidate::new("a", "alpha beta gamma", 0.50);
        let c3 = LexicalV1Candidate::new("c", "completely unrelated text", 0.99);

        let forward = lexical_v1_rrf_rank(
            "alpha gamma",
            &[c1.clone(), c2.clone(), c3.clone()],
            60.0,
            3,
        );
        let backward = lexical_v1_rrf_rank("alpha gamma", &[c3, c2, c1], 60.0, 3);
        assert_eq!(forward, backward);
        assert_eq!(forward[0].id, "a");
        assert_eq!(forward[1].id, "b");
        assert_eq!(forward[2].id, "c");
        assert_eq!(forward[2].lexical_rank, None);
        assert_eq!(forward[2].dense_rank, Some(1));
        assert!((forward[0].rrf_score - (1.0 / 61.0 + 1.0 / 62.0)).abs() < 1e-12);
    }

    #[test]
    fn lexical_v1_rrf_handles_empty_limit_zero_and_non_finite_scores() {
        assert!(lexical_v1_rrf_rank("q", &[], 60.0, 5).is_empty());
        let c = vec![
            LexicalV1Candidate::new("nan", "unrelated", f64::NAN),
            LexicalV1Candidate::new("ok", "matching term", 0.1),
        ];
        assert!(lexical_v1_rrf_rank("matching", &c, 60.0, 0).is_empty());
        let ranked = lexical_v1_rrf_rank("matching", &c, f64::NAN, 5);
        assert_eq!(ranked.len(), 1);
        assert_eq!(ranked[0].id, "ok");
        assert!((ranked[0].rrf_score - (2.0 / 61.0)).abs() < 1e-12);
    }

    #[test]
    fn work_item_key_normalizes_provider_and_rejects_malformed_inputs() {
        let key = WorkItemKey::new(" personal ", " scope:a ", "LINEAR:ART-22").unwrap();
        assert_eq!(key.to_string(), "personal::scope:a::linear:ART-22");
        assert!(WorkItemKey::new("", "scope:a", "local:T-1").is_none());
        assert!(WorkItemKey::new("personal", " ", "local:T-1").is_none());
        assert!(WorkItemKey::new("personal", "scope:a", "bare-ref").is_none());
        assert!(WorkItemKey::new("personal", "scope:a", "local:T 1").is_none());
        // Lowercase ticket keys canonicalize to uppercase matching `aquifer::task_ref`.
        assert_eq!(
            WorkItemKey::new("personal", "scope:a", "linear:eng-42")
                .unwrap()
                .canonical_task_ref,
            "linear:ENG-42"
        );
        assert_eq!(
            WorkItemKey::new("personal", "scope:a", "jira:abc-7")
                .unwrap()
                .canonical_task_ref,
            "jira:ABC-7"
        );
        assert_eq!(
            WorkItemKey::new("personal", "scope:a", "local:t-5")
                .unwrap()
                .canonical_task_ref,
            "local:T-005"
        );
        assert_eq!(
            WorkItemKey::new("personal", "scope:a", "gh:Org/Repo#12")
                .unwrap()
                .canonical_task_ref,
            "gh:org/repo#12"
        );
        assert!(WorkItemKey::new("personal", "scope:a", "linear:not-a-ticket").is_none());
    }

    #[test]
    fn task_refs_or_gate_rejects_ambiguous_ids_and_fails_unknown_retrieved_ids() {
        let ambiguous = vec![
            TaskRefRecord::new(
                "x",
                "tenant-b",
                "personal",
                "scope:b",
                vec!["linear:eng-42".into()],
            ),
            TaskRefRecord::new(
                "x",
                "tenant-a",
                "personal",
                "scope:a",
                vec!["linear:ENG-42".into()],
            ),
        ];
        let mut reversed = ambiguous.clone();
        reversed.reverse();
        assert!(try_evaluate_task_refs_or_gate(&ambiguous, &[], None).is_err());
        assert!(try_evaluate_task_refs_or_gate(&reversed, &[], None).is_err());

        // Unknown retrieved ID must fail isolation.
        let corpus = vec![TaskRefRecord::new(
            "rec-1",
            "tenant-a",
            "personal",
            "scope:a",
            vec!["linear:eng-42".into()],
        )];
        let target = WorkItemKey::new("personal", "scope:a", "linear:ENG-42").unwrap();
        let queries = vec![TaskRefQuery::new(
            "q1",
            "tenant-a",
            target,
            vec!["rec-1".into(), "mystery-id".into()],
        )];
        let report = try_evaluate_task_refs_or_gate(&corpus, &queries, None).unwrap();
        assert_eq!(report.unknown_id_count, 1);
        assert!(!report.passed_isolation);
    }

    #[test]
    fn rrf_deduplicates_candidates_respects_tie_policy_and_omits_nan_dense_score() {
        let dups = vec![
            LexicalV1Candidate::new("a", "alpha", f64::NAN),
            LexicalV1Candidate::new("a", "alpha", 0.9),
            LexicalV1Candidate::new("b", "unrelated", 0.95),
        ];
        let ranked = lexical_v1_rrf_rank("alpha", &dups, 60.0, 10);
        assert_eq!(ranked.len(), 2);
        assert_eq!(ranked[0].id, "a");
        assert_eq!(ranked[0].dense_score, Some(0.9));

        // Lexical-only candidate gets dense_score = None and serializes cleanly as JSON null.
        let lex_only = vec![LexicalV1Candidate::new("only-lex", "alpha", f64::NAN)];
        let out = lexical_v1_rrf_rank("alpha", &lex_only, 60.0, 5);
        assert_eq!(out[0].dense_score, None);
        let json = serde_json::to_string(&out).unwrap();
        assert!(json.contains("\"dense_score\":null"), "{json}");

        // Equal RRF tie: PreferLexical puts lexical hit first; IdAsc orders by ID.
        let tied = vec![
            LexicalV1Candidate::new("a-dense", "unrelated", 1.0),
            LexicalV1Candidate::new("z-lex", "needle", f64::NAN),
        ];
        let pref_lex =
            lexical_v1_rrf_rank_with_tie_policy("needle", &tied, 60.0, 2, TiePolicy::PreferLexical);
        assert_eq!(pref_lex[0].id, "z-lex");
        let id_asc =
            lexical_v1_rrf_rank_with_tie_policy("needle", &tied, 60.0, 2, TiePolicy::IdAsc);
        assert_eq!(id_asc[0].id, "a-dense");
    }

    #[test]
    fn task_refs_or_gate_rejects_cross_tenant_bleed_and_checks_both_arms() {
        let corpus = vec![
            TaskRefRecord::new(
                "r-a",
                "tenant-a",
                "personal",
                "scope:a",
                vec!["local:T-001".into()],
            ),
            TaskRefRecord::new(
                "r-b",
                "tenant-b",
                "personal",
                "scope:a",
                vec!["local:T-001".into()],
            ),
            TaskRefRecord::new(
                "r-scope-b",
                "tenant-a",
                "personal",
                "scope:b",
                vec!["local:T-001".into()],
            ),
        ];
        let target = WorkItemKey::new("personal", "scope:a", "local:T-001").unwrap();
        let leaked_queries = vec![TaskRefQuery::new(
            "q1",
            "tenant-a",
            target.clone(),
            vec!["r-a".into(), "r-b".into(), "r-scope-b".into(), "r-a".into()],
        )];

        let report = evaluate_task_refs_or_gate(&corpus, &leaked_queries, Some(160.81));
        assert_eq!(report.recall, 1.0);
        assert!((report.precision - (1.0 / 3.0)).abs() < 1e-12);
        assert_eq!(report.leak_count, 2);
        assert!((report.leak_rate - (2.0 / 3.0)).abs() < 1e-12);
        assert!(!report.passed_isolation);
        assert!(!report.multi_ref_arm_triggered);
        assert!(report.latency_arm_triggered);
        assert!(report.activate_task_refs_index);

        // Clean query with empty OR-gate arms (below both thresholds, NaN p95 treated as absent).
        let clean_queries = vec![TaskRefQuery::new(
            "q2",
            "tenant-a",
            target,
            vec!["r-a".into()],
        )];
        let clean = evaluate_task_refs_or_gate(&corpus, &clean_queries, Some(f64::NAN));
        assert_eq!(clean.recall, 1.0);
        assert_eq!(clean.precision, 1.0);
        assert_eq!(clean.leak_count, 0);
        assert!(clean.passed_isolation);
        assert_eq!(clean.unindexed_p95_ms, None);
        assert!(!clean.activate_task_refs_index);
    }

    #[test]
    fn demo_pareto_eval_is_consistent_and_passes_isolation() {
        let report = run_demo_pareto_eval();
        assert!(report.frontier_arms.contains(&"hybrid-rrf-k60".to_string()));
        assert!(
            !report
                .frontier_arms
                .contains(&"hybrid-rrf-bloated".to_string())
        );
        assert!(
            !report
                .frontier_arms
                .contains(&"unindexed-task-refs-scan".to_string())
        );
        assert!(report.task_refs_or_gate.passed_isolation);
        assert!(report.task_refs_or_gate.activate_task_refs_index);
        let md = render_pareto_markdown(&report);
        assert!(md.contains("hybrid-rrf-k60"));
        assert!(md.contains("activate_task_refs_index: true"));
    }

    #[test]
    fn task_ref_query_deserialization_canonicalizes_and_legacy_wrapper_fails_closed() {
        let corpus = vec![TaskRefRecord::new(
            "rec-1",
            "tenant-a",
            "personal",
            "scope:a",
            vec!["jira:ABC-1".into()],
        )];
        let json = r#"{
            "query_id": "q1",
            "tenant_partition": "tenant-a",
            "target": {
                "collection": " personal ",
                "resolved_scope": " scope:a ",
                "canonical_task_ref": "jira:abc-1"
            },
            "retrieved_record_ids": []
        }"#;
        let query: TaskRefQuery = serde_json::from_str(json).unwrap();
        assert_eq!(query.target.collection, "personal");
        assert_eq!(query.target.resolved_scope, "scope:a");
        assert_eq!(query.target.canonical_task_ref, "jira:ABC-1");

        // Must NOT give false-perfect recall/precision = 1.0 on empty retrieval.
        let report = try_evaluate_task_refs_or_gate(&corpus, &[query], None).unwrap();
        assert_eq!(report.recall, 0.0);
        assert_eq!(report.precision, 0.0);

        // Directly constructed unnormalized WorkItemKey is also canonicalized during evaluation.
        let direct_query = TaskRefQuery::new(
            "q2",
            "tenant-a",
            WorkItemKey {
                collection: "personal".into(),
                resolved_scope: "scope:a".into(),
                canonical_task_ref: "jira:abc-1".into(),
            },
            vec![],
        );
        let direct_report = try_evaluate_task_refs_or_gate(&corpus, &[direct_query], None).unwrap();
        assert_eq!(direct_report.recall, 0.0);
        assert_eq!(direct_report.precision, 0.0);

        // Malformed WorkItemKey fails deserialization cleanly.
        let bad_json = r#"{
            "query_id": "q-bad",
            "tenant_partition": "tenant-a",
            "target": {
                "collection": "personal",
                "resolved_scope": "scope:a",
                "canonical_task_ref": "bare-ref"
            },
            "retrieved_record_ids": []
        }"#;
        assert!(serde_json::from_str::<TaskRefQuery>(bad_json).is_err());

        // Legacy wrapper must fail closed (not panic) on duplicate corpus IDs.
        let dup_corpus = vec![
            TaskRefRecord::new(
                "dup",
                "tenant-a",
                "personal",
                "scope:a",
                vec!["jira:ABC-1".into()],
            ),
            TaskRefRecord::new(
                "dup",
                "tenant-a",
                "personal",
                "scope:a",
                vec!["jira:ABC-2".into()],
            ),
        ];
        let fail_closed = evaluate_task_refs_or_gate(&dup_corpus, &[], Some(200.0));
        assert!(!fail_closed.passed_isolation);
        assert_eq!(fail_closed.recall, 0.0);
        assert_eq!(fail_closed.precision, 0.0);
        assert!(fail_closed.latency_arm_triggered);
        assert!(fail_closed.activate_task_refs_index);
    }

    #[test]
    fn obs_canonicalization_is_idempotent_and_eval_trims_scope_fields() {
        let raw = "obs:notes/a.md.md#T-1";
        let once = normalize_canonical_task_ref(raw).unwrap();
        let twice = normalize_canonical_task_ref(&once).unwrap();
        assert_eq!(once, "obs:notes/a#T-1");
        assert_eq!(twice, once);

        let corpus = vec![TaskRefRecord::new(
            "r-obs",
            "tenant-a",
            " personal ",
            " scope:a ",
            vec![raw.into()],
        )];
        let target = WorkItemKey::new("personal", "scope:a", raw).unwrap();
        assert_eq!(target.canonical_task_ref, "obs:notes/a#T-1");

        // Empty retrieval must NOT score 1.0 recall/precision when a matching record exists.
        let missed = try_evaluate_task_refs_or_gate(
            &corpus,
            &[TaskRefQuery::new(
                "q-miss",
                "tenant-a",
                target.clone(),
                vec![],
            )],
            None,
        )
        .unwrap();
        assert_eq!(missed.recall, 0.0);
        assert_eq!(missed.precision, 0.0);

        let hit = try_evaluate_task_refs_or_gate(
            &corpus,
            &[TaskRefQuery::new(
                "q-hit",
                "tenant-a",
                target,
                vec!["r-obs".into()],
            )],
            None,
        )
        .unwrap();
        assert_eq!(hit.recall, 1.0);
        assert_eq!(hit.precision, 1.0);
        assert!(hit.passed_isolation);

        // Whitespace-variant duplicate corpus records must be rejected as duplicates.
        let dup = vec![
            TaskRefRecord::new(
                "r-dup",
                "tenant-a",
                "personal",
                "scope:a",
                vec!["jira:ABC-1".into()],
            ),
            TaskRefRecord::new(
                "r-dup",
                "tenant-a",
                " personal ",
                " scope:a ",
                vec!["jira:ABC-2".into()],
            ),
        ];
        assert!(try_evaluate_task_refs_or_gate(&dup, &[], None).is_err());
    }
}
