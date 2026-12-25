<!-- SPDX-License-Identifier: Apache-2.0 -->

# Qdrant Schema, Indexes & Migration Runbook

Artesian targets Qdrant `1.19+` (`qdrant-client ~1.19.0`) with named 384-dimensional cosine
`dense` vectors (`intfloat/multilingual-e5-small`) and scoped sparse IDF `lexical_v1` vectors,
fused client-side via RRF (`k = 60`).

---

## 1. Additive, Fingerprint-Safe Storage (`metadata["artesian.v2.ext"]`)

Adding dozens of top-level `#[serde(default)]` fields would break older typed writers, mutate
canonical-write fingerprints, and trip the `okf_exchange.rs` transport-metadata branch. Artesian
instead preserves all existing identity rules (`MemoryId`, physical Qdrant UUID, logical `node_id`,
and revision generation) and uses:

1. **Single versioned JSON metadata key (`metadata["artesian.v2.ext"]`, `v = 2`)** — defined in
   `crates/aquifer/src/v2_ext.rs`. Holds rich extension data (OKF `sources[]`, `verified[]`,
   `event_precision`, `infer_mode`, `immutable`, `exclude_from_dream`, `feedback_{up,down}`,
   `entity_refs`, `work_item` metadata, and untrusted local annotations). Absent defaults are
   omitted on serialization to keep canonical-write fingerprints frozen.
2. **Minimal `skip_serializing_if` top-level projections** — only measured query/facet fields are
   projected to top-level payload keys (`okf_type`, `trust_tier`, `lifecycle_state`, `state_key`,
   `event_start`, `stale_after`, `expires_at`, `entity_refs`), with explicit legacy `state`
   mapping for older readers.
3. **`metadata: BTreeMap<String, String>`** and the 4-field `Relation` wire format stay unchanged.

---

## 2. Inline Per-Collection Control Points (No `_artesian_control`)

> **`ART-08` (`_artesian_control`) is permanently cancelled.**

Artesian keeps `artesian.control.v1` journal heads, revision generations, pending ops, and
`__artesian_compat` sentinels **inline inside each collection** (`homelab`, `personal`, `bots`).

- Every memory list, graph, facet, count, and SSE API strictly filters to
  `entity_kind ∈ {"memory", "okf_concept"}` (or legacy memory absent `entity_kind`), and excludes
  `control`, `evidence_chunk`, and `__artesian_compat` by both identity and `kind`.
- `work_item` nodes (`entity_kind = "work_item"`) are excluded from semantic expansion unless
  `include_work_items = true`.
- Control heads, generations, pending ops, and compatibility sentinels carry **zero TTL**.

---

## 3. Unconditional Payload Indexes (`REQUIRED_PAYLOAD_INDEXES`)

`ensure_ready()` in `crates/aquifer/src/vector_memory.rs` provisions **27 unconditional payload
indexes**, with explicit Qdrant field types mapped in `crates/aquifer/src/qdrant.rs`:

| Group | Indexed Payload Fields | Qdrant Type |
| --- | --- | --- |
| Identity & Scope | `node_id`, `scope`, `agent_id`, `session_id`, `task_id`, `user_id`, `author_id`, `project`, `namespace_path`, `tenant_partition` (`is_tenant: true`) | `keyword` |
| Plane & Lifecycle | `entity_kind`, `state`, `record_kind`, `lifecycle_state`, `supersedes_id`, `state_key` | `keyword` |
| OKF & Discovery | `tags`, `okf_type`, `trust_tier`, `entity_refs` | `keyword` |
| Temporal Clocks | `created_at`, `event_start`, `stale_after`, `expires_at` | **`datetime`** *(explicitly mapped — never default `keyword`)* |
| Hierarchy & Graph | `metadata.parent_node`, `relations.subject`, `relations.object` | `keyword` |

**Filter rule:** Tenant/project disjunction and `relations[]` edge disjunction always run in
**separate ANDed `must` groups** — never merged into one `should` clause — and graph expansion
deduplicates by qualified identity plus generation.

---

## 4. Benchmark Verdicts

Measured read-only against live Qdrant `v1.19.2` (`58,907` total points: `bots = 510`,
`homelab = 6,194`, `personal = 52,203`; `n = 30` keep-alive client RTT samples after 2 warmups):

### `ART-22`: **`ACTIVATE task_refs INDEX`**

Both arms of the `task_refs` OR-gate triggered:

| Gate Arm | Measurement | Threshold | Result |
| --- | --- | --- | --- |
| Heuristic multi-ref (`>= 2` refs across `task_id + tags + content[:4096]`) | `1,890 / 11,456` = **`16.50%`** *(structured stored today: `0 / 5,151` = `0.0%` prior to backfill)* | `> 10%` | **TRUE** |
| `personal` unindexed server-side `match` — largest project (`15,100` pts) | **`p95 = 160.81 ms`** (`p50 = 146.12 ms`, `srv_p95 = 160.123 ms`) | `> 150 ms` | **TRUE** |
| `personal` unindexed server-side `match` — largest tenant (`22,901` pts) | **`p95 = 317.45 ms`** (`srv_p95 = 316.612 ms`) | `> 150 ms` | **TRUE** |
| `personal` unindexed server-side `match` — full collection (`52,203` pts) | **`p95 = 750.83 ms`** (`srv_p95 = 749.451 ms`) | `> 150 ms` | **TRUE** |
| `personal` client-side paginated fallback (`limit = 256`, `59` pages) | **`p95 = 850.35 ms`** (`p50 = 334.77 ms`, `p99 = 867.12 ms`) | `> 150 ms` | **TRUE** |

Baseline indexed `hybrid_rrf` latency on `personal` remains fast (`RU p95 = 2.71 ms`,
`EN p95 = 2.41 ms`, `code p95 = 2.67 ms`, scoped largest project `3.62 ms`, `task_id` `2.76 ms`).
Activating a top-level `task_refs` keyword array index removes the unindexed secondary-ref scan
bottleneck documented in [docs/task-spine.md](task-spine.md).

### `ART-23`: **`DEFERRED` (Embedding Model Switch)**

The live embedder remains **`intfloat/multilingual-e5-small` (384d)**. Switching to
`Nemotron-3-Embed-1B` or `Qwen3-Embedding-0.6B` is deferred until separate routing aliases, shadow
rebuild, and a golden RU/EN/code Qdrant QA fixture exist within the 32 GB RAM envelope:

- Swap used during probe: **`6.15 / 7.17 GiB`** (`1,014.75 MiB` free)
- Available memory reported by health check: **`9,837 MiB`** (`Qdrant RSS = 266.7 MiB`)
- Candidate models: **`Nemotron-3-Embed-1B`** and **`Qwen3-Embedding-0.6B`** are **not** cached
  locally; raw f32 shadow overhead for `384d + 768d` on `58,907` points is `258.9 MB` before HNSW
  and ~1.2–2.5 GB runtime RAM.

---

## 5. Safe Live Migration Runbook (`artesian memory migrate-v2`)

1. **Replicate safely:** Ensure all three replication fixes are active (preserve typed `PointId`,
   compare mutable payload diffs, skip empty upsert barrier).
2. **Full schema inventory:** Scan 100% of points per collection (never rely on a 5k sample) and
   classify each point (`control`, `compat`, `evidence_chunk`, legacy flat, scoped memory, existing
   `artesian.okf.original.v1`).
3. **Snapshot + shadow restore rehearsal:** Snapshot each collection, restore onto an isolated
   shadow Qdrant, and verify checksums and scoped counts.
4. **Writer fencing + resumable `--dry-run` → `--apply`:**
   - Repair missing `tenant_partition` individually by verified schema (quarantine ambiguous points).
   - Move bare-literal `mentions` edges into `entity_refs[]` while preserving legacy predicate metadata.
   - Never auto-convert `revision_of` → `supersedes`.
   - Never auto-archive solely by character length or `chunk_index`.
5. **Verify `payload_schema` types directly** (status `"green"` alone does not prove index types)
   and run mixed-version `store → revise → link → retract → restart → replay` before lifting the fence.

See [upgrades.md](upgrades.md) and [backends.md](backends.md) for snapshot and backend details.
