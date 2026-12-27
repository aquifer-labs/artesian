<!-- SPDX-License-Identifier: Apache-2.0 -->

# Backends

`MemoryBackend` defines the durable memory seam:

- `store`: persist durable memory.
- `find`: retrieve relevant memory.
- `hybrid_rrf`: fuse keyword and vector retrieval channels with reciprocal rank fusion.
- `get_node`: drill down by deterministic `node_id` or memory id.

`VectorStore` is lower level. It owns only collection/index creation, upsert, search, get, and
capability reporting. Embedding, **chunk-on-store**, **small-to-big retrieval**, L0-L3 memory
tiering, payload schema, and RRF all live in `VectorMemoryBackend<V: VectorStore>` — so every
vector engine inherits them for free.

Because chunking and small-to-big are done once in `VectorMemoryBackend`, **any** vector backend
automatically gets bounded, coherent retrieval: `store` splits content into ~400-token chunks with
parent linkage, and `find` matches on the precise chunk but returns the surrounding **parent-section
window** (same-parent hits collapsed into one), bounded by an adaptive budget — with the full
document reachable by `node_id` drill-down. See [memory.md §3.5](memory.md) for the chunking +
small-to-big algorithm and the adaptive budget.

For a Git-backed concept directory, select `backend = "okf"`. [Native OKF backend and Qdrant exchange](okf.md).

## Semantic query cache

`CachingMemoryBackend<B, V>` wraps any `MemoryBackend` with a `SemanticCache`: a repeated or
**paraphrased** query whose embedding is within a cosine threshold of a recent query is served
from cache instead of re-running search — cutting embedding + ANN work in agent loops that recall
around the same task. The cache is bounded (LRU) with an optional TTL; only plain text queries are
cached (a `node_id` or tenancy filter bypasses it), and every `store` clears the cache so a new
write is never hidden by a stale read. `SemanticCache` is embedder-agnostic via the
`QueryVectorizer` seam; under feature `vector` the pinned `TextEmbedder` is adapted to it via
`EmbedderVectorizer`, and `VectorMemoryBackend::into_cached` wraps a backend reusing its own
embedder. Enable it in `artesian.toml` (vector backends only):

```toml
[memory.semantic_cache]
enabled = true
capacity = 256          # max cached queries (LRU)
min_similarity = 0.95   # cosine threshold for a hit
ttl_seconds = 300       # optional entry expiry
```

The CLI and MCP wrap the opened vector backend automatically when this block is enabled.

## Hybrid And RRF

Artesian uses reciprocal rank fusion with `rank_constant = 60.0` by default. A document at rank `r`
contributes `1 / (rank_constant + r)` to its fused score. Duplicate `node_id` results across
channels merge into one hit, preserving deterministic drill-down.

Vector engines may advertise `supports_server_side_hybrid`. When they do, `VectorMemoryBackend`
delegates hybrid search to the engine. When they do not, Artesian runs keyword and vector searches
separately and fuses them with the same RRF implementation.

## FilesBackend

Library consumers can use Files and native OKF memory with Aquifer's default features disabled.
The optional vector features provide embedding and vector collection APIs.

`FilesBackend` stores headwater markdown records under `.artesian/memory/YYYY-MM-DD/<id>.md`. It writes
YAML `---` frontmatter with required `type: memory`, recommended `tags`/`timestamp`, and Artesian
extensions such as `node_id`, `tier`, and optional tenancy fields. It still reads legacy TOML
`+++` records.

Hybrid behavior:

- Keyword search is local text matching over content, tags, and metadata.
- Vector search is not available.
- `hybrid_rrf` uses the default `MemoryBackend` implementation, so both channels are keyword
  searches unless a caller supplies different query text.

## QdrantEdgeBackend

Set `backend = "qdrant"` and leave both `qdrant_url` and `QDRANT_URL` unset to use Qdrant Edge,
the default embedded vector engine (`qdrant-edge` Cargo feature). Each collection has its own shard
under `<memory.root>/qdrant-edge/<collection>/`. Edge uses the same point IDs, payload filters,
and hybrid retrieval as Qdrant Server without running a server. It does not import data from
SQLite or remote Qdrant automatically.

Only one process can hold a given Edge shard open at a time. Use Qdrant Server for a collection
shared by multiple simultaneous MCP or CLI processes. Server snapshots, replication, and atomic
alias migration require a remote endpoint.

## SqliteVecBackend

`SqliteVecBackend` is `VectorMemoryBackend<SqliteVecVectorStore>`. It is a legacy backend; build
with `--features sqlite-vec` to use an existing `backend = "sqlite-vec"` configuration.

Storage:

- `rusqlite` owns the local database file.
- `sqlite-vec` provides the `vec0` vector table.
- SQLite FTS5 provides keyword/BM25 search.
- Payload JSON is stored beside the vector rows for deterministic `get_node` and idempotent
  backfill.
- Connections use WAL and `busy_timeout`; writers are serialized inside the process.

Hybrid behavior:

- `supports_server_side_hybrid = false`.
- Artesian runs FTS5 BM25 keyword search and sqlite-vec vector search separately.
- Results are fused by Artesian RRF.

**Storage quantization:** set `quantization: "int8"` on a `VectorCollection` to store vectors as
signed 8-bit integers (1 byte/dim) instead of float32 (4 bytes/dim). This is honest int8 scalar
quantization — a 4× storage reduction. LEANN's 97% figure requires pruned-graph recomputation
and is not claimed here. Float32 remains the default; existing collections are not affected.

Default CLI config stores the SQLite file at `.artesian/memory.sqlite3` when `backend = "sqlite-vec"`.

## QdrantBackend

`QdrantBackend` is `VectorMemoryBackend<QdrantVectorStore>`. With the `qdrant` Cargo feature,
setting `qdrant_url` or `QDRANT_URL` selects Qdrant Server at its gRPC endpoint (normally `:6334`).
A configured endpoint never falls back to an embedded shard.

Storage:

- Qdrant owns the collection and vector index.
- Artesian stores the normalized memory payload in Qdrant point payload.
- Ordinary CLI and MCP writes live in Qdrant. The local memory root does not receive a
  headwater copy. Keep a Qdrant snapshot for full recovery and use headwater rebuild to
  import records already present in files. See [Upgrades](upgrades.md#snapshots-and-headwater-exports).
- Upserts use `wait=true` for read-after-write behavior.
- New collections are created with a collection-level HNSW config (`m=16`, `ef_construct=100`) —
  a balanced recall/build trade-off for the 10³–10⁵-point collections Artesian targets.
- `quantization: "int8"` is applied at the collection level as Qdrant scalar quantization
  (`quantile=0.99`, `always_ram=true`): 4×-smaller vectors stay in RAM for fast scoring while the
  full-precision originals on disk back rescoring. Float32 stays the default.
- Payload indexes: `ensure_ready()` provisions **29 unconditional payload indexes** (`REQUIRED_PAYLOAD_INDEXES` in `crates/aquifer/src/vector_memory.rs`), including `tenant_partition` (`is_tenant: true`), `state`, `record_kind`, `tags`, `okf_type`, `trust_tier`, `lifecycle_state`, `state_key`, `supersedes_id`, `entity_refs`, `task_refs`, `metadata.parent_node`, `metadata.artesian_revision_group`, `relations.subject`, `relations.object`, and explicit **`datetime`** types for `created_at`, `event_start`, `stale_after`, and `expires_at`. Rich v2 metadata rides in `metadata["artesian.v2.ext"]`. See [qdrant-schema.md](qdrant-schema.md).
- Inline control isolation: `artesian.control.v1` and `__artesian_compat` stay inline per collection (**no** `_artesian_control` collection) and are excluded from all memory reads, facets, counts, and graphs.
- Benchmark verdicts (`v1.19.2`, `58,907` points): **`ART-22` = `ACTIVATE task_refs INDEX`** (heuristic multi-ref `16.50%`, unindexed `personal` scans `p95 = 160.81 ms`–`850.35 ms`); **`ART-23` = `DEFERRED`** (embedding stays pinned to `intfloat/multilingual-e5-small` 384d).
- The first shared embedding default is pinned to `intfloat/multilingual-e5-small` with 384
  dimensions.

Hybrid behavior:

- `supports_server_side_hybrid = false` today because Artesian does not yet configure a sparse
  vector channel.
- Artesian ranks Qdrant payloads by how many whitespace-separated query terms occur as substrings
  in `content`, after Unicode lowercasing. It follows the filtered point cursor in bounded pages
  and retains the best candidates, with equal keyword scores ordered by point ID. It can stop
  when enough matches contain every query term. Other queries can read all eligible payloads.
- Keyword and vector ranks are fused independently. At equal fused scores for a text query, a
  keyword match ranks ahead of a vector-only hit. Keyword lookup works with existing payloads
  and content indexes without a backfill. Each scroll page reads the collection as it exists at
  that time.
- Future sparse support can flip capabilities without changing `MemoryBackend` callers.

Run a local Qdrant for development:

```shell
docker compose -f deploy/qdrant/compose.yml up -d
QDRANT_URL=http://127.0.0.1:6333 \
  cargo test -p aquifer --no-default-features --features qdrant --test qdrant -- --ignored
```

Do not hardcode Qdrant hosts in code. On default ports, Artesian accepts one `QDRANT_URL` /
`qdrant_url`: `:6333` is treated as REST and derives gRPC `:6334`; `:6334` derives REST `:6333`.
Use `QDRANT_REST_URL` / `qdrant_rest_url` only when the REST API is not the default sibling of the
configured gRPC endpoint. CLI setup/import preflights both endpoints before writing memory.

mDNS hosts (e.g. `http://foo.local:6334`) occasionally fail to resolve for a single call — the
lookup flaps and an immediate retry succeeds. Every gRPC call to Qdrant already retries once after
a short backoff when the failure looks transient (DNS/connect/timeout/transport errors; a real
error such as "collection not found" is never retried). If it still fails, set
`qdrant_fallback_url` (and, if the REST port is not the default sibling, `qdrant_fallback_rest_url`)
to the same server's stable LAN IP — e.g. `qdrant_fallback_url = "http://192.168.1.50:6334"`. The
fallback client is built lazily and only tried once, after the same-endpoint retry has already
failed. Both keys are optional and additive; existing configs without them keep working unchanged.

### Side-by-Side `artesian.toml` Layouts (Shared vs Isolated)

One MCP server can either serve a shared multi-collection allowlist or isolate a single project in
its own config file.

| Layout | Shared Allowlist Config (`[memory.collections.<name>]`) | Isolated Per-Project Config |
| --- | --- | --- |
| **Use when** | One host/agent needs multiple collections with per-entry ACLs | One repository or agent must only ever reach one collection/project |
| **Collection override** | Tool callers may pass `collection = "work"` or `collection = "docs"` | Omit other entries; callers stay pinned to the default `[memory].collection` |
| **Write control** | Per-collection `access = "read-only"` or `"read-write"` | Single `access` policy for the whole config (or read-only Qdrant key) |

**Option A — Shared `[memory]` + `[memory.collections.<name>]`:**

```toml
plugin_toolset = "core"

[memory]
backend = "qdrant"
collection = "work"
project = "my-project"
qdrant_url = "http://<SERVER_HOST>:6334"
qdrant_api_key_file = "~/.config/artesian/qdrant.key"

[memory.collections.work]
project = "my-project"
access = "read-write"

[memory.collections.docs]
project = "docs"
access = "read-only"
```

**Option B — Isolated per-project config:**

```toml
plugin_toolset = "core"

[memory]
backend = "qdrant"
collection = "my-project"
project = "my-project"
qdrant_url = "http://127.0.0.1:6334"
qdrant_api_key_file = "~/.config/artesian/qdrant.key"
```

**How `project` override and `access` interact:**

- **`project` override:** When a caller passes `project` on `memory.find`, `memory.context`, or
  `memory.store`, recall/write scoping uses that `project` (within the selected collection's
  boundary — recall returns `project ∪ shared` inside that collection). When omitted, `[memory].project`
  (or the selected `[memory.collections.<name>].project`) applies. Always pass `project` explicitly
  and avoid overriding `collection` unless you intentionally switch between allowlisted entries.
- **`access = "read-only" | "read-write"`:** Enforced inside `artesian-mcp` before touching the
  backend. Entries set to `"read-only"` block `memory.store`, `memory.revise`, `memory.link`,
  `memory.retract`, and `used_ids` / `memory.mark_used` updates. Default is `"read-write"` for
  explicit entries and `"read-only"` for newly auto-discovered collections under
  `[memory.collections_discovery]`.

### `qdrant_api_key_file` (`0600`) & Auth Troubleshooting

Keep Qdrant API keys out of git and config files. Artesian resolves the key in strict precedence
order (`resolve_qdrant_api_key` in `crates/artesian-core/src/config.rs`):

1. **`qdrant_api_key_env`** — if configured and that environment variable is set and non-empty,
   its value wins immediately.
2. **`qdrant_api_key_file`** — supports `~/...` and `$HOME/...` expansion. Accepts either a plain
   single-line key file or an env-assignment file containing `<VAR_NAME>=<key>` matching
   `qdrant_api_key_env`.

```shell
mkdir -p ~/.config/artesian
chmod 700 ~/.config/artesian
printf '%s\n' '<YOUR_QDRANT_API_KEY>' > ~/.config/artesian/qdrant.key
chmod 600 ~/.config/artesian/qdrant.key
```

Common failure modes:

| Symptom | Likely Cause | Fix |
| --- | --- | --- |
| HTTP `401` / gRPC `UNAUTHENTICATED` | Missing, empty, or stale key; wrong file path; or read-only key used on a write | Check `chmod 600` ownership/readability, verify env var isn't overriding the file with a stale value, and confirm write endpoints use a read-write key |
| Connection refused / timeout | Wrong port (`:6333` REST vs `:6334` gRPC), firewall, or Qdrant bound only to `127.0.0.1` | Verify `qdrant_url` matches the gRPC port (`:6334`) and `qdrant_rest_url` matches `:6333`; for loopback-only servers, connect over SSH stdio (`ssh <SERVER_HOST> artesian mcp ...`) |
| `artesian doctor` reports REST failure separately from gRPC | One endpoint is reachable while the sibling port is blocked or unauthenticated | Pass `--qdrant-rest-url` explicitly when REST is not the default sibling of gRPC |

## PgVectorBackend

`PgVectorStore` (feature `pgvector`) adapts PostgreSQL + pgvector to the `VectorStore` trait, so a
team already running Postgres can use it as the shared memory store with no extra service. CI
explicitly runs the live round-trip test against a disposable PostgreSQL instance with pgvector.

## Adding a vector backend (the `VectorStore` adapter pattern)

A new vector engine is a thin adapter, not a fork. Implement the six `VectorStore` methods and the
generic `VectorMemoryBackend<V>` gives you embedding, chunk-on-store, RRF hybrid, reranking, L0-L3
tiering, payload tenancy, and `node_id` drill-down for free — no core change.

Worked example: `crates/aquifer/src/pgvector.rs` (feature `pgvector`).

1. **Feature + deps** — add a Cargo feature and optional client deps; gate the module with
   `#[cfg(feature = "<name>")]`.
2. **Store type** — `struct YourVectorStore` holding the connection/config, with `connect(config)`.
3. **`impl VectorStore`**:
   - `ensure_collection` — create the collection/table with the right vector dimension and distance;
   - `ensure_payload_index` — index the tenancy/keyword payload fields;
   - `upsert` — write points `{ id, vector, payload }`;
   - `search` — vector ANN and/or keyword, honoring the normalized `Filter` (eq / in / range /
     exists, with must / should / must_not);
   - `get` — fetch a point by id (used for dedup and drill-down);
   - `capabilities` — advertise e.g. `supports_server_side_hybrid`; return `false` and Artesian runs
     RRF itself.
   Optionally `impl VectorCollectionAdmin` for snapshot / migrate support.
4. **Alias** — `pub type YourBackend = VectorMemoryBackend<YourVectorStore>;`.
5. **Gated test** — a `#[ignore]` integration test proving store → find → hybrid against a live
   instance; read the host from an env var, never hardcode it.

Keep the trait minimal: do not push embedding, RRF, or chunking into the adapter — those stay in
`VectorMemoryBackend` so every engine behaves identically. Never log credentials.

## Composing With Strong External Retrieval Engines

Artesian does not need to compete with specialized recall engines on raw retrieval quality. Treat a
strong external engine — for example an info-theoretic, hybrid, or domain-specific retriever — as a
`VectorStore` adapter. The adapter receives Artesian's normalized points `{ id, vector, payload }`,
honors `Filter` for tenancy and scoped recall, and returns `VectorSearchHit` values from its own ANN,
hybrid, sparse, or reranked search pipeline.

Because the seam stays at `VectorStore`, the external engine inherits Artesian behavior above the
substrate:

- chunk-on-store and parent `node_id` drill-down;
- keyword/vector hybrid RRF when the engine does not advertise server-side hybrid;
- optional reranking, entity signals, relation expansion, and small-to-big context windows;
- tenancy fields (`scope`, `agent_id`, `session_id`, `task_id`, `user_id`) through normalized
  payload filters.

A minimal stub shape is:

```rust
// SPDX-License-Identifier: Apache-2.0
use futures_util::{future::BoxFuture, FutureExt};
use aquifer::{
    MemoryResult, PayloadIndex, VectorCollection, VectorMemoryBackend, VectorPoint,
    VectorSearch, VectorSearchHit, VectorStore, VectorStoreCapabilities,
};

pub struct ExternalRecallStore {
    // client/config for the external engine
}

pub type ExternalRecallBackend = VectorMemoryBackend<ExternalRecallStore>;

impl VectorStore for ExternalRecallStore {
    fn ensure_collection(&self, _: VectorCollection) -> BoxFuture<'_, MemoryResult<()>> {
        async { Ok(()) }.boxed()
    }

    fn ensure_payload_index(&self, _: &str, _: PayloadIndex) -> BoxFuture<'_, MemoryResult<()>> {
        async { Ok(()) }.boxed()
    }

    fn upsert(&self, _: &str, _: Vec<VectorPoint>) -> BoxFuture<'_, MemoryResult<()>> {
        async { Ok(()) }.boxed()
    }

    fn search(&self, _: &str, _: VectorSearch) -> BoxFuture<'_, MemoryResult<Vec<VectorSearchHit>>> {
        async { Ok(Vec::new()) }.boxed()
    }

    fn get(&self, _: &str, _: &str) -> BoxFuture<'_, MemoryResult<Option<VectorPoint>>> {
        async { Ok(None) }.boxed()
    }

    fn capabilities(&self) -> VectorStoreCapabilities {
        VectorStoreCapabilities {
            supports_server_side_hybrid: true,
            supports_sparse: true,
        }
    }
}
```

Keep the adapter responsible only for storage/search translation. Leave chunking, embedding model
compatibility checks, relation expansion, and memory policy in `VectorMemoryBackend`.

## Reserved backends

`TencentDBBackend` remains a reserved backend name behind the same `MemoryBackend` trait.
