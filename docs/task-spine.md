<!-- SPDX-License-Identifier: Apache-2.0 -->

# Universal Work-Item / Task-Key Spine (`task_ref`)

Artesian ties memories, decisions, PRs, incidents, and session checkpoints to concrete work across
external trackers **and** solo local repos — without polluting the curated 8-predicate memory
ontology. The canonical parser lives in `crates/aquifer/src/task_ref.rs`; work-item metadata rides
in `metadata["artesian.v2.ext"].work_item` (`crates/aquifer/src/v2_ext.rs`).

---

## 1. Canonical `task_ref` Grammar & 9 Built-In Providers

Every canonical work-item reference uses the form `<provider>:<key>`. Its node identifier carries
the `work_item:` prefix and is capped at **`MAX_ENTITY_CHARS = 128` Unicode scalars**
(`task_ref <= 118` chars):

| Provider | Example `task_ref` | Target `node_id` |
| --- | --- | --- |
| `jira` | `jira:OKDWH-17540` | `work_item:jira:OKDWH-17540` |
| `asana` | `asana:DPT-1234` | `work_item:asana:DPT-1234` |
| `notion` | `notion:BOT-123` | `work_item:notion:BOT-123` |
| `linear` | `linear:ENG-42` | `work_item:linear:ENG-42` |
| `trello` | `trello:BOARD-19` | `work_item:trello:BOARD-19` |
| `gh` | `gh:owner/repo#123` | `work_item:gh:owner/repo#123` |
| `gh-pr` | `gh-pr:owner/repo#456` | `work_item:gh-pr:owner/repo#456` |
| `obs` | `obs:projects/foo#T-12` | `work_item:obs:projects/foo#T-12` |
| `local` | `local:T-001` | `work_item:local:T-001` |

`BUILTIN_PROVIDERS` is bounded to those 9 providers; `MAX_PARSE_INPUT_BYTES = 64 KiB`.

### 5-Stage Deterministic Parser

1. Explicit `<provider>:<key>` references.
2. GitHub PR/Issue URLs, `[[obs#anchor]]` links, and configured `base_url` patterns.
3. Active project `[projects.<name>.tracker].key_patterns`.
4. Explicit opt-in `secondary_trackers`.
5. Zero-padded `local:T-NNN` fallback when `fallback = "headrace_markdown"`.

Ambiguous unmatched bare keys are **never** guessed into synthetic provider edges.

---

## 2. Qualified `WorkItemKey` Identity

Two independent projects can legitimately both mint `local:T-001`. Grouping, caches, inverse
lookups, DAG traversal, and read-only detail APIs therefore key strictly on:

```text
WorkItemKey = (collection, resolved_scope, canonical_task_ref)
```

- Omitting `project` when refs collide across scopes returns **`409 Conflict`** with
  disambiguating candidates — never silent merging.
- Legacy unprefixed `task_id` values and `headrace` `node_id: "task:<id>"` remain read-compatible
  in a separate **"Legacy / Unprefixed"** bucket without silent hot-path rewrites.

---

## 3. Configuration (`[projects.<name>.tracker]`)

Because `[memory.projects.<name>]` already holds `IsolationPolicy`, per-project tracker settings
live under a separate optional **top-level `[projects.<name>.tracker]`** table so existing
isolation configs never collide:

```toml
[projects.example.tracker]
provider = "jira"            # jira | asana | notion | linear | trello | gh | gh-pr | obs | local | none
base_url = "https://tracker.example.org/browse/{key}"
allowed_origins = ["https://tracker.example.org"]
key_patterns = ["EX-\\d+"]
fallback = "headrace_markdown"
allow_loopback_http = false  # explicit opt-in only; never general http://
```

Zero secrets are stored inside `[projects.<name>.tracker]`.

### Final-Parsed-URL Validation

Both write-time Rust (`url::Url`) and read-time Swift (`URLComponents`) validate the **final
parsed URL** (never the raw `base_url` scheme string alone):

- Strict RFC 3986 path-segment and query-value percent-encoding (`PATH_SEGMENT_ENCODE_SET`).
- Must match `allowed_origins[]`.
- Rejects userinfo/credentials, CR/LF, backslashes, and `..` / `%2e%2e` traversal segments.
- For Obsidian links: enforces **`obsidian://open`** only with an allowlist of
  `{vault, file, heading}` query keys.
- `allow_loopback_http` defaults to **`false`**. Validation failures render as inert text.

---

## 4. Strict Two-Layer Graph Separation

Artesian enforces a hard boundary between semantic memory edges and task dependency edges
(`crates/aquifer/src/graph.rs`):

| Layer | Allowed Source → Target | Allowed Predicates |
| --- | --- | --- |
| **Layer 1 (Memory → Task)** | `entity_kind = "memory"` / `"okf_concept"` → `work_item:<task_ref>` | **`part_of` ONLY** for structural containment; non-containment associations ride in `task_id` / `secondary_refs[]` |
| **External Evidence** | `memory` / `okf_concept` → external evidence ref (`doc:<id>`, immutable commit/PR URL + SHA, SHA-256 digest) | **`evidenced_by`** — strictly **rejects** logical `work_item:` and `task:` node targets |
| **Layer 2 (Task → Task)** | `entity_kind = "work_item"` → `entity_kind = "work_item"` | `blocks`, `parent_of`, `relates_to`, `duplicates`, `implemented_by` (`WORK_ITEM_PREDICATES`) |

- Read-time inverses (`blocked_by`, `subtask_of`, `implements`, `duplicated_by`) are computed on
  query — never stored twice.
- Default semantic `expand_scoped_neighbors` **excludes `work_item` hops** unless
  `include_work_items = true`.
- Never emit `mentions`, `blocks`, `parent_of`, `relates_to`, `duplicates`, or `implemented_by`
  from a memory node or to a bare ticket literal.
- Super-epics exceeding `MAX_RELATIONS_PER_RECORD = 64` resolve completely via the paginated
  `child.work_item.parent_ref` fallback scan (and `secondary_refs[]` allows up to `256` refs,
  returning an error rather than silently truncating).

---

## 5. Single-Host POSIX Local Mode (`headrace`)

When no external tracker is configured (`fallback = "headrace_markdown"`), `crates/headrace`
manages local work items under `tasks/{todo,doing,done,blocked}/<id>-<slug>.md` plus Obsidian
`obs:path#T-NN` heading/checkbox mapping (`[ ]`, `[/]`, `[x]`, `[-]`).

**Single-host POSIX concurrency protocol** *(NFS, SMB, iCloud, and concurrent multi-writer
Obsidian Sync folders are explicitly excluded)*:

- Advisory `.lock` file coordinates writers across processes.
- Permanent `.reservations/<id>` minted via `O_CREAT | O_EXCL` (IDs are never reused).
- Temp file + `fsync` + `link(2)` no-clobber publication (fails on `EEXIST`; no raw overwriting
  `rename(2)`).
- `.reservations/.pending-sync/<id>` crash-recovery journal for interrupted writes.
- **`Task::is_dispatch_eligible` fix:** `TaskStatus::Blocked` is **not** terminal; only
  `TaskStatus::Done` satisfies blocking dependencies (`crates/headrace/src/store.rs`).

---

## 6. Storage & `ART-22` Benchmark Verdict

Primary `task_ref` lives in the indexed `task_id` keyword field (`node_id = "work_item:<task_ref>"`
on `entity_kind = "work_item"` nodes). Full metadata (`primary_ref`, `secondary_refs[]`,
`provider`, `status`, `title`, `external_url`, `parent_ref`, `has_overflow_refs`) lives in
`metadata["artesian.v2.ext"].work_item`, omitted when empty to preserve canonical-write
fingerprints.

Before activating a top-level `task_refs` keyword array index, secondary refs are discoverable via
a scoped, paginated fallback scan returning `{ next_cursor, incomplete }` when page budgets stop
early.

### `ART-22` Benchmark Verdict: **`ACTIVATE task_refs INDEX`**

Measured read-only against live Qdrant `v1.19.2` (`58,907` points: `bots = 510`, `homelab = 6,194`,
`personal = 52,203`; `n = 30` keep-alive client RTT after 2 warmups):

- **Arm 1 — Multi-ref rate (`> 10%` of linked records):**
  - Structured (`v2_ext.work_item.secondary_refs` stored pre-backfill): `0 / 5,151 = 0.0%` (`FALSE`)
  - Heuristic potential (conservative regex on `task_id + tags + content[:4096]`):
    **`1,890 / 11,456 = 16.50%`** (`1,047 / 5,151 = 20.33%` of `task_id`-linked; `personal`:
    `17.35%` / `22.85%`; `homelab`: `4.02%`; `bots`: `1.67%`) → **`TRUE`**
- **Arm 2 — `personal` unindexed secondary-ref scan latency (`p95 > 150 ms`):**
  - Server-side `match`, largest project (`15,100` pts): **`p95 = 160.81 ms`** (`p50 = 146.12 ms`,
    `srv_p95 = 160.123 ms`) → **`TRUE`**
  - Server-side `match`, largest tenant (`22,901` pts): **`p95 = 317.45 ms`** (`srv_p95 = 316.612 ms`)
    → **`TRUE`**
  - Server-side `match`, full collection (`52,203` pts): **`p95 = 750.83 ms`**
    (`srv_p95 = 749.451 ms`) → **`TRUE`**
  - Client-side paginated fallback (`limit = 256`, `59` pages): **`p95 = 850.35 ms`**
    (`p50 = 334.77 ms`, `p99 = 867.12 ms`) → **`TRUE`** *(median `144` pts / `1` page: `16.65 ms`)*
  - `homelab` largest project (`4,372` pts) also exceeded `150 ms` (`186.79 ms` server /
    `855.09 ms` paginated).

**Decision:** Both OR-gate arms fired — activate the top-level `task_refs` keyword array index in
Qdrant for secondary-ref lookup. (`ART-23` embedding model switch remains **`DEFERRED`**; see
[docs/qdrant-schema.md](qdrant-schema.md#4-benchmark-verdicts).)

---

## See Also

- [Task tracking overview (`headrace`)](task-tracking.md)
- [Memory Constitution (7 Laws & `evidenced_by`)](memory-constitution.md)
- [Qdrant Schema & Migration](qdrant-schema.md)
- [Guided Onboarding (branch 4 tracker choice)](onboarding.md)
