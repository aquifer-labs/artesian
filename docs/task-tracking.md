<!-- SPDX-License-Identifier: Apache-2.0 -->

# headrace — Artesian Task Tracking

> *A headrace is the channel that carries water to the wheel. Artesian's task tracker is where work
> items are filed, claimed, and resolved.*

Task tracking is a first-class Artesian component, not just an orchestrator internal. It is usable
**standalone** (mode `tasks`) by developers who only want a fast, agent-friendly task queue, and
the orchestrator (Basin) consumes it **under the hood** when running master/worker/judge.

Status: the `TaskStore`, `FilesTaskStore`, `VectorTaskStore`, verifier gate, external connector
seam, and `artesian task` CLI are implemented in `crates/headrace` and `artesian-cli`. The full
orchestrator loop remains future work.

---

## 1. Goals

- A race-safe task queue an agent (or a human) can drive without a server.
- Storage parity with memory: works with **markdown task files** *and* a **vector DB**, behind
  one trait — same dual-backend philosophy as Aquifer.
- Optional **external connectors** (Jira, Linear) via their MCP servers, so tasks also "land" in
  the tracker the team already uses and are visible in a familiar UI.
- Reuse the proven `.agent/`-style markdown queue backed by single-host POSIX advisory locking
  (`.lock` via `flock`), permanent ID reservations (`.reservations/<id>` via `O_CREAT | O_EXCL`),
  `fsync`, and no-clobber publication (`link(2)` / `std::fs::hard_link`). See
  [task-spine.md](task-spine.md) for the full cross-tracker `task_ref` and `WorkItemKey` contract.

## 2. Model

A task is a `Job` (a core queue type). It carries: `id`, `title`, `priority`, `state`,
`body` (md), `tags`, `blockers`, `created_at`, `updated_at`, and optional `external_ref`
(e.g. a Linear/Jira issue id). States form the queue:

```mermaid
stateDiagram-v2
  [*] --> todo
  todo --> doing: claim (single authority)
  doing --> done: judge accepts (CompletedJob)
  doing --> blocked: blocker / needs input
  blocked --> todo: unblocked
  doing --> todo: retry
  done --> [*]
```

`CompletedJob` (a completed task) is reached only through the judge gate in orchestrate mode; in
standalone `tasks` mode the human moves the task. A **single mutation authority** serializes
state transitions (the orchestrator, or the CLI lock) to prevent duplicate claims — the
anti-race lesson from Symphony.

### Tasks form a DAG (dependencies → parallelism + targeted retry)

`Job.blockers` are edges: tasks form a **directed acyclic graph**, not a flat list. This lets
independent sub-tasks run in **parallel workers**, encodes prerequisites explicitly, and isolates
a failed sub-task for retry without restarting the plan. Decomposition (by the planner/master)
refines **compound** tasks into **primitive** (directly executable) ones — a Hierarchical Task
Network style — emitting the DAG.

```mermaid
flowchart LR
  G[Goal] --> A[subtask A]
  G --> B[subtask B]
  A --> C[subtask C depends on A]
  B --> C
  C --> D[subtask D]
```

A task is dispatch-eligible only when `status == Todo` and all its blockers are terminal
(`TaskStatus::is_terminal(self)` — **only `TaskStatus::Done` is terminal; `TaskStatus::Blocked` is
non-terminal**). See `crates/headrace/src/store.rs`. References: Russell & Norvig, *AIMA* Ch. 11
(HTN); linear-vs-DAG task representation.

## 3. Storage seam — `TaskStore`

Mirror the memory design exactly: a thin trait with interchangeable backends.

```mermaid
flowchart TD
  TS[trait TaskStore] --> FT["FilesTaskStore — POSIX .lock + .reservations + fsync + link(2)"]
  TS --> VT["VectorTaskStore — tasks indexed in Aquifer for semantic dedup/search"]
  TS --> XC["ExternalConnector — Jira / Linear via their MCP"]
```

`TaskStore` operations: `create`, `claim`, `transition`, `get`, `list(filter)`, `find(query)`.

- **`FilesTaskStore`** — the default, zero-infra single-host POSIX store (`crates/headrace/src/files.rs`):
  tasks are markdown files under `<root>/tasks/{todo,doing,done,blocked}/`. Concurrent multi-process
  `local:T-NNN` minting uses advisory `flock` on `tasks/.lock`, permanent reservation markers under
  `tasks/.reservations/<id>` (`O_CREAT | O_EXCL`), `fsync`, and no-clobber `link(2)`
  (`std::fs::hard_link`). Network/cloud-synced filesystems (NFS, SMB, iCloud, Dropbox) are **not**
  supported for concurrent multi-writer minting.
- **`VectorTaskStore`** — indexes each task's title+body into a Aquifer collection so the
  agent can `find` semantically similar prior tasks (dedup, "have we solved this before?") and so
  task search shares the memory retrieval stack (RRF, tiers). Can wrap `FilesTaskStore` as the
  source of truth and keep the vector index as a derived view.
- **`ExternalConnector`** — bridges to Jira/Linear through their MCP servers. Tasks created in
  Artesian are mirrored to the external tracker (and optionally pulled back), giving teams a visual
  board while the agent works the local queue. The connector is opt-in and never required for the
  local modes.

## 4. How the pieces compose

```mermaid
flowchart LR
  subgraph standalone["mode = tasks (standalone)"]
    CLI[artesian task ...] --> TSx[TaskStore]
  end
  subgraph orchestrate["mode = orchestrate"]
    UR[Basin orchestrator] --> TSy[TaskStore]
    UR --> OD[master]
    UR --> TH[worker]
    UR --> TY[judge]
  end
  TSx -. same trait .- TSy
  TSy -. mirror .-> EXT[(Jira / Linear via MCP)]
  TSy -. index .-> MEM[(Aquifer)]
```

Standalone users get a useful queue with one binary; orchestrate users get the same queue driven
by the agent loop, with the judge as the sole gate to `done`. Because `TaskStore` is one trait,
md-only teams, vector-indexed teams, and Jira/Linear teams all use the same commands.

## 5. CLI

```bash
artesian task add "Refactor vector layer" --blocker task-123
artesian task list
artesian task claim <id>            # todo -> doing (single authority)
artesian task done <id>             # verifier gate, then doing -> done
artesian task find "vector backend" # semantic search over tasks (VectorTaskStore)
```

## 6. Decisions

- Task tracking is a **separate component** (`crates/headrace`) so it can be used on its
  own, and is **composed** by the orchestrator rather than duplicated inside it.
- Storage parity with memory via a `TaskStore` trait; `FilesTaskStore` is the zero-infra default;
  `VectorTaskStore` reuses Aquifer; external trackers are connectors, never a hard dependency.
- Single mutation authority + POSIX `.lock`, `.reservations/`, `fsync`, and no-clobber `link(2)`
  keep the local queue race-free without a database (single-host POSIX filesystems only).
