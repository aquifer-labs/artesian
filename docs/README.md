<!-- SPDX-License-Identifier: Apache-2.0 -->

# Artesian Documentation

Artesian is the **Headgate Spillway** context governor and boundary-isolated memory engine from
**Aquifer Labs** (target release **`v0.8.0`**; sibling ecosystem: `arisoo v0.5.0`, `ocf v0.2.1`,
`piaduct v0.0.7`, `artesian-langchain v0.2.0`).

New here? Start with **[onboarding.md](onboarding.md)**, then
**[memory-constitution.md](memory-constitution.md)** and **[architecture.md](architecture.md)**.

### Core Constitution & Architecture

| Doc | What it covers |
| --- | --- |
| [memory-constitution.md](memory-constitution.md) | 4 orthogonal data planes, 7 Fundamental Laws, curated 8-predicate vocabulary, copy-paste `ARTESIAN_MEMORY_RULES.md` |
| [lifecycle-and-dreaming.md](lifecycle-and-dreaming.md) | T0–T4 transition matrix, bounded soft decay math, `S_dream`, proposal-first dreaming |
| [qdrant-schema.md](qdrant-schema.md) | `metadata["artesian.v2.ext"]`, 27 unconditional indexes, inline control (no `_artesian_control`), `ART-22`/`ART-23` verdicts |
| [task-spine.md](task-spine.md) | `task_ref` (9 providers), `WorkItemKey`, `[projects.<name>.tracker]`, Two-Layer Graph, POSIX `headrace`, `ART-22` verdict |
| [architecture.md](architecture.md) | Top-level system map and all 14 workspace crates |
| [positioning.md](positioning.md) | Why Artesian, and how it relates to adjacent projects |
| [modes.md](modes.md) | Operating modes: `memory`, `orchestrate`, `full`, `advanced` |
| [context-tree.md](context-tree.md) | Layered, priority-ordered context-md tree |

### Memory — Aquifer

| Doc | What it covers |
| --- | --- |
| [memory.md](memory.md) | Short/long-term memory, retrieval math (E5-small, RRF k=60), L0–L3 tiers |
| [okf.md](okf.md) | Native OKF v0.3, upstream lockfile (`v0.3` + KC `v1.4.6`), lossless concept metadata, `okf.*` MCP tools |
| [ocf.md](ocf.md) | Open Committed-state Format (`v0.2.1`) |
| [governance.md](governance.md) | Qualify trail (`qualify.jsonl`), Context Hub untrusted fencing, Write-Correctness Tri-State |
| [backends.md](backends.md) | Backends (Files, Qdrant Edge, Qdrant, sqlite-vec, pgvector, OKF) and quantization |
| [upgrades.md](upgrades.md) | Rebuild-from-headwater migration, Qdrant snapshots, compatibility guards |
| [self-repair.md](self-repair.md) | Surviving context auto-compaction, 4-hook parity, `dream_on_compact` |

### Orchestration — Basin & Flume

| Doc | What it covers |
| --- | --- |
| [orchestration.md](orchestration.md) | Master/worker/judge, topologies, model-aware bindings, router |
| [teams.md](teams.md) | Agent teams (Flume): vendor-neutral lead + teammates over shared memory |
| [task-tracking.md](task-tracking.md) | `headrace` task tracker DAG (see also [task-spine.md](task-spine.md)) |
| [concurrency.md](concurrency.md) | Multi-tenancy, parallel access, session lanes |
| [loop-engineering.md](loop-engineering.md) | Autonomous memory-first agent loops |

### Guides & Operations

| Doc | What it covers |
| --- | --- |
| [onboarding.md](onboarding.md) | Repo map, 5-branch guided wizard (`--guided` + CI flags), `MEMORY.md` pointer rule, `4 / 37` tool split |
| [plugins.md](plugins.md) | Antigravity, Codex, and Claude Code plugins (`Minimal = 2`, `Memory = 41`, `Full = 61`) |
| [pi.md](pi.md) | Pi extension and 7-hook lifecycle |
| [mcp-troubleshooting.md](mcp-troubleshooting.md) | Diagnosing MCP connections, auth, and toolsets |
| [development.md](development.md) | Build, test, and contribution workflow |
| [roadmap.md](roadmap.md) | Target `v0.8.0` release roadmap and benchmark verdicts |

### Brand & Reference

| Doc | What it covers |
| --- | --- |
| [brand/DESIGN.md](brand/DESIGN.md) | **Headgate Spillway** visual identity, Liquid Glass dual-tier assets, WCAG 2.2 AA/AAA contrast matrix |
| [diagrams/README.md](diagrams/README.md) | Diagram sources and rendering |
| [Benchmarks (GitHub)](https://github.com/aquifer-labs/artesian/blob/main/benchmarks/README.md) | Retrieval benchmark: method, results, reproduce |

---

Role names: `master` / `worker` / `judge`.
