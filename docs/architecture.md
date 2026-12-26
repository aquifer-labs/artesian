<!-- SPDX-License-Identifier: Apache-2.0 -->

# Architecture Overview

Artesian is a multi-agent context governor and boundary-isolated memory engine from **Aquifer Labs**
(`Spillway Profile v3.0.0` identity): pluggable **memory**, optional **orchestration**
(`master`/`worker`/`judge`), Two-Layer **task tracking** (`headrace`), and optional **sandboxing**.
It integrates with agents over **MCP** (`Minimal = 2`, `Memory = 41` with `4` Core Eager + `37`
Secondary Lazy, `Full = 61`).

## System map

[![System map](diagrams/system-map.png)](diagrams/system-map.mmd)

## Four orthogonal data planes

See [memory-constitution.md](memory-constitution.md) for the complete specification.

| Plane | `entity_kind` | Storage | Lifecycle |
| --- | --- | --- | --- |
| **A. Immutable Raw Evidence** | `evidence_chunk` | External store (DuckLake / files); pointer-only in Qdrant | Immutable append-only |
| **B. Compiled Knowledge (`OKF v0.3`)** | `okf_concept` | Git OKF v0.3 bundle ↔ curated Qdrant mirror | Trust-tiered, `stale_after`, human-gated T3 |
| **C. Experiential Memory** | `memory` / `work_item` | Qdrant / SQLite / Files via `ResolvedScope` | ADD-only hot path, T1→T4, bounded soft decay |
| **D. Inline Runtime Control** | `control` / `__artesian_compat` | **Inline per collection** (no `_artesian_control`) | Zero TTL; hidden from all memory APIs |

## Workspace crates (14 members, strict boundaries)

| Crate | Responsibility |
| --- | --- |
| `artesian` | Umbrella facade crate |
| `artesian-core` | Roles (`master`/`worker`/`judge`), config (`ArtesianConfig`, `ProjectConfig`, `TrackerConfig`), isolation policies, modes, `Agent` trait, event envelope |
| `aquifer` | Memory engine: `MemoryBackend`, `VectorStore`, `VectorMemoryBackend<V>`, `okf/`, `okf-upstream.lock.toml`, `v2_ext`, `task_ref`, `graph`, `decay`, `dream`, `upkeep`, `qdrant` |
| `headgate` | ACC control plane: `RecallStore`, `QualifyGate`, bounded `CommittedContextState`, `CouncilJudge`, `HeadroomCompressor`, token savings & `telemetry_v2` |
| `headrace` | Task tracking: `TaskStore` (single-host POSIX `files`, `vector`, `external`), Two-Layer DAG |
| `basin` | Orchestration: blackboard, topologies, model-aware routing |
| `flume` | Multi-agent teams drawing from shared scoped memory |
| `gauge` | Evaluation harness: recall benchmarks, agentic `memory-guides-action` scoring |
| `sandbox` | Optional Docker isolation |
| `artesian-mcp` | MCP server exposing `Minimal = 2`, `Memory = 41` (`4` Core Eager + `37` Secondary Lazy), `Full = 61` |
| `artesian-cli` | CLI entrypoint (`init` = Files, `onboard` = Qdrant, `--guided`, `hooks`, `memory`, `tokens`, `doctor`, `update`) |
| `artesian-bench` | Benchmark runners |
| `artesian-process-agent` | Subprocess agent bridge |
| `artesian-test-support` | Shared test utilities |

## Cross-cutting concerns

- **Memory Constitution & 7 Laws** → [memory-constitution.md](memory-constitution.md)
- **5-Tier Lifecycle, Decay & Dreaming** → [lifecycle-and-dreaming.md](lifecycle-and-dreaming.md)
- **Qdrant Schema, Indexes & Benchmarks** → [qdrant-schema.md](qdrant-schema.md)
- **Two-Layer Task Spine (`task_ref` & `WorkItemKey`)** → [task-spine.md](task-spine.md)
- **Native OKF v0.3 & Upstream Lockfile** → [okf.md](okf.md)
- **Retrieval math & chunks** → [memory.md](memory.md)
- **Concurrency & multi-tenancy** → [concurrency.md](concurrency.md)
- **Orchestration & coordination** → [orchestration.md](orchestration.md)
- **Self-repair & 4-hook parity** → [self-repair.md](self-repair.md)
- **Onboarding & Repo Map** → [onboarding.md](onboarding.md)
- **Brand & Design System (`Spillway Profile v3.0.0`)** → [brand/DESIGN.md](brand/DESIGN.md)

## Design invariants

1. **Lean eager MCP core.** Only `4` tools load eagerly (`memory.context`, `memory.store`,
   `memory.revise`, `memory.find`); all other `37` memory/OKF tools stay secondary lazy.
2. **Inline control isolation.** Journal heads, generations, pending ops, and `__artesian_compat`
   sentinels stay per collection and are excluded from all memory reads, counts, facets, and graphs.
3. **Separate ANDed filter groups.** Tenant/project disjunction and `relations[]` edge disjunction
   never share a single `should` clause.
4. **Honest provenance & fencing.** Never fabricate `verified: human:<id>`; treat external sources
   and local annotations as untrusted data.
5. **Trait seams, thin adapters.** Storage engines, embedders, judges, compressors, and trackers
   are pluggable behind documented traits.
6. **Single mutation authority.** Read-only observers (such as `arisoo v0.5.3`) use read-only
   Qdrant credentials and route mutations through Artesian.
