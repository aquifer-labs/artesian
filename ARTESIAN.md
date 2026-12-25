<!-- SPDX-License-Identifier: Apache-2.0 -->

# ARTESIAN

Artesian is a **memory controller for AI agents** built by **Aquifer Labs** (`Headgate Spillway`
brand identity): a control plane that layers bounded committed context, a qualify gate,
bitemporal OKF v0.3 governance, and pluggable retrieval over any storage backend — so agents
accumulate knowledge they actually own, without flooding the prompt or silently drifting.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/artesian-hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/brand/artesian-hero-light.svg">
    <img alt="Artesian — Headgate Spillway identity" src="docs/brand/artesian-hero-light.svg" width="100%">
  </picture>
</p>

## Concept names (hydro family)

The naming family draws from hydrology — the physics of water moving through rock under pressure.

| Name | Role |
|---|---|
| **Artesian** | the product; **Headgate Spillway** mark — regulated pressurized reservoir releasing only the right context through a sluice gate into a calm tailrace basin |
| **Arisoo (아리수)** | sibling lakehouse & read-only Memory Observatory (`v0.5.0`; Han River S-estuary mark) |
| **Aquifer (`aquifer`)** | the memory store crate — saturated layer holding knowledge, `okf/`, `v2_ext`, `task_ref`, `decay`, `dream` |
| **Headgate (`headgate`)** | the ACC control plane: qualify-gate + bounded Committed Context State (CCS) + token savings / `telemetry_v2` |
| **Headrace (`headrace`)** | the task DAG & single-host POSIX local work-item store (`tasks/{todo,doing,done,blocked}/`) |
| **Basin (`basin`)** | the orchestration crate — collects and routes multi-agent flow |
| **Flume (`flume`)** | agent teams — a cluster of workers drawing from one aquifer |
| **Gauge (`gauge`)** | the evaluation & benchmark harness crate |
| **Sandbox (`sandbox`)** | optional Docker isolation crate |
| **Recharge** | consolidation: proposal-first dreaming that promotes durable knowledge upward |
| **Saturation** | bounded-budget enforcement: a saturated layer cannot absorb more without eviction |

Canonical orchestration role strings: `master` / `worker` / `judge`.

## Ecosystem & Target Versions

| Component | Target Release | Notes |
|---|---|---|
| `artesian` | `v1.0.0` *(workspace `Cargo.toml` currently `0.7.0`)* | Core Rust workspace (`14` member crates) |
| `arisoo` | `v0.5.0` | Lakehouse & read-only Memory Observatory |
| `ocf` | `v0.2.1` | Open Committed-state Format specification |
| `piaduct` | `v0.0.7` | Pi integration bridge |
| `artesian-langchain` | `v0.2.0` | LangChain / LangGraph adapter |

Upstream pins (`crates/aquifer/okf-upstream.lock.toml`):
- `open-knowledge-format v0.3` @ `527e81aff55992be21507e97004286789126f88c`
  (`spec_sha256 = a1fcc51be23fce5c1e4e198f0a71af6046a5286503959caa4009311f74fac3f1`)
- `GoogleCloudPlatform/knowledge-compiler v1.4.6` @ `a7b246202aee57cfbda1174646aff7ea5ee2b3ca`

## Origin

An *artesian well* taps a confined aquifer — a saturated rock layer sealed above and below by
impermeable rock. Hydraulic pressure drives water to the surface without pumping. Similarly, an
agent should not pump an entire corpus into its prompt to find what it needs; a **headgate
spillway** meters a bounded, pressurized knowledge layer so the right facts surface cleanly.

**Daniel Bernoulli** (1700–1782) formulated the fluid mechanics equation behind this pressure
(*Hydrodynamica*, 1738). His uncle **Jacob Bernoulli** discovered the *Bernoulli numbers*, and
**Ada Lovelace's** Note G (1843) presented the first published algorithm to compute them.

## Principles

1. **Memory control first.** The ACC qualify-gate (arXiv:2601.11653) and the **7 Fundamental Laws**
   ([docs/memory-constitution.md](docs/memory-constitution.md)) govern every write and promotion.
2. **4 orthogonal data planes.** Raw evidence (`evidence_chunk`), compiled OKF v0.3 knowledge
   (`okf_concept`), experiential memory (`memory`), and inline per-collection control state
   (`control` / `__artesian_compat` — **no** shared `_artesian_control` collection).
3. **MCP-first, lean eager core.** `Minimal = 2`, `Memory = 41` (`4` Core Eager: `memory.context`,
   `memory.store`, `memory.revise`, `memory.find` + `37` Secondary Lazy), `Full = 61`.
4. **Honest CLI defaults.** `artesian init` defaults to `Files`; `artesian onboard` defaults to
   `Qdrant`.
5. **Pluggable at every seam.** Storage (`Files`, `Qdrant Edge`, `Qdrant`, `sqlite-vec`, `pgvector`,
   `OKF`), judges, compressors, trackers (`9` built-in providers), and agent harnesses.
6. **Lossless concept metadata (not entire-bundle bijectivity).** Native OKF v0.3 preserves concept
   frontmatter, extensions, and lineage without claiming arbitrary asset/navigation bijectivity.
7. **Benchmark-gated changes.** Retrieval and embedding changes ship only against measured gates
   (`ART-22`: `ACTIVATE task_refs INDEX`; `ART-23`: `DEFERRED`).
8. **Open (Apache-2.0).** Zero private cloud dependency; you own your data and your stack.
