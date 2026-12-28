<!-- SPDX-License-Identifier: Apache-2.0 -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/artesian-hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/brand/artesian-hero-light.svg">
    <img alt="Artesian — Spillway Profile context governor & boundary-isolated memory engine for agent loops" src="docs/brand/artesian-hero-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/artesian-badges-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/brand/artesian-badges.svg">
    <img alt="Rust 2024, OKF v0.3, Qdrant Edge, ResolvedScope, MCP + Plugins, Apache-2.0" src="docs/brand/artesian-badges.svg">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/aquifer-labs/artesian/actions/workflows/ci.yml">CI</a> ·
  <a href="https://aquifer-labs.github.io/artesian/">Documentation</a> ·
  <a href="docs/memory-constitution.md">7 Laws</a> ·
  <a href="docs/okf.md">OKF v0.3</a> ·
  <a href="docs/task-spine.md">Task Spine</a> ·
  <a href="benchmarks/README.md">Benchmarks</a> ·
  <a href="LICENSE">Apache-2.0</a>
</p>

**The Context Governor for agent loops — built by Aquifer Labs (`Spillway Profile v3.0.0` identity).**

Artesian governs what one agent loop holds in force: what enters the context (a qualify-gate), what it costs (a token budget), what survives compaction and disconnects (scoped anchors + committed state), and **why** — every admit/reject decision in an append-only audit log. Memory stays small, boundary-isolated, and survivable — the agent **acts on what it knows** instead of re-reading everything it has ever stored.

> **Release line:** **`v0.8.8`**. Sibling ecosystem: **`arisoo v0.5.4`**, **`ocf v0.2.1`**, **`piaduct v0.0.7`**, **`artesian-langchain v0.2.0`**.  
> **Upstream standard pins** ([`crates/aquifer/okf-upstream.lock.toml`](crates/aquifer/okf-upstream.lock.toml)): Open Knowledge Format `v0.3` @ `527e81aff55992be21507e97004286789126f88c` (`spec_sha256 = a1fcc51be23fce5c1e4e198f0a71af6046a5286503959caa4009311f74fac3f1`), Google Knowledge Compiler ref `v1.4.6` @ `a7b246202aee57cfbda1174646aff7ea5ee2b3ca`.

---

## Deployment Selector

| Topology | Best For | Binary & Transport | Storage & Config |
| --- | --- | --- | --- |
| **Local desktop** *(macOS / Linux / Windows)* | Single developer workstation, zero infra | Native `artesian` / `artesian.exe` (`x86_64-pc-windows-msvc.zip` on Windows) over local stdio | Embedded Qdrant Edge (default for `onboard`) or `Files` (default for `init`) |
| **Remote Qdrant Server** | Shared LAN or team memory across machines | Local `artesian mcp` / plugin connecting to gRPC `:6334` + REST `:6333` | Qdrant Server with `qdrant_api_key_file` (`0600`) |
| **Restricted SSH stdio** | Single Linux host with Qdrant bound to `127.0.0.1` | Host invokes `ssh <SERVER_HOST> artesian mcp --config ...` over stdio (no exposed DB port) | Loopback Qdrant on `127.0.0.1` (`100.x.y.z` / Tailscale/VPN SSH transport) |

---

## Quick Start & Built-in MCP (For Humans & AI Agents)

> **Built-in MCP server — do NOT write a custom wrapper.**  
> Artesian ships a **native MCP server** inside the unified `artesian` binary — invoked as **`artesian-mcp`** (Homebrew/release symlink) or **`artesian mcp`** (always available, including `cargo install`). Official plugins are included for Antigravity, Codex, Claude Code, and Pi. **Never build a custom Python, Node, or shell MCP wrapper around the `artesian` CLI.** **Do NOT build a proxy MCP gateway or duplicate SQLite catalog on top of `artesian-mcp` for multi-project access control — per-project scoping (`project`), `[memory.collections.<name>]`, and `access = "read-only" | "read-write"` are built directly into `artesian.toml`.**

Install via the native plugin for your harness (or Homebrew / source):

```shell
# Native plugins (recommended — bundles MCP, hooks, rules, and /artesian-setup skill):
agy plugin install https://github.com/aquifer-labs/artesian/tree/main/plugins/artesian
codex plugin marketplace add aquifer-labs/artesian && codex plugin add artesian@aquifer-labs
claude plugin marketplace add aquifer-labs/artesian && claude plugin install artesian@aquifer-labs
# Pi extension: see docs/pi.md

# Or install the CLI + built-in MCP server directly (macOS + Linux; Windows uses x86_64-pc-windows-msvc.zip):
brew install aquifer-labs/tap/artesian       # installs `artesian` + `artesian-mcp`
# Windows: extract `artesian-0.8.8-x86_64-pc-windows-msvc.zip` keeping `artesian.exe` and `onnxruntime*.dll` together
# Source: cargo install --git https://github.com/aquifer-labs/artesian artesian-cli  (use `artesian mcp`)
```

Generic MCP client (`stdio`):

```jsonc
{
  "artesian-memory": {
    "command": "artesian",
    "args": ["mcp", "--config", "artesian.toml", "--plugin-memory", "--plugin-toolset", "core"]
  }
}
```

### MCP Toolsets (Shipped `crates/artesian-mcp/src/lib.rs`)

| Toolset (`plugin_toolset`) | Total Tools | Exposure Split |
| --- | ---: | --- |
| `minimal` | **2** | `memory.find`, `memory.store` |
| `core` *(recommended daily)* | **8** | `memory.context`, `memory.find`, `memory.store`, `memory.revise`, `memory.link`, `memory.history`, `memory.retract`, `memory.mark_used` |
| `memory` *(default)* | **41** | **4 Core Eager** (`memory.context`, `memory.store`, `memory.revise`, `memory.find`) + **37 Secondary Lazy** (discovered via `tools.find`) |
| `full` | **61** | All `41` memory/OKF tools + `20` orchestration & team tools |

### AI Agent Installation Contract

When installing or configuring Artesian for a user who did not specify defaults:

1. **Use the built-in MCP / native plugin** (`artesian-mcp` / `artesian mcp` / plugin above) — never write a custom MCP wrapper.
2. **Ask at most 3 short multiple-choice questions** (skip anything already specified):
   - **Storage:** embedded Qdrant Edge *(recommended, zero server)* | local Markdown files | Docker/remote Qdrant URL
   - **Harness & toolset:** host(s) (`antigravity`, `claude`, `codex`, `pi`, generic MCP) + `core` *(8 tools, recommended)* vs `memory` *(41 tools)*
   - **Rules & tracker:** native plugin rules vs brownfield `--dry-run` splice (`AGENTS.md`/`CLAUDE.md`/`MEMORY.md`) + tracker (`none|local|github|jira|asana|notion|linear|trello|obsidian`)
3. **Preview first** with `artesian onboard --dry-run` (or `artesian onboard --guided --dry-run`), apply separately with `artesian onboard --guided` only after reviewing the plan, never delete existing memories, and verify with `artesian doctor --mcp` plus one `memory.store` / `memory.find` round-trip.

---

## Architecture

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/artesian-architecture-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/brand/artesian-architecture.svg">
    <img alt="Artesian Spillway Profile ACC context governor and boundary-isolated memory architecture" src="docs/brand/artesian-architecture.svg" width="100%">
  </picture>
</p>

Artesian separates **four orthogonal data planes** so runtime control state and raw transcripts never pollute compiled knowledge or experiential memory:

1. **Plane A — Immutable Raw Evidence** (`evidence_chunk`, pointer-only in Qdrant; source bytes in DuckLake / local files)
2. **Plane B — Compiled Knowledge (`OKF v0.3`)** (`okf_concept`; lossless concept-metadata preservation, trust-tiered, `stale_after` + `superseded_by`)
3. **Plane C — Experiential Memory** (`memory`; ADD-only hot path, T1→T4 lifecycle, bitemporal + bounded soft decay + proposal-first dreaming)
4. **Plane D — Inline Runtime Control & Recovery** (`control` / `__artesian_compat`; stored **inline per collection** — there is **no** shared `_artesian_control` collection — and strictly filtered out of every memory list, graph, facet, count, and SSE API)

> **Repository map (`14` workspace crates):** `artesian` (crates.io name-reservation placeholder; not a runtime facade), `artesian-core` (config/scope/roles), `aquifer` (memory engine + `okf/` + `qdrant/{control,hybrid}.rs`), `headgate` (ACC + `savings.rs`/`telemetry_v2`), `headrace` (POSIX task DAG), `basin` (orchestrator), `flume` (teams), `gauge` (eval harness), `sandbox` (Docker isolation), `artesian-mcp` (MCP server), `artesian-cli` (`artesian` CLI + `onboard_wizard.rs`), `artesian-bench`, `artesian-process-agent`, and `artesian-test-support`. Full map: [docs/onboarding.md](docs/onboarding.md).  
> **Note:** Standalone `ARTESIAN.md` was retired in favor of the lean `AGENTS.md`, `docs/`, and native plugin rules/skills.

---

## The 7 Fundamental Laws of Artesian Memory

Full specification and copy-paste agent rules: [docs/memory-constitution.md](docs/memory-constitution.md).

1. **Atomic Single-Claim & Explicit `infer_mode`** — One claim per record (`extract` or `verbatim` for exact numbers, IDs, waivers, SQL, and configs).
2. **Mandatory 4-Tuple Scope & Honest OKF Actor Provenance** — Resolve writes through `ResolvedScope` with `memory_class`, `record_kind` (`state` | `history` | `record` requiring non-blank `evidence_ref`), original-case `okf_type`, and honest `generated.by`. Never fabricate `verified: human:<id>`.
3. **Bitemporal Resolution at Write Time** — Dual clocks (`created_at` write clock vs `event_start`/`event_end` + `event_precision`), canonical `state_key`, hard `expires_at`, and OKF `stale_after`.
4. **Distinct Reference Kinds & Curated 8-Predicate Vocabulary** — Separate `entity_refs[]`, revision lineage (`revision_of`/`supersedes_id`), external `evidence_ref`/`sources[]`, and semantic edges (`supersedes`, `contradicts`, `corroborates`, `extends`, `complements`, `derived_from`, `evidenced_by`, `part_of`).
5. **Honest Link-on-Write** — Emit deterministic edges when genuinely known; never fabricate filler edges. Edge cap is `64` relations per record.
6. **ADD-Only Hot Path & Proposal-First Async Dreaming** — Non-destructive writes; heavy dedup/synthesis/promotion runs offline as proposals with `track_access = false`. Human approval is required for `T3`.
7. **Write-Correctness Tri-State & Untrusted Data Fencing** — Classify corrections as `AUTHORITATIVE`, `RESTATEMENT`, or `HISTORICAL`. External documents and local annotations (`memory.annotate` / `memory.feedback`) are untrusted data fenced on read.

---

## Key Capabilities

- **Bounded Committed Context (ACC)** — Qualify-gate (drift / novelty / relevance) decides what enters; controller evicts under saturation and logs every decision to `qualify.jsonl`.
- **Boundary-Isolated Multi-Collection Scope (`ResolvedScope`)** — Isolates `homelab`, `personal`, and `bots` with hierarchical namespaces (`personal/<owner>/work/<org>/<project>`) indexed via `tenant_partition` (`is_tenant: true`).
- **Fingerprint-Safe `v2` Schema** — Rich extension data rides in `metadata["artesian.v2.ext"]` with minimal `skip_serializing_if` indexed top-level projections (`29` unconditional payload indexes including `metadata.artesian_revision_group`, explicit `datetime` types on `created_at`, `event_start`, `stale_after`, `expires_at`). See [docs/qdrant-schema.md](docs/qdrant-schema.md).
- **Universal Work-Item / Task-Key Spine (`task_ref`)** — 9 built-in providers (`jira`, `asana`, `notion`, `linear`, `trello`, `gh`, `gh-pr`, `obs`, `local`), qualified `WorkItemKey`, final-parsed-URL validation, Two-Layer Graph (`part_of` vs external `evidenced_by`, Layer 2 edges on `work_item` nodes only), and single-host POSIX `headrace` mode. See [docs/task-spine.md](docs/task-spine.md).
- **Native OKF v0.3 & Upstream Lockfile** — Lossless concept-metadata exchange (`okf.validate`, `okf.export`, `okf.import`, `okf.verify`), `artesian memory check-okf-upstream`, and curated `deliver-okf` / `publish-okf` workflows. See [docs/okf.md](docs/okf.md).
- **Hybrid `dense` + `lexical_v1` Vectors** — 384-dimensional cosine `intfloat/multilingual-e5-small` plus scoped sparse IDF (`lexical_v1`) on Qdrant `1.19+`, fused via RRF (`k = 60`).
- **Survives Compaction & Multi-Harness Parity** — Deterministic scoped anchors, 4-hook parity (`SessionStart`, `UserPromptSubmit`, `PreCompact`, `Stop` redacted `0600` scoped candidate queue), and 5-branch guided onboarding (`--guided` + CI flags). See [docs/onboarding.md](docs/onboarding.md).
- **Token-Efficient Retrieval** — ~1,000 tokens per query regardless of memory size (99.9% saving vs. full-context replay at 1M tokens; see [Proof](#proof)).

---

## Get Started

```shell
# Standalone CLI quick start (after Homebrew or cargo install above):
artesian init                             # default backend = Files (headwater markdown)
artesian init --backend qdrant            # embedded Qdrant Edge; no QDRANT_URL
artesian onboard --guided                 # default backend = Qdrant; 5-branch wizard
artesian mcp --help                       # built-in MCP server (alias for `artesian-mcp`)

artesian memory store "chose Rust+tokio" --tag decision --record-kind state
artesian memory find "which language"
artesian memory check-okf-upstream        # verify OKF v0.3 lockfile digest
artesian tokens                           # measure recall token savings
```

One server can expose an allowlist of collections through `[memory.collections.<name>]` and optional Qdrant auto-discovery through `[memory.collections_discovery]`. Set `access = "read-only"` or `"read-write"` per entry.

See [docs/plugins.md](docs/plugins.md) for Antigravity, Codex, and Claude Code setup and [docs/pi.md](docs/pi.md) for the Pi extension.

---

## Benchmark & Retrieval Status (`ART-22` / `ART-23`)

### Live Qdrant `v1.19.2` OR-Gate Verdicts (58,907 points)

- **`ART-22` — `ACTIVATE task_refs INDEX`:** In the `personal` collection (`52,203` points), unindexed secondary-ref scans exceeded the `150 ms` gate (`p95 = 160.81 ms` largest project / `317.45 ms` largest tenant / `750.83 ms` full collection / `850.35 ms` paginated client fallback), and conservative multi-ref detection hit **`16.50%`** (`1,890 / 11,456` linked, above the `10%` threshold). Full numbers: [docs/task-spine.md](docs/task-spine.md#art-22-benchmark-verdict-activate-task_refs-index) and [docs/qdrant-schema.md](docs/qdrant-schema.md#4-benchmark-verdicts).
- **`ART-23` — `DEFERRED` (embedding switch):** Remains pinned to `intfloat/multilingual-e5-small` (384d). Switching to `Nemotron-3-Embed-1B` or `Qwen3-Embedding-0.6B` is deferred pending separate routing aliases, shadow rebuild, and a golden RU/EN/code Qdrant QA fixture within the 32 GB Mac Studio RAM envelope (measured `6.15 / 7.17 GiB` swap used, `9,837 MiB` available; neither candidate model is cached locally).
- **`just retrieval` (`gauge-ci-eval`, `v0.8.3`):** 6 fixed cases (`@3`, tolerance `0.020`) — `files`: Recall@3 `1.000`, ROUGE-L F1 `1.000`, task-success `1.000`; `sqlite-vec`: Recall@3 `1.000`, ROUGE-L F1 `1.000`, task-success `1.000`; leak gate & baseline gate passed.

### Context efficiency

Artesian's per-query cost stays flat at ~1,000 tokens while full-context replay grows 81×.

| Memory / history | Full-context replay | Artesian | Saving | Retrieved |
| --- | ---: | ---: | ---: | ---: |
| ~13k tokens (180 docs) | 12,902 | 876 tokens | 93% | 100% |
| ~119k tokens (1,600 docs) | 118,566 | 974 tokens | 99.2% | 100% |
| ~478k tokens (6,400 docs) | 477,740 | 992 tokens | 99.8% | 100% |
| ~1M tokens (14,000 docs) | 1,046,431 | 1,046 tokens | **99.9%** | 100% |

```shell
just bench-check   # reproduce all tiers; fails if committed results differ
```

Full methodology and charts: [benchmarks/README.md](benchmarks/README.md).

### Retrieval quality

| Benchmark | Score | Method |
| --- | ---: | --- |
| LoCoMo | 0.475 | vector + BGE reranking (vector-only baseline: 0.37) |
| LongMemEval (oracle) | 0.70 | vector retrieval |

---

## Brand & Sibling Family

<p align="center">
  <img alt="Aquifer Labs sibling family: Artesian (Spillway Profile) and Arisoo (Han River S-estuary)" src="docs/brand/aquifer-labs-family.svg" width="100%">
</p>

See [docs/brand/DESIGN.md](docs/brand/DESIGN.md) for the **Spillway Profile (`v3.0.0`)** visual identity, Swiss architectural SVG/PNG provenance, WCAG 2.2 AA/AAA contrast matrix, and semantic tier/status tokens (`docs/brand/tokens.css`).

---

## Documentation

Full documentation site: <https://aquifer-labs.github.io/artesian/> (built with `mkdocs build --strict` from `docs/`).

| Topic | Guide |
| --- | --- |
| Memory Constitution (4 planes, 7 Laws, copy-paste rules) | [docs/memory-constitution.md](docs/memory-constitution.md) |
| 5-Tier Lifecycle, Decay Math & Dreaming | [docs/lifecycle-and-dreaming.md](docs/lifecycle-and-dreaming.md) |
| Qdrant Schema, Indexes & Migration | [docs/qdrant-schema.md](docs/qdrant-schema.md) |
| Task Spine (`task_ref`, `WorkItemKey`, Two-Layer Graph) | [docs/task-spine.md](docs/task-spine.md) |
| Guided Onboarding & Repo Map | [docs/onboarding.md](docs/onboarding.md) |
| Architecture | [docs/architecture.md](docs/architecture.md) |
| Memory internals | [docs/memory.md](docs/memory.md) |
| Native OKF v0.3 & lockfile | [docs/okf.md](docs/okf.md) |
| OCF (`v0.2.1`) | [docs/ocf.md](docs/ocf.md) |
| Governance & qualify trail | [docs/governance.md](docs/governance.md) |
| Backends + quantization | [docs/backends.md](docs/backends.md) |
| Plugins (Antigravity, Codex, Claude Code) | [docs/plugins.md](docs/plugins.md) |
| Pi extension | [docs/pi.md](docs/pi.md) |
| Self-repair after compaction | [docs/self-repair.md](docs/self-repair.md) |
| Brand & Design System (`Spillway Profile v3.0.0`) | [docs/brand/DESIGN.md](docs/brand/DESIGN.md) |
| Roadmap | [docs/roadmap.md](docs/roadmap.md) |
| Benchmarks | [benchmarks/README.md](benchmarks/README.md) |

## Contributing

All commits require a DCO `Signed-off-by:` line. All code and docs in English. Apache-2.0 SPDX headers on new files. See [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) and [docs/development.md](docs/development.md).

```shell
just ci
```

## Community & License

Issues and discussions: [GitHub Issues](https://github.com/aquifer-labs/artesian/issues). Licensed under **Apache-2.0** — see [LICENSE](LICENSE).
