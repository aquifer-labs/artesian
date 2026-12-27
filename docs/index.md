<!-- SPDX-License-Identifier: Apache-2.0 -->
---
title: Artesian — Memory Control Plane
description: An open, portable, governed memory control plane for AI agents. Spillway Profile v3.0.0 identity · OKF v0.3 & OCF v0.2.1.
hide:
  - navigation
  - toc
---

<div class="art-hero">
  <img src="brand/artesian-headgate-mark.svg" class="art-logo" alt="Artesian — Spillway Profile">
  <p class="art-tagline">
    An open, portable, governed memory control plane for AI agents.
  </p>
  <p class="art-sub">Spillway Profile · 7 Laws · OKF v0.3 &amp; OCF v0.2.1 · Release v0.8.5</p>
  <div class="art-actions">
    <a href="onboarding/" class="md-button md-button--primary">Get started</a>
    <a href="memory-constitution/" class="md-button">7 Laws</a>
    <a href="https://github.com/aquifer-labs/artesian" class="md-button">GitHub</a>
  </div>
</div>

## Install

=== "Homebrew"

    ```shell
    brew install aquifer-labs/tap/artesian
    ```

=== "From source"

    ```shell
    cargo install --git https://github.com/aquifer-labs/artesian artesian-cli
    artesian init                  # default backend = Files (headwater markdown)
    artesian init --backend qdrant # embedded Qdrant Edge (no server)
    artesian onboard --guided      # default backend = Qdrant; 5-branch wizard
    ```

=== "MCP drop-in"

    Artesian ships a built-in MCP server (`artesian-mcp` or `artesian mcp`) — do **not** write a
    custom wrapper around the CLI. Add to your MCP settings:

    ```jsonc
    {
      "artesian-memory": {
        "command": "artesian",
        "args": ["mcp", "--config", "artesian.toml", "--plugin-memory", "--plugin-toolset", "core"]
      }
    }
    ```

    Shipped `crates/artesian-mcp/src/lib.rs` registry: **`minimal` = 2**, **`core` = 8**
    *(recommended daily)*, **`memory` = 41** (**4 Core Eager** + **37 Secondary Lazy**),
    **`full` = 61**.

---

<div class="art-token-banner">
  <div class="art-token-stat">
    <span class="art-token-before">10,144</span>
    <span class="art-token-arrow">→</span>
    <span class="art-token-after">1,260</span>
    <span class="art-token-unit">tokens</span>
  </div>
  <div class="art-token-desc">
    <strong>Token savings — measured on every recall.</strong>
    Artesian records baseline vs returned tokens on every <code>loop.recall</code> and
    <code>memory.context</code> call. Run <code>artesian tokens</code> to see your own numbers,
    or query <code>memory.savings</code> from MCP.
    <a href="token-savings/">Full details →</a>
  </div>
</div>

---

## Core architecture pillars

<div class="grid cards" markdown>

-   :material-scale-balance:{ .lg .middle } **4 Orthogonal Planes & 7 Laws**

    ---

    Raw evidence (`evidence_chunk`), compiled OKF v0.3 knowledge (`okf_concept`), experiential
    memory (`memory`), and inline per-collection control state (`control` / `__artesian_compat` —
    no shared `_artesian_control`).

    [:octicons-arrow-right-24: Memory Constitution](memory-constitution.md)

-   :material-layers-triple:{ .lg .middle } **T0–T4 Lifecycle & Proposal-First Dreaming**

    ---

    Bounded soft decay (`[0.3×..1.5×]`, `1.0×` exempt T3 & cold start), hard `expires_at`,
    `track_access = false` maintenance scans, and human-gated T3 promotion.

    [:octicons-arrow-right-24: Lifecycle & Dreaming](lifecycle-and-dreaming.md)

-   :material-transit-connection-variant:{ .lg .middle } **Two-Layer Task Spine (`task_ref`)**

    ---

    9 built-in tracker providers, qualified `WorkItemKey`, final-parsed-URL validation, `part_of`
    vs external `evidenced_by`, and single-host POSIX `headrace`. `ART-22`: **`ACTIVATE task_refs INDEX`**.

    [:octicons-arrow-right-24: Task Spine](task-spine.md)

-   :material-database-check:{ .lg .middle } **Fingerprint-Safe Qdrant Schema**

    ---

    `metadata["artesian.v2.ext"]` + 27 unconditional payload indexes (explicit `datetime` clocks)
    with inline control filtering and restore-rehearsed migrations.

    [:octicons-arrow-right-24: Qdrant Schema](qdrant-schema.md)

</div>

---

## Ecosystem & upstream pins

| Component | Target Version | Role |
| --- | --- | --- |
| `artesian` | **`v0.8.5`** | Context governor & memory engine (`14` crates) |
| `arisoo` | **`v0.5.4`** | Lakehouse & read-only Memory Observatory |
| `ocf` | **`v0.2.1`** | Open Committed-state Format specification |
| `piaduct` | **`v0.0.7`** | Pi integration bridge |
| `artesian-langchain` | **`v0.2.0`** | LangChain / LangGraph adapter |

Upstream pins (`crates/aquifer/okf-upstream.lock.toml`): `open-knowledge-format v0.3` @
`527e81aff55992be21507e97004286789126f88c`
(`spec_sha256 = a1fcc51be23fce5c1e4e198f0a71af6046a5286503959caa4009311f74fac3f1`) and
`GoogleCloudPlatform/knowledge-compiler v1.4.6` @ `a7b246202aee57cfbda1174646aff7ea5ee2b3ca`.

---

## Benchmarks

| Memory / history | Full-context replay | Artesian | Saving | Retrieved |
| --- | ---: | ---: | ---: | ---: |
| ~13k tokens (180 docs) | 12,902 | 876 tokens | 93% | 100% |
| ~119k tokens (1,600 docs) | 118,566 | 974 tokens | 99.2% | 100% |
| ~478k tokens (6,400 docs) | 477,740 | 992 tokens | 99.8% | 100% |
| ~1M tokens (14,000 docs) | 1,046,431 | 1,046 tokens | **99.9%** | 100% |

Reproduce: `just bench-check` — fails if committed results differ.

Live Qdrant `v1.19.2` (`58,907` points): **`ART-22` = `ACTIVATE task_refs INDEX`**
(`personal` unindexed `p95 = 160.81 ms` project / `317.45 ms` tenant / `750.83 ms` full /
`850.35 ms` paginated; heuristic multi-ref `16.50%`); **`ART-23` = `DEFERRED`** (swap `6.15 / 7.17 GiB`,
`9,837 MiB` available, candidate models not cached).

[:octicons-arrow-right-24: Brand & Design System (Spillway Profile v3.0.0)](brand/DESIGN.md) ·
[:octicons-arrow-right-24: Full benchmark methodology](positioning.md#how-it-compares)

---

*Apache-2.0 · [Aquifer Labs](https://github.com/aquifer-labs) · [OCF spec](https://github.com/aquifer-labs/ocf)*
