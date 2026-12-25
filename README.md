<!-- SPDX-License-Identifier: Apache-2.0 -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/artesian-hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/brand/artesian-hero-light.svg">
    <img alt="Artesian v0.7.0 — context governor & boundary-isolated memory engine for agent loops" src="docs/brand/artesian-hero-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/artesian-badges-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/brand/artesian-badges.svg">
    <img alt="v0.7.0, Rust 2024, OKF 0.3, Qdrant Edge, ResolvedScope, MCP + Plugins, Apache-2.0" src="docs/brand/artesian-badges.svg">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/aquifer-labs/artesian/actions/workflows/ci.yml">CI</a> ·
  <a href="https://aquifer-labs.github.io/artesian/">Documentation</a> ·
  <a href="docs/okf.md">OKF 0.3 &amp; Namespaces</a> ·
  <a href="benchmarks/README.md">Benchmarks</a> ·
  <a href="LICENSE">Apache-2.0</a>
</p>

**The Context Governor for agent loops.**

Artesian governs what one agent loop holds in force: what enters the context (a qualify-gate), what it costs (a token budget), what survives compaction and disconnects (scoped anchors + committed state), and **why** — every admit/reject decision in an append-only audit log. Memory stays small, boundary-isolated, and survivable — the agent **acts on what it knows** instead of re-reading everything it has ever stored.

---

## Architecture

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/artesian-architecture-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/brand/artesian-architecture.svg">
    <img alt="Artesian v0.7.0 ACC context governor and boundary-isolated memory architecture" src="docs/brand/artesian-architecture.svg" width="100%">
  </picture>
</p>

---

## What's New in v0.7.0

- **3-Collection `/work/` Boundary Isolation (`ResolvedScope`):** Separates `homelab`, `personal`, and `bots` collections with canonical hierarchical namespaces such as `personal/<owner>/work/<org>/<project>`. Reads union only the project and its employer's `general` namespace; bare `work` requires an explicit organization. Qdrant stores the boundary in the indexed `tenant_partition` payload.
- **Scoped Anchors & Boundary Env:** `artesian memory anchor set|get|recover` accepts `--project`, `--session`, `--branch`, and `--agent-id`. Pi uses the exact same dimensions when `ARTESIAN_STATE_DB` is set, with `ARTESIAN_BOUNDARY_ID` isolating each protected deployment.
- **OKF 0.3 & Reviewed Compilation (`compile-okf`):** Allowlisted, lint-checked compilation of reviewed Markdown concepts under `wiki/` into temporary OKF 0.3 bundles with `--dry-run` preview before writes and SHA-256 `evidence_ref` line-range digests.
- **Hybrid `dense` + `lexical_v1` Vectors:** New 384-dimensional cosine collections use named `dense` and `lexical_v1` vectors with a filtered IDF corpus on Qdrant 1.19+. Unnamed collections remain compatible via dense + payload keyword search.
- **Compaction Livelock Governor:** Persisted governor inside the Pi package (`plugins/artesian/pi/index.ts`) isolates employers and branches and emits terminal `compaction_livelock` or `working_set_infeasible` codes instead of looping indefinitely.
- **Lineage Invalidation:** `derived_from` relations link downstream records to source storage IDs; corrections flag descendants for revalidation and hide stale entries from recall.

---

## What It Does

- **Bounded committed context (ACC)** — a qualify-gate (drift / novelty / relevance) decides what enters; the controller evicts under saturation and compresses to fit without silently dropping critical state.
- **Survives compaction** — deterministic scoped anchor + targeted recall resumes cleanly after any context reset, auto-compaction, or disconnect.
- **Token-efficient retrieval** — ~1,000 tokens per query regardless of memory size (99.9% saving vs. full-context replay at 1M tokens; see [Proof](#proof)).
- **Private, zero-cost writes** — no per-write LLM call; local by default; LLM judge, consolidation, and compression are opt-in.
- **Composable** — ACC over Qdrant Edge, Qdrant, pgvector, sqlite-vec, plain files, or mem0; bring your own judge, compressor, and MCP agent.

---

## Get Started

```shell
# Install — pre-built binary, no Rust toolchain (macOS + Linux):
brew install aquifer-labs/tap/artesian
# (or build from source: cargo install --git https://github.com/aquifer-labs/artesian artesian-cli)

artesian init --backend qdrant            # embedded Qdrant Edge; no QDRANT_URL
artesian memory store "chose Rust+tokio" --tag decision
artesian memory find "which language"
artesian tokens                           # how many tokens recall has saved so far
```

Compile reviewed Knowledge Compiler concepts into OKF 0.3:

```shell
artesian memory compile-okf ./vault --compiler ./knowledge-compiler \
  --concept wiki/runbooks/release-check.md --project release-team \
  --config ./qdrant.toml --dry-run
```

MCP drop-in (Claude Code, Codex, opencode — any MCP client):

```jsonc
// claude_desktop_config.json or mcp settings
{ "artesian-memory": { "command": "artesian-mcp", "args": ["--config", "artesian.toml"] } }
```

`artesian init` writes the config. `artesian perf` prints live proof that memory is working.

Install Artesian as a [plugin for Antigravity, Codex, or Claude Code](docs/plugins.md) or a [Pi package](docs/pi.md). The verified local runtime exposes 25 local memory tools by default. Add `plugin_toolset = "minimal"` to `artesian.toml` for 2 tools, or choose `memory` (25) or `full` (45). See [plugin toolset settings](docs/plugins.md#choose-the-plugin-toolset). One server can expose an allowlist of collections through `[memory.collections.<name>]` and optional Qdrant auto-discovery through `[memory.collections_discovery]`. Use `memory.collections` to discover them and set `access` to `"read-only"` or `"read-write"` per entry.

---

## Proof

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

Full methodology, charts, and large-source retrieval: [benchmarks/README.md](benchmarks/README.md).

### Retrieval quality

| Benchmark | Score | Method |
| --- | ---: | --- |
| LoCoMo | 0.475 | vector + BGE reranking (vector-only baseline: 0.37) |
| LongMemEval (oracle) | 0.70 | vector retrieval |

### Agentic "use" (memory-guides-action)

The `gauge` agentic eval harness ships in this repo: multi-session tasks where success means the correct next action given accumulated memory, not just recall of a fact (MemoryArena framing, arXiv:2602.16313). Run `just bench-agentic` to measure on your own setup.

Methodology: [benchmarks/comparison/README.md](benchmarks/comparison/README.md).

---

## Composability

Artesian is modular — take only the pieces you need and bring your own for the rest. See [docs/composability.md](docs/composability.md).

| Store / layer | Role | How to use |
| --- | --- | --- |
| **Qdrant Edge** | Default embedded vector engine — no server | `backend = "qdrant"` with no Qdrant URL |
| **sqlite-vec** | Legacy local vector store (optional `sqlite-vec` build feature) | `backend = "sqlite-vec"` |
| **Qdrant** | Shared vector store — multi-agent / multi-operator | `backend = "qdrant"` + `QDRANT_URL` |
| **pgvector** | PostgreSQL-native vectors | `features = ["pgvector"]` |
| **Plain files** | Human-readable headwater files (aligned with OKF 0.3 where useful) — no DB needed | `backend = "files"` |
| **mem0** | Existing mem0 store | Implement `headgate::RecallStore` |
| **headroom** | Data-plane compression — shrinks artifact bytes | `headroom` feature + `HeadroomCompressor` |
| **Ollama / LM Studio / mlx** | Local LLM for judge or compressor | `provider: "ollama"` / `"lm-studio"` / `"mlx"` |
| **Any OpenAI-compatible endpoint** | Cloud or self-hosted LLM | `provider: "openai-compatible"` + `base_url` |
| **Any agent CLI** | Codex / Claude Code / Gemini / opencode | `provider: "command"` — shelled out via stdin/stdout |

## Compared To

Qualitative only — architectures differ enough that cross-system benchmark numbers mislead.

| Dimension | Artesian | mem0 | LangMem | plain markdown |
| --- | --- | --- | --- | --- |
| **What it is** | ACC control plane + memory | Managed memory API | LangGraph memory layer | Files + prompting |
| **Self-hosted, zero infra** | Yes (`Qdrant Edge` or files) | Cloud-first | Requires LangGraph runtime | Yes |
| **No per-write LLM call** | Yes | No | No | Yes |
| **ACC qualify-gate** | Yes (drift / novelty / relevance) | No | No | No |
| **Compaction survival** | Yes (scoped anchor + governor) | No | No | No |
| **Multi-writer, isolated** | Yes (optimistic CAS + `tenant_partition`) | Partial | Partial | No |
| **Agentic eval harness** | Yes (`gauge` ships in repo) | No | No | No |

---

## Documentation

Full documentation site: <https://aquifer-labs.github.io/artesian/> (rendered from `docs/`).

| Topic | Guide |
| --- | --- |
| Architecture | [docs/architecture.md](docs/architecture.md) |
| Memory internals | [docs/memory.md](docs/memory.md) |
| Native OKF 0.3, `compile-okf`, and namespaces | [docs/okf.md](docs/okf.md) |
| Backends + quantization | [docs/backends.md](docs/backends.md) |
| Self-repair after compaction | [docs/self-repair.md](docs/self-repair.md) |
| Concurrency + multi-writer | [docs/concurrency.md](docs/concurrency.md) |
| Composability | [docs/composability.md](docs/composability.md) |
| Why Rust | [docs/why-rust.md](docs/why-rust.md) |
| Positioning / prior art | [docs/positioning.md](docs/positioning.md) |
| Onboarding | [docs/onboarding.md](docs/onboarding.md) |
| MCP troubleshooting | [docs/mcp-troubleshooting.md](docs/mcp-troubleshooting.md) |
| Benchmarks | [benchmarks/README.md](benchmarks/README.md) |

## Contributing

All commits require a DCO `Signed-off-by:` line. All code in English. Apache-2.0 SPDX headers on new files. See [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) and [docs/development.md](docs/development.md).

```shell
just ci
```

## Community & License

Issues and discussions: [GitHub Issues](https://github.com/aquifer-labs/artesian/issues). Licensed under **Apache-2.0** — see [LICENSE](LICENSE).

---

## Acknowledgments

Artesian builds on public research ideas and APIs, not third-party source code.

- **Andrej Karpathy — the "LLM wiki" pattern** — the LLM-maintained markdown knowledge base (`index.md` + `log.md` + entity pages; ingest/query/lint) informing Artesian's Files/headwater backend and consolidation roadmap.
- **TencentDB Agent Memory** — L0–L3 tiering, hybrid BM25+vector RRF, `node_id` drill-down, sqlite-vec local-first; informs `SqliteVecBackend`.
- **Qdrant** — vector store; `QdrantBackend` via `QdrantVectorStore`.
- **Google Open Knowledge Format (OKF)** — Google Cloud [`knowledge-catalog`](https://github.com/GoogleCloudPlatform/knowledge-catalog) (Apache-2.0) — adjacent organizational-knowledge markdown+YAML format.
- **ACC model** — Bousetouane, *AI Agents Need Memory Control Over More Context*, arXiv:2601.11653 — the model `headgate` implements.
- **MemoryArena** — arXiv:2602.16313 — the "recall ≠ use" framing and agentic eval methodology.
- **OpenAI / Anthropic** — Codex Memories, Claude Code Agent Memory, and agent loop documentation.
- **ApX Machine Learning — Agentic LLM Systems & Memory Architectures** — educational reference; underlying techniques grounded in primary sources cited in `docs/`.
- **h5i** — AI-aware Git sidecar; its typed agent-handoff messaging informs Artesian's orchestration handoff protocol.

Prior art also includes Cursor scaling-agents, OpenAI Symphony, and self-correcting long-running agent patterns. All acknowledgments reference public ideas/APIs; no third-party content is reproduced.
