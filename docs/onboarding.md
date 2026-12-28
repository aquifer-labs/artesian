<!-- SPDX-License-Identifier: Apache-2.0 -->

# Onboarding, Repo Map & Guided Setup

Two ways to bring Artesian up: **run the 5-branch guided wizard** (`artesian onboard --guided`) or
use **non-interactive CI flags**. Both are idempotent, non-destructive, and preserve existing
memory and unrelated configuration.

---

## 0. Deployment Selector

Choose the topology before creating `artesian.toml` or registering an MCP client:

| Topology | When to Use | Binary & Transport | Storage & Security |
| --- | --- | --- | --- |
| **Local desktop** *(macOS / Linux / Windows)* | Single workstation, zero server to run | Native `artesian` / `artesian.exe` (`x86_64-pc-windows-msvc.zip` on Windows) over local stdio | Embedded Qdrant Edge (one process per shard) or `Files` markdown |
| **Remote Qdrant Server** | Shared team/LAN memory from multiple clients | Local `artesian mcp` or plugin connecting over gRPC `:6334` / REST `:6333` | Remote Qdrant Server authenticated via `qdrant_api_key_file` (`0600`) |
| **Restricted SSH stdio** | Single Linux host keeping Qdrant on `127.0.0.1` | Client launches `ssh <SERVER_HOST> artesian mcp --config /path/to/artesian.toml` over stdio | Qdrant never exposed on the network; SSH (e.g. via `100.x.y.z`) carries stdio |

On Windows, extract the full `artesian-0.8.8-x86_64-pc-windows-msvc.zip` archive keeping
`artesian.exe` and the bundled `onnxruntime*.dll` files together in the same directory (or let the
plugin Python launcher fetch and SHA-256-verify it into `%LOCALAPPDATA%\artesian\plugin`). Config
defaults to `%APPDATA%\artesian\artesian.toml` or `%USERPROFILE%\.config\artesian\artesian.toml`.

---

## 1. Repository Map (14 Workspace Crates)

> **Built-in MCP server:** Artesian ships its MCP server directly inside `crates/artesian-mcp` and
> the unified `artesian` binary (`artesian-mcp` symlink or **`artesian mcp`** subcommand). Do
> **not** write a custom MCP wrapper around the CLI. **Do NOT build a proxy MCP gateway or duplicate
> SQLite catalog on top of `artesian-mcp` for multi-project access control — per-project scoping
> (`project`), `[memory.collections.<name>]`, and `access = "read-only" | "read-write"` are built
> directly into `artesian.toml`.** If the user did not specify defaults, ask at
> most 3 short multiple-choice questions (storage, harness + `core`/`memory` toolset, rules +
> tracker) before running `--dry-run`.

| Crate | Role |
| --- | --- |
| `crates/artesian` | Crates.io name-reservation placeholder (`0.0.0`); not a runtime facade |
| `crates/artesian-core` | Config (`ArtesianConfig`, `ProjectConfig`, `TrackerConfig`), isolation policies, roles, modes, event envelope |
| `crates/aquifer` | Memory engine: `MemoryBackend`, `VectorMemoryBackend`, `okf/`, `okf_exchange/`, `okf-upstream.lock.toml`, `v2_ext`, `task_ref`, `graph`, `graphrag`, `decay`, `dream`, `consolidation`, `eviction`, `upkeep`, `qdrant.rs` + `qdrant/{control,hybrid}.rs`, `qdrant_edge`, `sqlite_vec`, `pgvector` |
| `crates/headgate` | ACC control plane: `QualifyGate`, `CommittedContextState`, `CouncilJudge`, `HeadroomCompressor`, token savings & `telemetry_v2` (`savings.rs`) |
| `crates/headrace` | Local/external task DAG & single-host POSIX `tasks/{todo,doing,done,blocked}/` store (`files.rs` with `.lock` + `.reservations/` + `link(2)`) |
| `crates/basin` | Orchestration: `master` / `worker` / `judge`, blackboard, routing |
| `crates/flume` | Multi-agent teams over shared scoped memory |
| `crates/gauge` | Recall and agentic (`memory-guides-action`) eval harness |
| `crates/sandbox` | Optional Docker isolation |
| `crates/artesian-mcp` | Built-in MCP server (`Minimal = 2`, `Core = 8`, `Memory = 41`, `Full = 61`) |
| `crates/artesian-cli` | `artesian` CLI (`init`, `onboard`, `mcp`, `memory`, `hooks`, `tokens`, `doctor`, `update`; `onboard_wizard.rs`, `onboard_splice.rs`, `migrate_v2.rs`, `qdrant_ops.rs`) |
| `crates/artesian-bench` | Benchmark runners |
| `crates/artesian-process-agent` | Subprocess agent bridge |
| `crates/artesian-test-support` | Shared test fixtures |

Sibling ecosystem repositories: **`arisoo v0.5.4`** (lakehouse & read-only Memory Observatory),
**`ocf v0.2.1`** (Open Committed-state Format), **`piaduct v0.0.7`**, **`artesian-langchain v0.2.0`**.

---

## 2. True CLI Defaults

| Command | Default Backend | Purpose |
| --- | --- | --- |
| `artesian init` | **`Files`** *(headwater markdown)* | Zero-infrastructure bootstrap (`--backend qdrant` selects embedded Qdrant Edge unless `QDRANT_URL` is set) |
| `artesian onboard` | **`Qdrant`** *(embedded Edge unless `QDRANT_URL` is set)* | 5-branch project/harness onboarding & backfill |

```shell
# Zero-infra Files default:
artesian init
artesian memory store "Artesian keeps durable context" --tag bootstrap --record-kind state
artesian memory find durable

# Explicit Qdrant Edge (no QDRANT_URL) or Qdrant Server:
artesian init --backend qdrant
artesian init --backend qdrant --project my-project --qdrant-url http://HOST:6334
```

---

## 3. 5-Branch Guided Onboarding (`--guided` & CI Flags)

`crates/artesian-cli/src/onboard_wizard.rs` drives one deterministic flow across CLI and the
bundled `/artesian-setup` plugin skill. Positional syntax
`artesian onboard <PROJECT_OR_DIRECTORY> [DIRECTORY]` remains preserved.

### Interactive Wizard

```shell
artesian onboard --guided
```

### Non-Interactive CI Flags

| Flag | Values | Purpose |
| --- | --- | --- |
| `--mode` | `new` \| `brownfield` \| `existing` \| `migrate` \| `ci` | **5 branches:** greenfield setup, brownfield surgical splice, attach existing collection, migration plan, non-interactive CI |
| `--storage` | `local` \| `edge` \| `docker` \| `server` | Storage profile (`local` maps to `Files`; others use `Qdrant`) |
| `--harness` | comma-separated `claude,codex,antigravity,pi,all,none` | Harnesses to configure with atomic version-parity sync |
| `--splice` | comma-separated `AGENTS.md,CLAUDE.md,SOUL.md,DESIGN.md,MEMORY.md`, `all`, or `none` | Target Markdown files for idempotent brownfield splice |
| `--tracker` | `none` \| `local` *(alias `markdown`)* \| `jira` \| `asana` \| `notion` \| `linear` \| `trello` \| `github` \| `obsidian` | Writes `[projects.<name>.tracker]` with zero embedded secrets |
| `--autonomy` | `advisory` \| `assisted` \| `autonomous` | Profile-specific instruction block |
| `--dry-run` | boolean flag | Preview planned actions and unified splice diffs without writing any files |

Example CI invocation (preview first, zero writes):

```shell
artesian onboard ./my-repo \
  --mode brownfield \
  --storage edge \
  --harness claude,codex,antigravity,pi \
  --splice AGENTS.md,CLAUDE.md,MEMORY.md \
  --tracker github \
  --autonomy assisted \
  --dry-run
```

---

## 4. Profile-Specific Brownfield Splice & `MEMORY.md` Pointer Rule

Brownfield onboarding splices a **profile-specific** Artesian block between HTML markers
(`crates/artesian-cli/src/onboard_splice.rs`):

```markdown
<!-- artesian:memory:begin v1 profile=assisted -->
...profile-specific Artesian instructions...
<!-- artesian:memory:end -->
```

- **Deterministic placement:** replaces an existing marker span if present; otherwise inserts
  immediately after YAML frontmatter; otherwise inserts at byte 0.
- **Fail-closed safety:** duplicate, unmatched, nested, or malformed markers abort with a non-zero
  exit and zero writes. Every applied edit creates a `.bak` backup and prints a unified diff.
- **Autonomy profiles:**
  - `advisory`: recall-only (**zero** `memory.store`, `memory.revise`, or Stop-capture directives)
  - `assisted` *(default)*: recall + explicit hot-path `store`/`revise` + proposal-first dreaming
  - `autonomous`: adds scoped `0600` Stop candidate queue + scheduled proposal-first dreaming
    (still requires human approval for `T3`)
- **`MEMORY.md` pointer rule:** `MEMORY.md` is strictly a **thin compiled view / pointer** back
  to Artesian — never a competing primary store. Do not duplicate durable facts in parallel Markdown
  logs.

---

## 5. Shipped MCP Tool Registry (`minimal` / `core` / `memory` / `full`)

Derived directly from `crates/artesian-mcp/src/lib.rs` (`CORE_TOOLSET_TOOLS`, `CORE_EAGER_TOOLS`,
and `ORCHESTRATION_TOOLS`):

| Toolset (`plugin_toolset`) | Total | Exposure Split |
| --- | ---: | --- |
| `minimal` | **2** | `memory.find`, `memory.store` |
| `core` *(recommended daily)* | **8** | `memory.context`, `memory.find`, `memory.store`, `memory.revise`, `memory.link`, `memory.history`, `memory.retract`, `memory.mark_used` |
| `memory` *(plugin default)* | **41** | **4 Core Eager** (`memory.context`, `memory.store`, `memory.revise`, `memory.find`) + **37 Secondary Lazy** (`tools.find` discovers them) |
| `full` | **61** | All `41` memory/OKF tools + `20` orchestration & team tools |

Keeping only 4 core tools eager avoids ~6,000 tokens of per-session schema overhead while still
making every specialized tool (`okf.*`, `memory.neighbors`, `memory.timeline_chain`,
`memory.annotate`, `memory.feedback`, `memory.dream`, `memory.session.*`) discoverable via
`tools.find`.

---

## 6. Multi-Collection Allowlist & Qdrant Discovery

Expose multiple collections from one MCP registration via explicit entries after `[memory]`:

```toml
[memory.collections.team]
project = "shared"
root = "/path/to/team-memory"
access = "read-write"

[memory.collections.reference]
access = "read-only"
```

Opt into dynamic Qdrant collection discovery (fail-closed `read-only` default for newly discovered
collections):

```toml
[memory.collections_discovery]
enabled = true
default_access = "read-only"
exclude = ["tmp-*", "scratch"]
refresh_interval_secs = 60
```

Explicit `[memory]` and `[memory.collections.<name>]` entries always take precedence over
auto-discovery.

### Qdrant URL Derivation & Fallback

On default ports, one URL is enough: `:6333` (REST) derives gRPC `:6334`, and `:6334` derives REST
`:6333`. Use `--qdrant-rest-url` only for custom ports. For flapping mDNS hosts, set optional
`qdrant_fallback_url` (and `qdrant_fallback_rest_url`) to the server's stable LAN IP.

---

## 7. Daily Workflow, Offline Mirroring & Health

```shell
# Backfill existing notes (idempotent; respects 7 Laws)
artesian backfill ./memory-export --project my-project

# Check OKF v0.3 lockfile drift
artesian memory check-okf-upstream

# Inspect token savings and trigger telemetry
artesian tokens

# Verify binary, config, collection compatibility, payload schema, and MCP registrations
artesian doctor --mcp

# Upgrade binary & sync installed plugins cleanly
artesian update --report-only
artesian update --restart-stale
```

For offline laptop travel, mirror a shared Qdrant collection with `artesian replicate`:

```shell
artesian replicate --from-url http://HOST:6333 --to-url http://localhost:6333 --collection my-project
artesian replicate --from-url http://localhost:6333 --to-url http://HOST:6333 --collection my-project
```

For shared network MCP access (feature `http`, bind to a trusted interface only):

```shell
artesian-mcp --transport http --bind 0.0.0.0:8080 --backend qdrant --collection my-project
```

---

## 8. Hard Guardrails for Agents

- Never delete or overwrite existing memory or unrelated config.
- Keep secrets (API keys) out of git; use `qdrant_api_key_file` or env vars.
- Never create a shared `_artesian_control` collection; control points stay inline per collection.
- Never switch an existing collection's embedding model in place (`ART-23` is **DEFERRED**).
- Never push or perform outward-facing actions without explicit operator approval.

For installation commands (Homebrew / source build), see the
[README on GitHub](https://github.com/aquifer-labs/artesian#get-started).
