<!-- SPDX-License-Identifier: Apache-2.0 -->

# CLAUDE.md

Artesian is an English-only open-source Rust workspace (`Apache-2.0`). Keep all in-repository artifacts universal, anonymized, and free of local operator details or secrets.

## Built-in MCP Server (Do NOT Write a Custom Wrapper)

Artesian ships a built-in MCP server inside the unified `artesian` binary — invoked as **`artesian-mcp`** (Homebrew/release symlink) or **`artesian mcp`** (always available, including `cargo install`). Native plugins are included for Antigravity, Codex, Claude Code, and Pi.

**Never write a custom Python, Node, or shell MCP wrapper around the `artesian` CLI.** **Do NOT build a proxy MCP gateway or duplicate SQLite catalog on top of `artesian-mcp` for multi-project access control — per-project scoping (`project`), `[memory.collections.<name>]`, and `access = "read-only" | "read-write"` are built directly into `artesian.toml`.**

Shipped toolsets (`crates/artesian-mcp/src/lib.rs`):

- **`minimal`** (**2** tools): `memory.find`, `memory.store`
- **`core`** (**8** tools, recommended daily profile): `memory.context`, `memory.find`, `memory.store`, `memory.revise`, `memory.link`, `memory.history`, `memory.retract`, `memory.mark_used`
- **`memory`** (**41** tools, plugin default): **4 Core Eager** (`memory.context`, `memory.store`, `memory.revise`, `memory.find`) + **37 Secondary Lazy** (discovered via `tools.find`)
- **`full`** (**61** tools): `41` memory/OKF tools + `20` orchestration & team tools

## Onboarding Contract (Humans & Agents)

See [docs/onboarding.md](docs/onboarding.md), [docs/plugins.md](docs/plugins.md), and the bundled `/artesian-setup` skill (`plugins/artesian/skills/artesian-setup/SKILL.md`).

If the user did not specify setup choices, ask **at most 3 short multiple-choice questions**:
1. **Storage:** embedded Qdrant Edge (recommended, zero server) | local Markdown files | Docker/remote Qdrant URL
2. **Harness & toolset:** host(s) (`antigravity`, `claude`, `codex`, `pi`, generic MCP) + `core` (8 tools, recommended) vs `memory` (41 tools)
3. **Rules & tracker:** native plugin rules vs brownfield `--dry-run` splice (`AGENTS.md`/`CLAUDE.md`/`MEMORY.md`) + optional tracker (`none|local|github|jira|asana|notion|linear|trello|obsidian`)

Always preview changes with `artesian onboard --dry-run` before writing files, and verify with `artesian doctor --mcp`.

## Memory & Context — via Artesian (project: artesian)

Follow the 7 Laws in [docs/memory-constitution.md](docs/memory-constitution.md). Keep `MEMORY.md` as a thin compiled view/pointer, never a competing primary store.

- **Before non-trivial work:** `memory.context` / `memory.find` (or `artesian memory context "<task>" --project artesian`) with explicit `project: "artesian"`. Pass `used_ids: ["node:..."]` when recalled memories helped.
- **After a durable learning:** `memory.store` (or `artesian memory store "<fact>" --project artesian`), using `--project shared` only for cross-cutting facts. Use `memory.revise` to update changed facts (ADD-only history).
- **Curated 8 predicates:** `supersedes`, `contradicts`, `corroborates`, `extends`, `complements`, `derived_from`, `evidenced_by`, `part_of`.
- **Discover projects:** `artesian projects` / `memory.projects`.
- **Check OKF v0.3 pin:** `artesian memory check-okf-upstream`.

## Validation & Commits

Run `just ci` (or targeted `cargo fmt --all --check`, `cargo clippy`, `cargo test`, `just plugins`). Sign commits with DCO `Signed-off-by: Your Name <you@example.com>`. Do not push unless explicitly asked.
