---
name: artesian-setup
description: Configure, validate, and troubleshoot Artesian memory via the 5-branch onboarding flow, MCP plugin wiring, and hooks.
---
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Artesian Setup

Use this skill when onboarding a repository, updating Artesian configuration, or verifying MCP/hook wiring.

## Step 0 — Use the Built-in MCP Server (Hard Rule)

Artesian **already ships a built-in MCP server** inside the unified `artesian` binary (`artesian-mcp`
via Homebrew/release tarball, or **`artesian mcp`** from any build including `cargo install`) plus
official native plugins for Antigravity, Codex, Claude Code, and Pi.

- **NEVER** write a custom Python, Node, or shell MCP wrapper around the `artesian` CLI.
- **Do NOT** build a proxy MCP gateway or duplicate SQLite catalog on top of `artesian-mcp` for
  multi-project access control — per-project scoping (`project`), `[memory.collections.<name>]`,
  and `access = "read-only" | "read-write"` are built directly into `artesian.toml`.
- If a custom hand-rolled MCP wrapper around `artesian` is already registered, report its path and
  config entry clearly, migrate to the native plugin or built-in `artesian-mcp` / `artesian mcp`,
  and ask explicit confirmation before disabling or removing the custom wrapper. Never delete
  existing memories.

## 3-Question Fast-Start Interview

When the user did not specify defaults, ask **at most 3 short multiple-choice questions** (skip
anything already given; bold the recommended choice):

1. **Storage:** **`edge`** embedded Qdrant *(recommended, zero server)* | `local` markdown files | `docker`/`server` Qdrant URL
2. **Harness & MCP toolset:** host(s) (`antigravity`, `claude`, `codex`, `pi`, generic MCP) + **`core`** *(8 tools, recommended)* vs `memory` *(41 tools)*
3. **Rules & tracker:** native plugin rules vs brownfield `--dry-run` splice (`AGENTS.md`/`CLAUDE.md`/`MEMORY.md`) + tracker (`none|local|github|jira|asana|notion|linear|trello|obsidian`)

## Mandatory Preview-First Workflow

Always preview onboarding changes with `--dry-run` **before** applying any file or config writes:

```sh
artesian onboard <PROJECT_OR_DIRECTORY> \
  --mode <new|brownfield|existing|migrate|ci> \
  --storage <local|edge|docker|server> \
  --harness <claude,codex,antigravity,pi|all|none> \
  --tracker <none|local|markdown|jira|asana|notion|linear|trello|github|obsidian> \
  --autonomy <advisory|assisted|autonomous> \
  --splice <AGENTS.md,CLAUDE.md,SOUL.md,DESIGN.md,MEMORY.md|all|none> \
  --dry-run
```

Show the user the planned `[projects.<name>.tracker]` TOML and unified markdown splice diffs from `--dry-run`. Apply by re-running without `--dry-run` only after confirming the preview.

## 5-Branch Conversational Onboarding Flow

Collect one choice per branch (skip any branch already supplied by flags):

1. **Storage** (`--storage`):
   - `local` — file-backed local store (zero external services)
   - `edge` — embedded Qdrant Edge vector store (default)
   - `docker` — containerized Qdrant server
   - `server` — remote Qdrant server via configured endpoint (read API key from env/file only, never inline in TOML)
2. **Harness** (`--harness`):
   - `claude` (Claude Code), `codex`, `antigravity`, `pi`, `all`, or `none`
   - Hook installation merges non-destructively with existing harness hooks.
3. **Repo Mode** (`--mode`):
   - `new` — Greenfield repo setup (`artesian.toml`, hooks, optional instruction splice)
   - `brownfield` — Existing repo with surgical marker splicing (`.bak` backup on first write, YAML frontmatter preserved, fails closed on malformed markers)
   - Additional CLI branches: `existing` (attach to an existing collection), `migrate` (read-only inventory before migrating legacy notes), and `ci` (non-interactive deterministic setup)
4. **Tracker** (`--tracker`, mapped to top-level `[projects.<name>.tracker]`):
   - `jira` -> `provider = "jira"`
   - `asana` -> `provider = "asana"`
   - `notion` -> `provider = "notion"`
   - `linear` -> `provider = "linear"`
   - `trello` -> `provider = "trello"`
   - `github` -> `provider = "gh"` (with `url_template` and `pr_url_template` for `gh-pr`)
   - `obsidian` -> `provider = "obs"` (with validated `obsidian_base_url = "obsidian://open?vault=<vault>&file="`)
   - `markdown` / `local` -> `provider = "local"`, `fallback = "headrace_markdown"`
   - `none` -> `provider = "local"`, `fallback = "headrace_markdown"`, `auto_parse = false`
5. **Autonomy** (`--autonomy`, controls spliced instruction blocks):
   - `advisory` — recall-only (zero write or Stop directives)
   - `assisted` — recall plus suggest storing durable facts and ask before revising
   - `autonomous` — proactive store/revise/Stop memory discipline

## Verification & Sync

1. Verify MCP registrations, plugin bundle integrity (`rules/`, `skills/`, `hooks.json` schema, and `bin/artesian-mcp` version parity), running servers, and config resolution:

   ```sh
   artesian doctor --mcp
   ```

2. Sync native plugin assets atomically when outdated or missing files:

   ```sh
   artesian update
   ```

## Guardrails

- Always run `artesian onboard ... --dry-run` before applying changes.
- Keep `MEMORY.md` as a thin compiled view/pointer rather than a parallel hand-edited log.
- Never overwrite or delete unrelated MCP entries, hooks, or existing memory data.
- Never embed secrets, API keys, bearer tokens, or machine-local/personal paths in generated TOML or committed files.
- Do not switch an existing collection's embedding model in place; use migration workflows instead.
