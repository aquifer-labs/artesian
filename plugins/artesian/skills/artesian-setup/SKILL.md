---
name: artesian-setup
description: Interactive 5-branch setup for Artesian memory using built-in MCP and onboarding commands
---
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Artesian Setup

Use Artesian's built-in MCP server (`artesian-mcp` or `artesian mcp`) directly. Never write a custom wrapper, proxy gateway, or duplicate SQLite catalog in front of it; per-project scoping and read-only/read-write access live in `artesian.toml`.

## 1. Interview (5 Onboarding Dimensions)

Ask briefly for any option the user did not specify (all flags mirror `artesian onboard`):

1. **Repo mode (`--mode`)**: `new` (greenfield setup), `brownfield` (default; surgical `.bak`-backed markdown splice), `existing` (attach to an existing collection/server), `migrate` (read-only inventory before v2 migration), or `ci` (non-interactive deterministic run).
2. **Storage backend (`--storage`)**: `local` (`Files` markdown, zero deps), `edge` (default; embedded Qdrant Edge, no server), `docker`, or `server` (remote Qdrant URL).
3. **Harnesses (`--harness`)**: comma-separated `claude`, `codex`, `antigravity`, `pi` (also accepts `all` or `none`). Default: `claude`.
4. **Tracker provider (`--tracker`)**: one of the 9 providers — `none`, `local` (alias `markdown`), `github` (writes `gh` with issue/PR URL templates), `jira`, `asana`, `notion`, `linear`, `trello`, or `obsidian` (writes `obsidian://open?vault=<vault>&file=`). Zero secrets are stored in `[projects.<name>.tracker]`.
5. **Autonomy profile (`--autonomy`)**: `advisory` (recall-only), `assisted` (default; recall + explicit `store`/`revise` + proposal-first dreaming), or `autonomous` (adds `0600` scoped Stop candidate queue; T3 still requires human approval).

Optional `--splice` targets `AGENTS.md,CLAUDE.md,SOUL.md,DESIGN.md,MEMORY.md`, `all`, or `none`.

## 2. Preview & Apply

Always preview first with `--dry-run` and inspect the planned tracker TOML and unified splice diffs before mutating user config (omitting `--dry-run` applies changes to disk):

```sh
artesian onboard --guided --dry-run
```

Apply only after user confirmation so managed blocks are spliced safely and existing `artesian.toml` settings are merged with a `.bak` backup on first write:

```sh
artesian onboard --guided
```

`--mode existing` validates and attaches without re-initializing the store. `--mode migrate` runs a strictly read-only inventory without writing or splicing files. `--mode ci` always forces non-interactive execution (zero prompts even if `--guided` is passed on a TTY).

Keep secrets (API keys, tokens) in environment variables or OS keychain, never committed into config or docs.

## 3. Verify

Confirm the MCP server, plugin assets, schema, and storage backend are healthy:

```sh
artesian doctor --mcp
```

Report any remaining warnings or missing credentials clearly, and do not fabricate passing checks.
