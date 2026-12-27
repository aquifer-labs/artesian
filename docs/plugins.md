<!-- SPDX-License-Identifier: Apache-2.0 -->

# Artesian memory plugins

The Artesian plugin gives Antigravity, Codex, Claude Code, and Pi **41 local MCP tools**
by default (**4 Core Eager**: `memory.context`, `memory.store`, `memory.revise`, `memory.find` +
**37 Secondary Lazy** discovered via `tools.find`), plus the bundled `/artesian-setup` skill and
4-hook parity (`SessionStart`, `UserPromptSubmit`, `PreCompact`, `Stop` writing a redacted `0600`
scope-bound candidate queue). It runs on Apple silicon macOS, x86-64 Linux (glibc 2.39 or later), and Windows x86-64
(`x86_64-pc-windows-msvc.zip` / `artesian.exe`, no symlinks required) and needs Python 3.9 or later
for its shared release launcher. On Windows, the launcher caches runtimes under
`%LOCALAPPDATA%\artesian\plugin` (or `XDG_CACHE_HOME` if set), reads config from
`%APPDATA%\artesian\artesian.toml` or `%USERPROFILE%\.config\artesian\artesian.toml`, and runs
`artesian.exe mcp --plugin-memory ...` as a child process instead of POSIX `execv`. [Pi installation](pi.md).

> **Use the built-in MCP server — never write a custom wrapper.** Artesian already ships an
> official stdio/HTTP MCP server inside the unified `artesian` binary (`artesian-mcp` symlink or
> **`artesian mcp`** subcommand). Do not build a custom Python, Node, or shell MCP wrapper around
> the CLI. **Do NOT build a proxy MCP gateway or duplicate SQLite catalog on top of `artesian-mcp`
> for multi-project access control — per-project scoping (`project`), `[memory.collections.<name>]`,
> and `access = "read-only" | "read-write"` are built directly into `artesian.toml`.**

## Install

Install the plugin in Antigravity with the CLI.

```sh
agy plugin install https://github.com/aquifer-labs/artesian/tree/main/plugins/artesian
agy plugin list
```

From a local checkout, run `agy plugin install ./plugins/artesian`. In a new
session, `/mcp` lists the plugin's `artesian-memory` server. A runtime release
with native Antigravity support exposes `memory_find` and `memory_store`.

For Codex, run:

```sh
codex plugin marketplace add aquifer-labs/artesian
codex plugin add artesian@aquifer-labs
codex mcp list
```

For Claude Code, run:

```sh
claude plugin marketplace add aquifer-labs/artesian
claude plugin install artesian@aquifer-labs
claude mcp list
```

Start a new chat. Ask the agent to store a short test fact under an explicit
project, then find it. Codex lists `memory.find` and `memory.store` under
`artesian-memory`. Claude Code
names it `plugin:artesian:artesian-memory` and exposes the tools to its model
with the suffixes `memory_store` and `memory_find`.

If you already registered Artesian manually, record its config path and point
the plugin at the same config before switching. Disable the old registration
for this host when you switch to avoid starting two servers. Keep the existing
memory directory and Qdrant collection.

## Choose the memory backend

A fresh install uses a files backend at `~/.artesian/plugin-memory`. To use
your existing Artesian settings, pass an absolute path via `ARTESIAN_CONFIG`
in the agent host's environment, or place the config at
`${XDG_CONFIG_HOME:-$HOME/.config}/artesian/artesian.toml`. Use absolute paths
for local storage and credential files. For authenticated Qdrant, configure
`memory.qdrant_api_key_file` to point to a private, user-readable file.
Launch GUI hosts with their intended environment or use the standard config
location. [Backend configuration](onboarding.md).

## Choose the plugin toolset

| Toolset | Tools |
| --- | --- |
| `minimal` | `memory.find` and `memory.store` (**2** tools) |
| `core` *(recommended daily)* | `memory.context`, `memory.find`, `memory.store`, `memory.revise`, `memory.link`, `memory.history`, `memory.retract`, `memory.mark_used` (**8** tools) |
| `memory` (default) | All **41** local memory/OKF tools — **4 Core Eager** (`memory.context`, `memory.store`, `memory.revise`, `memory.find`) + **37 Secondary Lazy** |
| `full` | All **61** tools (`41` memory/OKF + `20` orchestration & team tools) |

The native server uses the first setting it finds in this order.

1. When running the native binary directly, pass
   `artesian-mcp --plugin-memory --plugin-toolset minimal`.
2. Set `ARTESIAN_PLUGIN_TOOLSET=minimal` in the host's environment.
3. Add `plugin_toolset = "minimal"` at the top level of the `artesian.toml`
   selected by the launcher.
4. Write one word such as `minimal` to
   `${XDG_CONFIG_HOME:-$HOME/.config}/artesian/plugin-toolset`. This works for GUI
   installs without an `artesian.toml`. An empty file uses the default.

Use any of the three values in these settings and open a new host session.
Plugin mode always disables skill replay execution. The configured `mode` in
`artesian.toml` controls standalone servers. The plugin uses `plugin_toolset`.
The same config can allow multiple collections via `[memory.collections.<name>]`
or opt into Qdrant dynamic collection discovery via `[memory.collections_discovery]`
(defaulting newly discovered collections to `"read-only"`).
Set `access = "read-only"` to prevent mutations, or use the default `"read-write"`.
The `memory` and `full` toolsets expose `memory.collections`. The two tools in
`minimal` also accept the optional `collection` argument. See the
[configuration example](onboarding.md#6-multi-collection-allowlist-qdrant-discovery).

Cached runtimes that predate toolset selection continue to serve find and store
until updated to a release with this feature.

## Updates

The plugin has two versioned parts. The host refreshes the marketplace
package. The launcher fetches the native runtime from stable Aquifer Labs
GitHub releases on first use and checks for compatible updates at startup
at most once a day once a runtime at or above the manifest version is cached.
It verifies the archive SHA-256 against the GitHub release asset digest and
checks the executable's version.
The per-user cache at `${XDG_CACHE_HOME:-$HOME/.cache}/artesian/plugin` is shared
between local hosts. Use a user-owned cache location writable only by its owner.
The first download needs network access. Later starts can
continue with a cached compatible runtime when a check fails.

For Antigravity, repeat the install command to refresh the plugin package,
then open a new session. If you installed from a checkout, update the checkout
before reinstalling.

On a slow first download, the host may time out its MCP handshake. Get the
installed launcher path from `codex mcp get artesian-memory` or
`claude mcp get plugin:artesian:artesian-memory` and run it with `--prepare`.
In Antigravity, find the Artesian plugin's `path` with `agy plugin list --json`
and run `python3 "<path>/bin/artesian-mcp" --prepare`. Open a fresh chat
after preparation. This also requests an immediate update on a slow connection.
Preparation allows up to 90 seconds
for the check and download. A routine startup with an existing runtime spends
up to seven seconds on an update before continuing with the cached version.
Claude Code also supports a longer startup timeout for one launch with
`MCP_TIMEOUT=90000 claude`. [Claude Code MCP timeouts](https://code.claude.com/docs/en/mcp).

To keep the runtime at the version bundled in the installed plugin manifest,
set `ARTESIAN_PLUGIN_AUTO_UPDATE=0` in the host environment or create an empty
file named `disable-plugin-updates` alongside the standard user config in
`${XDG_CONFIG_HOME:-$HOME/.config}/artesian/`. The pinned release must be
downloaded once or already be cached.

For Codex, refresh the Git marketplace on demand with
`codex plugin marketplace upgrade aquifer-labs`. Confirm the installed version
with `codex plugin list --marketplace aquifer-labs --json`.
[Codex plugin commands](https://learn.chatgpt.com/docs/cli/reference#codex-plugin).

For Claude Code, open `/plugin`, select **Marketplaces → aquifer-labs**, and
turn on auto-update. Third-party marketplace auto-update starts off by default.
To update immediately, run `claude plugin marketplace update aquifer-labs`,
then `claude plugin update artesian@aquifer-labs`. Use `/reload-plugins` or
start a new session to pick up the updated package.
[Claude Code update settings](https://code.claude.com/docs/en/plugins/install#keep-plugins-updated).

## Cross-Client MCP Protocol Example

When smoke-testing `artesian mcp --plugin-memory --plugin-toolset core` directly over stdio, **keep
`stdin` open until the JSON-RPC reply arrives** (closing `stdin` immediately after writing causes
EOF before the server responds).

| Concept | Codex / Native JSON-RPC | Claude Code / Antigravity / Pi |
| --- | --- | --- |
| Tool name separators | Dotted (`memory.find`, `memory.revise`) | Underscore (`memory_find`, `memory_revise`, prefixed by host) |
| `core` toolset (`8` tools) | `memory.context`, `memory.find`, `memory.store`, `memory.revise`, `memory.link`, `memory.history`, `memory.retract`, `memory.mark_used` | Same 8 tools with host prefix/underscore naming |
| `used_ids` format | Accepts `"node:<id>"` or bare `"<id>"` | Same (`used_ids: ["node:..."]` recommended) |

Example `tools/call` sequence for optimistic-concurrency revision (`memory.revise` requires both
`expected_generation_id` from the latest hit's `generation_id` and a stable `request_id`):

```jsonc
// 1. Initialize (keep stdin open for every reply)
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"smoke","version":"1"}}}
{"jsonrpc":"2.0","method":"notifications/initialized","params":{}}

// 2. Find the record and pass feedback for previously helpful hits
{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"memory.find","arguments":{"project":"my-project","query":"retention limit","used_ids":["node:abc123"]}}}

// 3. Revise using generation_id returned by step 2 + a stable request_id
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"memory.revise","arguments":{"project":"my-project","node_id":"abc123","expected_generation_id":"<generation_id_from_find>","request_id":"rev-retention-001","content":"Retention limit is 30 days.","reason":"Updated policy"}}}
```

- **Idempotency & stale-generation errors:** Replaying the same `request_id` with identical inputs
  is safe and returns the committed revision. If another writer advanced the node first (or a
  different `request_id` reuses an old `expected_generation_id`), the server rejects the call with a
  stale-generation error — re-run `memory.find`, reconcile your edit against the latest content, and
  retry with the new `generation_id` and a new `request_id`.

## Pi with an External SSH MCP Provider

On Windows, the Pi extension (`plugins/artesian/pi/index.ts`) runs the bundled launcher via
`python <launcherPath>` instead of passing a Unix shebang path directly. To keep Qdrant bound to
`127.0.0.1` on a single remote Linux host (`<SERVER_HOST>`), register an SSH stdio MCP server in
Pi (e.g. `ssh <SERVER_HOST> artesian mcp --config /path/to/artesian.toml --plugin-memory --plugin-toolset core`)
and set `ARTESIAN_PI_MCP_PROVIDER` to that server's name. Pi then binds to the host-managed SSH
provider instead of spawning a local launcher or falling back to a local database.
