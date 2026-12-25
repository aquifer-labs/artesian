<!-- SPDX-License-Identifier: Apache-2.0 -->

# MCP Troubleshooting — "Connected" but Tools Don't Work

## Symptom

An agent (Claude Code, most often) reports the `artesian-memory` MCP server as **Connected**. Its
system-prompt instructions ("ALWAYS search the project memory before non-trivial work...") are
visible. But the agent never actually calls `memory.find` / `memory.store` — it falls back to
re-reading files with the CLI instead, or apologizes that it "doesn't have that tool available."
No error is printed anywhere in the transcript.

## Root Cause

This is an **upstream Claude Code resume limitation**, not an artesian-mcp defect.

When the harness restarts its MCP connections mid-session — a Claude Code self-update, an
MCP/connector config change, or anything else that makes the harness re-negotiate servers — the
session's tool list is updated with a `deferred_tools_delta` event that *removes* the
`mcp__artesian-memory__*` tool names. If you then `--resume` that session, Claude Code re-sends the
server's instructions (`mcp_instructions_delta` adds them back — that is why the prompt still
mentions memory), but it does **not** re-register the callable tools. The session is left in a
state where the model believes the server is available (it can see the instructions) but has no
way to invoke it.

Verified server-side, so it can be ruled out first: `artesian-mcp`'s cold handshake
(`initialize` -> `notifications/initialized` -> `tools/list`) takes about 1.3s, the backend opens
lazily, and an unreachable Qdrant produces a typed `-32603` error on the first tool call — the
process itself stays alive and keeps answering `tools/list` correctly. So a stale-resume session
is not the server refusing calls; the client-side tool list is just gone.

A second, unrelated failure class produces a similar symptom: **registration drift**. Several
agent configs on the same machine can each point at a *different* `artesian-mcp` copy — a repo
build, a version-pinned Homebrew Cellar path (`/opt/homebrew/Cellar/artesian/<old-version>/...`),
or a hand-copied binary from weeks ago. Whichever one a given client happens to be registered
against may be missing, broken, or simply out of date.

## Shared local inference

On macOS and Linux, the packaged CLI and MCP server start a private, per-user
worker on the first vector operation. Concurrent clients use one copy of the E5
embedding model. Neural reranking loads its separate BGE model only when enabled.
Each client retains its configured backend, collection, project and credentials.
Existing stdio registrations use the worker automatically after reconnecting.

The worker authenticates both ends of a Unix socket using OS peer credentials.
The socket is inside a user-owned mode-0700 directory. Storage credentials and
database commands stay in the client. A crash or idle shutdown is recoverable on
the next inference request. The default idle timeout is five minutes.
`ARTESIAN_EMBEDDER_IDLE_SECS` accepts a positive integer override.

On macOS, the worker listens for system memory-pressure notifications. A warning
caps the idle interval at 30 seconds and critical pressure caps it at 5 seconds.
A shorter configured timeout still applies. The interval starts after the last
completed request. A request in progress can finish, and a return to normal
pressure restores the configured interval while the worker is still running.
Once the worker exits, the next request reloads the required model from disk.

`artesian doctor --mcp` lists client processes and inference workers.

The default model cache is `~/.cache/artesian/fastembed`. An installation with
an existing trusted model cache can set an absolute `FASTEMBED_CACHE_DIR`
before starting the clients. An explicit `HF_HOME` takes precedence. All clients
using the same worker share the model loaded from the first starter's cache.
Tests and intentionally isolated installations may set
`ARTESIAN_INFERENCE_RUNTIME_DIR` to an existing private mode-0700 directory.

Run `python3 benchmarks/tools/shared_inference_smoke.py --help` for the
ten-client test using temporary SQLite collections and a local model cache.
It exercises concurrent store/find, project isolation, worker replacement and
shutdown. The test samples physical footprint on macOS and PSS on Linux.

## One-Command Diagnosis

```sh
artesian doctor --mcp
```

This inventories every registration (project `.mcp.json`, `~/.claude.json` user scope, Codex
`~/.codex/config.toml`, Zed `context_servers`, and Antigravity `~/.gemini/config/mcp_config.json`),
checks each registered command's path/executable
bit (including following a wrapper script's `exec` target and flagging version-pinned Cellar
paths), compares `--version` across every distinct registered binary against this CLI, drives a
real stdio JSON-RPC handshake (`initialize` / `notifications/initialized` / `tools/list`) against
each distinct registered command, and scans the most recent Claude Code session transcripts for
the stale-resume pattern above. Exits non-zero if anything is fail-level broken.

Sample output (trimmed) on a machine with registration drift and one stale-resumed session:

```text
artesian doctor --mcp (v0.5.9)
  [ok  ] registrations: found 4 artesian MCP registration(s)
           - Claude Code (project .mcp.json): artesian-memory -> artesian-mcp --config /repo/artesian.toml
           - Claude Code (user ~/.claude.json): artesian-memory -> artesian-mcp --config /repo/artesian.toml
           - Codex: artesian-memory -> /opt/homebrew/Cellar/artesian/0.5.2/bin/artesian-mcp --config /repo/artesian.toml
           - Zed: artesian-memory -> artesian-mcp --config /repo/artesian.toml
  [ok  ] path (Claude Code (project .mcp.json): artesian-memory): /opt/homebrew/opt/artesian/bin/artesian-mcp exists and is executable
  [warn] path (Codex: artesian-memory): /opt/homebrew/Cellar/artesian/0.5.2/bin/artesian-mcp is a version-pinned Homebrew Cellar path
           fix: use /opt/homebrew/opt/artesian/bin/artesian-mcp (survives upgrades)
  [warn] version (/opt/homebrew/Cellar/artesian/0.5.2/bin/artesian-mcp): reports 0.5.2, this CLI is 0.5.9
           fix: re-run `artesian init --register-mcp` or update the copy
  [ok  ] handshake (artesian-mcp --config /repo/artesian.toml): responded in 143ms with 6 tool(s)
  [warn] stale-resume: session 1ec52286-8013-4f89-908d-c31cc2d50600 (~/.claude/projects/-repo/1ec52286-....jsonl) removed 'artesian-memory' tools at 2026-06-17T22:01:00.000Z and never re-added them, though its MCP instructions were re-added later — this Claude session sees the server's instructions but cannot call its tools
           fix: start a NEW chat (do not resume this session) — this is an upstream Claude Code resume limitation

3 problem(s) found — see the fixes above
```

`artesian doctor` checks the current directory's `artesian.toml` when it exists. In a
new directory it checks built-in defaults and any command-line overrides and labels
that scope. Use `artesian doctor --config <path>` to check a specific registered
backend and `artesian doctor --mcp` to inspect client registrations.

## Antigravity tool names and registration

Artesian reads MCP `initialize.clientInfo` to detect Antigravity and advertise
`memory_find` and `memory_store`. Tool calls accept dotted and underscore names.
Choose a naming style with `--tool-names auto|dotted|underscore` or
`ARTESIAN_MCP_TOOL_NAMES`. The default is `auto`. Artesian normalizes
`inputSchema` for every client, including local references, nullable types,
and numeric formats.

`artesian init --register-mcp` adds `artesian-memory` to
`~/.gemini/config/mcp_config.json` when `~/.gemini/config` exists or `agy` is on
PATH. `artesian doctor --mcp` checks that registration and probes its handshake.
For the bundled plugin, see [Install](plugins.md#install).

## Fix

1. **Stale resumed session**: start a **new chat**. `--resume` cannot recover a session that lost
   its tool registration mid-session — this is Claude Code's limitation, not something
   artesian-mcp or `artesian doctor` can patch from the outside.
2. **Registration drift / stale binary**: re-run `artesian init --register-mcp`. It is
   idempotent: it fixes registrations pointing at a missing or non-executable binary, and if an
   existing registration points at a *different* working binary it leaves it alone and prints a
   drift warning (naming both paths and versions) instead of silently overwriting a deliberate
   override.
3. **Keep one canonical binary path.** Prefer the Homebrew-managed, version-stable path:
   - `brew` installs: `/opt/homebrew/opt/artesian/bin/artesian-mcp` (a symlink that survives
     `brew upgrade`) — never a version-pinned `/opt/homebrew/Cellar/artesian/<version>/...` path,
     and never a hand-copied binary. `artesian init --register-mcp` already prefers this path
     automatically when it detects it is running from a Cellar copy.

## Server-Side Guarantees

These are the properties `artesian doctor --mcp`'s handshake probe and the points above rely on,
and that make the client-side resume issue diagnosable in isolation:

- **Fast, lazy-init handshake.** `initialize` / `tools/list` respond in about 1.3s cold; the
  memory backend is not opened until the first tool call needs it.
- **Typed errors on backend failure.** An unreachable Qdrant (or other backend) surfaces as a
  typed JSON-RPC error (`-32603`) on the call that needed it, not a hang or crash.
- **Survives backend outages.** The server process stays alive and keeps answering `tools/list`
  even while its backend is down.
- **`--log-file` / `ARTESIAN_MCP_LOG`** (flag wins): append plain-text startup (timestamp,
  version, pid, config path), clean stdin-EOF shutdown, and transport/serve error evidence.
  Defaults to `~/.artesian/logs/mcp.log` when unset and `~/.artesian` already exists; rotates once
  to `.1` if the file exceeds 5 MB at startup. Logging is best-effort and never blocks startup.

## Collection routing errors

Use `memory.collections` (`memory_collections` in Antigravity) to see the configured names,
default projects, and access policies. It is available in the `memory` (**41 tools**: `4` Core Eager + `37` Secondary Lazy) and `full` (**61 tools**)
(51 tools) toolsets. The `minimal` toolset has two tools, both with optional `collection` routing.

An explicit collection name must exactly match `memory.collection` or an entry under
`[memory.collections.<name>]`. An entry with `access = "read-only"` rejects mutations and
suppresses recall access writebacks. `access = "read-write"` allows mutations. For anchor and kit
calls, set a local `root` on any secondary Qdrant collection that needs those artifacts.
Run `artesian doctor --config <path>` to verify the configured collections.
Pass `collection` to `memory.savings` for a per-collection rollup. Omit it for server-wide totals.

## Skill preview and tool approvals

`memory.skill.replay` previews a plan without running stored commands by default. In full local
stdio mode, operators can explicitly start `artesian-mcp --allow-skill-execution` with a trusted
client and backend. An execution request still needs `execute=true`. HTTP and plugin mode do not
accept the server flag. The standalone `artesian memory skill-replay` command retains its own
explicit execution flag.

### Recommended Client Tool Approvals

Pure read-only tools (`memory.projects`, `memory.collections`, `memory.tags`, `memory.history`,
`memory.answer`, `memory.qualify`, `memory.savings`, `memory.skills`, `memory.kit.get`,
`memory.anchor.get`, `memory.session.resume`, `memory.session.resume_by_task`, `memory.timeline`,
`memory.upkeep.status`, `tools.find`) declare `readOnlyHint: true`. Recall calls (`memory.find`,
`memory.context`) default to updating access telemetry unless `track_access: false` is passed, so
their static annotation remains `readOnlyHint: false`.

**Codex (`~/.codex/config.toml`):**

```toml
[mcp_servers.artesian-memory]
default_tools_approval_mode = "approve"

[mcp_servers.artesian-memory.tools."memory.forget"]
approval_mode = "prompt"

[mcp_servers.artesian-memory.tools."memory.skill.replay"]
approval_mode = "prompt"

[mcp_servers.artesian-memory.tools."memory.dream"]
approval_mode = "prompt"
```

**Claude Code (`.claude/settings.json`):**

```json
{
  "permissions": {
    "allow": [
      "mcp__artesian-memory__memory_find",
      "mcp__artesian-memory__memory_context",
      "mcp__artesian-memory__memory_projects",
      "mcp__artesian-memory__memory_collections",
      "mcp__artesian-memory__memory_tags",
      "mcp__artesian-memory__memory_history",
      "mcp__artesian-memory__memory_timeline"
    ],
    "ask": [
      "mcp__artesian-memory__memory_forget",
      "mcp__artesian-memory__memory_retract",
      "mcp__artesian-memory__memory_skill_replay"
    ]
  }
}
```

> **Caveat (`codex-plugin-cc`):** When running Codex through `codex-plugin-cc` with
> `approvalPolicy: "never"`, MCP tool prompts are auto-denied rather than asked interactively.
> Either allowlist safe read/recall tools explicitly or use `track_access: false` with a read-only
> collection profile.

The plugin's `memory` and `full` toolsets support preview-only skill replay.
See [plugin toolset settings](plugins.md#choose-the-plugin-toolset).

Use per-tool client approval for operations that can execute commands. MCP annotations are hints
for the client. `memory.savings` is read-only. Recall may update access metadata or write local
savings records, so the server does not advertise `memory.find` or `memory.context` as read-only.

## Restoring a session checkpoint

`memory.session.resume` loads the latest checkpoint for the requested user, session, and task.
`memory.session.resume_by_task` matches a case-insensitive substring of the task ID, returns the
most recent matching checkpoint, and reports the other matches. Pass `user_id` to restrict the
task search to one user. Restoration reads the stored packet independently of search excerpts.

Existing checkpoints whose original session JSON is intact remain readable. Older SQLite
or Qdrant checkpoints may have lost punctuation or spacing during chunking, even when stored
in a single record. The restore error identifies the affected key. From the producer session, run
`memory.session.checkpoint` again with that key if the original handoff state is still available.

### Checkpoint admission and branches

New checkpoints include OCF qualification decisions. Existing callers can keep sending the
same requests. A checkpoint keeps the established packet shape and size behavior. Ordinary
`memory.store` requests with `scope: "session"` qualify the working entry before storing it and
retain the accepted decision with the record. An anchor is a draft used to prepare a checkpoint.
It can also help a host recover a working view after compaction.

For conditional writes and retry recovery, set `working_state` on `memory.session.checkpoint`.
Use a unique `request_id`, a `branch`, and the last accepted `expected_revision` when advancing
that branch. Omit the expected revision when creating a branch. An optional `max_tokens` is an
explicit admission limit. A rejected operation returns its qualification reason and the
observed current revision. A retry of an accepted operation returns that same revision and
packet even after another write advances the head. Reuse an ID only for the same operation.
Conditional writes with Qdrant require 1.17 or later.

Set `working_state: {"branch":"review"}` on either resume tool to read the accepted branch
head. Exact `memory.session.resume` also accepts `revision` in that object to restore an earlier
accepted packet. Task search in this mode compares accepted timestamps within the configured
project and selected owner. If omitted, the owner is `default`.

The CLI accepts `artesian session checkpoint --request-id ... --branch ...` with optional
`--expected-revision` and `--max-tokens`. Use `artesian session resume <task-query> --branch ...`
for the latest accepted branch match. These calls use the project in the selected config.

For lightweight working state, give `working_state.entry` an `id` and `content`, or pass
`--entry-id` and `--entry-content` to the CLI checkpoint. This qualifies one submitted fact
directly without a recall pass. The accepted entry is the new branch packet and earlier packets
stay available by revision. An explicit budget must fit that entry. A new direct proposal to a
closed or archived branch receives `session_closed`. Plain `memory.store` with `scope: "session"`
continues to qualify individual records in the unbranched legacy scope. It cannot change or
reopen a governed branch. An explicit revision of an individual session record qualifies its
replacement text. An exact retry retains the first receipt, and the previous receipt stays
available in revision history.

For a governed branch, `artesian session lifecycle close` accepts its exact current revision and
an operator request ID. Add `--archive-after-seconds` on close to hide the branch from ordinary
exact and task-based resume when the delay elapses. No background job or write during resume is
needed. Accepted revisions and their content remain available by exact revision. A closed branch
without an explicit delay remains available. `artesian session lifecycle restore` makes the same
accepted packet current again using the closed or explicitly archived head. An operator can also
record an explicit `archive` transition after the deadline. Closure, archive and restore preserve
checkpoint bytes, and legacy checkpoints keep their existing retention.

Use `memory.session.promote` or `artesian session promote` to put one curated fact in durable
project memory. Supply the branch's accepted checkpoint revision and the entry ID and slot from
its packet. Artesian verifies that the entry was admitted and records the qualification reference
with the durable write. A new promotion needs the branch's current admitted checkpoint, including
the retained checkpoint of a closed or archived branch. A retry resolves the same saved receipt
when the source has advanced and the request, content and evidence still match.

Set the durable node ID and a stable request ID. Leave the expected destination generation absent
to create a new node. Give the exact current destination generation to replace an existing node.
The source checkpoint revision and the destination generation track separate records.

## Dynamic Qdrant collection discovery

When `[memory.collections_discovery]` is enabled (`enabled = true`, Qdrant backend only),
`artesian-mcp` periodically calls Qdrant `ListCollections` (at most once per
`refresh_interval_secs`, default `60`) and inspects vector dimensions and `__artesian_compat`
metadata without writing to the collection. Foreign or incompatible collections are skipped
instead of breaking `memory.collections`, and newly discovered collections default to
`"read-only"`. Run `artesian doctor --config <path>` to inspect discovery status, compatible
discovered collections, excluded counts, and reasons why any incompatible collections were skipped.
