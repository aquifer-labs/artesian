<!-- SPDX-License-Identifier: Apache-2.0 -->

# Upgrades — Evolving Artesian Without Losing Memory

The configured backend holds ordinary memory writes. A Qdrant collection can contain memories
that have never been written to headwater Markdown. Back up the collection before changing the
engine, model, dimensions, distance metric, or payload schema.

## Compatibility Guard

Each vector collection stores Artesian compatibility metadata:

- Artesian crate version
- headwater version
- embedding model id
- embedding dimensions
- distance metric

`VectorMemoryBackend` refuses reads and writes when the collection metadata does not match the
configured model or dimension. This prevents silent vector mixing. A mismatch means: migrate first.

Older collections can store `okf_version` in their `__artesian_compat` metadata point. Artesian
reports the collection name when it reads the old key and accepts it as an alias for
`headwater_version`. When both keys are present, `headwater_version` takes precedence. Existing
metadata remains readable without changing `artesian.toml`. New compatibility points use
`headwater_version`.

## Safe Migration Procedure

1. Verify that headwater represents the records you intend to move before switching an existing
   Qdrant alias. Check coverage while the original collection is available:

   ```sh
   artesian memory rebuild --check-coverage --from .artesian/memory --config artesian.toml
   ```

   The command compares stored record IDs, text, tags, identity fields and lifecycle state with
   the projected records from the files. It exits unsuccessfully for partial or unverified
   coverage, including an unavailable source or backend. Run it during a quiet period for a
   consistent comparison. Use a snapshot for vectors and the full payload.

2. With the verified file source, backfill a new collection under the configured model:

   ```sh
   artesian migrate headwater-bundle .artesian/memory --config artesian.toml --retention-days 30
   ```

3. Artesian backfills by content hash, so re-running the command resumes and skips duplicates.

4. The migration switches the Qdrant alias to the backfilled collection and retains the old
   collection. This is a different operation from additive `memory rebuild`. Verify the replacement
   in normal use and keep the old collection available for rollback.

5. Keep the old collection for at least one backup cycle before deleting it manually.

Before deleting any Qdrant collection by hand, inspect `GET /collections/aliases` and confirm no
logical collection name still points at that physical collection. Normal runtime open/init uses the
configured collection name literally; alias swaps are only part of the Qdrant migration flow.

For deployments that use `artesian migrate headwater-bundle`, configure `memory.collection` as a Qdrant
alias. Atomic alias swap requires an alias; it cannot safely shadow a concrete collection with the
same name.

## Snapshots and Headwater Exports

Use both backups:

- Qdrant snapshot for collection recovery, including Qdrant-only records, payload and vectors.
- Headwater export for the records already present in the selected file source.

Example schedule:

```sh
# daily collection snapshot
artesian snapshot --config artesian.toml --output-dir /path/to/qdrant-snapshots

# daily export of headwater files
artesian headwater export .artesian/memory /path/to/headwater-backups/$(date +%Y-%m-%d)
artesian headwater verify /path/to/headwater-backups/$(date +%Y-%m-%d)
```

Keep backup paths environment-specific and out of the repository.
On default ports, one Qdrant URL is enough: `:6333` derives gRPC `:6334`, and `:6334` derives REST
`:6333`. If your Qdrant REST API is not the default sibling of the configured gRPC endpoint, set
`qdrant_rest_url` in `artesian.toml` or `QDRANT_REST_URL` for snapshot download and alias swap.

## Recovery Pattern

For full Qdrant recovery, restore the collection snapshot into a separate recovery collection
using Qdrant's restore procedure. Verify the expected records through Artesian with the recovery
collection selected before changing any alias. [Qdrant snapshot upload and recovery](https://api.qdrant.tech/api-reference/snapshots/recover-from-uploaded-snapshot)

If you have only a headwater backup, restore the files and run
`artesian memory rebuild --from <restored-headwater-dir>` against a separate collection. This
recovers the records present in that source. Keep the old collection until you have verified the
recovery in normal use.

## Release & Scheduling Checklist

After upgrading Artesian or updating installed plugins, walk through these four checks so no host
keeps talking to a stale binary or runs duplicate indexers:

1. **Verify plugin files & `package.json` version parity:** Confirm `artesian --version`,
   `package.json`, `plugins/artesian/plugin.json`, and each host's installed plugin manifest match
   the release version (`artesian doctor --mcp` checks binary/config/MCP alignment).
2. **Detect stale `artesian-mcp` processes:** Run `artesian update --report-only` to inspect
   running MCP processes on older binary images; use `artesian update --restart-stale` (or
   `pgrep -fl artesian-mcp` / PowerShell `Get-Process artesian*` on Windows) to clear orphans.
3. **Reconnect MCP clients:** Open a new session or run `/reload` (Pi) / `/reload-plugins`
   (Claude Code) in every active host so clients re-handshake against the updated binary and tool
   schemas.
4. **Disable redundant external Git/Markdown indexing timers:** Once native Artesian hooks and
   `artesian backfill` own a collection, disable any legacy cron/systemd/launchd jobs that re-index
   the same Git/Markdown files into Qdrant directly, preventing duplicate points and schema drift.
