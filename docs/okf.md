<!-- SPDX-License-Identifier: Apache-2.0 -->

# Open Knowledge Format

Artesian reads and writes [Open Knowledge Format 0.3](https://github.com/open-knowledge-format/open-knowledge-format/blob/527e81aff55992be21507e97004286789126f88c/SPEC.md).
Use an OKF directory as the live memory backend for a person or agent, or transfer concepts between a directory and Qdrant.

## Upstream Lockfile & Drift Check

Pins live in [`crates/aquifer/okf-upstream.lock.toml`](https://github.com/aquifer-labs/artesian/blob/main/crates/aquifer/okf-upstream.lock.toml):

- **Specification:** `open-knowledge-format v0.3` @ `527e81aff55992be21507e97004286789126f88c`
  (`spec_sha256 = a1fcc51be23fce5c1e4e198f0a71af6046a5286503959caa4009311f74fac3f1`)
- **Reference compiler:** `GoogleCloudPlatform/knowledge-compiler v1.4.6` @ `a7b246202aee57cfbda1174646aff7ea5ee2b3ca`

Check for upstream version or content-digest drift without mutating local parsers or live Qdrant:

```sh
artesian memory check-okf-upstream
```

> **Note:** Pre-1.0 OKF revisions may contain breaking changes; there is no automatic
> `compatible_patch` class. Use `artesian memory check-okf-upstream` (not the deprecated Headwater
> alias `artesian okf`).

MCP tools exposed in `Memory` (`41` tools) and `Full` (`61` tools) modes (secondary lazy):
`okf.validate`, `okf.export`, `okf.import`, and `okf.verify`.

## What counts as an atom

An atom is one independently citable and maintainable piece of knowledge. A decision and its rationale can be one atom. A runbook can be one concept if its steps must be followed together. Split claims when their source, validity or replacement can change independently. Give each concept its own Markdown file and stable path. Keep supporting text, evidence and links with the claim.

In Artesian an individual stored record has a storage `id` and a logical `node_id` used for references. Multiple stored records can share a logical node. Export retains their distinct identities. L2 scenarios and L3 project summaries are composite concepts. Embeddings, access statistics, retrieval chunks and a transcript of an agent turn do not by themselves establish that a claim is useful or verified.

A useful record has a retrievable body, a project, a suitable type, and a source when one is known. Add a few descriptive tags. When a relationship affects how the knowledge should be used, record its subject, predicate and object, and the node asserting it. For example, a deprecated decision can point at its replacement. A confidence score measures a writer's estimate. Record a human review as OKF `verified` only when that review actually took place.

## Write manually or from an agent

Create a directory called `knowledge`. A human can add this `release-policy.md` directly:

```markdown
---
type: Decision
title: Verify the release artifact
tags: [release, quality]
---
Verify the published archive before deployment. See [the checklist](./checklist.md).
```

Only `type` is required. Add a `checklist.md` when the checklist is available. Broken links and absent optional indexes are allowed. A bundle can also contain ordinary Markdown and other assets. Artesian accepts concept files up to 8 MiB, with up to 256 KiB of YAML frontmatter.

The same directory can serve the CLI and the MCP plugin. Point `root` at the bundle itself. For hosts with different working directories, set it to the absolute path of the bundle.

```toml
mode = "memory"
agents = []

[memory]
backend = "okf"
root = "knowledge"
project = "example"
```

Save the config as `artesian.toml`, then write and retrieve a concept:

```sh
artesian memory store 'Use the release checklist before deployment.' \
  --node-id release-check --concept-type Procedure --title 'Release check' \
  --project example --tag release --source 'https://example.org/release'
artesian memory find checklist --project example
```

An agent uses the usual `memory.store` and `memory.find` tools with the same configuration. `memory.store` accepts `concept_type`, `title`, `tags`, `source`, `author_id`, `confidence` and `relations`. The plugin can load the file via `ARTESIAN_CONFIG`; full MCP also accepts `artesian-mcp --config /path/to/artesian.toml`. Writes produce Markdown immediately. Subsequent reads see edits made in a text editor. This backend uses local lexical search and needs no embedding service.

Recall exposes the concept type, available title, lifecycle, current verification tier and freshness deadline. Update `generated.at` after a meaningful manual edit so a review of the prior text stays in the history. An unparseable freshness deadline is reported as malformed. Sharing a bundle directory grants access to the Markdown it contains. Hand-written concepts without an Artesian project are visible across projects during native recall. Use separate directories for readers with different access rights.

Artesian maintains a marked navigation section in `index.md` and preserves surrounding prose. Add `.artesian-okf.lock` to the repository’s ignore rules. Artesian uses this local file to coordinate writers. Generated files have deterministic names under `concepts/`. A hand-written concept keeps its bundle-relative path. Standard Markdown links, including reference-style links, and OKF path fields connect existing concepts. Relative and bundle-rooted paths are supported. Link resolution never fetches external URLs or reads files outside the bundle. Native typed edges retain their assertions. Resolvable targets gain ordinary Markdown links. An unambiguous replacement for a retired concept can also appear as standard `superseded_by`.

Native OKF stores the current anchor for each session key in `.artesian-okf-anchors/`, outside the
visible OKF bundle. Add this directory and `.artesian-okf-legacy-*/` to your Git ignore rules. Checkpoints
remain ordinary OKF records and can be restored by either MCP resume tool in a new process.
Artesian leaves existing user `log.md` files in place and can still recover older anchors from
complete blocks in them.

On the next anchor write, Artesian archives an old YAML-prefixed log only when it recognizes the
entire generated file. The original bytes remain in a hidden archive and its anchors stay
readable. If a mixed or edited reserved log still has frontmatter, keep a copy and repair or move
the invalid log before retrying. OKF reserves `log.md` at every level and forbids frontmatter in it.

## Continuous private delivery from Qdrant

Run the opt-in delivery worker for one exact project to stage its eligible concepts in a private
OKF directory. Ordinary CLI and MCP writes still commit to Qdrant. The worker reads retained source
records without fetching vectors or writing to Qdrant. It separates private staging from editorial
approval. Restrict access to the staging directory and journal.

```sh
mkdir ./private-okf
artesian memory deliver-okf ./private-okf --config ./qdrant.toml --project example \
  --state-dir ./private-okf-journal --dry-run
artesian memory deliver-okf ./private-okf --config ./qdrant.toml --project example \
  --state-dir ./private-okf-journal --watch-interval 60
```

Omit `--watch-interval` to reconcile once. The existing destination and its separate journal
must remain available for the worker. If the destination is unavailable, the source points
remain pending in Qdrant. Restart with the same paths and project to resume. Reports list
pending and delivered counts, conflicts, and the reasons that records were skipped.
The worker reads Qdrant in pages and holds a compact identity and revision map. It fetches and
journals one changed document at a time, within the usual OKF document limit.

The worker stages active and explicitly retracted, complete, shareable concepts. It skips raw
notes, private scopes, retrieval chunks and separate retraction audit records. The report counts
skipped retrieval fragments by parent. It delivers retained revisions in predecessor order,
including archived predecessors of eligible revisions. An earlier managed record still carries
its archived state when a correction chose a different predecessor. The private directory
retains each selected record's lifecycle state. Changes
to retrieval counters do not trigger delivery. The worker reconciles the history still retained
in the collection. Source records that have disappeared require investigation.

Keep the journal outside Git. The worker uses it to resume interrupted writes and detect changed
files. A changed managed document produces a conflict. The worker coordinates with Artesian
writers through the OKF lock and leaves navigation and other unrelated files alone. An existing
directory used for archival exchange has no delivery receipts. Use a fresh staging directory
for the first reconciliation.
Add `.artesian-delivery-*.undo` to Git ignore rules for the private directory. An interrupted or
conflicted replacement can leave the prior bytes in one of these sibling files. The worker
reports conflicts before overwriting either copy.

## Exchange with Qdrant

Use separate config files for source and destination; each selects a Qdrant collection and the appropriate credentials. Use the Qdrant-enabled Artesian binary. A selected project means exactly that project's records. Ordinary recall has a broader scope. Use `--all-projects` explicitly to transfer the whole configured collection.

```sh
artesian memory export-okf ./review --config source.toml --project example --dry-run
artesian memory export-okf ./review --config source.toml --project example
artesian memory import-okf ./review --config scratch-target.toml --project example --dry-run
artesian memory import-okf ./review --config scratch-target.toml --project example
```

Export defaults to active, shareable concepts. It skips L0 raw entries, records explicitly scoped to an agent, session or task, and fragments marked with `chunk_index` and a `chunk_count` greater than one, including chunks previously stored at L1. It reports skipped counts by reason. This selection is a review aid; review the resulting Markdown before sharing it. Use `--include-history` on export to include all tiers, lifecycle states, fragments and scopes within the selected project. The Qdrant compatibility point is service data.

Import assigns previously unassigned, hand-authored concepts to the selected project. When the document has no usable generation date, Artesian uses the Unix epoch for its required internal creation timestamp. The original OKF generation date stays unspecified. Records already bound to another project are skipped. A new target uses the configured Artesian embedding model; existing targets are checked for compatibility. Importing new points requires Qdrant 1.17 or later for atomic insert-only writes. Vectors are rebuilt from text. The transfer provides **lossless concept-metadata preservation** (not entire-bundle round-trip equivalence): record identities, provenance, scope, lifecycle, typed relations, and unknown OKF frontmatter (including nested `x-*` extensions) travel with the record inside `metadata["artesian.v2.ext"]`. Arbitrary non-Markdown bundle assets, navigation prose (`index.md`, `log.md`), and Git history are deliberately outside memory-record exchange and remain in the original repository.

Commands emit JSON with writes, unchanged records, conflicts and skipped counts. A dry run performs no writes. Repeating an unchanged transfer does not create duplicates. Divergent content at the same identity produces a conflict and a nonzero exit. Existing target content is preserved. To accept a particular edited concept, pass its conflicting storage ID to `--new-revision`. Artesian creates a new record linked to the prior node. The original remains available. Replaying the same edit yields the same revision ID. Review the report before applying:

```sh
artesian memory import-okf ./review --config scratch-target.toml --project example \
  --new-revision "$CONFLICTING_ID" --dry-run
artesian memory import-okf ./review --config scratch-target.toml --project example \
  --new-revision "$CONFLICTING_ID"
```

The report maps the original storage ID to the new revision ID. The new record's `revision_of` relation names the original logical node. The exact predecessor storage ID is retained so the link still identifies the selected file when several versions share that logical node. Earlier verification remains part of its history. Review the new revision to mark it verified. Creating a revision leaves the original lifecycle state intact. Record that decision separately when the new claim replaces the old claim. Use a fresh directory or a scratch collection to compare the resulting concepts. Qdrant export scrolls in pages of 128 without fetching vectors and holds the selected text and metadata in memory for conflict checks. Disk writes are atomic per file. A transfer interrupted between batches can be retried. The bundle directory and its upstream collection should be quiescent for a point-in-time export.

`artesian headwater` and its historical CLI alias `artesian okf` operate on the older Headwater format. Use the `memory export-okf`, `memory import-okf` and `backend = "okf"` entry points for the published OKF specification.

## Publish approved concepts to a team repository

Use a private native OKF bundle or a private archival OKF snapshot as the source. Keep the
approval manifest and publication state outside both bundles. Create the destination directory
before running a preview. The publisher reads the selected source and writes only the approved
title, type, Markdown, evidence links and relationships to other approved pages.

For each exact storage ID to review, record the digest from the private source:

```sh
artesian memory publication-source "$record_id" --project release-team --source ./private-okf
```

Enter each approval in the private TOML manifest. `path` is the permanent public identity. Changing
the title or approving a later source revision can keep the same path.

```toml
project = "release-team"
withdraw = []

[[concepts]]
source_id = "the-exact-storage-id"
source_digest = "the-digest-returned-by-publication-source"
path = "runbooks/release-check.md"
type = "Runbook"
title = "Check a release"
body = "Verify the checksums in the release manifest."
sources = [{ resource = "https://example.com/release-policy", title = "Release policy" }]
related = []
```

For each publication, keep the full approved set and put intentionally withdrawn paths in `withdraw`.
The publisher removes its generated links to withdrawn pages and updates its section of `index.md`.
This profile publishes narrative concepts with Markdown links and images. An Attested Computation
needs its runtime metadata and belongs in the archival exchange.
Use `related` for relationships the publisher manages. A changed or unavailable source requires a
fresh review before publication. Source confidence, tags and verification events do not confer
publication approval. Read the finished Markdown before sharing it with the intended audience.

```sh
artesian memory publish-okf ./team-handbook --source ./private-okf \
  --manifest ./approvals.toml --state-dir ./private-publication-state --dry-run
artesian memory publish-okf ./team-handbook --source ./private-okf \
  --manifest ./approvals.toml --state-dir ./private-publication-state
```

The preview reports the exact relative file changes without writing either bundle or the state.
The publisher preserves unowned files and prose outside its index section. An edit within a managed
page or index section reports a conflict before applying. Review the edit and reconcile it with the
previous published bytes before running a new approved plan. If an apply is interrupted, keep the
private state and rerun the same manifest against the same source. The journal resumes files still
at their prior revision and recognizes completed writes. Changes outside the expected revisions
require review. Use the team repository's normal review and delivery process for the resulting diff.

## Reproduce the live exchange test

With a disposable Qdrant 1.17+ on non-default loopback ports and the E5 model cached, set `ARTESIAN_OKF_TEST_GRPC_URL`, `ARTESIAN_OKF_TEST_REST_URL` and `ARTESIAN_OKF_TEST_KEY` for that instance. The test creates temporary collections, checks project selection across a page boundary and exercises concurrent inserts, conflicts and revisions.

```sh
cargo test -p aquifer --features qdrant --lib \
  okf_exchange::tests::disposable_qdrant_pages_conflicts_and_round_trip -- --ignored --exact
```

## Compile reviewed Knowledge Compiler concepts

Use an explicit allowlist to compile reviewed concepts into a temporary OKF 0.3
bundle. The compiler reference pinned in `crates/aquifer/okf-upstream.lock.toml` is
**Knowledge Compiler v1.4.6** (`a7b246202aee57cfbda1174646aff7ea5ee2b3ca`).
Artesian runs the vault linter in strict JSON mode and requires a
current human review for every selected concept. Raw-source links become evidence
references. The import preview runs before any writes.

```sh
artesian memory compile-okf ./vault --compiler ./knowledge-compiler \
  --concept wiki/runbooks/release-check.md --project release-team \
  --config ./qdrant.toml --dry-run
```

Repeat `--concept` for each approved file. Remove `--dry-run` to apply a
successful preview. Paths must be regular Markdown files under `wiki/`.
Artesian rejects symlinks, internal Artesian record extensions, hidden paths,
caches, hooks, and raw-source files in the allowlist.

## Hierarchical memory namespaces

A project such as `personal/alice/work/acme/release` reads its own records and
`personal/alice/work/acme/general`. The employer root
`personal/alice/work/acme` resolves to that employer's `general` namespace.
The owner root `personal/alice` resolves to
`personal/alice/personal/general`. The `work` route requires an organization.
Qdrant stores the boundary in the indexed `tenant_partition` payload.
New 384-dimensional cosine collections use named `dense` and `lexical_v1`
vectors. Scoped sparse search uses a filtered IDF corpus on Qdrant 1.19
or newer. Unnamed collections continue to use dense and payload keyword search.

Use `artesian memory anchor set`, `get`, or `recover` with
`--project`, `--session`, `--branch`, and `--agent-id` to address an exact
anchor. Pi uses the same boundary, session, branch and agent dimensions when
`ARTESIAN_STATE_DB` is set. Set `ARTESIAN_BOUNDARY_ID` for each protected
Pi deployment.

A `derived_from` relation can name a source storage ID. Corrections flag
affected descendants for revalidation and hide them from recall. For repo
evidence in task context, use an `evidence_ref` containing a JSON object with
`path`, inclusive one-based `line_range`, and `digest` fields. The digest is
SHA-256 over the exact bytes of those lines, including any line endings. Paths
resolve relative to the configured collection root.
