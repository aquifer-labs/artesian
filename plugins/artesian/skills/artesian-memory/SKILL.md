---
name: artesian-memory
description: Progressive-disclosure recipes for Artesian graph links, history/retraction, timeline, OKF records, GraphRAG global/drift modes, and work-item spines.
---
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Artesian Memory Recipes

Use this skill when going beyond the daily 4-tool loop (`memory_context`, `memory_find`, `memory_store`, `memory_revise`). Always pass explicit `project` (or `shared`) and include `used_ids: ["node:..."]` on calls when previously recalled memories informed the step.

## Graph Linking (`memory_link`)

Keep edges strictly to the curated 8 predicates:
`supersedes`, `contradicts`, `corroborates`, `extends`, `complements`, `derived_from`, `evidenced_by`, `part_of`.

```json
{
  "from_node_id": "node:<source>",
  "predicate": "extends",
  "to_node_id": "node:<target>"
}
```

- Use `extends` or `complements` for peer elaboration and `corroborates` / `contradicts` for agreement or conflict.
- Use `derived_from` / `evidenced_by` for provenance, `part_of` for parent/child containment, and `supersedes` when replacing older claims.
- Keep `work_item:` graph hops distinct from memory claim edges.

## History, Revision, and Retraction

- **Inspect evolution** (`memory_history`): pass `node_id` (and `project`) to view active + superseded revisions without polluting default `latest_only=true` recall.
- **Revise cleanly** (`memory_revise`): preferred over duplicates; appends a new record linked via `supersedes_id`.
- **Retract invalid facts** (`memory_retract`): pass `node_id`, optional `reason`, and optional `superseded_by`. Retracted records and tombstones stay hidden from default recall unless `include_retracted=true`.
- **Entity / time walk** (`memory_timeline`): pass `entity` (or `project` + time bounds) to trace state changes across incidents, migrations, or releases.

## GraphRAG Retrieval Modes

Pass `mode` on `memory_context` or `memory_find`:

- `hybrid` (default) — vector + lexical RRF fusion for normal targeted lookup.
- `local` — expand 1–2 hops around matched entities/nodes for debugging specific components.
- `global` — broad cross-cutting themes, invariants, and architectural summaries.
- `drift` — detect conflicting, aging, or evolving assumptions across project records.

Use `compact=true` and `max_chars` on `memory_find` when scanning many candidates to preserve context budget.

## OKF v0.3 Structured Records (`okf_*`)

- Classify durable entries with `okf_type` (`Decision`, `Runbook`, `Concept`, `Reference`) and `record_kind` (`state`, `history`, `record`).
- Require non-empty `evidence_ref` (file path, commit SHA, PR, test output) whenever `record_kind="record"`.
- Use `okf_*` tools (when enabled under the `memory` or `full` toolset) to inspect/validate compiled OKF corpus bundles; never store raw session transcripts or unredacted secrets.

## Work-Item Spine

- Attach `task_id` or qualified `WorkItemKey` (`<collection>:<provider>:<key>`) when a decision/fix belongs to a tracked issue or PR.
- Record durable outcomes (root cause, contract change, rejected option) rather than ephemeral status updates (`in progress`, `todo`).
- Before handoff or compaction, verify the current task and next step are captured without duplicating tracker state.
