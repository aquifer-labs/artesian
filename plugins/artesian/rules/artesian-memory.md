<!-- SPDX-License-Identifier: Apache-2.0 -->

# Artesian Memory Rules

Follow these rules whenever reading from or writing to Artesian memory (`artesian-memory` MCP tools or `artesian memory` CLI):

1. **Atomic claims**: Store one concise, self-contained fact, decision, or invariant per memory record. Do not bundle unrelated notes or raw session transcripts into a single record.
2. **Curated 8 predicates**: Keep graph links strictly to the curated predicate set (`uses`, `depends_on`, `implements`, `fixes`, `causes`, `part_of`, `related_to`, `superseded_by`). Do not invent ad-hoc edge predicates.
3. **Structured scoping and classification**: Always pass explicit `project` (or `shared` for cross-project invariants) and, when applicable, `task_id`, `record_kind` (`state`, `history`, or `record`), and `okf_type` (e.g., `Decision`, `Runbook`, `Concept`, `Reference`). Require a non-empty `evidence_ref` whenever `record_kind` is `record`.
4. **Never fake human verification**: Do not mark agent-generated or inferred claims as human-verified, confirmed, or approved unless a human explicitly confirmed them in the current evidence trail.
5. **ADD-only history**: Never silently overwrite or delete historical decisions or evidence. Record new facts by adding a new record and linking revisions with `supersedes_id` or `superseded_by`.
6. **Current view by default (`latest_only=true`)**: Default recall queries to `latest_only=true` (excluding archived/retracted/superseded records). Opt into history only when investigating prior states or regressions.
7. **Evidence over assumption**: Cite concrete files, commits, tests, or tool outputs in `evidence_ref` and `source`. Keep secrets, tokens, and credentials out of memory records.
