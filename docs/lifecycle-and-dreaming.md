<!-- SPDX-License-Identifier: Apache-2.0 -->

# 5-Tier Lifecycle, Bounded Decay & Proposal-First Dreaming

Artesian separates short-lived working state, evolving long-term memories, approved OKF v0.3
canonical knowledge, and cold archive history into five tiers (`T0`–`T4`). Visual tokens for these
tiers live in [docs/brand/DESIGN.md](brand/DESIGN.md) and `docs/brand/tokens.css`.

---

## 1. T0 → T4 Transition Matrix

| Tier | What Lives Here | Entry Trigger | Retention / Expiry | Promotion / Demotion Gate |
| --- | --- | --- | --- | --- |
| **T0 Working** | Active task context, plan, tool observations | Every turn (`WorkingMemory` / Pi WAL) | Session lifetime | Turn-level capture flushes durable facts to T1/T2 **before** compaction |
| **T1 Short-Term** | Session checkpoints, daily notes, temporary plans | `memory.session.checkpoint`, temp plans | Hard `expires_at` (`14d` sessions / `30d` temp plans) — **enforced independently of usefulness** | **Promote → T2** only when **ALL** pass: $S_{\text{dream}} \ge 0.55$ **AND** privacy/secret lint clean **AND** `qualify` pass **AND** zero unresolved `contradicts` |
| **T2 Long-Term** | Durable decisions, preferences, incident lessons, cross-repo contracts | Direct `memory.store` / `memory.learn` or promoted from T1 | No hard delete; bounded soft decay `[0.3×..1.5×]` (`H = 30d` over excess above floor) | **Promote → T3** requires **human approval (`human:<id>`)** + $S_{\text{dream}} \ge 0.75$ + OKF v0.3 lint + zero unresolved `contradicts` |
| **T3 OKF v0.3 Canonical** | Approved docs, playbooks, `Metric`, `Attested Computation` | `import-okf`, `publish-okf`, or human-approved T2→T3 | **Exempt from decay (`1.0×` fixed)**; governed by `stale_after` review date (stale = re-verify, keep visible) | Trust tier demotes if `generated.at > latest human verified.at`; retires to T4 only via `status: deprecated` + `superseded_by` |
| **T4 Cold Archive** | Superseded history, merged exact dupes, expired sessions, retracted claims | Approved Dream ops, hard TTL expiry, `memory.retract` | Infinite audit (or explicit purge) | Hidden from default `latest_only=true`; reachable via `include_history=true` and `memory.timeline_chain` |

**Hard control invariant:** Session expiration and decay **never** apply to inline control records
(`artesian.control.v1` heads, revision generations, pending ops, or `__artesian_compat` sentinels).

---

## 2. Bounded Soft Decay Formula

Decay modulates ranking in `VectorMemoryBackend::find` without hiding strong historical matches:

1. **Exempt (`T3`, `immutable: true`):** always return **`1.0`**.
2. **Cold start (`access_count == 0`):** always return neutral **`1.0`**.
3. **Active `T1` / `T2`:**
   - Clamp $\Delta t = \max(0,\; \text{days since } \text{last\_access})$ to guard against future clock skew.
   - Half-life $H = 7\text{d}$ (`T1`) or $30\text{d}$ (`T2`). Excess above the `0.3×` floor halves every $H$ days:

$$
r = 2^{-\Delta t / H}
$$

$$
u = \min\!\big(0.25,\; 0.05 \cdot \ln(1 + \text{useful\_count})\big) \in [0.0, 0.25]
$$

$$
f = \min\!\big(0.25,\; 0.05 \cdot \text{feedback\_down}\big)
$$

$$
\text{decay\_mult} = \operatorname{clamp}\!\big(0.3 + 1.2 \cdot r \cdot (1.0 + u) - f,\; 0.3,\; 1.5\big)
$$

**Verified edge-case guarantees:**

- Ancient unused records ($r \to 0$) can **never** saturate to `1.5×`, even with very large
  `useful_count`, because `u` multiplies `r` and is capped at `0.25`.
- The floor `0.3×` keeps high-relevance historical matches recallable when explicitly queried.
- Hard `expires_at` is evaluated independently of `useful_count` and `decay_mult`.

---

## 3. Proposal-First Async Dreaming & `S_dream`

Maintenance scans (`upkeep`, `consolidate`, `dream`) run paginated, scope-exact queries with
**`track_access = false`** so background maintenance never inflates `access_count` or resets
`last_access`.

### Unified Dream Admission Score

$$
S_{\text{dream}} =
  0.25 \cdot \min\!\left(1, \tfrac{\ln(1+\text{access\_count})}{\ln(11)}\right)
  + 0.20 \cdot r
  + 0.20 \cdot \min\!\left(1, \tfrac{\text{useful\_count}}{3}\right)
  + 0.15 \cdot \text{trust\_bonus}
  + 0.10 \cdot \text{link\_score}
  + 0.10 \cdot \text{richness}
$$

where `trust_bonus` is `0.0` (`unverified`), `0.5` (`machine-confirmed`), or `1.0`
(`human-reviewed`).

### Strict Safety Gates

- **Proposal-first default:** Consolidation, synthesis (`≥ 3` independent observations across `≥ 2`
  sessions), and tier promotions emit reviewable proposals first.
- **Auto-merge gate:** Restricted strictly to **exact, verified duplicates** (normalized content hash)
  within **identical ownership and visibility boundaries**. Never auto-merge numeric/ID variants.
- **Auto-supersede gate:** Requires **exact scoped `state_key` + expected head revision +
  monotonic temporal ordering**. Similarity-only conflicts always go to review.
- **Contradictions:** 7-day review deadline. Overdue conflicts remain loudly visible and **block
  T2→T3 promotion** until resolved.
- **Immutable & excluded records:** `immutable: true` and `exclude_from_dream: true` are always
  skipped by automated consolidation.
- **Human T3 gate:** Publishing into `T3` OKF v0.3 always requires explicit `human:<id>` approval.

---

## 4. MCP & CLI Surfaces

- **Recall controls:** `memory.find` / `memory.context` (`latest_only = true` default,
  `include_history = false`), `memory.neighbors`, `memory.timeline_chain`.
- **Session lifecycle:** `memory.session.list`, `memory.session.lifecycle`,
  `memory.session.checkpoint`, `memory.session.promote`, `memory.session.resume`,
  `memory.session.resume_by_task`.
- **Maintenance:** `memory.dream`, `memory.upkeep.status`, `memory.mark_used`,
  `artesian memory evict` (backend-dispatched across Files, SQLite, and Qdrant).
- **Stop hook capture:** Redacted, scope-bound `0700`/`0600` queue
  `~/.artesian/candidates/<sha256_scope>.jsonl` (`200` entries / `512 KiB` / `14d` ring,
  `(scope, content_hash)` dedup, `fs2` lock). Raw transcripts are never dumped straight to LTM.

See [self-repair.md](self-repair.md) for compaction hooks and `dream_on_compact`.
