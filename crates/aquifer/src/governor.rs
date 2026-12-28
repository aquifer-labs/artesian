// SPDX-License-Identifier: Apache-2.0

//! Livelock Governor (arXiv:2612.29384) for hooks, compaction, and upkeep loops.
//!
//! Bounds repetitive tool/hook cycles, compaction storms, and autonomous upkeep
//! step/token budgets with deterministic, fail-safe termination.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const DEFAULT_TOOL_REPEAT_WARN: u32 = 3;
pub const DEFAULT_TOOL_REPEAT_BREAK: u32 = 6;
pub const DEFAULT_COMPACT_WINDOW_SECS: i64 = 600;
pub const DEFAULT_COMPACT_STORM_LIMIT: u32 = 4;
pub const DEFAULT_UPKEEP_MAX_STEPS: usize = 64;
pub const DEFAULT_UPKEEP_MAX_RECORDS: usize = 10_000;
pub const DEFAULT_UPKEEP_MAX_TOKENS: usize = 250_000;

/// Action recommended by [`HookGovernor`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GovernorVerdict {
    Allow,
    Warn { reason: String },
    Break { reason: String },
}

/// Persisted per-session state tracked by [`HookGovernor`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HookGovernorState {
    /// Recent `(tool_name:args_hash16)` call counts in the current window.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub tool_counts: BTreeMap<String, u32>,
    /// Unix timestamps (seconds) of recent compaction events.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub compact_timestamps: Vec<i64>,
    /// Last pinned working-set summary surviving compaction.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pinned_working_set: Vec<String>,
}

/// Detects repetitive `(tool, args_hash)` loops and compaction storms in session hooks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HookGovernor {
    pub tool_repeat_warn: u32,
    pub tool_repeat_break: u32,
    pub compact_window_secs: i64,
    pub compact_storm_limit: u32,
}

impl Default for HookGovernor {
    fn default() -> Self {
        Self {
            tool_repeat_warn: DEFAULT_TOOL_REPEAT_WARN,
            tool_repeat_break: DEFAULT_TOOL_REPEAT_BREAK,
            compact_window_secs: DEFAULT_COMPACT_WINDOW_SECS,
            compact_storm_limit: DEFAULT_COMPACT_STORM_LIMIT,
        }
    }
}

impl HookGovernor {
    /// Record one `(tool, args)` invocation and return whether to allow, warn, or break.
    pub fn record_tool_call(
        &self,
        state: &mut HookGovernorState,
        tool: &str,
        args_canonical: &str,
    ) -> GovernorVerdict {
        let key = format!("{}:{}", tool.trim(), short_hash(args_canonical));
        let count = state.tool_counts.entry(key).or_insert(0);
        *count = count.saturating_add(1);
        if *count >= self.tool_repeat_break {
            GovernorVerdict::Break {
                reason: format!(
                    "livelock governor: tool {tool:?} repeated with identical args {count} times; breaking loop"
                ),
            }
        } else if *count >= self.tool_repeat_warn {
            GovernorVerdict::Warn {
                reason: format!(
                    "livelock governor: tool {tool:?} repeated with identical args {count} times; change approach"
                ),
            }
        } else {
            GovernorVerdict::Allow
        }
    }

    /// Record a `PreCompact` event, prune old timestamps, and detect compaction storms.
    pub fn record_compaction(
        &self,
        state: &mut HookGovernorState,
        now_unix_secs: i64,
    ) -> GovernorVerdict {
        let cutoff = now_unix_secs.saturating_sub(self.compact_window_secs);
        state.compact_timestamps.retain(|ts| *ts >= cutoff);
        state.compact_timestamps.push(now_unix_secs);
        let recent = state.compact_timestamps.len() as u32;
        if recent >= self.compact_storm_limit {
            GovernorVerdict::Break {
                reason: format!(
                    "livelock governor: {recent} compactions within {}s; pause automatic dream/re-injection",
                    self.compact_window_secs
                ),
            }
        } else if recent + 1 == self.compact_storm_limit {
            GovernorVerdict::Warn {
                reason: format!(
                    "livelock governor: compaction frequency high ({recent}/{} in {}s)",
                    self.compact_storm_limit, self.compact_window_secs
                ),
            }
        } else {
            GovernorVerdict::Allow
        }
    }

    /// Pin concise, deduplicated working-set items that must survive compaction.
    pub fn pin_working_set(
        &self,
        state: &mut HookGovernorState,
        items: &[String],
        max_items: usize,
    ) {
        let mut pinned = Vec::new();
        for item in items {
            let trimmed = item.trim();
            if trimmed.is_empty() {
                continue;
            }
            let bounded: String = trimmed.chars().take(240).collect();
            if !pinned.contains(&bounded) {
                pinned.push(bounded);
            }
            if pinned.len() >= max_items {
                break;
            }
        }
        state.pinned_working_set = pinned;
    }
}

/// Step, record, and token budget governor for autonomous upkeep sweeps.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpkeepGovernor {
    pub max_steps: usize,
    pub max_records: usize,
    pub max_tokens: usize,
    steps_used: usize,
    records_used: usize,
    tokens_used: usize,
}

impl Default for UpkeepGovernor {
    fn default() -> Self {
        Self::new(
            DEFAULT_UPKEEP_MAX_STEPS,
            DEFAULT_UPKEEP_MAX_RECORDS,
            DEFAULT_UPKEEP_MAX_TOKENS,
        )
    }
}

impl UpkeepGovernor {
    pub const fn new(max_steps: usize, max_records: usize, max_tokens: usize) -> Self {
        Self {
            max_steps,
            max_records,
            max_tokens,
            steps_used: 0,
            records_used: 0,
            tokens_used: 0,
        }
    }

    pub fn try_consume_batch(
        &mut self,
        records: usize,
        approx_tokens: usize,
    ) -> Result<(), String> {
        if self.steps_used >= self.max_steps {
            return Err(format!(
                "upkeep governor: step budget exhausted ({}/{})",
                self.steps_used, self.max_steps
            ));
        }
        if self.records_used.saturating_add(records) > self.max_records && self.steps_used > 0 {
            return Err(format!(
                "upkeep governor: record budget exhausted ({}/{})",
                self.records_used, self.max_records
            ));
        }
        if self.tokens_used.saturating_add(approx_tokens) > self.max_tokens && self.steps_used > 0 {
            return Err(format!(
                "upkeep governor: token budget exhausted ({}/{})",
                self.tokens_used, self.max_tokens
            ));
        }
        self.steps_used += 1;
        self.records_used = self.records_used.saturating_add(records);
        self.tokens_used = self.tokens_used.saturating_add(approx_tokens);
        Ok(())
    }

    pub const fn steps_used(&self) -> usize {
        self.steps_used
    }

    pub const fn records_used(&self) -> usize {
        self.records_used
    }

    pub const fn tokens_used(&self) -> usize {
        self.tokens_used
    }
}

fn short_hash(text: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(text.as_bytes());
    let digest = hasher.finalize();
    format!(
        "{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7]
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hook_governor_warns_and_breaks_repeated_tool_calls() {
        let gov = HookGovernor::default();
        let mut state = HookGovernorState::default();
        assert_eq!(
            gov.record_tool_call(&mut state, "find", "q=foo"),
            GovernorVerdict::Allow
        );
        assert_eq!(
            gov.record_tool_call(&mut state, "find", "q=foo"),
            GovernorVerdict::Allow
        );
        assert!(matches!(
            gov.record_tool_call(&mut state, "find", "q=foo"),
            GovernorVerdict::Warn { .. }
        ));
        for _ in 0..2 {
            let _ = gov.record_tool_call(&mut state, "find", "q=foo");
        }
        assert!(matches!(
            gov.record_tool_call(&mut state, "find", "q=foo"),
            GovernorVerdict::Break { .. }
        ));
        // Different args remain allowed.
        assert_eq!(
            gov.record_tool_call(&mut state, "find", "q=bar"),
            GovernorVerdict::Allow
        );
    }

    #[test]
    fn hook_governor_detects_compaction_storm_and_pins_working_set() {
        let gov = HookGovernor::default();
        let mut state = HookGovernorState::default();
        assert_eq!(
            gov.record_compaction(&mut state, 1000),
            GovernorVerdict::Allow
        );
        assert_eq!(
            gov.record_compaction(&mut state, 1060),
            GovernorVerdict::Allow
        );
        assert!(matches!(
            gov.record_compaction(&mut state, 1120),
            GovernorVerdict::Warn { .. }
        ));
        assert!(matches!(
            gov.record_compaction(&mut state, 1180),
            GovernorVerdict::Break { .. }
        ));
        // Older timestamps outside window drop off.
        assert_eq!(
            gov.record_compaction(&mut state, 2500),
            GovernorVerdict::Allow
        );

        gov.pin_working_set(
            &mut state,
            &[
                "  fix bug 1  ".into(),
                "fix bug 1".into(),
                "ship v0.9.0".into(),
            ],
            2,
        );
        assert_eq!(state.pinned_working_set, vec!["fix bug 1", "ship v0.9.0"]);
    }

    #[test]
    fn upkeep_governor_enforces_step_record_and_token_caps() {
        let mut gov = UpkeepGovernor::new(2, 500, 1000);
        assert!(gov.try_consume_batch(400, 600).is_ok());
        assert!(gov.try_consume_batch(200, 100).is_err());
        assert!(gov.try_consume_batch(50, 500).is_err());
        assert!(gov.try_consume_batch(50, 100).is_ok());
        assert!(gov.try_consume_batch(10, 10).is_err());
    }
}
