// SPDX-License-Identifier: Apache-2.0

//! Centralized typed constants for the Artesian MCP server.

use std::time::Duration;

pub const TOOL_INSTRUCTIONS: &str =
    "ALWAYS search the project memory before non-trivial work; store durable, reusable learnings.";

/// Exact 4-tool core eager surface loaded unconditionally for low-friction recall and writes.
/// All remaining tools in `PluginToolset::Memory` (including future additions) stay secondary
/// lazy so the eager core never expands beyond these 4 tools.
pub const CORE_EAGER_TOOLS: &[&str] = &[
    "memory.context",
    "memory.store",
    "memory.revise",
    "memory.find",
];

/// Exact 8-tool surface for `PluginToolset::Core`: daily read/write/graph/lifecycle essentials.
pub const CORE_TOOLSET_TOOLS: &[&str] = &[
    "memory.context",
    "memory.find",
    "memory.store",
    "memory.revise",
    "memory.link",
    "memory.history",
    "memory.retract",
    "memory.mark_used",
];

pub const INVARIANT_TAG: &str = "invariant";
pub const GOAL_INVARIANT_LIMIT: usize = 8;
pub const DEFAULT_FIND_LIMIT: usize = 10;
pub const DEFAULT_CONTEXT_INDEX_CHARS: usize = 4_000;
pub const DEFAULT_INDEX_LINE_MAX_CHARS: usize = 240;

pub const TEAM_TASK_AWAIT_DEFAULT_TIMEOUT: Duration = Duration::from_secs(30 * 60);
pub const TEAM_TASK_AWAIT_DEFAULT_POLL: Duration = Duration::from_millis(500);
pub const TEAM_TASK_AWAIT_MIN_POLL: Duration = Duration::from_millis(50);
pub const TEAM_TASK_AWAIT_MAX_POLL: Duration = Duration::from_secs(5);
pub const TEAM_OUTPUT_DEFAULT_MAX_CHARS: usize = 4_000;
pub const TEAM_OUTPUT_HARD_MAX_CHARS: usize = 64 * 1024;

pub const META_CORE_EAGER: &str = "core_eager";
pub const META_EXPOSURE: &str = "exposure";
pub const EXPOSURE_CORE_EAGER: &str = "core_eager";
pub const EXPOSURE_SECONDARY_LAZY: &str = "secondary_lazy";
