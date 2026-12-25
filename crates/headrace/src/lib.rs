// SPDX-License-Identifier: Apache-2.0

//! Headrace task tracking primitives and file-backed task store.

mod files;
mod store;
mod vector;
mod verifier;

pub use files::{
    FilesTaskStore, ObsidianTaskRef, PendingSyncEntry, TaskImportOutcome,
    format_obsidian_task_line, parse_obsidian_tasks, publish_file_no_clobber,
};
pub use store::{
    ClaimRequest, NewTask, Task, TaskError, TaskKind, TaskResult, TaskStatus, TaskStore,
    TransitionTask,
};
pub use vector::VectorTaskStore;
pub use verifier::{
    CommandVerifier, ExternalConnector, McpExternalConnector, Verifier, VerifierGate,
    VerifierOutcome,
};
