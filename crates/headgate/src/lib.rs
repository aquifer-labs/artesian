// SPDX-License-Identifier: Apache-2.0

//! Headgate — the Agent Cognitive Compressor (ACC) control plane.
//!
//! Headgate implements the ACC model (arXiv:2601.11653): it separates the **recall** channel
//! (read candidates from any retrieval store via [`RecallStore`]) from the **commit** channel
//! (what enters the bounded, schema-governed [`CommittedContextState`]), with a
//! [`QualifyGate`] between them as the trust boundary. The [`Headgate`] controller runs the
//! commit-loop, compressing or evicting under saturation, and reports [`GaugeMetrics`].
//!
//! The crate is fully usable offline: the default gate is deterministic and the default
//! [`Compressor`] is extractive. LLM-backed gates (judge-eval of drift / hallucination) and
//! LLM compressors are drop-in replacements via [`Headgate::with_gate`] /
//! [`Headgate::with_compressor`].
//!
//! ```
//! use std::sync::Arc;
//! use headgate::{Headgate, HeadgateConfig, RecallItem, StaticRecallStore};
//!
//! # async fn demo() -> headgate::HeadgateResult<()> {
//! let store = Arc::new(StaticRecallStore::new(vec![
//!     RecallItem::new("n1", "the team chose Rust for the core crates", 1.0),
//!     RecallItem::new("n2", "the team chose Rust for the core crates", 1.0), // duplicate
//! ]));
//! let mut headgate = Headgate::new(store, HeadgateConfig::default());
//! let metrics = headgate.cycle("which language").await?;
//! assert_eq!(metrics.admitted, 1); // the redundant duplicate is rejected
//! assert!(headgate.render().contains("chose Rust"));
//! # Ok(())
//! # }
//! ```

mod bundle;
mod ccs;
mod compressor;
mod controller;
#[cfg(feature = "llm")]
mod council;
#[cfg(feature = "llm")]
mod fact;
mod gate;
#[cfg(feature = "headroom")]
mod headroom;
#[cfg(feature = "llm")]
mod judge;
#[cfg(feature = "llm")]
mod llm;
mod metrics;
mod position;
mod recall;
mod savings;
mod session_admission;
mod tier;
mod transition;

pub use bundle::{
    BUNDLE_FORMAT, BUNDLE_VERSION, BundleError, BundleManifest, Decision, LifecycleEntry,
    LifecycleReason, OcfSession, QualifyRecord, Resolution, ResumePacket, SnapshotEntry, Status,
    WorkingContextBundle, WorkingContextSnapshot,
};
pub use ccs::{CcsSchema, CommittedContextState, CommittedEntry};
pub use compressor::{Compressor, ExtractiveCompressor, NoopCompressor};
pub use controller::{Headgate, HeadgateConfig};
pub use gate::{
    DefaultQualifyGate, QualifyAudit, QualifyDecision, QualifyGate, QualifySignal, ReasonCode,
};
pub use metrics::{GaugeMetrics, count_tokens};
pub use position::{
    DEFAULT_POSITION_BIAS_THRESHOLD, PairwiseChoice, PairwiseDecision, PairwiseJudge,
    PositionSwapAudit, StaticPairwiseJudge, position_swap_debias,
};
pub use recall::{MemoryRecallStore, RecallItem, RecallStore, StaticRecallStore};
pub use savings::{
    ARTESIAN_STATS_DIR_ENV, HarnessTelemetry, JudgeCostSavings, JudgeTokenCost, OpSavings,
    SessionTelemetry, SkipReason, TELEMETRY_V2_LOG, TELEMETRY_V2_ROLLUP, TELEMETRY_V2_VERSION,
    TelemetryEventKind, TelemetryV2Entry, TelemetryV2Rollup, TokenSavingsEntry,
    TokenSavingsMetadata, TokenSavingsRollup, XDG_STATE_HOME_ENV, compute_recall_to_use_ratio,
    detect_harness, hash_session_id, load_savings_rollup, load_savings_rollup_for_collection,
    load_telemetry_v2_rollup, normalize_harness_name, record_hook_outcome, record_hook_telemetry,
    record_hook_telemetry_with_tokens, record_mark_used_telemetry, record_savings,
    record_savings_with_metadata, record_telemetry_v2, stats_dir,
};
pub use tier::{JudgeTier, JudgeTierConfig, TieredQualifyGate};
pub use transition::{MemoryTransition, TransitionConfig, TransitionDecision, evaluate_transition};

#[cfg(feature = "llm")]
pub use compressor::LlmCompressor;
#[cfg(feature = "llm")]
pub use council::CouncilJudge;
#[cfg(feature = "llm")]
pub use fact::extract_atomic_facts;
#[cfg(feature = "headroom")]
pub use headroom::HeadroomCompressor;
#[cfg(feature = "llm")]
pub use judge::{JudgeQualifyGate, JudgeVerdict};
#[cfg(feature = "llm")]
pub use llm::{
    CommandLlmClient, LlmClient, LlmRequest, OpenAiCompatibleClient, StaticLlmClient,
    llm_client_from_config,
};

use thiserror::Error;

pub type HeadgateResult<T> = Result<T, HeadgateError>;

/// Errors surfaced by the ACC control plane.
#[derive(Debug, Error)]
pub enum HeadgateError {
    #[error("recall store error: {0}")]
    Recall(String),
    #[error("compressor error: {0}")]
    Compress(String),
    #[error("llm error: {0}")]
    Llm(String),
    #[error("memory backend error: {0}")]
    Memory(#[from] aquifer::MemoryError),
}

pub use session_admission::{
    SessionAdmission, SessionAssessment, SessionQualifyReceipt, assess_session,
    new_session_operation_id, qualify_legacy_checkpoint,
};
