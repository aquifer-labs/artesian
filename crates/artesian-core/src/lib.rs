// SPDX-License-Identifier: Apache-2.0

//! Core role, agent-adapter, queue, and configuration seams for Artesian.

mod agent;
mod config;
mod coordination;
mod event;
mod roles;

pub use agent::{
    Agent, AgentCapabilities, AgentCatalog, AgentCatalogEntry, AgentError, AgentEvent,
    AgentEventStream, AgentMessage, AgentModel, AgentResponse, AgentResult, AgentRoleDefinition,
    AgentSession, AgentUnreachableReason, SpawnRequest,
};
pub use config::{
    AccConfig, AccLlmConfig, AgentBinding, ArtesianConfig, CollectionAccess, CollectionConfig,
    CollectionsDiscoveryConfig, CoordinationConfig, DEFAULT_DISCOVERY_REFRESH_INTERVAL_SECS,
    DEFAULT_RERANK_CANDIDATES, DegradedTextPolicyConfig, IsolationPolicy, MemoryBackendKind,
    MemoryConfig, MemoryGuardsConfig, Mode, PluginToolset, ProjectConfig, ResolvedCollectionConfig,
    ResourceQuotaConfig, SecondaryTrackerConfig, SemanticCacheConfig, TagSchemaConfig,
    TagSchemaModeConfig, TagSeparatorStyleConfig, TrackerConfig, TrackerFallback, UpkeepConfig,
    UpkeepDreamModeConfig, UpkeepEvictModeConfig, UpkeepRoleConfig, VerifierCommandConfig,
    sanitize_url_for_display,
};
pub use coordination::{Barrier, ResourceQuota, TokenAccounting};
pub use event::{EventEnvelope, EventSender, EventType};
pub use roles::{CompletedJob, Job, JobStatus, Queue, Role, RoleParseError};
