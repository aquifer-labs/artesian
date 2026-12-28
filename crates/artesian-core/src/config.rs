// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::BTreeMap,
    env, fs,
    path::{Path, PathBuf},
    sync::Once,
};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::Role;

pub const DEFAULT_RERANK_CANDIDATES: usize = 50;
pub const DEFAULT_DISCOVERY_REFRESH_INTERVAL_SECS: u64 = 60;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum Mode {
    Memory,
    Orchestrate,
    Full,
    Advanced,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum PluginToolset {
    /// Expose only `memory.find` and `memory.store` (2 tools).
    Minimal,
    /// Expose the 8 essential daily memory tools (`context`, `find`, `store`, `revise`,
    /// `link`, `history`, `retract`, `mark_used`).
    Core,
    /// Expose all local memory tools (plugin default).
    #[default]
    Memory,
    /// Expose all memory and orchestration/team tools.
    Full,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum MemoryBackendKind {
    Files,
    Okf,
    SqliteVec,
    Qdrant,
    TencentDb,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum CollectionAccess {
    #[default]
    ReadWrite,
    ReadOnly,
}

impl CollectionAccess {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ReadWrite => "read-write",
            Self::ReadOnly => "read-only",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum TagSchemaModeConfig {
    #[default]
    Warn,
    Reject,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum TagSeparatorStyleConfig {
    Kebab,
    Snake,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TagSchemaConfig {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_namespaces: Vec<String>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub normalize_case: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normalize_separators: Option<TagSeparatorStyleConfig>,
    #[serde(default = "default_true")]
    pub trim_whitespace: bool,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub aliases: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub patterns: BTreeMap<String, String>,
    #[serde(default)]
    pub mode: TagSchemaModeConfig,
}

impl Default for TagSchemaConfig {
    fn default() -> Self {
        Self {
            allowed_namespaces: Vec::new(),
            normalize_case: false,
            normalize_separators: None,
            trim_whitespace: true,
            aliases: BTreeMap::new(),
            patterns: BTreeMap::new(),
            mode: TagSchemaModeConfig::Warn,
        }
    }
}

impl TagSchemaConfig {
    pub fn is_empty(&self) -> bool {
        self.allowed_namespaces.is_empty()
            && !self.normalize_case
            && self.normalize_separators.is_none()
            && self.trim_whitespace
            && self.aliases.is_empty()
            && self.patterns.is_empty()
            && self.mode == TagSchemaModeConfig::Warn
    }

    pub fn validate(&self, context: &str) -> Result<(), String> {
        for ns in &self.allowed_namespaces {
            if ns.trim().is_empty() {
                return Err(format!(
                    "invalid allowed_namespaces entry {ns:?} in {context}: must be non-empty"
                ));
            }
        }
        for (alias, target) in &self.aliases {
            if alias.trim().is_empty() || target.trim().is_empty() {
                return Err(format!(
                    "invalid tag alias {alias:?} -> {target:?} in {context}: keys and targets must be non-empty"
                ));
            }
        }
        for (name, pattern) in &self.patterns {
            if name.trim().is_empty() || pattern.trim().is_empty() {
                return Err(format!(
                    "invalid tag pattern {name:?} = {pattern:?} in {context}: keys and patterns must be non-empty"
                ));
            }
        }
        Ok(())
    }

    pub fn merged_with(&self, override_schema: &Self) -> Self {
        let mut aliases = self.aliases.clone();
        aliases.extend(override_schema.aliases.clone());
        let mut patterns = self.patterns.clone();
        patterns.extend(override_schema.patterns.clone());
        Self {
            allowed_namespaces: if override_schema.allowed_namespaces.is_empty() {
                self.allowed_namespaces.clone()
            } else {
                override_schema.allowed_namespaces.clone()
            },
            normalize_case: self.normalize_case || override_schema.normalize_case,
            normalize_separators: override_schema
                .normalize_separators
                .or(self.normalize_separators),
            trim_whitespace: self.trim_whitespace && override_schema.trim_whitespace,
            aliases,
            patterns,
            mode: if override_schema.mode == TagSchemaModeConfig::Reject {
                TagSchemaModeConfig::Reject
            } else {
                self.mode
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct MemoryGuardsConfig {
    #[serde(default = "default_true")]
    pub require_confirm_forget: bool,
    #[serde(default = "default_true")]
    pub require_confirm_retract_invariant: bool,
    #[serde(default)]
    pub require_confirm_cross_agent_retract: bool,
    #[serde(default)]
    pub allow_forget: bool,
}

impl Default for MemoryGuardsConfig {
    fn default() -> Self {
        Self {
            require_confirm_forget: true,
            require_confirm_retract_invariant: true,
            require_confirm_cross_agent_retract: false,
            allow_forget: false,
        }
    }
}

impl MemoryGuardsConfig {
    pub fn is_default(&self) -> bool {
        self == &Self::default()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum DegradedTextPolicyConfig {
    Off,
    #[default]
    Warn,
    Reject,
}

impl DegradedTextPolicyConfig {
    pub fn is_default(&self) -> bool {
        *self == Self::Warn
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum UpkeepEvictModeConfig {
    #[default]
    DryRun,
    Archive,
    Quarantine,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum UpkeepRoleConfig {
    Leader,
    #[default]
    Auto,
    Client,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum UpkeepDreamModeConfig {
    #[default]
    Deterministic,
    Local,
    Cloud,
    Hybrid,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct UpkeepConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_upkeep_interval_secs")]
    pub interval_secs: u64,
    #[serde(default = "default_upkeep_cooldown_secs")]
    pub cooldown_secs: u64,
    #[serde(default = "default_upkeep_idle_secs")]
    pub idle_secs: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub collections: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub projects: Vec<String>,
    #[serde(default = "default_true")]
    pub run_dream: bool,
    #[serde(default = "default_true")]
    pub run_consolidate: bool,
    #[serde(default = "default_true")]
    pub run_evict: bool,
    #[serde(default)]
    pub evict_mode: UpkeepEvictModeConfig,
    #[serde(default = "default_upkeep_session_ttl_days")]
    pub session_ttl_days: u64,
    #[serde(default)]
    pub role: UpkeepRoleConfig,
    #[serde(default)]
    pub dream_mode: UpkeepDreamModeConfig,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub llm_endpoint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub llm_model: Option<String>,
    #[serde(default = "default_upkeep_min_free_ram_mb")]
    pub min_free_ram_mb: u64,
    #[serde(default = "default_upkeep_schedule_time")]
    pub schedule_time: String,
}

impl Default for UpkeepConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            interval_secs: default_upkeep_interval_secs(),
            cooldown_secs: default_upkeep_cooldown_secs(),
            idle_secs: default_upkeep_idle_secs(),
            collections: Vec::new(),
            projects: Vec::new(),
            run_dream: true,
            run_consolidate: true,
            run_evict: true,
            evict_mode: UpkeepEvictModeConfig::DryRun,
            session_ttl_days: default_upkeep_session_ttl_days(),
            role: UpkeepRoleConfig::Auto,
            dream_mode: UpkeepDreamModeConfig::Deterministic,
            llm_endpoint: None,
            llm_model: None,
            min_free_ram_mb: default_upkeep_min_free_ram_mb(),
            schedule_time: default_upkeep_schedule_time(),
        }
    }
}

impl UpkeepConfig {
    pub fn is_default(&self) -> bool {
        self == &Self::default()
    }
}

fn default_true() -> bool {
    true
}

fn default_upkeep_interval_secs() -> u64 {
    21_600
}

fn default_upkeep_cooldown_secs() -> u64 {
    3_600
}

fn default_upkeep_idle_secs() -> u64 {
    300
}

fn default_upkeep_session_ttl_days() -> u64 {
    14
}

fn default_upkeep_min_free_ram_mb() -> u64 {
    7_500
}

fn default_upkeep_schedule_time() -> String {
    "03:30".to_string()
}

fn is_false(value: &bool) -> bool {
    !*value
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct IsolationPolicy {
    /// Reject memory operations that omit `user_id` (fail-closed tenant isolation).
    #[serde(default, skip_serializing_if = "is_false")]
    pub require_user_id: bool,
    /// Require written records and explicit tag guards to include at least one tag per prefix.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub require_tags_prefix: Vec<String>,
    /// Optional tag normalization and validation schema applied to writes.
    #[serde(default, skip_serializing_if = "TagSchemaConfig::is_empty")]
    pub tag_schema: TagSchemaConfig,
}

impl IsolationPolicy {
    pub fn is_empty(&self) -> bool {
        !self.require_user_id && self.require_tags_prefix.is_empty() && self.tag_schema.is_empty()
    }

    pub fn merged_with(&self, override_policy: &Self) -> Self {
        let mut require_tags_prefix = self.require_tags_prefix.clone();
        for prefix in &override_policy.require_tags_prefix {
            if !require_tags_prefix
                .iter()
                .any(|existing| existing == prefix)
            {
                require_tags_prefix.push(prefix.clone());
            }
        }
        Self {
            require_user_id: self.require_user_id || override_policy.require_user_id,
            require_tags_prefix,
            tag_schema: self.tag_schema.merged_with(&override_policy.tag_schema),
        }
    }

    fn validate(&self, context: &str) -> Result<(), String> {
        for prefix in &self.require_tags_prefix {
            if prefix.is_empty() || prefix.trim() != prefix {
                return Err(format!(
                    "invalid require_tags_prefix entry {prefix:?} in {context}: use a non-empty prefix without leading or trailing whitespace"
                ));
            }
        }
        self.tag_schema.validate(&format!("{context}.tag_schema"))?;
        Ok(())
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CollectionConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root: Option<String>,
    #[serde(default)]
    pub access: CollectionAccess,
    #[serde(default, skip_serializing_if = "is_false")]
    pub require_user_id: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub require_tags_prefix: Vec<String>,
    #[serde(default, skip_serializing_if = "TagSchemaConfig::is_empty")]
    pub tag_schema: TagSchemaConfig,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub projects: BTreeMap<String, IsolationPolicy>,
}

impl CollectionConfig {
    pub fn isolation_policy(&self) -> IsolationPolicy {
        IsolationPolicy {
            require_user_id: self.require_user_id,
            require_tags_prefix: self.require_tags_prefix.clone(),
            tag_schema: self.tag_schema.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedCollectionConfig {
    pub name: String,
    pub default_project: Option<String>,
    pub root: Option<String>,
    pub access: CollectionAccess,
    pub isolation: IsolationPolicy,
    pub project_isolations: BTreeMap<String, IsolationPolicy>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CollectionsDiscoveryConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_discovery_access")]
    pub default_access: CollectionAccess,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exclude: Vec<String>,
    #[serde(default = "default_discovery_refresh_interval_secs")]
    pub refresh_interval_secs: u64,
}

impl Default for CollectionsDiscoveryConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            default_access: default_discovery_access(),
            exclude: Vec::new(),
            refresh_interval_secs: default_discovery_refresh_interval_secs(),
        }
    }
}

impl CollectionsDiscoveryConfig {
    pub fn is_default(&self) -> bool {
        self == &Self::default()
    }

    pub fn matches_exclude(&self, name: &str) -> bool {
        self.exclude
            .iter()
            .any(|pattern| wildcard_matches(pattern, name))
    }
}

fn default_discovery_access() -> CollectionAccess {
    CollectionAccess::ReadOnly
}

fn default_discovery_refresh_interval_secs() -> u64 {
    DEFAULT_DISCOVERY_REFRESH_INTERVAL_SECS
}

fn wildcard_matches(pattern: &str, candidate: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let s: Vec<char> = candidate.chars().collect();
    let (mut pi, mut si) = (0, 0);
    let mut star: Option<usize> = None;
    let mut star_match = 0;

    while si < s.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == s[si]) {
            pi += 1;
            si += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star = Some(pi);
            pi += 1;
            star_match = si;
        } else if let Some(star_idx) = star {
            pi = star_idx + 1;
            star_match += 1;
            si = star_match;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

#[derive(Debug, Clone, PartialEq, Serialize, JsonSchema)]
pub struct MemoryConfig {
    pub backend: MemoryBackendKind,
    pub root: String,
    #[serde(default = "default_memory_collection")]
    pub collection: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub collections: BTreeMap<String, CollectionConfig>,
    #[serde(
        default,
        skip_serializing_if = "CollectionsDiscoveryConfig::is_default"
    )]
    pub collections_discovery: CollectionsDiscoveryConfig,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    #[serde(default)]
    pub qdrant_url: Option<String>,
    #[serde(default)]
    pub qdrant_rest_url: Option<String>,
    /// Optional secondary gRPC endpoint tried once, after one same-endpoint retry, if
    /// `qdrant_url` fails with a transient connect/DNS error. Point this at the stable LAN IP
    /// of the same server when `qdrant_url` is an mDNS host (e.g. `http://foo.local:6334`):
    /// mDNS resolution occasionally flaps, and a fixed IP fallback avoids surfacing that as a
    /// hard backend error. Leave unset to disable the fallback attempt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qdrant_fallback_url: Option<String>,
    /// REST sibling of `qdrant_fallback_url`, mirroring `qdrant_rest_url`. Derived the same way
    /// when left unset (`:6333` <-> `:6334`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qdrant_fallback_rest_url: Option<String>,
    #[serde(default)]
    pub qdrant_api_key_env: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qdrant_api_key_file: Option<String>,
    /// Bypass `HTTP_PROXY`/`HTTPS_PROXY` for Qdrant REST calls even when the host is not a
    /// literal private/local/tailnet address (for private DNS names).
    #[serde(default, skip_serializing_if = "is_false")]
    pub qdrant_no_proxy: bool,
    #[serde(default = "default_local_rerank_enabled")]
    pub local_rerank_enabled: bool,
    #[serde(default)]
    pub hyde_enabled: bool,
    #[serde(default)]
    pub multi_query_enabled: bool,
    #[serde(default)]
    pub debate_enabled: bool,
    #[serde(default)]
    pub llm_consolidation_enabled: bool,
    /// Enable the neural cross-encoder reranker for vector-backed retrieval.
    ///
    /// Disabled by default because the model has load and inference cost.
    #[serde(default)]
    pub rerank: bool,
    /// Candidate pool fused before neural reranking. `0` means "use the default pool" when
    /// `rerank = true`, and no reranking when `rerank = false`.
    #[serde(default)]
    pub rerank_candidates: usize,
    /// Semantic query cache over a vector backend (no effect on the files backend).
    #[serde(default)]
    pub semantic_cache: SemanticCacheConfig,
    /// When `true` (the default), `find` bumps `access_count` and `last_access` on returned
    /// records (best-effort writeback). Set to `false` to reduce write amplification at the
    /// cost of losing reinforcement signals for dreams/decay.
    #[serde(default = "default_track_access")]
    pub track_access: bool,
    /// When `true` (the default), targeted recalls append one JSON line to
    /// `~/.artesian/token_savings.jsonl` and update `~/.artesian/token_savings.json` with
    /// cumulative totals.  Path overridable via `ARTESIAN_STATS_DIR`.  Set to `false` to
    /// disable stats collection entirely; failures are always silent and non-blocking.
    #[serde(default = "default_track_savings")]
    pub track_savings: bool,
    /// Require `user_id` on memory operations in the default collection (fail-closed).
    #[serde(default, skip_serializing_if = "is_false")]
    pub require_user_id: bool,
    /// Require tag prefixes on writes and explicit guards in the default collection.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub require_tags_prefix: Vec<String>,
    /// Per-project isolation overrides for the default collection.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub projects: BTreeMap<String, IsolationPolicy>,
    /// Optional global tag normalization and validation schema.
    #[serde(default, skip_serializing_if = "TagSchemaConfig::is_empty")]
    pub tag_schema: TagSchemaConfig,
    /// Safety guards for `memory.retract` and `memory.forget`.
    #[serde(default, skip_serializing_if = "MemoryGuardsConfig::is_default")]
    pub guards: MemoryGuardsConfig,
    /// Policy for degraded / collapsed-whitespace text detected on write.
    #[serde(default, skip_serializing_if = "DegradedTextPolicyConfig::is_default")]
    pub degraded_text_policy: DegradedTextPolicyConfig,
    /// Opt-in autonomous background memory upkeep configuration.
    #[serde(default, skip_serializing_if = "UpkeepConfig::is_default")]
    pub upkeep: UpkeepConfig,
}

#[derive(Debug, Deserialize)]
struct MemoryConfigWire {
    pub backend: MemoryBackendKind,
    #[serde(default)]
    pub root: Option<String>,
    #[serde(default)]
    pub headwater_root: Option<String>,
    #[serde(default)]
    pub okf_root: Option<String>,
    #[serde(default = "default_memory_collection")]
    pub collection: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub collections: BTreeMap<String, CollectionConfig>,
    #[serde(default)]
    pub collections_discovery: CollectionsDiscoveryConfig,
    #[serde(default)]
    pub project: Option<String>,
    #[serde(default)]
    pub qdrant_url: Option<String>,
    #[serde(default)]
    pub qdrant_rest_url: Option<String>,
    #[serde(default)]
    pub qdrant_fallback_url: Option<String>,
    #[serde(default)]
    pub qdrant_fallback_rest_url: Option<String>,
    #[serde(default)]
    pub qdrant_api_key_env: Option<String>,
    #[serde(default)]
    pub qdrant_api_key_file: Option<String>,
    #[serde(default)]
    pub qdrant_no_proxy: bool,
    #[serde(default = "default_local_rerank_enabled")]
    pub local_rerank_enabled: bool,
    #[serde(default)]
    pub hyde_enabled: bool,
    #[serde(default)]
    pub multi_query_enabled: bool,
    #[serde(default)]
    pub debate_enabled: bool,
    #[serde(default)]
    pub llm_consolidation_enabled: bool,
    #[serde(default)]
    pub rerank: bool,
    #[serde(default)]
    pub rerank_candidates: usize,
    #[serde(default)]
    pub semantic_cache: SemanticCacheConfig,
    #[serde(default = "default_track_access")]
    pub track_access: bool,
    #[serde(default = "default_track_savings")]
    pub track_savings: bool,
    #[serde(default)]
    pub require_user_id: bool,
    #[serde(default)]
    pub require_tags_prefix: Vec<String>,
    #[serde(default)]
    pub projects: BTreeMap<String, IsolationPolicy>,
    #[serde(default)]
    pub tag_schema: TagSchemaConfig,
    #[serde(default)]
    pub guards: MemoryGuardsConfig,
    #[serde(default)]
    pub degraded_text_policy: DegradedTextPolicyConfig,
    #[serde(default)]
    pub upkeep: UpkeepConfig,
}

impl<'de> Deserialize<'de> for MemoryConfig {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let wire = MemoryConfigWire::deserialize(deserializer)?;
        if wire.okf_root.is_some() {
            warn_legacy_okf_root_once();
        }
        let root = wire
            .root
            .or(wire.headwater_root)
            .or(wire.okf_root)
            .ok_or_else(|| serde::de::Error::missing_field("root"))?;
        Ok(Self {
            backend: wire.backend,
            root,
            collection: wire.collection,
            collections: wire.collections,
            collections_discovery: wire.collections_discovery,
            project: wire.project,
            qdrant_url: wire.qdrant_url,
            qdrant_rest_url: wire.qdrant_rest_url,
            qdrant_fallback_url: wire.qdrant_fallback_url,
            qdrant_fallback_rest_url: wire.qdrant_fallback_rest_url,
            qdrant_api_key_env: wire.qdrant_api_key_env,
            qdrant_api_key_file: wire.qdrant_api_key_file,
            qdrant_no_proxy: wire.qdrant_no_proxy,
            local_rerank_enabled: wire.local_rerank_enabled,
            hyde_enabled: wire.hyde_enabled,
            multi_query_enabled: wire.multi_query_enabled,
            debate_enabled: wire.debate_enabled,
            llm_consolidation_enabled: wire.llm_consolidation_enabled,
            rerank: wire.rerank,
            rerank_candidates: wire.rerank_candidates,
            semantic_cache: wire.semantic_cache,
            track_access: wire.track_access,
            track_savings: wire.track_savings,
            require_user_id: wire.require_user_id,
            require_tags_prefix: wire.require_tags_prefix,
            projects: wire.projects,
            tag_schema: wire.tag_schema,
            guards: wire.guards,
            degraded_text_policy: wire.degraded_text_policy,
            upkeep: wire.upkeep,
        })
    }
}

static LEGACY_OKF_ROOT_WARNING: Once = Once::new();

fn warn_legacy_okf_root_once() {
    LEGACY_OKF_ROOT_WARNING.call_once(|| {
        eprintln!(
            "warning: [memory].okf_root is deprecated; use [memory].headwater_root or [memory].root"
        );
    });
}

impl MemoryConfig {
    /// Resolve the default collection first, followed by the allowlist in name order.
    pub fn resolved_collections(&self) -> Result<Vec<ResolvedCollectionConfig>, String> {
        for name in std::iter::once(&self.collection).chain(self.collections.keys()) {
            if name.is_empty() || name.trim() != name {
                return Err(format!(
                    "invalid memory collection name {name:?}: use a non-empty name without leading or trailing whitespace"
                ));
            }
        }

        let default = self
            .collections
            .get(&self.collection)
            .cloned()
            .unwrap_or_default();
        let top_level_isolation = IsolationPolicy {
            require_user_id: self.require_user_id,
            require_tags_prefix: self.require_tags_prefix.clone(),
            tag_schema: self.tag_schema.clone(),
        };
        top_level_isolation.validate(&format!("memory ({})", self.collection))?;
        for (project_name, policy) in &self.projects {
            if project_name.is_empty() || project_name.trim() != project_name {
                return Err(format!(
                    "invalid memory project name {project_name:?}: use a non-empty name without leading or trailing whitespace"
                ));
            }
            policy.validate(&format!("memory.projects.{project_name}"))?;
        }
        let default_collection_isolation = default.isolation_policy();
        default_collection_isolation
            .validate(&format!("memory.collections.{}", self.collection))?;
        for (project_name, policy) in &default.projects {
            if project_name.is_empty() || project_name.trim() != project_name {
                return Err(format!(
                    "invalid project name {project_name:?} in memory.collections.{}: use a non-empty name without leading or trailing whitespace",
                    self.collection
                ));
            }
            policy.validate(&format!(
                "memory.collections.{}.projects.{project_name}",
                self.collection
            ))?;
        }
        let mut default_project_isolations = self.projects.clone();
        for (project_name, policy) in &default.projects {
            default_project_isolations
                .entry(project_name.clone())
                .and_modify(|existing| *existing = existing.merged_with(policy))
                .or_insert_with(|| policy.clone());
        }
        let mut resolved = vec![ResolvedCollectionConfig {
            name: self.collection.clone(),
            default_project: default.project.or_else(|| self.project.clone()),
            root: Some(default.root.unwrap_or_else(|| self.root.clone())),
            access: default.access,
            isolation: top_level_isolation.merged_with(&default_collection_isolation),
            project_isolations: default_project_isolations,
        }];
        for (name, config) in &self.collections {
            if name == &self.collection {
                continue;
            }
            if config
                .root
                .as_deref()
                .is_some_and(|root| root.trim().is_empty())
                || (config.root.is_none() && self.backend != MemoryBackendKind::Qdrant)
            {
                return Err(format!(
                    "memory collection {name:?} requires an explicit, non-empty local root"
                ));
            }
            let collection_isolation = config.isolation_policy();
            collection_isolation.validate(&format!("memory.collections.{name}"))?;
            for (project_name, policy) in &config.projects {
                if project_name.is_empty() || project_name.trim() != project_name {
                    return Err(format!(
                        "invalid project name {project_name:?} in memory.collections.{name}: use a non-empty name without leading or trailing whitespace"
                    ));
                }
                policy.validate(&format!(
                    "memory.collections.{name}.projects.{project_name}"
                ))?;
            }
            resolved.push(ResolvedCollectionConfig {
                name: name.clone(),
                default_project: config.project.clone(),
                root: config.root.clone(),
                access: config.access,
                isolation: IsolationPolicy {
                    require_user_id: collection_isolation.require_user_id,
                    require_tags_prefix: collection_isolation.require_tags_prefix,
                    tag_schema: self
                        .tag_schema
                        .merged_with(&collection_isolation.tag_schema),
                },
                project_isolations: config.projects.clone(),
            });
        }
        if self.collections_discovery.enabled {
            if self.backend != MemoryBackendKind::Qdrant {
                return Err(
                    "memory.collections_discovery is only supported for the qdrant backend"
                        .to_string(),
                );
            }
            for pattern in &self.collections_discovery.exclude {
                if pattern.is_empty() || pattern.trim() != pattern {
                    return Err(format!(
                        "invalid memory.collections_discovery.exclude pattern {pattern:?}: use a non-empty pattern without leading or trailing whitespace"
                    ));
                }
            }
        }
        Ok(resolved)
    }

    /// Build the backend settings for one resolved collection.
    pub fn for_collection(&self, collection: &ResolvedCollectionConfig) -> Self {
        Self {
            collection: collection.name.clone(),
            project: collection.default_project.clone(),
            root: collection.root.clone().unwrap_or_else(|| {
                if self.backend == MemoryBackendKind::Qdrant && self.resolve_qdrant_url().is_none()
                {
                    self.root.clone()
                } else {
                    String::new()
                }
            }),
            collections: BTreeMap::new(),
            collections_discovery: CollectionsDiscoveryConfig::default(),
            track_access: self.track_access && collection.access == CollectionAccess::ReadWrite,
            require_user_id: collection.isolation.require_user_id,
            require_tags_prefix: collection.isolation.require_tags_prefix.clone(),
            projects: collection.project_isolations.clone(),
            ..self.clone()
        }
    }

    pub fn effective_rerank_candidates(&self) -> usize {
        if self.rerank {
            match self.rerank_candidates {
                0 => DEFAULT_RERANK_CANDIDATES,
                candidates => candidates,
            }
        } else {
            0
        }
    }

    /// An explicit non-empty endpoint selects remote Qdrant; an explicit empty string
    /// (`qdrant_url = ""`) explicitly selects embedded Edge, overriding ambient `QDRANT_URL`.
    /// When unset (`None`), ambient `QDRANT_URL` is consulted and otherwise Qdrant runs embedded.
    pub fn resolve_qdrant_url(&self) -> Option<String> {
        match self.qdrant_url.as_deref() {
            Some(raw) => {
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    Some(trimmed.to_string())
                }
            }
            None => env::var("QDRANT_URL")
                .ok()
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty()),
        }
    }

    /// Directory to scope `SessionLaneLock` files under, or `None` to fall back to the
    /// user cache directory when the root is empty or relative for remote Qdrant.
    pub fn lane_lock_root(&self) -> Option<PathBuf> {
        let trimmed = self.root.trim();
        if trimmed.is_empty() {
            return None;
        }
        let path = PathBuf::from(trimmed);
        match self.backend {
            MemoryBackendKind::SqliteVec => {
                let is_sqlite_file = path
                    .extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| matches!(ext, "db" | "sqlite" | "sqlite3"));
                if is_sqlite_file {
                    path.parent()
                        .filter(|parent| !parent.as_os_str().is_empty())
                        .map(Path::to_path_buf)
                } else {
                    Some(path)
                }
            }
            MemoryBackendKind::Qdrant if self.resolve_qdrant_url().is_some() => {
                path.is_absolute().then_some(path)
            }
            _ => Some(path),
        }
    }

    /// Resolve the configured Qdrant API key without logging or exposing the secret.
    ///
    /// Precedence is:
    /// 1. the environment variable named by `qdrant_api_key_env`, when present and non-empty;
    /// 2. the file named by `qdrant_api_key_file`, supporting either a plain key file or an
    ///    env-style file containing the configured variable name.
    pub fn resolve_qdrant_api_key(&self) -> Option<String> {
        resolve_qdrant_api_key_from(
            self.qdrant_api_key_env.as_deref(),
            self.qdrant_api_key_file.as_deref(),
            |name| env::var(name).ok(),
            env::home_dir,
        )
    }
}

fn resolve_qdrant_api_key_from<E, H>(
    env_name: Option<&str>,
    file: Option<&str>,
    getenv: E,
    home_dir: H,
) -> Option<String>
where
    E: Fn(&str) -> Option<String>,
    H: Fn() -> Option<PathBuf>,
{
    let env_name = env_name.and_then(non_empty_trimmed);
    if let Some(env_name) = env_name
        && let Some(value) = getenv(env_name).filter(|value| !value.is_empty())
    {
        return Some(value);
    }

    let path = file
        .and_then(non_empty_trimmed)
        .and_then(|path| expand_qdrant_api_key_path(path, home_dir))?;
    let contents = fs::read_to_string(path).ok()?;
    qdrant_api_key_from_file_contents(&contents, env_name)
}

fn non_empty_trimmed(value: &str) -> Option<&str> {
    let trimmed = value.trim();
    (!trimmed.is_empty()).then_some(trimmed)
}

fn expand_qdrant_api_key_path<H>(path: &str, home_dir: H) -> Option<PathBuf>
where
    H: Fn() -> Option<PathBuf>,
{
    if path == "~" || path == "$HOME" {
        return home_dir();
    }
    if let Some(rest) = path.strip_prefix("~/") {
        return home_dir().map(|home| home.join(rest));
    }
    if let Some(rest) = path.strip_prefix("$HOME/") {
        return home_dir().map(|home| home.join(rest));
    }
    Some(PathBuf::from(path))
}

fn qdrant_api_key_from_file_contents(contents: &str, env_name: Option<&str>) -> Option<String> {
    if let Some(env_name) = env_name {
        for line in contents.lines() {
            if let Some((name, value)) = parse_env_assignment(line)
                && name == env_name
            {
                return clean_file_api_key_value(value);
            }
        }
    }

    let mut non_empty_lines = contents
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'));
    let first = non_empty_lines.next()?;
    if non_empty_lines.next().is_some() {
        return None;
    }
    if let Some((_, value)) = parse_env_assignment(first) {
        if env_name.is_none() {
            clean_file_api_key_value(value)
        } else {
            None
        }
    } else {
        clean_file_api_key_value(first)
    }
}

fn parse_env_assignment(line: &str) -> Option<(&str, &str)> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return None;
    }
    let assignment = if let Some(rest) = trimmed.strip_prefix("export") {
        if rest.chars().next().is_some_and(char::is_whitespace) {
            rest.trim_start()
        } else {
            trimmed
        }
    } else {
        trimmed
    };
    let (name, value) = assignment.split_once('=')?;
    let name = name.trim();
    (!name.is_empty()).then_some((name, value))
}

fn clean_file_api_key_value(value: &str) -> Option<String> {
    let trimmed = value.trim();
    let unquoted = trimmed
        .strip_prefix('"')
        .and_then(|value| value.strip_suffix('"'))
        .or_else(|| {
            trimmed
                .strip_prefix('\'')
                .and_then(|value| value.strip_suffix('\''))
        })
        .unwrap_or(trimmed)
        .trim();
    (!unquoted.is_empty()).then(|| unquoted.to_string())
}

/// Settings for the semantic query cache (see `aquifer::SemanticCache`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SemanticCacheConfig {
    /// Enable caching of vector-backend `find` results by query-embedding similarity.
    #[serde(default)]
    pub enabled: bool,
    /// Maximum cached queries (LRU eviction).
    #[serde(default = "default_cache_capacity")]
    pub capacity: usize,
    /// Cosine threshold above which a prior query counts as a cache hit.
    #[serde(default = "default_cache_min_similarity")]
    pub min_similarity: f32,
    /// Optional time-to-live for cache entries, in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttl_seconds: Option<u64>,
}

impl Default for SemanticCacheConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            capacity: default_cache_capacity(),
            min_similarity: default_cache_min_similarity(),
            ttl_seconds: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct AgentBinding {
    pub role: Role,
    pub agent: String,
    pub model: Option<String>,
    #[serde(default)]
    pub command: Option<String>,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub timeout_seconds: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
pub struct CoordinationConfig {
    #[serde(default)]
    pub router_enabled: bool,
    #[serde(default)]
    pub quotas: Vec<ResourceQuotaConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub concurrency_limit: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_retries: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry_backoff_millis: Option<u64>,
    #[serde(default)]
    pub verifiers: Vec<VerifierCommandConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub topology: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spawn_registry_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_concurrent_spawns: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spawn_max_lifetime_seconds: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spawn_shutdown_grace_millis: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
pub struct ResourceQuotaConfig {
    #[serde(default)]
    pub agent_id: Option<String>,
    #[serde(default)]
    pub user_id: Option<String>,
    #[serde(default)]
    pub max_prompt_tokens: Option<u64>,
    #[serde(default)]
    pub max_requests_per_minute: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
pub struct VerifierCommandConfig {
    pub name: String,
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
}

/// ACC (Agent Cognitive Compressor) control-plane settings, read by the CLI `memory commit`
/// command and the MCP `memory.commit` tool. All fields have sensible defaults, so the block
/// is optional in `artesian.toml`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AccConfig {
    /// Token budget for the committed state (the saturation bound).
    #[serde(default = "default_acc_budget_tokens")]
    pub budget_tokens: usize,
    /// How many recall candidates to pull per cycle.
    #[serde(default = "default_acc_recall_limit")]
    pub recall_limit: usize,
    /// Minimum candidate score to qualify (recall-store-relative scale).
    #[serde(default = "default_acc_min_score")]
    pub min_score: f32,
    /// Token-overlap at or above which a candidate is rejected as redundant.
    #[serde(default = "default_acc_redundancy_threshold")]
    pub redundancy_threshold: f32,
    /// Compress an admitted candidate to fit remaining headroom instead of rejecting it.
    #[serde(default = "default_acc_compress_on_saturation")]
    pub compress_on_saturation: bool,
    /// Optional LLM judge-eval gate (drift / hallucination scoring). Requires a build with the
    /// `llm` feature; otherwise the deterministic gate is used and this is ignored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub judge: Option<AccLlmConfig>,
    /// Optional LLM compressor. Requires the `llm` feature; otherwise the extractive
    /// compressor is used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compressor: Option<AccLlmConfig>,
}

impl Default for AccConfig {
    fn default() -> Self {
        Self {
            budget_tokens: default_acc_budget_tokens(),
            recall_limit: default_acc_recall_limit(),
            min_score: default_acc_min_score(),
            redundancy_threshold: default_acc_redundancy_threshold(),
            compress_on_saturation: default_acc_compress_on_saturation(),
            judge: None,
            compressor: None,
        }
    }
}

/// LLM endpoint config for the ACC judge gate or compressor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct AccLlmConfig {
    /// `openai` (OpenAI-compatible `/chat/completions`) or `command` (agent CLI subprocess).
    pub provider: String,
    /// API root including the version segment, e.g. `http://localhost:11434/v1` (Ollama).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Name of an environment variable holding the bearer API key (the key is never stored).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key_env: Option<String>,
    /// For `provider = "command"`: the executable to run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command: Option<String>,
    /// For `provider = "command"`: its arguments ({prompt}/{system} placeholders supported).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub args: Vec<String>,
}

/// Top-level per-project configuration (`[projects.<name>]`), separate from
/// `[memory.projects.<name>]` (`IsolationPolicy`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProjectConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tracker: Option<TrackerConfig>,
}

/// Fallback mode when no external tracker pattern matches a bare local task ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
#[serde(rename_all = "snake_case")]
pub enum TrackerFallback {
    #[default]
    HeadraceMarkdown,
    None,
}

/// Secondary tracker pattern rule declared under `[projects.<name>.tracker.secondary_trackers]`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SecondaryTrackerConfig {
    pub provider: String,
    #[serde(default)]
    pub key_patterns: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_origins: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url_template: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pr_url_template: Option<String>,
}

/// Per-project tracker configuration (`[projects.<name>.tracker]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TrackerConfig {
    pub provider: String,
    #[serde(default)]
    pub key_patterns: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_origins: Vec<String>,
    /// Permit `http://127.0.0.1[:port]`, `http://localhost[:port]`, or `http://[::1][:port]` ONLY.
    /// Defaults to `false` (never general plaintext `http://`).
    #[serde(default)]
    pub allow_loopback_http: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url_template: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pr_url_template: Option<String>,
    #[serde(default)]
    pub fallback: TrackerFallback,
    #[serde(default = "default_true")]
    pub auto_parse: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub obsidian_base_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_tasks_root: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub secondary_trackers: Vec<SecondaryTrackerConfig>,
}

impl TrackerConfig {
    /// Validate provider name, regexes, non-overlapping patterns, and final parsed URLs
    /// for `base_url`, `allowed_origins[]`, `obsidian_base_url`, and synthetic template renders.
    pub fn validate(&self, context: &str) -> Result<(), String> {
        validate_tracker_provider(&self.provider, context)?;

        // Collect all (label, provider, pattern_str, compiled_regex) to check validity & overlap.
        let mut compiled: Vec<(String, String, String, regex::Regex)> = Vec::new();
        for raw in &self.key_patterns {
            let re = regex::Regex::new(raw)
                .map_err(|e| format!("invalid key_pattern {raw:?} in {context}: {e}"))?;
            compiled.push((
                context.to_string(),
                self.provider.to_ascii_lowercase(),
                raw.clone(),
                re,
            ));
        }

        let mut origins = self.allowed_origins.clone();
        for (idx, origin) in self.allowed_origins.iter().enumerate() {
            validate_config_url(
                origin,
                &format!("{context}.allowed_origins[{idx}]"),
                &[],
                self.allow_loopback_http,
                false,
            )?;
        }
        if let Some(ref base) = self.base_url {
            let parsed_base = validate_config_url(
                base,
                &format!("{context}.base_url"),
                &[],
                self.allow_loopback_http,
                false,
            )?;
            let origin = format_origin(&parsed_base)?;
            if !origins
                .iter()
                .any(|o| parse_origin(o).ok().as_deref() == Some(origin.as_str()))
            {
                origins.push(origin);
            }
        }
        if let Some(ref obs_base) = self.obsidian_base_url {
            validate_config_url(
                obs_base,
                &format!("{context}.obsidian_base_url"),
                &[],
                self.allow_loopback_http,
                true,
            )?;
        }

        validate_synthetic_templates(
            &self.provider,
            self.base_url.as_deref(),
            self.url_template.as_deref(),
            self.pr_url_template.as_deref(),
            &origins,
            self.allow_loopback_http,
            context,
        )?;

        for (idx, sec) in self.secondary_trackers.iter().enumerate() {
            let sec_ctx = format!("{context}.secondary_trackers[{idx}]");
            validate_tracker_provider(&sec.provider, &sec_ctx)?;
            let mut sec_origins = sec.allowed_origins.clone();
            for (oidx, origin) in sec.allowed_origins.iter().enumerate() {
                validate_config_url(
                    origin,
                    &format!("{sec_ctx}.allowed_origins[{oidx}]"),
                    &[],
                    self.allow_loopback_http,
                    false,
                )?;
            }
            if let Some(ref base) = sec.base_url {
                let parsed_base = validate_config_url(
                    base,
                    &format!("{sec_ctx}.base_url"),
                    &[],
                    self.allow_loopback_http,
                    false,
                )?;
                let origin = format_origin(&parsed_base)?;
                if !sec_origins
                    .iter()
                    .any(|o| parse_origin(o).ok().as_deref() == Some(origin.as_str()))
                {
                    sec_origins.push(origin);
                }
            }
            if sec.url_template.is_some() || sec.pr_url_template.is_some() || sec.base_url.is_some()
            {
                validate_synthetic_templates(
                    &sec.provider,
                    sec.base_url.as_deref(),
                    sec.url_template.as_deref(),
                    sec.pr_url_template.as_deref(),
                    &sec_origins,
                    self.allow_loopback_http,
                    &sec_ctx,
                )?;
            }
            for raw in &sec.key_patterns {
                let re = regex::Regex::new(raw)
                    .map_err(|e| format!("invalid key_pattern {raw:?} in {sec_ctx}: {e}"))?;
                compiled.push((
                    sec_ctx.clone(),
                    sec.provider.to_ascii_lowercase(),
                    raw.clone(),
                    re,
                ));
            }
        }

        // Check duplicate / overlapping key_patterns within the same project.
        let mut witnesses_per_pattern: Vec<Vec<String>> = compiled
            .iter()
            .map(|(_, _, raw, re)| generate_pattern_witnesses(raw, re))
            .collect();
        // Add every pattern's witnesses into the shared probe pool for cross-testing.
        let all_witnesses: Vec<String> = witnesses_per_pattern
            .iter()
            .flat_map(|ws| ws.iter().cloned())
            .collect();
        for (i, (ctx_i, prov_i, raw_i, re_i)) in compiled.iter().enumerate() {
            for (_j, (ctx_j, prov_j, raw_j, re_j)) in compiled.iter().enumerate().skip(i + 1) {
                if raw_i == raw_j {
                    return Err(format!(
                        "overlapping tracker key_pattern {raw_i:?} duplicated between {ctx_i} ({prov_i}) and {ctx_j} ({prov_j})"
                    ));
                }
                if let Some(witness) = all_witnesses
                    .iter()
                    .find(|w| re_i.is_match(w) && re_j.is_match(w))
                {
                    return Err(format!(
                        "overlapping tracker key_patterns {raw_i:?} ({ctx_i}/{prov_i}) and {raw_j:?} ({ctx_j}/{prov_j}) both match {witness:?}"
                    ));
                }
            }
            let _ = &mut witnesses_per_pattern[i];
        }

        Ok(())
    }
}

fn validate_tracker_provider(provider: &str, context: &str) -> Result<(), String> {
    let trimmed = provider.trim();
    if trimmed.is_empty() || trimmed != provider {
        return Err(format!(
            "invalid tracker provider {provider:?} in {context}: must be non-empty without surrounding whitespace"
        ));
    }
    let lower = trimmed.to_ascii_lowercase();
    let re = regex::Regex::new(r"^[a-z0-9]+(?:-[a-z0-9]+)*$").expect("valid provider regex");
    if !re.is_match(&lower) {
        return Err(format!(
            "invalid tracker provider {provider:?} in {context}: use lowercase letters, digits, and single hyphens"
        ));
    }
    Ok(())
}

/// Format a URL safely for diagnostics and logs without disclosing userinfo,
/// credentials, query parameters, fragments, or raw unparseable input.
///
/// Valid `http`/`https` URLs render as `{scheme}://{host}` or
/// `{scheme}://{host}:{port}`. Everything else renders as `"<invalid-url>"`.
pub fn sanitize_url_for_display(raw: &str) -> String {
    let Ok(parsed) = url::Url::parse(raw.trim()) else {
        return "<invalid-url>".to_string();
    };
    if !matches!(parsed.scheme(), "http" | "https") {
        return "<invalid-url>".to_string();
    }
    let Some(host) = parsed.host_str() else {
        return "<invalid-url>".to_string();
    };
    if host.is_empty() {
        return "<invalid-url>".to_string();
    }
    let formatted_host = if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]")
    } else {
        host.to_ascii_lowercase()
    };
    match parsed.port() {
        Some(port) => format!("{}://{formatted_host}:{port}", parsed.scheme()),
        None => format!("{}://{formatted_host}", parsed.scheme()),
    }
}

fn format_origin(url: &url::Url) -> Result<String, String> {
    let safe = sanitize_url_for_display(url.as_str());
    let host = url
        .host_str()
        .ok_or_else(|| format!("URL {safe} missing host"))?
        .to_ascii_lowercase();
    let port = url
        .port_or_known_default()
        .ok_or_else(|| format!("URL {safe} missing port"))?;
    Ok(format!(
        "{}://{host}:{port}",
        url.scheme().to_ascii_lowercase()
    ))
}

fn parse_origin(raw: &str) -> Result<String, String> {
    let safe = sanitize_url_for_display(raw);
    let url = url::Url::parse(raw).map_err(|e| format!("invalid origin URL {safe}: {e}"))?;
    format_origin(&url)
}

fn is_loopback_host(url: &url::Url) -> bool {
    match url.host() {
        Some(url::Host::Domain(domain)) => domain.eq_ignore_ascii_case("localhost"),
        Some(url::Host::Ipv4(ip)) => ip.is_loopback(),
        Some(url::Host::Ipv6(ip)) => ip.is_loopback(),
        None => false,
    }
}

fn validate_config_url(
    raw: &str,
    context: &str,
    allowed_origins: &[String],
    allow_loopback_http: bool,
    obsidian_only: bool,
) -> Result<url::Url, String> {
    let safe = sanitize_url_for_display(raw);
    if raw.is_empty() {
        return Err(format!("invalid URL in {context}: must not be empty"));
    }
    if raw.chars().any(|ch| ch.is_control() || ch == '\\') {
        return Err(format!(
            "invalid URL {safe} in {context}: contains forbidden control character or backslash"
        ));
    }
    let lower = raw.to_ascii_lowercase();
    if lower.contains("%2e%2e")
        || lower.contains("%2f..")
        || lower.contains("..%2f")
        || lower.contains("%5c")
        || lower.contains("%0d")
        || lower.contains("%0a")
        || lower.contains("%00")
    {
        return Err(format!(
            "invalid URL {safe} in {context}: contains forbidden encoded traversal or control sequence"
        ));
    }
    let parsed =
        url::Url::parse(raw).map_err(|e| format!("invalid URL {safe} in {context}: {e}"))?;
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(format!(
            "invalid URL {safe} in {context}: userinfo/credentials are forbidden"
        ));
    }

    match parsed.scheme() {
        "obsidian" => {
            if parsed.host_str() != Some("open") {
                return Err(format!(
                    "invalid obsidian URL {safe} in {context}: only obsidian://open is allowed"
                ));
            }
            if parsed.port().is_some() {
                return Err(format!(
                    "invalid obsidian URL {safe} in {context}: port is forbidden"
                ));
            }
            let path = parsed.path();
            if !path.is_empty() && path != "/" {
                return Err(format!(
                    "invalid obsidian URL {safe} in {context}: path component is forbidden"
                ));
            }
            for (k, v) in parsed.query_pairs() {
                match k.as_ref() {
                    "vault" => {
                        if v.is_empty() || v.contains("..") || v.contains('/') || v.contains('\\') {
                            return Err(format!("invalid obsidian vault parameter in {context}"));
                        }
                    }
                    "file" => {
                        if v.starts_with('/')
                            || v.contains('\\')
                            || v.split('/').any(|seg| seg == "..")
                        {
                            return Err(format!("invalid obsidian file parameter in {context}"));
                        }
                    }
                    "heading" => {
                        if v.chars().any(char::is_control) {
                            return Err(format!("invalid obsidian heading parameter in {context}"));
                        }
                    }
                    other => {
                        return Err(format!(
                            "disallowed obsidian query key {other:?} in {context}; allowed: vault, file, heading"
                        ));
                    }
                }
            }
            Ok(parsed)
        }
        "https" if !obsidian_only => {
            validate_url_path_traversal(&parsed, &safe, context)?;
            if !allowed_origins.is_empty() {
                let origin = format_origin(&parsed)?;
                if !allowed_origins
                    .iter()
                    .any(|o| parse_origin(o).ok().as_deref() == Some(origin.as_str()))
                {
                    return Err(format!(
                        "URL {safe} in {context} origin {origin} is not in allowed_origins"
                    ));
                }
            }
            Ok(parsed)
        }
        "http" if !obsidian_only => {
            if !allow_loopback_http {
                return Err(format!(
                    "plaintext http:// URL {safe} in {context} is forbidden unless allow_loopback_http = true"
                ));
            }
            if !is_loopback_host(&parsed) {
                return Err(format!(
                    "http:// URL {safe} in {context} must target a loopback host (127.0.0.1, localhost, [::1])"
                ));
            }
            validate_url_path_traversal(&parsed, &safe, context)?;
            if !allowed_origins.is_empty() {
                let origin = format_origin(&parsed)?;
                if !allowed_origins
                    .iter()
                    .any(|o| parse_origin(o).ok().as_deref() == Some(origin.as_str()))
                {
                    return Err(format!(
                        "URL {safe} in {context} origin {origin} is not in allowed_origins"
                    ));
                }
            }
            Ok(parsed)
        }
        other => Err(format!(
            "forbidden URL scheme {other:?} in {context}: {safe}"
        )),
    }
}

fn validate_url_path_traversal(parsed: &url::Url, safe: &str, context: &str) -> Result<(), String> {
    if let Some(segments) = parsed.path_segments() {
        for seg in segments {
            let decoded = percent_encoding::percent_decode_str(seg).decode_utf8_lossy();
            if seg == ".." || decoded == ".." || (decoded.contains("..") && decoded.contains('/')) {
                return Err(format!(
                    "invalid URL {safe} in {context}: path traversal segment '..' is forbidden"
                ));
            }
        }
    }
    Ok(())
}

fn validate_synthetic_templates(
    provider: &str,
    base_url: Option<&str>,
    url_template: Option<&str>,
    pr_url_template: Option<&str>,
    allowed_origins: &[String],
    allow_loopback_http: bool,
    context: &str,
) -> Result<(), String> {
    let Some(base) = base_url else {
        if url_template.is_some() || pr_url_template.is_some() {
            return Err(format!(
                "{context}: url_template/pr_url_template requires base_url"
            ));
        }
        return Ok(());
    };
    let is_obs = base.starts_with("obsidian://") || provider.eq_ignore_ascii_case("obs");
    if is_obs {
        if let Some(tmpl) = url_template {
            let rendered = tmpl
                .replace("{base_url}", base)
                .replace("{key}", "projects%2Fsample");
            validate_config_url(
                &rendered,
                &format!("{context}.url_template"),
                allowed_origins,
                allow_loopback_http,
                true,
            )?;
        }
        return Ok(());
    }

    if let Some(tmpl) = url_template {
        let rendered = tmpl
            .replace("{base_url}", base)
            .replace("{key}", "SAMPLE-1")
            .replace("{owner}", "owner")
            .replace("{repo}", "repo")
            .replace("{number}", "1");
        validate_config_url(
            &rendered,
            &format!("{context}.url_template"),
            allowed_origins,
            allow_loopback_http,
            false,
        )?;
    }
    if let Some(tmpl) = pr_url_template {
        let rendered = tmpl
            .replace("{base_url}", base)
            .replace("{key}", "SAMPLE-1")
            .replace("{owner}", "owner")
            .replace("{repo}", "repo")
            .replace("{number}", "1");
        validate_config_url(
            &rendered,
            &format!("{context}.pr_url_template"),
            allowed_origins,
            allow_loopback_http,
            false,
        )?;
    }
    Ok(())
}

/// Generate candidate witness strings from a tracker key regex so pairwise overlap checks
/// catch common collisions like `^BOT-\d+$` vs `^(BOT|GRO)-\d+$`, `^OKDWH-\d+$` vs
/// `^OK[A-Z]+-\d+$`, and `^T-\d+$` vs `^T-\d{3}$`.
fn generate_pattern_witnesses(raw: &str, re: &regex::Regex) -> Vec<String> {
    let mut candidates = vec![
        "OKDWH-1".to_string(),
        "OKDWH-123".to_string(),
        "DPT-1".to_string(),
        "BOT-1".to_string(),
        "GRO-1".to_string(),
        "ENG-1".to_string(),
        "BOARD-1".to_string(),
        "T-1".to_string(),
        "T-001".to_string(),
        "T-123".to_string(),
        "ABC-1".to_string(),
        "owner/repo#1".to_string(),
        "owner/repo#123".to_string(),
    ];

    // Extract simple literal prefix / alternation tokens before `-` or `#`.
    let core = raw.trim_start_matches('^').trim_end_matches('$');
    if let Some((prefix_part, _)) = core.split_once('-') {
        let cleaned = prefix_part.trim_start_matches('(').trim_end_matches(')');
        for alt in cleaned.split('|') {
            let trimmed = alt.trim();
            if !trimmed.is_empty()
                && trimmed
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_')
            {
                candidates.push(format!("{trimmed}-1"));
                candidates.push(format!("{trimmed}-001"));
                candidates.push(format!("{trimmed}-123"));
            }
        }
    }
    if let Some((repo_part, _)) = core.split_once('#') {
        candidates.push(format!("{repo_part}#1"));
    }

    candidates.into_iter().filter(|c| re.is_match(c)).collect()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ArtesianConfig {
    pub mode: Mode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plugin_toolset: Option<PluginToolset>,
    pub memory: MemoryConfig,
    pub agents: Vec<AgentBinding>,
    #[serde(default)]
    pub coordination: CoordinationConfig,
    #[serde(default)]
    pub acc: AccConfig,
    /// Optional top-level per-project configuration (`[projects.<name>.tracker]`).
    /// Deliberately separate from `[memory.projects.<name>]` (`IsolationPolicy`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub projects: BTreeMap<String, ProjectConfig>,
    /// When `true`, the Claude `PreCompact` hook spawns an offline dream consolidation
    /// pass **after** the synchronous session checkpoint completes and returns.  The
    /// dream runs fully detached (fire-and-forget) so it never delays the compaction or
    /// the hook's prompt return.  Default `false` because the dream is heavy and may
    /// consume LLM tokens.
    ///
    /// Can also be enabled per-invocation via the `ARTESIAN_DREAM_ON_COMPACT=1` env var
    /// without changing the config file.
    #[serde(default)]
    pub dream_on_compact: bool,
    /// When `true`, the `Stop` hook may emit a single continuation nudge if a high-signal
    /// turn ended with no memory write. Default `false`; can also be enabled via
    /// `ARTESIAN_STOP_MEMORY_NUDGE=1`.
    #[serde(default)]
    pub stop_memory_nudge: bool,
}

impl ArtesianConfig {
    pub fn memory_files(root: impl Into<String>, agents: Vec<AgentBinding>) -> Self {
        Self {
            mode: Mode::Memory,
            plugin_toolset: None,
            memory: MemoryConfig {
                backend: MemoryBackendKind::Files,
                root: root.into(),
                collection: default_memory_collection(),
                collections: BTreeMap::new(),
                collections_discovery: CollectionsDiscoveryConfig::default(),
                project: None,
                qdrant_url: None,
                qdrant_rest_url: None,
                qdrant_fallback_url: None,
                qdrant_fallback_rest_url: None,
                qdrant_api_key_env: None,
                qdrant_api_key_file: None,
                qdrant_no_proxy: false,
                local_rerank_enabled: default_local_rerank_enabled(),
                hyde_enabled: false,
                multi_query_enabled: false,
                debate_enabled: false,
                llm_consolidation_enabled: false,
                rerank: false,
                rerank_candidates: 0,
                semantic_cache: SemanticCacheConfig::default(),
                track_access: default_track_access(),
                track_savings: default_track_savings(),
                require_user_id: false,
                require_tags_prefix: Vec::new(),
                projects: BTreeMap::new(),
                tag_schema: TagSchemaConfig::default(),
                guards: MemoryGuardsConfig::default(),
                degraded_text_policy: DegradedTextPolicyConfig::default(),
                upkeep: UpkeepConfig::default(),
            },
            agents,
            coordination: CoordinationConfig::default(),
            acc: AccConfig::default(),
            projects: BTreeMap::new(),
            dream_on_compact: false,
            stop_memory_nudge: false,
        }
    }

    /// Validate top-level `[projects.<name>.tracker]` entries (regexes, overlaps, final URLs).
    pub fn validate_projects(&self) -> Result<(), String> {
        for (project_name, project_cfg) in &self.projects {
            if project_name.is_empty() || project_name.trim() != project_name {
                return Err(format!(
                    "invalid project name {project_name:?} in [projects]: use a non-empty name without surrounding whitespace"
                ));
            }
            if let Some(ref tracker) = project_cfg.tracker {
                tracker.validate(&format!("projects.{project_name}.tracker"))?;
            }
        }
        Ok(())
    }

    /// Parse TOML and validate `[projects.<name>.tracker]` and `[memory]` collections.
    pub fn from_toml_validated(input: &str) -> Result<Self, String> {
        let config = Self::from_toml(input).map_err(|e| e.to_string())?;
        config.memory.resolved_collections()?;
        config.validate_projects()?;
        Ok(config)
    }

    pub fn from_toml(input: &str) -> Result<Self, toml::de::Error> {
        toml::from_str(input)
    }

    pub fn to_toml(&self) -> Result<String, toml::ser::Error> {
        toml::to_string_pretty(self)
    }
}

fn default_memory_collection() -> String {
    "artesian-memory".to_string()
}

fn default_local_rerank_enabled() -> bool {
    true
}

fn default_acc_budget_tokens() -> usize {
    2048
}

fn default_acc_recall_limit() -> usize {
    16
}

fn default_acc_min_score() -> f32 {
    0.2
}

fn default_acc_redundancy_threshold() -> f32 {
    0.8
}

fn default_acc_compress_on_saturation() -> bool {
    true
}

fn default_cache_capacity() -> usize {
    256
}

fn default_cache_min_similarity() -> f32 {
    0.95
}

fn default_track_access() -> bool {
    true
}

fn default_track_savings() -> bool {
    true
}

#[cfg(test)]
mod tests {
    use super::{
        ArtesianConfig, CollectionAccess, CollectionConfig, CollectionsDiscoveryConfig,
        DEFAULT_DISCOVERY_REFRESH_INTERVAL_SECS, MemoryBackendKind, PluginToolset, parse_origin,
        resolve_qdrant_api_key_from, sanitize_url_for_display, validate_config_url,
    };
    use std::{
        fs,
        path::PathBuf,
        time::{SystemTime, UNIX_EPOCH},
    };

    #[test]
    fn legacy_memory_config_has_only_an_implicit_default_collection() {
        let config = ArtesianConfig::from_toml(
            "mode = 'memory'\nagents = []\n[memory]\nbackend = 'files'\nroot = 'memory'",
        )
        .unwrap();
        assert!(config.memory.collections.is_empty());
        assert!(!config.to_toml().unwrap().contains("[memory.collections"));
        let entries = config.memory.resolved_collections().unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].name, "artesian-memory");
        assert_eq!(entries[0].access, CollectionAccess::ReadWrite);
    }

    #[test]
    fn resolves_collection_overrides_without_inheriting_secondary_defaults() {
        let config = ArtesianConfig::from_toml(
            r#"
mode = "memory"
agents = []
[memory]
backend = "qdrant"
collection = "personal"
project = "main-project"
root = "main-root"
[memory.collections.personal]
root = "overridden-root"
access = "read-only"
[memory.collections.homelab]
access = "read-only"
[memory.collections.bots]
project = "shared"
"#,
        )
        .unwrap();
        let memory = &config.memory;
        let entries = memory.resolved_collections().unwrap();
        assert_eq!(
            entries
                .iter()
                .map(|entry| entry.name.as_str())
                .collect::<Vec<_>>(),
            ["personal", "bots", "homelab"]
        );
        assert_eq!(entries[0].default_project.as_deref(), Some("main-project"));
        assert_eq!(entries[0].root.as_deref(), Some("overridden-root"));
        assert_eq!(entries[1].default_project.as_deref(), Some("shared"));
        assert_eq!(entries[1].root, None);
        assert_eq!(entries[2].default_project, None);
        assert_eq!(entries[2].root, None);
        assert!(!memory.for_collection(&entries[0]).track_access);
        assert!(memory.for_collection(&entries[1]).track_access);
        let read_only = memory.for_collection(&entries[2]);
        assert!(!read_only.track_access);
        assert!(read_only.collections.is_empty());
        // Embedded Qdrant (no qdrant_url) shares the configured local root across collections.
        assert_eq!(read_only.root, "main-root");

        let mut remote = memory.clone();
        remote.qdrant_url = Some("http://127.0.0.1:6334".to_string());
        assert!(remote.for_collection(&entries[2]).root.is_empty());
        assert_eq!(
            ArtesianConfig::from_toml(&config.to_toml().unwrap())
                .unwrap()
                .memory,
            *memory
        );
    }

    #[test]
    fn rejects_blank_or_padded_names_and_missing_local_roots() {
        let mut memory = ArtesianConfig::memory_files("default", Vec::new()).memory;
        for name in ["", " ", " padded", "padded "] {
            memory
                .collections
                .insert(name.into(), CollectionConfig::default());
            assert!(
                memory
                    .resolved_collections()
                    .unwrap_err()
                    .contains("invalid memory collection name")
            );
            memory.collections.clear();
        }
        let default = std::mem::replace(&mut memory.collection, "   ".into());
        assert!(
            memory
                .resolved_collections()
                .unwrap_err()
                .contains("invalid memory collection name")
        );
        memory.collection = default;
        memory
            .collections
            .insert("secondary".into(), CollectionConfig::default());
        for backend in [
            MemoryBackendKind::Files,
            MemoryBackendKind::Okf,
            MemoryBackendKind::SqliteVec,
        ] {
            memory.backend = backend;
            let error = memory.resolved_collections().unwrap_err();
            assert!(
                error.contains("secondary") && error.contains("root"),
                "{error}"
            );
        }
    }

    #[test]
    fn plugin_toolset_round_trips_in_toml_and_is_omitted_when_unset() {
        let mut config = ArtesianConfig::memory_files("memory", Vec::new());
        let unset = config.to_toml().unwrap();
        assert!(!unset.contains("plugin_toolset"));
        assert!(!unset.contains("collections_discovery"));
        assert_eq!(
            ArtesianConfig::from_toml(&unset).unwrap().plugin_toolset,
            None
        );
        for (name, toolset) in [
            ("minimal", PluginToolset::Minimal),
            ("core", PluginToolset::Core),
            ("memory", PluginToolset::Memory),
            ("full", PluginToolset::Full),
        ] {
            config.plugin_toolset = Some(toolset);
            let serialized = config.to_toml().unwrap();
            assert!(
                serialized
                    .lines()
                    .any(|line| line == format!("plugin_toolset = \"{name}\""))
            );
            assert_eq!(ArtesianConfig::from_toml(&serialized).unwrap(), config);
        }
    }

    #[test]
    fn qdrant_api_key_reads_plain_file_with_tilde_and_trims_quotes() {
        let home = temp_dir("artesian-core-qdrant-home");
        fs::create_dir_all(&home).expect("create home");
        fs::write(home.join("plain.key"), "  \"plain-file-key\" \n").expect("write key");

        let key = resolve_qdrant_api_key_from(
            Some("QDRANT__SERVICE__API_KEY"),
            Some("~/plain.key"),
            |_| None,
            || Some(home.clone()),
        );

        assert_eq!(key.as_deref(), Some("plain-file-key"));
        let _ = fs::remove_dir_all(&home);
    }

    #[test]
    fn qdrant_api_key_reads_env_style_file_by_configured_name_with_home() {
        let home = temp_dir("artesian-core-qdrant-env-home");
        fs::create_dir_all(home.join(".macray")).expect("create key dir");
        fs::write(
            home.join(".macray").join("qdrant.env"),
            "OTHER_KEY=ignored\nexport QDRANT__SERVICE__API_KEY='env-file-key'\n",
        )
        .expect("write env file");

        let key = resolve_qdrant_api_key_from(
            Some("QDRANT__SERVICE__API_KEY"),
            Some("$HOME/.macray/qdrant.env"),
            |_| None,
            || Some(home.clone()),
        );

        assert_eq!(key.as_deref(), Some("env-file-key"));
        let _ = fs::remove_dir_all(&home);
    }

    #[test]
    fn qdrant_api_key_env_var_wins_over_file() {
        let home = temp_dir("artesian-core-qdrant-precedence-home");
        fs::create_dir_all(&home).expect("create home");
        fs::write(home.join("plain.key"), "file-key\n").expect("write key");

        let key = resolve_qdrant_api_key_from(
            Some("QDRANT__SERVICE__API_KEY"),
            Some("~/plain.key"),
            |name| (name == "QDRANT__SERVICE__API_KEY").then(|| "env-key".to_string()),
            || Some(home.clone()),
        );

        assert_eq!(key.as_deref(), Some("env-key"));
        let _ = fs::remove_dir_all(&home);
    }

    #[test]
    fn qdrant_api_key_missing_file_or_absent_key_resolves_to_none() {
        let home = temp_dir("artesian-core-qdrant-missing-home");
        fs::create_dir_all(&home).expect("create home");
        fs::write(home.join("qdrant.env"), "OTHER_KEY=ignored\n").expect("write env file");

        let missing = resolve_qdrant_api_key_from(
            Some("QDRANT__SERVICE__API_KEY"),
            Some("~/missing.env"),
            |_| None,
            || Some(home.clone()),
        );
        let absent = resolve_qdrant_api_key_from(
            Some("QDRANT__SERVICE__API_KEY"),
            Some("~/qdrant.env"),
            |_| None,
            || Some(home.clone()),
        );

        assert_eq!(missing, None);
        assert_eq!(absent, None);
        let _ = fs::remove_dir_all(&home);
    }

    #[test]
    fn collections_discovery_defaults_to_disabled_read_only_and_is_omitted_when_default() {
        let config = ArtesianConfig::memory_files("memory", Vec::new());
        assert!(!config.memory.collections_discovery.enabled);
        assert_eq!(
            config.memory.collections_discovery.default_access,
            CollectionAccess::ReadOnly
        );
        assert!(config.memory.collections_discovery.exclude.is_empty());
        assert_eq!(
            config.memory.collections_discovery.refresh_interval_secs,
            DEFAULT_DISCOVERY_REFRESH_INTERVAL_SECS
        );
        let toml = config.to_toml().unwrap();
        assert!(!toml.contains("collections_discovery"));
    }

    #[test]
    fn collections_discovery_toml_parses_defaults_and_resets_per_collection() {
        let raw = r#"
mode = "memory"
agents = []

[memory]
backend = "qdrant"
root = "/var/lib/artesian"
collection = "personal"
qdrant_url = "http://127.0.0.1:6334"

[memory.collections_discovery]
enabled = true
exclude = ["tmp-*", "*-dev", "exact"]
"#;
        let parsed = ArtesianConfig::from_toml(raw).unwrap();
        let discovery = &parsed.memory.collections_discovery;
        assert!(discovery.enabled);
        assert_eq!(discovery.default_access, CollectionAccess::ReadOnly);
        assert_eq!(discovery.exclude, vec!["tmp-*", "*-dev", "exact"]);
        assert_eq!(discovery.refresh_interval_secs, 60);

        assert!(discovery.matches_exclude("tmp-scratch"));
        assert!(discovery.matches_exclude("team-dev"));
        assert!(discovery.matches_exclude("exact"));
        assert!(!discovery.matches_exclude("exact-other"));
        assert!(!discovery.matches_exclude("bots"));

        let resolved = parsed.memory.resolved_collections().unwrap();
        let derived = parsed.memory.for_collection(&resolved[0]);
        assert!(!derived.collections_discovery.enabled);
    }

    #[test]
    fn collections_discovery_wildcard_matcher_supports_glob_stars_and_question_marks() {
        let cfg = CollectionsDiscoveryConfig {
            enabled: true,
            default_access: CollectionAccess::ReadOnly,
            exclude: vec![
                "exact".into(),
                "tmp-*".into(),
                "*-dev".into(),
                "*scratch*".into(),
                "bot-?".into(),
            ],
            refresh_interval_secs: 60,
        };
        assert!(cfg.matches_exclude("exact"));
        assert!(!cfg.matches_exclude("exact2"));
        assert!(cfg.matches_exclude("tmp-"));
        assert!(cfg.matches_exclude("tmp-123"));
        assert!(cfg.matches_exclude("foo-dev"));
        assert!(cfg.matches_exclude("my-scratch-pad"));
        assert!(cfg.matches_exclude("bot-1"));
        assert!(!cfg.matches_exclude("bot-12"));
        assert!(!cfg.matches_exclude("homelab"));
    }

    #[test]
    fn collections_discovery_rejects_non_qdrant_and_blank_or_padded_excludes() {
        let mut memory = ArtesianConfig::memory_files("default", Vec::new()).memory;
        memory.collections_discovery.enabled = true;
        for backend in [
            MemoryBackendKind::Files,
            MemoryBackendKind::Okf,
            MemoryBackendKind::SqliteVec,
        ] {
            memory.backend = backend;
            let error = memory.resolved_collections().unwrap_err();
            assert!(error.contains("qdrant"), "{error}");
        }

        memory.backend = MemoryBackendKind::Qdrant;
        for bad in ["", " ", " tmp-*", "tmp-* "] {
            memory.collections_discovery.exclude = vec![bad.into()];
            let error = memory.resolved_collections().unwrap_err();
            assert!(error.contains("exclude"), "{error}");
        }
    }

    #[test]
    fn lane_lock_root_respects_backend_root_and_remote_qdrant_rules() {
        let mut cfg = ArtesianConfig::memory_files("/var/lib/artesian", Vec::new()).memory;
        assert_eq!(
            cfg.lane_lock_root(),
            Some(PathBuf::from("/var/lib/artesian"))
        );

        cfg.root = "   ".to_string();
        assert_eq!(cfg.lane_lock_root(), None);

        cfg.backend = MemoryBackendKind::SqliteVec;
        cfg.root = "/var/lib/artesian/memory.sqlite3".to_string();
        assert_eq!(
            cfg.lane_lock_root(),
            Some(PathBuf::from("/var/lib/artesian"))
        );
        cfg.root = "memory.sqlite3".to_string();
        assert_eq!(cfg.lane_lock_root(), None);

        cfg.backend = MemoryBackendKind::Qdrant;
        cfg.qdrant_url = None;
        cfg.root = ".artesian".to_string();
        assert_eq!(cfg.lane_lock_root(), Some(PathBuf::from(".artesian")));

        // Explicit empty string selects embedded Edge and ignores ambient QDRANT_URL.
        cfg.qdrant_url = Some(String::new());
        assert_eq!(cfg.resolve_qdrant_url(), None);
        assert_eq!(cfg.lane_lock_root(), Some(PathBuf::from(".artesian")));
        cfg.qdrant_url = Some("   ".to_string());
        assert_eq!(cfg.resolve_qdrant_url(), None);

        cfg.qdrant_url = Some("http://127.0.0.1:6334".to_string());
        cfg.root = ".artesian".to_string();
        assert_eq!(cfg.lane_lock_root(), None);
        cfg.root = "/var/lib/artesian/headwater".to_string();
        assert_eq!(
            cfg.lane_lock_root(),
            Some(PathBuf::from("/var/lib/artesian/headwater"))
        );
    }

    #[test]
    fn isolation_policy_toml_roundtrip_merges_and_validates() {
        let config = ArtesianConfig::from_toml(
            r#"
mode = "memory"
agents = []
[memory]
backend = "qdrant"
collection = "tenant-default"
root = ".artesian"
require_user_id = true
[memory.collections.multi]
project = "agent-a"
require_user_id = true
require_tags_prefix = ["ring:"]
[memory.collections.multi.projects.agent-b]
require_tags_prefix = ["ring:", "owner:"]
"#,
        )
        .unwrap();
        let resolved = config.memory.resolved_collections().unwrap();
        let default_entry = resolved
            .iter()
            .find(|entry| entry.name == "tenant-default")
            .unwrap();
        assert!(default_entry.isolation.require_user_id);

        let multi = resolved.iter().find(|entry| entry.name == "multi").unwrap();
        assert!(multi.isolation.require_user_id);
        assert_eq!(multi.isolation.require_tags_prefix, vec!["ring:"]);
        let project_b = multi.project_isolations.get("agent-b").unwrap();
        let merged = multi.isolation.merged_with(project_b);
        assert!(merged.require_user_id);
        assert_eq!(merged.require_tags_prefix, vec!["ring:", "owner:"]);

        let round_trip = ArtesianConfig::from_toml(&config.to_toml().unwrap()).unwrap();
        assert_eq!(round_trip.memory, config.memory);

        let mut bad = config.memory.clone();
        bad.require_tags_prefix = vec![" ring:".to_string()];
        assert!(bad.resolved_collections().is_err());
    }

    #[test]
    fn sanitize_url_for_display_strips_credentials_and_hides_unparseable_input() {
        assert_eq!(
            sanitize_url_for_display("https://user:secret@example.com:6333/path?api_key=tok#frag"),
            "https://example.com:6333"
        );
        assert_eq!(
            sanitize_url_for_display("http://EXAMPLE.COM/healthz?token=abc"),
            "http://example.com"
        );
        assert_eq!(
            sanitize_url_for_display("http://[::1]:6334/foo"),
            "http://[::1]:6334"
        );
        assert_eq!(
            sanitize_url_for_display("ftp://user:secret@example.com"),
            "<invalid-url>"
        );
        assert_eq!(
            sanitize_url_for_display("http://user:secret@bad host"),
            "<invalid-url>"
        );

        let err = validate_config_url(
            "https://user:topsecret@example.com/api?token=leak",
            "test.url",
            &[],
            false,
            false,
        )
        .unwrap_err();
        assert!(!err.contains("topsecret"), "{err}");
        assert!(!err.contains("leak"), "{err}");
        assert!(err.contains("https://example.com"), "{err}");

        let parse_err = parse_origin("http://user:topsecret@bad host").unwrap_err();
        assert!(!parse_err.contains("topsecret"), "{parse_err}");
        assert!(parse_err.contains("<invalid-url>"), "{parse_err}");
    }

    fn temp_dir(name: &str) -> PathBuf {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!("{name}-{}-{unique}", std::process::id()))
    }
}
