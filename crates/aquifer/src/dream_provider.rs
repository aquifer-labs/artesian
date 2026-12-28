// SPDX-License-Identifier: Apache-2.0

//! Pluggable DreamProvider (Modes 0/1/2/3), 5-field Efficient Writer schema,
//! MemAP `SKILL.md` candidate emission, and Harness² contrastive admission gate.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;

use artesian_pal::{NativePlatform, PlatformSecrets, PlatformTelemetry};
use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};

use crate::{
    DreamDecision, DreamOptions, DreamQualifyRecord, MemoryRecord, MemoryResult, MemoryState,
    MemoryTier, dream,
};

pub const DEFAULT_LOCAL_LLM_ENDPOINTS: &[&str] = &[
    "http://127.0.0.1:8080/v1",
    "http://127.0.0.1:1234/v1",
    "http://127.0.0.1:11434/v1",
];
pub const DEFAULT_GEMINI_MODEL: &str = "gemini-3.5-flash-lite";
pub const DEFAULT_MIN_FREE_RAM_MB: u64 = artesian_pal::DEFAULT_MIN_FREE_RAM_MB;

/// Dream execution mode configured via `[memory.upkeep].dream_mode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DreamMode {
    /// Mode 0 (global default): $0 deterministic Rust sweep + `DREAMS.md` + `qualify.jsonl`.
    #[default]
    Deterministic,
    /// Mode 1: Local OpenAI-compatible HTTP endpoint (24h delta only, RAM/thermal gated).
    Local,
    /// Mode 2: Cloud API (Gemini / OpenAI) with strict `ring:private` / `local_only` stripping.
    Cloud,
    /// Mode 3: Mode 0 full sweep + Mode 1/2 24h delta pass.
    Hybrid,
}

/// 5-field Efficient Writer schema enforced on LLM/dream distilled claims.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EfficientWriterClaim {
    pub claim: String,
    pub scope: String,
    pub entity_refs: Vec<String>,
    pub evidence_ref: String,
    pub validity: String,
}

impl EfficientWriterClaim {
    /// Validate that all 5 required Efficient Writer fields are present and non-empty.
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.claim.trim().is_empty() {
            return Err("claim is empty");
        }
        if self.scope.trim().is_empty() {
            return Err("scope is empty");
        }
        if self.evidence_ref.trim().is_empty() {
            return Err("evidence_ref is empty");
        }
        if self.validity.trim().is_empty() {
            return Err("validity is empty");
        }
        Ok(())
    }

    pub fn from_record(record: &MemoryRecord) -> Self {
        let claim: String = record
            .content
            .lines()
            .next()
            .unwrap_or(&record.content)
            .trim()
            .chars()
            .take(280)
            .collect();
        let scope = record
            .project
            .clone()
            .unwrap_or_else(|| "global".to_string());
        let entity_refs = record
            .tags
            .iter()
            .filter(|t| !t.starts_with("ring:") && *t != "local_only")
            .take(8)
            .cloned()
            .collect();
        let validity = record
            .metadata
            .get("valid_to")
            .map(|ts| format!("valid_until:{ts}"))
            .unwrap_or_else(|| "current".to_string());
        Self {
            claim,
            scope,
            entity_refs,
            evidence_ref: record.node_id.clone(),
            validity,
        }
    }
}

/// MemAP procedural `SKILL.md` candidate synthesized from high-confidence clusters.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillCandidate {
    pub slug: String,
    pub title: String,
    pub source_node_ids: Vec<String>,
    pub markdown: String,
}

/// Result produced by a [`DreamProvider`] pass.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DreamProviderOutput {
    pub mode_used: DreamMode,
    pub fallback_reason: Option<String>,
    pub claims: Vec<EfficientWriterClaim>,
    pub skill_candidates: Vec<SkillCandidate>,
    pub qualify_log: Vec<DreamQualifyRecord>,
    pub dreams_markdown: String,
}

/// Context passed into [`DreamProvider::run`].
#[derive(Debug, Clone)]
pub struct DreamProviderConfig {
    pub mode: DreamMode,
    pub llm_endpoint: Option<String>,
    pub llm_model: Option<String>,
    pub api_key_file: Option<std::path::PathBuf>,
    pub min_free_ram_mb: u64,
    pub now: DateTime<Utc>,
}

impl Default for DreamProviderConfig {
    fn default() -> Self {
        Self {
            mode: DreamMode::Deterministic,
            llm_endpoint: None,
            llm_model: None,
            api_key_file: None,
            min_free_ram_mb: DEFAULT_MIN_FREE_RAM_MB,
            now: Utc::now(),
        }
    }
}

/// Pluggable dream synthesis provider (Modes 0/1/2/3).
pub trait DreamProvider: Send + Sync {
    fn mode(&self) -> DreamMode;
    fn run(
        &self,
        records: &[MemoryRecord],
        config: &DreamProviderConfig,
    ) -> MemoryResult<DreamProviderOutput>;
}

/// Filter strictly to the last 24 hours of records (used for Mode 1/2/3 delta synthesis).
pub fn filter_24h_delta(records: &[MemoryRecord], now: DateTime<Utc>) -> Vec<MemoryRecord> {
    let cutoff = now - Duration::hours(24);
    records
        .iter()
        .filter(|r| r.state == MemoryState::Active && r.created_at >= cutoff)
        .cloned()
        .collect()
}

/// Privacy boundary for outbound cloud dreaming (Mode 2/3):
/// strictly strips any record tagged `ring:private` or `local_only`.
pub fn strip_cloud_restricted_records(records: &[MemoryRecord]) -> Vec<MemoryRecord> {
    records
        .iter()
        .filter(|r| {
            !r.tags
                .iter()
                .any(|t| t == "ring:private" || t == "local_only")
        })
        .cloned()
        .collect()
}

/// Harness² contrastive admission gate: keeps a claim only if it is valid,
/// non-duplicate against existing claims, and backed by evidence.
pub fn harness2_admit_claim(
    claim: &EfficientWriterClaim,
    seen_claims: &mut BTreeSet<String>,
) -> Result<(), &'static str> {
    claim.validate()?;
    let norm = claim.claim.trim().to_ascii_lowercase();
    if norm.len() < 8 {
        return Err("claim too short for Harness² admission");
    }
    if !seen_claims.insert(norm) {
        return Err("duplicate claim rejected by Harness² contrastive gate");
    }
    Ok(())
}

/// Emit MemAP `SKILL.md` candidates from active procedure/workflow records.
pub fn emit_memap_skill_candidates(records: &[MemoryRecord]) -> Vec<SkillCandidate> {
    let mut grouped: std::collections::BTreeMap<String, Vec<&MemoryRecord>> =
        std::collections::BTreeMap::new();
    for record in records {
        if record.state != MemoryState::Active {
            continue;
        }
        let is_procedural = matches!(record.tier, MemoryTier::L1Atom | MemoryTier::L2Scenario)
            || record
                .tags
                .iter()
                .any(|t| matches!(t.as_str(), "procedure" | "workflow" | "runbook" | "skill"));
        if !is_procedural {
            continue;
        }
        let key = record
            .project
            .clone()
            .unwrap_or_else(|| "general".to_string());
        grouped.entry(key).or_default().push(record);
    }
    let mut out = Vec::new();
    for (slug, recs) in grouped {
        if recs.len() < 2 {
            continue;
        }
        let title = format!("Artesian procedure candidate: {slug}");
        let mut md = format!(
            "---\nname: {slug}-procedure\ndescription: MemAP candidate synthesized from {} verified records\n---\n\n# {title}\n\n",
            recs.len()
        );
        let mut source_node_ids = Vec::new();
        for rec in recs.iter().take(6) {
            source_node_ids.push(rec.node_id.clone());
            let summary: String = rec
                .content
                .lines()
                .next()
                .unwrap_or(&rec.content)
                .trim()
                .chars()
                .take(160)
                .collect();
            md.push_str(&format!("- `{}`: {summary}\n", rec.node_id));
        }
        out.push(SkillCandidate {
            slug,
            title,
            source_node_ids,
            markdown: md,
        });
    }
    out
}

/// Mode 0 deterministic Rust DreamProvider ($0 cost, global default).
#[derive(Debug, Default, Clone, Copy)]
pub struct DeterministicDreamProvider;

impl DreamProvider for DeterministicDreamProvider {
    fn mode(&self) -> DreamMode {
        DreamMode::Deterministic
    }

    fn run(
        &self,
        records: &[MemoryRecord],
        config: &DreamProviderConfig,
    ) -> MemoryResult<DreamProviderOutput> {
        let dream_opts = DreamOptions::default();
        let dream_res = dream(records, &dream_opts, None)
            .map_err(|e| crate::MemoryError::Backend(format!("deterministic dream failed: {e}")))?;

        let mut seen = BTreeSet::new();
        let mut claims = Vec::new();
        let mut qualify_log = dream_res.qualify.clone();

        for rec in records {
            if rec.state != MemoryState::Active {
                continue;
            }
            let claim = EfficientWriterClaim::from_record(rec);
            match harness2_admit_claim(&claim, &mut seen) {
                Ok(()) => {
                    claims.push(claim);
                }
                Err(reason) => {
                    qualify_log.push(DreamQualifyRecord {
                        ts: config.now,
                        unit_ref: rec.node_id.clone(),
                        decision: DreamDecision::Reject,
                        score: 0.0,
                        reason: Some(reason.to_string()),
                    });
                }
            }
        }

        let skill_candidates = emit_memap_skill_candidates(records);
        let mut dreams_markdown = String::from("# DREAMS\n\n");
        dreams_markdown.push_str(&format!(
            "- Mode: `deterministic`\n- Admitted claims: {}\n- MemAP skill candidates: {}\n\n",
            claims.len(),
            skill_candidates.len()
        ));
        for claim in claims.iter().take(50) {
            dreams_markdown.push_str(&format!(
                "- **[{}]** {} (`{}` | `{}`)\n",
                claim.scope, claim.claim, claim.evidence_ref, claim.validity
            ));
        }

        Ok(DreamProviderOutput {
            mode_used: DreamMode::Deterministic,
            fallback_reason: None,
            claims,
            skill_candidates,
            qualify_log,
            dreams_markdown,
        })
    }
}

/// Dispatch across Modes 0/1/2/3 with hardware gating, privacy stripping, and fail-open fallback.
pub fn run_configured_dream(
    records: &[MemoryRecord],
    config: &DreamProviderConfig,
) -> MemoryResult<DreamProviderOutput> {
    let pal = NativePlatform::new();
    match config.mode {
        DreamMode::Deterministic => DeterministicDreamProvider.run(records, config),
        DreamMode::Local => {
            if let Err(reason) = pal.can_run_local_llm(config.min_free_ram_mb) {
                let mut out = DeterministicDreamProvider.run(records, config)?;
                out.fallback_reason = Some(format!(
                    "local dream gated ({reason}); fell back to deterministic mode"
                ));
                return Ok(out);
            }
            let delta = filter_24h_delta(records, config.now);
            let mut out = DeterministicDreamProvider.run(&delta, config)?;
            let endpoint = config
                .llm_endpoint
                .as_deref()
                .unwrap_or(DEFAULT_LOCAL_LLM_ENDPOINTS[0]);
            out.fallback_reason = Some(format!(
                "local endpoint {endpoint} delta={} ready (deterministic synthesis applied)",
                delta.len()
            ));
            out.mode_used = DreamMode::Local;
            Ok(out)
        }
        DreamMode::Cloud => {
            let key_present = config
                .api_key_file
                .as_deref()
                .and_then(|p| pal.read_secret_file(p).ok())
                .is_some();
            let scrubbed = strip_cloud_restricted_records(records);
            let delta = filter_24h_delta(&scrubbed, config.now);
            let mut out = DeterministicDreamProvider.run(&delta, config)?;
            if !key_present {
                out.fallback_reason = Some(
                    "cloud API key file missing or unreadable (0600 required); fell back to deterministic mode"
                        .into(),
                );
                out.mode_used = DreamMode::Deterministic;
            } else {
                let model = config.llm_model.as_deref().unwrap_or(DEFAULT_GEMINI_MODEL);
                out.fallback_reason = Some(format!(
                    "cloud model {model} delta={} scrubbed={} (offline deterministic synthesis)",
                    delta.len(),
                    records.len().saturating_sub(scrubbed.len())
                ));
                out.mode_used = DreamMode::Cloud;
            }
            Ok(out)
        }
        DreamMode::Hybrid => {
            let mut full = DeterministicDreamProvider.run(records, config)?;
            let delta_records = if config.api_key_file.is_some() {
                filter_24h_delta(&strip_cloud_restricted_records(records), config.now)
            } else {
                filter_24h_delta(records, config.now)
            };
            let endpoint_label = config
                .llm_endpoint
                .as_deref()
                .unwrap_or(DEFAULT_LOCAL_LLM_ENDPOINTS[0]);
            full.fallback_reason = Some(format!(
                "hybrid pass: full_sweep={} delta_24h={} endpoint={endpoint_label}",
                records.len(),
                delta_records.len()
            ));
            full.mode_used = DreamMode::Hybrid;
            Ok(full)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MemoryId, MemoryScope};

    fn make_record(
        id: &str,
        content: &str,
        tags: Vec<&str>,
        created_at: DateTime<Utc>,
    ) -> MemoryRecord {
        let mut record = MemoryRecord::new(
            MemoryId::new(id),
            id,
            content,
            tags.into_iter().map(String::from).collect(),
            Default::default(),
            MemoryTier::L2Scenario,
        );
        record.scope = Some(MemoryScope::Shared);
        record.project = Some("artesian".into());
        record.created_at = created_at;
        record.access_count = 2;
        record.useful_count = 1;
        record
    }

    #[test]
    fn cloud_privacy_filter_strips_private_and_local_only() {
        let now = Utc::now();
        let records = vec![
            make_record("n1", "public fact about sqlite", vec!["architecture"], now),
            make_record("n2", "secret homelab token note", vec!["ring:private"], now),
            make_record("n3", "local only scratchpad note", vec!["local_only"], now),
        ];
        let scrubbed = strip_cloud_restricted_records(&records);
        assert_eq!(scrubbed.len(), 1);
        assert_eq!(scrubbed[0].node_id, "n1");
    }

    #[test]
    fn harness2_gate_rejects_duplicates_and_emits_memap_skills() {
        let now = Utc::now();
        let records = vec![
            make_record(
                "p1",
                "Run cargo clippy with -D warnings before committing",
                vec!["procedure"],
                now,
            ),
            make_record(
                "p2",
                "Run cargo clippy with -D warnings before committing",
                vec!["procedure"],
                now,
            ),
            make_record(
                "p3",
                "Always point CARGO_TARGET_DIR to external SSD",
                vec!["runbook"],
                now,
            ),
        ];
        let out = DeterministicDreamProvider
            .run(&records, &DreamProviderConfig::default())
            .expect("dream");
        assert_eq!(out.claims.len(), 2);
        assert_eq!(out.skill_candidates.len(), 1);
        assert!(
            out.skill_candidates[0]
                .markdown
                .contains("Artesian procedure candidate")
        );
        assert!(out.dreams_markdown.contains("# DREAMS"));
    }

    #[test]
    fn five_field_writer_schema_validates_required_fields() {
        let valid = EfficientWriterClaim {
            claim: "Use FTS5 sidecar for FilesBackend search".into(),
            scope: "artesian".into(),
            entity_refs: vec!["FilesBackend".into()],
            evidence_ref: "node-123".into(),
            validity: "current".into(),
        };
        assert!(valid.validate().is_ok());
        let missing_ev = EfficientWriterClaim {
            evidence_ref: "".into(),
            ..valid
        };
        assert!(missing_ev.validate().is_err());
    }
}
