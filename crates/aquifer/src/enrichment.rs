// SPDX-License-Identifier: Apache-2.0

//! Deterministic zero-LLM enrichment, normalized deduplication keys, and
//! Two-Layer-safe same-scope auto-linking helpers.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use chrono::NaiveDate;
use regex::Regex;
use sha2::{Digest, Sha256};

use crate::{
    MemoryResult, RecordKind, Relation,
    graph::{MAX_RELATIONS_PER_RECORD, validate_two_layer_relation},
    text_quality::is_chat_header_line,
    v2_ext::{
        EVENT_START_METADATA_KEY, LIFECYCLE_STATE_METADATA_KEY, OKF_TYPE_METADATA_KEY,
        TRUST_TIER_METADATA_KEY, V2Ext, extract_entity_refs,
    },
};

pub const TITLE_MAX_CHARS: usize = 96;
pub const DEFAULT_MIN_LINK_SCORE: f32 = 0.80;
pub const EXTENDS_LINK_THRESHOLD: f32 = 0.86;
pub const COMPLEMENTS_STRONG_THRESHOLD: f32 = 0.83;

/// Valid OKF concept types inferred deterministically by [`infer_okf_type`].
pub const OKF_TYPES: &[&str] = &[
    "Decision",
    "Invariant",
    "Incident",
    "Runbook",
    "Architecture",
    "Preference",
    "Contract",
    "Observation",
    "Reference",
];

/// Summary of fields filled by [`enrich_record_metadata`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EnrichmentSummary {
    pub title_filled: Option<String>,
    pub okf_type_filled: Option<String>,
    pub record_kind_filled: Option<RecordKind>,
    pub memory_class_filled: Option<String>,
    pub event_start_filled: Option<String>,
    pub trust_tier_filled: Option<String>,
    pub lifecycle_state_filled: Option<String>,
    pub entity_refs_added: usize,
}

impl EnrichmentSummary {
    pub fn any_changed(&self) -> bool {
        self.title_filled.is_some()
            || self.okf_type_filled.is_some()
            || self.record_kind_filled.is_some()
            || self.memory_class_filled.is_some()
            || self.event_start_filled.is_some()
            || self.trust_tier_filled.is_some()
            || self.lifecycle_state_filled.is_some()
            || self.entity_refs_added > 0
    }
}

/// Deterministic normalized SHA-256 deduplication key:
/// trimmed, lowercased, whitespace-collapsed UTF-8 text hashed with SHA-256.
pub fn dedup_key(content: &str) -> String {
    let normalized = content
        .split_whitespace()
        .map(str::to_lowercase)
        .collect::<Vec<_>>()
        .join(" ");
    let digest = Sha256::digest(normalized.as_bytes());
    format!("{digest:x}")
}

/// Returns `true` when an existing title is dirty and should be re-derived.
pub fn is_dirty_title(title: &str) -> bool {
    let t = title.trim();
    t.is_empty()
        || !t.chars().any(char::is_alphanumeric)
        || t.starts_with("---")
        || t.starts_with("### ")
        || t.starts_with("## ")
        || t.starts_with("# ")
        || t.starts_with('[')
            && t.split_once(']')
                .is_some_and(|(head, _)| head.starts_with("[20") || head.starts_with("[19"))
}

fn strip_title_wrappers(mut line: &str) -> &str {
    loop {
        let prev = line;
        line = line.trim();
        if let Some(rest) = line.strip_prefix("---") {
            line = rest.trim();
        }
        if let Some(rest) = line.strip_suffix("---") {
            line = rest.trim();
        }
        if line.starts_with('#') {
            line = line.trim_start_matches('#').trim();
        }
        if line.starts_with('[')
            && let Some((head, rest)) = line.split_once(']')
            && (head.starts_with("[20") || head.starts_with("[19"))
        {
            let tail = rest.trim();
            line = tail
                .strip_prefix("Summary:")
                .or_else(|| tail.strip_prefix("summary:"))
                .or_else(|| tail.strip_prefix("SUMMARY:"))
                .map(str::trim)
                .unwrap_or(tail);
        }
        if let Some(rest) = line.strip_prefix("- ").or_else(|| line.strip_prefix("* ")) {
            line = rest.trim();
        }
        if line == prev {
            break;
        }
    }
    line
}

/// Derive a clean L0 title (`<= 96` chars on a char boundary) from `content`.
///
/// Strips leading markdown `#` prefixes, timestamped `[2026-...] Summary:` headers,
/// `--- ... ---` wrappers, raw chat headers like `## [68] assistant`,
/// separator lines, and fence markers, and collapses internal whitespace.
pub fn derive_clean_title(content: &str) -> Option<String> {
    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with("```") || line.starts_with("~~~") {
            continue;
        }
        if is_chat_header_line(line) || !line.chars().any(char::is_alphanumeric) {
            continue;
        }
        let unwrapped = strip_title_wrappers(line);
        let collapsed = unwrapped.split_whitespace().collect::<Vec<_>>().join(" ");
        let cleaned = collapsed
            .trim_matches(|c: char| matches!(c, '-' | '=' | '*'))
            .trim_end_matches(':')
            .trim();
        if cleaned.is_empty() || !cleaned.chars().any(char::is_alphanumeric) {
            continue;
        }
        return Some(truncate_title(cleaned, TITLE_MAX_CHARS));
    }
    None
}

fn truncate_title(text: &str, max_chars: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= max_chars {
        return text.to_string();
    }
    let slice: String = chars[..max_chars].iter().collect();
    if let Some(pos) = slice.rfind(' ') {
        if pos >= max_chars / 2 {
            return slice[..pos]
                .trim_end_matches([',', ';', ':', '-', '—', '.'])
                .trim()
                .to_string();
        }
    }
    slice.trim().to_string()
}

/// Extract clean, deduplicated `entity_refs` using the existing `v2_ext` extractor while
/// filtering obvious low-signal noise (1-char tokens, pure digits, markdown separators).
pub fn extract_clean_entity_refs(content: &str, tags: &[String]) -> Vec<String> {
    let mut set = BTreeSet::new();
    for raw in extract_entity_refs(content, tags) {
        let trimmed = raw.trim();
        if is_noise_entity_ref(trimmed) {
            continue;
        }
        set.insert(trimmed.to_string());
    }
    set.into_iter().collect()
}

fn is_noise_entity_ref(token: &str) -> bool {
    let char_len = token.chars().count();
    if !(2..=128).contains(&char_len) {
        return true;
    }
    if token
        .chars()
        .all(|c| c.is_ascii_digit() || c.is_ascii_punctuation())
    {
        return true;
    }
    let lower = token.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "true" | "false" | "null" | "none" | "todo" | "note" | "http" | "https" | "www"
    )
}

/// Deterministically infer an OKF v0.3 concept type from explicit tags, title, and content.
pub fn infer_okf_type(content: &str, title: Option<&str>, tags: &[String]) -> &'static str {
    // 1. Explicit tag hints take priority.
    for tag in tags {
        let t = tag.trim().to_ascii_lowercase();
        let candidate = t
            .strip_prefix("okf_type:")
            .or_else(|| t.strip_prefix("type:"))
            .unwrap_or(&t);
        match candidate {
            "decision" | "adr" => return "Decision",
            "invariant" | "rule" => return "Invariant",
            "incident" | "outage" | "postmortem" => return "Incident",
            "runbook" | "playbook" | "sop" => return "Runbook",
            "architecture" | "arch" => return "Architecture",
            "preference" | "pref" => return "Preference",
            "contract" | "sla" | "slo" => return "Contract",
            "observation" | "obs" | "metric" | "status" => return "Observation",
            _ => {}
        }
    }

    let combined = match title {
        Some(t) if !t.trim().is_empty() => {
            format!("{} {}", t.to_lowercase(), content.to_lowercase())
        }
        _ => content.to_lowercase(),
    };

    if contains_any(
        &combined,
        &[
            "incident",
            "outage",
            "postmortem",
            "root cause",
            "crashloop",
            "regression",
            "500 error",
            "panic:",
            "инцидент",
            "авария",
            "сбой",
        ],
    ) {
        return "Incident";
    }
    if contains_any(
        &combined,
        &[
            "runbook",
            "playbook",
            "procedure",
            "step 1",
            "1. ",
            "rollback",
            "how to ",
            "troubleshoot",
            "restart ",
            "ранбук",
            "инструкция",
        ],
    ) {
        return "Runbook";
    }
    if contains_any(
        &combined,
        &[
            "invariant",
            "must never",
            "must not",
            "never ",
            "always ",
            "do not ",
            "forbidden",
            "forbid ",
            "инвариант",
            "никогда",
            "запрещено",
            "нельзя",
        ],
    ) {
        return "Invariant";
    }
    if contains_any(
        &combined,
        &[
            "decision",
            "decided",
            "we chose",
            "chosen ",
            "we will use",
            "trade-off",
            "tradeoff",
            "adr-",
            "adr ",
            "selected ",
            "решение",
            "решили",
            "выбрали",
        ],
    ) {
        return "Decision";
    }
    if contains_any(
        &combined,
        &[
            "contract",
            "wire format",
            "api schema",
            "backward compat",
            "backwards compat",
            "compatibility",
            "sla ",
            "slo ",
            "контракт",
            "совместим",
        ],
    ) {
        return "Contract";
    }
    if contains_any(
        &combined,
        &[
            "architecture",
            "topology",
            "pipeline",
            "subsystem",
            "data flow",
            "component",
            "two-layer",
            "архитектура",
            "схема",
        ],
    ) {
        return "Architecture";
    }
    if contains_any(
        &combined,
        &[
            "prefers ",
            "prefer ",
            "preference",
            "allergic",
            "dislikes ",
            "favorite ",
            "не переносит",
            "предпочитает",
            "любит ",
            "аллергия",
        ],
    ) {
        return "Preference";
    }
    if contains_any(
        &combined,
        &[
            "observed ",
            "observation",
            "measured ",
            "latency ",
            "throughput",
            "disk usage",
            "memory usage",
            "status:",
            "health check",
            "snapshot shows",
            "count:",
            "benchmark",
            "наблюдение",
            "замер",
            "метрика",
        ],
    ) {
        return "Observation";
    }
    "Reference"
}

fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| haystack.contains(n))
}

/// Deterministically infer `RecordKind`.
///
/// Never returns `RecordKind::Record` unless `evidence_ref` is non-empty.
pub fn infer_record_kind(content: &str, okf_type: &str, evidence_ref: Option<&str>) -> RecordKind {
    if evidence_ref.is_some_and(|e| !e.trim().is_empty()) {
        return RecordKind::Record;
    }
    let lower = content.to_lowercase();
    if okf_type == "Incident"
        || contains_any(
            &lower,
            &[
                "yesterday",
                "last week",
                "last month",
                "happened ",
                "was fixed",
                "migrated on",
                "deployed on",
                "session log",
                "timeline",
                "changelog",
                "вчера",
                "произош",
                "исправлено",
            ],
        )
    {
        return RecordKind::History;
    }
    RecordKind::State
}

/// Deterministically infer `memory_class` (`"semantic"`, `"episodic"`, or `"procedural"`).
pub fn infer_memory_class(okf_type: &str, record_kind: RecordKind, content: &str) -> &'static str {
    let lower = content.to_lowercase();
    if okf_type == "Runbook"
        || (contains_any(&lower, &["step 1", "step 2", "1. ", "2. "])
            && contains_any(
                &lower,
                &["run ", "execute ", "restart ", "check ", "verify "],
            ))
    {
        return "procedural";
    }
    if record_kind == RecordKind::History || okf_type == "Incident" {
        return "episodic";
    }
    "semantic"
}

/// Extract an explicit ISO date (`YYYY-MM-DD`) from `title` or `content` and normalize it to
/// RFC 3339 (`YYYY-MM-DDT00:00:00Z`). Invalid calendar dates are ignored.
pub fn extract_event_start(content: &str, title: Option<&str>) -> Option<String> {
    static ISO_DATE_RE: OnceLock<Regex> = OnceLock::new();
    let re = ISO_DATE_RE.get_or_init(|| {
        Regex::new(r"\b((?:19|20)\d{2})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])\b")
            .expect("valid ISO date regex")
    });
    let search_in = |text: &str| -> Option<String> {
        for caps in re.captures_iter(text) {
            let y: i32 = caps[1].parse().ok()?;
            let m: u32 = caps[2].parse().ok()?;
            let d: u32 = caps[3].parse().ok()?;
            if NaiveDate::from_ymd_opt(y, m, d).is_some() {
                return Some(format!("{y:04}-{m:02}-{d:02}T00:00:00Z"));
            }
        }
        None
    };
    if let Some(t) = title {
        if let Some(found) = search_in(t) {
            return Some(found);
        }
    }
    search_in(content)
}

/// Fill ONLY missing metadata fields deterministically without overwriting caller-supplied
/// values or corrupting malformed `artesian.v2.ext` JSON.
pub fn enrich_record_metadata(
    content: &str,
    tags: &[String],
    evidence_ref: Option<&str>,
    record_kind: &mut Option<RecordKind>,
    metadata: &mut BTreeMap<String, String>,
) -> MemoryResult<EnrichmentSummary> {
    // Strictly validate any existing artesian.v2.ext before mutating anything.
    let mut ext = V2Ext::from_metadata(metadata)?.unwrap_or_default();
    let mut summary = EnrichmentSummary::default();

    let non_empty = |map: &BTreeMap<String, String>, key: &str| -> Option<String> {
        map.get(key)
            .map(|v| v.trim())
            .filter(|v| !v.is_empty())
            .map(str::to_string)
    };

    // Title (`heading` is the canonical OKF title metadata key; preserve `title` if supplied).
    let existing_title = non_empty(metadata, "heading").or_else(|| non_empty(metadata, "title"));
    let effective_title = match existing_title {
        Some(t) => Some(t),
        None => {
            let derived = derive_clean_title(content);
            if let Some(ref t) = derived {
                metadata.insert("heading".to_string(), t.clone());
                summary.title_filled = Some(t.clone());
            }
            derived
        }
    };

    // OKF type.
    let effective_okf_type = match non_empty(metadata, OKF_TYPE_METADATA_KEY) {
        Some(existing) => existing,
        None => {
            let inferred = infer_okf_type(content, effective_title.as_deref(), tags).to_string();
            metadata.insert(OKF_TYPE_METADATA_KEY.to_string(), inferred.clone());
            summary.okf_type_filled = Some(inferred.clone());
            inferred
        }
    };

    // Record kind (never sets `Record` without non-empty `evidence_ref`).
    let effective_record_kind = match *record_kind {
        Some(existing) => existing,
        None => {
            let inferred = infer_record_kind(content, &effective_okf_type, evidence_ref);
            *record_kind = Some(inferred);
            summary.record_kind_filled = Some(inferred);
            inferred
        }
    };

    // Memory class in v2_ext.
    if ext
        .memory_class
        .as_deref()
        .is_none_or(|v| v.trim().is_empty())
    {
        let inferred = infer_memory_class(&effective_okf_type, effective_record_kind, content);
        ext.memory_class = Some(inferred.to_string());
        summary.memory_class_filled = Some(inferred.to_string());
    }

    // Event start from explicit ISO dates.
    if non_empty(metadata, EVENT_START_METADATA_KEY).is_none() {
        if let Some(ts) = extract_event_start(content, effective_title.as_deref()) {
            metadata.insert(EVENT_START_METADATA_KEY.to_string(), ts.clone());
            summary.event_start_filled = Some(ts);
        }
    }

    // Trust tier defaults to `unverified` unless explicitly supplied.
    if non_empty(metadata, TRUST_TIER_METADATA_KEY).is_none() {
        let inferred = "unverified".to_string();
        metadata.insert(TRUST_TIER_METADATA_KEY.to_string(), inferred.clone());
        summary.trust_tier_filled = Some(inferred);
    }

    // Entity refs merged losslessly.
    let before_refs = ext.entity_refs.len();
    let extracted_refs = extract_clean_entity_refs(content, tags);
    if !extracted_refs.is_empty() {
        ext.add_entity_refs(extracted_refs);
        let added = ext.entity_refs.len().saturating_sub(before_refs);
        if added > 0 {
            summary.entity_refs_added = added;
        }
    }

    // Persist lifecycle_state untouched if already present (caller/compiler owns tiering).
    let _ = LIFECYCLE_STATE_METADATA_KEY;

    if summary.memory_class_filled.is_some() || summary.entity_refs_added > 0 {
        ext.apply_to_metadata(metadata)?;
    }

    Ok(summary)
}

/// Format a relation endpoint ID without duplicating an existing `node:` or `work_item:` prefix.
pub fn format_node_endpoint(node_id: &str) -> String {
    let trimmed = node_id.trim();
    if trimmed.starts_with("node:") || trimmed.starts_with("work_item:") {
        trimmed.to_string()
    } else {
        format!("node:{trimmed}")
    }
}

/// Parse `<base>#chunk-<N>` node IDs (`N >= 1`), returning `(base, N)`.
pub fn parse_chunk_parent(node_id: &str) -> Option<(String, usize)> {
    let (base, suffix) = node_id.rsplit_once("#chunk-")?;
    if base.is_empty() || suffix.is_empty() || !suffix.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let idx: usize = suffix.parse().ok()?;
    (idx >= 1).then(|| (base.to_string(), idx))
}

/// Candidate peer passed into [`auto_link_candidates`].
#[derive(Debug, Clone, PartialEq)]
pub struct LinkCandidate {
    pub node_id: String,
    pub score: f32,
    pub tenant_partition: Option<String>,
    pub project: Option<String>,
    pub entity_refs: Vec<String>,
    pub tags: Vec<String>,
    pub entity_kind: Option<String>,
    pub state: Option<String>,
}

/// Select curated, strictly same-scope knowledge graph links for a source node.
///
/// Enforces:
/// - Strict `(tenant_partition, project)` equality (zero cross-tenant leaks).
/// - Curated predicates only (`part_of` for `#chunk-N` -> parent, `extends` / `complements` for peers).
/// - [`validate_two_layer_relation`] and [`MAX_RELATIONS_PER_RECORD`] = 64.
/// - Deduplication against `existing_relations`.
#[allow(clippy::too_many_arguments)]
pub fn auto_link_candidates(
    source_node_id: &str,
    source_entity_kind: Option<&str>,
    source_tenant: Option<&str>,
    source_project: Option<&str>,
    source_entity_refs: &[String],
    source_tags: &[String],
    candidates: &[LinkCandidate],
    existing_relations: &[Relation],
    min_score: f32,
    max_links: usize,
) -> Vec<Relation> {
    if source_node_id.trim().is_empty()
        || max_links == 0
        || existing_relations.len() >= MAX_RELATIONS_PER_RECORD
    {
        return Vec::new();
    }
    let src_tenant = source_tenant.map(str::trim).filter(|s| !s.is_empty());
    let src_project = source_project.map(str::trim).filter(|s| !s.is_empty());
    if src_tenant.is_none() && src_project.is_none() {
        return Vec::new();
    }
    let is_work_item_source = source_entity_kind.map(str::trim) == Some("work_item");
    if is_work_item_source {
        return Vec::new();
    }

    let mut seen: BTreeSet<(String, String, String)> = existing_relations
        .iter()
        .map(|r| {
            (
                r.subject.trim().to_string(),
                r.predicate.trim().to_string(),
                r.object.trim().to_string(),
            )
        })
        .collect();

    let src_context: BTreeSet<String> = source_entity_refs
        .iter()
        .chain(source_tags.iter())
        .map(|s| s.trim().to_lowercase())
        .filter(|s| s.chars().count() >= 2)
        .collect();

    let mut added = Vec::new();
    let chunk_info = parse_chunk_parent(source_node_id);

    // 1. If this is `#chunk-N` with N > 1, link `part_of` -> `<base>#chunk-1` or `<base>`.
    if let Some((base, idx)) = &chunk_info {
        if *idx > 1 {
            let chunk1 = format!("{base}#chunk-1");
            let parent = candidates
                .iter()
                .filter(|c| same_eligible_peer(source_node_id, src_tenant, src_project, c))
                .find(|c| c.node_id == chunk1)
                .or_else(|| {
                    candidates
                        .iter()
                        .filter(|c| same_eligible_peer(source_node_id, src_tenant, src_project, c))
                        .find(|c| c.node_id == *base)
                });
            if let Some(p) = parent {
                let target_endpoint = format_node_endpoint(&p.node_id);
                let rel = Relation::new(
                    source_node_id.to_string(),
                    "part_of",
                    target_endpoint.clone(),
                    source_node_id.to_string(),
                );
                let key = (
                    source_node_id.to_string(),
                    "part_of".to_string(),
                    target_endpoint,
                );
                if !seen.contains(&key)
                    && validate_two_layer_relation(source_entity_kind, source_node_id, &rel).is_ok()
                {
                    seen.insert(key);
                    added.push(rel);
                }
            }
        }
    }

    // 2. Peer similarity links (`extends` / `complements`), highest score first.
    let mut peers: Vec<&LinkCandidate> = candidates
        .iter()
        .filter(|c| same_eligible_peer(source_node_id, src_tenant, src_project, c))
        .filter(|c| {
            // Avoid linking chunks of the same parent to each other via extends/complements.
            if let (Some((sb, _)), Some((cb, _))) = (&chunk_info, parse_chunk_parent(&c.node_id)) {
                if sb == &cb {
                    return false;
                }
            }
            c.score >= min_score
        })
        .collect();
    peers.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.node_id.cmp(&b.node_id))
    });

    for cand in peers {
        if added.len() >= max_links
            || existing_relations.len() + added.len() >= MAX_RELATIONS_PER_RECORD
        {
            break;
        }
        let shares_context = cand
            .entity_refs
            .iter()
            .chain(cand.tags.iter())
            .any(|s| src_context.contains(&s.trim().to_lowercase()));
        let predicate = if cand.score >= EXTENDS_LINK_THRESHOLD {
            "extends"
        } else if cand.score >= COMPLEMENTS_STRONG_THRESHOLD || shares_context {
            "complements"
        } else {
            continue;
        };
        let target_endpoint = format_node_endpoint(&cand.node_id);
        let rel = Relation::new(
            source_node_id.to_string(),
            predicate,
            target_endpoint.clone(),
            source_node_id.to_string(),
        );
        let key = (
            source_node_id.to_string(),
            predicate.to_string(),
            target_endpoint,
        );
        if seen.contains(&key) {
            continue;
        }
        if validate_two_layer_relation(source_entity_kind, source_node_id, &rel).is_ok() {
            seen.insert(key);
            added.push(rel);
        }
    }

    added
}

fn same_eligible_peer(
    source_node_id: &str,
    src_tenant: Option<&str>,
    src_project: Option<&str>,
    cand: &LinkCandidate,
) -> bool {
    if cand.node_id.trim().is_empty() || cand.node_id == source_node_id {
        return false;
    }
    let cand_tenant = cand
        .tenant_partition
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let cand_project = cand
        .project
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    if cand_tenant != src_tenant || cand_project != src_project {
        return false;
    }
    if let Some(ref st) = cand.state {
        if st.trim() != "active" {
            return false;
        }
    }
    if let Some(ref kind) = cand.entity_kind {
        if !kind.trim().is_empty() && kind.trim() != "memory" {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dedup_key_normalizes_case_and_whitespace() {
        let a = dedup_key("  Hello   World\n\tRUST ");
        let b = dedup_key("hello world rust");
        let c = dedup_key("hello world go");
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_eq!(a.len(), 64);
    }

    #[test]
    fn derive_clean_title_skips_chat_headers_and_truncates_on_char_boundary() {
        assert_eq!(
            derive_clean_title(
                "## [68] assistant 14:22\n## Qdrant Backup Invariant:\nAlways verify snapshots."
            ),
            Some("Qdrant Backup Invariant".into())
        );
        assert_eq!(
            derive_clean_title("---\n[2026-12-12 09:00:00] Summary: ### Node Health Check ---"),
            Some("Node Health Check".into())
        );
        assert!(is_dirty_title("---"));
        assert!(is_dirty_title("[2026-12-12] Summary: foo"));
        assert!(is_dirty_title("### Heading"));
        assert!(!is_dirty_title("Qdrant Backup Invariant"));
        let long_ru = format!(
            "# {}",
            "Очень длинное русское описание архитектурного решения ".repeat(4)
        );
        let title = derive_clean_title(&long_ru).unwrap();
        assert!(title.chars().count() <= TITLE_MAX_CHARS);
        assert!(!title.starts_with('#'));
    }

    #[test]
    fn enrich_record_metadata_only_fills_missing_and_never_sets_record_without_evidence() {
        let mut metadata = BTreeMap::new();
        let mut kind = None;
        let tags = vec!["Qdrant".into(), "okf_type:decision".into()];
        let content =
            "# Storage Choice\nWe decided on 2026-04-12 to keep `Qdrant` as primary store.";

        let summary =
            enrich_record_metadata(content, &tags, None, &mut kind, &mut metadata).unwrap();
        assert!(summary.any_changed());
        assert_eq!(metadata["heading"], "Storage Choice");
        assert_eq!(metadata["okf_type"], "Decision");
        assert_eq!(metadata["event_start"], "2026-04-12T00:00:00Z");
        assert_eq!(metadata["trust_tier"], "unverified");
        assert_eq!(
            kind,
            Some(RecordKind::State),
            "must never set Record without evidence_ref"
        );

        let ext = V2Ext::from_metadata(&metadata).unwrap().unwrap();
        assert_eq!(ext.memory_class.as_deref(), Some("semantic"));
        assert!(ext.entity_refs.contains(&"Qdrant".to_string()));

        // Caller-supplied values must be preserved on second call.
        metadata.insert("heading".into(), "Custom Title".into());
        metadata.insert("okf_type".into(), "Contract".into());
        let mut existing_kind = Some(RecordKind::History);
        let second =
            enrich_record_metadata(content, &tags, None, &mut existing_kind, &mut metadata)
                .unwrap();
        assert!(!second.any_changed());
        assert_eq!(metadata["heading"], "Custom Title");
        assert_eq!(metadata["okf_type"], "Contract");
        assert_eq!(existing_kind, Some(RecordKind::History));
    }

    #[test]
    fn enrich_record_metadata_rejects_malformed_v2_ext() {
        let mut metadata = BTreeMap::new();
        metadata.insert("artesian.v2.ext".into(), "{corrupt".into());
        let mut kind = None;
        assert!(
            enrich_record_metadata("Valid note.", &[], None, &mut kind, &mut metadata).is_err()
        );
    }

    #[test]
    fn infer_record_kind_sets_record_only_with_evidence_ref() {
        assert_eq!(
            infer_record_kind("Verified deploy", "Reference", Some("commit:abc123")),
            RecordKind::Record
        );
        assert_eq!(
            infer_record_kind("Verified deploy", "Reference", Some("   ")),
            RecordKind::State
        );
        assert_eq!(
            infer_record_kind("Outage happened yesterday", "Incident", None),
            RecordKind::History
        );
    }

    #[test]
    fn auto_link_candidates_enforces_tenant_isolation_and_chunk_part_of() {
        let candidates = vec![
            LinkCandidate {
                node_id: "doc:a#chunk-1".into(),
                score: 0.90,
                tenant_partition: Some("alice:personal".into()),
                project: Some("proj-a".into()),
                entity_refs: vec!["Qdrant".into()],
                tags: vec![],
                entity_kind: Some("memory".into()),
                state: Some("active".into()),
            },
            LinkCandidate {
                node_id: "doc:other-tenant".into(),
                score: 0.99,
                tenant_partition: Some("bob:personal".into()),
                project: Some("proj-a".into()),
                entity_refs: vec!["Qdrant".into()],
                tags: vec![],
                entity_kind: Some("memory".into()),
                state: Some("active".into()),
            },
            LinkCandidate {
                node_id: "doc:peer-strong".into(),
                score: 0.88,
                tenant_partition: Some("alice:personal".into()),
                project: Some("proj-a".into()),
                entity_refs: vec![],
                tags: vec![],
                entity_kind: Some("memory".into()),
                state: Some("active".into()),
            },
            LinkCandidate {
                node_id: "doc:peer-shared".into(),
                score: 0.81,
                tenant_partition: Some("alice:personal".into()),
                project: Some("proj-a".into()),
                entity_refs: vec!["Qdrant".into()],
                tags: vec![],
                entity_kind: Some("memory".into()),
                state: Some("active".into()),
            },
            LinkCandidate {
                node_id: "doc:peer-unshared".into(),
                score: 0.81,
                tenant_partition: Some("alice:personal".into()),
                project: Some("proj-a".into()),
                entity_refs: vec!["Other".into()],
                tags: vec![],
                entity_kind: Some("memory".into()),
                state: Some("active".into()),
            },
        ];

        let links = auto_link_candidates(
            "doc:a#chunk-2",
            Some("memory"),
            Some("alice:personal"),
            Some("proj-a"),
            &["Qdrant".into()],
            &[],
            &candidates,
            &[],
            0.80,
            3,
        );
        assert!(
            links
                .iter()
                .any(|r| r.predicate == "part_of" && r.object == "node:doc:a#chunk-1")
        );
        assert!(
            links
                .iter()
                .any(|r| r.predicate == "extends" && r.object == "node:doc:peer-strong")
        );
        assert!(
            links
                .iter()
                .any(|r| r.predicate == "complements" && r.object == "node:doc:peer-shared")
        );
        assert!(!links.iter().any(|r| r.object.contains("other-tenant")));
        assert!(!links.iter().any(|r| r.object.contains("peer-unshared")));
    }

    #[test]
    fn extract_event_start_skips_invalid_calendar_dates() {
        assert_eq!(
            extract_event_start("Bad date 2025-02-31, real date 2026-01-15.", None),
            Some("2026-01-15T00:00:00Z".into())
        );
        assert_eq!(extract_event_start("No date here.", None), None);
    }

    #[test]
    fn format_node_endpoint_preserves_existing_prefixes() {
        assert_eq!(format_node_endpoint("node:abc123"), "node:abc123");
        assert_eq!(format_node_endpoint("work_item:task-1"), "work_item:task-1");
        assert_eq!(format_node_endpoint("my-node"), "node:my-node");
        assert_eq!(
            format_node_endpoint("  doc:a#chunk-1 "),
            "node:doc:a#chunk-1"
        );
    }

    #[test]
    fn auto_link_candidates_avoids_double_node_prefix() {
        let candidates = vec![LinkCandidate {
            node_id: "node:peer-hash".into(),
            score: 0.92,
            tenant_partition: Some("alice:personal".into()),
            project: Some("ops".into()),
            entity_refs: vec![],
            tags: vec![],
            entity_kind: Some("memory".into()),
            state: Some("active".into()),
        }];
        let links = auto_link_candidates(
            "node:src-hash",
            Some("memory"),
            Some("alice:personal"),
            Some("ops"),
            &[],
            &[],
            &candidates,
            &[],
            0.80,
            3,
        );
        assert_eq!(links.len(), 1);
        assert_eq!(links[0].object, "node:peer-hash");
        assert!(!links[0].object.starts_with("node:node:"));
    }
}
