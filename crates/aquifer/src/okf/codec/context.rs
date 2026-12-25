// SPDX-License-Identifier: Apache-2.0

use chrono::{DateTime, Utc};
use schemars::JsonSchema;
use serde::Serialize;
use serde_yaml::{Mapping, Value};

use crate::{MemoryRecord, MemoryState};

use super::{
    digest, document, generated_time, generation_actor, items, original, record_title, record_type,
    string,
};

/// Compact OKF presentation metadata. Trust describes dated statements in the document.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, JsonSchema)]
pub struct OkfContext {
    pub concept_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// Defaults to stable. Unrecognized statuses remain visible.
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub superseded_by: Option<String>,
    /// One of unverified, machine-confirmed, or human-reviewed.
    pub trust: String,
    /// One of fresh, stale, or malformed when a review deadline was supplied.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub freshness: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stale_after: Option<String>,
}

/// Read the OKF 0.3 trust, freshness and lifecycle fields for a search result.
pub fn okf_context(record: &MemoryRecord, native_bundle: bool) -> Option<OkfContext> {
    context_at(record, Utc::now(), native_bundle)
}

pub(in crate::okf) fn okf_context_at(
    record: &MemoryRecord,
    now: DateTime<Utc>,
    native_bundle: bool,
) -> Option<OkfContext> {
    context_at(record, now, native_bundle)
}

fn present(value: Option<&Value>) -> Option<&Value> {
    value.filter(|v| match v {
        Value::Null => false,
        Value::String(s) => !s.trim().is_empty(),
        Value::Sequence(s) => !s.is_empty(),
        _ => true,
    })
}

pub(super) fn declared_status(fields: &Mapping) -> &str {
    present(fields.get("status")).map_or("stable", |v| v.as_str().unwrap_or("unknown"))
}

fn trust(fields: &Mapping) -> &'static str {
    // A generation entry without its required actor is absent (§11.2). With a known actor
    // but no usable change time, current verification cannot be established.
    let generated = present(fields.get("generated")).filter(|g| string(g.get("by")).is_some());
    let after = if let Some(generated) = generated {
        let Some(at) = generated.get("at").and_then(generated_time) else {
            return "unverified";
        };
        Some(at)
    } else {
        None
    };
    let mut tier = "unverified";
    for event in items(fields.get("verified")) {
        let (Some(by), Some(at)) = (
            string(event.get("by")),
            event.get("at").and_then(generated_time),
        ) else {
            continue;
        };
        if after.is_some_and(|last_change| at < last_change) {
            continue;
        }
        if let Some(person) = by.strip_prefix("human:") {
            if !person.trim().is_empty() {
                return "human-reviewed";
            }
        } else {
            tier = "machine-confirmed";
        }
    }
    tier
}

fn context_at(
    record: &MemoryRecord,
    now: DateTime<Utc>,
    native_bundle: bool,
) -> Option<OkfContext> {
    let source = original(record).filter(|s| !s.synthetic);
    let doc = match &source {
        Some(s) => Some(document(&s.prefix).ok()??),
        None if native_bundle
            || record
                .metadata
                .get("okf_type")
                .is_some_and(|s| !s.trim().is_empty()) =>
        {
            None
        }
        None => return None,
    };
    let empty = Mapping::new();
    let fields = doc.as_ref().map_or(&empty, |d| &d.fields);
    let stated = declared_status(fields);
    let status = match (record.state, stated) {
        (MemoryState::Archived | MemoryState::Retracted, "stable" | "draft") => "deprecated",
        (MemoryState::Active, "stable" | "draft") => stated,
        (MemoryState::Active, _) => "stable",
        _ => stated,
    };
    let review = present(fields.get("stale_after"));
    let freshness = review.map(|value| match generated_time(value) {
        Some(cutoff) if now >= cutoff => "stale",
        Some(_) => "fresh",
        None => "malformed",
    });
    let writer_changed =
        generation_actor(fields) != record.author_id.as_deref().filter(|s| !s.trim().is_empty());
    let text_changed = fields.contains_key("verified")
        && source
            .as_ref()
            .is_some_and(|s| s.body_sha256 != digest(record.content.as_bytes()));
    Some(OkfContext {
        concept_type: record_type(record).to_owned(),
        title: if source.is_some() {
            record
                .metadata
                .get("heading")
                .cloned()
                .or_else(|| string(fields.get("title")).map(str::to_owned))
        } else {
            record_title(record)
        },
        status: status.to_owned(),
        superseded_by: (status == "deprecated" && stated == "deprecated")
            .then(|| string(fields.get("superseded_by")).map(str::to_owned))
            .flatten(),
        trust: if text_changed || writer_changed {
            "unverified"
        } else {
            trust(fields)
        }
        .to_owned(),
        freshness: freshness.map(str::to_owned),
        stale_after: review.and_then(Value::as_str).map(str::to_owned),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::okf::codec::parse_record;
    use std::path::Path;

    fn evaluate(front: &str) -> OkfContext {
        let r = parse_record(
            Path::new("one.md"),
            &format!("---\ntype: Widget\n{front}\n---\ntext"),
        )
        .unwrap()
        .unwrap();
        context_at(&r, "2025-02-01T00:00:00Z".parse().unwrap(), true).unwrap()
    }

    #[test]
    fn only_dated_current_events_from_named_people_can_grant_human_review() {
        let generator = "generated: {by: 'human:author', at: '2025-01-02T00:00:00Z'}";
        let machine = "  - {by: 'team:operators', at: '2025-01-02'}";
        let old = "  - {by: 'human:reviewer', at: '2025-01-01'}";
        let human = "  - {by: 'human:reviewer', at: '2025-01-02T03:00:00+03:00'}";
        assert_eq!(evaluate(generator).trust, "unverified");
        assert_eq!(
            evaluate(&format!("{generator}\nverified:\n{old}")).trust,
            "unverified"
        );
        assert_eq!(
            evaluate(&format!("{generator}\nverified:\n{old}\n{machine}")).trust,
            "machine-confirmed"
        );
        assert_eq!(
            evaluate(&format!("{generator}\nverified:\n{machine}\n{human}")).trust,
            "human-reviewed"
        );
        assert_eq!(
            evaluate("verified: {by: 'human:reviewer', at: '2025-01-02'}").trust,
            "human-reviewed"
        );
        assert_eq!(
            evaluate("verified: {by: 'custom:agent', at: '2025-01-02'}").trust,
            "machine-confirmed"
        );
        for ignored in ["future", "{}", "{at: '2025-01-02'}"] {
            assert_eq!(
                evaluate(&format!(
                    "generated: {ignored}\nverified: {{by: 'human:reviewer', at: '2025-02-01'}}"
                ))
                .trust,
                "human-reviewed"
            );
        }
        for invalid in ["{by: 'team:ops'}", "{by: 'team:ops', at: 'no timestamp'}"] {
            assert_eq!(
                evaluate(&format!(
                    "generated: {invalid}\nverified: {{by: 'human:reviewer', at: '2025-02-01'}}"
                ))
                .trust,
                "unverified"
            );
        }
        assert_eq!(
            evaluate("verified: {by: 'human:', at: '2025-02-01'}").trust,
            "unverified"
        );
        assert_eq!(
            evaluate("verified: {by: 'human:a', at: '2025-02-01T00:00:00'}").trust,
            "unverified"
        );
    }

    #[test]
    fn review_deadline_and_status_follow_the_frontmatter_without_claiming_attestation() {
        assert_eq!(
            evaluate("stale_after: '2025-02-01'").freshness.as_deref(),
            Some("stale")
        );
        assert_eq!(
            evaluate("stale_after: '2025-02-01T01:00:01+01:00'")
                .freshness
                .as_deref(),
            Some("fresh")
        );
        assert_eq!(
            evaluate("stale_after: '2025-02-01T00:00:00'")
                .freshness
                .as_deref(),
            Some("malformed")
        );
        assert_eq!(
            evaluate("stale_after: false").freshness.as_deref(),
            Some("malformed")
        );
        assert_eq!(evaluate("stale_after: []").freshness, None);
        assert_eq!(evaluate("status: future").status, "future");
        assert_eq!(evaluate("status: false").status, "unknown");
        assert_eq!(
            evaluate("status: deprecated\nsuperseded_by: other.md")
                .superseded_by
                .as_deref(),
            Some("other.md")
        );
        assert_eq!(
            evaluate("status: stable\nsuperseded_by: other.md").superseded_by,
            None
        );
        let mut r = parse_record(
            Path::new("v.md"),
            "---\ntype: Policy\nverified: {by: 'human:a', at: '2025-01-01'}\n---\nold",
        )
        .unwrap()
        .unwrap();
        assert_eq!(okf_context(&r, true).unwrap().trust, "human-reviewed");
        r.content = "new statement".into();
        assert_eq!(okf_context(&r, true).unwrap().trust, "unverified");
    }
}
