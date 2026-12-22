// SPDX-License-Identifier: Apache-2.0

//! Opt-in per-project tag normalization and validation schema.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{MemoryError, MemoryResult};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum TagSchemaMode {
    #[default]
    Warn,
    Reject,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum TagSeparatorStyle {
    Kebab,
    Snake,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
pub struct TagSchema {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_namespaces: Vec<String>,
    #[serde(default)]
    pub normalize_case: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normalize_separators: Option<TagSeparatorStyle>,
    #[serde(default = "default_trim_whitespace")]
    pub trim_whitespace: bool,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub aliases: BTreeMap<String, String>,
    /// Namespace prefix (e.g. `"object:"`) mapped to a simple anchored character-class pattern
    /// (e.g. `"^[a-z0-9-]+$"`), glob (`*`/`?`), or named preset (`kebab`, `snake`, `slug`, `alnum`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub patterns: BTreeMap<String, String>,
    #[serde(default)]
    pub mode: TagSchemaMode,
}

fn default_trim_whitespace() -> bool {
    true
}

impl TagSchema {
    pub fn is_empty(&self) -> bool {
        self.allowed_namespaces.is_empty()
            && !self.normalize_case
            && self.normalize_separators.is_none()
            && self.trim_whitespace
            && self.aliases.is_empty()
            && self.patterns.is_empty()
    }

    pub fn validate_definition(&self) -> Result<(), String> {
        for (namespace, pattern) in &self.patterns {
            if namespace.trim().is_empty() {
                return Err("tag_schema.patterns contains an empty namespace key".into());
            }
            validate_pattern(pattern)
                .map_err(|reason| format!("tag_schema.patterns[{namespace:?}]: {reason}"))?;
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
            trim_whitespace: override_schema.trim_whitespace,
            aliases,
            patterns,
            mode: if override_schema.mode == TagSchemaMode::Reject {
                TagSchemaMode::Reject
            } else {
                self.mode
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TagValidationOutcome {
    pub tags: Vec<String>,
    pub warnings: Vec<String>,
}

/// Normalize and validate tags against an opt-in [`TagSchema`].
///
/// In `Warn` mode, violations are returned in `outcome.warnings` and the normalized tags are
/// preserved. In `Reject` mode, the first set of violations fails with [`MemoryError::InvalidFile`].
pub fn apply_tag_schema(tags: &[String], schema: &TagSchema) -> MemoryResult<TagValidationOutcome> {
    if schema.is_empty() {
        return Ok(TagValidationOutcome {
            tags: tags.to_vec(),
            warnings: Vec::new(),
        });
    }

    let mut normalized = Vec::with_capacity(tags.len());
    let mut seen = BTreeSet::new();
    let mut warnings = Vec::new();

    for raw in tags {
        let mut tag = if schema.trim_whitespace {
            raw.trim().to_string()
        } else {
            raw.clone()
        };
        if tag.is_empty() {
            continue;
        }
        if let Some(mapped) = schema.aliases.get(&tag) {
            tag = mapped.clone();
        }
        if schema.normalize_case {
            tag = tag.to_lowercase();
        }
        if let Some(style) = schema.normalize_separators {
            tag = normalize_tag_separators(&tag, style);
        }
        if let Some(mapped) = schema.aliases.get(&tag) {
            tag = mapped.clone();
        }

        if !schema.allowed_namespaces.is_empty() {
            let allowed = schema.allowed_namespaces.iter().any(|entry| {
                if entry.ends_with(':') {
                    tag.starts_with(entry.as_str())
                } else {
                    tag == *entry
                }
            });
            if !allowed {
                warnings.push(format!(
                    "tag {tag:?} is outside allowed namespaces {:?}",
                    schema.allowed_namespaces
                ));
            }
        }

        for (prefix, pattern) in &schema.patterns {
            if let Some(value) = tag.strip_prefix(prefix.as_str())
                && !matches_pattern(pattern, value)
            {
                warnings.push(format!(
                    "tag {tag:?} value {value:?} does not match pattern {pattern:?} for prefix {prefix:?}"
                ));
            }
        }

        if seen.insert(tag.clone()) {
            normalized.push(tag);
        }
    }

    if schema.mode == TagSchemaMode::Reject && !warnings.is_empty() {
        return Err(MemoryError::InvalidFile(format!(
            "tag schema validation failed: {}",
            warnings.join("; ")
        )));
    }

    Ok(TagValidationOutcome {
        tags: normalized,
        warnings,
    })
}

fn normalize_tag_separators(tag: &str, style: TagSeparatorStyle) -> String {
    let (prefix, body) = match tag.split_once(':') {
        Some((ns, rest)) => (Some(ns), rest),
        None => (None, tag),
    };
    let target = match style {
        TagSeparatorStyle::Kebab => '-',
        TagSeparatorStyle::Snake => '_',
    };
    let mut normalized = String::with_capacity(body.len());
    let mut prev_sep = false;
    for ch in body.chars() {
        let is_sep = ch == '-' || ch == '_' || ch.is_whitespace();
        if is_sep {
            if !prev_sep && !normalized.is_empty() {
                normalized.push(target);
            }
            prev_sep = true;
        } else {
            normalized.push(ch);
            prev_sep = false;
        }
    }
    let trimmed = normalized.trim_end_matches(target);
    match prefix {
        Some(ns) => format!("{ns}:{trimmed}"),
        None => trimmed.to_string(),
    }
}

fn validate_pattern(pattern: &str) -> Result<(), String> {
    let trimmed = pattern.trim();
    if trimmed.is_empty() {
        return Err("pattern must not be empty".into());
    }
    if matches!(trimmed, "kebab" | "slug" | "snake" | "alnum") {
        return Ok(());
    }
    if let Some(class) = parse_anchored_char_class(trimmed) {
        if class.is_empty() {
            return Err("empty character class".into());
        }
        return Ok(());
    }
    if trimmed.contains('^')
        || trimmed.contains('[')
        || trimmed.contains(']')
        || trimmed.contains('$')
    {
        return Err(
            "unsupported pattern syntax; use preset (kebab|snake|slug|alnum), glob (*|?), or anchored class ^[a-z0-9-]+$".into(),
        );
    }
    Ok(())
}

fn matches_pattern(pattern: &str, value: &str) -> bool {
    let trimmed = pattern.trim();
    match trimmed {
        "kebab" | "slug" => {
            !value.is_empty()
                && !value.starts_with('-')
                && !value.ends_with('-')
                && value
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
        }
        "snake" => {
            !value.is_empty()
                && !value.starts_with('_')
                && !value.ends_with('_')
                && value
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
        }
        "alnum" => !value.is_empty() && value.chars().all(|c| c.is_ascii_alphanumeric()),
        _ => {
            if let Some(spec) = parse_anchored_char_class(trimmed) {
                if spec.require_non_empty && value.is_empty() {
                    return false;
                }
                return value.chars().all(|ch| char_in_class(ch, &spec.chars));
            }
            wildcard_match(trimmed, value)
        }
    }
}

struct CharClassSpec {
    chars: Vec<char>,
    require_non_empty: bool,
}

impl CharClassSpec {
    fn is_empty(&self) -> bool {
        self.chars.is_empty()
    }
}

fn parse_anchored_char_class(pattern: &str) -> Option<CharClassSpec> {
    let inner = pattern.strip_prefix("^[")?;
    let (body, quantifier) = if let Some(rest) = inner.strip_suffix("]+$") {
        (rest, true)
    } else {
        (inner.strip_suffix("]*$")?, false)
    };
    let raw: Vec<char> = body.chars().collect();
    let mut chars = Vec::new();
    let mut i = 0;
    while i < raw.len() {
        if i + 2 < raw.len() && raw[i + 1] == '-' {
            let start = raw[i];
            let end = raw[i + 2];
            if start <= end && start.is_ascii() && end.is_ascii() {
                for byte in (start as u8)..=(end as u8) {
                    chars.push(byte as char);
                }
                i += 3;
                continue;
            }
        }
        chars.push(raw[i]);
        i += 1;
    }
    Some(CharClassSpec {
        chars,
        require_non_empty: quantifier,
    })
}

fn char_in_class(ch: char, allowed: &[char]) -> bool {
    allowed.contains(&ch)
}

fn wildcard_match(pattern: &str, value: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let s: Vec<char> = value.chars().collect();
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_aliases_case_and_separators() {
        let schema = TagSchema {
            allowed_namespaces: vec!["type:".into(), "object:".into()],
            normalize_case: true,
            normalize_separators: Some(TagSeparatorStyle::Kebab),
            trim_whitespace: true,
            aliases: BTreeMap::from([("billing_service".into(), "object:billing-service".into())]),
            patterns: BTreeMap::from([("object:".into(), "^[a-z0-9-]+$".into())]),
            mode: TagSchemaMode::Reject,
        };
        schema.validate_definition().expect("valid schema");

        let outcome = apply_tag_schema(
            &[
                "  billing_service ".into(),
                "OBJECT:Auth_Service".into(),
                "type:Decision Rule".into(),
                "object:auth-service".into(),
            ],
            &schema,
        )
        .expect("normalized tags should pass");

        assert_eq!(
            outcome.tags,
            vec![
                "object:billing-service",
                "object:auth-service",
                "type:decision-rule"
            ]
        );
        assert!(outcome.warnings.is_empty());
    }

    #[test]
    fn warns_or_rejects_invalid_namespace_and_pattern() {
        let base = TagSchema {
            allowed_namespaces: vec!["object:".into()],
            patterns: BTreeMap::from([("object:".into(), "^[a-z0-9-]+$".into())]),
            mode: TagSchemaMode::Warn,
            ..TagSchema::default()
        };
        let warned =
            apply_tag_schema(&["freeform".into(), "object:Bad!".into()], &base).expect("warn mode");
        assert_eq!(warned.warnings.len(), 2);

        let strict = TagSchema {
            mode: TagSchemaMode::Reject,
            ..base
        };
        assert!(apply_tag_schema(&["object:Bad!".into()], &strict).is_err());
        assert!(apply_tag_schema(&["freeform".into()], &strict).is_err());
    }

    #[test]
    fn empty_schema_is_a_noop() {
        let tags = vec!["Alpha_Tag".into(), "freeform".into()];
        let outcome = apply_tag_schema(&tags, &TagSchema::default()).expect("noop");
        assert_eq!(outcome.tags, tags);
        assert!(outcome.warnings.is_empty());
    }
}
