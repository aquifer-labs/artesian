// SPDX-License-Identifier: Apache-2.0

use std::borrow::Cow;

use clap::ValueEnum;
use serde_json::{Map, Value};

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
pub(crate) enum ToolNames {
    #[default]
    Auto,
    Dotted,
    Underscore,
}

impl ToolNames {
    pub(crate) fn use_underscores(self, client_name: &str) -> bool {
        match self {
            Self::Auto => client_name.to_ascii_lowercase().contains("antigravity"),
            Self::Dotted => false,
            Self::Underscore => true,
        }
    }
}

pub(crate) fn sanitize_name(name: &str) -> String {
    name.chars()
        .map(|ch| match ch {
            'A'..='Z' | 'a'..='z' | '0'..='9' | '_' | '-' => ch,
            _ => '_',
        })
        .collect()
}

pub(crate) fn rewrite_tool_references(
    description: Cow<'static, str>,
    aliases: &[(&str, &str)],
) -> Cow<'static, str> {
    // Keep dotted domains, addresses, and paths together when checking for a tool name.
    let identifier_char =
        |ch: char| ch.is_alphanumeric() || matches!(ch, '.' | '_' | '-' | ':' | '/' | '\\' | '@');
    let mut rewritten = String::new();
    let mut offset = 0;
    let mut end = 0;
    for part in description.split_inclusive(|ch| !identifier_char(ch)) {
        let name = part.trim_end_matches(|ch| ch == '.' || ch == ':' || !identifier_char(ch));
        if name.contains('.')
            && let Some((_, alias)) = aliases.iter().find(|(key, _)| *key == name)
        {
            rewritten.push_str(&description[end..offset]);
            rewritten.push_str(alias);
            end = offset + name.len();
        }
        offset += part.len();
    }
    if end == 0 {
        return description;
    }
    rewritten.push_str(&description[end..]);
    Cow::Owned(rewritten)
}

pub(crate) fn normalize_input_schema(mut root: Map<String, Value>) -> Map<String, Value> {
    let definitions = root.remove("$defs").unwrap_or(Value::Null);
    root = normalize_object(root, &definitions, &mut Vec::new());
    root.insert("type".into(), Value::String("object".into()));
    if !root.get("properties").is_some_and(Value::is_object) {
        root.insert("properties".into(), Value::Object(Map::new()));
    }
    root
}

fn normalize_object<'a>(
    mut schema: Map<String, Value>,
    definitions: &'a Value,
    resolving: &mut Vec<&'a Value>,
) -> Map<String, Value> {
    if let Some(reference) = schema.get("$ref").and_then(Value::as_str)
        && let Some(pointer) = reference.strip_prefix("#/$defs")
        && pointer.starts_with('/')
    {
        let target = definitions.pointer(pointer);
        schema.remove("$ref");
        // Once definitions are removed, a back edge can only retain its sibling constraints.
        if let Some(target) = target
            && !resolving.iter().any(|seen| std::ptr::eq(*seen, target))
            && let Some(mut inlined) = schema_object(target)
        {
            inlined.extend(schema);
            resolving.push(target);
            let inlined = normalize_object(inlined, definitions, resolving);
            resolving.pop();
            return inlined;
        }
    }

    let non_null = schema
        .get("anyOf")
        .and_then(Value::as_array)
        .and_then(|options| match options.as_slice() {
            [first, second] if is_null_schema(first) => schema_object(second),
            [first, second] if is_null_schema(second) => schema_object(first),
            _ => None,
        });
    if let Some(mut non_null) = non_null {
        schema.remove("anyOf");
        non_null.extend(schema);
        return normalize_object(non_null, definitions, resolving);
    }

    if let Some(Value::Array(types)) = schema.get("type") {
        let non_null_type = match types.as_slice() {
            [first, second] if first == "null" => second.as_str(),
            [first, second] if second == "null" => first.as_str(),
            _ => None,
        };
        if let Some(kind) = non_null_type {
            schema.insert("type".into(), Value::String(kind.to_owned()));
        }
    }
    if matches!(
        schema.get("type").and_then(Value::as_str),
        Some("integer" | "number")
    ) {
        schema.remove("format");
    }
    for keyword in ["$defs", "$schema", "title"] {
        schema.remove(keyword);
    }

    for (keyword, value) in &mut schema {
        match keyword.as_str() {
            "properties" | "patternProperties" | "dependentSchemas" => {
                if let Some(properties) = value.as_object_mut() {
                    for schema in properties.values_mut() {
                        normalize_child(schema, definitions, resolving);
                    }
                }
            }
            "anyOf" | "allOf" | "oneOf" | "prefixItems" => {
                if let Some(schemas) = value.as_array_mut() {
                    for schema in schemas {
                        normalize_child(schema, definitions, resolving);
                    }
                }
            }
            "items"
            | "contains"
            | "additionalProperties"
            | "propertyNames"
            | "not"
            | "if"
            | "then"
            | "else"
            | "unevaluatedItems"
            | "unevaluatedProperties" => {
                normalize_child(value, definitions, resolving);
            }
            _ => {}
        }
    }

    schema
}

fn is_null_schema(value: &Value) -> bool {
    value.as_object().is_some_and(|schema| {
        schema.len() == 1 && schema.get("type").is_some_and(|kind| kind == "null")
    })
}

fn schema_object(value: &Value) -> Option<Map<String, Value>> {
    match value {
        Value::Object(schema) => Some(schema.clone()),
        Value::Bool(true) => Some(Map::new()),
        Value::Bool(false) => Some(Map::from_iter([("not".into(), Value::Object(Map::new()))])),
        _ => None,
    }
}

pub(crate) fn normalize_output_schema(mut root: Map<String, Value>) -> Map<String, Value> {
    normalize_boolean_subschemas(&mut root);
    root
}

fn normalize_boolean_subschemas(schema: &mut Map<String, Value>) {
    for (keyword, value) in schema {
        match keyword.as_str() {
            "properties" | "patternProperties" | "dependentSchemas" | "$defs" | "definitions" => {
                if let Some(entries) = value.as_object_mut() {
                    for sub in entries.values_mut() {
                        normalize_boolean_value(sub);
                    }
                }
            }
            "anyOf" | "allOf" | "oneOf" | "prefixItems" => {
                if let Some(schemas) = value.as_array_mut() {
                    for sub in schemas {
                        normalize_boolean_value(sub);
                    }
                }
            }
            "items"
            | "contains"
            | "additionalProperties"
            | "propertyNames"
            | "not"
            | "if"
            | "then"
            | "else"
            | "unevaluatedItems"
            | "unevaluatedProperties" => normalize_boolean_value(value),
            _ => {}
        }
    }
}

fn normalize_boolean_value(value: &mut Value) {
    match value {
        Value::Bool(true) => *value = Value::Object(Map::new()),
        Value::Object(map) => normalize_boolean_subschemas(map),
        _ => {}
    }
}

fn normalize_child<'a>(value: &mut Value, definitions: &'a Value, resolving: &mut Vec<&'a Value>) {
    if matches!(value, Value::Bool(true)) {
        *value = Value::Object(Map::new());
        return;
    }
    if let Some(schema) = value.as_object_mut() {
        *schema = normalize_object(std::mem::take(schema), definitions, resolving);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn rewrites_whole_tool_references_and_preserves_domains_and_paths() {
        let aliases = [
            (
                "memory.session.resume_by_task",
                "memory_session_resume_by_task",
            ),
            ("memory.session.resume", "memory_session_resume"),
            ("memory.find", "memory_find"),
        ];
        let description = "Use `memory.session.resume_by_task` and memory.find. Keep agents.md, vision.md, support.memory.find, memory.find.example, https://memory.find/a, and docs/memory.find.";
        let rewritten = rewrite_tool_references(Cow::Borrowed(description), &aliases);
        assert_eq!(
            rewritten,
            "Use `memory_session_resume_by_task` and memory_find. Keep agents.md, vision.md, support.memory.find, memory.find.example, https://memory.find/a, and docs/memory.find."
        );
    }

    #[test]
    fn normalizes_refs_and_nullability_without_changing_data_fields() {
        let schema = json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "title": "Fixture",
            "$defs": {
                "Number/Fixture": {
                    "type": ["null", "integer"], "format": "uint64", "minimum": 0
                },
                "Node": {
                    "type": "object",
                    "properties": {"next": {"$ref": "#/$defs/Node", "description": "Next node"}}
                }
            },
            "properties": {
                "title": {"type": ["string", "null"], "format": "date"},
                "before": {
                    "anyOf": [{"type": "null"}, {"$ref": "#/$defs/Number~1Fixture"}],
                    "description": "Retain this", "default": 1
                },
                "after": {
                    "anyOf": [{"type": "number", "format": "float"}, {"type": "null"}],
                    "default": 1.5
                },
                "node": {"$ref": "#/$defs/Node", "default": {"title": "Data field"}}
            },
            "required": ["title"]
        });
        let normalized = normalize_input_schema(schema.as_object().unwrap().clone());
        assert_eq!(
            Value::Object(normalized),
            json!({
                "type": "object",
                "properties": {
                    "title": {"type": "string", "format": "date"},
                    "before": {
                        "type": "integer", "minimum": 0, "description": "Retain this", "default": 1
                    },
                    "after": {"type": "number", "default": 1.5},
                    "node": {
                        "type": "object",
                        "properties": {"next": {"description": "Next node"}},
                        "default": {"title": "Data field"}
                    }
                },
                "required": ["title"]
            })
        );
        assert_eq!(
            Value::Object(normalize_input_schema(Map::new())),
            json!({"type": "object", "properties": {}})
        );
    }

    #[test]
    fn converts_boolean_true_subschemas_to_empty_objects_without_touching_false() {
        let schema = json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "node": true,
                "versions": {"type": "array", "items": true},
                "choice": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "object", "properties": {"qualification": true}}
                    ]
                }
            }
        });
        let normalized = normalize_input_schema(schema.as_object().unwrap().clone());
        assert_eq!(
            Value::Object(normalized),
            json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "node": {},
                    "versions": {"type": "array", "items": {}},
                    "choice": {
                        "oneOf": [
                            {"type": "string"},
                            {"type": "object", "properties": {"qualification": {}}}
                        ]
                    }
                }
            })
        );
    }

    #[test]
    fn normalize_output_schema_preserves_refs_and_formats() {
        let schema = json!({
            "type": "object",
            "additionalProperties": false,
            "$defs": {
                "Entry": {
                    "type": "object",
                    "properties": {
                        "at": {"type": "string", "format": "date-time"},
                        "meta": true
                    }
                }
            },
            "anyOf": [
                {"$ref": "#/$defs/Entry"},
                {"type": "object", "properties": {"extra": true}}
            ]
        });
        let normalized = normalize_output_schema(schema.as_object().unwrap().clone());
        assert_eq!(
            Value::Object(normalized),
            json!({
                "type": "object",
                "additionalProperties": false,
                "$defs": {
                    "Entry": {
                        "type": "object",
                        "properties": {
                            "at": {"type": "string", "format": "date-time"},
                            "meta": {}
                        }
                    }
                },
                "anyOf": [
                    {"$ref": "#/$defs/Entry"},
                    {"type": "object", "properties": {"extra": {}}}
                ]
            })
        );
    }
}
