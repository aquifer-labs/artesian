// SPDX-License-Identifier: Apache-2.0

//! Helpers shared by the SQL-backed vector stores (`sqlite_vec` and `pgvector`).

use serde_json::Value;

pub(crate) const CONTROL_TABLE_NAME: &str = "_artesian_control_v1";

pub(crate) fn point_node_id(payload: &Value) -> &str {
    payload
        .get("node_id")
        .and_then(Value::as_str)
        .unwrap_or_default()
}

pub(crate) fn point_content(payload: &Value) -> &str {
    payload
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or_default()
}

pub(crate) fn upsert_conflict_clause(insert_only: bool, excluded_keyword: &str) -> String {
    if insert_only {
        "DO NOTHING".to_string()
    } else {
        format!(
            "DO UPDATE SET node_id = {excluded_keyword}.node_id, payload = {excluded_keyword}.payload"
        )
    }
}

pub(crate) fn distance_to_score(distance: f64) -> f32 {
    (1.0 / (1.0 + distance.max(0.0))) as f32
}

#[cfg(feature = "pgvector")]
pub(crate) fn filter_where_clause(parts: &[String]) -> String {
    if parts.is_empty() {
        String::new()
    } else {
        format!("WHERE {}", parts.join(" AND "))
    }
}

#[cfg(feature = "pgvector")]
pub(crate) fn filter_and_clause(parts: &[String]) -> String {
    if parts.is_empty() {
        String::new()
    } else {
        format!("AND {}", parts.join(" AND "))
    }
}
