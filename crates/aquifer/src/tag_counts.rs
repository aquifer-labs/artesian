// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, HashMap, HashSet};

use serde::Serialize;

use crate::{MemoryQuery, MemoryRecord, MemoryState, SHARED_PROJECT, files::matches_tenancy};

/// The number of active logical memories carrying an exact stored tag.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, schemars::JsonSchema)]
pub struct TagCount {
    pub tag: String,
    pub count: usize,
}

#[derive(PartialEq, Eq, Hash)]
struct LogicalNode {
    project: String,
    user_id: Option<String>,
    scope: Option<&'static str>,
    agent_id: Option<String>,
    session_id: Option<String>,
    task_id: Option<String>,
    node_id: String,
}

#[derive(Default)]
pub(crate) struct TagCounts {
    tags_by_node: HashMap<LogicalNode, HashSet<String>>,
}

impl TagCounts {
    pub(crate) fn add(&mut self, mut record: MemoryRecord, query: &MemoryQuery) {
        if record.state != MemoryState::Active
            || record.tags.is_empty()
            || !matches_tenancy(&record, query)
            || !query.matches_record_kind(&record)
        {
            return;
        }
        let key = LogicalNode {
            project: record.project.unwrap_or_else(|| SHARED_PROJECT.to_owned()),
            user_id: record.user_id,
            scope: record.scope.map(crate::MemoryScope::as_str),
            agent_id: record.agent_id,
            session_id: record.session_id,
            task_id: record.task_id,
            node_id: record
                .metadata
                .remove("parent_node")
                .unwrap_or(record.node_id),
        };
        self.tags_by_node
            .entry(key)
            .or_default()
            .extend(record.tags);
    }

    pub(crate) fn finish(self) -> Vec<TagCount> {
        let mut counts = BTreeMap::new();
        for tags in self.tags_by_node.into_values() {
            for tag in tags {
                *counts.entry(tag).or_default() += 1;
            }
        }
        counts
            .into_iter()
            .map(|(tag, count)| TagCount { tag, count })
            .collect()
    }
}

pub(crate) fn count_records(
    records: impl IntoIterator<Item = MemoryRecord>,
    query: &MemoryQuery,
) -> Vec<TagCount> {
    let mut counter = TagCounts::default();
    for record in records {
        counter.add(record, query);
    }
    counter.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MemoryId, MemoryTier};

    #[test]
    fn count_active_logical_nodes_once_across_duplicate_tags_and_chunks() {
        let mut query = MemoryQuery::new("").with_project("demo");
        query.user_id = Some("reader".into());
        let mut records = Vec::new();
        for (node_id, project, owner, state) in [
            ("child-1", "demo", "reader", MemoryState::Active),
            ("child-2", "demo", "reader", MemoryState::Active),
            ("shared", "shared", "reader", MemoryState::Active),
            ("wrong-owner", "demo", "other", MemoryState::Active),
            ("wrong-project", "other", "reader", MemoryState::Active),
            ("archived", "demo", "reader", MemoryState::Archived),
            ("retracted", "demo", "reader", MemoryState::Retracted),
        ] {
            let mut record = MemoryRecord::new(
                MemoryId::new(node_id),
                node_id,
                "synthetic tag fixture",
                vec!["green".into(), "green".into()],
                BTreeMap::new(),
                MemoryTier::L1Atom,
            );
            if node_id.starts_with("child-") {
                record
                    .metadata
                    .insert("parent_node".into(), "parent".into());
            }
            record.project = Some(project.into());
            record.user_id = Some(owner.into());
            record.state = state;
            records.push(record);
        }
        assert_eq!(
            count_records(records, &query),
            [TagCount {
                tag: "green".into(),
                count: 2
            }]
        );
    }
}
