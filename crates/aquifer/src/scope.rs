// SPDX-License-Identifier: Apache-2.0

use sha2::{Digest, Sha256};

use crate::{MemoryError, MemoryRecord, MemoryResult, SHARED_PROJECT, UNTAGGED_PROJECT_LABEL};

/// Namespace and provenance carried by an OCF 0.2 snapshot entry.
#[derive(
    Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize, schemars::JsonSchema,
)]
pub struct EntryProvenance {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub namespace: Option<String>,
    #[serde(default = "initial_version")]
    pub version: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub author_id: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub access_list: Vec<String>,
}

fn initial_version() -> u64 {
    1
}

impl Default for EntryProvenance {
    fn default() -> Self {
        Self {
            namespace: None,
            version: 1,
            author_id: None,
            access_list: Vec::new(),
        }
    }
}

impl EntryProvenance {
    pub fn from_record(record: &MemoryRecord) -> Self {
        Self {
            namespace: record.project.clone(),
            author_id: record.author_id.clone(),
            version: record
                .metadata
                .get("artesian.ocf_version")
                .or_else(|| record.metadata.get("version"))
                .and_then(|v| v.parse().ok())
                .unwrap_or(1),
            access_list: record
                .metadata
                .get("access_list")
                .and_then(|list| serde_json::from_str(list).ok())
                .unwrap_or_default(),
        }
    }

    /// Enforce namespace isolation before considering any OCF access-list grant.
    pub fn visible_in(
        &self,
        default_namespace: Option<&str>,
        namespace: &str,
        principal: &str,
    ) -> bool {
        let own = self
            .namespace
            .as_deref()
            .or(default_namespace)
            .unwrap_or(SHARED_PROJECT);
        match (
            ResolvedScope::for_project(namespace),
            ResolvedScope::for_project(own),
        ) {
            (Ok(Some(scope)), Ok(Some(source))) => {
                scope.owner == principal
                    && scope.boundary_id.is_some()
                    && scope.boundary_id == source.boundary_id
                    && scope
                        .readable_namespaces()
                        .any(|allowed| allowed == source.namespace_path)
            }
            (Ok(None), Ok(None)) => {
                own == namespace
                    || own == SHARED_PROJECT
                    || self
                        .access_list
                        .iter()
                        .any(|allowed| allowed == namespace || allowed == principal)
            }
            _ => false,
        }
    }
}

/// A canonical namespace and its storage boundary. The bare work route needs an organization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedScope {
    pub collection: String,
    pub owner: String,
    pub boundary_id: Option<String>,
    pub namespace_path: String,
    pub general_namespace: Option<String>,
}

impl ResolvedScope {
    pub fn parse(namespace: &str) -> MemoryResult<Self> {
        let parts: Vec<_> = namespace.split('/').collect();
        let invalid = || MemoryError::InvalidFile("invalid hierarchical namespace".into());
        if parts.iter().any(|part| {
            part.is_empty()
                || matches!(*part, "." | "..")
                || !part
                    .chars()
                    .all(|c| c.is_alphanumeric() || matches!(c, '-' | '_' | '.'))
        }) {
            return Err(invalid());
        }
        let (collection, owner, domain, leaf) = match parts.as_slice() {
            [collection, owner, "work"] => {
                return Ok(Self {
                    collection: (*collection).into(),
                    owner: (*owner).into(),
                    boundary_id: None,
                    namespace_path: namespace.into(),
                    general_namespace: None,
                });
            }
            [collection, owner, "work", org] => {
                (*collection, *owner, format!("work/{org}"), "general")
            }
            [collection, owner, "work", org, leaf] => {
                (*collection, *owner, format!("work/{org}"), *leaf)
            }
            [collection, owner] | [collection, owner, "personal" | "general"] => {
                (*collection, *owner, "personal".into(), "general")
            }
            [collection, owner, "personal", leaf] => {
                (*collection, *owner, "personal".into(), *leaf)
            }
            _ => return Err(invalid()),
        };
        let root = format!("{collection}/{owner}/{domain}");
        Ok(Self {
            collection: collection.into(),
            owner: owner.into(),
            boundary_id: Some(format!("{owner}:{}", domain.replace('/', ":"))),
            namespace_path: format!("{root}/{leaf}"),
            general_namespace: Some(format!("{root}/general")),
        })
    }

    pub fn for_project(project: &str) -> MemoryResult<Option<Self>> {
        project
            .contains('/')
            .then(|| Self::parse(project))
            .transpose()
    }

    pub fn readable_namespaces(&self) -> impl Iterator<Item = &str> {
        self.general_namespace.iter().flat_map(|general| {
            [
                Some(self.namespace_path.as_str()),
                (general != &self.namespace_path).then_some(general.as_str()),
            ]
            .into_iter()
            .flatten()
        })
    }

    pub fn point_digest(&self, logical_id: &str) -> MemoryResult<String> {
        let boundary = self
            .boundary_id
            .as_ref()
            .ok_or_else(|| MemoryError::InvalidFile("namespace requires an organization".into()))?;
        let mut hash = Sha256::new();
        hash.update(b"artesian:point:v1\0");
        for field in [boundary.as_str(), &self.namespace_path, logical_id] {
            hash.update((field.len() as u64).to_be_bytes());
            hash.update(field.as_bytes());
        }
        Ok(format!("{:x}", hash.finalize()))
    }
}

pub fn project_union_labels(project: &str) -> Vec<String> {
    match ResolvedScope::for_project(project) {
        Ok(Some(scope)) => scope.readable_namespaces().map(str::to_owned).collect(),
        Ok(None) if project == SHARED_PROJECT => {
            vec![project.into(), UNTAGGED_PROJECT_LABEL.into()]
        }
        Ok(None) => vec![
            project.into(),
            SHARED_PROJECT.into(),
            UNTAGGED_PROJECT_LABEL.into(),
        ],
        Err(_) => Vec::new(),
    }
}

pub(crate) fn matches_project(record: &MemoryRecord, project: &str) -> bool {
    match ResolvedScope::for_project(project) {
        Ok(Some(scope)) => record.project.as_deref().is_some_and(|path| {
            scope.readable_namespaces().any(|allowed| path == allowed)
                && record.user_id.as_deref() == Some(scope.owner.as_str())
        }),
        Ok(None) => record
            .project
            .as_deref()
            .is_none_or(|path| path == project || path == SHARED_PROJECT),
        Err(_) => false,
    }
}

pub(crate) fn canonicalize_project(
    project: &mut Option<String>,
    owner: &mut Option<String>,
) -> MemoryResult<()> {
    let Some(scope) = ResolvedScope::for_project(project.as_deref().unwrap_or_default())? else {
        return Ok(());
    };
    if scope.boundary_id.is_none() || owner.as_ref().is_some_and(|owner| owner != &scope.owner) {
        return Err(MemoryError::InvalidFile(
            "namespace requires a matching owner and a complete boundary".into(),
        ));
    }
    *project = Some(scope.namespace_path);
    *owner = Some(scope.owner);
    Ok(())
}

pub(crate) fn is_memory_entity(kind: &str) -> bool {
    matches!(
        kind,
        crate::constants::ENTITY_KIND_MEMORY
            | "okf_concept"
            | crate::constants::COMMUNITY_REPORT_ENTITY_KIND
    )
}

impl MemoryRecord {
    pub fn is_memory_entity(&self) -> bool {
        self.metadata
            .get("entity_kind")
            .is_none_or(|kind| is_memory_entity(kind))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn work_routes_resolve_only_with_an_organization() {
        let route = ResolvedScope::parse("personal/alice/work").unwrap();
        assert_eq!(route.readable_namespaces().count(), 0);
        let root = ResolvedScope::parse("personal/alice/work/acme").unwrap();
        assert_eq!(root.namespace_path, "personal/alice/work/acme/general");
        let project = ResolvedScope::parse("personal/alice/work/acme/projA").unwrap();
        assert_eq!(project.boundary_id.as_deref(), Some("alice:work:acme"));
        assert_eq!(
            project.readable_namespaces().collect::<Vec<_>>(),
            [
                "personal/alice/work/acme/projA",
                "personal/alice/work/acme/general"
            ]
        );
        assert_ne!(
            root.point_digest("id").unwrap(),
            project.point_digest("id").unwrap()
        );
        assert_eq!(
            ResolvedScope::parse("personal/alice")
                .unwrap()
                .boundary_id
                .as_deref(),
            Some("alice:personal")
        );
        assert!(ResolvedScope::parse("personal/alice/work/../projA").is_err());
    }
}
