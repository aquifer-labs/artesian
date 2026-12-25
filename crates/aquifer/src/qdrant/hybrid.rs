// SPDX-License-Identifier: Apache-2.0

use qdrant_client::qdrant::{
    CollectionParams, CreateCollectionBuilder, IdfParams, Modifier, NamedVectors, SearchParams,
    SparseVectorParams, SparseVectorsConfigBuilder, Vector, Vectors, VectorsConfigBuilder,
    vectors_config,
};

use super::*;

pub(super) const DENSE: &str = "dense";
const LEXICAL: &str = "lexical_v1";

#[derive(Clone, Copy)]
pub(super) struct Layout {
    pub(super) dimensions: Option<usize>,
    pub(super) named: bool,
    pub(super) lexical: bool,
}

impl Layout {
    fn from_params(params: CollectionParams) -> Self {
        let config = params.vectors_config.and_then(|config| config.config);
        let named = matches!(config, Some(vectors_config::Config::ParamsMap(_)));
        let dense = match config {
            Some(vectors_config::Config::Params(vector)) => Some(vector),
            Some(vectors_config::Config::ParamsMap(mut vectors)) => vectors.map.remove(DENSE),
            None => None,
        };
        let lexical = named
            && params
                .sparse_vectors_config
                .and_then(|mut config| config.map.remove(LEXICAL))
                .is_some_and(|params| params.modifier == Some(Modifier::Idf as i32));
        Self {
            dimensions: dense.and_then(|vector| usize::try_from(vector.size).ok()),
            named,
            lexical,
        }
    }
}

pub(super) fn configure(
    builder: CreateCollectionBuilder,
    dense: VectorParamsBuilder,
) -> CreateCollectionBuilder {
    let mut vectors = VectorsConfigBuilder::default();
    vectors.add_named_vector_params(DENSE, dense);
    let mut sparse = SparseVectorsConfigBuilder::default();
    sparse.add_named_vector_params(
        LEXICAL,
        SparseVectorParams {
            modifier: Some(Modifier::Idf as i32),
            index: None,
        },
    );
    builder
        .vectors_config(vectors)
        .sparse_vectors_config(sparse)
}

fn sparse_encode(text: &str) -> Vec<(u32, f32)> {
    use sha2::{Digest, Sha256};
    let mut counts = BTreeMap::<u32, f32>::new();
    for token in text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|token| !token.is_empty())
    {
        let digest = Sha256::digest(token.to_lowercase().as_bytes());
        let index = u32::from_be_bytes([digest[0], digest[1], digest[2], digest[3]]);
        *counts.entry(index).or_default() += 1.0;
    }
    counts
        .into_iter()
        .map(|(index, count)| (index, 1.0 + count.ln()))
        .collect()
}

fn vectors(layout: Layout, dense: Vec<f32>, text: Option<&str>) -> Vectors {
    if !layout.named {
        return dense.into();
    }
    let mut vectors = HashMap::<String, Vector>::from([(DENSE.into(), dense.into())]);
    if layout.lexical
        && let Some(text) = text
    {
        let sparse = sparse_encode(text);
        if !sparse.is_empty() {
            vectors.insert(LEXICAL.into(), sparse.into());
        }
    }
    vectors.into()
}

pub(super) fn point(
    layout: Layout,
    id: impl Into<PointId>,
    dense: Vec<f32>,
    payload: JsonValue,
) -> MemoryResult<PointStruct> {
    let vectors = vectors(layout, dense, payload["content"].as_str());
    let payload =
        Payload::try_from(payload).map_err(|error| MemoryError::Backend(error.to_string()))?;
    Ok(PointStruct::new(id, vectors, payload))
}

pub(super) fn replica_point(layout: Layout, point: RetrievedPoint) -> MemoryResult<PointStruct> {
    use qdrant_client::qdrant::{vector_output::Vector as Output, vectors_output::VectorsOptions};
    let id = point
        .id
        .ok_or_else(|| MemoryError::InvalidFile("Qdrant replica point has no ID".into()))?;
    let dense = extract_vector(&point.vectors);
    let payload = json_from_payload(point.payload)?;
    let Some(dense) = dense else {
        return Ok(PointStruct {
            id: Some(id),
            payload: Payload::try_from(payload)
                .map_err(|error| MemoryError::Backend(error.to_string()))?
                .into(),
            vectors: Some(NamedVectors::default().into()),
        });
    };
    if layout.lexical
        && let Some(VectorsOptions::Vectors(vectors)) =
            point.vectors.and_then(|vectors| vectors.vectors_options)
        && let Some(Output::Sparse(sparse)) = vectors
            .vectors
            .get(LEXICAL)
            .and_then(|vector| vector.vector.as_ref())
    {
        let values = sparse
            .indices
            .iter()
            .copied()
            .zip(sparse.values.iter().copied())
            .collect::<Vec<_>>();
        let vectors = HashMap::<String, Vector>::from([
            (DENSE.into(), dense.into()),
            (LEXICAL.into(), values.into()),
        ]);
        let payload =
            Payload::try_from(payload).map_err(|error| MemoryError::Backend(error.to_string()))?;
        return Ok(PointStruct::new(id, vectors, payload));
    }
    self::point(layout, id, dense, payload)
}

impl QdrantVectorStore {
    pub(super) async fn vector_layout(&self, collection: &str) -> MemoryResult<Layout> {
        if let Some(layout) = self
            .vector_layouts
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .get(collection)
            .copied()
        {
            return Ok(layout);
        }
        let info = self
            .retry_request(|client| client.collection_info(collection.to_owned()))
            .await
            .map_err(qdrant_error)?;
        let params = info
            .result
            .and_then(|info| info.config)
            .and_then(|config| config.params)
            .ok_or_else(|| {
                MemoryError::Backend("Qdrant returned no collection parameters".into())
            })?;
        let layout = Layout::from_params(params);
        self.vector_layouts
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .insert(collection.to_owned(), layout);
        Ok(layout)
    }

    pub(crate) async fn exchange_point(
        &self,
        collection: &str,
        id: PointId,
        vector: Vec<f32>,
        payload: JsonValue,
    ) -> MemoryResult<PointStruct> {
        point(self.vector_layout(collection).await?, id, vector, payload)
    }

    pub(super) async fn scoped_sparse_search(
        &self,
        collection: &str,
        filter: &MemoryFilter,
        text: &str,
        limit: usize,
    ) -> MemoryResult<Option<Vec<VectorSearchHit>>> {
        let query = sparse_encode(text);
        let Some(corpus) = qdrant_filter(filter).filter(|_| !query.is_empty()) else {
            return Ok(None);
        };
        let request = QueryPointsBuilder::new(collection)
            .using(LEXICAL)
            .query(query)
            .limit(limit as u64)
            .with_payload(true)
            .filter(corpus.clone())
            .params(SearchParams {
                idf: Some(IdfParams {
                    corpus: Some(corpus),
                }),
                ..Default::default()
            });
        // The probe runs against the same endpoint as the query, including during failover.
        let response = self
            .retry_request(|client| {
                let request = request.clone();
                async move {
                    let health = client.health_check().await?;
                    Ok(if supports_scoped_idf(&health.version) {
                        Some(client.query(request).await?)
                    } else {
                        None
                    })
                }
            })
            .await;
        match response {
            Ok(Some(response)) => response
                .result
                .into_iter()
                .filter_map(|point| scored_point_to_hit(point, filter).transpose())
                .collect::<MemoryResult<Vec<_>>>()
                .map(Some),
            Ok(None) | Err(_) => Ok(None),
        }
    }
}

fn supports_scoped_idf(version: &str) -> bool {
    let mut parts = version.trim_start_matches('v').split('.');
    match (parts.next(), parts.next()) {
        (Some(major), Some(minor)) => major
            .parse::<u32>()
            .ok()
            .zip(minor.parse::<u32>().ok())
            .is_some_and(|version| version >= (1, 19)),
        _ => false,
    }
}

/// A retrieval pointer to a chunk held in an external document store.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct EvidencePointer {
    pub boundary_id: String,
    pub namespace_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tenant: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub domain: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub catalog: Option<String>,
    pub doc_id: String,
    pub chunk_id: String,
    pub sha256: String,
    pub text_sha256: String,
    pub page: Option<u32>,
    pub generation: u64,
    pub state: crate::MemoryState,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct EvidenceScopeBinding<'a> {
    boundary: &'a str,
    tenant: &'a str,
    domain: String,
    catalog: &'a str,
}

fn scope_domain(scope: &crate::ResolvedScope) -> MemoryResult<String> {
    let parts: Vec<&str> = scope.namespace_path.split('/').collect();
    match parts.as_slice() {
        [_, _, "work", org, ..] => Ok(format!("work/{org}")),
        [_, _, "personal", ..] => Ok("personal".to_string()),
        _ => Err(MemoryError::InvalidFile(
            "scope has no domain segment for evidence binding".into(),
        )),
    }
}

fn derive_evidence_binding<'a>(
    collection: &str,
    scope: &'a crate::ResolvedScope,
) -> MemoryResult<EvidenceScopeBinding<'a>> {
    let boundary = scope
        .boundary_id
        .as_deref()
        .ok_or_else(|| MemoryError::InvalidFile("scope requires a storage boundary".into()))?;
    if collection != scope.collection {
        return Err(MemoryError::InvalidFile(format!(
            "evidence collection {collection:?} does not match scope collection {:?}",
            scope.collection
        )));
    }
    Ok(EvidenceScopeBinding {
        boundary,
        tenant: &scope.owner,
        domain: scope_domain(scope)?,
        catalog: &scope.collection,
    })
}

fn evidence_payload_for_scope(
    collection: &str,
    scope: &crate::ResolvedScope,
    pointer: &EvidencePointer,
    text: &str,
) -> MemoryResult<JsonValue> {
    use sha2::{Digest, Sha256};
    let binding = derive_evidence_binding(collection, scope)?;
    if binding.boundary != pointer.boundary_id
        || scope.namespace_path != pointer.namespace_path
        || pointer
            .tenant
            .as_deref()
            .is_some_and(|tenant| tenant != binding.tenant)
        || pointer
            .domain
            .as_deref()
            .is_some_and(|domain| domain != binding.domain)
        || pointer
            .catalog
            .as_deref()
            .is_some_and(|catalog| catalog != binding.catalog)
        || pointer.doc_id.is_empty()
        || pointer.chunk_id.is_empty()
        || pointer.sha256.len() != 64
        || !pointer.sha256.bytes().all(|byte| byte.is_ascii_hexdigit())
        || pointer.text_sha256 != format!("{:x}", Sha256::digest(text.as_bytes()))
    {
        return Err(MemoryError::InvalidFile(
            "invalid evidence pointer binding".into(),
        ));
    }
    let mut payload = serde_json::to_value(pointer)?;
    payload["entity_kind"] = JsonValue::from("evidence_chunk");
    payload["tenant_partition"] = JsonValue::from(binding.boundary);
    payload["tenant"] = JsonValue::from(binding.tenant);
    payload["domain"] = JsonValue::from(binding.domain);
    payload["catalog"] = JsonValue::from(binding.catalog);
    Ok(payload)
}

impl QdrantVectorStore {
    /// Index a pointer in an explicit namespace. The source text is used only for encoding.
    pub async fn index_evidence(
        &self,
        collection: &str,
        scope: &crate::ResolvedScope,
        pointer: &EvidencePointer,
        dense: Vec<f32>,
        text: &str,
    ) -> MemoryResult<()> {
        let raw_payload = evidence_payload_for_scope(collection, scope, pointer, text)?;
        let logical_id = serde_json::to_string(&(
            "evidence_chunk",
            &pointer.doc_id,
            &pointer.chunk_id,
            pointer.generation,
        ))?;
        let digest = scope.point_digest(&logical_id)?;
        let payload = Payload::try_from(raw_payload)
            .map_err(|error| MemoryError::Backend(error.to_string()))?;
        let layout = self.vector_layout(collection).await?;
        let point = PointStruct::new(
            qdrant_point_id(&digest),
            vectors(layout, dense, Some(text)),
            payload,
        );
        self.retry_request(|client| {
            client
                .upsert_points(UpsertPointsBuilder::new(collection, vec![point.clone()]).wait(true))
        })
        .await
        .map_err(qdrant_error)?;
        Ok(())
    }

    /// Search only active evidence pointers in the scope's readable namespaces.
    pub async fn search_evidence(
        &self,
        collection: &str,
        scope: &crate::ResolvedScope,
        dense: Vec<f32>,
        limit: usize,
    ) -> MemoryResult<Vec<EvidencePointer>> {
        if scope.boundary_id.is_none() || limit == 0 {
            return Ok(Vec::new());
        }
        let binding = derive_evidence_binding(collection, scope)?;
        let namespaces: Vec<_> = scope.readable_namespaces().map(str::to_owned).collect();
        let filter = Filter::must([
            Condition::matches("entity_kind", "evidence_chunk".to_owned()),
            Condition::matches("tenant_partition", binding.boundary.to_owned()),
            Condition::matches("namespace_path", namespaces.clone()),
            Condition::matches("state", "active".to_owned()),
        ]);
        let mut request = QueryPointsBuilder::new(collection)
            .query(dense)
            .limit(limit as u64)
            .filter(filter)
            .with_payload(true);
        if self.vector_layout(collection).await?.named {
            request = request.using(DENSE);
        }
        let response = self
            .retry_request(|client| client.query(request.clone()))
            .await
            .map_err(qdrant_error)?;
        let mut pointers = Vec::new();
        for point in response.result {
            let payload = json_from_payload(point.payload)?;
            if payload["entity_kind"].as_str() != Some("evidence_chunk")
                || payload["tenant_partition"].as_str() != Some(binding.boundary)
                || payload
                    .get("tenant")
                    .and_then(JsonValue::as_str)
                    .is_some_and(|tenant| tenant != binding.tenant)
                || payload
                    .get("domain")
                    .and_then(JsonValue::as_str)
                    .is_some_and(|domain| domain != binding.domain)
                || payload
                    .get("catalog")
                    .and_then(JsonValue::as_str)
                    .is_some_and(|catalog| catalog != binding.catalog)
            {
                continue;
            }
            let pointer: EvidencePointer = serde_json::from_value(payload)?;
            if pointer.boundary_id == binding.boundary
                && namespaces.contains(&pointer.namespace_path)
                && pointer.state == crate::MemoryState::Active
            {
                pointers.push(pointer);
            }
        }
        Ok(pointers)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexical_encoding_is_sorted_and_case_insensitive_in_both_languages() {
        let vector = sparse_encode("Rust РУСТ rust, руст");
        assert_eq!(vector, sparse_encode("руст rust руст rust"));
        assert_eq!(vector.len(), 2);
        assert!(vector[0].0 < vector[1].0);
        assert!(vector.iter().all(|(_, weight)| *weight > 1.0));
        assert!(!supports_scoped_idf("1.18.6"));
        assert!(supports_scoped_idf("1.19.0"));
    }

    #[test]
    fn evidence_payload_binds_scope_metadata_and_rejects_mismatched_collection() {
        use sha2::{Digest, Sha256};
        let scope = crate::ResolvedScope::parse("personal/alice/work/acme/projA").unwrap();
        let text = "bound evidence text";
        let pointer = EvidencePointer {
            boundary_id: scope.boundary_id.clone().unwrap(),
            namespace_path: scope.namespace_path.clone(),
            tenant: None,
            domain: None,
            catalog: None,
            doc_id: "doc-1".into(),
            chunk_id: "chunk-1".into(),
            sha256: format!("{:x}", Sha256::digest(b"doc-bytes")),
            text_sha256: format!("{:x}", Sha256::digest(text.as_bytes())),
            page: Some(2),
            generation: 1,
            state: crate::MemoryState::Active,
        };

        let payload = evidence_payload_for_scope("personal", &scope, &pointer, text)
            .expect("matching collection and scope should bind metadata");
        assert_eq!(payload["entity_kind"], "evidence_chunk");
        assert_eq!(payload["tenant_partition"], "alice:work:acme");
        assert_eq!(payload["tenant"], "alice");
        assert_eq!(payload["domain"], "work/acme");
        assert_eq!(payload["catalog"], "personal");

        assert!(
            evidence_payload_for_scope("bots", &scope, &pointer, text).is_err(),
            "mismatched collection must be refused"
        );

        let mut wrong_tenant = pointer.clone();
        wrong_tenant.tenant = Some("mallory".into());
        assert!(evidence_payload_for_scope("personal", &scope, &wrong_tenant, text).is_err());

        let mut wrong_domain = pointer.clone();
        wrong_domain.domain = Some("work/contoso".into());
        assert!(evidence_payload_for_scope("personal", &scope, &wrong_domain, text).is_err());

        let mut wrong_catalog = pointer;
        wrong_catalog.catalog = Some("homelab".into());
        assert!(evidence_payload_for_scope("personal", &scope, &wrong_catalog, text).is_err());
    }

    #[test]
    fn replica_point_preserves_empty_named_vectors_for_control_points() {
        use qdrant_client::qdrant::vectors::VectorsOptions;

        let layout = Layout {
            dimensions: Some(384),
            named: true,
            lexical: true,
        };
        let control = RetrievedPoint {
            id: Some(PointId::from("00000000-0000-0000-0000-000000000001".to_string())),
            payload: Payload::try_from(serde_json::json!({
                "kind": crate::control::CONTROL_KIND,
                "id": "ctrl:test",
                "node_id": "ctrl:test",
            }))
            .unwrap()
            .into(),
            vectors: None,
            ..Default::default()
        };
        let replicated = replica_point(layout, control).expect("control point replication");
        let vectors = replicated
            .vectors
            .expect("control point must preserve explicit empty NamedVectors");
        match vectors.vectors_options {
            Some(VectorsOptions::Vectors(named)) => assert!(
                named.vectors.is_empty(),
                "inline control point should replicate with empty NamedVectors"
            ),
            other => panic!("expected explicit empty NamedVectors, got {other:?}"),
        }
    }
}
