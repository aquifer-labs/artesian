// SPDX-License-Identifier: Apache-2.0

use futures_util::{FutureExt, future::BoxFuture};
use qdrant_client::{
    Payload, Qdrant, QdrantError,
    qdrant::{
        Condition, Filter, GetPointsBuilder, NamedVectors, PayloadIncludeSelector, PointId,
        PointStruct, ReadConsistencyType, ScrollPointsBuilder, UpdateMode, UpsertPoints,
        WriteOrdering, WriteOrderingType, read_consistency,
    },
};
use serde_json::{Value, json};
use tokio::sync::OnceCell;

use super::{
    json_from_payload, point_id_to_string, qdrant_error, qdrant_point_id, scroll_cursor_advances,
};
use crate::{
    MemoryError, MemoryResult,
    control::{
        CONTROL_KIND, ControlStorage, MAX_STORED_CONTROL_BYTES, WriteAck, address_suffix, checksum,
    },
};

const HEAD_NAMESPACE: &str = "control_head_namespace";

pub(super) struct QdrantControlStorage {
    client: Qdrant,
    collection: String,
    compatible: OnceCell<()>,
}

impl QdrantControlStorage {
    pub(super) fn new(client: Qdrant, collection: &str) -> Self {
        Self {
            client,
            collection: collection.to_owned(),
            compatible: OnceCell::new(),
        }
    }

    fn missing_collection(&self, error: &QdrantError) -> bool {
        // Qdrant distinguishes missing collections with gRPC NotFound (code 5).
        matches!(error, QdrantError::ResponseError { status }
            if status.code() as i32 == 5
                && status.message().contains(&format!("Collection `{}` doesn't exist", self.collection)))
    }

    async fn require_conditional_updates(&self) -> MemoryResult<()> {
        self.compatible
            .get_or_try_init(|| async {
                let version = self
                    .client
                    .health_check()
                    .await
                    .map_err(qdrant_error)?
                    .version;
                let mut numbers = version.split('.');
                let supported = numbers
                    .next()
                    .and_then(|part| part.parse::<u32>().ok())
                    .zip(numbers.next().and_then(|part| part.parse::<u32>().ok()))
                    .is_some_and(|number| number >= (1, 17));
                if !supported {
                    return Err(MemoryError::Backend(format!(
                        "durable control writes require Qdrant 1.17 or newer, found {version}"
                    )));
                }
                Ok(())
            })
            .await?;
        Ok(())
    }
}

/// Recognize the reserved control address even when its value is corrupt.
pub(crate) fn control_address<'a>(point_id: &str, payload: &'a Value) -> Option<&'a str> {
    if payload.get("kind")?.as_str()? != CONTROL_KIND {
        return None;
    }
    let address = payload.get("id")?.as_str()?;
    address_suffix(address)?;
    if payload.get("node_id")?.as_str()? == address && qdrant_point_id(address) == point_id {
        Some(address)
    } else {
        None
    }
}

fn control_value<'a>(point_id: &str, payload: &'a Value) -> Option<&'a str> {
    control_address(point_id, payload)?;
    let value = payload.get("control_value")?.as_str()?;
    (value.len() <= MAX_STORED_CONTROL_BYTES
        && payload.get("control_checksum")?.as_str()? == checksum(value))
    .then_some(value)
}

impl ControlStorage for QdrantControlStorage {
    fn list_head_addresses<'a>(
        &'a self,
        namespace: &'a str,
    ) -> BoxFuture<'a, MemoryResult<Vec<String>>> {
        async move {
            let builder = ScrollPointsBuilder::new(&self.collection)
                .limit(64)
                .with_payload(PayloadIncludeSelector {
                    fields: ["id", "node_id", "kind", HEAD_NAMESPACE]
                        .into_iter()
                        .map(str::to_owned)
                        .collect(),
                })
                .with_vectors(false)
                .read_consistency(read_consistency::Value::Type(
                    ReadConsistencyType::All as i32,
                ));
            let filter = Filter::must([Condition::matches(HEAD_NAMESPACE, namespace.to_owned())]);
            let mut filtered = true;
            let mut cursor: Option<PointId> = None;
            let mut addresses = Vec::new();
            loop {
                let mut request = builder.clone();
                if filtered {
                    request = request.filter(filter.clone());
                }
                if let Some(cursor) = &cursor {
                    request = request.offset(cursor.clone());
                }
                let page = match self.client.scroll(request).await {
                    Ok(page) => page,
                    Err(QdrantError::ResponseError { status })
                        if filtered
                            && cursor.is_none()
                            && status.message().contains("Index required") =>
                    {
                        // Strict collections may deny unindexed filters. Read only the
                        // bounded address fields, never prepared values, in the fallback.
                        filtered = false;
                        continue;
                    }
                    Err(error) if cursor.is_none() && self.missing_collection(&error) => {
                        return Ok(Vec::new());
                    }
                    Err(error) => return Err(qdrant_error(error)),
                };
                let next = page.next_page_offset;
                if next.as_ref().is_some_and(|next| {
                    page.result.is_empty() || !scroll_cursor_advances(cursor.as_ref(), next)
                }) {
                    return Err(MemoryError::Backend(
                        "Qdrant returned a non-advancing control discovery cursor".into(),
                    ));
                }
                for point in page.result {
                    let Some(point_id) = point.id.as_ref() else {
                        continue;
                    };
                    let payload = json_from_payload(point.payload)?;
                    if let Some(address) = control_address(&point_id_to_string(point_id), &payload)
                        && address_suffix(address)
                            .and_then(|suffix| suffix.split_once('-'))
                            .is_some_and(|(owner, _)| owner == namespace)
                    {
                        addresses.push(address.to_owned());
                    }
                }
                let Some(next) = next else { break };
                cursor = Some(next);
            }
            Ok(addresses)
        }
        .boxed()
    }

    fn read<'a>(&'a self, address: &'a str) -> BoxFuture<'a, MemoryResult<Option<String>>> {
        async move {
            let id = qdrant_point_id(address);
            let mut request = qdrant_client::qdrant::GetPoints::from(
                GetPointsBuilder::new(&self.collection, vec![id.clone().into()])
                    .with_payload(true)
                    .with_vectors(false),
            );
            request.read_consistency = Some(qdrant_client::qdrant::ReadConsistency {
                value: Some(qdrant_client::qdrant::read_consistency::Value::Type(
                    ReadConsistencyType::All as i32,
                )),
            });
            let result = match self.client.get_points(request).await {
                Ok(result) => result,
                Err(error) if self.missing_collection(&error) => return Ok(None),
                Err(error) => return Err(qdrant_error(error)),
            };
            let Some(point) = result.result.into_iter().next() else {
                return Ok(None);
            };
            if point.id.as_ref().map(point_id_to_string).as_deref() != Some(id.as_str()) {
                return Err(MemoryError::InvalidFile(
                    "control read returned another point".into(),
                ));
            }
            let payload = json_from_payload(point.payload)?;
            control_value(&id, &payload)
                .map(|value| Some(value.to_owned()))
                .ok_or_else(|| {
                    MemoryError::InvalidFile("invalid control point identity or checksum".into())
                })
        }
        .boxed()
    }

    fn compare_exchange<'a>(
        &'a self,
        address: &'a str,
        expected: Option<&'a str>,
        replacement: &'a str,
    ) -> BoxFuture<'a, MemoryResult<WriteAck>> {
        async move {
            self.require_conditional_updates().await?;
            let mut payload = Payload::try_from(json!({
                "kind": CONTROL_KIND,
                "entity_kind": "control",
                "id": address,
                "node_id": address,
                "control_checksum": checksum(replacement),
                "control_value": replacement,
            }))
            .map_err(|error| MemoryError::InvalidFile(error.to_string()))?;
            if let Some((namespace, _)) =
                address_suffix(address).and_then(|suffix| suffix.split_once('-'))
            {
                payload.insert(HEAD_NAMESPACE, namespace.to_owned());
            }
            let request = UpsertPoints {
                collection_name: self.collection.clone(),
                wait: Some(true),
                points: vec![PointStruct {
                    id: Some(qdrant_point_id(address).into()),
                    payload: payload.into(),
                    vectors: Some(NamedVectors::default().into()),
                }],
                ordering: Some(WriteOrdering {
                    r#type: WriteOrderingType::Strong as i32,
                }),
                update_filter: expected.map(|value| {
                    Filter::must([
                        Condition::matches("kind", CONTROL_KIND.to_owned()),
                        Condition::matches("id", address.to_owned()),
                        Condition::matches("control_checksum", checksum(value)),
                    ])
                }),
                update_mode: Some(if expected.is_some() {
                    UpdateMode::UpdateOnly as i32
                } else {
                    UpdateMode::InsertOnly as i32
                }),
                ..Default::default()
            };
            match self.client.upsert_points(request).await {
                Ok(_) => Ok(WriteAck::Received),
                Err(error) => Ok(WriteAck::Indeterminate(qdrant_error(error))),
            }
        }
        .boxed()
    }
}
