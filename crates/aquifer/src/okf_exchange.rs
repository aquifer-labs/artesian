// SPDX-License-Identifier: Apache-2.0

//! Semantic exchange between an OKF directory and a Qdrant collection. Vectors are derived
//! from content on import. Existing points and files are never replaced during exchange.

use std::collections::{BTreeMap, BTreeSet};

use qdrant_client::qdrant::{
    Condition, Filter, GetPointsBuilder, PointId, PointStruct, ScrollPointsBuilder, UpdateMode,
    UpsertPointsBuilder, point_id::PointIdOptions, vectors_config,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::{
    COMPAT_POINT_ID, CollectionCompat, MemoryError, MemoryId, MemoryRecord, MemoryResult,
    MemoryScope, MemoryState, MemoryTier, QdrantVectorStore, VectorCollection, VectorMemoryConfig,
    VectorStore,
    compat::decode_compat_payload,
    okf::OkfBackend,
    qdrant::{control_address, json_from_payload, qdrant_error, qdrant_point_id},
};

const PAGE: usize = 128;
// Stored only when a source point has a noncanonical storage ID or extra payload fields.
const TRANSPORT: &str = "artesian.exchange.qdrant.v1";
const TRANSPORT_ONLY_KEYS: &[&str] = &["_access_cas_nonce", crate::qdrant::PHYSICAL_ID_FIELD];

#[derive(Debug, Default, Serialize)]
pub struct ExchangeReport {
    /// New concepts planned in dry-run mode. During import this counts records absent at
    /// preflight and verified after an insert-only write. An identical concurrent writer
    /// can satisfy the same creation plan.
    pub written: usize,
    pub unchanged: usize,
    pub conflicts: Vec<String>,
    /// Explicit additive revisions, keyed by the original scoped memory ID.
    pub revisions: BTreeMap<String, String>,
    pub skipped: usize,
    pub skipped_by_reason: BTreeMap<String, usize>,
}

impl ExchangeReport {
    fn skip(&mut self, reason: &str) {
        self.skipped += 1;
        *self
            .skipped_by_reason
            .entry(reason.to_string())
            .or_default() += 1;
    }
}

fn invalid(message: impl Into<String>) -> MemoryError {
    MemoryError::InvalidFile(message.into())
}

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(untagged)]
pub(crate) enum Address {
    Number(u64),
    Uuid(String),
}

impl Address {
    fn of(id: Option<PointId>) -> MemoryResult<Self> {
        match id.and_then(|id| id.point_id_options) {
            Some(PointIdOptions::Num(id)) => Ok(Self::Number(id)),
            Some(PointIdOptions::Uuid(id)) => Ok(Self::Uuid(id.to_ascii_lowercase())),
            None => Err(invalid("Qdrant returned a point without a storage ID")),
        }
    }
    fn point_id(&self) -> PointId {
        match self {
            Self::Number(n) => (*n).into(),
            Self::Uuid(s) => s.clone().into(),
        }
    }
    fn canonical(id: &str) -> Self {
        Self::Uuid(qdrant_point_id(id).to_ascii_lowercase())
    }
}

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Transport {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    address: Option<Address>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    extra: BTreeMap<String, Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    original: Option<String>,
}

impl Transport {
    fn is_empty(&self) -> bool {
        self.address.is_none() && self.extra.is_empty() && self.original.is_none()
    }
}

fn canonicalize_transport(
    record: &mut MemoryRecord,
    mut transport: Transport,
) -> MemoryResult<Option<Transport>> {
    for key in TRANSPORT_ONLY_KEYS {
        transport.extra.remove(*key);
    }
    if transport.is_empty() {
        record.metadata.remove(TRANSPORT);
        Ok(None)
    } else {
        record
            .metadata
            .insert(TRANSPORT.to_string(), serde_json::to_string(&transport)?);
        Ok(Some(transport))
    }
}

fn check_record(record: &MemoryRecord) -> MemoryResult<()> {
    if record.id.as_str().trim().is_empty()
        || record.node_id.trim().is_empty()
        || record.id.as_str() == COMPAT_POINT_ID
        || record.node_id == COMPAT_POINT_ID
        || record.content.trim().is_empty()
    {
        return Err(invalid(
            "memory requires nonempty content and non-reserved record and node IDs",
        ));
    }
    if let Some(value) = record.confidence
        && !(0.0..=1.0).contains(&value)
    {
        return Err(MemoryError::InvalidConfidence(value));
    }
    Ok(())
}

fn decode(address: &Address, payload: Value) -> MemoryResult<MemoryRecord> {
    let mut record: MemoryRecord = MemoryRecord::deserialize(&payload).map_err(|e| {
        invalid(format!(
            "Qdrant point {address:?} is not a readable Artesian memory: {e}"
        ))
    })?;
    check_record(&record)?;
    if payload["entity_kind"].as_str() == Some("okf_concept") {
        record
            .metadata
            .insert("entity_kind".into(), "okf_concept".into());
    }
    let scoped = if let Some(namespace) = payload["namespace_path"].as_str() {
        let scope = crate::ResolvedScope::parse(namespace)?;
        if scope.boundary_id.is_none()
            || payload["boundary_id"].as_str() != scope.boundary_id.as_deref()
            || payload["tenant_partition"].as_str() != scope.boundary_id.as_deref()
            || record.project.as_deref() != Some(&scope.namespace_path)
            || record.user_id.as_deref() != Some(&scope.owner)
            || payload["point_digest"].as_str() != Some(record.id.as_str())
            || *address != Address::canonical(record.id.as_str())
        {
            return Err(invalid(
                "Qdrant exchange point has inconsistent namespace or identity",
            ));
        }
        true
    } else {
        false
    };
    let known = serde_json::to_value(&record)?;
    let Value::Object(mut extra) = payload else {
        return Err(invalid("Qdrant memory payload must be an object"));
    };
    extra.retain(|key, _| known.get(key).is_none());
    if extra
        .get("entity_kind")
        .and_then(Value::as_str)
        .is_some_and(crate::scope::is_memory_entity)
    {
        extra.remove("entity_kind");
    }
    if scoped {
        for field in [
            "namespace_path",
            "boundary_id",
            "tenant_partition",
            "point_digest",
        ] {
            extra.remove(field);
        }
    }
    for key in TRANSPORT_ONLY_KEYS {
        extra.remove(*key);
    }

    let original = record.metadata.remove(TRANSPORT);
    let foreign = (*address != Address::canonical(record.id.as_str())).then(|| address.clone());
    let _ = canonicalize_transport(
        &mut record,
        Transport {
            address: foreign,
            extra: extra.into_iter().collect(),
            original,
        },
    )?;
    Ok(record)
}

struct Incoming {
    record: MemoryRecord,
    address: Address,
    transport: Option<Transport>,
}

impl Incoming {
    fn new(mut record: MemoryRecord) -> MemoryResult<Self> {
        check_record(&record)?;
        let transport = record
            .metadata
            .get(TRANSPORT)
            .map(|s| serde_json::from_str::<Transport>(s))
            .transpose()?
            .map(|t| canonicalize_transport(&mut record, t))
            .transpose()?
            .flatten();
        let address = transport
            .as_ref()
            .and_then(|t| t.address.clone())
            .unwrap_or_else(|| Address::canonical(record.id.as_str()));
        if address == Address::canonical(COMPAT_POINT_ID) {
            return Err(invalid(
                "memory addresses the reserved Qdrant compatibility point",
            ));
        }
        if let Address::Uuid(id) = &address
            && (id.len() != 36
                || !id.bytes().enumerate().all(|(i, c)| {
                    if [8, 13, 18, 23].contains(&i) {
                        c == b'-'
                    } else {
                        c.is_ascii_hexdigit()
                    }
                }))
        {
            return Err(invalid("invalid Qdrant UUID in OKF transport metadata"));
        }
        let item = Self {
            record,
            address,
            transport,
        };
        if item.transport.is_some() && decode(&item.address, item.payload()?)? != item.record {
            return Err(invalid(format!(
                "inconsistent Qdrant transport metadata for {}",
                item.record.id
            )));
        }
        Ok(item)
    }

    fn payload(&self) -> MemoryResult<Value> {
        let mut payload = serde_json::to_value(&self.record)?;
        payload["entity_kind"] = Value::from(
            self.record
                .metadata
                .get("entity_kind")
                .map_or("memory", String::as_str),
        );
        let transport_allows_scope = match &self.transport {
            None => true,
            Some(transport) => {
                transport.address.is_none()
                    && !transport.extra.contains_key("namespace_path")
                    && !transport.extra.contains_key("boundary_id")
                    && !transport.extra.contains_key("tenant_partition")
                    && !transport.extra.contains_key("point_digest")
            }
        };
        if transport_allows_scope
            && let Some(scope) = self
                .record
                .project
                .as_deref()
                .map(crate::ResolvedScope::for_project)
                .transpose()?
                .flatten()
        {
            let Some(boundary) = scope.boundary_id else {
                return Err(invalid("OKF import requires a complete namespace"));
            };
            if self.record.user_id.as_deref() != Some(scope.owner.as_str()) {
                return Err(invalid("OKF namespace owner mismatch"));
            }
            payload["namespace_path"] = Value::from(scope.namespace_path);
            payload["boundary_id"] = Value::from(boundary.clone());
            payload["tenant_partition"] = Value::from(boundary);
            payload["point_digest"] = Value::from(self.record.id.to_string());
        }
        if let Some(transport) = &self.transport {
            let metadata = payload["metadata"]
                .as_object_mut()
                .expect("MemoryRecord metadata is a map");
            metadata.remove(TRANSPORT);
            if let Some(original) = &transport.original {
                metadata.insert(TRANSPORT.to_string(), Value::String(original.clone()));
            }
            let fields = payload
                .as_object_mut()
                .expect("MemoryRecord serializes as an object");
            for (key, value) in &transport.extra {
                if TRANSPORT_ONLY_KEYS.contains(&key.as_str()) {
                    continue;
                }
                fields.entry(key).or_insert_with(|| value.clone());
            }
        }
        Ok(payload)
    }
}

fn curated_skip(r: &MemoryRecord) -> Option<&'static str> {
    curated_skip_for_state(r, r.state)
}

fn curated_skip_for_state(r: &MemoryRecord, state: MemoryState) -> Option<&'static str> {
    if r.metadata.contains_key("chunk_index")
        && r.metadata
            .get("chunk_count")
            .and_then(|v| v.parse::<usize>().ok())
            .is_some_and(|count| count > 1)
    {
        Some("chunk")
    } else if state != MemoryState::Active {
        Some("lifecycle")
    } else if r.tier == MemoryTier::L0Raw {
        Some("raw")
    } else if !matches!(r.scope, None | Some(MemoryScope::Shared)) {
        Some("scope")
    } else {
        None
    }
}

/// Reconcile the eligible, retained history of one exact Qdrant project into a private
/// OKF directory. The source is read-only. Receipts and interrupted delivery work are
/// stored outside that directory. A dry run performs no writes.
pub async fn deliver_qdrant_okf(
    store: &QdrantVectorStore,
    collection: &str,
    project: &str,
    destination: &std::path::Path,
    state_dir: &std::path::Path,
    dry_run: bool,
) -> MemoryResult<DeliveryReport> {
    use crate::okf::delivery::{DeliveryTarget, SourceRecord, resolve_archives};

    validate_selection(collection, Some(project))?;
    let destination = destination.to_path_buf();
    let state_dir = state_dir.to_path_buf();
    let target = tokio::task::spawn_blocking(move || {
        DeliveryTarget::open(&destination, &state_dir, dry_run)
    })
    .await
    .map_err(|error| MemoryError::Backend(error.to_string()))??;
    let mut records = BTreeMap::new();
    let mut reconstructed_bodies = BTreeMap::new();
    let mut chunk_candidates = Vec::new();
    let mut archived = BTreeMap::new();
    let mut report = DeliveryReport::default();
    scan(
        store,
        collection,
        Some(Filter::must([Condition::matches(
            "project",
            project.to_owned(),
        )])),
        |address, payload| {
            if service_compat(collection, &address, &payload)?.is_some() {
                *report.skipped.entry("service").or_default() += 1;
                return Ok(());
            }
            if !crate::qdrant::is_recall_payload(&payload) {
                return Ok(());
            }
            let record: MemoryRecord = serde_json::from_value(payload)?;
            check_record(&record)?;
            let reason = if record.project.as_deref() != Some(project) {
                Some("other-project")
            } else if record.source.as_deref() == Some("artesian.retract") {
                Some("retraction-audit")
            } else if record.metadata.contains_key("parent_node") {
                if record.tier != MemoryTier::L0Raw
                    && matches!(record.scope, None | Some(MemoryScope::Shared))
                {
                    chunk_candidates.push((address, record));
                    return Ok(());
                }
                Some("chunk")
            } else {
                // Lifecycle-only changes remain eligible for a record with an active
                // projection. Archived rows first need a selected descendant.
                curated_skip_for_state(&record, MemoryState::Active)
            };
            if let Some(reason) = reason {
                *report.skipped.entry(reason).or_default() += 1;
                if reason == "chunk" {
                    let parent = record
                        .metadata
                        .get("parent_node")
                        .unwrap_or(&record.node_id);
                    *report
                        .skipped_chunk_parents
                        .entry(parent.clone())
                        .or_default() += 1;
                }
            } else {
                let summary = SourceRecord::new(address, &record)?;
                if record.state == MemoryState::Archived {
                    *report.skipped.entry("lifecycle").or_default() += 1;
                    archived
                        .entry(record.id.clone())
                        .and_modify(|candidate| *candidate = None)
                        .or_insert(Some(summary));
                } else if records.insert(record.id.clone(), summary).is_some() {
                    report
                        .conflicting
                        .push("duplicate Qdrant record identity".into());
                }
            }
            Ok(())
        },
    )
    .await?;
    if !chunk_candidates.is_empty() {
        let mut address_by_id = BTreeMap::new();
        // Partition by (parent_node, state, revision_group) so active, retracted, and archived
        // generations reconstruct independently without dropping retracted families or mixing states.
        let mut buckets: BTreeMap<(String, u8, Option<String>), Vec<MemoryRecord>> =
            BTreeMap::new();
        for (address, record) in chunk_candidates {
            address_by_id.insert(record.id.clone(), address);
            let parent = record
                .metadata
                .get("parent_node")
                .cloned()
                .unwrap_or_else(|| record.node_id.clone());
            let state_key = match record.state {
                MemoryState::Active => 0,
                MemoryState::Retracted => 1,
                MemoryState::Archived => 2,
            };
            let group = record.metadata.get(crate::revision::GROUP).cloned();
            buckets
                .entry((parent, state_key, group))
                .or_default()
                .push(record);
        }
        for chunk_records in buckets.into_values() {
            let (rebuilt, stats) = crate::okf::reconstruct_parent_chunks(chunk_records);
            if stats.skipped_chunks > 0 {
                *report.skipped.entry("chunk").or_default() += stats.skipped_chunks;
                for (parent, count) in stats.skipped_chunk_parents {
                    *report.skipped_chunk_parents.entry(parent).or_default() += count;
                }
            }
            for parent in rebuilt {
                let address = address_by_id
                    .get(&parent.id)
                    .cloned()
                    .unwrap_or_else(|| Address::canonical(parent.id.as_str()));
                let summary = SourceRecord::new(address, &parent)?;
                let state = parent.state;
                reconstructed_bodies.insert(parent.id.clone(), parent);
                if state == MemoryState::Archived {
                    *report.skipped.entry("lifecycle").or_default() += 1;
                    archived
                        .entry(summary.id.clone())
                        .and_modify(|candidate| *candidate = None)
                        .or_insert(Some(summary));
                } else if records.insert(summary.id.clone(), summary).is_some() {
                    report
                        .conflicting
                        .push("duplicate Qdrant record identity".into());
                }
            }
        }
    }
    let source = format!(
        "{:x}",
        Sha256::digest(serde_json::to_vec(&(
            &store.config().url,
            collection,
            project,
        ))?)
    );
    match target {
        Ok(target) => {
            target
                .reconcile(&source, records, archived, report, async |summary| {
                    if let Some(parent) = reconstructed_bodies.get(&summary.id) {
                        return Ok(parent.clone());
                    }
                    let response = store
                        .client()
                        .get_points(
                            GetPointsBuilder::new(collection, vec![summary.address.point_id()])
                                .with_payload(true)
                                .with_vectors(false),
                        )
                        .await
                        .map_err(qdrant_error)?;
                    let point = response.result.into_iter().next().ok_or_else(|| {
                        invalid(format!("{} disappeared during delivery", summary.id))
                    })?;
                    if Address::of(point.id)? != summary.address {
                        return Err(invalid("Qdrant returned a different delivery point"));
                    }
                    Ok(serde_json::from_value(json_from_payload(point.payload)?)?)
                })
                .await
        }
        Err(message) => {
            resolve_archives(&mut records, archived, std::iter::empty(), &mut report);
            report.unavailable = Some(message);
            Ok(report)
        }
    }
}

pub use crate::okf::delivery::DeliveryReport;

fn service_compat(
    collection: &str,
    address: &Address,
    payload: &Value,
) -> MemoryResult<Option<CollectionCompat>> {
    if *address != Address::canonical(COMPAT_POINT_ID) {
        return Ok(None);
    }
    for (field, expected) in [
        ("kind", "artesian.compat"),
        ("id", COMPAT_POINT_ID),
        ("node_id", COMPAT_POINT_ID),
    ] {
        if payload
            .get(field)
            .is_some_and(|value| value.as_str() != Some(expected))
        {
            return Err(invalid("unexpected payload at Qdrant compatibility point"));
        }
    }
    decode_compat_payload(collection, payload.clone()).map(Some)
}

async fn scan(
    store: &QdrantVectorStore,
    collection: &str,
    filter: Option<Filter>,
    mut visit: impl FnMut(Address, Value) -> MemoryResult<()>,
) -> MemoryResult<()> {
    let mut cursor = None;
    loop {
        let mut request = ScrollPointsBuilder::new(collection)
            .limit(PAGE as u32)
            .with_payload(true)
            .with_vectors(false);
        if let Some(filter) = &filter {
            request = request.filter(filter.clone());
        }
        if let Some(offset) = cursor.clone() {
            request = request.offset(offset);
        }
        let page = store.client().scroll(request).await.map_err(qdrant_error)?;
        for point in page.result {
            visit(Address::of(point.id)?, json_from_payload(point.payload)?)?;
        }
        if page.next_page_offset.is_none() {
            break;
        }
        if cursor == page.next_page_offset {
            return Err(invalid("Qdrant scroll cursor did not advance"));
        }
        cursor = page.next_page_offset;
    }
    Ok(())
}

/// Export one exact project, or the whole collection if `project` is `None`. The curated default
/// selects durable, active, project-shareable knowledge and excludes fragments of a larger record.
pub async fn export_qdrant_okf(
    store: &QdrantVectorStore,
    collection: &str,
    bundle: &OkfBackend,
    project: Option<&str>,
    include_history: bool,
    dry_run: bool,
) -> MemoryResult<ExchangeReport> {
    validate_selection(collection, project)?;
    let mut report = ExchangeReport::default();
    let mut records = Vec::new();
    let mut chunk_candidates = Vec::new();
    let mut identities = BTreeSet::new();
    let scope = project
        .map(crate::ResolvedScope::for_project)
        .transpose()?
        .flatten();
    let filter = project.map(|project| {
        let condition = if let Some(scope) = &scope {
            Filter::must([
                Condition::matches("namespace_path", scope.namespace_path.clone()),
                Condition::matches(
                    "tenant_partition",
                    scope.boundary_id.clone().unwrap_or_default(),
                ),
                Condition::matches("user_id", scope.owner.clone()),
            ])
            .into()
        } else {
            Condition::matches("project", project.to_owned())
        };
        Filter::should([
            condition,
            Condition::has_id([Address::canonical(COMPAT_POINT_ID).point_id()]),
        ])
    });
    scan(store, collection, filter, |address, payload| {
        if service_compat(collection, &address, &payload)?.is_some()
            || matches!(&address, Address::Uuid(id) if control_address(id, &payload).is_some())
        {
            report.skip("service");
            return Ok(());
        }
        if !crate::qdrant::is_recall_payload(&payload) {
            return Ok(());
        }
        if let Some(scope) = &scope
            && (payload["tenant_partition"].as_str() != scope.boundary_id.as_deref()
                || payload["namespace_path"].as_str() != Some(&scope.namespace_path)
                || payload["user_id"].as_str() != Some(&scope.owner))
        {
            return Ok(());
        }
        let mut r = decode(&address, payload)?;
        crate::v2_ext::strip_annotations_from_metadata(&mut r.metadata);
        if !include_history && let Some(reason) = curated_skip(&r) {
            if reason == "chunk"
                && r.state == MemoryState::Active
                && r.tier != MemoryTier::L0Raw
                && matches!(r.scope, None | Some(MemoryScope::Shared))
                && r.metadata.contains_key("parent_node")
            {
                chunk_candidates.push(r);
                return Ok(());
            }
            report.skip(reason);
            return Ok(());
        }
        if !identities.insert(r.id.to_string()) {
            report.conflicts.push(r.id.to_string());
        }
        records.push(r);
        Ok(())
    })
    .await?;
    if !chunk_candidates.is_empty() {
        let (rebuilt, stats) = crate::okf::reconstruct_parent_chunks(chunk_candidates);
        if stats.skipped_chunks > 0 {
            report.skipped += stats.skipped_chunks;
            *report
                .skipped_by_reason
                .entry("chunk".to_string())
                .or_default() += stats.skipped_chunks;
        }
        for r in rebuilt {
            if !identities.insert(r.id.to_string()) {
                report.conflicts.push(r.id.to_string());
            }
            records.push(r);
        }
    }
    if report.conflicts.is_empty() {
        for record in &records {
            crate::v2_ext::validate_v2_ext_for_export(&record.metadata)?;
        }
        let batch = bundle.write_records(&records, dry_run)?;
        report.written = batch.written;
        report.unchanged = batch.unchanged;
        report.conflicts = batch.conflicts;
    }
    Ok(report)
}

fn validate_selection(collection: &str, project: Option<&str>) -> MemoryResult<()> {
    if collection.trim().is_empty() || project.is_some_and(|p| p.trim().is_empty()) {
        return Err(invalid(
            "collection and the selected project must have nonempty names",
        ));
    }
    Ok(())
}

fn import_scope(mut record: MemoryRecord, project: Option<&str>) -> Option<MemoryRecord> {
    let Some(project) = project else {
        return Some(record);
    };
    let scope = crate::ResolvedScope::for_project(project).ok()?;
    let project = scope
        .as_ref()
        .map_or(project, |scope| scope.namespace_path.as_str());
    if let Some(assigned) = &record.project {
        return (assigned == project
            && scope
                .as_ref()
                .is_none_or(|scope| record.user_id.as_deref() == Some(&scope.owner)))
        .then_some(record);
    }
    if !crate::okf::is_manual_concept(&record) {
        return None;
    }
    if let Some(scope) = scope {
        record.id = MemoryId::new(scope.point_digest(record.id.as_str()).ok()?);
        record.project = Some(scope.namespace_path);
        record.user_id = Some(scope.owner);
        record
            .metadata
            .insert("entity_kind".into(), "okf_concept".into());
        return Some(record);
    }
    // External identities are relative to the bundle. Scope an unassigned handwritten concept
    // before insertion so importing the same path into two projects creates independent records.
    let mut hash = Sha256::new();
    hash.update(b"artesian:okf:project:v1\0");
    hash.update((project.len() as u64).to_be_bytes());
    hash.update(project.as_bytes());
    hash.update(record.id.as_str().as_bytes());
    record.id = MemoryId::new(format!("{:x}", hash.finalize()));
    record.project = Some(project.to_string());
    Some(record)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Status {
    Absent,
    Equal,
    Edited,
    Conflict,
}

fn represented_by(incoming: &MemoryRecord, mut target: MemoryRecord) -> MemoryResult<bool> {
    // Existing destinations retain their own live telemetry. A fresh destination receives all
    // three stored values; an otherwise identical record is always an idempotent import.
    target.access_count = incoming.access_count;
    target.useful_count = incoming.useful_count;
    target.last_access = incoming.last_access;
    crate::okf::same_okf_record(incoming, &target)
}

fn same_owner(a: &MemoryRecord, b: &MemoryRecord) -> bool {
    a.id == b.id
        && a.node_id == b.node_id
        && a.project == b.project
        && a.user_id == b.user_id
        && a.scope == b.scope
        && a.agent_id == b.agent_id
        && a.session_id == b.session_id
        && a.task_id == b.task_id
}

fn compare_point(incoming: &MemoryRecord, target: MemoryRecord) -> MemoryResult<Status> {
    if !same_owner(incoming, &target) {
        return Ok(Status::Conflict);
    }
    if represented_by(incoming, target)? {
        Ok(Status::Equal)
    } else {
        Ok(Status::Edited)
    }
}

fn make_revision(base: &Incoming) -> MemoryResult<Incoming> {
    let mut source = base.record.clone();
    // A revision is its own physical point and starts its own recall history. Preserve any
    // extension payload from the original point; a foreign storage ID belongs to the old one.
    if let Some(raw) = source.metadata.remove(TRANSPORT) {
        let mut transport: Transport = serde_json::from_str(&raw)?;
        transport.address = None;
        let _ = canonicalize_transport(&mut source, transport)?;
    }
    source.access_count = 0;
    source.useful_count = 0;
    source.last_access = None;
    let fingerprint = crate::okf::revision_digest(&source)?;
    let mut hash = Sha256::new();
    hash.update(b"artesian:okf:revision:v1\0");
    hash.update((source.id.as_str().len() as u64).to_be_bytes());
    hash.update(source.id.as_str().as_bytes());
    hash.update(fingerprint.as_bytes());
    let hash = format!("{:x}", hash.finalize());
    // Multiple stored versions can share a logical node. Retain the selected physical record
    // alongside the logical revision_of edge, replacing the parent's own predecessor if present.
    source
        .metadata
        .insert(crate::okf::REVISION_PARENT_ID.into(), source.id.to_string());
    let record = crate::okf::rehome_revision(
        &source,
        MemoryId::new(&hash),
        format!("revision-{hash}"),
        &source.node_id,
    )?;
    Incoming::new(record)
}

/// Query both identities. An old collection may have a numeric point ID or a UUID chosen by a
/// different producer, and a colliding destination address can hold an unrelated payload.
async fn statuses(
    store: &QdrantVectorStore,
    collection: &str,
    items: &[&Incoming],
) -> MemoryResult<Vec<Status>> {
    let mut found = vec![Status::Absent; items.len()];
    let by_address: BTreeMap<_, _> = items
        .iter()
        .enumerate()
        .map(|(i, r)| (r.address.clone(), i))
        .collect();
    let by_id: BTreeMap<_, _> = items
        .iter()
        .enumerate()
        .map(|(i, r)| (r.record.id.as_str(), i))
        .collect();
    let filter = Filter::should([
        Condition::has_id(items.iter().map(|r| r.address.point_id())),
        Condition::matches(
            "id",
            items
                .iter()
                .map(|r| r.record.id.to_string())
                .collect::<Vec<_>>(),
        ),
    ]);
    scan(store, collection, Some(filter), |address, payload| {
        let address_match = by_address.get(&address).copied();
        let id_match = payload
            .get("id")
            .and_then(Value::as_str)
            .and_then(|id| by_id.get(id))
            .copied();
        match (address_match, id_match) {
            (Some(i), Some(j)) if i == j && found[i] == Status::Absent => {
                found[i] = match decode(&address, payload) {
                    Ok(target) => compare_point(&items[i].record, target)?,
                    Err(_) => Status::Conflict,
                };
            }
            (a, b) => {
                for i in [a, b].into_iter().flatten() {
                    found[i] = Status::Conflict;
                }
            }
        }
        Ok(())
    })
    .await?;
    Ok(found)
}

async fn insert_only(
    store: &QdrantVectorStore,
    collection: &str,
    points: Vec<PointStruct>,
) -> MemoryResult<()> {
    store
        .client()
        .upsert_points(
            UpsertPointsBuilder::new(collection, points)
                .update_mode(UpdateMode::InsertOnly)
                .wait(true),
        )
        .await
        .map_err(qdrant_error)?;
    Ok(())
}

#[cfg(test)]
fn point(address: &Address, vector: Vec<f32>, payload: Value) -> MemoryResult<PointStruct> {
    let payload = qdrant_client::Payload::try_from(payload)
        .map_err(|e| MemoryError::Backend(e.to_string()))?;
    Ok(PointStruct::new(address.point_id(), vector, payload))
}

fn supports_insert_only(version: &str) -> bool {
    // Older servers ignore unknown protobuf fields. Require a recognized stable release before
    // sending an insert-only request that an older server could interpret as an ordinary upsert.
    let release = version.split_once('+').map_or(version, |(core, _)| core);
    let mut fields = release.split('.');
    let mut number = || fields.next().and_then(|part| part.parse::<u32>().ok());
    match (number(), number(), number()) {
        (Some(major), Some(minor), Some(_)) if fields.next().is_none() => (major, minor) >= (1, 17),
        _ => false,
    }
}

async fn compat(
    store: &QdrantVectorStore,
    collection: &str,
    expected: &CollectionCompat,
) -> MemoryResult<bool> {
    let key = Address::canonical(COMPAT_POINT_ID);
    let points = store
        .client()
        .get_points(
            GetPointsBuilder::new(collection, vec![key.point_id()])
                .with_payload(true)
                .with_vectors(false),
        )
        .await
        .map_err(qdrant_error)?;
    let Some(p) = points.result.into_iter().next() else {
        return Ok(false);
    };
    let payload = json_from_payload(p.payload)?;
    let Some(compat) = service_compat(collection, &Address::of(p.id)?, &payload)? else {
        return Err(invalid(
            "unexpected point returned for collection compatibility",
        ));
    };
    compat.validate_compatible(expected)?;
    Ok(true)
}

async fn validate_shape(
    store: &QdrantVectorStore,
    collection: &str,
    expected: &CollectionCompat,
) -> MemoryResult<()> {
    let info = store
        .client()
        .collection_info(collection)
        .await
        .map_err(qdrant_error)?
        .result;
    let vector = info
        .and_then(|i| i.config)
        .and_then(|c| c.params)
        .and_then(|p| p.vectors_config)
        .and_then(|v| v.config);
    let dense = match vector {
        Some(vectors_config::Config::Params(vector)) => Some(vector),
        Some(vectors_config::Config::ParamsMap(mut vectors)) => vectors.map.remove("dense"),
        None => None,
    };
    if dense.is_some_and(|p| {
        p.size == expected.dimensions as u64
            && p.distance == crate::qdrant::qdrant_distance(expected.distance) as i32
            && p.multivector_config.is_none()
    }) {
        Ok(())
    } else {
        Err(invalid(format!(
            "Qdrant target {collection} requires a {}-dimensional cosine vector for {}",
            expected.dimensions, expected.embedding_model
        )))
    }
}

async fn empty_or_compatible(
    store: &QdrantVectorStore,
    collection: &str,
    expected: &CollectionCompat,
) -> MemoryResult<bool> {
    if compat(store, collection, expected).await? {
        return Ok(true);
    }
    let existing = store
        .client()
        .scroll(
            ScrollPointsBuilder::new(collection)
                .limit(1)
                .with_payload(false)
                .with_vectors(false),
        )
        .await
        .map_err(qdrant_error)?;
    if existing.result.is_empty() {
        return Ok(false);
    }
    if compat(store, collection, expected).await? {
        return Ok(true);
    }
    Err(invalid(
        "cannot verify the embedding model of a populated Qdrant target without Artesian compatibility metadata",
    ))
}

async fn prepare_target(
    store: &QdrantVectorStore,
    collection: &str,
    expected: &CollectionCompat,
) -> MemoryResult<()> {
    let config = VectorMemoryConfig::new(collection);
    if let Err(error) = store
        .ensure_collection(VectorCollection {
            name: collection.to_string(),
            dimensions: config.dimensions,
            distance: config.distance,
            quantization: config.quantization,
        })
        .await
        && !store
            .client()
            .collection_exists(collection)
            .await
            .map_err(qdrant_error)?
    {
        return Err(error);
    }
    for field in ["namespace_path", "tenant_partition", "entity_kind"] {
        store
            .ensure_payload_index(
                collection,
                crate::PayloadIndex {
                    field: field.into(),
                },
            )
            .await?;
    }
    validate_shape(store, collection, expected).await?;
    if empty_or_compatible(store, collection, expected).await? {
        return Ok(());
    }
    let mut payload = serde_json::to_value(expected)?;
    payload["kind"] = Value::from("artesian.compat");
    payload["id"] = Value::from(COMPAT_POINT_ID);
    payload["node_id"] = Value::from(COMPAT_POINT_ID);
    let marker = store
        .exchange_point(
            collection,
            Address::canonical(COMPAT_POINT_ID).point_id(),
            vec![0.0; expected.dimensions],
            payload,
        )
        .await?;
    insert_only(store, collection, vec![marker]).await?;
    if !compat(store, collection, expected).await? {
        return Err(invalid(
            "Qdrant compatibility point missing after insertion",
        ));
    }
    Ok(())
}

/// Import concepts from a bundle. Unassigned handwritten OKF concepts may be assigned the
/// explicitly selected project. Native and already assigned records keep their original scope.
/// Known conflicts stop execution before writes. An external concurrent change is reported after
/// its batch and a retry is safe: the server only inserts missing point IDs.
pub async fn import_qdrant_okf(
    store: &QdrantVectorStore,
    collection: &str,
    bundle: &OkfBackend,
    project: Option<&str>,
    dry_run: bool,
) -> MemoryResult<ExchangeReport> {
    import_qdrant_okf_with_revisions(store, collection, bundle, project, dry_run, &[]).await
}

/// Resolve specified edited records by creating independent revisions. Each selector is the exact
/// scoped memory ID reported by an ordinary import conflict. The existing record is preserved.
pub async fn import_qdrant_okf_with_revisions(
    store: &QdrantVectorStore,
    collection: &str,
    bundle: &OkfBackend,
    project: Option<&str>,
    dry_run: bool,
    revisions: &[String],
) -> MemoryResult<ExchangeReport> {
    validate_selection(collection, project)?;
    let selected: BTreeSet<_> = revisions.iter().map(String::as_str).collect();
    let mut report = ExchangeReport::default();
    if !bundle.root().is_dir() {
        return Err(invalid(format!(
            "OKF import source is not a directory: {}",
            bundle.root().display()
        )));
    }
    let mut records = Vec::new();
    let mut ids = BTreeSet::new();
    let mut addresses = BTreeSet::new();
    for r in bundle.records()? {
        let Some(record) = import_scope(r, project) else {
            report.skip("project");
            continue;
        };
        let item = Incoming::new(record)?;
        if !ids.insert(item.record.id.to_string()) || !addresses.insert(item.address.clone()) {
            report.conflicts.push(item.record.id.to_string());
        }
        records.push(item);
    }
    if let Some(id) = selected.iter().find(|id| !ids.contains(**id)) {
        return Err(invalid(format!(
            "requested revision ID {id} is not present in the selected input"
        )));
    }
    if !report.conflicts.is_empty() || records.is_empty() {
        return Ok(report);
    }
    let expected = CollectionCompat::current();
    let exists = store
        .client()
        .collection_exists(collection)
        .await
        .map_err(qdrant_error)?;
    if exists {
        validate_shape(store, collection, &expected).await?;
        compat(store, collection, &expected).await?;
    }
    let mut pending = Vec::new();
    let mut additions = Vec::new();
    for batch in records.chunks(PAGE) {
        let state = if exists {
            statuses(store, collection, &batch.iter().collect::<Vec<_>>()).await?
        } else {
            vec![Status::Absent; batch.len()]
        };
        for (item, state) in batch.iter().zip(state) {
            if selected.contains(item.record.id.as_str()) {
                match state {
                    Status::Edited => {
                        let revision = make_revision(item)?;
                        if !ids.insert(revision.record.id.to_string())
                            || !addresses.insert(revision.address.clone())
                        {
                            report.conflicts.push(revision.record.id.to_string());
                        } else {
                            report
                                .revisions
                                .insert(item.record.id.to_string(), revision.record.id.to_string());
                            additions.push(revision);
                        }
                    }
                    Status::Conflict => report.conflicts.push(item.record.id.to_string()),
                    Status::Absent | Status::Equal => {
                        return Err(invalid(format!(
                            "requested revision {} has no conflicting existing content",
                            item.record.id
                        )));
                    }
                }
            } else {
                match state {
                    Status::Equal => report.unchanged += 1,
                    Status::Edited | Status::Conflict => {
                        report.conflicts.push(item.record.id.to_string())
                    }
                    Status::Absent => pending.push(item),
                }
            }
        }
    }
    for batch in additions.chunks(PAGE) {
        let state = statuses(store, collection, &batch.iter().collect::<Vec<_>>()).await?;
        for (item, state) in batch.iter().zip(state) {
            match state {
                Status::Equal => report.unchanged += 1,
                Status::Absent => pending.push(item),
                Status::Conflict | Status::Edited => {
                    report.conflicts.push(item.record.id.to_string())
                }
            }
        }
    }
    if !report.conflicts.is_empty() || pending.is_empty() {
        return Ok(report);
    }
    let server = store.client().health_check().await.map_err(qdrant_error)?;
    if !supports_insert_only(&server.version) {
        return Err(MemoryError::Backend(format!(
            "safe OKF import requires Qdrant 1.17+ insert_only, server is {}",
            server.version
        )));
    }
    if dry_run {
        if exists {
            empty_or_compatible(store, collection, &expected).await?;
        }
        report.written = pending.len();
        return Ok(report);
    }
    prepare_target(store, collection, &expected).await?;
    let embedder = crate::runtime_embedder();
    // A verified, previously absent record satisfies the apply plan even if a concurrent
    // importer inserted identical bytes first; Qdrant does not report per-point insertion counts.
    for batch in pending.chunks(PAGE) {
        let mut points = Vec::with_capacity(batch.len());
        for item in batch {
            let vector = embedder.embed_passage(&item.record.content)?;
            points.push(
                store
                    .exchange_point(collection, item.address.point_id(), vector, item.payload()?)
                    .await?,
            );
        }
        insert_only(store, collection, points).await?;
        for (item, status) in batch.iter().zip(statuses(store, collection, batch).await?) {
            if status == Status::Equal {
                report.written += 1;
            } else {
                report.conflicts.push(item.record.id.to_string());
            }
        }
        if !report.conflicts.is_empty() {
            break;
        }
    }
    Ok(report)
}

#[cfg(test)]
mod tests;
