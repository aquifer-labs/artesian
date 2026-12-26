// SPDX-License-Identifier: Apache-2.0

//! pgvector `VectorStore` adapter.
//!
//! Requires a PostgreSQL database with the `pgvector` extension installed. Connect via
//! [`PgVectorStore::connect`] and gate integration tests with `#[ignore]` unless
//! `PGVECTOR_URL` is set:
//!
//! ```ignore
//! #[tokio::test]
//! #[ignore = "requires PGVECTOR_URL"]
//! async fn pgvector_roundtrip() {
//!     let url = std::env::var("PGVECTOR_URL").expect("PGVECTOR_URL must be set");
//!     let store = PgVectorStore::connect(&url).await.expect("connect");
//!     // ...
//! }
//! ```

use std::sync::Arc;

use futures_util::{FutureExt, TryStreamExt, future::BoxFuture, pin_mut};
use pgvector::Vector;
use serde_json::Value;
use tokio_postgres::{Client, NoTls, error::SqlState, types::ToSql};

use crate::{
    Distance, Filter, FilterCondition, FilterValue, MemoryError, MemoryResult, PayloadIndex,
    VectorCollection, VectorMemoryBackend, VectorMemoryConfig, VectorPoint, VectorSearch,
    VectorSearchHit, VectorSearchSource, VectorStore, VectorStoreCapabilities,
    vector::{
        has_node_selector, is_safe_field_path, must_string_eq, payload_matches_filter, tag_groups,
    },
};

pub type PgVectorBackend = VectorMemoryBackend<PgVectorStore>;

/// pgvector-backed `VectorStore`.
///
/// Uses PostgreSQL with the `pgvector` extension. Two tables per collection:
/// - `artesian_{name}_records`: stores the payload JSON
/// - `artesian_{name}_vectors`: stores the embedding vector
///
/// Keyword search uses PostgreSQL full-text search (`plainto_tsquery`). Vector search uses the
/// `<=>` cosine-distance operator from pgvector.
#[derive(Clone)]
pub struct PgVectorStore {
    client: Arc<Client>,
}

impl PgVectorStore {
    /// Connect to a PostgreSQL database and enable the `vector` extension.
    pub async fn connect(url: &str) -> MemoryResult<Self> {
        let (client, connection) = tokio_postgres::connect(url, NoTls)
            .await
            .map_err(|e| MemoryError::Database(e.to_string()))?;
        tokio::spawn(async move {
            if let Err(e) = connection.await {
                eprintln!("pgvector connection error: {e}");
            }
        });
        client
            .execute("CREATE EXTENSION IF NOT EXISTS vector", &[])
            .await
            .map_err(|e| MemoryError::Database(e.to_string()))?;
        Ok(Self {
            client: Arc::new(client),
        })
    }

    /// Convenience constructor — creates a [`PgVectorBackend`] using the default embedding config.
    pub fn memory_backend(self, collection: impl Into<String>) -> MemoryResult<PgVectorBackend> {
        VectorMemoryBackend::new(self, VectorMemoryConfig::new(collection))
    }
}

fn collection_names(collection: &str) -> (String, String) {
    let safe: String = collection
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    let safe = safe.trim_matches('_').to_string();
    (
        format!("artesian_{safe}_records"),
        format!("artesian_{safe}_vectors"),
    )
}

impl VectorStore for PgVectorStore {
    fn collection_present(&self, collection: &str) -> BoxFuture<'_, MemoryResult<bool>> {
        let (records, _) = collection_names(collection);
        async move {
            self.client
                .query_one("SELECT to_regclass($1) IS NOT NULL", &[&records])
                .await
                .map(|row| row.get(0))
                .map_err(|error| MemoryError::Database(error.to_string()))
        }
        .boxed()
    }

    fn control_journal(&self, collection: &str) -> Option<crate::control::ControlJournal> {
        Some(crate::control::ControlJournal::new(PgControlStorage {
            client: self.client.clone(),
            collection: collection.to_owned(),
            initialized: tokio::sync::OnceCell::new(),
        }))
    }

    fn ensure_collection(&self, collection: VectorCollection) -> BoxFuture<'_, MemoryResult<()>> {
        async move {
            let (records, vectors) = collection_names(&collection.name);
            let dist_ops = match collection.distance {
                Distance::Cosine => "vector_cosine_ops",
                Distance::Dot => "vector_ip_ops",
                Distance::Euclidean => "vector_l2_ops",
            };
            let sql = format!(
                "CREATE TABLE IF NOT EXISTS {records} (
                     id TEXT PRIMARY KEY,
                     node_id TEXT NOT NULL,
                     payload JSONB NOT NULL
                 );
                 CREATE INDEX IF NOT EXISTS {records}_node_idx ON {records}(node_id);
                 CREATE TABLE IF NOT EXISTS {vectors} (
                     id TEXT PRIMARY KEY REFERENCES {records}(id) ON DELETE CASCADE,
                     embedding VECTOR({dim})
                 );
                 CREATE INDEX IF NOT EXISTS {vectors}_embed_idx
                     ON {vectors} USING ivfflat (embedding {dist_ops})
                     WITH (lists = 10);",
                dim = collection.dimensions,
            );
            // Errors creating the ivfflat index on empty tables are non-fatal on older pgvector
            // (requires at least one row). We ignore them and fall back to sequential scan.
            if let Err(e) = self.client.batch_execute(&sql).await {
                let msg = e.to_string();
                if !msg.contains("ivfflat") && !msg.contains("does not exist") {
                    return Err(MemoryError::Database(msg));
                }
                // Retry without the index
                let sql_no_idx = format!(
                    "CREATE TABLE IF NOT EXISTS {records} (
                         id TEXT PRIMARY KEY,
                         node_id TEXT NOT NULL,
                         payload JSONB NOT NULL
                     );
                     CREATE INDEX IF NOT EXISTS {records}_node_idx ON {records}(node_id);
                     CREATE TABLE IF NOT EXISTS {vectors} (
                         id TEXT PRIMARY KEY REFERENCES {records}(id) ON DELETE CASCADE,
                         embedding VECTOR({dim})
                     );",
                    dim = collection.dimensions,
                );
                self.client
                    .batch_execute(&sql_no_idx)
                    .await
                    .map_err(|e| MemoryError::Database(e.to_string()))?;
            }
            Ok(())
        }
        .boxed()
    }

    fn ensure_payload_index(
        &self,
        collection: &str,
        index: PayloadIndex,
    ) -> BoxFuture<'_, MemoryResult<()>> {
        let collection = collection.to_string();
        async move {
            // node_id already has a btree column index from ensure_collection. For other
            // payload fields (tenancy fields, metadata.parent_node) build an expression
            // index over the JSONB path so equality filters use an index instead of a
            // sequential scan.
            if index.field == "node_id" || !is_safe_field_path(&index.field) {
                return Ok(());
            }
            let (records, _) = collection_names(&collection);
            let path = index.field.split('.').collect::<Vec<_>>().join(",");
            let index_name = format!("{records}_{}_idx", index.field.replace('.', "_"));
            let sql = format!(
                "CREATE INDEX IF NOT EXISTS {index_name} ON {records} ((payload #>> '{{{path}}}'))"
            );
            self.client
                .batch_execute(&sql)
                .await
                .map_err(|e| MemoryError::Database(e.to_string()))?;
            Ok(())
        }
        .boxed()
    }

    fn upsert(
        &self,
        collection: &str,
        points: Vec<VectorPoint>,
    ) -> BoxFuture<'_, MemoryResult<()>> {
        self.write_points(collection, points, false)
    }

    fn insert_revision_points(
        &self,
        collection: &str,
        points: Vec<VectorPoint>,
    ) -> BoxFuture<'_, MemoryResult<()>> {
        self.write_points(collection, points, true)
    }

    fn record_revision_usefulness(
        &self,
        collection: &str,
        id: &str,
    ) -> BoxFuture<'_, MemoryResult<()>> {
        let (records, _) = collection_names(collection);
        let id = id.to_owned();
        async move {
            self.client
                .execute(
                    &format!(
                "UPDATE {records} SET payload = payload || jsonb_build_object('useful_count',
                    LEAST(4294967295, COALESCE((payload->>'useful_count')::bigint, 0) + 1))
                 WHERE id = $1"
            ),
                    &[&id],
                )
                .await
                .map_err(|error| MemoryError::Database(error.to_string()))?;
            Ok(())
        }
        .boxed()
    }

    fn record_access<'a>(
        &'a self,
        collection: &'a str,
        hits: &'a [crate::SearchHit],
        at: chrono::DateTime<chrono::Utc>,
    ) -> BoxFuture<'a, MemoryResult<()>> {
        async move {
            let (records, _) = collection_names(collection);
            let timestamp = at.to_rfc3339();
            let sql = format!(
                "UPDATE {records} SET payload = payload || jsonb_build_object(
                    'access_count', LEAST(4294967295, COALESCE((payload->>'access_count')::bigint, 0) + 1),
                    'last_access', CASE WHEN ((payload->>'last_access')::timestamptz) > ($2::text)::timestamptz
                        THEN payload->>'last_access' ELSE $2 END)
                 WHERE id = $1 AND payload->'metadata'->>'artesian_revision_group' IS NOT NULL"
            );
            for hit in hits {
                self.client.execute(&sql, &[&hit.record.id.as_str(), &timestamp]).await
                    .map_err(|error| MemoryError::Database(error.to_string()))?;
            }
            Ok(())
        }.boxed()
    }

    fn compare_revision_state(
        &self,
        collection: &str,
        id: &str,
        expected: crate::MemoryState,
        staged: bool,
        replacement: Value,
    ) -> BoxFuture<'_, MemoryResult<()>> {
        let collection = collection.to_owned();
        let id = id.to_owned();
        async move {
            let (records, _) = collection_names(&collection);
            let expected = crate::revision::state_name(expected);
            self.client.execute(&format!(
                "UPDATE {records} SET payload = payload || $4::jsonb
                 WHERE id = $1 AND COALESCE(payload->>'state', 'active') = $2
                       AND COALESCE(payload->'metadata'->>'artesian_revision_phase' = 'staged', false) = $3"
            ), &[&id, &expected, &staged, &replacement]).await
                .map_err(|error| MemoryError::Database(error.to_string()))?;
            Ok(())
        }.boxed()
    }

    fn search(
        &self,
        collection: &str,
        search: VectorSearch,
    ) -> BoxFuture<'_, MemoryResult<Vec<VectorSearchHit>>> {
        let collection = collection.to_string();
        async move {
            match search.source {
                VectorSearchSource::Vector | VectorSearchSource::Hybrid
                    if search.vector.is_some() =>
                {
                    self.vector_search(
                        &collection,
                        search.vector.as_deref().expect("checked above"),
                        &search.filter,
                        search.limit,
                    )
                    .await
                }
                VectorSearchSource::Vector => Ok(Vec::new()),
                VectorSearchSource::Keyword | VectorSearchSource::Hybrid => {
                    self.keyword_search(
                        &collection,
                        search.text.as_deref().unwrap_or(""),
                        &search.filter,
                        search.limit,
                    )
                    .await
                }
            }
        }
        .boxed()
    }

    fn get(
        &self,
        collection: &str,
        point_id: &str,
    ) -> BoxFuture<'_, MemoryResult<Option<VectorPoint>>> {
        let collection = collection.to_string();
        let point_id = point_id.to_string();
        async move {
            let (records, _) = collection_names(&collection);
            let row = self
                .client
                .query_opt(
                    &format!("SELECT id, payload FROM {records} WHERE id = $1"),
                    &[&point_id],
                )
                .await
                .map_err(|e| MemoryError::Database(e.to_string()))?;
            row.map(|r| row_to_point(&r)).transpose()
        }
        .boxed()
    }

    fn delete_points(
        &self,
        collection: &str,
        ids: &[String],
    ) -> BoxFuture<'_, MemoryResult<usize>> {
        let collection = collection.to_string();
        let ids = ids.to_vec();
        async move {
            if ids.is_empty() {
                return Ok(0);
            }
            let (records, _) = collection_names(&collection);
            let deleted = self
                .client
                .execute(
                    &format!("DELETE FROM {records} WHERE id = ANY($1)"),
                    &[&ids],
                )
                .await
                .map_err(|e| MemoryError::Database(e.to_string()))?;
            Ok(deleted as usize)
        }
        .boxed()
    }

    fn visit_payloads<'a>(
        &'a self,
        collection: &str,
        filter: Filter,
        visit: &'a mut (dyn FnMut(VectorPoint) -> MemoryResult<()> + Send),
    ) -> BoxFuture<'a, MemoryResult<()>> {
        let (records, _) = collection_names(collection);
        async move {
            let sql = format!(
                "SELECT id, payload FROM {records} {where_clause}",
                where_clause = filter_where_clause(&filter),
            );
            let rows = self
                .client
                .query_raw(&sql, std::iter::empty::<&(dyn ToSql + Sync)>())
                .await
                .map_err(|error| MemoryError::Database(error.to_string()))?;
            pin_mut!(rows);
            while let Some(row) = rows
                .try_next()
                .await
                .map_err(|error| MemoryError::Database(error.to_string()))?
            {
                let point = row_to_point(&row)?;
                if payload_matches_filter(&point.payload, &filter) {
                    visit(point)?;
                }
            }
            Ok(())
        }
        .boxed()
    }

    fn distinct_payload_values(
        &self,
        collection: &str,
        field: &str,
    ) -> BoxFuture<'_, MemoryResult<Vec<String>>> {
        let collection = collection.to_string();
        let field = field.to_string();
        async move {
            if !is_safe_field_path(&field) {
                return Ok(Vec::new());
            }
            let (records, _) = collection_names(&collection);
            let path = field.split('.').collect::<Vec<_>>().join(",");
            let rows = self
                .client
                .query(
                    &format!(
                        "SELECT DISTINCT payload #>> '{{{path}}}' AS value
                         FROM {records}
                         WHERE payload #>> '{{{path}}}' IS NOT NULL
                         ORDER BY value"
                    ),
                    &[],
                )
                .await
                .map_err(|e| MemoryError::Database(e.to_string()))?;
            Ok(rows.iter().map(|row| row.get::<_, String>(0)).collect())
        }
        .boxed()
    }

    fn capabilities(&self) -> VectorStoreCapabilities {
        VectorStoreCapabilities {
            supports_server_side_hybrid: false,
            supports_sparse: false,
        }
    }
}

struct PgControlStorage {
    client: Arc<Client>,
    collection: String,
    initialized: tokio::sync::OnceCell<()>,
}

impl crate::control::ControlStorage for PgControlStorage {
    fn list_head_addresses<'a>(
        &'a self,
        namespace: &'a str,
    ) -> BoxFuture<'a, MemoryResult<Vec<String>>> {
        async move {
            let prefix = format!("{}{namespace}-%", crate::control::CONTROL_ID_PREFIX);
            match self.client.query(
                "SELECT address FROM _artesian_control_v1 WHERE collection = $1 AND address LIKE $2",
                &[&self.collection, &prefix],
            ).await {
                Ok(rows) => Ok(rows.into_iter().map(|row| row.get(0)).collect()),
                Err(error) if error.code() == Some(&SqlState::UNDEFINED_TABLE) => Ok(Vec::new()),
                Err(error) => Err(MemoryError::Database(error.to_string())),
            }
        }.boxed()
    }

    fn read<'a>(&'a self, address: &'a str) -> BoxFuture<'a, MemoryResult<Option<String>>> {
        async move {
            match self
                .client
                .query_opt(
                    "SELECT value FROM _artesian_control_v1 WHERE collection = $1 AND address = $2",
                    &[&self.collection, &address],
                )
                .await
            {
                Ok(row) => Ok(row.map(|row| row.get(0))),
                Err(error) if error.code() == Some(&SqlState::UNDEFINED_TABLE) => Ok(None),
                Err(error) => Err(MemoryError::Database(error.to_string())),
            }
        }
        .boxed()
    }

    fn compare_exchange<'a>(
        &'a self,
        address: &'a str,
        expected: Option<&'a str>,
        replacement: &'a str,
    ) -> BoxFuture<'a, MemoryResult<crate::control::WriteAck>> {
        async move {
            self.initialized.get_or_try_init(|| async {
                self.client.batch_execute(
                    "DO $control$ BEGIN
                         PERFORM pg_advisory_xact_lock(hashtext('_artesian_control_v1'));
                         CREATE TABLE IF NOT EXISTS _artesian_control_v1 (
                             collection TEXT NOT NULL, address TEXT NOT NULL, value TEXT NOT NULL,
                             PRIMARY KEY (collection, address)
                         );
                     END $control$;",
                ).await.map_err(|error| MemoryError::Database(error.to_string()))
            }).await?;
            let result = match expected {
                Some(value) => self.client.execute(
                    "UPDATE _artesian_control_v1 SET value = $3 WHERE collection = $1 AND address = $2 AND value = $4",
                    &[&self.collection, &address, &replacement, &value],
                ).await,
                None => self.client.execute(
                    "INSERT INTO _artesian_control_v1 (collection, address, value) VALUES ($1, $2, $3) ON CONFLICT DO NOTHING",
                    &[&self.collection, &address, &replacement],
                ).await,
            };
            match result {
                Ok(_) => Ok(crate::control::WriteAck::Received),
                Err(error) if error.as_db_error().is_some() => {
                    Err(MemoryError::Database(error.to_string()))
                }
                Err(error) => Ok(crate::control::WriteAck::Indeterminate(
                    MemoryError::Database(error.to_string())
                )),
            }
        }.boxed()
    }
}

impl PgVectorStore {
    fn write_points(
        &self,
        collection: &str,
        points: Vec<VectorPoint>,
        insert_only: bool,
    ) -> BoxFuture<'_, MemoryResult<()>> {
        let collection = collection.to_string();
        async move {
            let (records, vectors) = collection_names(&collection);
            let conflict = if insert_only {
                "DO NOTHING"
            } else {
                "DO UPDATE SET node_id = EXCLUDED.node_id, payload = EXCLUDED.payload"
            };
            // Write the payload and embedding atomically for each point.
            let sql = format!(
                "WITH stored_record AS (
                     INSERT INTO {records}(id, node_id, payload)
                     VALUES ($1, $2, $3::jsonb)
                     ON CONFLICT(id) {conflict}
                     RETURNING id
                 )
                 INSERT INTO {vectors}(id, embedding)
                 SELECT id, $4::vector FROM stored_record
                 ON CONFLICT(id) DO UPDATE SET embedding = EXCLUDED.embedding"
            );
            for point in points {
                let node_id = point
                    .payload
                    .get("node_id")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let vector = Vector::from(point.vector);
                self.client
                    .execute(&sql, &[&point.id, &node_id, &point.payload, &vector])
                    .await
                    .map_err(|e| MemoryError::Database(e.to_string()))?;
            }
            Ok(())
        }
        .boxed()
    }

    async fn vector_search(
        &self,
        collection: &str,
        vector: &[f32],
        filter: &Filter,
        limit: usize,
    ) -> MemoryResult<Vec<VectorSearchHit>> {
        let (records, vectors) = collection_names(collection);
        let embed = Vector::from(vector.to_vec());
        let rows = self
            .client
            .query(
                &format!(
                    "SELECT r.id, r.payload, (v.embedding <=> $1) AS distance
                     FROM {vectors} v
                     JOIN {records} r ON r.id = v.id
                     {where_clause}
                     ORDER BY v.embedding <=> $1
                     LIMIT $2",
                    where_clause = filter_where_clause(filter),
                ),
                &[&embed, &(limit.max(1) as i64)],
            )
            .await
            .map_err(|e| MemoryError::Database(e.to_string()))?;

        rows.iter()
            .filter_map(|row| {
                let point = row_to_point(row).ok()?;
                if !payload_matches_filter(&point.payload, filter) {
                    return None;
                }
                let distance: f64 = row.get(2);
                Some(Ok(VectorSearchHit {
                    point,
                    score: (1.0 / (1.0 + distance.max(0.0))) as f32,
                }))
            })
            .collect()
    }

    async fn keyword_search(
        &self,
        collection: &str,
        text: &str,
        filter: &Filter,
        limit: usize,
    ) -> MemoryResult<Vec<VectorSearchHit>> {
        let (records, _) = collection_names(collection);
        if text.trim().is_empty() {
            let exact = has_node_selector(filter) || tag_groups(filter).next().is_some();
            let sql = if exact {
                format!(
                    "SELECT id, payload FROM {records}
                     WHERE ($2::text IS NULL OR id > $2) {and_clause}
                     ORDER BY id LIMIT $1",
                    and_clause = filter_and_clause(filter),
                )
            } else {
                format!(
                    "SELECT id, payload FROM {records} {where_clause} LIMIT $1",
                    where_clause = filter_where_clause(filter),
                )
            };
            let limit = limit.max(1);
            let batch_size = i64::try_from(limit).unwrap_or(i64::MAX);
            let mut after: Option<String> = None;
            let mut hits = Vec::new();
            loop {
                let parameters: [&(dyn ToSql + Sync); 2] = [&batch_size, &after];
                let rows = self
                    .client
                    .query(&sql, &parameters[..if exact { 2 } else { 1 }])
                    .await
                    .map_err(|e| MemoryError::Database(e.to_string()))?;
                hits.extend(
                    rows.iter()
                        .filter_map(|row| row_to_point(row).ok())
                        .filter(|point| payload_matches_filter(&point.payload, filter))
                        .take(limit - hits.len())
                        .map(|point| VectorSearchHit { point, score: 1.0 }),
                );
                if !exact || rows.len() < limit || hits.len() == limit {
                    return Ok(hits);
                }
                after = rows.last().map(|row| row.get(0));
            }
        }
        let rows = self
            .client
            .query(
                &format!(
                    "SELECT id, payload,
                         ts_rank(to_tsvector('english', payload->>'content'),
                                 plainto_tsquery('english', $1), 32 /* rank/(rank+1) */) AS rank
                     FROM {records}
                     WHERE to_tsvector('english', payload->>'content')
                           @@ plainto_tsquery('english', $1)
                     {and_clause}
                     ORDER BY rank DESC
                     LIMIT $2",
                    and_clause = filter_and_clause(filter),
                ),
                &[&text, &(limit.max(1) as i64)],
            )
            .await
            .map_err(|e| MemoryError::Database(e.to_string()))?;

        rows.iter()
            .filter_map(|row| {
                let point = row_to_point(row).ok()?;
                if !payload_matches_filter(&point.payload, filter) {
                    return None;
                }
                Some(
                    row.try_get::<_, f32>(2)
                        .map(|score| VectorSearchHit { point, score })
                        .map_err(|error| MemoryError::Database(error.to_string())),
                )
            })
            .collect()
    }
}

fn row_to_point(row: &tokio_postgres::Row) -> MemoryResult<VectorPoint> {
    let id: String = row.get(0);
    let payload_str: serde_json::Value = row
        .try_get::<_, serde_json::Value>(1)
        .map_err(|e| MemoryError::Database(e.to_string()))?;
    Ok(VectorPoint {
        id,
        vector: Vec::new(),
        payload: payload_str,
    })
}

/// SQL fragments pushing the filter's string-equality conditions: `node_id` via its
/// column, other fields via the JSONB path operator (`payload #>> '{a,b}'`). This lets
/// filter-only and keyword queries hit an index and return **all** matching rows (e.g.
/// every sibling chunk of a parent), not just the first page. Values are single-quote
/// escaped and field paths are validated, so they are safe to inline. Conditions not
/// pushed here are still enforced by `payload_matches_filter` after the DB returns rows.
fn sql_eq_parts(filter: &Filter) -> Vec<String> {
    must_string_eq(filter)
        .into_iter()
        .filter_map(|(field, value)| {
            let escaped = value.replace('\'', "''");
            if field == "node_id" {
                Some(format!("node_id = '{escaped}'"))
            } else if is_safe_field_path(field) {
                let path = field.split('.').collect::<Vec<_>>().join(",");
                Some(format!("payload #>> '{{{path}}}' = '{escaped}'"))
            } else {
                None
            }
        })
        .collect()
}

fn sql_filter_parts(filter: &Filter) -> Vec<String> {
    let mut parts = sql_eq_parts(filter);
    let mut tags = tag_groups(filter).peekable();
    if tags.peek().is_none() {
        return parts;
    }
    for group in tags {
        let values = group.into_iter().filter_map(sql_text).collect::<Vec<_>>();
        parts.push(format!(
            "(jsonb_typeof(payload->'tags') IN ('array', 'string') \
              AND (payload->'tags') ?| ARRAY[{}]::text[])",
            values.join(",")
        ));
    }
    // Tag-filtered rankings must apply the normal project and lifecycle gates before LIMIT.
    if !filter.should.is_empty()
        && let Some(projects) = filter
            .should
            .iter()
            .map(tagged_scope_condition)
            .collect::<Option<Vec<_>>>()
    {
        parts.push(format!("({})", projects.join(" OR ")));
    }
    for condition in &filter.must {
        if let FilterCondition::Nested(nested) = condition
            && nested.must.is_empty()
            && nested.must_not.is_empty()
            && !nested.should.is_empty()
            && let Some(projects) = nested
                .should
                .iter()
                .map(tagged_scope_condition)
                .collect::<Option<Vec<_>>>()
        {
            parts.push(format!("({})", projects.join(" OR ")));
        }
    }
    for excluded in filter.must_not.iter().filter_map(tagged_scope_condition) {
        parts.push(format!("NOT COALESCE(({excluded}), FALSE)"));
    }
    parts
}

fn tagged_scope_condition(condition: &FilterCondition) -> Option<String> {
    match condition {
        FilterCondition::Eq {
            field,
            value: FilterValue::String(value),
        } if matches!(field.as_str(), "project" | "state") => {
            Some(format!("payload->>'{field}' = {}", sql_text(value)?))
        }
        FilterCondition::Exists { field } if field == "project" => {
            Some("(payload->'project' IS NULL OR payload->'project' = 'null'::jsonb)".to_owned())
        }
        FilterCondition::Eq {
            field,
            value: FilterValue::String(value),
        } if field == "node_id" => Some(format!("node_id = {}", sql_text(value)?)),
        FilterCondition::In { field, values } if field == "state" => {
            let values: Vec<_> = values
                .iter()
                .map(|value| match value {
                    FilterValue::String(value) => sql_text(value),
                    _ => None,
                })
                .collect::<Option<_>>()?;
            Some(format!(
                "payload->>'state' = ANY(ARRAY[{}]::text[])",
                values.join(",")
            ))
        }
        _ => None,
    }
}

/// Escape a PostgreSQL text literal independently of standard_conforming_strings.
fn sql_text(text: &str) -> Option<String> {
    if text.contains('\0') {
        return None;
    }
    Some(format!(
        "E'{}'",
        text.replace('\\', "\\\\").replace('\'', "''")
    ))
}

fn filter_where_clause(filter: &Filter) -> String {
    let parts = sql_filter_parts(filter);
    if parts.is_empty() {
        String::new()
    } else {
        format!("WHERE {}", parts.join(" AND "))
    }
}

fn filter_and_clause(filter: &Filter) -> String {
    let parts = sql_filter_parts(filter);
    if parts.is_empty() {
        String::new()
    } else {
        format!("AND {}", parts.join(" AND "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sql_filter_parts_pushes_nested_project_union_for_tag_queries() {
        let mut filter = Filter::project_union("selected");
        filter.must_eq("user_id", "operator");
        filter.must_eq("tags", "synthetic");
        filter.must_not.push(FilterCondition::In {
            field: "state".into(),
            values: vec![
                FilterValue::String("archived".into()),
                FilterValue::String("retracted".into()),
            ],
        });
        let sql = filter_where_clause(&filter);
        assert!(
            sql.contains("payload->>'project' = E'selected'"),
            "missing nested project pushdown in: {sql}"
        );
        assert!(
            sql.contains("payload->>'project' = E'shared'")
                && sql.contains("payload->'project' IS NULL"),
            "missing shared/null arms in: {sql}"
        );
        assert!(
            sql.contains("NOT COALESCE((payload->>'state' = ANY("),
            "missing state exclusion in: {sql}"
        );
    }

    /// Full integration test — requires a PostgreSQL instance with pgvector installed.
    ///
    /// Run on a disposable database with `PGVECTOR_URL` set:
    /// `cargo test -p aquifer --features pgvector --lib pgvector::tests::pgvector_store_roundtrip -- --ignored --exact`
    #[tokio::test]
    #[ignore = "requires PGVECTOR_URL env var pointing to a pgvector-enabled database"]
    async fn pgvector_store_roundtrip() {
        let url = std::env::var("PGVECTOR_URL").expect("PGVECTOR_URL must be set");
        let store = PgVectorStore::connect(&url).await.expect("connect");

        let collection = "integration_test_roundtrip";
        store
            .ensure_collection(VectorCollection {
                name: collection.to_string(),
                dimensions: 3,
                distance: Distance::Cosine,
                quantization: Default::default(),
            })
            .await
            .expect("ensure_collection");

        let mut point = VectorPoint {
            id: "test-id-1".to_string(),
            vector: vec![1.0, 0.0, 0.0],
            payload: serde_json::json!({
                "id": "test-id-1",
                "node_id": "node:test-1",
                "content": "pgvector integration test record",
                "tags": ["synthetic", "pgvector"],
                "tier": "l1-atom",
                "metadata": {"source": "library", "details": [true, 7, null, "O'Brien 東京"]},
                "created_at": "2024-01-01T00:00:00Z"
            }),
        };
        store
            .upsert(collection, vec![point.clone()])
            .await
            .expect("upsert");

        let fetched = store
            .get(collection, "test-id-1")
            .await
            .expect("get")
            .expect("point should exist");
        assert_eq!(fetched.id, point.id);
        assert_eq!(fetched.payload, point.payload);

        let hits = store
            .search(
                collection,
                VectorSearch {
                    vector: Some(point.vector.clone()),
                    text: None,
                    filter: Filter::default(),
                    limit: 5,
                    source: VectorSearchSource::Vector,
                },
            )
            .await
            .expect("vector search");
        assert!(
            !hits.is_empty(),
            "vector search should return at least one hit"
        );
        assert_eq!(hits[0].point.id, point.id);
        assert_eq!(hits[0].point.payload, point.payload);
        assert!(hits[0].score > 0.99);

        point.vector = vec![0.0, 1.0, 0.0];
        point.payload["node_id"] = serde_json::json!("node:test-updated");
        point.payload["content"] = serde_json::json!("updated lantern lantern lantern fixture");
        point.payload["metadata"]["details"] = serde_json::json!([false, 0, "révision"]);
        store
            .upsert(collection, vec![point.clone()])
            .await
            .expect("update the same point ID");
        let mut invalid = point.clone();
        invalid.vector.pop();
        invalid.payload["content"] = serde_json::json!("must not replace the record");
        assert!(store.upsert(collection, vec![invalid]).await.is_err());

        let fetched = store
            .get(collection, &point.id)
            .await
            .expect("get after rejected update")
            .expect("the existing point should remain");
        assert_eq!(fetched.payload, point.payload);

        let hits = store
            .search(
                collection,
                VectorSearch {
                    vector: Some(point.vector.clone()),
                    text: None,
                    filter: Filter::node_id("node:test-updated"),
                    limit: 5,
                    source: VectorSearchSource::Vector,
                },
            )
            .await
            .expect("search the updated point");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].point.id, point.id);
        assert_eq!(hits[0].point.payload, point.payload);
        assert!(hits[0].score > 0.99);

        let mut other = point.clone();
        other.id = "test-id-2".to_string();
        other.payload["id"] = serde_json::json!("test-id-2");
        other.payload["node_id"] = serde_json::json!("node:test-2");
        other.payload["content"] = serde_json::json!("another lantern story");
        store
            .upsert(collection, vec![other.clone()])
            .await
            .expect("store the second keyword match");

        let mut keyword = VectorSearch {
            vector: None,
            text: Some("lantern".to_string()),
            filter: Filter::default(),
            limit: 5,
            source: VectorSearchSource::Keyword,
        };
        let hits = store
            .search(collection, keyword.clone())
            .await
            .expect("rank the two keyword matches");
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].point.id, point.id);
        assert_eq!(hits[1].point.id, other.id);
        assert_eq!(hits[0].point.payload, point.payload);
        assert_eq!(hits[1].point.payload, other.payload);
        // PostgreSQL's normalized ranks for these documents and the query above.
        assert!((hits[0].score - 0.076_422).abs() < 0.000_1);
        assert!((hits[1].score - 0.057_309).abs() < 0.000_1);

        keyword.text = Some("lanterns!".to_string());
        assert_eq!(
            store
                .search(collection, keyword.clone())
                .await
                .expect("stemmed keyword"),
            hits
        );

        keyword.text = Some("compass".to_string());
        assert!(
            store
                .search(collection, keyword.clone())
                .await
                .expect("keyword miss")
                .is_empty()
        );

        keyword.text = None;
        keyword.filter = Filter::node_id("node:test-updated");
        let hits = store
            .search(collection, keyword)
            .await
            .expect("filter-only search");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].point.id, point.id);
        assert_eq!(hits[0].score, 1.0);

        other.payload["tags"] = serde_json::json!(["synthetic", "l'équipe 東京"]);
        other.payload["project"] = serde_json::json!("selected");
        let mut decoys = Vec::new();
        for (id, project, owner, state) in [
            ("outside", "outside", "operator", "active"),
            ("other-owner", "selected", "other", "active"),
            ("archived", "selected", "operator", "archived"),
        ] {
            let mut decoy = point.clone(); // Higher lexical score than the expected result.
            decoy.id = id.to_owned();
            decoy.payload["id"] = serde_json::json!(id);
            decoy.payload["node_id"] = serde_json::json!(format!("node:{id}"));
            decoy.payload["tags"] = other.payload["tags"].clone();
            decoy.payload["project"] = serde_json::json!(project);
            decoy.payload["user_id"] = serde_json::json!(owner);
            decoy.payload["state"] = serde_json::json!(state);
            decoys.push(decoy);
        }
        other.payload["user_id"] = serde_json::json!("operator");
        decoys.push(other.clone());
        store
            .upsert(collection, decoys)
            .await
            .expect("store scoped ranking fixtures");
        let mut filter = Filter::project_union("selected");
        filter.must_eq("user_id", "operator");
        filter.must_eq("tags", "synthetic");
        filter.must_not.push(FilterCondition::In {
            field: "state".into(),
            values: vec![
                FilterValue::String("archived".into()),
                FilterValue::String("retracted".into()),
            ],
        });
        filter.must.push(FilterCondition::In {
            field: "tags".into(),
            values: ["no match", "l'équipe 東京"]
                .map(|value| FilterValue::String(value.into()))
                .into(),
        });
        for (text, source) in [
            (None, VectorSearchSource::Keyword),
            (Some("lantern".to_owned()), VectorSearchSource::Keyword),
            (None, VectorSearchSource::Vector),
        ] {
            let hits = store
                .search(
                    collection,
                    VectorSearch {
                        vector: Some(point.vector.clone()),
                        text,
                        filter: filter.clone(),
                        limit: 1,
                        source,
                    },
                )
                .await
                .expect("tag filtering before the cap");
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].point.id, other.id);
        }
    }
}
