// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust, zero-ML, deterministic GraphRAG hierarchical community detection
//! (Leiden-style local moving + connectivity refinement), deterministic
//! `CommunityReport` generation, and `hybrid | local | global | drift` retrieval.
//!
//! Strictly isolated by `(tenant_partition, project)` — communities and reports
//! never merge nodes or edges across tenants or projects.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    MemoryBackend, MemoryError, MemoryQuery, MemoryResult, Relation, SearchHit,
    constants::{
        COMMUNITY_REPORT_ENTITY_KIND, COMMUNITY_REPORT_OKF_TYPE, GRAPHRAG_DRIFT_PRIMERS,
        GRAPHRAG_L0_RESOLUTION, GRAPHRAG_L1_RESOLUTION, GRAPHRAG_MAX_ENTITY_DF,
        GRAPHRAG_MAX_ITERATIONS, GRAPHRAG_MAX_MEMBER_IDS, GRAPHRAG_MAX_REPORT_CHARS,
        GRAPHRAG_MAX_TOP_ENTITIES, GRAPHRAG_RELATION_WEIGHT, KEY_COMMUNITY_ID, KEY_COMMUNITY_LEVEL,
        KEY_ENTITY_KIND, KEY_OKF_TYPE, KEY_TOP_ENTITIES,
    },
    graph::{MAX_GRAPH_HOPS, expand_scoped_neighbors},
};

/// RFC 4122 DNS-like fixed UUIDv5 namespace for deterministic Artesian community reports.
pub const COMMUNITY_UUID_NAMESPACE: [u8; 16] = [
    0x6b, 0xa7, 0xb8, 0x10, 0x9d, 0xad, 0x11, 0xd1, 0x80, 0xb4, 0x00, 0xc0, 0x4f, 0xd4, 0x30, 0xc8,
];

/// GraphRAG retrieval mode across `aquifer`, `artesian-mcp`, and CLI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum SearchMode {
    #[default]
    Hybrid,
    Local,
    Global,
    Drift,
}

impl SearchMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hybrid => "hybrid",
            Self::Local => "local",
            Self::Global => "global",
            Self::Drift => "drift",
        }
    }
}

impl std::fmt::Display for SearchMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for SearchMode {
    type Err = MemoryError;

    fn from_str(value: &str) -> MemoryResult<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "hybrid" => Ok(Self::Hybrid),
            "local" => Ok(Self::Local),
            "global" => Ok(Self::Global),
            "drift" => Ok(Self::Drift),
            other => Err(MemoryError::InvalidFile(format!(
                "unknown search mode {other:?}; expected hybrid, local, global, or drift"
            ))),
        }
    }
}

/// Minimal pure-Rust SHA-1 (FIPS 180-4) used exclusively for RFC 4122 UUIDv5 IDs.
fn sha1_digest(data: &[u8]) -> [u8; 20] {
    let mut h0: u32 = 0x6745_2301;
    let mut h1: u32 = 0xEFCD_AB89;
    let mut h2: u32 = 0x98BA_DCFE;
    let mut h3: u32 = 0x1032_5476;
    let mut h4: u32 = 0xC3D2_E1F0;

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(data.len() + 72);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 80];
    for chunk in msg.as_chunks::<64>().0 {
        for (i, word) in chunk.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let (mut a, mut b, mut c, mut d, mut e) = (h0, h1, h2, h3, h4);
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC),
                _ => (b ^ c ^ d, 0xCA62_C1D6),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        h0 = h0.wrapping_add(a);
        h1 = h1.wrapping_add(b);
        h2 = h2.wrapping_add(c);
        h3 = h3.wrapping_add(d);
        h4 = h4.wrapping_add(e);
    }

    let mut out = [0u8; 20];
    out[0..4].copy_from_slice(&h0.to_be_bytes());
    out[4..8].copy_from_slice(&h1.to_be_bytes());
    out[8..12].copy_from_slice(&h2.to_be_bytes());
    out[12..16].copy_from_slice(&h3.to_be_bytes());
    out[16..20].copy_from_slice(&h4.to_be_bytes());
    out
}

/// Deterministic RFC 4122 UUIDv5 string from a namespace and name.
pub fn deterministic_uuid_v5(namespace: &[u8; 16], name: &str) -> String {
    let mut input = Vec::with_capacity(16 + name.len());
    input.extend_from_slice(namespace);
    input.extend_from_slice(name.as_bytes());
    let hash = sha1_digest(&input);
    let mut b = [0u8; 16];
    b.copy_from_slice(&hash[..16]);
    b[6] = (b[6] & 0x0f) | 0x50; // version 5
    b[8] = (b[8] & 0x3f) | 0x80; // RFC 4122 variant
    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        b[0],
        b[1],
        b[2],
        b[3],
        b[4],
        b[5],
        b[6],
        b[7],
        b[8],
        b[9],
        b[10],
        b[11],
        b[12],
        b[13],
        b[14],
        b[15]
    )
}

/// Deterministic IDF-ready lexical sparse encoding matching Qdrant's `lexical_v1` schema.
#[optimize(speed)]
pub fn sparse_encode_lexical(text: &str) -> Vec<(u32, f32)> {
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

/// Input node for pure-Rust hierarchical community detection.
#[derive(Debug, Clone)]
pub struct GraphNodeInput {
    pub id: String,
    pub node_id: String,
    pub tenant_partition: Option<String>,
    pub project: Option<String>,
    pub title: Option<String>,
    pub content: String,
    pub okf_type: Option<String>,
    pub entity_refs: Vec<String>,
    pub tags: Vec<String>,
    pub relations: Vec<Relation>,
    pub dense_vector: Option<Vec<f32>>,
}

/// Assigned L0/L1 community identifiers for one memory node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommunityAssignment {
    pub point_id: String,
    pub node_id: String,
    pub tenant_partition: Option<String>,
    pub project: Option<String>,
    pub community_id: String,
    pub community_level: u8,
    pub macro_community_id: Option<String>,
}

/// Deterministic summary report for one L0 or L1 community, strictly tenant-isolated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CommunityReport {
    pub report_id: String,
    pub node_id: String,
    pub tenant_partition: Option<String>,
    pub project: Option<String>,
    pub community_id: String,
    pub community_level: u8,
    pub parent_community_id: Option<String>,
    pub child_community_ids: Vec<String>,
    pub entity_kind: String,
    pub okf_type: String,
    pub member_count: usize,
    pub top_entities: Vec<String>,
    pub member_node_ids: Vec<String>,
    pub title: String,
    pub content: String,
    pub dense_vector: Option<Vec<f32>>,
}

/// Output of [`build_communities`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CommunityBuildResult {
    pub assignments: Vec<CommunityAssignment>,
    pub reports: Vec<CommunityReport>,
    pub l0_count: usize,
    pub l1_count: usize,
}

fn short_hash(parts: &[&str]) -> String {
    let mut hasher = Sha256::new();
    for (i, part) in parts.iter().enumerate() {
        if i > 0 {
            hasher.update([0x1f]);
        }
        hasher.update(part.as_bytes());
    }
    let digest = hasher.finalize();
    format!(
        "{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5]
    )
}

fn strip_endpoint_prefix(raw: &str) -> &str {
    let trimmed = raw.trim();
    trimmed.strip_prefix("node:").unwrap_or(trimmed)
}

/// Deterministic weighted undirected graph adjacency list.
#[derive(Clone)]
struct WeightedGraph {
    adj: Vec<BTreeMap<usize, f64>>,
    degrees: Vec<f64>,
    total_weight: f64, // sum of edge weights (each undirected edge counted once; 2m = 2*total_weight)
}

impl WeightedGraph {
    fn new(n: usize) -> Self {
        Self {
            adj: vec![BTreeMap::new(); n],
            degrees: vec![0.0; n],
            total_weight: 0.0,
        }
    }

    fn add_edge(&mut self, u: usize, v: usize, w: f64) {
        if u == v || w <= 0.0 || !w.is_finite() {
            return;
        }
        *self.adj[u].entry(v).or_insert(0.0) += w;
        *self.adj[v].entry(u).or_insert(0.0) += w;
        self.degrees[u] += w;
        self.degrees[v] += w;
        self.total_weight += w;
    }
}

/// Run deterministic Leiden-style local moving + connected-component refinement.
/// Returns a partition `comm[i]` with compact contiguous IDs `0..k`.
fn detect_communities_leiden(graph: &WeightedGraph, resolution: f64) -> Vec<usize> {
    let n = graph.adj.len();
    if n == 0 {
        return Vec::new();
    }
    let two_m = 2.0 * graph.total_weight;
    if two_m <= f64::EPSILON {
        return (0..n).collect();
    }

    let mut comm: Vec<usize> = (0..n).collect();
    let mut comm_degree: Vec<f64> = graph.degrees.clone();

    for _iter in 0..GRAPHRAG_MAX_ITERATIONS {
        let mut moved = false;
        for u in 0..n {
            if graph.adj[u].is_empty() {
                continue;
            }
            let cur_c = comm[u];
            let k_u = graph.degrees[u];

            // Sum edge weights from u to each neighboring community.
            let mut weights_to_comm: BTreeMap<usize, f64> = BTreeMap::new();
            for (&v, &w) in &graph.adj[u] {
                *weights_to_comm.entry(comm[v]).or_insert(0.0) += w;
            }

            // Temporarily remove u from its current community.
            comm_degree[cur_c] -= k_u;
            let cur_k_in = weights_to_comm.get(&cur_c).copied().unwrap_or(0.0);
            let cur_gain = cur_k_in - resolution * (comm_degree[cur_c] * k_u) / two_m;

            let mut best_c = cur_c;
            let mut best_gain = cur_gain;

            for (&cand_c, &k_in) in &weights_to_comm {
                if cand_c == cur_c {
                    continue;
                }
                let gain = k_in - resolution * (comm_degree[cand_c] * k_u) / two_m;
                if gain > best_gain + 1e-12
                    || ((gain - best_gain).abs() <= 1e-12
                        && cand_c < best_c
                        && gain > cur_gain + 1e-12)
                {
                    best_c = cand_c;
                    best_gain = gain;
                }
            }

            comm[u] = best_c;
            comm_degree[best_c] += k_u;
            if best_c != cur_c {
                moved = true;
            }
        }
        if !moved {
            break;
        }
    }

    // Leiden connectivity refinement: split any disconnected community into connected components.
    let mut visited = vec![false; n];
    let mut refined = vec![0usize; n];
    let mut next_cid = 0usize;
    let mut queue = VecDeque::new();
    for start in 0..n {
        if visited[start] {
            continue;
        }
        let target_c = comm[start];
        visited[start] = true;
        refined[start] = next_cid;
        queue.push_back(start);
        while let Some(u) = queue.pop_front() {
            for &v in graph.adj[u].keys() {
                if !visited[v] && comm[v] == target_c {
                    visited[v] = true;
                    refined[v] = next_cid;
                    queue.push_back(v);
                }
            }
        }
        next_cid += 1;
    }

    refined
}

fn contract_graph(graph: &WeightedGraph, partition: &[usize], num_comms: usize) -> WeightedGraph {
    let mut contracted = WeightedGraph::new(num_comms);
    for (u, neighbors) in graph.adj.iter().enumerate() {
        let cu = partition[u];
        for (&v, &w) in neighbors {
            if v <= u {
                continue;
            }
            let cv = partition[v];
            if cu != cv {
                contracted.add_edge(cu, cv, w);
            }
        }
    }
    contracted
}

fn normalize_centroid(members: &[&GraphNodeInput]) -> Option<Vec<f32>> {
    let dim = members
        .iter()
        .find_map(|m| m.dense_vector.as_ref().map(Vec::len))?;
    if dim == 0 {
        return None;
    }
    let mut sum = vec![0.0f64; dim];
    let mut count = 0usize;
    for m in members {
        if let Some(ref vec) = m.dense_vector
            && vec.len() == dim
        {
            for (s, &x) in sum.iter_mut().zip(vec.iter()) {
                *s += x as f64;
            }
            count += 1;
        }
    }
    if count == 0 {
        return None;
    }
    let norm = sum.iter().map(|v| v * v).sum::<f64>().sqrt();
    if norm <= 1e-12 || !norm.is_finite() {
        return None;
    }
    Some(sum.into_iter().map(|v| (v / norm) as f32).collect())
}

fn top_entities_for_members(members: &[&GraphNodeInput]) -> Vec<String> {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for m in members {
        for e in &m.entity_refs {
            let trimmed = e.trim();
            if trimmed.chars().count() >= 2 {
                *counts.entry(trimmed.to_string()).or_insert(0) += 2;
            }
        }
        for t in &m.tags {
            let trimmed = t.trim();
            if trimmed.chars().count() >= 2 && !trimmed.contains(':') {
                *counts.entry(trimmed.to_string()).or_insert(0) += 1;
            }
        }
    }
    let mut ranked: Vec<(String, usize)> = counts.into_iter().collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked
        .into_iter()
        .take(GRAPHRAG_MAX_TOP_ENTITIES)
        .map(|(k, _)| k)
        .collect()
}

fn build_report_summary(
    level: u8,
    scope_label: &str,
    members: &[&GraphNodeInput],
    top_entities: &[String],
) -> (String, String) {
    let level_label = if level == 0 { "L0" } else { "L1" };
    let headline_entities = if top_entities.is_empty() {
        scope_label.to_string()
    } else {
        top_entities
            .iter()
            .take(3)
            .cloned()
            .collect::<Vec<_>>()
            .join(", ")
    };
    let title = format!("Community {level_label}: {headline_entities}");

    let mut type_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for m in members {
        let t = m
            .okf_type
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("Reference");
        *type_counts.entry(t).or_insert(0) += 1;
    }
    let mut type_pairs: Vec<(&str, usize)> = type_counts.into_iter().collect();
    type_pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    let types_str = type_pairs
        .iter()
        .take(5)
        .map(|(k, v)| format!("{k}:{v}"))
        .collect::<Vec<_>>()
        .join(", ");

    let mut body = format!(
        "GraphRAG {level_label} community ({scope_label}) with {} members.\nTypes: {types_str}.\n",
        members.len()
    );
    if !top_entities.is_empty() {
        body.push_str(&format!("Key entities: {}.\n", top_entities.join(", ")));
    }
    body.push_str("Highlights:\n");
    for m in members.iter().take(6) {
        let raw_line = m
            .title
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| m.content.lines().find(|l| !l.trim().is_empty()))
            .unwrap_or(&m.node_id);
        let snippet: String = raw_line.trim().chars().take(120).collect();
        let entry = format!("- {snippet}\n");
        if body.chars().count() + entry.chars().count() > GRAPHRAG_MAX_REPORT_CHARS {
            break;
        }
        body.push_str(&entry);
    }

    (
        title.chars().take(96).collect::<String>(),
        body.trim_end().to_string(),
    )
}

/// Build deterministic, strictly tenant-isolated L0 (fine) and L1 (macro) GraphRAG
/// communities and `CommunityReport` records.
pub fn build_communities(nodes: &[GraphNodeInput]) -> CommunityBuildResult {
    // Partition strictly by (tenant_partition, project).
    let mut scopes: BTreeMap<(Option<String>, Option<String>), Vec<&GraphNodeInput>> =
        BTreeMap::new();
    for node in nodes {
        scopes
            .entry((node.tenant_partition.clone(), node.project.clone()))
            .or_default()
            .push(node);
    }

    let mut result = CommunityBuildResult::default();

    for ((tenant, project), mut scope_nodes) in scopes {
        scope_nodes.sort_by(|a, b| a.node_id.cmp(&b.node_id).then_with(|| a.id.cmp(&b.id)));
        let n = scope_nodes.len();
        if n == 0 {
            continue;
        }
        let scope_key = short_hash(&[
            tenant.as_deref().unwrap_or(""),
            project.as_deref().unwrap_or(""),
        ]);
        let scope_label = match (tenant.as_deref(), project.as_deref()) {
            (Some(t), Some(p)) => format!("{t}/{p}"),
            (Some(t), None) => t.to_string(),
            (None, Some(p)) => p.to_string(),
            (None, None) => "default".to_string(),
        };

        let mut node_idx: HashMap<&str, usize> = HashMap::with_capacity(n);
        for (idx, node) in scope_nodes.iter().enumerate() {
            node_idx.insert(node.node_id.as_str(), idx);
        }

        // Build weighted graph over same-scope relations[] + shared entity_refs[].
        let mut graph = WeightedGraph::new(n);
        for (u, node) in scope_nodes.iter().enumerate() {
            for rel in &node.relations {
                let target = strip_endpoint_prefix(&rel.object);
                if let Some(&v) = node_idx.get(target) {
                    graph.add_edge(u, v, GRAPHRAG_RELATION_WEIGHT);
                }
            }
        }

        let mut entity_postings: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (idx, node) in scope_nodes.iter().enumerate() {
            let mut uniq: BTreeSet<String> = BTreeSet::new();
            for e in &node.entity_refs {
                let norm = e.trim().to_lowercase();
                if norm.chars().count() >= 2 {
                    uniq.insert(norm);
                }
            }
            for norm in uniq {
                entity_postings.entry(norm).or_default().push(idx);
            }
        }
        for postings in entity_postings.into_values() {
            if postings.len() < 2 || postings.len() > GRAPHRAG_MAX_ENTITY_DF {
                continue;
            }
            let w = 1.0 / (1.0 + (postings.len() as f64).ln());
            for i in 0..postings.len() {
                for j in (i + 1)..postings.len() {
                    graph.add_edge(postings[i], postings[j], w);
                }
            }
        }

        // L0 fine community detection.
        let l0_part = detect_communities_leiden(&graph, GRAPHRAG_L0_RESOLUTION);
        let num_l0 = l0_part.iter().copied().max().map_or(0, |m| m + 1);
        let mut l0_members: Vec<Vec<usize>> = vec![Vec::new(); num_l0];
        for (idx, &cid) in l0_part.iter().enumerate() {
            l0_members[cid].push(idx);
        }

        // Deterministic L0 IDs derived from sorted member node_ids within this scope.
        let mut l0_ids: Vec<String> = vec![String::new(); num_l0];
        for (cid, members) in l0_members.iter().enumerate() {
            let mut parts = vec![scope_key.as_str(), "L0"];
            for &m in members {
                parts.push(scope_nodes[m].node_id.as_str());
            }
            l0_ids[cid] = format!("cL0-{}", short_hash(&parts));
        }

        // L1 macro communities via contracted L0 graph.
        let contracted = contract_graph(&graph, &l0_part, num_l0);
        let l1_of_l0 = detect_communities_leiden(&contracted, GRAPHRAG_L1_RESOLUTION);
        let num_l1 = l1_of_l0.iter().copied().max().map_or(0, |m| m + 1);
        let mut l1_children: Vec<Vec<usize>> = vec![Vec::new(); num_l1];
        for (l0_c, &l1_c) in l1_of_l0.iter().enumerate() {
            if l0_members[l0_c].len() >= 2 {
                l1_children[l1_c].push(l0_c);
            }
        }

        let mut l1_ids: Vec<Option<String>> = vec![None; num_l1];
        for (l1_c, children) in l1_children.iter().enumerate() {
            // Only emit macro L1 community when it spans >= 2 non-trivial L0 communities
            // or a single multi-member L0 community when the graph is small.
            if children.len() < 2 {
                continue;
            }
            let mut child_ids: Vec<&str> = children.iter().map(|&c| l0_ids[c].as_str()).collect();
            child_ids.sort_unstable();
            let mut parts = vec![scope_key.as_str(), "L1"];
            parts.extend(child_ids.iter().copied());
            let id = format!("cL1-{}", short_hash(&parts));
            l1_ids[l1_c] = Some(id);
        }

        // Emit L0 reports for multi-member communities.
        for (cid, members) in l0_members.iter().enumerate() {
            if members.len() < 2 {
                continue;
            }
            let member_nodes: Vec<&GraphNodeInput> =
                members.iter().map(|&i| scope_nodes[i]).collect();
            let top_entities = top_entities_for_members(&member_nodes);
            let (title, content) =
                build_report_summary(0, &scope_label, &member_nodes, &top_entities);
            let member_node_ids: Vec<String> = member_nodes
                .iter()
                .take(GRAPHRAG_MAX_MEMBER_IDS)
                .map(|m| m.node_id.clone())
                .collect();
            let comm_id = l0_ids[cid].clone();
            let report_node_id = format!("community:{scope_key}:L0:{comm_id}");
            let report_id = deterministic_uuid_v5(
                &COMMUNITY_UUID_NAMESPACE,
                &format!("{scope_key}:L0:{comm_id}"),
            );
            let parent_id = l1_ids[l1_of_l0[cid]].clone();
            result.reports.push(CommunityReport {
                report_id,
                node_id: report_node_id,
                tenant_partition: tenant.clone(),
                project: project.clone(),
                community_id: comm_id,
                community_level: 0,
                parent_community_id: parent_id,
                child_community_ids: Vec::new(),
                entity_kind: COMMUNITY_REPORT_ENTITY_KIND.to_string(),
                okf_type: COMMUNITY_REPORT_OKF_TYPE.to_string(),
                member_count: member_nodes.len(),
                top_entities,
                member_node_ids,
                title,
                content,
                dense_vector: normalize_centroid(&member_nodes),
            });
            result.l0_count += 1;
        }

        // Emit L1 macro reports.
        for (l1_c, children) in l1_children.iter().enumerate() {
            let Some(ref comm_id) = l1_ids[l1_c] else {
                continue;
            };
            let mut member_nodes: Vec<&GraphNodeInput> = Vec::new();
            let mut child_community_ids: Vec<String> = Vec::new();
            for &l0_c in children {
                child_community_ids.push(l0_ids[l0_c].clone());
                for &i in &l0_members[l0_c] {
                    member_nodes.push(scope_nodes[i]);
                }
            }
            child_community_ids.sort();
            member_nodes.sort_by(|a, b| a.node_id.cmp(&b.node_id));
            let top_entities = top_entities_for_members(&member_nodes);
            let (title, content) =
                build_report_summary(1, &scope_label, &member_nodes, &top_entities);
            let member_node_ids: Vec<String> = member_nodes
                .iter()
                .take(GRAPHRAG_MAX_MEMBER_IDS)
                .map(|m| m.node_id.clone())
                .collect();
            let report_node_id = format!("community:{scope_key}:L1:{comm_id}");
            let report_id = deterministic_uuid_v5(
                &COMMUNITY_UUID_NAMESPACE,
                &format!("{scope_key}:L1:{comm_id}"),
            );
            result.reports.push(CommunityReport {
                report_id,
                node_id: report_node_id,
                tenant_partition: tenant.clone(),
                project: project.clone(),
                community_id: comm_id.clone(),
                community_level: 1,
                parent_community_id: None,
                child_community_ids,
                entity_kind: COMMUNITY_REPORT_ENTITY_KIND.to_string(),
                okf_type: COMMUNITY_REPORT_OKF_TYPE.to_string(),
                member_count: member_nodes.len(),
                top_entities,
                member_node_ids,
                title,
                content,
                dense_vector: normalize_centroid(&member_nodes),
            });
            result.l1_count += 1;
        }

        // Emit per-node assignments for all nodes belonging to multi-member communities.
        for (idx, node) in scope_nodes.iter().enumerate() {
            let l0_c = l0_part[idx];
            if l0_members[l0_c].len() < 2 {
                continue;
            }
            let l1_c = l1_of_l0[l0_c];
            result.assignments.push(CommunityAssignment {
                point_id: node.id.clone(),
                node_id: node.node_id.clone(),
                tenant_partition: tenant.clone(),
                project: project.clone(),
                community_id: l0_ids[l0_c].clone(),
                community_level: 0,
                macro_community_id: l1_ids[l1_c].clone(),
            });
        }
    }

    result
}

/// Returns `true` when `hit` represents a `CommunityReport` summary node.
pub fn is_community_report_hit(hit: &SearchHit) -> bool {
    let md = &hit.record.metadata;
    md.get(KEY_ENTITY_KIND)
        .is_some_and(|v| v.trim() == COMMUNITY_REPORT_ENTITY_KIND)
        || md
            .get(KEY_OKF_TYPE)
            .is_some_and(|v| v.trim() == COMMUNITY_REPORT_OKF_TYPE)
        || hit.record.node_id.starts_with("community:")
}

fn hit_community_id(hit: &SearchHit) -> Option<&str> {
    hit.record
        .metadata
        .get(KEY_COMMUNITY_ID)
        .map(String::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn extract_primer_entities(hit: &SearchHit) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(raw) = hit.record.metadata.get(KEY_TOP_ENTITIES) {
        if let Ok(list) = serde_json::from_str::<Vec<String>>(raw) {
            out.extend(list.into_iter().filter(|s| !s.trim().is_empty()));
        } else {
            out.extend(
                raw.split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string),
            );
        }
    }
    if out.is_empty() {
        for tag in &hit.record.tags {
            if !tag.contains(':') && tag.chars().count() >= 2 {
                out.push(tag.clone());
            }
        }
    }
    out
}

fn sort_and_cap_hits(hits: &mut Vec<SearchHit>, limit: usize) {
    hits.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.record.node_id.cmp(&b.record.node_id))
    });
    let mut seen = BTreeSet::new();
    hits.retain(|h| seen.insert(h.record.node_id.clone()));
    hits.truncate(limit);
}

/// Execute GraphRAG retrieval using the selected [`SearchMode`] while preserving
/// strict backend scope/tenant isolation.
pub async fn find_with_mode(
    backend: &dyn MemoryBackend,
    query: MemoryQuery,
    mode: SearchMode,
) -> MemoryResult<Vec<SearchHit>> {
    let requested_limit = query.limit.max(1);
    match mode {
        SearchMode::Hybrid => backend.find(query).await,
        SearchMode::Global => {
            let mut global_q = query.clone();
            global_q.limit = requested_limit.saturating_mul(8).max(64);
            let mut pool = backend.find(global_q).await?;
            pool.retain(is_community_report_hit);
            sort_and_cap_hits(&mut pool, requested_limit);
            Ok(pool)
        }
        SearchMode::Local => {
            let base_hits = backend.find(query.clone()).await?;
            let hops = 2.min(MAX_GRAPH_HOPS);
            let mut expanded = expand_scoped_neighbors(backend, base_hits, hops, &query).await?;

            // Attach up to 1 parent CommunityReport primer matching any hit's community_id.
            let comm_ids: BTreeSet<String> = expanded
                .iter()
                .filter(|h| !is_community_report_hit(h))
                .filter_map(hit_community_id)
                .map(str::to_string)
                .collect();
            if !comm_ids.is_empty() && !expanded.iter().any(is_community_report_hit) {
                let mut primer_q = query.clone();
                primer_q.limit = 32;
                if let Ok(mut primers) = backend.find(primer_q).await {
                    primers.retain(|h| {
                        is_community_report_hit(h)
                            && hit_community_id(h).is_some_and(|cid| comm_ids.contains(cid))
                    });
                    sort_and_cap_hits(&mut primers, 1);
                    if let Some(primer) = primers.into_iter().next() {
                        expanded.push(primer);
                    }
                }
            }
            sort_and_cap_hits(&mut expanded, requested_limit);
            Ok(expanded)
        }
        SearchMode::Drift => {
            // 1. Global primers on top CommunityReports in authorized scope.
            let mut primer_q = query.clone();
            primer_q.limit = requested_limit.saturating_mul(8).max(64);
            let mut primers = backend.find(primer_q).await?;
            primers.retain(is_community_report_hit);
            sort_and_cap_hits(&mut primers, GRAPHRAG_DRIFT_PRIMERS);

            if primers.is_empty() {
                // Graceful fallback to local search if no CommunityReports exist yet.
                let base_hits = backend.find(query.clone()).await?;
                let mut expanded = expand_scoped_neighbors(backend, base_hits, 1, &query).await?;
                sort_and_cap_hits(&mut expanded, requested_limit);
                return Ok(expanded);
            }

            // 2. Extract community IDs & key entities from primers.
            let target_comms: BTreeSet<String> = primers
                .iter()
                .filter_map(hit_community_id)
                .map(str::to_string)
                .collect();
            let mut entity_terms: Vec<String> = Vec::new();
            let mut seen_terms = BTreeSet::new();
            for p in &primers {
                for ent in extract_primer_entities(p) {
                    let norm = ent.to_lowercase();
                    if seen_terms.insert(norm) {
                        entity_terms.push(ent);
                    }
                    if entity_terms.len() >= 6 {
                        break;
                    }
                }
            }

            // 3. Targeted local retrieval enriched with primer entities and prioritized by community.
            let mut local_q = query.clone();
            local_q.limit = requested_limit.saturating_mul(4).max(32);
            if !entity_terms.is_empty() && !local_q.text.trim().is_empty() {
                local_q.text = format!("{} {}", local_q.text, entity_terms.join(" "));
            }
            let mut local_hits = backend.find(local_q).await?;
            local_hits.retain(|h| !is_community_report_hit(h));

            // Boost hits that belong to the primer communities; keep others lower in case community coverage is partial.
            for hit in &mut local_hits {
                if let Some(cid) = hit_community_id(hit)
                    && target_comms.contains(cid)
                {
                    hit.score *= 1.25;
                }
                if let Some(level) = hit
                    .record
                    .metadata
                    .get(KEY_COMMUNITY_LEVEL)
                    .and_then(|v| v.parse::<u8>().ok())
                {
                    let _ = level;
                }
            }
            let mut combined = expand_scoped_neighbors(backend, local_hits, 1, &query).await?;
            combined.extend(primers.into_iter().take(2));
            sort_and_cap_hits(&mut combined, requested_limit);
            Ok(combined)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MemoryRecord, MemoryState, SearchSource, StoreMemory};
    use futures_util::{FutureExt, future::BoxFuture};

    fn node(
        id: &str,
        tenant: &str,
        project: &str,
        entities: &[&str],
        relations: Vec<Relation>,
        vec: Vec<f32>,
    ) -> GraphNodeInput {
        GraphNodeInput {
            id: id.into(),
            node_id: format!("node:{id}"),
            tenant_partition: Some(tenant.into()),
            project: Some(project.into()),
            title: Some(format!("Title {id}")),
            content: format!("Content for {id}"),
            okf_type: Some("Architecture".into()),
            entity_refs: entities.iter().map(|s| s.to_string()).collect(),
            tags: vec![],
            relations,
            dense_vector: Some(vec),
        }
    }

    #[test]
    fn build_communities_is_deterministic_hierarchical_and_tenant_isolated() {
        let nodes = vec![
            // Tenant A, cluster 1 (Qdrant)
            node(
                "a1",
                "alice:personal",
                "homelab",
                &["Qdrant", "Rust"],
                vec![Relation::new("node:a1", "extends", "node:a2", "node:a1")],
                vec![1.0, 0.0],
            ),
            node(
                "a2",
                "alice:personal",
                "homelab",
                &["Qdrant", "Backup"],
                vec![Relation::new("node:a2", "extends", "node:a3", "node:a2")],
                vec![0.9, 0.1],
            ),
            node(
                "a3",
                "alice:personal",
                "homelab",
                &["Qdrant", "Snapshot"],
                vec![],
                vec![0.8, 0.2],
            ),
            // Tenant A, cluster 2 (Airflow), lightly bridged to cluster 1 so L1 merges both
            node(
                "a4",
                "alice:personal",
                "homelab",
                &["Airflow", "DAG"],
                vec![Relation::new(
                    "node:a4",
                    "complements",
                    "node:a5",
                    "node:a4",
                )],
                vec![0.0, 1.0],
            ),
            node(
                "a5",
                "alice:personal",
                "homelab",
                &["Airflow", "Postgres"],
                vec![Relation::new(
                    "node:a5",
                    "complements",
                    "node:a3",
                    "node:a5",
                )],
                vec![0.1, 0.9],
            ),
            // Tenant B with IDENTICAL entity names — MUST remain completely separate!
            node(
                "b1",
                "bob:personal",
                "homelab",
                &["Qdrant", "Rust"],
                vec![Relation::new("node:b1", "extends", "node:b2", "node:b1")],
                vec![1.0, 0.0],
            ),
            node(
                "b2",
                "bob:personal",
                "homelab",
                &["Qdrant", "Backup"],
                vec![],
                vec![0.95, 0.05],
            ),
        ];

        let run1 = build_communities(&nodes);
        let run2 = build_communities(&nodes);
        assert_eq!(
            run1, run2,
            "community detection must be strictly deterministic"
        );
        assert!(run1.l0_count >= 2);
        assert!(
            run1.reports
                .iter()
                .all(|r| r.entity_kind == "community_report")
        );
        assert!(run1.reports.iter().all(|r| r.okf_type == "CommunityReport"));

        // Verify zero cross-tenant leakage in reports.
        for report in &run1.reports {
            match report.tenant_partition.as_deref() {
                Some("alice:personal") => {
                    assert!(
                        report
                            .member_node_ids
                            .iter()
                            .all(|id| id.starts_with("node:a"))
                    );
                }
                Some("bob:personal") => {
                    assert!(
                        report
                            .member_node_ids
                            .iter()
                            .all(|id| id.starts_with("node:b"))
                    );
                }
                other => panic!("unexpected tenant: {other:?}"),
            }
            // UUIDv5 format check (8-4-4-4-12 with version nibble '5').
            let parts: Vec<&str> = report.report_id.split('-').collect();
            assert_eq!(parts.len(), 5);
            assert!(
                parts[2].starts_with('5'),
                "expected UUIDv5, got {}",
                report.report_id
            );
        }

        // Verify normalized centroid vectors.
        for report in &run1.reports {
            let v = report.dense_vector.as_ref().expect("centroid");
            let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-4);
        }
    }

    struct MockBackend {
        records: Vec<MemoryRecord>,
    }

    impl MemoryBackend for MockBackend {
        fn find(&self, query: MemoryQuery) -> BoxFuture<'_, MemoryResult<Vec<SearchHit>>> {
            let records = self.records.clone();
            async move {
                let q = query.text.to_lowercase();
                let mut hits: Vec<SearchHit> = records
                    .into_iter()
                    .filter(|r| query.project.is_none() || r.project == query.project)
                    .filter(|r| r.state == MemoryState::Active)
                    .map(|r| {
                        let hay = format!(
                            "{} {}",
                            r.content.to_lowercase(),
                            r.tags.join(" ").to_lowercase()
                        );
                        let score = if q.trim().is_empty() {
                            0.5
                        } else {
                            let matched =
                                q.split_whitespace().filter(|tok| hay.contains(tok)).count();
                            0.2 + (matched as f32) * 0.3
                        };
                        SearchHit {
                            record: r,
                            score,
                            source: SearchSource::Hybrid,
                            telemetry: Default::default(),
                        }
                    })
                    .collect();
                hits.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
                hits.truncate(query.limit);
                Ok(hits)
            }
            .boxed()
        }

        fn store(&self, _: StoreMemory) -> BoxFuture<'_, MemoryResult<MemoryRecord>> {
            async { Err(MemoryError::Backend("readonly".into())) }.boxed()
        }

        fn get_node(&self, node_id: &str) -> BoxFuture<'_, MemoryResult<Option<MemoryRecord>>> {
            let found = self
                .records
                .iter()
                .find(|r| r.node_id == node_id || r.id.as_str() == node_id)
                .cloned();
            async move { Ok(found) }.boxed()
        }
    }

    fn rec(id: &str, content: &str, entity_kind: &str, comm_id: &str) -> MemoryRecord {
        let mut metadata = BTreeMap::new();
        metadata.insert(KEY_ENTITY_KIND.into(), entity_kind.into());
        metadata.insert(KEY_COMMUNITY_ID.into(), comm_id.into());
        if entity_kind == COMMUNITY_REPORT_ENTITY_KIND {
            metadata.insert(KEY_OKF_TYPE.into(), COMMUNITY_REPORT_OKF_TYPE.into());
            metadata.insert(KEY_TOP_ENTITIES.into(), r#"["Qdrant","Backup"]"#.into());
        }
        MemoryRecord {
            id: crate::MemoryId::new(id),
            node_id: id.into(),
            content: content.into(),
            created_at: chrono::Utc::now(),
            last_access: None,
            access_count: 0,
            useful_count: 0,
            tags: vec!["qdrant".into()],
            source: None,
            author_id: None,
            scope: None,
            agent_id: None,
            session_id: None,
            task_id: None,
            user_id: None,
            project: Some("homelab".into()),
            tier: crate::MemoryTier::L1Atom,
            metadata,
            confidence: None,
            record_kind: None,
            evidence_ref: None,
            supersedes_id: None,
            relations: vec![],
            state: MemoryState::Active,
        }
    }

    #[tokio::test]
    async fn find_with_mode_supports_hybrid_local_global_and_drift() {
        let backend = MockBackend {
            records: vec![
                rec(
                    "node:m1",
                    "Qdrant backup schedule on Mac Studio",
                    "memory",
                    "cL0-1",
                ),
                rec(
                    "node:m2",
                    "Snapshot verification passes daily",
                    "memory",
                    "cL0-1",
                ),
                rec(
                    "community:s:L0:cL0-1",
                    "Community L0 summary for Qdrant Backup",
                    "community_report",
                    "cL0-1",
                ),
            ],
        };
        let q = MemoryQuery::new("Qdrant backup")
            .with_project("homelab")
            .with_limit(5);

        let global = find_with_mode(&backend, q.clone(), SearchMode::Global)
            .await
            .unwrap();
        assert_eq!(global.len(), 1);
        assert!(is_community_report_hit(&global[0]));

        let local = find_with_mode(&backend, q.clone(), SearchMode::Local)
            .await
            .unwrap();
        assert!(local.iter().any(|h| h.record.node_id == "node:m1"));
        assert!(local.iter().any(is_community_report_hit));

        let drift = find_with_mode(&backend, q, SearchMode::Drift)
            .await
            .unwrap();
        assert!(drift.iter().any(|h| h.record.node_id == "node:m1"));
        assert!(drift.iter().any(is_community_report_hit));
    }

    #[test]
    fn sparse_encode_lexical_is_deterministic() {
        let a = sparse_encode_lexical("Qdrant backup, Qdrant!");
        let b = sparse_encode_lexical("qdrant backup qdrant");
        assert_eq!(a, b);
        assert_eq!(a.len(), 2);
    }
}
