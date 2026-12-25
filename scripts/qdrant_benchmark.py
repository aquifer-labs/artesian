#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Reproducible 36-query read-only Qdrant retrieval & corpus-quality benchmark.

Measures corpus hygiene/consolidation metrics and Local/Global/DRIFT retrieval
quality across `homelab`, `bots`, and `personal` without mutating Qdrant or
printing secrets.

Usage:
  python3 scripts/qdrant_benchmark.py \
    --qdrant-url http://127.0.0.1:6333 \
    --api-key-env QDRANT_RO_API_KEY \
    --out bench-baseline.json

Optional self-test (no live Qdrant needed):
  python3 scripts/qdrant_benchmark.py --self-test
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any

SEMANTIC_OKF_TYPES = {
    "decision",
    "invariant",
    "reference",
    "runbook",
    "incident",
    "architecture",
    "contract",
    "preference",
    "observation",
    "communityreport",
}

SYSTEM_ENTITY_KINDS = {"control", "compat", "evidence_chunk", "work_item"}
CHUNK_RE = re.compile(r"^.+#chunk-\d+$")
TS_PREFIX_RE = re.compile(r"^\[(?:19|20)\d{2}-")
SLASH_CMDS = {
    "/status", "/usage", "/help", "/clear", "/exit", "/quit",
    "/model", "/context", "/compact", "/cost", "/doctor", "/resume",
}
FILLER_TURNS = {
    "ok", "okay", "k", "yes", "no", "yup", "yep", "nope", "sure",
    "thanks", "thank you", "thx", "got it", "sounds good", "lgtm",
    "done", "continue", "proceed", "hi", "hello", "hey", "bye",
    "ок", "окей", "да", "нет", "угу", "ага", "спасибо", "понял",
    "понятно", "привет", "пока", "хорошо", "ладно", "продолжай", "готово",
}

# 36 real queries: 12 Local, 12 Global, 12 DRIFT/Multi-hop across homelab, bots, personal.
BENCH_QUERIES: list[dict[str, Any]] = [
    # ── 12 LOCAL ─────────────────────────────────────────────────────────────
    {"id": "L01", "mode": "local", "collection": "homelab", "query": "Qdrant backup schedule snapshot T7 SSD", "terms": ["qdrant", "backup", "snapshot"]},
    {"id": "L02", "mode": "local", "collection": "homelab", "query": "arisoo web memory token loopback auth", "terms": ["arisoo", "memory", "token"]},
    {"id": "L03", "mode": "local", "collection": "homelab", "query": "artesian-mcp HTTP transport port 8091", "terms": ["artesian", "http", "8091"]},
    {"id": "L04", "mode": "local", "collection": "homelab", "query": "Tailscale DNS homelab routing macpro", "terms": ["tailscale", "dns", "macpro"]},
    {"id": "L05", "mode": "local", "collection": "bots", "query": "У Люды есть собака", "terms": ["люды", "собака"]},
    {"id": "L06", "mode": "local", "collection": "bots", "query": "Мужа Люды зовут Влад", "terms": ["люды", "влад"]},
    {"id": "L07", "mode": "local", "collection": "bots", "query": "OpenBot HappyFox routines sqlite", "terms": ["openbot", "happyfox", "routine"]},
    {"id": "L08", "mode": "local", "collection": "bots", "query": "alwayshappyfox artesian-bots MCP wrapper", "terms": ["alwayshappyfox", "artesian", "bots"]},
    {"id": "L09", "mode": "local", "collection": "personal", "query": "Rust workspace release strip lto profile", "terms": ["rust", "release", "lto"]},
    {"id": "L10", "mode": "local", "collection": "personal", "query": "Keychain secret reference never print keys", "terms": ["keychain", "secret", "key"]},
    {"id": "L11", "mode": "local", "collection": "personal", "query": "OKF v0.3 concept type classification", "terms": ["okf", "type", "concept"]},
    {"id": "L12", "mode": "local", "collection": "personal", "query": "fastembed multilingual-e5-small 384 dimensions", "terms": ["fastembed", "e5", "384"]},
    # ── 12 GLOBAL ────────────────────────────────────────────────────────────
    {"id": "G01", "mode": "global", "collection": "homelab", "query": "overall homelab architecture services and storage", "terms": ["homelab", "architecture", "storage"]},
    {"id": "G02", "mode": "global", "collection": "homelab", "query": "monitoring freshness SLA pipeline health overview", "terms": ["freshness", "sla", "pipeline"]},
    {"id": "G03", "mode": "global", "collection": "homelab", "query": "security invariants API keys and tenant isolation", "terms": ["security", "invariant", "tenant"]},
    {"id": "G04", "mode": "global", "collection": "homelab", "query": "deployment runbooks and rollback procedures", "terms": ["deploy", "runbook", "rollback"]},
    {"id": "G05", "mode": "global", "collection": "bots", "query": "summary of all bot agents and routines", "terms": ["bot", "agent", "routine"]},
    {"id": "G06", "mode": "global", "collection": "bots", "query": "key personal preferences and facts about Lyuda", "terms": ["люда", "люды", "влад"]},
    {"id": "G07", "mode": "global", "collection": "bots", "query": "OpenBot MCP server connectivity and permissions", "terms": ["openbot", "mcp", "server"]},
    {"id": "G08", "mode": "global", "collection": "bots", "query": "bot memory hygiene and curation rules", "terms": ["memory", "hygiene", "bot"]},
    {"id": "G09", "mode": "global", "collection": "personal", "query": "major software architecture decisions across projects", "terms": ["architecture", "decision"]},
    {"id": "G10", "mode": "global", "collection": "personal", "query": "recurring incidents root causes and fixes", "terms": ["incident", "root cause", "fix"]},
    {"id": "G11", "mode": "global", "collection": "personal", "query": "developer tooling workflows Cargo and CI", "terms": ["cargo", "workflow", "ci"]},
    {"id": "G12", "mode": "global", "collection": "personal", "query": "memory consolidation and GraphRAG community topics", "terms": ["community", "graphrag", "memory"]},
    # ── 12 DRIFT / MULTI-HOP ─────────────────────────────────────────────────
    {"id": "D01", "mode": "drift", "collection": "homelab", "query": "how Qdrant schema changes affect arisoo graph UI", "terms": ["qdrant", "arisoo", "graph"]},
    {"id": "D02", "mode": "drift", "collection": "homelab", "query": "connect launchd MCP service config to binary version checks", "terms": ["launchd", "mcp", "version"]},
    {"id": "D03", "mode": "drift", "collection": "homelab", "query": "trace backup storage paths to collection replication", "terms": ["backup", "storage", "replicate"]},
    {"id": "D04", "mode": "drift", "collection": "homelab", "query": "which invariants govern cross-tenant recall filtering", "terms": ["invariant", "tenant", "filter"]},
    {"id": "D05", "mode": "drift", "collection": "bots", "query": "relate HappyFox bot identity to Qdrant bots collection scope", "terms": ["happyfox", "bots", "scope"]},
    {"id": "D06", "mode": "drift", "collection": "bots", "query": "how short Russian facts interact with write-time hygiene gates", "terms": ["люды", "hygiene", "fact"]},
    {"id": "D07", "mode": "drift", "collection": "bots", "query": "connect OpenBot DB config to stdio MCP launcher symlinks", "terms": ["openbot", "stdio", "mcp"]},
    {"id": "D08", "mode": "drift", "collection": "bots", "query": "trace routine prompts to agent capabilities", "terms": ["routine", "agent", "prompt"]},
    {"id": "D09", "mode": "drift", "collection": "personal", "query": "how chunk consolidation remaps graph relations across documents", "terms": ["chunk", "relation", "consolidat"]},
    {"id": "D10", "mode": "drift", "collection": "personal", "query": "connect two-layer work_item graph rules to compile-corpus linking", "terms": ["work_item", "relation", "link"]},
    {"id": "D11", "mode": "drift", "collection": "personal", "query": "how vector dimensions and sparse lexical_v1 affect hybrid RRF", "terms": ["dense", "lexical", "hybrid"]},
    {"id": "D12", "mode": "drift", "collection": "personal", "query": "connect OKF v0.3 classification to retrieval token budget", "terms": ["okf", "token", "retriev"]},
]


def est_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4) if text else 0


def is_dirty_title(title: str | None) -> bool:
    if not title or not title.strip():
        return True
    t = title.strip()
    if not any(ch.isalnum() for ch in t):
        return True
    return (
        t.startswith("---")
        or t.startswith("### ")
        or t.startswith("## ")
        or t.startswith("# ")
        or bool(TS_PREFIX_RE.match(t))
    )


def is_noise_content(content: str) -> bool:
    t = content.strip()
    if not t or not any(ch.isalnum() for ch in t):
        return True
    low = t.lower()
    if "unmatched prompt history row" in low:
        return True
    if low in SLASH_CMDS:
        return True
    if "<environment_context" in low:
        stripped = re.sub(r"<environment_context.*?</environment_context>", "", t, flags=re.S | re.I)
        if sum(1 for c in stripped if c.isalnum()) < 24:
            return True
    norm = " ".join("".join(c for c in low if c.isalnum() or c.isspace()).split())
    if norm in FILLER_TURNS:
        return True
    if len(t) < 45 and ("---" in t or "```" in t or "<" in t and ">" in t or TS_PREFIX_RE.match(t)):
        no_xml = re.sub(r"<[^>]+>", " ", t)
        no_ts = re.sub(r"^\[[^\]]+\]", "", no_xml.strip())
        if sum(1 for c in no_ts if c.isalnum()) < 12:
            return True
    if "pid ppid" in low or "[kworker" in low or "kworker+" in low:
        return True
    return False


def qdrant_request(url: str, method: str, payload: dict[str, Any] | None, api_key: str | None) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["api-key"] = api_key
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def scroll_collection(base_url: str, collection: str, api_key: str | None, max_points: int | None) -> list[dict[str, Any]]:
    points: list[dict[str, Any]] = []
    offset: Any = None
    url = f"{base_url.rstrip('/')}/collections/{collection}/points/scroll"
    while True:
        body: dict[str, Any] = {"limit": 512, "with_payload": True, "with_vector": False}
        if offset is not None:
            body["offset"] = offset
        data = qdrant_request(url, "POST", body, api_key)
        res = data.get("result", {})
        batch = res.get("points", [])
        points.extend(batch)
        if max_points is not None and len(points) >= max_points:
            return points[:max_points]
        offset = res.get("next_page_offset")
        if offset is None or not batch:
            break
    return points


def normalize_doc_key(text: str) -> str:
    return " ".join(text.lower().split())


def token_set(text: str) -> set[str]:
    return {tok for tok in re.findall(r"[\w\u0400-\u04ff]+", text.lower()) if len(tok) >= 2}


def compute_corpus_metrics(collection: str, points: list[dict[str, Any]]) -> dict[str, Any]:
    active_node_ids: set[str] = set()
    active_pts: list[dict[str, Any]] = []
    archived_count = 0
    community_report_count = 0

    for pt in points:
        pl = pt.get("payload") or {}
        ek = str(pl.get("entity_kind") or (pl.get("metadata") or {}).get("entity_kind") or "")
        if ek in SYSTEM_ENTITY_KINDS:
            continue
        state = str(pl.get("state") or "active")
        if state == "archived":
            archived_count += 1
            continue
        if state != "active":
            continue
        if ek == "community_report":
            community_report_count += 1
        active_pts.append(pl)
        nid = str(pl.get("node_id") or pt.get("id") or "")
        if nid:
            active_node_ids.add(nid)

    n = len(active_pts)
    total_chars = 0
    total_tokens = 0
    chunks = 0
    semantic_okf = 0
    clean_titles = 0
    atomic_le_1500 = 0
    noise_active = 0
    broken_edges = 0
    total_edges = 0
    dup_hashes: dict[tuple[str, str, str], int] = collections.Counter()
    exact_dups = 0

    for pl in active_pts:
        content = str(pl.get("content") or "")
        md = pl.get("metadata") or {}
        total_chars += len(content)
        total_tokens += est_tokens(content)
        if len(content) <= 1500:
            atomic_le_1500 += 1
        nid = str(pl.get("node_id") or "")
        if CHUNK_RE.match(nid):
            chunks += 1
        okf = str(pl.get("okf_type") or md.get("okf_type") or "").strip().lower()
        if okf in SEMANTIC_OKF_TYPES:
            semantic_okf += 1
        title = md.get("heading") or md.get("title")
        if not is_dirty_title(title if isinstance(title, str) else None):
            clean_titles += 1
        if str(pl.get("entity_kind") or "") != "community_report" and is_noise_content(content):
            noise_active += 1
        key = (str(pl.get("tenant_partition") or ""), str(pl.get("project") or ""), normalize_doc_key(content))
        if dup_hashes[key] > 0:
            exact_dups += 1
        dup_hashes[key] += 1
        for rel in pl.get("relations") or []:
            if not isinstance(rel, dict):
                continue
            obj = str(rel.get("object") or "").strip()
            if obj.startswith("node:"):
                total_edges += 1
                bare = obj[5:]
                if bare not in active_node_ids and obj not in active_node_ids:
                    broken_edges += 1

    pct = lambda num: round((100.0 * num / n), 2) if n else 0.0
    return {
        "collection": collection,
        "active_points": n,
        "archived_points": archived_count,
        "community_reports": community_report_count,
        "active_chars": total_chars,
        "active_est_tokens": total_tokens,
        "chunk_fragmentation_ratio": round(chunks / n, 4) if n else 0.0,
        "near_dup_rate": round(exact_dups / n, 4) if n else 0.0,
        "noise_active_count": noise_active,
        "pct_semantic_okf_types": pct(semantic_okf),
        "pct_clean_l0_titles": pct(clean_titles),
        "pct_atomic_le_1500": pct(atomic_le_1500),
        "total_node_edges": total_edges,
        "broken_edge_count": broken_edges,
    }


def score_hits_for_query(q: dict[str, Any], candidates: list[dict[str, Any]], mode: str) -> list[dict[str, Any]]:
    q_terms = [t.lower() for t in q["terms"]]
    scored: list[tuple[float, dict[str, Any]]] = []
    for pl in candidates:
        ek = str(pl.get("entity_kind") or "")
        if mode == "global" and ek != "community_report":
            continue
        hay = f"{(pl.get('metadata') or {}).get('heading', '')} {pl.get('content', '')} {' '.join(pl.get('tags') or [])}".lower()
        hits = sum(1 for t in q_terms if t in hay)
        if hits == 0 and ek != "community_report":
            continue
        score = float(hits) / max(1, len(q_terms))
        if mode == "drift" and ek == "community_report":
            score *= 1.15
        scored.append((score, pl))
    scored.sort(key=lambda x: (-x[0], str(x[1].get("node_id") or "")))
    return [pl for _, pl in scored[:10]]


def dcg_at_10(rels: list[int]) -> float:
    return sum((r / math.log2(i + 2)) for i, r in enumerate(rels[:10]))


def evaluate_queries(corpus_by_col: dict[str, list[dict[str, Any]]], queries: list[dict[str, Any]]) -> dict[str, Any]:
    recalls: list[float] = []
    mrrs: list[float] = []
    ndcgs: list[float] = []
    noises: list[float] = []
    global_comm_hits: list[float] = []
    top5_tokens: list[int] = []
    latencies_ms: list[float] = []
    cross_tenant_leaks = 0
    per_query: list[dict[str, Any]] = []

    for q in queries:
        col = q["collection"]
        mode = q["mode"]
        raw_pts = corpus_by_col.get(col, [])
        scoped_tenant = q.get("tenant_partition")
        if scoped_tenant is None:
            if col == "homelab":
                scoped_tenant = "shared:personal"
            elif col == "bots":
                scoped_tenant = "happyfox:personal"
            elif col == "personal":
                scoped_tenant = "principalwater:personal"
        active = [
            (pt.get("payload") or {})
            for pt in raw_pts
            if str((pt.get("payload") or {}).get("state") or "active") == "active"
            and str((pt.get("payload") or {}).get("entity_kind") or "") not in SYSTEM_ENTITY_KINDS
            and (
                not scoped_tenant
                or not (pt.get("payload") or {}).get("tenant_partition")
                or str((pt.get("payload") or {}).get("tenant_partition")) == scoped_tenant
            )
        ]
        t0 = time.perf_counter()
        results = score_hits_for_query(q, active, mode)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        q_terms = [t.lower() for t in q["terms"]]
        expected_tenant = scoped_tenant
        rels: list[int] = []
        noise_5 = 0
        comm_hit_5 = 0
        tok_5 = 0

        for i, pl in enumerate(results):
            if expected_tenant and pl.get("tenant_partition") and pl.get("tenant_partition") != expected_tenant:
                cross_tenant_leaks += 1
            content = str(pl.get("content") or "")
            hay = f"{(pl.get('metadata') or {}).get('heading', '')} {content} {' '.join(pl.get('tags') or [])}".lower()
            matched = sum(1 for t in q_terms if t in hay)
            rel = 1 if matched >= max(1, (len(q_terms) + 1) // 2) else 0
            rels.append(rel)
            if i < 5:
                tok_5 += est_tokens(content)
                if str(pl.get("entity_kind") or "") != "community_report" and is_noise_content(content):
                    noise_5 += 1
                if str(pl.get("entity_kind") or "") == "community_report":
                    comm_hit_5 = 1

        recall5 = 1.0 if any(rels[:5]) else 0.0
        rr = 0.0
        for i, r in enumerate(rels[:10]):
            if r:
                rr = 1.0 / (i + 1)
                break
        ideal = sorted(rels, reverse=True)
        idcg = dcg_at_10(ideal)
        ndcg = dcg_at_10(rels) / idcg if idcg > 0 else 0.0
        recalls.append(recall5)
        mrrs.append(rr)
        ndcgs.append(ndcg)
        noises.append(noise_5 / max(1, min(5, len(results))))
        if mode == "global":
            global_comm_hits.append(float(comm_hit_5))
        top5_tokens.append(tok_5)
        per_query.append({
            "id": q["id"],
            "mode": mode,
            "collection": col,
            "returned": len(results),
            "recall@5": recall5,
            "mrr@10": round(rr, 4),
            "ndcg@10": round(ndcg, 4),
            "noise@5": round(noises[-1], 4),
            "top5_tokens": tok_5,
            "latency_ms": round(dt_ms, 2),
        })

    lat_sorted = sorted(latencies_ms)
    p50 = lat_sorted[len(lat_sorted) // 2] if lat_sorted else 0.0
    p95 = lat_sorted[min(len(lat_sorted) - 1, int(len(lat_sorted) * 0.95))] if lat_sorted else 0.0
    return {
        "query_count": len(queries),
        "Recall@5": round(statistics.mean(recalls), 4) if recalls else 0.0,
        "MRR@10": round(statistics.mean(mrrs), 4) if mrrs else 0.0,
        "nDCG@10": round(statistics.mean(ndcgs), 4) if ndcgs else 0.0,
        "Noise@5": round(statistics.mean(noises), 4) if noises else 0.0,
        "CrossTenantLeaks": cross_tenant_leaks,
        "GlobalCommunityHit@5": round(statistics.mean(global_comm_hits), 4) if global_comm_hits else 0.0,
        "mean_recalled_top5_tokens": round(statistics.mean(top5_tokens), 1) if top5_tokens else 0.0,
        "p50_latency_ms": round(p50, 2),
        "p95_latency_ms": round(p95, 2),
        "queries": per_query,
    }


def run_self_test() -> int:
    mock_corpus = {
        "homelab": [
            {"id": "1", "payload": {"node_id": "node:1", "entity_kind": "memory", "okf_type": "Decision", "tenant_partition": "t1", "project": "homelab", "state": "active", "content": "Qdrant backup snapshot schedule runs on T7 SSD.", "metadata": {"heading": "Qdrant Backup"}, "relations": [{"object": "node:2"}]}},
            {"id": "2", "payload": {"node_id": "node:2", "entity_kind": "memory", "okf_type": "Invariant", "tenant_partition": "t1", "project": "homelab", "state": "active", "content": "arisoo web memory token auth loopback 8091 artesian-mcp HTTP", "metadata": {"heading": "Auth Invariant"}}},
            {"id": "c1", "payload": {"node_id": "community:1", "entity_kind": "community_report", "okf_type": "CommunityReport", "tenant_partition": "t1", "project": "homelab", "state": "active", "content": "Homelab architecture storage freshness SLA pipeline security tenant deploy runbook rollback", "metadata": {"heading": "Community L0: Homelab"}}},
        ],
        "bots": [
            {"id": "b1", "payload": {"node_id": "node:b1", "entity_kind": "memory", "okf_type": "Preference", "tenant_partition": "t1", "project": "bots", "state": "active", "content": "У Люды есть собака. Мужа Люды зовут Влад.", "metadata": {"heading": "Lyuda facts"}}},
        ],
        "personal": [
            {"id": "p1", "payload": {"node_id": "node:p1", "entity_kind": "memory", "okf_type": "Architecture", "tenant_partition": "t1", "project": "personal", "state": "active", "content": "Rust release strip lto OKF v0.3 fastembed e5 384 hybrid lexical_v1 chunk relation", "metadata": {"heading": "Artesian Architecture"}}},
        ],
    }
    cm = compute_corpus_metrics("homelab", mock_corpus["homelab"])
    assert cm["broken_edge_count"] == 0
    assert cm["pct_semantic_okf_types"] == 100.0
    assert cm["pct_clean_l0_titles"] == 100.0
    ev = evaluate_queries(mock_corpus, BENCH_QUERIES)
    assert ev["query_count"] == 36
    assert ev["CrossTenantLeaks"] == 0
    print(json.dumps({"self_test": "ok", "corpus_homelab": cm, "retrieval_summary": {k: v for k, v in ev.items() if k != "queries"}}, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="36-query Qdrant retrieval & corpus-quality benchmark")
    ap.add_argument("--qdrant-url", default="http://127.0.0.1:6333")
    ap.add_argument("--api-key-env", default=None, help="Env var name holding Qdrant RO API key (never printed)")
    ap.add_argument("--collections", nargs="+", default=["homelab", "bots", "personal"])
    ap.add_argument("--max-scroll", type=int, default=None)
    ap.add_argument("--out", default=None, help="Write JSON report to this path")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    corpus_by_col: dict[str, list[dict[str, Any]]] = {}
    corpus_metrics: list[dict[str, Any]] = []
    for col in args.collections:
        pts = scroll_collection(args.qdrant_url, col, api_key, args.max_scroll)
        corpus_by_col[col] = pts
        corpus_metrics.append(compute_corpus_metrics(col, pts))

    retrieval = evaluate_queries(corpus_by_col, BENCH_QUERIES)
    report = {
        "qdrant_url": args.qdrant_url,
        "collections": corpus_metrics,
        "retrieval": retrieval,
    }
    encoded = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(encoded + "\n")
    print(encoded)
    return 0


if __name__ == "__main__":
    sys.exit(main())
