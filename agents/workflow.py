"""
FraudGraph-Risk-Agent Studio - Agent 4: Heterogeneous Graph Forensics, Parallel + Critic & Policy/HITL

Upgrades:
- Parameterized `gray_threshold` & `block_threshold` coupled dynamically to Tab 3's model & T2 slider
- Schema-agnostic `entity_config` & string/int TransactionID support + dynamic Harness prefix validation
- Interactive Plotly 2–3 hop Knowledge Graph renderer (`build_plotly_subgraph`)
- 100% backward-compatible with v2.0 `eval/run_eval.py`
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, TypedDict

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from agents.harness import validate_evidence_citations
from agents.mcp_client import Neo4jMCPCypherClient
from knowledge_base.build_kb import get_deepseek_api_key
from knowledge_base.wiki_store import init_wiki_store, retrieve_wiki


PASS_THRESHOLD = 0.35
BLOCK_THRESHOLD = 0.75

DEFAULT_ENTITY_CONFIG = [
    ("card", "card1"),
    ("device", "DeviceInfo"),
    ("email", "P_emaildomain"),
    ("addr", "addr1"),
]


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        if pd.isna(val):
            return default
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None:
        return default
    try:
        if pd.isna(val):
            return default
        f = float(val)
        return int(f) if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _mask_entity_id(node_id: str) -> str:
    prefix, raw = node_id.split(":", 1) if ":" in node_id else ("entity", node_id)
    safe_prefix = re.sub(r"[^A-Za-z0-9_]", "", prefix).strip("_").upper() or "ENTITY"
    digest = hashlib.sha256(node_id.encode("utf-8")).hexdigest()[:6].upper()
    if safe_prefix == "EMAIL":
        dom = raw.split("@")[-1] if "@" in raw else raw
        clean_dom = re.sub(r"[^A-Za-z0-9]", "", dom)[:8] or "MAIL"
        return f"EMAIL_{clean_dom}_{digest[:4]}"
    return f"{safe_prefix}_{digest}"


def route_decision(score: float, gray_threshold: float = PASS_THRESHOLD, block_threshold: float = BLOCK_THRESHOLD) -> str:
    if score < gray_threshold:
        return "PASS"
    if score < block_threshold:
        return "GRAY"
    return "BLOCK"


def map_five_tier_risk(score: float, gray_threshold: float = PASS_THRESHOLD, block_threshold: float = BLOCK_THRESHOLD) -> str:
    if score < gray_threshold * 0.5:
        return "MINIMAL"
    if score < gray_threshold:
        return "LOW"
    if score < block_threshold:
        return "MEDIUM"
    high_cut = block_threshold + (1.0 - block_threshold) * 0.5
    if score < high_cut:
        return "HIGH"
    return "CRITICAL"


def _sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _extract_token_usage(ai_msg: Any) -> tuple[int | None, int | None]:
    usage = getattr(ai_msg, "usage_metadata", None)
    if isinstance(usage, dict):
        pt = usage.get("input_tokens")
        ct = usage.get("output_tokens")
        if pt is not None or ct is not None:
            return (int(pt) if pt is not None else None, int(ct) if ct is not None else None)
    meta = getattr(ai_msg, "response_metadata", {}) or {}
    tu = meta.get("token_usage") or meta.get("usage") or {}
    if isinstance(tu, dict):
        pt = tu.get("prompt_tokens")
        ct = tu.get("completion_tokens")
        if pt is not None or ct is not None:
            return (int(pt) if pt is not None else None, int(ct) if ct is not None else None)
    return None, None


def _parse_llm_json(raw_text: str) -> dict[str, Any]:
    text = (raw_text or "").strip()
    if "```" in text:
        for p in text.split("```"):
            cleaned = p.strip()
            if cleaned.startswith("json"):
                cleaned = cleaned[4:].strip()
            if cleaned.startswith("{") and cleaned.endswith("}"):
                text = cleaned
                break
    try:
        return json.loads(text)
    except Exception:
        return {}


def build_plotly_subgraph(graph_context: dict[str, Any]) -> go.Figure:
    """Render an interactive dark-theme Plotly heterogeneous knowledge graph (2–3 hops)."""
    nodes = graph_context.get("nodes", [])
    edges = graph_context.get("edges", [])
    fig = go.Figure()
    if not nodes:
        fig.update_layout(title="No graph nodes traced", template="plotly_dark", height=380)
        return fig

    g = nx.Graph()
    for n in nodes:
        g.add_node(n["id"], **n)
    for e in edges:
        if e["source"] in g and e["target"] in g:
            g.add_edge(e["source"], e["target"], weight=e.get("weight", 1), relation=e.get("relation", ""))

    # Deterministic concentric radial layout (hop-0 TX at center, hop-1 inner ring, hop-2+ outer ring)
    # Prevents label collisions and right-edge clipping common with spring layouts on star hubs
    hop0 = [n["id"] for n in nodes if str(n.get("node_type", "")).lower() == "transaction" or int(n.get("hop", 0)) == 0]
    hop1 = [n["id"] for n in nodes if n["id"] not in hop0 and int(n.get("hop", 1)) == 1]
    hop2 = [n["id"] for n in nodes if n["id"] not in hop0 and n["id"] not in hop1]

    pos: dict[str, tuple[float, float]] = {}
    for idx, nid in enumerate(hop0):
        pos[nid] = (0.0, 0.0) if len(hop0) == 1 else (0.35 * math.cos(2 * math.pi * idx / len(hop0)), 0.35 * math.sin(2 * math.pi * idx / len(hop0)))
    for idx, nid in enumerate(hop1):
        ang = math.pi / 2.0 + 2.0 * math.pi * idx / max(len(hop1), 1)
        pos[nid] = (1.15 * math.cos(ang), 1.15 * math.sin(ang))
    for idx, nid in enumerate(hop2):
        ang = math.pi / 6.0 + 2.0 * math.pi * idx / max(len(hop2), 1)
        pos[nid] = (2.35 * math.cos(ang), 2.35 * math.sin(ang))

    # Edges trace
    ex, ey = [], []
    for u, v in g.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        ex.extend([x0, x1, None])
        ey.extend([y0, y1, None])

    fig.add_trace(
        go.Scatter(
            x=ex,
            y=ey,
            mode="lines",
            line=dict(color="rgba(100,116,139,0.55)", width=1.4),
            hoverinfo="none",
            name="关联边",
        )
    )

    color_map = {
        "transaction": "#ef4444",
        "card": "#38bdf8",
        "card1": "#38bdf8",
        "device": "#a855f7",
        "deviceinfo": "#a855f7",
        "email": "#14b8a6",
        "p_emaildomain": "#14b8a6",
        "addr": "#22c55e",
        "addr1": "#22c55e",
    }

    grouped: dict[str, list[dict[str, Any]]] = {}
    for n in nodes:
        nt = str(n.get("node_type", "entity")).lower()
        grouped.setdefault(nt, []).append(n)

    def _short_lbl(nid: str) -> str:
        if len(nid) <= 14:
            return nid
        parts = nid.split("_")
        return f"{parts[0][:6]}_{parts[-1][:6]}" if len(parts) >= 2 else nid[:13]

    for nt, nlist in grouped.items():
        nx_vals = [pos[n["id"]][0] for n in nlist]
        ny_vals = [pos[n["id"]][1] for n in nlist]
        texts = [_short_lbl(n["id"]) for n in nlist]
        hovers = [
            (
                f"<b>{n['id']}</b> ({nt})<br>"
                f"Hop: {n.get('hop', 0)}<br>"
                f"Community: {n.get('community_id', '-')} (size={n.get('community_size', '-')})<br>"
                f"Node Fraud Rate: {n.get('node_train_fraud_rate', n.get('risk_score', '-'))}<br>"
                f"PageRank: {n.get('pagerank', '-')}"
            )
            for n in nlist
        ]
        fig.add_trace(
            go.Scatter(
                x=nx_vals,
                y=ny_vals,
                mode="markers+text",
                name=nt.upper(),
                text=texts,
                textposition="top center" if nt == "transaction" else "bottom center",
                textfont=dict(size=10, color="#e2e8f0"),
                hovertext=hovers,
                hoverinfo="text",
                marker=dict(
                    size=24 if nt == "transaction" else 17,
                    color=color_map.get(nt, "#f59e0b"),
                    line=dict(color="#f8fafc", width=1.6),
                ),
            )
        )

    fig.update_layout(
        title=f"异构知识图谱溯源 · {graph_context.get('tx_node_id', '')} ({len(nodes)} 节点 / {len(edges)} 边)",
        template="plotly_dark",
        paper_bgcolor="#0f172a",
        plot_bgcolor="#090d16",
        height=430,
        margin=dict(l=24, r=24, t=54, b=24),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-3.1, 3.1]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-3.0, 3.0], scaleanchor="x", scaleratio=1),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    )
    return fig


class InvestigationState(TypedDict, total=False):
    transaction: dict[str, Any]
    risk_score: float
    initial_route: str
    risk_tier_5: str
    triage_plan: dict[str, Any]
    graph_context: dict[str, Any]
    behavior_profile: dict[str, Any]
    counterfactuals: dict[str, Any]
    sop_matches: list[dict[str, Any]]
    critic_report: dict[str, Any]
    policy_report: dict[str, Any]
    harness_report: dict[str, Any]
    trace_spans: list[dict[str, Any]]
    workflow_start_perf: float
    budget_steps: int
    total_prompt_tokens: int
    total_completion_tokens: int
    llm_errors: list[str]


class FraudInvestigationWorkflow:
    """Parallel Fan-Out + Critic (Evaluator-Optimizer) + Policy/HITL Workflow."""

    def __init__(
        self,
        project_dir: Path,
        nx_graph: nx.Graph,
        entity_lookup: dict[str, dict[str, Any]],
        binning_artifact: Any = None,
        use_llm: bool = True,
        gray_threshold: float = PASS_THRESHOLD,
        block_threshold: float = BLOCK_THRESHOLD,
        entity_config: list[tuple[str, str]] | None = None,
        api_key: str | None = None,
    ) -> None:
        self.project_dir = project_dir
        self.nx_graph = nx_graph
        self.entity_lookup = entity_lookup
        self.binning_artifact = binning_artifact
        self.gray_threshold = float(gray_threshold)
        self.block_threshold = float(max(block_threshold, gray_threshold + 1e-4))
        self.entity_config = entity_config or list(DEFAULT_ENTITY_CONFIG)
        self.extra_prefixes = [p.upper() for p, _ in self.entity_config]
        self.mcp_client = Neo4jMCPCypherClient()
        self.use_llm = use_llm
        self.llm: Any = None

        init_wiki_store(project_dir)

        if use_llm:
            resolved_key = (api_key or "").strip() or get_deepseek_api_key()
            if not resolved_key:
                raise RuntimeError(
                    "DEEPSEEK_API_KEY (or Colab Secret `deepseek`) is required for Critic/Policy LLM calls."
                )
            from langchain_openai import ChatOpenAI

            self.llm = ChatOpenAI(
                model=os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"),
                api_key=resolved_key,
                base_url="https://api.deepseek.com/v1",
                temperature=0.1,
                max_tokens=900,
                timeout=25.0,
                max_retries=2,
            )

        self.app = self._build_graph()

    def _make_span(
        self,
        wf_start: float,
        name: str,
        skill_version: str,
        t_start: float,
        status: str,
        input_obj: Any,
        output_obj: Any,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
    ) -> dict[str, Any]:
        return {
            "span_name": name,
            "skill_version": skill_version,
            "start_ms": round((t_start - wf_start) * 1000.0, 2),
            "duration_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "status": status,
            "input_json": input_obj,
            "output_json": output_obj,
        }

    def _tx_id_str(self, tx: dict[str, Any]) -> Any:
        raw = tx.get("TransactionID", tx.get("_row_id", 0))
        if isinstance(raw, (int, np.integer)):
            return int(raw)
        if isinstance(raw, (float, np.floating)) and float(raw).is_integer():
            return int(raw)
        return str(raw)

    def _supervisor_triage_node(self, state: InvestigationState) -> dict[str, Any]:
        t0 = time.perf_counter()
        tx = state["transaction"]
        score = float(state["risk_score"])
        tx_id = self._tx_id_str(tx)
        amt = _safe_float(tx.get("TransactionAmt"), 0.0)

        entities = [
            prefix
            for prefix, col in self.entity_config
            if tx.get(col) is not None and not pd.isna(tx.get(col)) and str(tx.get(col)).strip() != ""
        ]
        plan = {
            "transaction_id": tx_id,
            "tx_node_id": f"TX_{tx_id}",
            "risk_score": round(score, 6),
            "initial_route": route_decision(score, self.gray_threshold, self.block_threshold),
            "risk_tier_5": map_five_tier_risk(score, self.gray_threshold, self.block_threshold),
            "transaction_amt": round(amt, 2),
            "dispatched_workers_parallel": ["GraphInvestigator", "BehaviorProfiler", "WikiSOPAgent"],
            "dimensions_to_trace": entities,
            "trace_hops": 3 if score >= self.block_threshold else 2,
        }
        span = self._make_span(
            state["workflow_start_perf"],
            "Supervisor(Triage)",
            "supervisor-v3.0",
            t0,
            "OK",
            {"TransactionID": tx_id, "risk_score": round(score, 4)},
            plan,
        )
        return {
            "triage_plan": plan,
            "budget_steps": state.get("budget_steps", 0) + 1,
            "trace_spans": [*state.get("trace_spans", []), span],
        }

    def _run_graph_investigator(
        self, tx: dict[str, Any], score: float, hops: int, wf_start: float
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        t0 = time.perf_counter()
        tx_id = self._tx_id_str(tx)
        tx_node_id = f"TX_{tx_id}"

        seed_raw_nodes: list[str] = []
        for prefix, col in self.entity_config:
            val = tx.get(col)
            if val is None or pd.isna(val) or str(val).strip() == "":
                continue
            val_str = str(int(val)) if isinstance(val, (int, float, np.number)) and float(val).is_integer() else str(val).strip()
            seed_raw_nodes.append(f"{prefix}:{val_str}")

        cypher_checks: list[dict[str, Any]] = []
        mcp_cypher_preview = ""
        if seed_raw_nodes:
            primary_masked = _mask_entity_id(seed_raw_nodes[0])
            mcp_cypher_preview, check = self.mcp_client.prepare_safe_trace_cypher(primary_masked, hops=hops)
            cypher_checks.append(check)

        nodes_map: dict[str, dict[str, Any]] = {
            tx_node_id: {
                "id": tx_node_id,
                "node_type": "transaction",
                "amount": round(_safe_float(tx.get("TransactionAmt"), 0.0), 2),
                "risk_score": round(score, 4),
            }
        }
        edges: list[dict[str, Any]] = []
        edge_seen: set[tuple[str, str, str]] = set()
        visited_raw: set[str] = set()
        seed_seen_count = 0

        for raw_seed in seed_raw_nodes:
            masked_seed = _mask_entity_id(raw_seed)
            seen = raw_seed in self.entity_lookup
            if seen:
                seed_seen_count += 1
            info = self.entity_lookup.get(raw_seed, {})
            nodes_map[masked_seed] = {
                "id": masked_seed,
                "raw_id": raw_seed,
                "node_type": raw_seed.split(":", 1)[0],
                "hop": 1,
                "seen_in_train_graph": seen,
                "degree_centrality": round(float(info.get("degree_centrality", 0.0)), 6),
                "pagerank": round(float(info.get("pagerank", 0.0)), 6),
                "community_id": int(info.get("community_id", -1)),
                "community_size": int(info.get("community_size", 0)),
                "community_fraud_rate": round(float(info.get("community_fraud_rate", 0.0)), 6),
                "node_train_fraud_rate": round(float(info.get("node_train_fraud_rate", 0.0)), 6),
                "node_train_tx_cnt": int(info.get("node_train_tx_cnt", 0)),
            }
            edges.append({"source": tx_node_id, "target": masked_seed, "relation": f"uses_{raw_seed.split(':', 1)[0]}", "weight": 1})

            if raw_seed in self.nx_graph:
                lengths = nx.single_source_shortest_path_length(self.nx_graph, raw_seed, cutoff=min(hops, 2))
                for nbr_raw, dist in sorted(
                    lengths.items(),
                    key=lambda kv: (kv[1], -self.entity_lookup.get(kv[0], {}).get("node_train_fraud_rate", 0.0)),
                ):
                    if len(nodes_map) >= 16:
                        break
                    visited_raw.add(nbr_raw)
                    if nbr_raw == raw_seed:
                        continue
                    nbr_masked = _mask_entity_id(nbr_raw)
                    if nbr_masked not in nodes_map:
                        ninfo = self.entity_lookup.get(nbr_raw, {})
                        nodes_map[nbr_masked] = {
                            "id": nbr_masked,
                            "raw_id": nbr_raw,
                            "node_type": nbr_raw.split(":", 1)[0],
                            "hop": int(dist) + 1,
                            "seen_in_train_graph": True,
                            "degree_centrality": round(float(ninfo.get("degree_centrality", 0.0)), 6),
                            "pagerank": round(float(ninfo.get("pagerank", 0.0)), 6),
                            "community_id": int(ninfo.get("community_id", -1)),
                            "community_size": int(ninfo.get("community_size", 0)),
                            "community_fraud_rate": round(float(ninfo.get("community_fraud_rate", 0.0)), 6),
                            "node_train_fraud_rate": round(float(ninfo.get("node_train_fraud_rate", 0.0)), 6),
                            "node_train_tx_cnt": int(ninfo.get("node_train_tx_cnt", 0)),
                        }

        raw_list = sorted(visited_raw)
        for i in range(len(raw_list)):
            for j in range(i + 1, len(raw_list)):
                u, v = raw_list[i], raw_list[j]
                if self.nx_graph.has_edge(u, v):
                    mu, mv = _mask_entity_id(u), _mask_entity_id(v)
                    if mu in nodes_map and mv in nodes_map:
                        ekey = (mu, mv, "co_occurred_in_train")
                        if ekey not in edge_seen:
                            edge_seen.add(ekey)
                            edges.append(
                                {
                                    "source": mu,
                                    "target": mv,
                                    "relation": "co_occurred_in_train",
                                    "weight": int(self.nx_graph[u][v].get("weight", 1)),
                                }
                            )

        ent_nodes = [n for n in nodes_map.values() if n["node_type"] != "transaction"]
        direct_nodes = [n for n in ent_nodes if n.get("hop") == 1]
        max_comm_fr = max((n.get("community_fraud_rate", 0.0) for n in ent_nodes), default=0.0)
        direct_max_node_fr = max((n.get("node_train_fraud_rate", 0.0) for n in direct_nodes), default=0.0)
        max_pr = max((n.get("pagerank", 0.0) for n in ent_nodes), default=0.0)
        high_risk_nbrs = [n["id"] for n in ent_nodes if n.get("node_train_fraud_rate", 0.0) >= 0.10]

        ctx = {
            "transaction_id": tx_id,
            "tx_node_id": tx_node_id,
            "hops_traced": hops,
            "seed_raw_nodes": seed_raw_nodes,
            "mcp_cypher_query": mcp_cypher_preview,
            "cypher_guard_checks": cypher_checks,
            "seed_seen_in_train_count": seed_seen_count,
            "node_count": len(nodes_map),
            "edge_count": len(edges),
            "max_community_fraud_rate": round(float(max_comm_fr), 6),
            "direct_entity_max_fraud_rate": round(float(direct_max_node_fr), 6),
            "max_entity_pagerank": round(float(max_pr), 6),
            "high_risk_neighbor_ids": high_risk_nbrs,
            "allowed_entity_ids": sorted(nodes_map.keys()),
            "nodes": list(nodes_map.values()),
            "edges": edges,
        }
        span = self._make_span(
            wf_start,
            "GraphInvestigator(Parallel)",
            "graph-investigator-v3.0",
            t0,
            "OK",
            {"tx_node_id": tx_node_id, "hops": hops},
            {
                "node_count": len(nodes_map),
                "max_community_fraud_rate": ctx["max_community_fraud_rate"],
                "direct_entity_max_fraud_rate": ctx["direct_entity_max_fraud_rate"],
            },
        )
        return ctx, span

    def _run_behavior_profiler(self, tx: dict[str, Any], wf_start: float) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        t0 = time.perf_counter()
        cf: dict[str, Any] = {"TransactionID": self._tx_id_str(tx), "top_k_risk_factors": []}
        cf_err: str | None = None
        if self.binning_artifact is not None:
            try:
                from modeling.optbinning_scorecard import get_counterfactual_explanation

                cf = get_counterfactual_explanation(tx, self.binning_artifact, top_k=5)
            except Exception as exc:
                cf_err = str(exc)

        amt = _safe_float(tx.get("TransactionAmt"), 0.0)
        uid_cnt = _safe_int(tx.get("uid_card_addr_tx_cnt"), 0)
        uid_mean = _safe_float(tx.get("uid_card_addr_amt_mean"), amt)
        amt_ratio = round(amt / max(uid_mean, 1.0), 3) if amt > 0 else 1.0

        exculpatory_flags: list[str] = []
        if uid_cnt >= 3:
            exculpatory_flags.append(f"Returning customer entity with {uid_cnt} prior train transactions")
        if amt > 0 and 0.4 <= amt_ratio <= 2.2:
            exculpatory_flags.append(f"TransactionAmt (${amt:.2f}) aligns with historical mean (${uid_mean:.2f}, ratio={amt_ratio}x)")
        if str(tx.get("P_emaildomain", "")).lower() in {"gmail.com", "yahoo.com", "icloud.com", "hotmail.com"}:
            exculpatory_flags.append(f"Mainstream email domain ({tx.get('P_emaildomain')})")
        if 0 < amt <= 150.0:
            exculpatory_flags.append(f"Moderate ticket size (${amt:.2f})")

        profile = {
            "transaction_amt_usd": round(amt, 2),
            "uid_card_addr_tx_cnt": uid_cnt,
            "uid_card_addr_amt_mean": round(uid_mean, 2),
            "amt_to_hist_mean_ratio": amt_ratio,
            "email_domain": None if pd.isna(tx.get("P_emaildomain")) else str(tx.get("P_emaildomain")),
            "device_type": None if pd.isna(tx.get("DeviceType")) else str(tx.get("DeviceType")),
            "exculpatory_signals": exculpatory_flags,
        }
        span = self._make_span(
            wf_start,
            "BehaviorProfiler(Parallel)",
            "behavior-profiler-v3.0",
            t0,
            "OK" if not cf_err else "PARTIAL",
            {"TransactionID": self._tx_id_str(tx), "TransactionAmt": round(amt, 2)},
            {
                "top_risk_features": [f["feature"] for f in cf.get("top_k_risk_factors", [])[:3]],
                "exculpatory_signals_count": len(exculpatory_flags),
                **({"counterfactual_warning": cf_err} if cf_err else {}),
            },
        )
        return cf, profile, span

    def _run_wiki_sop_agent(self, tx: dict[str, Any], wf_start: float) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        t0 = time.perf_counter()
        email_dom = "" if pd.isna(tx.get("P_emaildomain")) else str(tx.get("P_emaildomain"))
        dev_type = "" if pd.isna(tx.get("DeviceType")) else str(tx.get("DeviceType"))
        amt = _safe_float(tx.get("TransactionAmt"), 0.0)
        uid_cnt = _safe_int(tx.get("uid_card_addr_tx_cnt"), 0)
        q = f"fraud SOP email {email_dom} device {dev_type} amount {amt:.2f} uid_tx_cnt {uid_cnt} false positive loyal customer"
        hits = retrieve_wiki(q, category="sops", top_k=3, project_dir=self.project_dir)
        span = self._make_span(
            wf_start,
            "WikiSOPAgent(Parallel)",
            "wikirag-sop-v3.0",
            t0,
            "OK",
            {"query": q},
            {"matched_sops": [h["sop_id"] for h in hits]},
        )
        return hits, span

    def _parallel_investigate_node(self, state: InvestigationState) -> dict[str, Any]:
        tx = state["transaction"]
        score = float(state["risk_score"])
        hops = int(state["triage_plan"].get("trace_hops", 2))
        wf_start = state["workflow_start_perf"]

        with ThreadPoolExecutor(max_workers=3) as pool:
            f_graph = pool.submit(self._run_graph_investigator, tx, score, hops, wf_start)
            f_behav = pool.submit(self._run_behavior_profiler, tx, wf_start)
            f_wiki = pool.submit(self._run_wiki_sop_agent, tx, wf_start)

            gc_ctx, sp_graph = f_graph.result()
            cf, b_prof, sp_behav = f_behav.result()
            sops, sp_wiki = f_wiki.result()

        return {
            "graph_context": gc_ctx,
            "counterfactuals": cf,
            "behavior_profile": b_prof,
            "sop_matches": sops,
            "budget_steps": state.get("budget_steps", 0) + 1,
            "trace_spans": [*state.get("trace_spans", []), sp_graph, sp_behav, sp_wiki],
        }

    def _critic_challenger_node(self, state: InvestigationState) -> dict[str, Any]:
        t0 = time.perf_counter()
        score = float(state["risk_score"])
        gc_ctx = state["graph_context"]
        b_prof = state["behavior_profile"]
        cf_top = state["counterfactuals"].get("top_k_risk_factors", [])[:3]

        exculpatory = list(b_prof.get("exculpatory_signals", []))
        if gc_ctx.get("direct_entity_max_fraud_rate", 0.0) < 0.04 and gc_ctx.get("seed_seen_in_train_count", 0) > 0:
            exculpatory.append(
                f"Directly linked entities have clean train fraud rate ({gc_ctx['direct_entity_max_fraud_rate']:.3f} < 0.04)"
            )
        if gc_ctx.get("max_community_fraud_rate", 0.0) < 0.045:
            exculpatory.append(
                f"Louvain community fraud rate ({gc_ctx['max_community_fraud_rate']:.3f}) is near baseline"
            )

        aggravating: list[str] = []
        high_cut = self.block_threshold + (1.0 - self.block_threshold) * 0.4
        if score >= high_cut:
            aggravating.append(f"Score ({score:.4f}) strongly exceeds active BLOCK threshold ({self.block_threshold:.3f})")
        if gc_ctx.get("direct_entity_max_fraud_rate", 0.0) >= 0.15:
            aggravating.append(f"Direct entity has elevated train fraud rate ({gc_ctx['direct_entity_max_fraud_rate']:.3f})")
        if gc_ctx.get("max_community_fraud_rate", 0.0) >= 0.08:
            aggravating.append(f"High-risk Louvain community ({gc_ctx['max_community_fraud_rate']:.3f} >= 0.08)")
        if b_prof.get("uid_card_addr_tx_cnt", 0) == 0 and b_prof.get("transaction_amt_usd", 0.0) >= 200.0:
            aggravating.append("Cold-start entity with elevated amount (>= $200)")

        prompt_tok, comp_tok = None, None
        critic_parsed: dict[str, Any] = {}
        llm_errors = list(state.get("llm_errors", []))
        if self.llm is not None:
            sys_prompt = (
                "You are the Critic / False-Positive Protection Officer on a Fraud Investigation Team. "
                f"Active routing thresholds: GRAY >= {self.gray_threshold:.3f}, BLOCK >= {self.block_threshold:.3f}. "
                "Challenge borderline alerts objectively using EXCULPATORY vs AGGRAVATING evidence to keep FPR <= 2%. "
                "Return ONLY JSON: fp_likelihood (0-1), recommended_override (KEEP_BLOCK|DOWNGRADE_TO_GRAY|DOWNGRADE_TO_PASS), defense_argument."
            )
            payload = {
                "model_score": round(score, 4),
                "gray_threshold": round(self.gray_threshold, 4),
                "block_threshold": round(self.block_threshold, 4),
                "exculpatory_evidence": exculpatory,
                "aggravating_evidence": aggravating,
                "top_risk_features": [
                    {"feature": f["feature"], "lift": f["risk_lift_vs_base"], "bin_fr": f["current_bin_fraud_rate"]}
                    for f in cf_top
                ],
            }
            try:
                ai_msg = self.llm.invoke([("system", sys_prompt), ("human", json.dumps(payload, ensure_ascii=False, default=str))])
                prompt_tok, comp_tok = _extract_token_usage(ai_msg)
                critic_parsed = _parse_llm_json(str(ai_msg.content))
            except Exception as exc:
                llm_errors.append(f"Critic LLM error: {exc}")

        default_fp = min(0.9, max(0.05, 0.2 * len(exculpatory) - 0.25 * len(aggravating) + (0.25 if score < high_cut else 0.0)))
        fp_likelihood = max(0.0, min(1.0, _safe_float(critic_parsed.get("fp_likelihood"), default_fp)))
        rec_override = str(
            critic_parsed.get(
                "recommended_override",
                "DOWNGRADE_TO_GRAY" if (score < high_cut and fp_likelihood >= 0.55) else "KEEP_BLOCK",
            )
        ).upper()
        if rec_override not in {"KEEP_BLOCK", "DOWNGRADE_TO_GRAY", "DOWNGRADE_TO_PASS"}:
            rec_override = "DOWNGRADE_TO_GRAY" if fp_likelihood >= 0.55 else "KEEP_BLOCK"

        critic_report = {
            "fp_likelihood": round(fp_likelihood, 4),
            "recommended_override": rec_override,
            "exculpatory_evidence": exculpatory,
            "aggravating_evidence": aggravating,
            "defense_argument": str(
                critic_parsed.get(
                    "defense_argument",
                    f"Identified {len(exculpatory)} exculpatory vs {len(aggravating)} aggravating signals; recommendation={rec_override}.",
                )
            ),
        }

        span = self._make_span(
            state["workflow_start_perf"],
            "CriticAgent(Challenger)",
            "critic-challenger-v3.0",
            t0,
            "OK",
            {"exculpatory_cnt": len(exculpatory), "aggravating_cnt": len(aggravating)},
            {"fp_likelihood": critic_report["fp_likelihood"], "recommended_override": rec_override},
            prompt_tokens=prompt_tok,
            completion_tokens=comp_tok,
        )
        return {
            "critic_report": critic_report,
            "budget_steps": state.get("budget_steps", 0) + 1,
            "total_prompt_tokens": state.get("total_prompt_tokens", 0) + (prompt_tok or 0),
            "total_completion_tokens": state.get("total_completion_tokens", 0) + (comp_tok or 0),
            "llm_errors": llm_errors,
            "trace_spans": [*state.get("trace_spans", []), span],
        }

    def _policy_and_harness_node(self, state: InvestigationState) -> dict[str, Any]:
        t0 = time.perf_counter()
        tx = state["transaction"]
        tx_id = self._tx_id_str(tx)
        score = float(state["risk_score"])
        gc_ctx = state["graph_context"]
        cf_factors = state["counterfactuals"].get("top_k_risk_factors", [])
        sop_matches = state["sop_matches"]
        critic = state["critic_report"]
        allowed_ids = gc_ctx.get("allowed_entity_ids", [])

        prompt_tok, comp_tok = None, None
        llm_parsed: dict[str, Any] = {}
        llm_errors = list(state.get("llm_errors", []))
        if self.llm is not None:
            sys_prompt = (
                "You are the Policy & Rule Decision Agent synthesizing Prosecutor findings and Critic defense arguments. "
                f"Active thresholds: GRAY >= {self.gray_threshold:.3f}, BLOCK >= {self.block_threshold:.3f}. "
                "CRITICAL: ONLY cite entity/tx IDs present in ALLOWED_IDS. "
                "Return ONLY JSON: risk_level (PASS|GRAY|BLOCK), confidence (0-1), summary, "
                "action (ALLOW|STEP_UP_CHALLENGE|MANUAL_REVIEW|BLOCK_AND_PROPAGATE), dsl_rule_draft, yaml_rule_draft."
            )
            payload = {
                "TransactionID": tx_id,
                "risk_score": round(score, 4),
                "prosecutor_graph": {
                    "node_count": gc_ctx["node_count"],
                    "max_community_fraud_rate": gc_ctx["max_community_fraud_rate"],
                    "direct_entity_max_fraud_rate": gc_ctx["direct_entity_max_fraud_rate"],
                    "high_risk_neighbor_ids": gc_ctx["high_risk_neighbor_ids"][:4],
                },
                "critic_defense": critic,
                "top_counterfactuals": cf_factors[:3],
                "matched_sops": [{"sop_id": s["sop_id"], "title": s["title"]} for s in sop_matches],
                "ALLOWED_IDS": allowed_ids[:12],
            }
            try:
                ai_msg = self.llm.invoke([("system", sys_prompt), ("human", json.dumps(payload, ensure_ascii=False, default=str))])
                prompt_tok, comp_tok = _extract_token_usage(ai_msg)
                llm_parsed = _parse_llm_json(str(ai_msg.content))
            except Exception as exc:
                llm_errors.append(f"Policy LLM error: {exc}")

        if critic["recommended_override"] == "DOWNGRADE_TO_PASS" and score < self.block_threshold:
            default_rl = "PASS"
        elif critic["recommended_override"] == "DOWNGRADE_TO_GRAY":
            default_rl = "GRAY"
        else:
            default_rl = route_decision(score, self.gray_threshold, self.block_threshold)

        final_rl = str(llm_parsed.get("risk_level", default_rl)).upper()
        if final_rl not in {"PASS", "GRAY", "BLOCK"}:
            final_rl = default_rl

        default_action = (
            "BLOCK_AND_PROPAGATE"
            if final_rl == "BLOCK"
            else ("STEP_UP_CHALLENGE" if final_rl == "GRAY" else "ALLOW")
        )
        action = str(llm_parsed.get("action", default_action))
        default_conf = min(0.97, max(0.58, 0.6 + abs(score - self.block_threshold)))
        confidence = max(0.0, min(1.0, _safe_float(llm_parsed.get("confidence"), default_conf)))

        top_feat = cf_factors[0]["feature"] if cf_factors else "TransactionAmt"
        top_bin = cf_factors[0]["current_bin"] if cf_factors else "high_risk_bin"
        rule_thr = round(self.block_threshold if final_rl == "BLOCK" else self.gray_threshold, 3)
        dsl_rule = str(
            llm_parsed.get(
                "dsl_rule_draft",
                f"IF risk_score >= {rule_thr} AND graph_tx_max_community_fraud_rate >= 0.08 "
                f"AND {top_feat} IN '{top_bin}' THEN {action}",
            )
        )
        yaml_rule = str(
            llm_parsed.get(
                "yaml_rule_draft",
                (
                    f"rule_id: FG_STUDIO_{tx_id}\n"
                    f"trigger:\n"
                    f"  model_score_gte: {rule_thr}\n"
                    f"  community_fraud_rate_gte: 0.08\n"
                    f"  primary_feature: {top_feat}\n"
                    f"action: {action}\n"
                    f"hitl_approval_required: {str(final_rl == 'BLOCK').lower()}"
                ),
            )
        )

        now_iso = datetime.now(timezone.utc).isoformat()
        raw_dt = tx.get("TransactionDT")
        tx_dt_label = (
            f"DT+{_safe_int(raw_dt, 0)}s"
            if isinstance(raw_dt, (int, float, np.number)) and pd.notna(raw_dt) and math.isfinite(float(raw_dt))
            else (str(raw_dt) if (raw_dt is not None and not pd.isna(raw_dt)) else "DT+0s")
        )
        cited_nbrs = gc_ctx["high_risk_neighbor_ids"][:3] or gc_ctx["allowed_entity_ids"][1:3]

        ev1 = (
            f"TX_{tx_id} scored {score:.4f} ({map_five_tier_risk(score, self.gray_threshold, self.block_threshold)}); "
            f"top risk feature {top_feat} in {top_bin}."
        )
        ev2 = (
            f"TX_{tx_id} 2-hop trace: {gc_ctx['node_count']} nodes / {gc_ctx['edge_count']} edges; "
            f"max_comm_fr={gc_ctx['max_community_fraud_rate']:.4f}; direct_ent_fr={gc_ctx['direct_entity_max_fraud_rate']:.4f}; "
            f"entities={', '.join(cited_nbrs)}."
        )
        ev3 = f"Critic FP likelihood={critic['fp_likelihood']:.2f} ({critic['recommended_override']}): {critic['defense_argument'][:180]}"
        evidence_chain = [
            {
                "evidence_id": f"EV-{tx_id}-MODEL",
                "source": "BehaviorProfiler",
                "confidence": round(min(0.99, max(0.60, score)), 4),
                "first_seen": tx_dt_label,
                "last_seen": now_iso,
                "summary": ev1,
                "sha256": _sha256_str(f"Model|{tx_id}|{ev1}"),
            },
            {
                "evidence_id": f"EV-{tx_id}-GRAPH",
                "source": "GraphInvestigator(MCP)",
                "confidence": round(min(0.95, 0.55 + gc_ctx["max_community_fraud_rate"] * 2.0), 4),
                "first_seen": tx_dt_label,
                "last_seen": now_iso,
                "summary": ev2,
                "sha256": _sha256_str(f"Graph|{tx_id}|{ev2}"),
            },
            {
                "evidence_id": f"EV-{tx_id}-CRITIC",
                "source": "Critic(FalsePositiveGuard)",
                "confidence": round(max(0.50, 1.0 - abs(0.5 - critic["fp_likelihood"])), 4),
                "first_seen": "Critic-v3.0",
                "last_seen": now_iso,
                "summary": ev3,
                "sha256": _sha256_str(f"Critic|{tx_id}|{ev3}"),
            },
        ]
        if sop_matches:
            s0 = sop_matches[0]
            ev4 = f"WikiRAG matched {s0['sop_id']} ({s0['title']}, sim={s0['score']:.4f})."
            evidence_chain.append(
                {
                    "evidence_id": f"EV-{tx_id}-WIKI",
                    "source": "WikiRAG+SOP",
                    "confidence": round(max(0.50, min(0.99, s0["score"])), 4),
                    "first_seen": "Wiki-v3.0",
                    "last_seen": now_iso,
                    "summary": ev4,
                    "sha256": _sha256_str(f"Wiki|{tx_id}|{ev4}"),
                }
            )

        root_sha256 = _sha256_str("|".join(e["sha256"] for e in evidence_chain))
        report = {
            "transaction_id": tx_id,
            "risk_score": round(score, 6),
            "risk_level": final_rl,
            "risk_tier_5": map_five_tier_risk(score, self.gray_threshold, self.block_threshold),
            "confidence": round(confidence, 4),
            "hitl_required": final_rl == "BLOCK",
            "summary": str(llm_parsed.get("summary", f"{ev1} {ev3}")),
            "critic_report": critic,
            "evidence_chain": evidence_chain,
            "root_sha256": root_sha256,
            "counterfactuals": cf_factors,
            "sop_matches": sop_matches,
            "action": action,
            "dsl_rule_draft": dsl_rule,
            "yaml_rule_draft": yaml_rule,
        }

        t_h = time.perf_counter()
        elapsed = t_h - state["workflow_start_perf"]
        steps = state.get("budget_steps", 0) + 2
        citation_check = validate_evidence_citations(report, gc_ctx, extra_prefixes=self.extra_prefixes)
        cypher_ok = all(c.get("allowed", False) for c in gc_ctx.get("cypher_guard_checks", []))
        budget_ok = (steps <= 6) and (elapsed <= 30.0)
        harness_res = {
            "cypher_guard_passed": cypher_ok,
            "budget_guard_passed": budget_ok,
            "steps_used": steps,
            "elapsed_sec": round(elapsed, 4),
            "citation_check": citation_check,
            "needs_manual_review": (not citation_check["passed"]) or (not budget_ok) or report["hitl_required"],
        }

        sp_policy = self._make_span(
            state["workflow_start_perf"],
            "PolicyAgent(HITL)",
            "policy-hitl-v3.0",
            t0,
            "OK",
            {"critic_override": critic["recommended_override"], "allowed_ids_cnt": len(allowed_ids)},
            {"risk_level": final_rl, "action": action, "hitl_required": report["hitl_required"]},
            prompt_tokens=prompt_tok,
            completion_tokens=comp_tok,
        )
        sp_harness = self._make_span(
            state["workflow_start_perf"],
            "HarnessGuard",
            "harness-v3.0",
            t_h,
            "PASS" if (citation_check["passed"] and budget_ok and cypher_ok) else "FLAGGED",
            {"cited_ids_count": len(citation_check["cited_ids"])},
            {"citation_passed": citation_check["passed"], "hallucinated_ids": citation_check["hallucinated_ids"]},
        )
        return {
            "policy_report": report,
            "harness_report": harness_res,
            "budget_steps": steps,
            "total_prompt_tokens": state.get("total_prompt_tokens", 0) + (prompt_tok or 0),
            "total_completion_tokens": state.get("total_completion_tokens", 0) + (comp_tok or 0),
            "llm_errors": llm_errors,
            "trace_spans": [*state.get("trace_spans", []), sp_policy, sp_harness],
        }

    def _build_graph(self):
        try:
            from langgraph.graph import END, StateGraph

            sg = StateGraph(InvestigationState)
            sg.add_node("supervisor_triage", self._supervisor_triage_node)
            sg.add_node("parallel_investigate", self._parallel_investigate_node)
            sg.add_node("critic_challenger", self._critic_challenger_node)
            sg.add_node("policy_harness", self._policy_and_harness_node)
            sg.set_entry_point("supervisor_triage")
            sg.add_edge("supervisor_triage", "parallel_investigate")
            sg.add_edge("parallel_investigate", "critic_challenger")
            sg.add_edge("critic_challenger", "policy_harness")
            sg.add_edge("policy_harness", END)
            return sg.compile()
        except ImportError:
            return None

    def investigate(self, tx_row: dict[str, Any] | pd.Series, risk_score: float) -> dict[str, Any]:
        tx_dict = tx_row.to_dict() if isinstance(tx_row, pd.Series) else dict(tx_row)
        tx_id = self._tx_id_str(tx_dict)
        route = route_decision(risk_score, self.gray_threshold, self.block_threshold)
        if route == "PASS":
            return {
                "transaction_id": tx_id,
                "risk_score": round(float(risk_score), 6),
                "initial_route": "PASS",
                "risk_tier_5": map_five_tier_risk(risk_score, self.gray_threshold, self.block_threshold),
                "investigated": False,
                "action": "ALLOW",
                "latency_ms": 0.0,
                "trace_spans": [],
            }

        t0 = time.perf_counter()
        state: InvestigationState = {
            "transaction": tx_dict,
            "risk_score": float(risk_score),
            "initial_route": route,
            "risk_tier_5": map_five_tier_risk(risk_score, self.gray_threshold, self.block_threshold),
            "workflow_start_perf": t0,
            "budget_steps": 0,
            "trace_spans": [],
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "llm_errors": [],
        }
        if self.app is not None:
            final_state = self.app.invoke(state)
        else:
            for fn in (
                self._supervisor_triage_node,
                self._parallel_investigate_node,
                self._critic_challenger_node,
                self._policy_and_harness_node,
            ):
                state.update(fn(state))
            final_state = state

        errs = final_state.get("llm_errors", [])
        if self.llm is None:
            llm_status = "未配置 DEEPSEEK_API_KEY（已切至确定性规则研判模式）"
        elif errs:
            llm_status = f"LLM 调用异常（已回退规则模式）：{'; '.join(errs)}"
        else:
            llm_status = "DEEPSEEK_OK"

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "transaction_id": tx_id,
            "risk_score": round(float(risk_score), 6),
            "initial_route": route,
            "risk_tier_5": map_five_tier_risk(risk_score, self.gray_threshold, self.block_threshold),
            "investigated": True,
            "llm_status": llm_status,
            "latency_ms": total_ms,
            "prompt_tokens": final_state.get("total_prompt_tokens", 0) or None,
            "completion_tokens": final_state.get("total_completion_tokens", 0) or None,
            "policy_report": final_state["policy_report"],
            "critic_report": final_state["critic_report"],
            "graph_context": final_state["graph_context"],
            "harness_report": final_state["harness_report"],
            "trace_spans": final_state["trace_spans"],
        }
