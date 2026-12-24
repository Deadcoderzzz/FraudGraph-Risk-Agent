"""
FraudGraph-Risk-Agent - Stage 3: LangGraph 4-Agent Investigation Workflow

Routing thresholds:
- score < 0.35         -> PASS (fast path, skip LLM multi-agent investigation)
- 0.35 <= score < 0.75 -> GRAY (async 4-agent investigation)
- score >= 0.75        -> BLOCK (async 4-agent investigation)

4 Vertical Nodes + Harness Verification:
1. TriageAgent      -> parses transaction, risk tier, and decides entity dimensions to trace
2. GraphTraceAgent  -> performs 2-3 hop local entity graph trace + prepares Harness-validated MCP Cypher
3. ExplainAgent     -> cross-checks Stage 2 `get_counterfactual_explanation()` + `retrieve_fraud_sop()`
4. PolicyAgent      -> synthesizes strict structured JSON (DeepSeek LLM via langchain-openai)
5. HarnessGuard     -> validates evidence citations against GraphTraceAgent context & computes SHA-256 audit hashes
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypedDict

import networkx as nx
import numpy as np
import pandas as pd
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

from agents.harness import (
    HarnessBudget,
    validate_evidence_citations,
    validate_readonly_cypher,
)
from agents.mcp_client import Neo4jMCPCypherClient
from knowledge_base.build_kb import get_deepseek_api_key, retrieve_fraud_sop
from modeling.graph_features import ENTITY_CONFIG, _mask_entity_id
from modeling.optbinning_scorecard import get_counterfactual_explanation


PASS_THRESHOLD = 0.35
BLOCK_THRESHOLD = 0.75


def route_decision(score: float) -> str:
    if score < PASS_THRESHOLD:
        return "PASS"
    if score < BLOCK_THRESHOLD:
        return "GRAY"
    return "BLOCK"


def map_five_tier_risk(score: float) -> str:
    if score < 0.15:
        return "MINIMAL"
    if score < 0.35:
        return "LOW"
    if score < 0.75:
        return "MEDIUM"
    if score < 0.90:
        return "HIGH"
    return "CRITICAL"


def _sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _extract_token_usage(ai_msg: Any) -> tuple[int | None, int | None]:
    """Extract real prompt/completion tokens from LangChain AIMessage without fabrication."""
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


class InvestigationState(TypedDict, total=False):
    transaction: dict[str, Any]
    risk_score: float
    initial_route: str
    risk_tier_5: str
    triage_plan: dict[str, Any]
    graph_context: dict[str, Any]
    counterfactuals: dict[str, Any]
    sop_matches: list[dict[str, Any]]
    policy_report: dict[str, Any]
    harness_report: dict[str, Any]
    trace_spans: list[dict[str, Any]]
    workflow_start_perf: float
    budget_steps: int
    budget_events: list[dict[str, Any]]
    total_prompt_tokens: int
    total_completion_tokens: int


class FraudInvestigationWorkflow:
    """Compiled LangGraph 4-agent workflow backed by real local graph, OptBinning, LightRAG/Milvus Lite & DeepSeek."""

    def __init__(
        self,
        project_dir: Path,
        nx_graph: nx.Graph,
        entity_lookup: dict[str, dict[str, Any]],
        binning_artifact: Any,
        use_llm: bool = True,
    ) -> None:
        self.project_dir = project_dir
        self.nx_graph = nx_graph
        self.entity_lookup = entity_lookup
        self.binning_artifact = binning_artifact
        self.mcp_client = Neo4jMCPCypherClient()
        self.use_llm = use_llm
        self.llm: ChatOpenAI | None = None

        if use_llm:
            api_key = get_deepseek_api_key()
            if not api_key:
                raise RuntimeError(
                    "DEEPSEEK_API_KEY (or Colab Secret `deepseek`) is required for PolicyAgent LLM calls."
                )
            self.llm = ChatOpenAI(
                model=os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"),
                api_key=api_key,
                base_url="https://api.deepseek.com/v1",
                temperature=0.1,
                max_tokens=1000,
                timeout=25.0,
                max_retries=2,
            )

        self.app = self._build_graph()

    def _record_span(
        self,
        state: InvestigationState,
        name: str,
        skill_version: str,
        t_start: float,
        status: str,
        input_obj: Any,
        output_obj: Any,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
    ) -> list[dict[str, Any]]:
        wf_start = state["workflow_start_perf"]
        span = {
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
        return [*state.get("trace_spans", []), span]

    def _triage_node(self, state: InvestigationState) -> dict[str, Any]:
        t0 = time.perf_counter()
        tx = state["transaction"]
        score = float(state["risk_score"])
        tx_id = int(tx["TransactionID"])
        amt = float(tx.get("TransactionAmt", 0.0))

        entities_to_trace: list[str] = []
        for prefix, col in ENTITY_CONFIG:
            val = tx.get(col)
            if val is not None and not pd.isna(val) and str(val).strip() != "":
                entities_to_trace.append(prefix)

        plan = {
            "transaction_id": tx_id,
            "tx_node_id": f"TX_{tx_id}",
            "risk_score": round(score, 6),
            "initial_route": route_decision(score),
            "risk_tier_5": map_five_tier_risk(score),
            "transaction_amt": round(amt, 2),
            "dimensions_to_trace": entities_to_trace,
            "trace_hops": 3 if score >= BLOCK_THRESHOLD else 2,
        }
        spans = self._record_span(
            state,
            name="TriageAgent",
            skill_version="triage-v1.2",
            t_start=t0,
            status="OK",
            input_obj={"TransactionID": tx_id, "risk_score": round(score, 4), "TransactionAmt": round(amt, 2)},
            output_obj=plan,
            prompt_tokens=None,
            completion_tokens=None,
        )
        return {
            "triage_plan": plan,
            "budget_steps": state.get("budget_steps", 0) + 1,
            "trace_spans": spans,
        }

    def _graph_trace_node(self, state: InvestigationState) -> dict[str, Any]:
        t0 = time.perf_counter()
        tx = state["transaction"]
        plan = state["triage_plan"]
        tx_id = int(tx["TransactionID"])
        tx_node_id = f"TX_{tx_id}"
        hops = int(plan.get("trace_hops", 2))

        seed_raw_nodes: list[str] = []
        for prefix, col in ENTITY_CONFIG:
            val = tx.get(col)
            if val is None or pd.isna(val) or str(val).strip() == "":
                continue
            val_str = str(int(val)) if isinstance(val, (int, float, np.number)) and float(val).is_integer() else str(val).strip()
            seed_raw_nodes.append(f"{prefix}:{val_str}")

        # Prepare Harness-validated read-only MCP Cypher query for primary entity
        cypher_checks: list[dict[str, Any]] = []
        mcp_cypher_preview = ""
        if seed_raw_nodes:
            primary_masked = _mask_entity_id(seed_raw_nodes[0])
            mcp_cypher_preview, check = self.mcp_client.prepare_safe_trace_cypher(primary_masked, hops=hops)
            cypher_checks.append(check)

        # Real 2-3 hop BFS on the train-only heterogeneous entity graph
        nodes_map: dict[str, dict[str, Any]] = {
            tx_node_id: {
                "id": tx_node_id,
                "node_type": "transaction",
                "amount": round(float(tx.get("TransactionAmt", 0.0)), 2),
                "risk_score": round(float(state["risk_score"]), 4),
            }
        }
        edges: list[dict[str, Any]] = []
        edge_seen: set[tuple[str, str, str]] = set()

        visited_raw: set[str] = set()
        for raw_seed in seed_raw_nodes:
            masked_seed = _mask_entity_id(raw_seed)
            info = self.entity_lookup.get(raw_seed, {})
            nodes_map[masked_seed] = {
                "id": masked_seed,
                "node_type": raw_seed.split(":", 1)[0],
                "hop": 1,
                "seen_in_train_graph": raw_seed in self.entity_lookup,
                "degree_centrality": round(float(info.get("degree_centrality", 0.0)), 6),
                "pagerank": round(float(info.get("pagerank", 0.0)), 6),
                "community_id": int(info.get("community_id", -1)),
                "community_size": int(info.get("community_size", 0)),
                "community_fraud_rate": round(float(info.get("community_fraud_rate", 0.0)), 6),
                "node_train_fraud_rate": round(float(info.get("node_train_fraud_rate", 0.0)), 6),
            }
            edges.append({"source": tx_node_id, "target": masked_seed, "relation": f"uses_{raw_seed.split(':', 1)[0]}", "weight": 1})

            if raw_seed in self.nx_graph:
                # Bounded 2-hop ego traversal (cap at 14 nodes for clean forensics)
                lengths = nx.single_source_shortest_path_length(self.nx_graph, raw_seed, cutoff=min(hops, 2))
                for nbr_raw, dist in sorted(lengths.items(), key=lambda kv: (kv[1], -self.entity_lookup.get(kv[0], {}).get("node_train_fraud_rate", 0.0))):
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
                            "node_type": nbr_raw.split(":", 1)[0],
                            "hop": int(dist) + 1,
                            "seen_in_train_graph": True,
                            "degree_centrality": round(float(ninfo.get("degree_centrality", 0.0)), 6),
                            "pagerank": round(float(ninfo.get("pagerank", 0.0)), 6),
                            "community_id": int(ninfo.get("community_id", -1)),
                            "community_size": int(ninfo.get("community_size", 0)),
                            "community_fraud_rate": round(float(ninfo.get("community_fraud_rate", 0.0)), 6),
                            "node_train_fraud_rate": round(float(ninfo.get("node_train_fraud_rate", 0.0)), 6),
                        }

        # Add co-occurrence edges between collected raw nodes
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

        max_comm_fr = max(
            (n.get("community_fraud_rate", 0.0) for n in nodes_map.values() if n["node_type"] != "transaction"),
            default=0.0,
        )
        max_pr = max(
            (n.get("pagerank", 0.0) for n in nodes_map.values() if n["node_type"] != "transaction"),
            default=0.0,
        )
        high_risk_nbrs = [
            n["id"]
            for n in nodes_map.values()
            if n["node_type"] != "transaction" and n.get("node_train_fraud_rate", 0.0) >= 0.10
        ]

        graph_context = {
            "transaction_id": tx_id,
            "tx_node_id": tx_node_id,
            "hops_traced": hops,
            "mcp_cypher_query": mcp_cypher_preview,
            "cypher_guard_checks": cypher_checks,
            "node_count": len(nodes_map),
            "edge_count": len(edges),
            "max_community_fraud_rate": round(float(max_comm_fr), 6),
            "max_entity_pagerank": round(float(max_pr), 6),
            "high_risk_neighbor_ids": high_risk_nbrs,
            "allowed_entity_ids": sorted(nodes_map.keys()),
            "nodes": list(nodes_map.values()),
            "edges": edges,
        }

        spans = self._record_span(
            state,
            name="GraphTraceAgent(MCP)",
            skill_version="graph-trace-mcp-v1.1",
            t_start=t0,
            status="OK",
            input_obj={"tx_node_id": tx_node_id, "hops": hops, "mcp_cypher": mcp_cypher_preview},
            output_obj={
                "node_count": len(nodes_map),
                "edge_count": len(edges),
                "max_community_fraud_rate": graph_context["max_community_fraud_rate"],
                "high_risk_neighbor_ids": high_risk_nbrs[:5],
            },
            prompt_tokens=None,
            completion_tokens=None,
        )
        return {
            "graph_context": graph_context,
            "budget_steps": state.get("budget_steps", 0) + 1,
            "trace_spans": spans,
        }

    def _explain_node(self, state: InvestigationState) -> dict[str, Any]:
        t0 = time.perf_counter()
        tx = state["transaction"]
        gc_ctx = state["graph_context"]

        cf = get_counterfactual_explanation(tx, self.binning_artifact, top_k=5)
        top_feats = [f["feature"] for f in cf.get("top_k_risk_factors", [])[:3]]
        email_dom = str(tx.get("P_emaildomain", "") or "")
        dev_type = str(tx.get("DeviceType", "") or "")
        amt = float(tx.get("TransactionAmt", 0.0))

        sop_query = (
            f"fraud risk features {' '.join(top_feats)} email {email_dom} device {dev_type} "
            f"amount {amt:.2f} community_fraud_rate {gc_ctx.get('max_community_fraud_rate', 0.0):.3f} "
            f"uid_tx_cnt {tx.get('uid_card_addr_tx_cnt', 0)}"
        )
        sop_matches = retrieve_fraud_sop(sop_query, top_k=3, project_dir=self.project_dir)

        spans = self._record_span(
            state,
            name="ExplainAgent(LightRAG)",
            skill_version="explain-optbin-rag-v1.1",
            t_start=t0,
            status="OK",
            input_obj={"sop_query": sop_query},
            output_obj={
                "top_risk_features": [f["feature"] for f in cf.get("top_k_risk_factors", [])],
                "matched_sops": [s["sop_id"] for s in sop_matches],
            },
            prompt_tokens=None,
            completion_tokens=None,
        )
        return {
            "counterfactuals": cf,
            "sop_matches": sop_matches,
            "budget_steps": state.get("budget_steps", 0) + 1,
            "trace_spans": spans,
        }

    def _policy_node(self, state: InvestigationState) -> dict[str, Any]:
        t0 = time.perf_counter()
        tx = state["transaction"]
        tx_id = int(tx["TransactionID"])
        score = float(state["risk_score"])
        gc_ctx = state["graph_context"]
        cf_factors = state["counterfactuals"].get("top_k_risk_factors", [])
        sop_matches = state["sop_matches"]
        allowed_ids = gc_ctx.get("allowed_entity_ids", [])

        prompt_tokens: int | None = None
        completion_tokens: int | None = None

        system_msg = (
            "You are a Senior Financial Risk Control Policy Agent. "
            "Given verified model scores, 2-hop graph trace context, OptBinning counterfactuals, and retrieved SOPs, "
            "return ONLY valid JSON with keys: "
            "risk_level (PASS|GRAY|BLOCK), confidence (0.0-1.0 float), summary (concise Chinese+English string), "
            "action (ALLOW|STEP_UP_CHALLENGE|MANUAL_REVIEW|BLOCK_AND_PROPAGATE), "
            "dsl_rule_draft (one-line rule string), yaml_rule_draft (compact YAML string). "
            "CRITICAL ANTI-HALLUCINATION RULE: ONLY cite entity/transaction IDs from ALLOWED_IDS. Never invent any ID."
        )
        user_payload = {
            "TransactionID": tx_id,
            "risk_score": round(score, 4),
            "initial_route": route_decision(score),
            "TransactionAmt": round(float(tx.get("TransactionAmt", 0.0)), 2),
            "uid_card_addr_tx_cnt": int(tx.get("uid_card_addr_tx_cnt", 0)),
            "graph_summary": {
                "node_count": gc_ctx["node_count"],
                "max_community_fraud_rate": gc_ctx["max_community_fraud_rate"],
                "high_risk_neighbor_ids": gc_ctx["high_risk_neighbor_ids"][:5],
            },
            "ALLOWED_IDS": allowed_ids[:12],
            "top_counterfactuals": cf_factors[:3],
            "matched_sops": [{"sop_id": s["sop_id"], "title": s["title"], "score": s["score"]} for s in sop_matches],
        }

        llm_parsed: dict[str, Any] = {}
        status = "OK"
        if self.llm is not None:
            ai_msg = self.llm.invoke(
                [
                    ("system", system_msg),
                    ("human", json.dumps(user_payload, ensure_ascii=False)),
                ]
            )
            prompt_tokens, completion_tokens = _extract_token_usage(ai_msg)
            raw_text = str(ai_msg.content).strip()
            # Extract JSON block cleanly
            if "```" in raw_text:
                parts = raw_text.split("```")
                for p in parts:
                    cleaned = p.strip()
                    if cleaned.startswith("json"):
                        cleaned = cleaned[4:].strip()
                    if cleaned.startswith("{") and cleaned.endswith("}"):
                        raw_text = cleaned
                        break
            try:
                llm_parsed = json.loads(raw_text)
            except Exception:
                status = "JSON_PARSE_FALLBACK"
                llm_parsed = {}

        # Structured deterministic assembly anchored strictly to verified evidence
        final_risk_level = str(llm_parsed.get("risk_level", route_decision(score))).upper()
        if final_risk_level not in {"PASS", "GRAY", "BLOCK"}:
            final_risk_level = route_decision(score)

        default_action = (
            "BLOCK_AND_PROPAGATE"
            if final_risk_level == "BLOCK"
            else ("STEP_UP_CHALLENGE" if final_risk_level == "GRAY" else "ALLOW")
        )
        action = str(llm_parsed.get("action", default_action))
        confidence = float(llm_parsed.get("confidence", min(0.98, max(0.55, abs(score - 0.5) * 1.8 + 0.55))))

        top_feat = cf_factors[0]["feature"] if cf_factors else "TransactionAmt"
        top_bin = cf_factors[0]["current_bin"] if cf_factors else "high_risk_bin"
        dsl_rule = str(
            llm_parsed.get(
                "dsl_rule_draft",
                f"IF risk_score >= {0.75 if final_risk_level == 'BLOCK' else 0.35} "
                f"AND graph_tx_max_community_fraud_rate >= 0.08 AND {top_feat} IN '{top_bin}' "
                f"THEN {action}",
            )
        )
        yaml_rule = str(
            llm_parsed.get(
                "yaml_rule_draft",
                (
                    f"rule_id: FG_AUTO_{tx_id}\n"
                    f"trigger:\n"
                    f"  model_score_gte: {0.75 if final_risk_level == 'BLOCK' else 0.35}\n"
                    f"  community_fraud_rate_gte: 0.08\n"
                    f"  primary_feature: {top_feat}\n"
                    f"action: {action}\n"
                    f"propagate_hops: {2 if final_risk_level == 'BLOCK' else 0}"
                ),
            )
        )

        now_iso = datetime.now(timezone.utc).isoformat()
        tx_dt = int(tx.get("TransactionDT", 0))
        evidence_chain: list[dict[str, Any]] = []

        # Evidence 1: Model & OptBinning WOE
        ev1_summary = (
            f"TX_{tx_id} scored {score:.4f} ({map_five_tier_risk(score)}); "
            f"top risk feature {top_feat} in bin {top_bin} "
            f"(bin_fraud_rate={cf_factors[0]['current_bin_fraud_rate']:.4f})."
            if cf_factors
            else f"TX_{tx_id} scored {score:.4f} ({map_five_tier_risk(score)})."
        )
        evidence_chain.append(
            {
                "evidence_id": f"EV-{tx_id}-MODEL",
                "source": "Model+OptBinning",
                "confidence": round(min(0.99, max(0.60, score)), 4),
                "first_seen": f"DT+{tx_dt}s",
                "last_seen": now_iso,
                "summary": ev1_summary,
                "sha256": _sha256_str(f"Model+OptBinning|{tx_id}|{ev1_summary}"),
            }
        )

        # Evidence 2: Heterogeneous Graph Trace
        cited_nbrs = gc_ctx["high_risk_neighbor_ids"][:3] or gc_ctx["allowed_entity_ids"][1:3]
        ev2_summary = (
            f"TX_{tx_id} 2-hop trace traversed {gc_ctx['node_count']} nodes / {gc_ctx['edge_count']} edges; "
            f"max_community_fraud_rate={gc_ctx['max_community_fraud_rate']:.4f}; "
            f"linked entities={', '.join(cited_nbrs)}."
        )
        evidence_chain.append(
            {
                "evidence_id": f"EV-{tx_id}-GRAPH",
                "source": "GraphTrace(MCP)",
                "confidence": round(min(0.95, 0.55 + gc_ctx["max_community_fraud_rate"] * 2.0), 4),
                "first_seen": f"DT+{tx_dt}s",
                "last_seen": now_iso,
                "summary": ev2_summary,
                "sha256": _sha256_str(f"GraphTrace|{tx_id}|{ev2_summary}"),
            }
        )

        # Evidence 3: LightRAG / Milvus Lite SOP Match
        if sop_matches:
            s0 = sop_matches[0]
            ev3_summary = f"Matched {s0['sop_id']} ({s0['title']}, similarity={s0['score']:.4f})."
            evidence_chain.append(
                {
                    "evidence_id": f"EV-{tx_id}-SOP",
                    "source": "LightRAG+SOP",
                    "confidence": round(max(0.50, min(0.99, s0["score"])), 4),
                    "first_seen": "KB-v1.0",
                    "last_seen": now_iso,
                    "summary": ev3_summary,
                    "sha256": _sha256_str(f"LightRAG|{tx_id}|{ev3_summary}"),
                }
            )

        root_sha256 = _sha256_str("|".join(e["sha256"] for e in evidence_chain))

        report = {
            "transaction_id": tx_id,
            "risk_score": round(score, 6),
            "risk_level": final_risk_level,
            "risk_tier_5": map_five_tier_risk(score),
            "confidence": round(confidence, 4),
            "summary": str(llm_parsed.get("summary", ev1_summary + " " + ev2_summary)),
            "evidence_chain": evidence_chain,
            "root_sha256": root_sha256,
            "counterfactuals": cf_factors,
            "sop_matches": sop_matches,
            "action": action,
            "dsl_rule_draft": dsl_rule,
            "yaml_rule_draft": yaml_rule,
        }

        spans = self._record_span(
            state,
            name="PolicyAgent(DeepSeek)",
            skill_version="policy-deepseek-v1.2",
            t_start=t0,
            status=status,
            input_obj={"TransactionID": tx_id, "initial_route": route_decision(score), "allowed_ids_cnt": len(allowed_ids)},
            output_obj={"risk_level": final_risk_level, "action": action, "confidence": round(confidence, 4)},
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
        return {
            "policy_report": report,
            "budget_steps": state.get("budget_steps", 0) + 1,
            "total_prompt_tokens": state.get("total_prompt_tokens", 0) + (prompt_tokens or 0),
            "total_completion_tokens": state.get("total_completion_tokens", 0) + (completion_tokens or 0),
            "trace_spans": spans,
        }

    def _harness_node(self, state: InvestigationState) -> dict[str, Any]:
        t0 = time.perf_counter()
        report = state["policy_report"]
        gc_ctx = state["graph_context"]
        elapsed = time.perf_counter() - state["workflow_start_perf"]
        steps = state.get("budget_steps", 0) + 1

        citation_check = validate_evidence_citations(report, gc_ctx)
        budget_ok = (steps <= 6) and (elapsed <= 30.0)
        cypher_checks = gc_ctx.get("cypher_guard_checks", [])
        cypher_ok = all(c.get("allowed", False) for c in cypher_checks)

        harness_res = {
            "cypher_guard_passed": cypher_ok,
            "budget_guard_passed": budget_ok,
            "steps_used": steps,
            "elapsed_sec": round(elapsed, 4),
            "citation_check": citation_check,
            "needs_manual_review": (not citation_check["passed"]) or (not budget_ok),
        }
        spans = self._record_span(
            state,
            name="HarnessGuard",
            skill_version="harness-v1.0",
            t_start=t0,
            status="PASS" if (citation_check["passed"] and budget_ok and cypher_ok) else "FLAGGED",
            input_obj={"cited_ids_count": len(citation_check["cited_ids"])},
            output_obj={
                "citation_passed": citation_check["passed"],
                "hallucinated_ids": citation_check["hallucinated_ids"],
                "budget_ok": budget_ok,
            },
            prompt_tokens=None,
            completion_tokens=None,
        )
        return {
            "harness_report": harness_res,
            "budget_steps": steps,
            "trace_spans": spans,
        }

    def _build_graph(self):
        sg = StateGraph(InvestigationState)
        sg.add_node("triage", self._triage_node)
        sg.add_node("graph_trace", self._graph_trace_node)
        sg.add_node("explain", self._explain_node)
        sg.add_node("policy", self._policy_node)
        sg.add_node("harness", self._harness_node)

        sg.set_entry_point("triage")
        sg.add_edge("triage", "graph_trace")
        sg.add_edge("graph_trace", "explain")
        sg.add_edge("explain", "policy")
        sg.add_edge("policy", "harness")
        sg.add_edge("harness", END)
        return sg.compile()

    def investigate(self, tx_row: dict[str, Any] | pd.Series, risk_score: float) -> dict[str, Any]:
        tx_dict = tx_row.to_dict() if isinstance(tx_row, pd.Series) else dict(tx_row)
        route = route_decision(risk_score)
        if route == "PASS":
            return {
                "transaction_id": int(tx_dict["TransactionID"]),
                "risk_score": round(float(risk_score), 6),
                "initial_route": "PASS",
                "risk_tier_5": map_five_tier_risk(risk_score),
                "investigated": False,
                "action": "ALLOW",
                "latency_ms": 0.0,
                "trace_spans": [],
            }

        t0 = time.perf_counter()
        init_state: InvestigationState = {
            "transaction": tx_dict,
            "risk_score": float(risk_score),
            "initial_route": route,
            "risk_tier_5": map_five_tier_risk(risk_score),
            "workflow_start_perf": t0,
            "budget_steps": 0,
            "trace_spans": [],
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
        }
        final_state = self.app.invoke(init_state)
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "transaction_id": int(tx_dict["TransactionID"]),
            "risk_score": round(float(risk_score), 6),
            "initial_route": route,
            "risk_tier_5": map_five_tier_risk(risk_score),
            "investigated": True,
            "latency_ms": total_ms,
            "prompt_tokens": final_state.get("total_prompt_tokens", 0) or None,
            "completion_tokens": final_state.get("total_completion_tokens", 0) or None,
            "policy_report": final_state["policy_report"],
            "graph_context": final_state["graph_context"],
            "harness_report": final_state["harness_report"],
            "trace_spans": final_state["trace_spans"],
        }
