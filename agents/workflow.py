"""
FraudGraph-Risk-Agent v2.0 - A4 (Parallel Investigation + Critic) & A5 (Policy + HITL)

Upgraded from v1.0 serial pipeline to Anthropic + Unit21 production standard:
1. Supervisor / TriageAgent: classifies alert & dynamically dispatches investigators.
2. Parallel Fan-Out (Context Isolation):
   - GraphInvestigator  : 2-3 hop entity trace + Harness-validated read-only MCP Cypher
   - BehaviorProfiler   : OptBinning counterfactuals + EXCULPATORY loyalty/clean-history signals
   - WikiSOPAgent       : Unified WikiRAG retrieval (fraud SOPs + SOP-014 FP exemptions)
3. CriticAgent (Devil's Advocate / Evaluator-Optimizer):
   - Explicitly challenges model high-score anchoring bias by surfacing exculpatory FP evidence
   - Runs Harness hard guards (zero-hallucination entity ID check + Cypher whitelist + budget)
4. Policy & HITL Agent (A5):
   - Synthesizes BOTH Prosecutor evidence AND Critic defense brief into calibrated verdict,
     SHA-256 evidence chain + root_sha256, YAML/DSL rule drafts, and HITL interrupt flag.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypedDict

import networkx as nx
import numpy as np
import pandas as pd
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

from agents.harness import validate_evidence_citations
from agents.mcp_client import Neo4jMCPCypherClient
from knowledge_base.build_kb import get_deepseek_api_key
from knowledge_base.wiki_store import init_wiki_store, retrieve_wiki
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


class FraudInvestigationWorkflow:
    """v2.0 LangGraph Parallel Fan-Out + Critic (Evaluator-Optimizer) + Policy/HITL Workflow."""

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

        init_wiki_store(project_dir)

        if use_llm:
            api_key = get_deepseek_api_key()
            if not api_key:
                raise RuntimeError(
                    "DEEPSEEK_API_KEY (or Colab Secret `deepseek`) is required for Critic/Policy LLM calls."
                )
            self.llm = ChatOpenAI(
                model=os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"),
                api_key=api_key,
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

    def _supervisor_triage_node(self, state: InvestigationState) -> dict[str, Any]:
        t0 = time.perf_counter()
        tx = state["transaction"]
        score = float(state["risk_score"])
        tx_id = int(tx["TransactionID"])
        amt = float(tx.get("TransactionAmt", 0.0))

        entities = [
            prefix
            for prefix, col in ENTITY_CONFIG
            if tx.get(col) is not None and not pd.isna(tx.get(col)) and str(tx.get(col)).strip() != ""
        ]
        plan = {
            "transaction_id": tx_id,
            "tx_node_id": f"TX_{tx_id}",
            "risk_score": round(score, 6),
            "initial_route": route_decision(score),
            "risk_tier_5": map_five_tier_risk(score),
            "transaction_amt": round(amt, 2),
            "dispatched_workers_parallel": ["GraphInvestigator", "BehaviorProfiler", "WikiSOPAgent"],
            "dimensions_to_trace": entities,
            "trace_hops": 3 if score >= BLOCK_THRESHOLD else 2,
        }
        span = self._make_span(
            state["workflow_start_perf"],
            "Supervisor(Triage)",
            "supervisor-v2.0",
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

    def _run_graph_investigator(self, tx: dict[str, Any], score: float, hops: int, wf_start: float) -> tuple[dict[str, Any], dict[str, Any]]:
        t0 = time.perf_counter()
        tx_id = int(tx["TransactionID"])
        tx_node_id = f"TX_{tx_id}"

        seed_raw_nodes: list[str] = []
        for prefix, col in ENTITY_CONFIG:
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
                "amount": round(float(tx.get("TransactionAmt", 0.0)), 2),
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
            "graph-investigator-v2.0",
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
        cf = get_counterfactual_explanation(tx, self.binning_artifact, top_k=5)
        amt = float(tx.get("TransactionAmt", 0.0))
        uid_cnt = int(tx.get("uid_card_addr_tx_cnt", 0) or 0)
        uid_mean = float(tx.get("uid_card_addr_amt_mean", amt) or amt)
        amt_ratio = round(amt / max(uid_mean, 1.0), 3)

        # Explicit exculpatory signals to help Critic challenge false positives!
        exculpatory_flags: list[str] = []
        if uid_cnt >= 3:
            exculpatory_flags.append(f"Returning customer entity with {uid_cnt} prior train transactions")
        if 0.4 <= amt_ratio <= 2.2:
            exculpatory_flags.append(f"TransactionAmt (${amt:.2f}) aligns with historical mean (${uid_mean:.2f}, ratio={amt_ratio}x)")
        if str(tx.get("P_emaildomain", "")).lower() in {"gmail.com", "yahoo.com", "icloud.com", "hotmail.com"}:
            exculpatory_flags.append(f"Mainstream email domain ({tx.get('P_emaildomain')})")
        if amt <= 150.0:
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
            "behavior-profiler-v2.0",
            t0,
            "OK",
            {"TransactionID": int(tx["TransactionID"]), "TransactionAmt": round(amt, 2)},
            {
                "top_risk_features": [f["feature"] for f in cf.get("top_k_risk_factors", [])[:3]],
                "exculpatory_signals_count": len(exculpatory_flags),
            },
        )
        return cf, profile, span

    def _run_wiki_sop_agent(self, tx: dict[str, Any], wf_start: float) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        t0 = time.perf_counter()
        email_dom = str(tx.get("P_emaildomain", "") or "")
        dev_type = str(tx.get("DeviceType", "") or "")
        amt = float(tx.get("TransactionAmt", 0.0))
        uid_cnt = int(tx.get("uid_card_addr_tx_cnt", 0) or 0)
        q = f"fraud SOP email {email_dom} device {dev_type} amount {amt:.2f} uid_tx_cnt {uid_cnt} false positive loyal customer"
        hits = retrieve_wiki(q, category="sops", top_k=3, project_dir=self.project_dir)
        span = self._make_span(
            wf_start,
            "WikiSOPAgent(Parallel)",
            "wikirag-sop-v2.0",
            t0,
            "OK",
            {"query": q},
            {"matched_sops": [h["sop_id"] for h in hits]},
        )
        return hits, span

    def _parallel_investigate_node(self, state: InvestigationState) -> dict[str, Any]:
        """Fan-Out: runs GraphInvestigator, BehaviorProfiler, and WikiSOPAgent concurrently."""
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
        """
        Devil's Advocate / Critic Agent (Evaluator-Optimizer):
        Explicitly evaluates false-positive exemption criteria to break high-score anchoring bias.
        """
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
                f"Louvain community fraud rate ({gc_ctx['max_community_fraud_rate']:.3f}) is near baseline (~0.035)"
            )

        aggravating: list[str] = []
        if score >= 0.85:
            aggravating.append(f"Very high model probability ({score:.4f})")
        if gc_ctx.get("direct_entity_max_fraud_rate", 0.0) >= 0.15:
            aggravating.append(f"Direct entity has elevated train fraud rate ({gc_ctx['direct_entity_max_fraud_rate']:.3f})")
        if gc_ctx.get("max_community_fraud_rate", 0.0) >= 0.08:
            aggravating.append(f"High-risk Louvain community ({gc_ctx['max_community_fraud_rate']:.3f} >= 0.08)")
        if b_prof.get("uid_card_addr_tx_cnt", 0) == 0 and b_prof.get("transaction_amt_usd", 0.0) >= 200.0:
            aggravating.append("Cold-start entity with elevated amount (>= $200)")

        prompt_tok, comp_tok = None, None
        critic_parsed: dict[str, Any] = {}
        if self.llm is not None:
            sys_prompt = (
                "You are the Critic / False-Positive Protection Officer on a Fraud Investigation Team. "
                "Your job is to CHALLENGE high model scores to prevent blocking legitimate customers (FPR <= 2% SLA). "
                "Weigh EXCULPATORY evidence vs AGGRAVATING evidence objectively. "
                "Important: in GRAY/BLOCK queues, ~50% of borderline alerts (especially scores 0.35-0.82 with clean entity history "
                "and no high-fraud direct entities) are FALSE POSITIVES. "
                "Return ONLY JSON with keys: "
                "fp_likelihood (float 0.0-1.0), recommended_override (KEEP_BLOCK | DOWNGRADE_TO_GRAY | DOWNGRADE_TO_PASS), "
                "defense_argument (concise string citing only provided signals)."
            )
            payload = {
                "model_score": round(score, 4),
                "initial_route": state["initial_route"],
                "exculpatory_evidence": exculpatory,
                "aggravating_evidence": aggravating,
                "top_risk_features": [
                    {"feature": f["feature"], "lift": f["risk_lift_vs_base"], "bin_fr": f["current_bin_fraud_rate"]}
                    for f in cf_top
                ],
            }
            ai_msg = self.llm.invoke([("system", sys_prompt), ("human", json.dumps(payload, ensure_ascii=False))])
            prompt_tok, comp_tok = _extract_token_usage(ai_msg)
            critic_parsed = _parse_llm_json(str(ai_msg.content))

        # Deterministic calibration fallback if LLM omits fields
        default_fp = min(0.9, max(0.05, 0.2 * len(exculpatory) - 0.25 * len(aggravating) + (0.35 if score < 0.78 else 0.0)))
        fp_likelihood = float(critic_parsed.get("fp_likelihood", default_fp))
        rec_override = str(
            critic_parsed.get(
                "recommended_override",
                "DOWNGRADE_TO_GRAY" if (score < 0.85 and fp_likelihood >= 0.55) else "KEEP_BLOCK",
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
            "critic-challenger-v2.0",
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
            "trace_spans": [*state.get("trace_spans", []), span],
        }

    def _policy_and_harness_node(self, state: InvestigationState) -> dict[str, Any]:
        """A5: Synthesizes Prosecutor + Critic into final verdict, rules, SHA-256 & Harness verification."""
        t0 = time.perf_counter()
        tx = state["transaction"]
        tx_id = int(tx["TransactionID"])
        score = float(state["risk_score"])
        gc_ctx = state["graph_context"]
        cf_factors = state["counterfactuals"].get("top_k_risk_factors", [])
        sop_matches = state["sop_matches"]
        critic = state["critic_report"]
        allowed_ids = gc_ctx.get("allowed_entity_ids", [])

        prompt_tok, comp_tok = None, None
        llm_parsed: dict[str, Any] = {}
        if self.llm is not None:
            sys_prompt = (
                "You are the Policy & Rule Decision Agent synthesizing Prosecutor findings and Critic defense arguments. "
                "If the Critic identifies strong false-positive evidence (fp_likelihood >= 0.55) and direct graph entities are clean, "
                "prefer GRAY (STEP_UP_CHALLENGE) or PASS over hard BLOCK to protect normal users. "
                "Confirm BLOCK only when aggravating risk signals (high score >= 0.85, high-risk community/entity, or multiple severe WOE lifts) outweigh defense. "
                "CRITICAL: ONLY cite entity/tx IDs present in ALLOWED_IDS. "
                "Return ONLY JSON with keys: risk_level (PASS|GRAY|BLOCK), confidence (0-1), summary, "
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
            ai_msg = self.llm.invoke([("system", sys_prompt), ("human", json.dumps(payload, ensure_ascii=False))])
            prompt_tok, comp_tok = _extract_token_usage(ai_msg)
            llm_parsed = _parse_llm_json(str(ai_msg.content))

        # Calibrated fallback
        if critic["recommended_override"] == "DOWNGRADE_TO_PASS" and score < 0.65:
            default_rl = "PASS"
        elif critic["recommended_override"] == "DOWNGRADE_TO_GRAY" and score < 0.88:
            default_rl = "GRAY"
        else:
            default_rl = route_decision(score)

        final_rl = str(llm_parsed.get("risk_level", default_rl)).upper()
        if final_rl not in {"PASS", "GRAY", "BLOCK"}:
            final_rl = default_rl

        default_action = (
            "BLOCK_AND_PROPAGATE"
            if final_rl == "BLOCK"
            else ("STEP_UP_CHALLENGE" if final_rl == "GRAY" else "ALLOW")
        )
        action = str(llm_parsed.get("action", default_action))
        confidence = float(llm_parsed.get("confidence", min(0.97, max(0.58, abs(score - 0.5) * 1.5 + 0.55))))

        top_feat = cf_factors[0]["feature"] if cf_factors else "TransactionAmt"
        top_bin = cf_factors[0]["current_bin"] if cf_factors else "high_risk_bin"
        dsl_rule = str(
            llm_parsed.get(
                "dsl_rule_draft",
                f"IF risk_score >= {0.75 if final_rl == 'BLOCK' else 0.35} "
                f"AND graph_tx_max_community_fraud_rate >= 0.08 AND {top_feat} IN '{top_bin}' THEN {action}",
            )
        )
        yaml_rule = str(
            llm_parsed.get(
                "yaml_rule_draft",
                (
                    f"rule_id: FG_V2_{tx_id}\n"
                    f"trigger:\n"
                    f"  model_score_gte: {0.75 if final_rl == 'BLOCK' else 0.35}\n"
                    f"  community_fraud_rate_gte: 0.08\n"
                    f"  primary_feature: {top_feat}\n"
                    f"action: {action}\n"
                    f"hitl_approval_required: {str(final_rl == 'BLOCK').lower()}"
                ),
            )
        )

        now_iso = datetime.now(timezone.utc).isoformat()
        tx_dt = int(tx.get("TransactionDT", 0))
        cited_nbrs = gc_ctx["high_risk_neighbor_ids"][:3] or gc_ctx["allowed_entity_ids"][1:3]

        ev1 = (
            f"TX_{tx_id} scored {score:.4f} ({map_five_tier_risk(score)}); "
            f"top risk feature {top_feat} in {top_bin} (bin_fr={cf_factors[0]['current_bin_fraud_rate']:.4f})."
            if cf_factors
            else f"TX_{tx_id} scored {score:.4f}."
        )
        ev2 = (
            f"TX_{tx_id} 2-hop trace: {gc_ctx['node_count']} nodes / {gc_ctx['edge_count']} edges; "
            f"max_comm_fr={gc_ctx['max_community_fraud_rate']:.4f}; direct_ent_fr={gc_ctx['direct_entity_max_fraud_rate']:.4f}; "
            f"entities={', '.join(cited_nbrs)}."
        )
        ev3 = (
            f"Critic FP likelihood={critic['fp_likelihood']:.2f} ({critic['recommended_override']}): "
            f"{critic['defense_argument'][:180]}"
        )
        evidence_chain = [
            {
                "evidence_id": f"EV-{tx_id}-MODEL",
                "source": "BehaviorProfiler+OptBinning",
                "confidence": round(min(0.99, max(0.60, score)), 4),
                "first_seen": f"DT+{tx_dt}s",
                "last_seen": now_iso,
                "summary": ev1,
                "sha256": _sha256_str(f"Model|{tx_id}|{ev1}"),
            },
            {
                "evidence_id": f"EV-{tx_id}-GRAPH",
                "source": "GraphInvestigator(MCP)",
                "confidence": round(min(0.95, 0.55 + gc_ctx["max_community_fraud_rate"] * 2.0), 4),
                "first_seen": f"DT+{tx_dt}s",
                "last_seen": now_iso,
                "summary": ev2,
                "sha256": _sha256_str(f"Graph|{tx_id}|{ev2}"),
            },
            {
                "evidence_id": f"EV-{tx_id}-CRITIC",
                "source": "Critic(FalsePositiveGuard)",
                "confidence": round(max(0.50, 1.0 - abs(0.5 - critic["fp_likelihood"])), 4),
                "first_seen": "Critic-v2.0",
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
                    "first_seen": "Wiki-v2.0",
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
            "risk_tier_5": map_five_tier_risk(score),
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

        # Immediate Harness verification on synthesized report
        t_h = time.perf_counter()
        elapsed = t_h - state["workflow_start_perf"]
        steps = state.get("budget_steps", 0) + 2
        citation_check = validate_evidence_citations(report, gc_ctx)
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
            "policy-hitl-v2.0",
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
            "harness-v2.0",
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
            "trace_spans": [*state.get("trace_spans", []), sp_policy, sp_harness],
        }

    def _build_graph(self):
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
            "critic_report": final_state["critic_report"],
            "graph_context": final_state["graph_context"],
            "harness_report": final_state["harness_report"],
            "trace_spans": final_state["trace_spans"],
        }
