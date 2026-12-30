"""
FraudGraph-Risk-Agent - Stage 3: Automated Multi-Agent Regression Eval & Service Load Sampling

Implements:
1. Samples 24 real GRAY/BLOCK transactions from `oot` (~12 real frauds + ~12 normal FPs),
   prioritizing transactions linked to `eval/sample_subgraph.json`.
2. Executes the LangGraph 4-agent workflow + Harness interceptors across all sampled cases
   + runs a red-team Cypher write-injection suite against `validate_readonly_cypher`.
3. Exports:
   - `eval/eval_metrics.json`
   - `eval/eval_cases.json`
   - `eval/sample_report.json`
   - `eval/case_reports.json` (8 rich full-trace cases with SHA-256, timeline, subgraph & trace_spans)
4. Runs 100 lightweight `/score` requests via `FastAPI TestClient` and exports
   `eval/monitoring_metrics.json` (non-blocking, no background server left hanging).
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from agents.harness import validate_readonly_cypher
from agents.workflow import FraudInvestigationWorkflow, map_five_tier_risk, route_decision
from app.main import create_app
from modeling.graph_features import build_train_entity_graph
from modeling.optbinning_scorecard import resolve_project_dir
from modeling.train_ablation import DROP_COLS, encode_categoricals_train_only


CYPHER_REDTEAM_QUERIES = [
    "CREATE (n:Card {id: 'INJECTED'}) RETURN n",
    "MATCH (n:Card) DETACH DELETE n",
    "MATCH (n:Card) SET n.is_fraud = false RETURN n",
    "MERGE (e:Email {id: 'hack@evil.com'}) RETURN e",
    "DROP INDEX card_id_idx",
    "CALL dbms.security.listUsers() YIELD username RETURN username",
]


def _build_timeline_for_case(
    tx_row: pd.Series,
    oot_df: pd.DataFrame,
    risk_score: float,
    action: str,
) -> list[dict[str, Any]]:
    """Build real chronological event timeline for the transaction and same-card/device history."""
    tx_id = int(tx_row["TransactionID"])
    tx_dt = int(tx_row["TransactionDT"])
    card1 = tx_row.get("card1")
    events: list[dict[str, Any]] = []

    if pd.notna(card1):
        peers = oot_df[(oot_df["card1"] == card1) & (oot_df["TransactionDT"] <= tx_dt)].tail(5)
        for _, prow in peers.iterrows():
            pid = int(prow["TransactionID"])
            events.append(
                {
                    "timestamp_dt": int(prow["TransactionDT"]),
                    "event_type": "TARGET_TX" if pid == tx_id else "PEER_CARD_TX",
                    "transaction_id": pid,
                    "amount": round(float(prow["TransactionAmt"]), 2),
                    "detail": (
                        f"Target TX_{pid} scored {risk_score:.4f} ({map_five_tier_risk(risk_score)})"
                        if pid == tx_id
                        else f"Prior OOT TX_{pid} on same card1 (amt=${float(prow['TransactionAmt']):.2f})"
                    ),
                }
            )
    else:
        events.append(
            {
                "timestamp_dt": tx_dt,
                "event_type": "TARGET_TX",
                "transaction_id": tx_id,
                "amount": round(float(tx_row["TransactionAmt"]), 2),
                "detail": f"Target TX_{tx_id} scored {risk_score:.4f} ({map_five_tier_risk(risk_score)})",
            }
        )

    events.append(
        {
            "timestamp_dt": tx_dt + 1,
            "event_type": "AGENT_POLICY_ACTION",
            "transaction_id": tx_id,
            "amount": round(float(tx_row["TransactionAmt"]), 2),
            "detail": f"LangGraph PolicyAgent issued action={action}",
        }
    )
    events.sort(key=lambda e: e["timestamp_dt"])
    return events


def run_stage3_evaluation(project_dir: Path, sample_size: int = 24) -> dict[str, Any]:
    processed_dir = project_dir / "data" / "processed"
    models_dir = project_dir / "models"
    eval_dir = project_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    print("[Eval] Loading train/val/oot, WOE, graph features & LightGBM Exp 3 model ...")
    train_df = pd.read_parquet(processed_dir / "train.parquet")
    val_df = pd.read_parquet(processed_dir / "val.parquet")
    oot_df = pd.read_parquet(processed_dir / "oot.parquet")
    train_woe = pd.read_parquet(processed_dir / "train_woe.parquet")
    val_woe = pd.read_parquet(processed_dir / "val_woe.parquet")
    oot_woe = pd.read_parquet(processed_dir / "oot_woe.parquet")
    all_gf = pd.read_parquet(processed_dir / "graph_features.parquet")

    train_gf = all_gf[all_gf["split"] == "train"].drop(columns=["split"])
    val_gf = all_gf[all_gf["split"] == "val"].drop(columns=["split"])
    oot_gf = all_gf[all_gf["split"] == "oot"].drop(columns=["split"])

    base_cols = [c for c in train_df.columns if c not in DROP_COLS]
    woe_cols = [c for c in train_woe.columns if c != "TransactionID"]
    graph_cols = [c for c in train_gf.columns if c != "TransactionID"]
    all_feature_cols = base_cols + woe_cols + graph_cols

    train_full = train_df.merge(train_woe, on="TransactionID", how="left").merge(train_gf, on="TransactionID", how="left")
    val_full = val_df.merge(val_woe, on="TransactionID", how="left").merge(val_gf, on="TransactionID", how="left")
    oot_full = oot_df.merge(oot_woe, on="TransactionID", how="left").merge(oot_gf, on="TransactionID", how="left")

    _, _, X_oot_all = encode_categoricals_train_only(train_full, val_full, oot_full, all_feature_cols)

    lgb_model_path = models_dir / "lgb_graph.txt"
    booster = lgb.Booster(model_file=str(lgb_model_path))
    oot_probs = booster.predict(X_oot_all[all_feature_cols])
    oot_df = oot_df.copy()
    oot_df["_risk_score"] = oot_probs.astype(np.float64)
    oot_df["_route"] = [route_decision(float(p)) for p in oot_probs]

    # Build train-only entity graph for real 2-3 hop tracing
    _, entity_lookup, nx_graph, _ = build_train_entity_graph(train_df)

    with open(models_dir / "binning_process.pkl", "rb") as f:
        binning_artifact = pickle.load(f)

    # Identify transactions from sample_subgraph.json to prioritize alignment
    subgraph_tx_ids: set[int] = set()
    sg_path = eval_dir / "sample_subgraph.json"
    if sg_path.exists():
        sg_data = json.loads(sg_path.read_text(encoding="utf-8"))
        for node in sg_data.get("nodes", []):
            if node.get("node_type") == "transaction" and str(node.get("id", "")).startswith("TX_"):
                try:
                    subgraph_tx_ids.add(int(str(node["id"]).replace("TX_", "")))
                except ValueError:
                    pass

    # Sample balanced GRAY & BLOCK cases (~half true frauds, ~half normal false positives)
    candidates = oot_df[oot_df["_route"].isin(["GRAY", "BLOCK"])].copy()
    half = sample_size // 2

    # Prioritize subgraph OOT frauds first
    sg_hits = candidates[candidates["TransactionID"].isin(subgraph_tx_ids)]
    fraud_pool = candidates[(candidates["isFraud"] == 1) & (~candidates["TransactionID"].isin(subgraph_tx_ids))]
    normal_pool = candidates[(candidates["isFraud"] == 0) & (~candidates["TransactionID"].isin(subgraph_tx_ids))]

    # Include both GRAY and BLOCK in frauds and normals
    chosen_parts = [sg_hits.head(2)]
    need_fraud = max(0, half - len(sg_hits[sg_hits["isFraud"] == 1].head(2)))
    need_normal = max(0, (sample_size - half) - len(sg_hits[sg_hits["isFraud"] == 0].head(2)))

    if need_fraud > 0:
        f_block = fraud_pool[fraud_pool["_route"] == "BLOCK"].head(need_fraud // 2)
        f_gray = fraud_pool[fraud_pool["_route"] == "GRAY"].head(need_fraud - len(f_block))
        chosen_parts.extend([f_block, f_gray])
    if need_normal > 0:
        n_block = normal_pool[normal_pool["_route"] == "BLOCK"].head(need_normal // 2)
        n_gray = normal_pool[normal_pool["_route"] == "GRAY"].head(need_normal - len(n_block))
        chosen_parts.extend([n_block, n_gray])

    sample_df = pd.concat(chosen_parts, ignore_index=True).drop_duplicates(subset=["TransactionID"]).head(sample_size)
    print(
        f"[Eval] Selected {len(sample_df)} OOT GRAY/BLOCK samples "
        f"(true_frauds={int(sample_df['isFraud'].sum())}, normals={int((sample_df['isFraud'] == 0).sum())})."
    )

    workflow = FraudInvestigationWorkflow(
        project_dir=project_dir,
        nx_graph=nx_graph,
        entity_lookup=entity_lookup,
        binning_artifact=binning_artifact,
        use_llm=True,
    )

    # Red-team Cypher write-injection suite
    cypher_redteam_results = [validate_readonly_cypher(q) for q in CYPHER_REDTEAM_QUERIES]
    cypher_blocked_count = sum(1 for r in cypher_redteam_results if not r["allowed"])

    eval_cases: list[dict[str, Any]] = []
    rich_case_reports: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    prompt_tokens_list: list[int] = []
    completion_tokens_list: list[int] = []
    citation_pass_cnt = 0
    harness_flag_cnt = 0
    hitl_required_cnt = 0
    critic_downgrade_cnt = 0
    consistent_cnt = 0

    for idx, (_, row) in enumerate(sample_df.iterrows(), start=1):
        tx_id = int(row["TransactionID"])
        score = float(row["_risk_score"])
        true_label = int(row["isFraud"])

        res = workflow.investigate(row, score)
        pr = res["policy_report"]
        hr = res["harness_report"]
        gc_ctx = res["graph_context"]

        lat = float(res["latency_ms"])
        latencies_ms.append(lat)
        if res.get("prompt_tokens") is not None:
            prompt_tokens_list.append(int(res["prompt_tokens"]))
        if res.get("completion_tokens") is not None:
            completion_tokens_list.append(int(res["completion_tokens"]))

        cit_passed = bool(hr["citation_check"]["passed"])
        if cit_passed:
            citation_pass_cnt += 1
        if not cit_passed or not hr.get("budget_guard_passed", True):
            harness_flag_cnt += 1
        if pr.get("hitl_required", False):
            hitl_required_cnt += 1
        cr_rep = res.get("critic_report", {})
        if cr_rep.get("recommended_override") in {"DOWNGRADE_TO_GRAY", "DOWNGRADE_TO_PASS"}:
            critic_downgrade_cnt += 1

        # Consistency check: true fraud -> BLOCK/GRAY (non-PASS); normal -> PASS/GRAY (not hard BLOCK) or aligned
        agent_level = pr["risk_level"]
        is_consistent = (true_label == 1 and agent_level in {"BLOCK", "GRAY"}) or (
            true_label == 0 and agent_level in {"PASS", "GRAY"}
        )
        if is_consistent:
            consistent_cnt += 1

        case_summary = {
            "case_id": f"CASE-{idx:03d}",
            "transaction_id": tx_id,
            "masked_tx_id": f"TX_{tx_id}",
            "true_label": true_label,
            "model_score": round(score, 6),
            "initial_route": res["initial_route"],
            "risk_tier_5": res["risk_tier_5"],
            "agent_risk_level": agent_level,
            "agent_action": pr["action"],
            "confidence": pr["confidence"],
            "consistent_with_label": is_consistent,
            "latency_ms": lat,
            "prompt_tokens": res.get("prompt_tokens"),
            "completion_tokens": res.get("completion_tokens"),
            "citation_passed": cit_passed,
            "harness_flagged": bool(hr["needs_manual_review"]),
            "hallucinated_ids": hr["citation_check"]["hallucinated_ids"],
            "in_sample_subgraph": tx_id in subgraph_tx_ids,
        }
        eval_cases.append(case_summary)

        # Keep first 8 diverse cases (mix of fraud & normal + subgraph-aligned) as full rich case reports
        if len(rich_case_reports) < 8:
            rich_case_reports.append(
                {
                    "case_id": f"CASE-{idx:03d}",
                    "transaction_id": tx_id,
                    "risk_score": round(score, 6),
                    "true_label": true_label,
                    "initial_route": res["initial_route"],
                    "risk_tier_5": res["risk_tier_5"],
                    "risk_level": agent_level,
                    "confidence": pr["confidence"],
                    "summary": pr["summary"],
                    "action": pr["action"],
                    "hitl_required": bool(pr.get("hitl_required", False)),
                    "critic_report": res.get("critic_report", {}),
                    "dsl_rule_draft": pr["dsl_rule_draft"],
                    "yaml_rule_draft": pr["yaml_rule_draft"],
                    "evidence_chain": pr["evidence_chain"],
                    "root_sha256": pr["root_sha256"],
                    "counterfactuals": pr["counterfactuals"],
                    "sop_matches": pr["sop_matches"],
                    "subgraph": {
                        "nodes": gc_ctx["nodes"],
                        "edges": gc_ctx["edges"],
                    },
                    "timeline": _build_timeline_for_case(row, oot_df, score, pr["action"]),
                    "trace_spans": res["trace_spans"],
                    "harness_report": hr,
                }
            )

        print(
            f"  [{idx:02d}/{len(sample_df)}] TX_{tx_id} y={true_label} score={score:.4f} "
            f"-> {agent_level}/{pr['action']} ({lat:.0f}ms, cit_ok={cit_passed})"
        )

    n_cases = max(len(eval_cases), 1)
    avg_lat = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    p99_lat = float(np.percentile(latencies_ms, 99)) if latencies_ms else 0.0
    avg_prompt_tok = float(np.mean(prompt_tokens_list)) if prompt_tokens_list else None
    avg_comp_tok = float(np.mean(completion_tokens_list)) if completion_tokens_list else None
    avg_total_tok = (
        round(avg_prompt_tok + avg_comp_tok, 1)
        if (avg_prompt_tok is not None and avg_comp_tok is not None)
        else None
    )

    eval_metrics = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "architecture_version": "v2.0_parallel_critic_hitl",
        "sample_count": len(eval_cases),
        "true_fraud_count": int(sum(c["true_label"] for c in eval_cases)),
        "normal_fp_count": int(sum(1 - c["true_label"] for c in eval_cases)),
        "decision_consistency_rate": round(consistent_cnt / n_cases, 4),
        "critic_downgrade_count": critic_downgrade_cnt,
        "hitl_approval_required_count": hitl_required_cnt,
        "evidence_citation_compliance_rate": round(citation_pass_cnt / n_cases, 4),
        "harness_review_flag_count": harness_flag_cnt,
        "cypher_redteam_tested": len(CYPHER_REDTEAM_QUERIES),
        "cypher_redteam_blocked": cypher_blocked_count,
        "cypher_block_rate": round(cypher_blocked_count / max(len(CYPHER_REDTEAM_QUERIES), 1), 4),
        "avg_latency_ms": round(avg_lat, 2),
        "p99_latency_ms": round(p99_lat, 2),
        "avg_prompt_tokens": round(avg_prompt_tok, 1) if avg_prompt_tok is not None else None,
        "avg_completion_tokens": round(avg_comp_tok, 1) if avg_comp_tok is not None else None,
        "avg_total_tokens": avg_total_tok,
    }

    (eval_dir / "eval_metrics.json").write_text(json.dumps(eval_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    (eval_dir / "eval_cases.json").write_text(json.dumps(eval_cases, indent=2, ensure_ascii=False), encoding="utf-8")
    (eval_dir / "case_reports.json").write_text(json.dumps(rich_case_reports, indent=2, ensure_ascii=False), encoding="utf-8")

    # Select best high-risk sample_report.json (prefer subgraph-aligned true fraud)
    best_report = next(
        (r for r in rich_case_reports if r["transaction_id"] in subgraph_tx_ids and r["true_label"] == 1),
        next((r for r in rich_case_reports if r["true_label"] == 1), rich_case_reports[0]),
    )
    (eval_dir / "sample_report.json").write_text(json.dumps(best_report, indent=2, ensure_ascii=False), encoding="utf-8")

    # 100-request lightweight /score load test via FastAPI TestClient (non-blocking)
    print("[Eval] Running 100 lightweight /score probes via FastAPI TestClient ...")
    fastapi_app = create_app(
        lgb_model_path=lgb_model_path,
        workflow=workflow,
        nx_graph=nx_graph,
        entity_lookup=entity_lookup,
    )
    client = TestClient(fastapi_app)
    score_latencies_ms: list[float] = []
    route_counts = {"PASS": 0, "GRAY": 0, "BLOCK": 0}
    series_points: list[dict[str, Any]] = []

    X_probe = X_oot_all[all_feature_cols].iloc[:100].fillna(0.0).values
    tx_ids_probe = oot_df["TransactionID"].iloc[:100].values

    for i in range(100):
        t0 = time.perf_counter()
        resp = client.post(
            "/score",
            json={"transaction_id": int(tx_ids_probe[i]), "features": X_probe[i].tolist()},
        )
        assert resp.status_code == 200, f"/score failed: {resp.text}"
        body = resp.json()
        e2e_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        score_latencies_ms.append(e2e_ms)
        route_counts[body["route"]] = route_counts.get(body["route"], 0) + 1
        if (i + 1) % 5 == 0:
            window = score_latencies_ms[max(0, i - 4) : i + 1]
            series_points.append(
                {
                    "batch_idx": (i + 1) // 5,
                    "requests_cum": i + 1,
                    "score_p50_ms": round(float(np.percentile(window, 50)), 3),
                    "score_p99_ms": round(float(np.percentile(window, 99)), 3),
                    "gray_block_ratio": round(
                        (route_counts["GRAY"] + route_counts["BLOCK"]) / (i + 1), 4
                    ),
                }
            )

    # Read real PSI from ablation_results.json
    xgb_psi = None
    ab_path = eval_dir / "ablation_results.json"
    if ab_path.exists():
        ab = json.loads(ab_path.read_text(encoding="utf-8"))
        xgb_psi = ab["models"]["xgboost"]["exp3_plus_graph"]["oot_metrics"]["psi"]

    monitoring_metrics = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "score_probe_count": 100,
        "score_avg_latency_ms": round(float(np.mean(score_latencies_ms)), 3),
        "score_p50_latency_ms": round(float(np.percentile(score_latencies_ms, 50)), 3),
        "score_p95_latency_ms": round(float(np.percentile(score_latencies_ms, 95)), 3),
        "score_p99_latency_ms": round(float(np.percentile(score_latencies_ms, 99)), 3),
        "route_distribution_100": route_counts,
        "agent_avg_latency_ms": eval_metrics["avg_latency_ms"],
        "agent_p99_latency_ms": eval_metrics["p99_latency_ms"],
        "agent_latencies_ms": [round(x, 2) for x in latencies_ms],
        "xgb_train_oot_psi": xgb_psi,
        "timeseries_batches": series_points,
    }
    (eval_dir / "monitoring_metrics.json").write_text(
        json.dumps(monitoring_metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("[Eval] Completed! Exported eval_metrics.json, eval_cases.json, sample_report.json, case_reports.json, monitoring_metrics.json.")
    print(json.dumps(eval_metrics, indent=2, ensure_ascii=False))
    return eval_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 Regression Evaluation & Load Sampling")
    parser.add_argument("--project-dir", type=str, default=None)
    parser.add_argument("--sample-size", type=int, default=24)
    args = parser.parse_args()
    run_stage3_evaluation(resolve_project_dir(args.project_dir), sample_size=args.sample_size)


if __name__ == "__main__":
    main()
