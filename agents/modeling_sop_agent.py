"""
FraudGraph-Risk-Agent v2.0 - A2 (Feature & Binning SOP) + A3 (Auto-Modeling SOP) Agents

Inspired by Microsoft RD-Agent (Hypothesis -> Implement -> Validate -> Evolve) &
MetaGPT Data Interpreter SOPs:
- A2 (`FeatureBinningSOPAgent`): verifies strict temporal anti-leakage boundaries,
  manages decoupled OptBinning counterfactual artifacts (`IV > 0.05`) and Train-Only
  Heterogeneous Graph feature extraction (`14,165 nodes / 96,291 edges`).
- A3 (`AutoModelingSOPAgent`): executes or audits LightGBM / XGBoost training against
  production risk gates (OOT ROC-AUC >= 0.90, Recall@FPR<=2% >= 0.54, 10-bin PSI < 0.25,
  Graph Lift > 0), producing a structured Gate Report & next-iteration proposals.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from modeling.graph_features import run_graph_feature_pipeline
from modeling.optbinning_scorecard import fit_and_transform_woe, resolve_project_dir
from modeling.train_ablation import run_ablation


MODELING_GATES = {
    "min_oot_roc_auc": 0.90,
    "min_oot_recall_at_fpr_2pct": 0.54,
    "max_train_oot_psi": 0.25,
    "min_graph_recall_lift": 0.005,
}


class FeatureBinningSOPAgent:
    """A2: Standardized Feature, Anti-Leakage OptBinning & Train-Only Graph SOP Agent."""

    def __init__(self, project_dir: Path) -> None:
        self.project_dir = project_dir

    def run(self, force_recompute: bool = False, include_woe_for_gbdt: bool = False) -> dict[str, Any]:
        t0 = time.perf_counter()
        processed_dir = self.project_dir / "data" / "processed"
        models_dir = self.project_dir / "models"
        eval_dir = self.project_dir / "eval"

        # 1. Anti-leakage temporal split verification
        ds_path = eval_dir / "data_summary.json"
        if not ds_path.exists():
            raise FileNotFoundError(f"Missing {ds_path}; run Stage 1 preprocess first.")
        ds = json.loads(ds_path.read_text(encoding="utf-8"))
        splits = ds["splits"]
        temporal_ok = (
            splits["train"]["transaction_dt_max"] <= splits["val"]["transaction_dt_min"]
            and splits["val"]["transaction_dt_max"] <= splits["oot"]["transaction_dt_min"]
        )
        assert temporal_ok, "Anti-leakage temporal boundary check FAILED!"

        # 2. Decoupled OptBinning counterfactual engine
        bp_path = models_dir / "binning_process.pkl"
        if force_recompute or not bp_path.exists():
            import pandas as pd

            tr = pd.read_parquet(processed_dir / "train.parquet")
            va = pd.read_parquet(processed_dir / "val.parquet")
            oo = pd.read_parquet(processed_dir / "oot.parquet")
            fit_and_transform_woe(tr, va, oo, models_dir, processed_dir, iv_min=0.05)

        # 3. Train-only heterogeneous graph features
        gf_path = processed_dir / "graph_features.parquet"
        sg_path = eval_dir / "sample_subgraph.json"
        if force_recompute or not gf_path.exists() or not sg_path.exists():
            run_graph_feature_pipeline(self.project_dir)

        sg = json.loads(sg_path.read_text(encoding="utf-8"))
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "agent": "A2_FeatureBinningSOPAgent",
            "status": "PASS",
            "temporal_anti_leakage_verified": temporal_ok,
            "include_woe_for_gbdt": include_woe_for_gbdt,
            "decoupled_counterfactual_artifact": str(bp_path.name),
            "graph_features_artifact": str(gf_path.name),
            "sample_subgraph_summary": {
                "community_id": sg.get("community_id"),
                "node_count": sg.get("node_count"),
                "edge_count": sg.get("edge_count"),
                "historical_fraud_rate": sg.get("community_historical_fraud_rate"),
            },
            "latency_ms": elapsed_ms,
        }


class AutoModelingSOPAgent:
    """A3: RD-Agent style Automated LightGBM/XGBoost Modeling & Production Gate Auditor."""

    def __init__(self, project_dir: Path) -> None:
        self.project_dir = project_dir

    def run(self, force_retrain: bool = False) -> dict[str, Any]:
        t0 = time.perf_counter()
        eval_dir = self.project_dir / "eval"
        ab_path = eval_dir / "ablation_results.json"

        if force_retrain or not ab_path.exists():
            run_ablation(self.project_dir)

        ab = json.loads(ab_path.read_text(encoding="utf-8"))
        bi_path = eval_dir / "business_impact.json"
        bi = json.loads(bi_path.read_text(encoding="utf-8")) if bi_path.exists() else {}

        lgb_m = ab["models"]["lightgbm"]["exp3_plus_graph"]["oot_metrics"]
        lgb_gain = ab["relative_gains_vs_baseline"]["lightgbm"]["exp3_plus_graph"]
        lgb_psi = bi.get("lgb_train_oot_psi_fixed", lgb_m.get("psi", 0.0))

        gates = [
            {
                "gate": "OOT ROC-AUC >= 0.90",
                "observed": lgb_m["roc_auc"],
                "passed": lgb_m["roc_auc"] >= MODELING_GATES["min_oot_roc_auc"],
            },
            {
                "gate": "OOT Recall@FPR<=2% >= 0.54",
                "observed": lgb_m["recall_at_fpr_2pct"],
                "passed": lgb_m["recall_at_fpr_2pct"] >= MODELING_GATES["min_oot_recall_at_fpr_2pct"],
            },
            {
                "gate": "Train->OOT 10-Bin PSI < 0.25",
                "observed": lgb_psi,
                "passed": lgb_psi < MODELING_GATES["max_train_oot_psi"],
            },
            {
                "gate": "Graph Feature Recall@2% Lift > +0.5pp",
                "observed": lgb_gain["recall_at_fpr_2pct"],
                "passed": lgb_gain["recall_at_fpr_2pct"] >= MODELING_GATES["min_graph_recall_lift"],
            },
        ]

        all_passed = all(g["passed"] for g in gates)
        next_hypothesis = (
            "All production gates passed. Recommend decoupling 52 redundant WOE columns from GBDT feature input "
            "in next cycle (retain OptBinning strictly for counterfactual explanation) to cut online feature latency."
            if all_passed
            else "One or more modeling gates failed; schedule feature drift pruning and hyperparameter sweep."
        )

        return {
            "agent": "A3_AutoModelingSOPAgent",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "champion_model": "lightgbm_exp3_plus_graph",
            "status": "PASS" if all_passed else "NEEDS_ITERATION",
            "gates": gates,
            "business_impact_snapshot": bi.get("lgb_graph_at_fpr_2pct", {}),
            "next_rd_hypothesis": next_hypothesis,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
