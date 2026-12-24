"""
FraudGraph-Risk-Agent - Stage 2: Three-Group Ablation Experiments (XGBoost & LightGBM)

Experiments (identical hyperparameters, early stopping on `val`, evaluated on `oot`):
- Exp 1 (Baseline): Raw tabular features + UID statistical features
- Exp 2 (+WOE):     Baseline + OptBinning WOE features
- Exp 3 (+Graph):   Exp 2 + Heterogeneous Graph features

Outputs:
- `models/xgb_graph.json` & `models/lgb_graph.txt`
- `eval/ablation_results.json`
- `eval/score_distribution.json` (50 score bins on OOT for PASS/GRAY/BLOCK simulator)
"""

from __future__ import annotations

import argparse
import gc
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from modeling.graph_features import run_graph_feature_pipeline
from modeling.optbinning_scorecard import (
    compute_psi,
    eval_risk_metrics,
    fit_and_transform_woe,
    resolve_project_dir,
)


DROP_COLS = {"TransactionID", "TransactionDT", "isFraud", "uid_card_addr", "uid_card_email"}

XGB_PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": "auc",
    "learning_rate": 0.05,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 10,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
    "random_state": 42,
    "n_jobs": -1,
    "tree_method": "hist",
    "device": "cuda",
}

LGB_PARAMS = {
    "objective": "binary",
    "metric": "auc",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "max_depth": 8,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "min_child_samples": 50,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
    "force_col_wise": True,
}


def encode_categoricals_train_only(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    oot_df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Encode object/string categorical columns using train-only integer vocabulary."""
    X_train = train_df[feature_cols].copy()
    X_val = val_df[feature_cols].copy()
    X_oot = oot_df[feature_cols].copy()

    cat_cols = X_train.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    for col in cat_cols:
        cats = pd.Series(X_train[col].dropna().unique()).astype(str).tolist()
        mapping = {v: i + 1 for i, v in enumerate(cats)}
        X_train[col] = X_train[col].astype("string").map(mapping).fillna(0).astype(np.int32)
        X_val[col] = X_val[col].astype("string").map(mapping).fillna(0).astype(np.int32)
        X_oot[col] = X_oot[col].astype("string").map(mapping).fillna(0).astype(np.int32)

    return X_train, X_val, X_oot


def train_and_eval_xgb(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    X_oot: pd.DataFrame,
    y_oot: np.ndarray,
    save_path: Path | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    model = xgb.XGBClassifier(
        **XGB_PARAMS,
        n_estimators=1200,
        early_stopping_rounds=50,
    )
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    train_prob = model.predict_proba(X_train)[:, 1]
    val_prob = model.predict_proba(X_val)[:, 1]
    oot_prob = model.predict_proba(X_oot)[:, 1]

    oot_metrics = eval_risk_metrics(y_oot, oot_prob)
    val_metrics = eval_risk_metrics(y_val, val_prob)
    psi = compute_psi(train_prob, oot_prob)

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        model.save_model(str(save_path))

    result = {
        "best_iteration": int(model.best_iteration),
        "feature_count": int(X_train.shape[1]),
        "val_metrics": val_metrics,
        "oot_metrics": {**oot_metrics, "psi": psi},
    }
    return result, oot_prob


def train_and_eval_lgb(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    X_oot: pd.DataFrame,
    y_oot: np.ndarray,
    save_path: Path | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    model = lgb.LGBMClassifier(**LGB_PARAMS, n_estimators=1200)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )
    train_prob = model.predict_proba(X_train)[:, 1]
    val_prob = model.predict_proba(X_val)[:, 1]
    oot_prob = model.predict_proba(X_oot)[:, 1]

    oot_metrics = eval_risk_metrics(y_oot, oot_prob)
    val_metrics = eval_risk_metrics(y_val, val_prob)
    psi = compute_psi(train_prob, oot_prob)

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        model.booster_.save_model(str(save_path))

    result = {
        "best_iteration": int(model.best_iteration_),
        "feature_count": int(X_train.shape[1]),
        "val_metrics": val_metrics,
        "oot_metrics": {**oot_metrics, "psi": psi},
    }
    return result, oot_prob


def build_score_distribution(
    y_oot: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 50,
) -> list[dict[str, Any]]:
    """Bucket OOT probabilities into equal-width bins with real normal/fraud counts."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins_out: list[dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        total = int(mask.sum())
        fraud_cnt = int(y_oot[mask].sum()) if total > 0 else 0
        normal_cnt = total - fraud_cnt
        bins_out.append(
            {
                "bin_index": i,
                "score_min": round(lo, 4),
                "score_max": round(hi, 4),
                "normal_count": normal_cnt,
                "fraud_count": fraud_cnt,
                "total_count": total,
            }
        )
    return bins_out


def format_markdown_table(ablation: dict[str, Any]) -> str:
    lines = [
        "| Model | Experiment | Features | OOT ROC-AUC | OOT PR-AUC | OOT KS | Recall@FPR<=2% | Train->OOT PSI | AUC Gain vs Base |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model_key, label in [("xgboost", "XGBoost"), ("lightgbm", "LightGBM")]:
        exps = ablation["models"][model_key]
        base_auc = exps["exp1_baseline"]["oot_metrics"]["roc_auc"]
        for exp_key, exp_label in [
            ("exp1_baseline", "Exp 1 (Baseline)"),
            ("exp2_plus_woe", "Exp 2 (+WOE)"),
            ("exp3_plus_graph", "Exp 3 (+Graph)"),
        ]:
            m = exps[exp_key]["oot_metrics"]
            gain = m["roc_auc"] - base_auc
            lines.append(
                f"| {label} | {exp_label} | {exps[exp_key]['feature_count']} | "
                f"{m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['ks']:.4f} | "
                f"{m['recall_at_fpr_2pct']:.4f} | {m['psi']:.4f} | {gain:+.4f} |"
            )
    return "\n".join(lines)


def run_ablation(project_dir: Path) -> dict[str, Any]:
    processed_dir = project_dir / "data" / "processed"
    models_dir = project_dir / "models"
    eval_dir = project_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    print("[Ablation] Loading processed train/val/oot parquet files ...")
    train_df = pd.read_parquet(processed_dir / "train.parquet")
    val_df = pd.read_parquet(processed_dir / "val.parquet")
    oot_df = pd.read_parquet(processed_dir / "oot.parquet")

    # Ensure OptBinning WOE features exist
    if not (processed_dir / "train_woe.parquet").exists() or not (models_dir / "binning_process.pkl").exists():
        train_woe, val_woe, oot_woe, _ = fit_and_transform_woe(
            train_df, val_df, oot_df, models_dir, processed_dir, iv_min=0.05
        )
    else:
        train_woe = pd.read_parquet(processed_dir / "train_woe.parquet")
        val_woe = pd.read_parquet(processed_dir / "val_woe.parquet")
        oot_woe = pd.read_parquet(processed_dir / "oot_woe.parquet")

    # Ensure Graph features exist
    gf_path = processed_dir / "graph_features.parquet"
    if not gf_path.exists() or not (eval_dir / "sample_subgraph.json").exists():
        run_graph_feature_pipeline(project_dir)
    all_gf = pd.read_parquet(gf_path)

    train_gf = all_gf[all_gf["split"] == "train"].drop(columns=["split"])
    val_gf = all_gf[all_gf["split"] == "val"].drop(columns=["split"])
    oot_gf = all_gf[all_gf["split"] == "oot"].drop(columns=["split"])

    base_cols = [c for c in train_df.columns if c not in DROP_COLS]
    woe_cols = [c for c in train_woe.columns if c != "TransactionID"]
    graph_cols = [c for c in train_gf.columns if c != "TransactionID"]

    # Merge aligned by TransactionID
    train_full = train_df.merge(train_woe, on="TransactionID", how="left").merge(
        train_gf, on="TransactionID", how="left"
    )
    val_full = val_df.merge(val_woe, on="TransactionID", how="left").merge(
        val_gf, on="TransactionID", how="left"
    )
    oot_full = oot_df.merge(oot_woe, on="TransactionID", how="left").merge(
        oot_gf, on="TransactionID", how="left"
    )

    y_train = train_full["isFraud"].astype(np.int32).values
    y_val = val_full["isFraud"].astype(np.int32).values
    y_oot = oot_full["isFraud"].astype(np.int32).values

    del train_df, val_df, oot_df, train_woe, val_woe, oot_woe, all_gf, train_gf, val_gf, oot_gf
    gc.collect()

    all_feature_cols = base_cols + woe_cols + graph_cols
    X_tr_all, X_va_all, X_oo_all = encode_categoricals_train_only(
        train_full, val_full, oot_full, all_feature_cols
    )
    del train_full, val_full, oot_full
    gc.collect()

    exp_feature_sets = {
        "exp1_baseline": base_cols,
        "exp2_plus_woe": base_cols + woe_cols,
        "exp3_plus_graph": base_cols + woe_cols + graph_cols,
    }

    results: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "models": {"xgboost": {}, "lightgbm": {}},
        "relative_gains_vs_baseline": {"xgboost": {}, "lightgbm": {}},
    }

    xgb_exp3_oot_prob: np.ndarray | None = None
    lgb_exp3_oot_prob: np.ndarray | None = None

    for exp_key, cols in exp_feature_sets.items():
        print(f"[Ablation] Running {exp_key} ({len(cols)} features) ...")
        xgb_save = models_dir / "xgb_graph.json" if exp_key == "exp3_plus_graph" else None
        lgb_save = models_dir / "lgb_graph.txt" if exp_key == "exp3_plus_graph" else None

        xgb_res, xgb_prob = train_and_eval_xgb(
            X_tr_all[cols], y_train, X_va_all[cols], y_val, X_oo_all[cols], y_oot, save_path=xgb_save
        )
        lgb_res, lgb_prob = train_and_eval_lgb(
            X_tr_all[cols], y_train, X_va_all[cols], y_val, X_oo_all[cols], y_oot, save_path=lgb_save
        )

        results["models"]["xgboost"][exp_key] = xgb_res
        results["models"]["lightgbm"][exp_key] = lgb_res

        if exp_key == "exp3_plus_graph":
            xgb_exp3_oot_prob = xgb_prob
            lgb_exp3_oot_prob = lgb_prob

    # Compute relative gains vs Exp 1 baseline
    for model_key in ("xgboost", "lightgbm"):
        base_m = results["models"][model_key]["exp1_baseline"]["oot_metrics"]
        for exp_key in ("exp2_plus_woe", "exp3_plus_graph"):
            cur_m = results["models"][model_key][exp_key]["oot_metrics"]
            results["relative_gains_vs_baseline"][model_key][exp_key] = {
                metric: round(cur_m[metric] - base_m[metric], 6)
                for metric in ("roc_auc", "pr_auc", "ks", "recall_at_fpr_2pct")
            }

    ablation_path = eval_dir / "ablation_results.json"
    ablation_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Export OOT score distribution (50 bins) for dashboard PASS/GRAY/BLOCK simulator
    assert xgb_exp3_oot_prob is not None and lgb_exp3_oot_prob is not None
    score_dist = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": "oot",
        "total_samples": int(len(y_oot)),
        "total_frauds": int(y_oot.sum()),
        "total_normals": int(len(y_oot) - y_oot.sum()),
        "n_bins": 50,
        "models": {
            "xgb_graph": build_score_distribution(y_oot, xgb_exp3_oot_prob, n_bins=50),
            "lgb_graph": build_score_distribution(y_oot, lgb_exp3_oot_prob, n_bins=50),
        },
    }
    dist_path = eval_dir / "score_distribution.json"
    dist_path.write_text(json.dumps(score_dist, indent=2, ensure_ascii=False), encoding="utf-8")

    md_table = format_markdown_table(results)
    print("\n=== Stage 2 Ablation Comparison Table (OOT) ===")
    print(md_table)
    print(f"\nSaved: {ablation_path}")
    print(f"Saved: {dist_path}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2.3 Three-Group Ablation Experiments")
    parser.add_argument("--project-dir", type=str, default=None)
    args = parser.parse_args()
    run_ablation(resolve_project_dir(args.project_dir))


if __name__ == "__main__":
    main()
