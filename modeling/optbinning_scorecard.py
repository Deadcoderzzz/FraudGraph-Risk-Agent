"""
FraudGraph-Risk-Agent - Stage 2: Optimal Monotonic Binning, Risk Metrics & Counterfactual Explanations

Implements:
1. `optbinning` (v1.1.0+) `BinningProcess` fit STRICTLY on `train`, filtering features with IV > 0.05.
2. Transform `train` / `val` / `oot` to WOE features and persist `models/binning_process.pkl`.
3. `eval_risk_metrics(y_true, y_prob)`: ROC-AUC, PR-AUC, KS, Recall@FPR<=2%.
4. `compute_psi(train_prob, oot_prob)`: Population Stability Index via `toad.metrics.PSI`.
5. `get_counterfactual_explanation(sample_row, ...)`: Top-5 high-risk binned features,
   current values, WOE/risk contributions, and lower-risk target bin intervals.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from optbinning import BinningProcess
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
import toad


CANDIDATE_NUMERIC_FEATURES = [
    "TransactionAmt",
    "TransactionAmt_log",
    "TransactionAmt_decimal",
    "uid_card_addr_tx_cnt",
    "uid_card_addr_amt_mean",
    "uid_card_addr_amt_std",
    "card1",
    "card2",
    "card3",
    "card5",
    "addr1",
    "addr2",
    "dist1",
    "dist2",
    *[f"C{i}" for i in range(1, 15)],
    *[f"D{i}" for i in range(1, 16)],
]

CANDIDATE_CATEGORICAL_FEATURES = [
    "ProductCD",
    "card4",
    "card6",
    "P_emaildomain",
    "R_emaildomain",
    "DeviceType",
    *[f"M{i}" for i in range(1, 10)],
]


def resolve_project_dir(explicit_dir: str | None = None) -> Path:
    if explicit_dir:
        return Path(explicit_dir).resolve()
    drive_dir = Path("/content/drive/MyDrive/FraudGraph-Risk-Agent")
    if Path("/content/drive/MyDrive").exists():
        return drive_dir
    script_parent = Path(__file__).resolve().parent
    if script_parent.name == "modeling":
        return script_parent.parent
    return Path.cwd() / "FraudGraph-Risk-Agent"


def eval_risk_metrics(y_true: np.ndarray | pd.Series, y_prob: np.ndarray | pd.Series) -> dict[str, float]:
    """Compute core risk control metrics: ROC-AUC, PR-AUC, KS, Recall@FPR<=2%."""
    y_true_arr = np.asarray(y_true, dtype=np.int32)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64)

    roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr))
    pr_auc = float(average_precision_score(y_true_arr, y_prob_arr))

    fpr, tpr, _ = roc_curve(y_true_arr, y_prob_arr)
    ks = float(np.max(tpr - fpr))

    valid_idx = np.where(fpr <= 0.02)[0]
    recall_at_fpr_2pct = float(tpr[valid_idx[-1]]) if len(valid_idx) > 0 else 0.0

    return {
        "roc_auc": round(roc_auc, 6),
        "pr_auc": round(pr_auc, 6),
        "ks": round(ks, 6),
        "recall_at_fpr_2pct": round(recall_at_fpr_2pct, 6),
    }


def compute_psi(
    expected_prob: np.ndarray | pd.Series,
    actual_prob: np.ndarray | pd.Series,
    buckets: int = 10,
) -> float:
    """
    Compute Population Stability Index (PSI) between train and OOT score distributions
    using explicit quantile bins fitted strictly on `expected_prob` (prevents toad's
    auto-binning collapse to 0.0 on heavily skewed GBDT probability distributions).
    """
    exp = np.asarray(expected_prob, dtype=np.float64)
    act = np.asarray(actual_prob, dtype=np.float64)
    exp = exp[~np.isnan(exp)]
    act = act[~np.isnan(act)]
    if len(exp) == 0 or len(act) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, buckets + 1)
    edges = np.unique(np.quantile(exp, quantiles))
    if len(edges) < 3:
        edges = np.linspace(float(min(exp.min(), act.min())), float(max(exp.max(), act.max())) + 1e-9, buckets + 1)
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)

    eps = 1e-6
    exp_pct = np.clip(exp_counts / max(exp_counts.sum(), 1), eps, 1.0)
    act_pct = np.clip(act_counts / max(act_counts.sum(), 1), eps, 1.0)
    psi_val = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(psi_val, 6)


def _prepare_binning_inputs(
    df: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> pd.DataFrame:
    """Select candidate columns and normalize categorical dtypes for OptBinning."""
    cols = numeric_cols + categorical_cols
    out = df[cols].copy()
    for col in categorical_cols:
        out[col] = out[col].astype("object").where(out[col].notna(), np.nan)
    return out


def fit_and_transform_woe(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    oot_df: pd.DataFrame,
    models_dir: Path,
    processed_dir: Path,
    iv_min: float = 0.05,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Fit OptBinning BinningProcess strictly on `train_df` (IV > iv_min),
    transform train/val/oot into WOE features, and save `models/binning_process.pkl`.
    """
    numeric_cols = [c for c in CANDIDATE_NUMERIC_FEATURES if c in train_df.columns]
    categorical_cols = [c for c in CANDIDATE_CATEGORICAL_FEATURES if c in train_df.columns]
    variable_names = numeric_cols + categorical_cols

    print(
        f"[OptBinning] Fitting BinningProcess on train ({len(train_df)} rows, "
        f"{len(numeric_cols)} num + {len(categorical_cols)} cat features, IV > {iv_min}) ..."
    )

    X_train = _prepare_binning_inputs(train_df, numeric_cols, categorical_cols)
    y_train = train_df["isFraud"].astype(int).values

    selection_criteria = {
        "iv": {"min": iv_min, "max": 5.0},
    }

    binning_process = BinningProcess(
        variable_names=variable_names,
        categorical_variables=categorical_cols,
        selection_criteria=selection_criteria,
        max_n_bins=8,
        min_bin_size=0.02,
    )
    binning_process.fit(X_train, y_train)

    selected_vars = binning_process.get_support(names=True).tolist()
    summary_df = binning_process.summary()
    iv_map = {
        str(row["name"]): round(float(row["iv"]), 6)
        for _, row in summary_df.iterrows()
        if str(row["name"]) in selected_vars
    }

    print(f"[OptBinning] Selected {len(selected_vars)} features with IV > {iv_min}.")

    def _transform_split(df: pd.DataFrame) -> pd.DataFrame:
        X_sub = _prepare_binning_inputs(df, numeric_cols, categorical_cols)
        woe_df = binning_process.transform(X_sub, metric="woe")
        woe_df.columns = [f"woe_{c}" for c in woe_df.columns]
        for col in woe_df.columns:
            woe_df[col] = woe_df[col].astype(np.float32)
        woe_df.insert(0, "TransactionID", df["TransactionID"].values)
        return woe_df

    train_woe = _transform_split(train_df)
    val_woe = _transform_split(val_df)
    oot_woe = _transform_split(oot_df)

    models_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    artifact = {
        "binning_process": binning_process,
        "selected_variables": selected_vars,
        "numeric_variables": numeric_cols,
        "categorical_variables": categorical_cols,
        "iv_map": iv_map,
        "iv_min": iv_min,
    }
    pkl_path = models_dir / "binning_process.pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump(artifact, f)

    train_woe.to_parquet(processed_dir / "train_woe.parquet", index=False, engine="pyarrow")
    val_woe.to_parquet(processed_dir / "val_woe.parquet", index=False, engine="pyarrow")
    oot_woe.to_parquet(processed_dir / "oot_woe.parquet", index=False, engine="pyarrow")

    meta = {
        "binning_process_path": str(pkl_path),
        "candidate_feature_count": len(variable_names),
        "selected_feature_count": len(selected_vars),
        "top_10_iv_features": dict(
            sorted(iv_map.items(), key=lambda kv: kv[1], reverse=True)[:10]
        ),
    }
    print(f"[OptBinning] Saved {pkl_path} and WOE parquet files.")
    return train_woe, val_woe, oot_woe, meta


def _load_binning_artifact(
    binning_source: str | Path | dict[str, Any] | BinningProcess,
) -> tuple[BinningProcess, list[str], dict[str, float]]:
    if isinstance(binning_source, (str, Path)):
        with open(binning_source, "rb") as f:
            obj = pickle.load(f)
    else:
        obj = binning_source

    if isinstance(obj, dict) and "binning_process" in obj:
        return obj["binning_process"], obj["selected_variables"], obj.get("iv_map", {})
    if isinstance(obj, BinningProcess):
        selected = obj.get_support(names=True).tolist()
        return obj, selected, {}
    raise TypeError("Unsupported binning_source type.")


def get_counterfactual_explanation(
    sample_row: pd.Series | dict[str, Any],
    binning_source: str | Path | dict[str, Any] | BinningProcess | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """
    Generate real, quantitative counterfactual explanations for a high-risk sample.

    Returns the Top-K features where the sample falls into the highest-risk bins,
    including current value, current bin, WOE, bin event rate, risk lift vs overall
    event rate, and the target lower-risk bin interval needed to reduce risk.
    """
    if binning_source is None:
        binning_source = resolve_project_dir() / "models" / "binning_process.pkl"

    bp, selected_vars, iv_map = _load_binning_artifact(binning_source)
    row_dict = sample_row.to_dict() if isinstance(sample_row, pd.Series) else dict(sample_row)

    findings: list[dict[str, Any]] = []

    for var in selected_vars:
        if var not in row_dict:
            continue
        raw_val = row_dict[var]
        optb = bp.get_binned_variable(var)
        bt = optb.binning_table.build()

        # Exclude summary 'Totals' row
        valid_bins = bt[bt["Bin"].astype(str) != "Totals"].copy()
        if valid_bins.empty:
            continue

        # Overall baseline event rate from Totals row
        totals_rows = bt[bt["Bin"].astype(str) == "Totals"]
        base_event_rate = (
            float(totals_rows["Event rate"].iloc[0])
            if not totals_rows.empty
            else float(valid_bins["Event rate"].mean())
        )

        # Locate exact bin label & WOE for this sample's value
        val_arr = np.array([raw_val], dtype=object if optb.dtype == "categorical" else float)
        try:
            current_bin_label = str(optb.transform(val_arr, metric="bins")[0])
            current_woe = float(optb.transform(val_arr, metric="woe")[0])
        except Exception:
            continue

        matched = valid_bins[valid_bins["Bin"].astype(str) == current_bin_label]
        if matched.empty:
            continue

        current_event_rate = float(matched["Event rate"].iloc[0])
        risk_lift = (
            current_event_rate / base_event_rate if base_event_rate > 0 else 1.0
        )

        # Pick best actionable lower-risk bin (excluding Missing/Special if normal bins exist)
        non_special = valid_bins[~valid_bins["Bin"].astype(str).isin(["Missing", "Special"])]
        pool = non_special if not non_special.empty else valid_bins
        lower_risk_bins = pool[pool["Event rate"] < current_event_rate].sort_values(
            by="Event rate", ascending=True
        )

        if not lower_risk_bins.empty:
            target_row = lower_risk_bins.iloc[0]
            target_bin_label = str(target_row["Bin"])
            target_event_rate = float(target_row["Event rate"])
            target_woe = float(pd.to_numeric(target_row["WoE"], errors="coerce") or 0.0)
        else:
            target_bin_label = current_bin_label
            target_event_rate = current_event_rate
            target_woe = current_woe

        # Risk contribution: positive when bin event rate exceeds baseline (higher fraud risk)
        risk_contribution = float(current_event_rate - base_event_rate)

        findings.append(
            {
                "feature": var,
                "iv": iv_map.get(var, None),
                "current_value": None if pd.isna(raw_val) else (
                    float(raw_val) if isinstance(raw_val, (int, float, np.number)) else str(raw_val)
                ),
                "current_bin": current_bin_label,
                "current_woe": round(current_woe, 6),
                "current_bin_fraud_rate": round(current_event_rate, 6),
                "risk_lift_vs_base": round(risk_lift, 4),
                "risk_contribution": round(risk_contribution, 6),
                "target_low_risk_bin": target_bin_label,
                "target_bin_fraud_rate": round(target_event_rate, 6),
                "target_bin_woe": round(target_woe, 6),
                "expected_fraud_rate_reduction": round(
                    max(0.0, current_event_rate - target_event_rate), 6
                ),
            }
        )

    # Sort by highest risk contribution (highest fraud rate above baseline)
    findings.sort(key=lambda x: (x["risk_contribution"], x["risk_lift_vs_base"]), reverse=True)

    return {
        "TransactionID": int(row_dict["TransactionID"]) if "TransactionID" in row_dict and not pd.isna(row_dict["TransactionID"]) else None,
        "top_k_risk_factors": findings[:top_k],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2.1 OptBinning Scorecard & WOE")
    parser.add_argument("--project-dir", type=str, default=None)
    parser.add_argument("--iv-min", type=float, default=0.05)
    args = parser.parse_args()

    project_dir = resolve_project_dir(args.project_dir)
    processed_dir = project_dir / "data" / "processed"
    models_dir = project_dir / "models"

    train_df = pd.read_parquet(processed_dir / "train.parquet")
    val_df = pd.read_parquet(processed_dir / "val.parquet")
    oot_df = pd.read_parquet(processed_dir / "oot.parquet")

    _, _, _, meta = fit_and_transform_woe(
        train_df, val_df, oot_df, models_dir, processed_dir, iv_min=args.iv_min
    )

    # Smoke-test counterfactual explanation on a real fraud sample from OOT
    oot_frauds = oot_df[oot_df["isFraud"] == 1]
    if not oot_frauds.empty:
        cf = get_counterfactual_explanation(oot_frauds.iloc[0], models_dir / "binning_process.pkl")
        print("[OptBinning] Sample OOT fraud counterfactual explanation:")
        print(json.dumps(cf, indent=2, ensure_ascii=False))

    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
