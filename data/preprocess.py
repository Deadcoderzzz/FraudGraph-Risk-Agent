"""
FraudGraph-Risk-Agent - Stage 1 Data Preprocessing (Strict Anti-Leakage)

Implements:
1. Left join `train_transaction.csv` and `train_identity.csv` on `TransactionID`.
2. Strict ascending temporal split by `TransactionDT` (NO random split):
   - First 70%  -> train
   - Middle 15% -> val
   - Last 15%   -> oot (out-of-time test set)
3. Composite entity UID construction:
   - `uid_card_addr  = card1 + "_" + addr1 + "_" + floor(TransactionDT/86400 - D1)`
   - `uid_card_email = card1 + "_" + P_emaildomain`
4. Leak-free basic features:
   - `TransactionAmt_log` and `TransactionAmt_decimal`
   - `uid_card_addr` transaction frequency, amount mean, and amount std
     computed STRICTLY on `train` and mapped to `train` / `val` / `oot`.
5. Numeric compression (`float64 -> float32`) and Parquet export to `data/processed/`.
6. Comprehensive summary statistics exported to `eval/data_summary.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


KEY_MISSING_FIELDS = [
    "card1",
    "card2",
    "card3",
    "card4",
    "card5",
    "card6",
    "addr1",
    "addr2",
    "D1",
    "P_emaildomain",
    "R_emaildomain",
    "DeviceType",
    "DeviceInfo",
    "id_01",
    "id_30",
    "id_31",
]


def resolve_project_dir(explicit_dir: str | None = None) -> Path:
    """Resolve persistent project directory (Colab Drive > explicit > repo root)."""
    if explicit_dir:
        return Path(explicit_dir).resolve()
    drive_dir = Path("/content/drive/MyDrive/FraudGraph-Risk-Agent")
    if Path("/content/drive/MyDrive").exists():
        return drive_dir
    # Default to parent of `data/` when executed as `python data/preprocess.py`
    script_parent = Path(__file__).resolve().parent
    if script_parent.name == "data":
        return script_parent.parent
    return Path.cwd() / "FraudGraph-Risk-Agent"


def _format_id_series(series: pd.Series) -> pd.Series:
    """Convert numeric/string ID column to clean string tokens without trailing '.0'."""
    if pd.api.types.is_numeric_dtype(series):
        # Use nullable Int64 when values are integer-valued to avoid '13926.0'
        non_null = series.dropna()
        if len(non_null) > 0 and np.all(np.floor(non_null) == non_null):
            return series.round().astype("Int64").astype(str).replace("<NA>", "NA")
    return series.astype("string").fillna("NA").astype(str)


def build_entity_uids(df: pd.DataFrame) -> pd.DataFrame:
    """Construct composite entity UIDs without using target or future information."""
    card1_str = _format_id_series(df["card1"])
    addr1_str = _format_id_series(df["addr1"])

    # floor(TransactionDT / 86400 - D1)
    d1_num = pd.to_numeric(df["D1"], errors="coerce")
    day_offset = np.floor(df["TransactionDT"].astype(np.float64) / 86400.0 - d1_num)
    day_offset_str = (
        pd.Series(day_offset, index=df.index)
        .astype("Int64")
        .astype(str)
        .replace("<NA>", "NA")
    )

    p_email_str = df["P_emaildomain"].astype("string").fillna("NA").astype(str)

    df["uid_card_addr"] = card1_str + "_" + addr1_str + "_" + day_offset_str
    df["uid_card_email"] = card1_str + "_" + p_email_str
    return df


def add_row_level_features(df: pd.DataFrame) -> pd.DataFrame:
    """Construct deterministic row-level TransactionAmt features."""
    amt = df["TransactionAmt"].astype(np.float64)
    df["TransactionAmt_log"] = np.log1p(np.clip(amt, a_min=0.0, a_max=None)).astype(np.float32)
    df["TransactionAmt_decimal"] = (amt - np.floor(amt)).astype(np.float32)
    return df


def add_train_only_uid_aggregations(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    oot_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Compute `uid_card_addr` transaction frequency, mean amount, and std amount
    STRICTLY on `train_df`, then map onto `train_df`, `val_df`, and `oot_df`.
    """
    uid_stats = (
        train_df.groupby("uid_card_addr", sort=False)["TransactionAmt"]
        .agg(
            uid_card_addr_tx_cnt="count",
            uid_card_addr_amt_mean="mean",
            uid_card_addr_amt_std="std",
        )
        .reset_index()
    )
    # Single-transaction UIDs have NaN std -> set to 0.0
    uid_stats["uid_card_addr_amt_std"] = uid_stats["uid_card_addr_amt_std"].fillna(0.0)

    train_global_amt_mean = float(train_df["TransactionAmt"].mean())
    train_uids = set(uid_stats["uid_card_addr"].tolist())

    val_unseen_rate = float((~val_df["uid_card_addr"].isin(train_uids)).mean())
    oot_unseen_rate = float((~oot_df["uid_card_addr"].isin(train_uids)).mean())

    def _map_stats(split_df: pd.DataFrame) -> pd.DataFrame:
        merged = split_df.merge(uid_stats, on="uid_card_addr", how="left")
        merged["uid_card_addr_tx_cnt"] = (
            merged["uid_card_addr_tx_cnt"].fillna(0).astype(np.int32)
        )
        merged["uid_card_addr_amt_mean"] = (
            merged["uid_card_addr_amt_mean"]
            .fillna(train_global_amt_mean)
            .astype(np.float32)
        )
        merged["uid_card_addr_amt_std"] = (
            merged["uid_card_addr_amt_std"].fillna(0.0).astype(np.float32)
        )
        return merged

    train_df = _map_stats(train_df)
    val_df = _map_stats(val_df)
    oot_df = _map_stats(oot_df)

    agg_meta = {
        "train_unique_uid_card_addr": int(len(train_uids)),
        "train_global_amt_mean_fallback": round(train_global_amt_mean, 6),
        "val_unseen_uid_card_addr_rate": round(val_unseen_rate, 6),
        "oot_unseen_uid_card_addr_rate": round(oot_unseen_rate, 6),
    }
    return train_df, val_df, oot_df, agg_meta


def compress_numeric_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast float64 columns to float32 to reduce memory & Parquet size."""
    float64_cols = df.select_dtypes(include=["float64"]).columns.tolist()
    if float64_cols:
        df[float64_cols] = df[float64_cols].astype(np.float32)
    if "isFraud" in df.columns:
        df["isFraud"] = df["isFraud"].astype(np.int8)
    return df


def summarize_split(df: pd.DataFrame) -> dict[str, Any]:
    """Compute shape, time range, fraud rate, and UID cardinality for a split."""
    dt_min = int(df["TransactionDT"].min())
    dt_max = int(df["TransactionDT"].max())
    return {
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "transaction_dt_min": dt_min,
        "transaction_dt_max": dt_max,
        "time_span_days": round((dt_max - dt_min) / 86400.0, 2),
        "fraud_count": int(df["isFraud"].sum()),
        "fraud_rate": round(float(df["isFraud"].mean()), 6),
        "unique_uid_card_addr": int(df["uid_card_addr"].nunique()),
        "unique_uid_card_email": int(df["uid_card_email"].nunique()),
    }


def compute_missing_rates(df: pd.DataFrame) -> dict[str, float]:
    """Compute missing value ratios for key risk fields."""
    rates: dict[str, float] = {}
    for col in KEY_MISSING_FIELDS:
        if col in df.columns:
            rates[col] = round(float(df[col].isna().mean()), 6)
    return rates


def run_preprocess(project_dir: Path) -> dict[str, Any]:
    raw_dir = project_dir / "data" / "raw"
    processed_dir = project_dir / "data" / "processed"
    eval_dir = project_dir / "eval"

    processed_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    tx_path = raw_dir / "train_transaction.csv"
    id_path = raw_dir / "train_identity.csv"

    if not tx_path.exists() or not id_path.exists():
        raise FileNotFoundError(
            f"Missing raw Kaggle files in {raw_dir}. "
            f"Expected train_transaction.csv and train_identity.csv."
        )

    print(f"[1/6] Loading raw CSV files from {raw_dir} ...")
    train_tx = pd.read_csv(tx_path)
    train_id = pd.read_csv(id_path)
    print(f"      train_transaction: {train_tx.shape}, train_identity: {train_id.shape}")

    print("[2/6] Left joining transaction & identity on TransactionID ...")
    df = train_tx.merge(train_id, on="TransactionID", how="left")
    identity_cols = [c for c in train_id.columns if c != "TransactionID"]
    identity_match_rate = float(df[identity_cols[0]].notna().mean()) if identity_cols else 0.0
    del train_tx, train_id
    gc.collect()

    print("[3/6] Sorting strictly by TransactionDT ascending & building entity UIDs ...")
    df = df.sort_values(["TransactionDT", "TransactionID"], ascending=[True, True]).reset_index(
        drop=True
    )
    df = build_entity_uids(df)
    df = add_row_level_features(df)

    # Record overall missing rates before splitting
    overall_missing_rates = compute_missing_rates(df)
    total_rows = int(df.shape[0])

    print("[4/6] Temporal 70% / 15% / 15% split (train / val / oot) ...")
    n_train = int(total_rows * 0.70)
    n_val_end = int(total_rows * 0.85)

    train_df = df.iloc[:n_train].copy()
    val_df = df.iloc[n_train:n_val_end].copy()
    oot_df = df.iloc[n_val_end:].copy()
    del df
    gc.collect()

    # Strict temporal monotonicity assertions (anti-leakage guardrails)
    assert train_df["TransactionDT"].max() <= val_df["TransactionDT"].min(), (
        "Temporal leakage detected between train and val!"
    )
    assert val_df["TransactionDT"].max() <= oot_df["TransactionDT"].min(), (
        "Temporal leakage detected between val and oot!"
    )

    print("[5/6] Computing train-only uid_card_addr aggregations & compressing float64 -> float32 ...")
    train_df, val_df, oot_df, agg_meta = add_train_only_uid_aggregations(
        train_df, val_df, oot_df
    )

    train_df = compress_numeric_dtypes(train_df)
    val_df = compress_numeric_dtypes(val_df)
    oot_df = compress_numeric_dtypes(oot_df)

    print(f"[6/6] Exporting Parquet files to {processed_dir} ...")
    train_parquet = processed_dir / "train.parquet"
    val_parquet = processed_dir / "val.parquet"
    oot_parquet = processed_dir / "oot.parquet"

    train_df.to_parquet(train_parquet, index=False, engine="pyarrow")
    val_df.to_parquet(val_parquet, index=False, engine="pyarrow")
    oot_df.to_parquet(oot_parquet, index=False, engine="pyarrow")

    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_dir": str(project_dir),
        "split_strategy": "strict_temporal_ascending_TransactionDT_70_15_15",
        "total_rows": total_rows,
        "total_columns": int(train_df.shape[1]),
        "identity_join_match_rate": round(identity_match_rate, 6),
        "overall_fraud_rate": round(
            float(
                (train_df["isFraud"].sum() + val_df["isFraud"].sum() + oot_df["isFraud"].sum())
                / total_rows
            ),
            6,
        ),
        "splits": {
            "train": summarize_split(train_df),
            "val": summarize_split(val_df),
            "oot": summarize_split(oot_df),
        },
        "engineered_features": {
            "entity_uids": ["uid_card_addr", "uid_card_email"],
            "row_features": ["TransactionAmt_log", "TransactionAmt_decimal"],
            "train_only_uid_features": [
                "uid_card_addr_tx_cnt",
                "uid_card_addr_amt_mean",
                "uid_card_addr_amt_std",
            ],
            "train_only_uid_meta": agg_meta,
        },
        "key_field_missing_rates": overall_missing_rates,
        "parquet_files_mb": {
            "train.parquet": round(train_parquet.stat().st_size / (1024 * 1024), 2),
            "val.parquet": round(val_parquet.stat().st_size / (1024 * 1024), 2),
            "oot.parquet": round(oot_parquet.stat().st_size / (1024 * 1024), 2),
        },
    }

    summary_path = eval_dir / "data_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Done! Summary written to {summary_path}")
    print(json.dumps(summary["splits"], indent=2, ensure_ascii=False))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="FraudGraph-Risk-Agent Stage 1 Leak-Free Preprocessing"
    )
    parser.add_argument(
        "--project-dir",
        type=str,
        default=None,
        help="Path to FraudGraph-Risk-Agent root directory.",
    )
    args = parser.parse_args()
    project_dir = resolve_project_dir(args.project_dir)
    run_preprocess(project_dir)


if __name__ == "__main__":
    main()
