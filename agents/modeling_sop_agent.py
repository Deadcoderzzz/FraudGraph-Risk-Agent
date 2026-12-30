"""
FraudGraph-Risk-Agent Studio - Agent 3: Standardized Multi-Model Training SOP Agent

Implements:
1. Full 6-step interactive Risk Modeling SOP:
   - Strict temporal ascending 70/15/15 split (or row-order fallback with explicit warning)
   - Train-only data cleaning (high-missing filter, train-only categorical encoding & imputation)
   - Optional Train-Only Heterogeneous Entity Graph features + optional OptBinning WOE
   - User-selectable models: LogisticRegression, RandomForest, XGBoost, LightGBM
   - Real OOT Leaderboard (ROC-AUC, PR-AUC, KS, Recall@FPR<=2%, 10-Bin PSI, Train_Sec)
   - Live Threshold Evaluator (Precision, Recall, FPR, $ Saved vs $ Blocked GMV, Plotly ROC/PR)
   - AI Baseline Selection & Tuning Advisor (DeepSeek)
2. Fast <1s 590K Drive Benchmark Loader (`load_590k_benchmark_summary`)
3. Backward-compatible `FeatureBinningSOPAgent` & `AutoModelingSOPAgent` for CLI orchestrator.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from agents.mining_binning_agent import _normalize_token
from knowledge_base.build_kb import get_deepseek_api_key


SUPPORTED_MODELS = ("LogisticRegression", "RandomForest", "XGBoost", "LightGBM")

MODELING_GATES = {
    "min_oot_roc_auc": 0.90,
    "min_oot_recall_at_fpr_2pct": 0.54,
    "max_train_oot_psi": 0.25,
    "min_graph_recall_lift": 0.005,
}


def _eval_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    y_t = np.asarray(y_true, dtype=np.int32)
    y_p = np.asarray(y_prob, dtype=np.float64)
    if len(np.unique(y_t)) < 2:
        return {"roc_auc": 0.5, "pr_auc": float(y_t.mean()), "ks": 0.0, "recall_at_fpr_2pct": 0.0}
    roc_auc = float(roc_auc_score(y_t, y_p))
    pr_auc = float(average_precision_score(y_t, y_p))
    fpr, tpr, _ = roc_curve(y_t, y_p)
    ks = float(np.max(tpr - fpr))
    valid_idx = np.where(fpr <= 0.02)[0]
    r_at_2 = float(tpr[valid_idx[-1]]) if len(valid_idx) > 0 else 0.0
    return {
        "roc_auc": round(roc_auc, 5),
        "pr_auc": round(pr_auc, 5),
        "ks": round(ks, 5),
        "recall_at_fpr_2pct": round(r_at_2, 5),
    }


def _compute_psi_10bin(expected_prob: np.ndarray, actual_prob: np.ndarray, buckets: int = 10) -> float:
    exp = np.asarray(expected_prob, dtype=np.float64)
    act = np.asarray(actual_prob, dtype=np.float64)
    exp = exp[~np.isnan(exp)]
    act = act[~np.isnan(act)]
    if len(exp) == 0 or len(act) == 0:
        return 0.0
    edges = np.unique(np.quantile(exp, np.linspace(0.0, 1.0, buckets + 1)))
    if len(edges) < 3:
        edges = np.linspace(float(min(exp.min(), act.min())), float(max(exp.max(), act.max())) + 1e-9, buckets + 1)
    edges[0], edges[-1] = -np.inf, np.inf
    ec, _ = np.histogram(exp, bins=edges)
    ac, _ = np.histogram(act, bins=edges)
    eps = 1e-6
    ep = np.clip(ec / max(ec.sum(), 1), eps, 1.0)
    ap = np.clip(ac / max(ac.sum(), 1), eps, 1.0)
    return round(float(np.sum((ap - ep) * np.log(ap / ep))), 6)


def _build_generic_train_graph(
    train_df: pd.DataFrame,
    entity_cols: list[str],
    target_col: str,
) -> tuple[nx.Graph, dict[str, dict[str, Any]]]:
    """Schema-agnostic Train-Only entity co-occurrence graph for both IEEE-CIS and custom CSVs."""
    valid_cols = [c for c in entity_cols if c in train_df.columns]
    nx_g = nx.Graph()
    if not valid_cols:
        return nx_g, {}

    y = pd.to_numeric(train_df[target_col], errors="coerce").fillna(0).astype(int).values
    global_fr = float(y.mean()) if len(y) > 0 else 0.0
    prefixes = [c.lower() for c in valid_cols]
    tokenized = {p: _normalize_token(p, train_df[c]) for p, c in zip(prefixes, valid_cols)}

    edge_weights: dict[tuple[str, str], int] = defaultdict(int)
    node_tx: dict[str, int] = defaultdict(int)
    node_bad: dict[str, int] = defaultdict(int)

    for idx in range(len(train_df)):
        present = [tokenized[p][idx] for p in prefixes if tokenized[p][idx] is not None]
        yi = int(y[idx])
        for n in present:
            node_tx[n] += 1
            node_bad[n] += yi
        for i in range(len(present)):
            for j in range(i + 1, len(present)):
                u, v = present[i], present[j]
                e = (u, v) if u < v else (v, u)
                edge_weights[e] += 1

    nodes = sorted(node_tx.keys())
    if not nodes:
        return nx_g, {}

    for (u, v), w in edge_weights.items():
        nx_g.add_edge(u, v, weight=int(w))
    for n in nodes:
        if n not in nx_g:
            nx_g.add_node(n)

    n_denom = max(len(nodes) - 1, 1)
    node_to_comm: dict[str, int] = {}
    pagerank_map: dict[str, float] = {}
    degree_map: dict[str, int] = {}

    try:
        import igraph as ig

        n2i = {n: i for i, n in enumerate(nodes)}
        edges_idx = [(n2i[u], n2i[v]) for (u, v) in edge_weights.keys()]
        weights = [float(w) for w in edge_weights.values()]
        g = ig.Graph(n=len(nodes), edges=edges_idx, directed=False)
        degs = g.degree()
        prs = g.pagerank(weights=weights, damping=0.85) if edges_idx else [1.0 / len(nodes)] * len(nodes)
        membership = g.community_multilevel(weights=weights).membership if edges_idx else list(range(len(nodes)))
        for i, n in enumerate(nodes):
            degree_map[n] = int(degs[i])
            pagerank_map[n] = float(prs[i])
            node_to_comm[n] = int(membership[i])
    except Exception:
        degs = dict(nx_g.degree())
        prs = nx.pagerank(nx_g, weight="weight") if len(edge_weights) > 0 else {n: 1.0 / len(nodes) for n in nodes}
        comms = nx.community.louvain_communities(nx_g, weight="weight", seed=42)
        for cid, members in enumerate(comms):
            for n in members:
                node_to_comm[n] = int(cid)
        for n in nodes:
            degree_map[n] = int(degs.get(n, 0))
            pagerank_map[n] = float(prs.get(n, 0.0))

    comm_sizes: dict[int, int] = defaultdict(int)
    comm_tx: dict[int, int] = defaultdict(int)
    comm_bad: dict[int, int] = defaultdict(int)
    for n, cid in node_to_comm.items():
        comm_sizes[cid] += 1
    for idx in range(len(train_df)):
        anchor = next((tokenized[p][idx] for p in prefixes if tokenized[p][idx] is not None), None)
        if anchor is not None and anchor in node_to_comm:
            cid = node_to_comm[anchor]
            comm_tx[cid] += 1
            comm_bad[cid] += int(y[idx])

    entity_lookup: dict[str, dict[str, Any]] = {}
    for n in nodes:
        cid = node_to_comm[n]
        c_tx = comm_tx.get(cid, 0)
        c_bad = comm_bad.get(cid, 0)
        c_fr = c_bad / c_tx if c_tx > 0 else global_fr
        tx_c = node_tx[n]
        entity_lookup[n] = {
            "node_type": n.split(":", 1)[0],
            "degree": degree_map[n],
            "degree_centrality": degree_map[n] / n_denom,
            "pagerank": pagerank_map[n],
            "community_id": cid,
            "community_size": comm_sizes[cid],
            "community_tx_cnt": int(c_tx),
            "community_bad_cnt": int(c_bad),
            "community_fraud_rate": c_fr,
            "node_train_tx_cnt": tx_c,
            "node_train_fraud_rate": node_bad[n] / tx_c if tx_c > 0 else global_fr,
        }
    return nx_g, entity_lookup


def _map_generic_graph_features(
    df: pd.DataFrame,
    entity_cols: list[str],
    entity_lookup: dict[str, dict[str, Any]],
    global_fr: float,
    y_train: np.ndarray | None = None,
    smoothing_m: float = 20.0,
) -> pd.DataFrame:
    """Map train-only graph features with Leave-One-Out + Empirical-Bayes smoothing on train."""
    valid_cols = [c for c in entity_cols if c in df.columns]
    n = len(df)
    out = pd.DataFrame(index=df.index)
    if not valid_cols or not entity_lookup:
        return out

    all_pr, all_deg, all_cfr = [], [], []
    for col in valid_cols:
        p = col.lower()
        toks = _normalize_token(p, df[col])
        deg = np.zeros(n, dtype=np.float32)
        pr = np.zeros(n, dtype=np.float32)
        cfr = np.full(n, global_fr, dtype=np.float32)
        seen = np.zeros(n, dtype=np.int8)
        for i, tok in enumerate(toks):
            if tok is not None and tok in entity_lookup:
                info = entity_lookup[tok]
                deg[i] = info["degree_centrality"]
                pr[i] = info["pagerank"]
                c_tx = float(info.get("community_tx_cnt", 0))
                c_bad = float(info.get("community_bad_cnt", 0))
                if c_tx > 0:
                    if y_train is not None:
                        yi = float(y_train[i])
                        cfr[i] = (max(c_bad - yi, 0.0) + smoothing_m * global_fr) / (max(c_tx - 1.0, 0.0) + smoothing_m)
                    else:
                        cfr[i] = (c_bad + smoothing_m * global_fr) / (c_tx + smoothing_m)
                else:
                    cfr[i] = info["community_fraud_rate"]
                seen[i] = 1
        out[f"_gf_{p}_deg"] = deg
        out[f"_gf_{p}_pr"] = pr
        out[f"_gf_{p}_cfr"] = cfr
        out[f"_gf_{p}_seen"] = seen
        all_deg.append(deg)
        all_pr.append(pr)
        all_cfr.append(cfr)

    out["_gf_max_deg"] = np.max(np.vstack(all_deg), axis=0).astype(np.float32)
    out["_gf_max_pr"] = np.max(np.vstack(all_pr), axis=0).astype(np.float32)
    out["_gf_max_cfr"] = np.max(np.vstack(all_cfr), axis=0).astype(np.float32)
    return out


def run_interactive_modeling_sop(
    df: pd.DataFrame,
    target_col: str,
    time_col: str | None,
    amount_col: str | None,
    id_col: str | None,
    entity_cols: list[str],
    selected_models: list[str],
    missing_drop_thresh: float = 0.90,
    include_graph: bool = True,
    include_woe: bool = False,
) -> dict[str, Any]:
    """Execute the full standardized 6-step Modeling SOP live on any active dataset."""
    if not selected_models:
        raise ValueError("请至少勾选 1 个训练模型。")
    if target_col not in df.columns:
        raise KeyError(f"目标列 '{target_col}' 不存在。")
    if len(df) < 20:
        raise ValueError(f"数据样本量过少（{len(df)} 行），建模 SOP 至少需要 20 行数据以完成 70/15/15 切分。")

    work_df = df.copy()
    work_df[target_col] = pd.to_numeric(work_df[target_col], errors="coerce").fillna(0).astype(int)

    # Step 1: Strict temporal split (or row-order fallback with explicit warning)
    split_warning: str | None = None
    nat_dropped = 0
    if time_col and time_col in work_df.columns:
        valid_time_mask = work_df[time_col].notna()
        nat_dropped = int((~valid_time_mask).sum())
        if nat_dropped > 0:
            work_df = work_df.loc[valid_time_mask].copy()
            split_warning = f"⚠️ 时间列 `{time_col}` 含 {nat_dropped} 条缺失/NaT 记录，已在严格时间切分前过滤。"
        if len(work_df) < 20:
            raise ValueError(f"过滤时间列缺失值后仅剩 {len(work_df)} 行，不足以执行 70/15/15 切分。")
        sort_cols = [time_col] + ([id_col] if id_col and id_col in work_df.columns else [])
        work_df = work_df.sort_values(sort_cols, ascending=True).reset_index(drop=True)
    else:
        work_df = work_df.reset_index(drop=True)
        split_warning = "⚠️ 当前数据未指定时间列，已降级为按原始行序 70/15/15 切分（生产风控务必使用时间列严格切分 OOT）。"

    n = len(work_df)
    n_tr = max(int(n * 0.70), 10)
    n_va = min(max(int(n * 0.85), n_tr + 3), n - 3)
    tr_df = work_df.iloc[:n_tr].copy()
    va_df = work_df.iloc[n_tr:n_va].copy()
    oo_df = work_df.iloc[n_va:].copy()

    if len(tr_df) == 0 or len(va_df) == 0 or len(oo_df) == 0:
        raise ValueError("数据切分后存在空子集，请提供至少 20 行以上的数据集。")

    if time_col and time_col in work_df.columns:
        assert tr_df[time_col].max() <= va_df[time_col].min(), "Temporal leakage train > val"
        assert va_df[time_col].max() <= oo_df[time_col].min(), "Temporal leakage val > oot"

    # Step 2: Train-only cleaning & column selection
    exclude = {target_col, "uid_card_addr", "uid_card_email"}
    if time_col:
        exclude.add(time_col)
    if id_col:
        exclude.add(id_col)

    raw_candidates = [c for c in tr_df.columns if c not in exclude]
    dropped_high_null = [c for c in raw_candidates if float(tr_df[c].isna().mean()) > missing_drop_thresh]
    kept_cols = [c for c in raw_candidates if c not in set(dropped_high_null)]

    X_tr = tr_df[kept_cols].copy()
    X_va = va_df[kept_cols].copy()
    X_oo = oo_df[kept_cols].copy()

    # Step 3: Optional Train-Only Heterogeneous Graph features
    nx_graph = nx.Graph()
    entity_lookup: dict[str, dict[str, Any]] = {}
    graph_feat_cnt = 0
    if include_graph and entity_cols:
        global_fr = float(tr_df[target_col].mean())
        nx_graph, entity_lookup = _build_generic_train_graph(tr_df, entity_cols, target_col)
        tr_gf = _map_generic_graph_features(tr_df, entity_cols, entity_lookup, global_fr, y_train=tr_df[target_col].values)
        va_gf = _map_generic_graph_features(va_df, entity_cols, entity_lookup, global_fr)
        oo_gf = _map_generic_graph_features(oo_df, entity_cols, entity_lookup, global_fr)
        graph_feat_cnt = int(tr_gf.shape[1])
        X_tr = pd.concat([X_tr, tr_gf], axis=1)
        X_va = pd.concat([X_va, va_gf], axis=1)
        X_oo = pd.concat([X_oo, oo_gf], axis=1)

    # Optional WOE features (decoupled by default per v2.0 spec)
    woe_feat_cnt = 0
    if include_woe:
        try:
            from optbinning import OptimalBinning

            num_cand = X_tr.select_dtypes(include=[np.number]).columns.tolist()[:12]
            y_tr_tmp = tr_df[target_col].values
            for col in num_cand:
                try:
                    ob = OptimalBinning(name=col, dtype="numerical", max_n_bins=6, min_bin_size=0.02)
                    ob.fit(X_tr[col].values, y_tr_tmp)
                    X_tr[f"_woe_{col}"] = ob.transform(X_tr[col].values, metric="woe").astype(np.float32)
                    X_va[f"_woe_{col}"] = ob.transform(X_va[col].values, metric="woe").astype(np.float32)
                    X_oo[f"_woe_{col}"] = ob.transform(X_oo[col].values, metric="woe").astype(np.float32)
                    woe_feat_cnt += 1
                except Exception:
                    continue
        except ImportError:
            pass

    # Convert datetime / timedelta feature columns to numeric epoch seconds before matrix casting
    for col in list(X_tr.columns):
        if pd.api.types.is_datetime64_any_dtype(X_tr[col]):
            for mat in (X_tr, X_va, X_oo):
                dt_s = pd.to_datetime(mat[col], errors="coerce", utc=True)
                sec = dt_s.astype("int64").astype(np.float64) / 1e9
                sec[dt_s.isna()] = np.nan
                mat[col] = sec.astype(np.float32)
        elif pd.api.types.is_timedelta64_dtype(X_tr[col]):
            for mat in (X_tr, X_va, X_oo):
                mat[col] = mat[col].dt.total_seconds().astype(np.float32)

    # Train-only categorical encoding
    cat_cols = X_tr.select_dtypes(include=["object", "string", "category", "bool"]).columns.tolist()
    for col in cat_cols:
        cats = pd.Series(X_tr[col].dropna().unique()).astype(str).tolist()
        mapping = {v: i + 1 for i, v in enumerate(cats)}
        X_tr[col] = X_tr[col].astype("string").map(mapping).fillna(0).astype(np.int32)
        X_va[col] = X_va[col].astype("string").map(mapping).fillna(0).astype(np.int32)
        X_oo[col] = X_oo[col].astype("string").map(mapping).fillna(0).astype(np.int32)

    # Prepare train-only median-imputed numeric matrices for linear/RF models
    medians = X_tr.median(numeric_only=True).fillna(0.0)
    X_tr_imp = X_tr.fillna(medians).fillna(0.0).replace([np.inf, -np.inf], 0.0).astype(np.float32)
    X_va_imp = X_va.fillna(medians).fillna(0.0).replace([np.inf, -np.inf], 0.0).astype(np.float32)
    X_oo_imp = X_oo.fillna(medians).fillna(0.0).replace([np.inf, -np.inf], 0.0).astype(np.float32)

    y_tr = tr_df[target_col].values.astype(np.int32)
    y_va = va_df[target_col].values.astype(np.int32)
    y_oo = oo_df[target_col].values.astype(np.int32)
    if len(np.unique(y_tr)) < 2:
        raise ValueError("训练集前 70% 仅包含单一类别标签（全 0 或全 1），无法训练二分类风控模型。")
    val_has_two_classes = len(np.unique(y_va)) >= 2
    amt_oo = (
        pd.to_numeric(oo_df[amount_col], errors="coerce").fillna(0.0).values.astype(np.float64)
        if amount_col and amount_col in oo_df.columns
        else None
    )

    # Step 4: Train selected models
    leaderboard_rows: list[dict[str, Any]] = []
    oot_scores_by_model: dict[str, np.ndarray] = {}
    trained_models: dict[str, Any] = {}
    has_cuda = shutil.which("nvidia-smi") is not None

    for model_name in selected_models:
        t0 = time.perf_counter()
        if model_name == "LogisticRegression":
            clf = Pipeline([
                ("scaler", StandardScaler()),
                ("lr", LogisticRegression(max_iter=300, class_weight="balanced", C=1.0, random_state=42)),
            ])
            clf.fit(X_tr_imp, y_tr)
            tr_p = clf.predict_proba(X_tr_imp)[:, 1]
            oo_p = clf.predict_proba(X_oo_imp)[:, 1]
        elif model_name == "RandomForest":
            clf = RandomForestClassifier(
                n_estimators=160,
                max_depth=12,
                min_samples_leaf=10,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=42,
            )
            clf.fit(X_tr_imp, y_tr)
            tr_p = clf.predict_proba(X_tr_imp)[:, 1]
            oo_p = clf.predict_proba(X_oo_imp)[:, 1]
        elif model_name == "XGBoost":
            import xgboost as xgb

            clf = xgb.XGBClassifier(
                objective="binary:logistic",
                eval_metric="auc",
                n_estimators=400 if val_has_two_classes else 150,
                learning_rate=0.04,
                max_depth=5,
                min_child_weight=10,
                reg_lambda=5.0,
                subsample=0.8,
                colsample_bytree=0.75,
                tree_method="hist",
                device="cuda" if has_cuda else "cpu",
                early_stopping_rounds=30 if val_has_two_classes else None,
                random_state=42,
                n_jobs=-1,
            )
            if val_has_two_classes:
                clf.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
            else:
                clf.fit(X_tr, y_tr, verbose=False)
            tr_p = clf.predict_proba(X_tr)[:, 1]
            oo_p = clf.predict_proba(X_oo)[:, 1]
        elif model_name == "LightGBM":
            import lightgbm as lgb

            clf = lgb.LGBMClassifier(
                objective="binary",
                metric="auc",
                n_estimators=400 if val_has_two_classes else 150,
                learning_rate=0.04,
                num_leaves=23,
                max_depth=6,
                min_child_samples=30,
                reg_lambda=5.0,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.75,
                force_col_wise=True,
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            )
            if val_has_two_classes:
                clf.fit(
                    X_tr,
                    y_tr,
                    eval_set=[(X_va, y_va)],
                    callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
                )
            else:
                clf.fit(X_tr, y_tr)
            tr_p = clf.predict_proba(X_tr)[:, 1]
            oo_p = clf.predict_proba(X_oo)[:, 1]
        else:
            continue

        elapsed_s = round(time.perf_counter() - t0, 2)
        m = _eval_metrics(y_oo, oo_p)
        psi = _compute_psi_10bin(tr_p, oo_p, buckets=10)
        oot_scores_by_model[model_name] = oo_p.astype(np.float64)
        trained_models[model_name] = clf
        leaderboard_rows.append(
            {
                "Model": model_name,
                "Features": int(X_tr.shape[1]),
                "OOT_ROC_AUC": m["roc_auc"],
                "OOT_PR_AUC": m["pr_auc"],
                "OOT_KS": m["ks"],
                "Recall_at_FPR2pct": m["recall_at_fpr_2pct"],
                "PSI_10Bin": psi,
                "Train_Sec": elapsed_s,
            }
        )

    if not leaderboard_rows:
        raise ValueError(f"未匹配到支持的模型名：{selected_models}（可选：{SUPPORTED_MODELS}）")

    lb_df = pd.DataFrame(leaderboard_rows).sort_values(
        by=["Recall_at_FPR2pct", "OOT_ROC_AUC"], ascending=[False, False]
    ).reset_index(drop=True)
    recommended = str(lb_df.iloc[0]["Model"])
    lb_df["Baseline_Tag"] = ["🏆 优先推荐" if m == recommended else "" for m in lb_df["Model"]]

    cleaning_report = {
        "total_rows": n,
        "train_rows": int(len(tr_df)),
        "val_rows": int(len(va_df)),
        "oot_rows": int(len(oo_df)),
        "train_fraud_rate": round(float(y_tr.mean()), 5),
        "oot_fraud_rate": round(float(y_oo.mean()), 5),
        "dropped_high_null_cols": len(dropped_high_null),
        "categorical_encoded_cols": len(cat_cols),
        "graph_features_added": graph_feat_cnt,
        "woe_features_added": woe_feat_cnt,
        "final_feature_count": int(X_tr.shape[1]),
    }

    return {
        "cleaning_report": cleaning_report,
        "split_warning": split_warning,
        "leaderboard_df": lb_df,
        "recommended_baseline": recommended,
        "oot_scores_by_model": oot_scores_by_model,
        "y_oot": y_oo,
        "amt_oot": amt_oo,
        "oot_df": oo_df,
        "train_nx_graph": nx_graph,
        "train_entity_lookup": entity_lookup,
        "trained_models": trained_models,
    }


def evaluate_threshold_live(
    y_oot: np.ndarray,
    probs: np.ndarray,
    amt_oot: np.ndarray | None,
    threshold: float,
) -> dict[str, Any]:
    """Compute exact real-time Precision, Recall, FPR, Confusion Matrix & USD ROI at `threshold`."""
    y_t = np.asarray(y_oot, dtype=np.int32)
    p = np.asarray(probs, dtype=np.float64)
    pred = p >= float(threshold)
    tp_m = pred & (y_t == 1)
    fp_m = pred & (y_t == 0)
    fn_m = (~pred) & (y_t == 1)
    tn_m = (~pred) & (y_t == 0)

    tp, fp, fn, tn = int(tp_m.sum()), int(fp_m.sum()), int(fn_m.sum()), int(tn_m.sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    blk_rate = (tp + fp) / max(len(y_t), 1)

    has_amt = amt_oot is not None and len(amt_oot) == len(y_t)
    saved_usd = round(float(amt_oot[tp_m].sum()), 2) if has_amt else None
    blocked_gmv = round(float(amt_oot[fp_m].sum()), 2) if has_amt else None

    return {
        "threshold": round(float(threshold), 4),
        "precision": round(prec, 5),
        "recall": round(rec, 5),
        "fpr": round(fpr, 5),
        "block_rate": round(blk_rate, 5),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "has_amount": has_amt,
        "fraud_amt_saved_usd": saved_usd,
        "normal_gmv_blocked_usd": blocked_gmv,
    }


def build_roc_pr_plotly(
    y_oot: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    model_name: str,
) -> tuple[go.Figure, go.Figure]:
    """Render live Plotly ROC and PR curves with moving operating-point red marker at `threshold`."""
    y_t = np.asarray(y_oot, dtype=np.int32)
    p = np.asarray(probs, dtype=np.float64)

    if len(np.unique(y_t)) < 2:
        roc_fig = go.Figure()
        pr_fig = go.Figure()
        for fig, ttl in [(roc_fig, f"{model_name} · OOT ROC (单一类别无法绘图)"), (pr_fig, f"{model_name} · OOT PR (单一类别无法绘图)")]:
            fig.add_annotation(text="OOT 测试集仅含单一类别标签，无法计算 ROC/PR 曲线", showarrow=False, font=dict(color="#94a3b8", size=13))
            fig.update_layout(title=ttl, template="plotly_dark", paper_bgcolor="#0f172a", plot_bgcolor="#0b101b", height=310)
        return roc_fig, pr_fig

    fpr, tpr, r_thr = roc_curve(y_t, p)
    prec, rec, p_thr = precision_recall_curve(y_t, p)

    r_idx = int(np.argmin(np.abs(r_thr - threshold))) if len(r_thr) else 0
    p_idx = int(np.argmin(np.abs(p_thr - threshold))) if len(p_thr) else 0

    roc_fig = go.Figure()
    roc_fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name="ROC", line=dict(color="#38bdf8", width=2.2)))
    roc_fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(color="#475569", dash="dash")))
    roc_fig.add_trace(
        go.Scatter(
            x=[float(fpr[r_idx])],
            y=[float(tpr[r_idx])],
            mode="markers+text",
            name=f"T={threshold:.2f}",
            text=[f"FPR={fpr[r_idx]:.3f}, TPR={tpr[r_idx]:.3f}"],
            textposition="bottom right",
            marker=dict(color="#ef4444", size=11, line=dict(color="#ffffff", width=1.5)),
        )
    )
    roc_fig.update_layout(
        title=f"{model_name} · OOT ROC Curve",
        template="plotly_dark",
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0b101b",
        height=310,
        margin=dict(l=42, r=20, t=42, b=40),
        xaxis=dict(title="FPR (误杀率)", range=[0, 1], gridcolor="#24324a"),
        yaxis=dict(title="TPR (召回率)", range=[0, 1], gridcolor="#24324a"),
        showlegend=False,
    )

    pr_fig = go.Figure()
    pr_fig.add_trace(go.Scatter(x=rec, y=prec, mode="lines", name="PR", line=dict(color="#818cf8", width=2.2)))
    pr_fig.add_trace(
        go.Scatter(
            x=[float(rec[p_idx])],
            y=[float(prec[p_idx])],
            mode="markers+text",
            name=f"T={threshold:.2f}",
            text=[f"R={rec[p_idx]:.3f}, P={prec[p_idx]:.3f}"],
            textposition="top right",
            marker=dict(color="#ef4444", size=11, line=dict(color="#ffffff", width=1.5)),
        )
    )
    pr_fig.update_layout(
        title=f"{model_name} · OOT PR Curve",
        template="plotly_dark",
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0b101b",
        height=310,
        margin=dict(l=42, r=20, t=42, b=40),
        xaxis=dict(title="Recall (召回率)", range=[0, 1], gridcolor="#24324a"),
        yaxis=dict(title="Precision (精确率)", range=[0, 1], gridcolor="#24324a"),
        showlegend=False,
    )
    return roc_fig, pr_fig


def load_590k_benchmark_summary(project_dir: Path) -> dict[str, Any]:
    """Fast <1s inspection loader for Drive-persisted full 590K OOT benchmark artifacts."""
    eval_dir = project_dir / "eval"
    ab_path = eval_dir / "ablation_results.json"
    bi_path = eval_dir / "business_impact.json"
    if not ab_path.exists():
        return {"available": False, "message": f"未在 {eval_dir} 检测到全量 590K 预训练基准 JSON。"}

    ab = json.loads(ab_path.read_text(encoding="utf-8"))
    bi = json.loads(bi_path.read_text(encoding="utf-8")) if bi_path.exists() else {}
    rows = []
    for mk, label in [("lightgbm", "LightGBM (590K Full)"), ("xgboost", "XGBoost (590K Full)")]:
        for ek, el in [("exp1_baseline", "Baseline"), ("exp2_plus_woe", "+WOE"), ("exp3_plus_graph", "+Graph")]:
            m = ab["models"][mk][ek]["oot_metrics"]
            rows.append(
                {
                    "Model": f"{label} · {el}",
                    "Features": ab["models"][mk][ek]["feature_count"],
                    "OOT_ROC_AUC": m["roc_auc"],
                    "OOT_PR_AUC": m["pr_auc"],
                    "OOT_KS": m["ks"],
                    "Recall_at_FPR2pct": m["recall_at_fpr_2pct"],
                    "PSI_10Bin": m["psi"],
                    "Baseline_Tag": "🏆 590K 全量最优" if (mk == "lightgbm" and ek == "exp3_plus_graph") else "",
                }
            )
    return {
        "available": True,
        "leaderboard_df": pd.DataFrame(rows),
        "business_impact": bi,
        "message": "已秒级加载云端全量 590,540 笔交易离线 OOT 基准结果（仅用于基准对比参考）。",
    }


def advise_baseline_model_ai(
    leaderboard_df: pd.DataFrame,
    cleaning_report: dict[str, Any],
    api_key: str | None = None,
) -> str:
    """DeepSeek AI Advisor explaining Baseline selection, FPR/Precision trade-off & tuning plan."""
    key = (api_key or "").strip() if api_key is not None else (get_deepseek_api_key() or "")
    if not key:
        return "⚠️ 未配置 DEEPSEEK_API_KEY（已跳过 AI 选型建议；以上多模型 OOT 评估对比表与阈值 ROI 均为真实计算结果）。"

    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model=os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"),
        api_key=key,
        base_url="https://api.deepseek.com/v1",
        temperature=0.15,
        max_tokens=750,
        timeout=25.0,
    )
    payload = {
        "cleaning_report": cleaning_report,
        "leaderboard": leaderboard_df.to_dict(orient="records"),
    }
    sys_prompt = (
        "你是一位资深电商/支付风控算法专家。请严格依据提供的多模型 OOT 评估排行榜与数据清洗报告（严禁编造数字），用中文给出：\n"
        "1. 优先选用的 Baseline 模型及理由（综合 Recall@FPR<=2%、PR-AUC、PSI 稳定性与推理速度）；\n"
        "2. 线上 PASS/GRAY/BLOCK 阈值设定建议（如何平衡拦截资损与正常用户误杀率）；\n"
        "3. 下一步特征工程或超参调优的 2–3 条具体动作。"
    )
    try:
        msg = llm.invoke([("system", sys_prompt), ("human", json.dumps(payload, ensure_ascii=False, default=str))])
        return str(msg.content).strip()
    except Exception as exc:
        return f"⚠️ DeepSeek AI 选型建议调用失败：{exc}"


# ==================== Backward-Compatible CLI SOP Agents ====================

class FeatureBinningSOPAgent:
    """A2: Standardized Feature, Anti-Leakage OptBinning & Train-Only Graph SOP Agent."""

    def __init__(self, project_dir: Path) -> None:
        self.project_dir = project_dir

    def run(self, force_recompute: bool = False, include_woe_for_gbdt: bool = False) -> dict[str, Any]:
        from modeling.graph_features import run_graph_feature_pipeline
        from modeling.optbinning_scorecard import fit_and_transform_woe

        t0 = time.perf_counter()
        processed_dir = self.project_dir / "data" / "processed"
        models_dir = self.project_dir / "models"
        eval_dir = self.project_dir / "eval"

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

        bp_path = models_dir / "binning_process.pkl"
        if force_recompute or not bp_path.exists():
            tr = pd.read_parquet(processed_dir / "train.parquet")
            va = pd.read_parquet(processed_dir / "val.parquet")
            oo = pd.read_parquet(processed_dir / "oot.parquet")
            fit_and_transform_woe(tr, va, oo, models_dir, processed_dir, iv_min=0.05)

        gf_path = processed_dir / "graph_features.parquet"
        sg_path = eval_dir / "sample_subgraph.json"
        if force_recompute or not gf_path.exists() or not sg_path.exists():
            run_graph_feature_pipeline(self.project_dir)

        sg = json.loads(sg_path.read_text(encoding="utf-8"))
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
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


class AutoModelingSOPAgent:
    """A3: RD-Agent style Automated LightGBM/XGBoost Modeling & Production Gate Auditor."""

    def __init__(self, project_dir: Path) -> None:
        self.project_dir = project_dir

    def run(self, force_retrain: bool = False) -> dict[str, Any]:
        from modeling.train_ablation import run_ablation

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
            {"gate": "OOT ROC-AUC >= 0.90", "observed": lgb_m["roc_auc"], "passed": lgb_m["roc_auc"] >= MODELING_GATES["min_oot_roc_auc"]},
            {"gate": "OOT Recall@FPR<=2% >= 0.54", "observed": lgb_m["recall_at_fpr_2pct"], "passed": lgb_m["recall_at_fpr_2pct"] >= MODELING_GATES["min_oot_recall_at_fpr_2pct"]},
            {"gate": "Train->OOT 10-Bin PSI < 0.25", "observed": lgb_psi, "passed": lgb_psi < MODELING_GATES["max_train_oot_psi"]},
            {"gate": "Graph Feature Recall@2% Lift > +0.5pp", "observed": lgb_gain["recall_at_fpr_2pct"], "passed": lgb_gain["recall_at_fpr_2pct"] >= MODELING_GATES["min_graph_recall_lift"]},
        ]
        all_passed = all(g["passed"] for g in gates)
        return {
            "agent": "A3_AutoModelingSOPAgent",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "champion_model": "lightgbm_exp3_plus_graph",
            "status": "PASS" if all_passed else "NEEDS_ITERATION",
            "gates": gates,
            "business_impact_snapshot": bi.get("lgb_graph_at_fpr_2pct", {}),
            "next_rd_hypothesis": (
                "All production gates passed. Recommend decoupling 52 redundant WOE columns from GBDT feature input in next cycle."
                if all_passed
                else "One or more modeling gates failed; schedule feature drift pruning and hyperparameter sweep."
            ),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
