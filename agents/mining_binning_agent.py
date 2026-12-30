"""
FraudGraph-Risk-Agent Studio - Agent 2: Feature Mining, 5-Method Binning, Graph & Excel Export

Supports:
- 5 user-selectable binning algorithms:
  1. `optbinning` : Optimal monotonic binning (`optbinning>=1.1.0`)
  2. `quantile`   : Equal-frequency binning (等频分箱)
  3. `uniform`    : Equal-width binning (等距分箱)
  4. `chimerge`   : Bottom-up Chi-Square merging (卡方分箱)
  5. `tree`       : DecisionTreeClassifier supervised splits (决策树分箱)
- Core risk-mining metrics: Count, Dist%, Bad_Count, Bad_Rate, TGI, WOE, Bin_IV, Total_IV
- Train-Only Heterogeneous Entity Graph community mining (Louvain + TGI)
- Multi-sheet `.xlsx` Excel workbook export via `openpyxl`
- DeepSeek AI risk interpretation grounded strictly in computed tables
"""

from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import chi2_contingency
from sklearn.tree import DecisionTreeClassifier

from knowledge_base.build_kb import get_deepseek_api_key


BINNING_METHODS = ("optbinning", "quantile", "uniform", "chimerge", "tree")

BINNING_METHOD_LABELS = {
    "optbinning": "OptBinning (最优单调分箱)",
    "quantile": "Quantile (等频分箱)",
    "uniform": "Uniform (等距分箱)",
    "chimerge": "ChiMerge (卡方分箱)",
    "tree": "DecisionTree (决策树分箱)",
}


def _normalize_token(prefix: str, series: pd.Series) -> list[str | None]:
    if pd.api.types.is_numeric_dtype(series):
        non_null = series.dropna()
        if len(non_null) > 0 and np.all(np.floor(non_null) == non_null):
            clean = series.round().astype("Int64").astype(str).replace("<NA>", "")
        else:
            clean = series.astype("string").fillna("").astype(str)
    else:
        clean = series.astype("string").fillna("").str.strip().astype(str)
    return [f"{prefix}:{v}" if v and v.lower() != "nan" else None for v in clean.tolist()]


def _bin_sort_key(bin_label: str) -> tuple[int, float, str]:
    """Sort numeric interval labels monotonically by lower bound; place Missing/Special/OTHER last."""
    s = str(bin_label).strip()
    low = s.lower()
    if low in {"missing", "nan", "null"}:
        return (2, float("inf"), s)
    if low in {"special", "other"}:
        return (3, float("inf"), s)
    m = re.match(r"^[\(\[]\s*([+-]?(?:inf|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?))\s*,", s)
    if m:
        raw_lo = m.group(1).lower()
        val = float("-inf") if raw_lo in {"-inf", "-infinity"} else (float("inf") if raw_lo in {"inf", "+inf"} else float(raw_lo))
        return (0, val, s)
    try:
        return (0, float(s), s)
    except ValueError:
        return (1, 0.0, s)


def _summarize_assigned_bins(
    bin_labels: pd.Series,
    y: np.ndarray,
    feature: str,
    method: str,
) -> tuple[pd.DataFrame, float]:
    """Compute Count, Dist%, Bad_Count, Bad_Rate, TGI, WOE, Bin_IV, Total_IV from bin labels (monotonically ordered)."""
    total_n = max(len(y), 1)
    total_bad = int(y.sum())
    total_good = total_n - total_bad
    base_bad_rate = total_bad / total_n if total_n > 0 else 0.0

    tmp = pd.DataFrame({"Bin": bin_labels.astype(str), "_y": y})
    grouped = (
        tmp.groupby("Bin", sort=False, observed=False)["_y"]
        .agg(Count="count", Bad_Count="sum")
        .reset_index()
    )
    grouped["_sort_k"] = grouped["Bin"].map(_bin_sort_key)
    grouped = grouped.sort_values("_sort_k", kind="mergesort").drop(columns=["_sort_k"]).reset_index(drop=True)

    eps = 0.5
    n_bins = max(len(grouped), 1)
    rows: list[dict[str, Any]] = []
    total_iv = 0.0

    # If only 1 bin (e.g., constant or all-NaN feature), IV is strictly 0.0 and TGI is 100.0
    is_trivial = len(grouped) <= 1 or total_bad == 0 or total_good == 0

    for _, r in grouped.iterrows():
        cnt = int(r["Count"])
        bad = int(r["Bad_Count"])
        good = cnt - bad
        dist_pct = cnt / total_n
        bad_rate = bad / max(cnt, 1)

        if is_trivial:
            tgi = 100.0
            woe = 0.0
            bin_iv = 0.0
        else:
            tgi = (bad_rate / base_bad_rate) * 100.0 if base_bad_rate > 0 else 100.0
            # Laplace-smoothed good/bad proportions to guarantee finite WOE/IV
            good_pct = (good + eps) / (total_good + eps * n_bins)
            bad_pct = (bad + eps) / (total_bad + eps * n_bins)
            woe = float(np.log(good_pct / bad_pct))
            bin_iv = float((good_pct - bad_pct) * woe)
            total_iv += bin_iv

        rows.append(
            {
                "Feature": feature,
                "Method": method,
                "Bin": str(r["Bin"]),
                "Count": cnt,
                "Dist_Pct": round(dist_pct * 100.0, 2),
                "Bad_Count": bad,
                "Bad_Rate": round(bad_rate, 5),
                "TGI": round(float(tgi), 2),
                "WOE": round(float(woe), 5),
                "Bin_IV": round(float(bin_iv), 5),
            }
        )

    total_iv = round(float(total_iv), 5)
    for r in rows:
        r["Total_IV"] = total_iv

    out_df = pd.DataFrame(rows)
    return out_df, total_iv


def _midpoint_edges(uniq: np.ndarray) -> np.ndarray:
    """Build exact midpoint split edges for low-cardinality / binary numeric columns."""
    mids = (uniq[:-1] + uniq[1:]) / 2.0
    return np.concatenate(([-np.inf], mids, [np.inf]))


def _chimerge_edges(x_valid: np.ndarray, y_valid: np.ndarray, max_bins: int) -> np.ndarray:
    """Fast bottom-up ChiMerge over up to 50 initial quantile or discrete midpoint intervals."""
    uniq = np.unique(x_valid)
    if len(uniq) <= 1:
        return np.array([-np.inf, np.inf])
    if len(uniq) <= max_bins:
        return _midpoint_edges(uniq)

    if len(uniq) <= 50:
        edges = _midpoint_edges(uniq)
    else:
        init_k = min(50, max(max_bins * 4, 10))
        qs = np.linspace(0.0, 1.0, init_k + 1)
        q_edges = np.unique(np.quantile(x_valid, qs))
        if len(q_edges) <= 2:
            edges = _midpoint_edges(uniq[: min(len(uniq), 50)])
        else:
            edges = q_edges.copy()
            edges[0] = -np.inf
            edges[-1] = np.inf

    # Pre-bucket into initial intervals: [good_count, bad_count]
    idx = np.clip(np.searchsorted(edges[1:-1], x_valid, side="right"), 0, len(edges) - 2)
    n_cur = len(edges) - 1
    counts = np.zeros((n_cur, 2), dtype=np.float64)
    for b_i in range(n_cur):
        m = idx == b_i
        b_bad = float(y_valid[m].sum())
        counts[b_i, 1] = b_bad
        counts[b_i, 0] = float(m.sum()) - b_bad

    edges_list = edges.tolist()
    counts_list = counts.tolist()

    while len(counts_list) > max_bins:
        best_chi2 = np.inf
        best_pos = 0
        for i in range(len(counts_list) - 1):
            table = np.array([counts_list[i], counts_list[i + 1]], dtype=np.float64) + 1e-6
            chi2_stat = float(chi2_contingency(table, correction=False)[0])
            if chi2_stat < best_chi2:
                best_chi2 = chi2_stat
                best_pos = i
        # Merge best_pos and best_pos + 1
        merged = [
            counts_list[best_pos][0] + counts_list[best_pos + 1][0],
            counts_list[best_pos][1] + counts_list[best_pos + 1][1],
        ]
        counts_list[best_pos] = merged
        counts_list.pop(best_pos + 1)
        edges_list.pop(best_pos + 1)

    return np.array(edges_list, dtype=np.float64)


def _tree_edges(x_valid: np.ndarray, y_valid: np.ndarray, max_bins: int) -> np.ndarray:
    """Supervised DecisionTreeClassifier split thresholds."""
    min_leaf = max(5, int(len(x_valid) * 0.02))
    clf = DecisionTreeClassifier(max_leaf_nodes=max(2, max_bins), min_samples_leaf=min_leaf, random_state=42)
    clf.fit(x_valid.reshape(-1, 1), y_valid)
    thresholds = clf.tree_.threshold[clf.tree_.feature >= 0]
    splits = np.unique(np.sort(thresholds))
    if len(splits) == 0:
        return np.array([-np.inf, np.inf])
    return np.concatenate(([-np.inf], splits, [np.inf]))


def _format_cut_labels(series: pd.Series, edges: np.ndarray) -> pd.Series:
    """Assign readable interval labels and place NaNs in 'Missing'."""
    valid_mask = series.notna()
    labels = pd.Series("Missing", index=series.index, dtype="object")
    if not valid_mask.any():
        return labels
    if len(edges) <= 2:
        labels.loc[valid_mask] = "(-inf, +inf)"
        return labels
    cut_s = pd.cut(series[valid_mask].astype(np.float64), bins=edges, include_lowest=True)
    labels.loc[valid_mask] = cut_s.astype(str)
    return labels


def compute_binning_table(
    df_train: pd.DataFrame,
    feature: str,
    target_col: str,
    method: str = "optbinning",
    max_bins: int = 6,
) -> tuple[pd.DataFrame, float]:
    """
    Compute feature binning table with TGI, WOE, Bin_IV, and Total_IV using one of:
    `optbinning`, `quantile`, `uniform`, `chimerge`, `tree`.
    """
    if method not in BINNING_METHODS:
        raise ValueError(f"Unsupported binning method '{method}'. Choose from {BINNING_METHODS}.")
    if feature not in df_train.columns:
        raise KeyError(f"Feature '{feature}' not found in dataframe.")

    s = df_train[feature]
    y = pd.to_numeric(df_train[target_col], errors="coerce").fillna(0).astype(int).values
    is_numeric = pd.api.types.is_numeric_dtype(s)

    # Edge case: all NaN or single unique non-null value
    non_null = s.dropna()
    if len(non_null) == 0 or non_null.nunique() <= 1:
        lbls = pd.Series(np.where(s.isna(), "Missing", str(non_null.iloc[0]) if len(non_null) else "Missing"), index=s.index)
        return _summarize_assigned_bins(lbls, y, feature, method)

    # Categorical feature handling (top categories + Other + Missing, or OptimalBinning categorical)
    if not is_numeric:
        if method == "optbinning":
            try:
                from optbinning import OptimalBinning

                optb = OptimalBinning(name=feature, dtype="categorical", max_n_bins=max_bins, min_bin_size=0.02)
                arr = s.astype("object").where(s.notna(), np.nan).values
                optb.fit(arr, y)
                lbls = pd.Series(optb.transform(arr, metric="bins"), index=s.index)
                return _summarize_assigned_bins(lbls, y, feature, method)
            except Exception:
                pass
        # Group rare categories into 'OTHER' beyond max_bins - 1
        top_cats = s.dropna().astype(str).value_counts().head(max(2, max_bins - 1)).index.tolist()
        lbls = s.astype("string").fillna("Missing").astype(str).map(
            lambda v: v if (v == "Missing" or v in top_cats) else "OTHER"
        )
        return _summarize_assigned_bins(lbls, y, feature, method)

    # Numeric feature handling across all 5 methods
    x_num = pd.to_numeric(s, errors="coerce")
    valid_mask = x_num.notna().values
    x_valid = x_num.values[valid_mask].astype(np.float64)
    y_valid = y[valid_mask]

    if method == "optbinning":
        try:
            from optbinning import OptimalBinning

            optb = OptimalBinning(name=feature, dtype="numerical", max_n_bins=max_bins, min_bin_size=0.02)
            optb.fit(x_num.values, y)
            lbls = pd.Series(optb.transform(x_num.values, metric="bins"), index=s.index)
            return _summarize_assigned_bins(lbls, y, feature, method)
        except Exception:
            method_fallback = "quantile"
            edges = np.unique(np.quantile(x_valid, np.linspace(0.0, 1.0, max_bins + 1)))
            if len(edges) >= 2:
                edges[0], edges[-1] = -np.inf, np.inf
            lbls = _format_cut_labels(x_num, edges)
            return _summarize_assigned_bins(lbls, y, feature, method_fallback)

    if method == "quantile":
        uniq = np.unique(x_valid)
        if len(uniq) <= max_bins:
            edges = _midpoint_edges(uniq) if len(uniq) > 1 else np.array([-np.inf, np.inf])
        else:
            edges = np.unique(np.quantile(x_valid, np.linspace(0.0, 1.0, max_bins + 1)))
            if len(edges) > 2:
                edges[0], edges[-1] = -np.inf, np.inf
            else:
                edges = _midpoint_edges(uniq)
        lbls = _format_cut_labels(x_num, edges)
    elif method == "uniform":
        uniq = np.unique(x_valid)
        if len(uniq) <= max_bins:
            edges = _midpoint_edges(uniq) if len(uniq) > 1 else np.array([-np.inf, np.inf])
        else:
            lo, hi = float(x_valid.min()), float(x_valid.max())
            edges = np.linspace(lo, hi, max_bins + 1) if hi > lo else np.array([-np.inf, np.inf])
            if len(edges) > 2:
                edges[0], edges[-1] = -np.inf, np.inf
        lbls = _format_cut_labels(x_num, edges)
    elif method == "chimerge":
        edges = _chimerge_edges(x_valid, y_valid, max_bins=max_bins)
        lbls = _format_cut_labels(x_num, edges)
    elif method == "tree":
        edges = _tree_edges(x_valid, y_valid, max_bins=max_bins)
        lbls = _format_cut_labels(x_num, edges)
    else:
        raise ValueError(f"Unknown method: {method}")

    return _summarize_assigned_bins(lbls, y, feature, method)


def build_binning_plotly_chart(bin_df: pd.DataFrame, feature: str) -> go.Figure:
    """Dual-axis chart: Bin Count bars + Bad_Rate & TGI line."""
    fig = go.Figure()
    if bin_df is None or bin_df.empty:
        return fig

    x_vals = bin_df["Bin"].astype(str).tolist()
    fig.add_trace(
        go.Bar(
            x=x_vals,
            y=bin_df["Count"],
            name="样本数 (Count)",
            marker_color="#38bdf8",
            opacity=0.78,
            yaxis="y",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=bin_df["TGI"],
            name="风险 TGI (基线=100)",
            mode="lines+markers+text",
            text=[f"{v:.0f}" for v in bin_df["TGI"]],
            textposition="top center",
            line=dict(color="#f97316", width=2.5),
            marker=dict(size=8),
            yaxis="y2",
        )
    )
    fig.add_hline(y=100, line_dash="dash", line_color="#94a3b8", yref="y2", annotation_text="TGI=100 基线")

    total_iv = float(bin_df["Total_IV"].iloc[0]) if "Total_IV" in bin_df.columns else 0.0
    method = str(bin_df["Method"].iloc[0]) if "Method" in bin_df.columns else ""
    fig.update_layout(
        title=f"{feature} ({method}) · Total IV = {total_iv:.4f}",
        template="plotly_dark",
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0b101b",
        height=350,
        margin=dict(l=50, r=55, t=50, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        yaxis=dict(title="样本数 (Count)", gridcolor="#24324a"),
        yaxis2=dict(title="TGI (基线=100)", overlaying="y", side="right", showgrid=False),
        xaxis=dict(title="分箱区间 (Bin)", tickangle=-18),
    )
    return fig


def mine_entity_communities(
    df_train: pd.DataFrame,
    entity_cols: list[str],
    target_col: str,
    top_k: int = 15,
) -> pd.DataFrame:
    """Build Train-Only entity co-occurrence graph and rank high-risk Louvain communities by TGI."""
    valid_cols = [c for c in entity_cols if c in df_train.columns]
    if not valid_cols:
        return pd.DataFrame(
            columns=["Community_ID", "Node_Count", "Tx_Count", "Fraud_Count", "Fraud_Rate", "TGI", "Sample_Entities"]
        )

    y = pd.to_numeric(df_train[target_col], errors="coerce").fillna(0).astype(int).values
    base_fr = float(y.mean()) if len(y) > 0 else 0.0

    tokenized = {col: _normalize_token(col.lower(), df_train[col]) for col in valid_cols}
    edge_weights: dict[tuple[str, str], int] = defaultdict(int)
    node_set: set[str] = set()

    for idx in range(len(df_train)):
        present = [tokenized[c][idx] for c in valid_cols if tokenized[c][idx] is not None]
        for n in present:
            node_set.add(n)
        for i in range(len(present)):
            for j in range(i + 1, len(present)):
                u, v = present[i], present[j]
                e = (u, v) if u < v else (v, u)
                edge_weights[e] += 1

    if not node_set:
        return pd.DataFrame(
            columns=["Community_ID", "Node_Count", "Tx_Count", "Fraud_Count", "Fraud_Rate", "TGI", "Sample_Entities"]
        )

    nodes = sorted(node_set)
    node_to_comm: dict[str, int] = {}

    try:
        import igraph as ig

        n2i = {n: i for i, n in enumerate(nodes)}
        edges_idx = [(n2i[u], n2i[v]) for (u, v) in edge_weights.keys()]
        weights = [float(w) for w in edge_weights.values()]
        g = ig.Graph(n=len(nodes), edges=edges_idx, directed=False)
        louvain = g.community_multilevel(weights=weights) if edges_idx else None
        membership = louvain.membership if louvain is not None else list(range(len(nodes)))
        for n, cid in zip(nodes, membership):
            node_to_comm[n] = int(cid)
    except Exception:
        nx_g = nx.Graph()
        nx_g.add_nodes_from(nodes)
        for (u, v), w in edge_weights.items():
            nx_g.add_edge(u, v, weight=float(w))
        comms = nx.community.louvain_communities(nx_g, weight="weight", seed=42)
        for cid, members in enumerate(comms):
            for n in members:
                node_to_comm[n] = int(cid)

    comm_members: dict[int, list[str]] = defaultdict(list)
    for n, cid in node_to_comm.items():
        comm_members[cid].append(n)

    comm_tx: dict[int, int] = defaultdict(int)
    comm_bad: dict[int, int] = defaultdict(int)
    for idx in range(len(df_train)):
        anchor = next((tokenized[c][idx] for c in valid_cols if tokenized[c][idx] is not None), None)
        if anchor is not None and anchor in node_to_comm:
            cid = node_to_comm[anchor]
            comm_tx[cid] += 1
            comm_bad[cid] += int(y[idx])

    rows = []
    for cid, members in comm_members.items():
        tx_c = comm_tx.get(cid, 0)
        if tx_c < 3:
            continue
        bad_c = comm_bad.get(cid, 0)
        fr = bad_c / max(tx_c, 1)
        tgi = (fr / base_fr) * 100.0 if base_fr > 0 else 100.0
        rows.append(
            {
                "Community_ID": int(cid),
                "Node_Count": int(len(members)),
                "Tx_Count": int(tx_c),
                "Fraud_Count": int(bad_c),
                "Fraud_Rate": round(fr, 5),
                "TGI": round(tgi, 2),
                "Sample_Entities": ", ".join(members[:5]),
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        return pd.DataFrame(
            columns=["Community_ID", "Node_Count", "Tx_Count", "Fraud_Count", "Fraud_Rate", "TGI", "Sample_Entities"]
        )
    out = out.sort_values(by=["TGI", "Fraud_Count"], ascending=[False, False]).head(top_k).reset_index(drop=True)
    return out


def export_mining_excel(
    binning_df: pd.DataFrame,
    iv_summary_df: pd.DataFrame,
    community_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Export 3-sheet styled `.xlsx` risk mining workbook via openpyxl."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()
    sheets = [
        ("Binning_TGI_IV_WOE", binning_df),
        ("Feature_IV_Summary", iv_summary_df),
        ("Graph_Communities", community_df),
    ]
    header_fill = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
    header_font = Font(color="F8FAFC", bold=True)

    for idx, (sheet_name, df) in enumerate(sheets):
        ws = wb.active if idx == 0 else wb.create_sheet(title=sheet_name)
        ws.title = sheet_name
        safe_df = df if df is not None and not df.empty else pd.DataFrame({"Note": ["No records generated yet"]})
        cols = list(safe_df.columns)
        ws.append(cols)
        for col_i in range(1, len(cols) + 1):
            cell = ws.cell(row=1, column=col_i)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center")

        for row_vals in safe_df.itertuples(index=False, name=None):
            ws.append([None if pd.isna(v) else (float(v) if isinstance(v, np.floating) else (int(v) if isinstance(v, np.integer) else v)) for v in row_vals])

        for col_cells in ws.columns:
            max_len = max(len(str(c.value or "")) for c in col_cells)
            ws.column_dimensions[col_cells[0].column_letter].width = min(42, max(12, max_len + 3))

    wb.save(output_path)
    return output_path


def interpret_mining_risks_ai(
    iv_summary_df: pd.DataFrame,
    binning_df: pd.DataFrame,
    community_df: pd.DataFrame,
    api_key: str | None = None,
) -> str:
    """Use DeepSeek LLM to interpret real TGI/IV/WOE & Louvain community risks without hallucination."""
    key = (api_key or "").strip() if api_key is not None else (get_deepseek_api_key() or "")
    if not key:
        return "⚠️ 未配置 DEEPSEEK_API_KEY（已跳过 AI 解读；以上 TGI / IV / WOE 分箱表、Louvain 图谱人群及 Excel 导出均为真实确定性计算结果）。"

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
        "iv_summary": iv_summary_df.head(10).to_dict(orient="records") if iv_summary_df is not None else [],
        "high_tgi_bins": (
            binning_df.sort_values("TGI", ascending=False).head(8).to_dict(orient="records")
            if binning_df is not None and not binning_df.empty
            else []
        ),
        "top_risk_communities": community_df.head(5).to_dict(orient="records") if community_df is not None else [],
    }
    sys_prompt = (
        "你是一位资深电商/互联网支付风控挖掘专家。请严格基于用户提供的真实 IV、WOE、TGI 分箱和 Louvain 社区数据，"
        "用中文输出精炼的风险洞察报告（禁止编造表中不存在的数字）：\n"
        "1. 核心高区分度特征解读（重点看 IV > 0.1 及 TGI > 150 的高危区间）；\n"
        "2. 图谱团伙聚集风险提示；\n"
        "3. 可直接落地的 2–3 条风控衍生特征或冷启动拦截规则建议。"
    )
    try:
        msg = llm.invoke([("system", sys_prompt), ("human", json.dumps(payload, ensure_ascii=False, default=str))])
        return str(msg.content).strip()
    except Exception as exc:
        return f"⚠️ DeepSeek AI 解读调用失败：{exc}"
