"""
FraudGraph Risk Agent Studio — Live 4-Agent Interactive Gradio App (Colab + Drive)

4 Standardized RiskOps Agents sharing one live DuckDB / Model / Graph / WikiRAG session:
  1. SQL Data & WikiRAG Agent        (Natural language -> DuckDB -> Auto Plotly Chart -> WikiRAG)
  2. Feature Mining & Binning Agent  (5 binning methods -> TGI/IV/WOE -> Louvain Graph -> .xlsx -> AI Risk Read)
  3. Model Training SOP Agent        (OOT Clean -> Select LR/RF/XGB/LGB -> Threshold FPR/ROI -> AI Advisor)
  4. Graph Forensics & Critic Agent  (2-3 Hop Plotly Graph -> Prosecutor vs Critic -> YAML/DSL -> Live HITL)
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import dataclass, field
import inspect
import json
import os
from pathlib import Path
import tempfile
from typing import Any
import uuid

import networkx as nx
import numpy as np
import pandas as pd

from agents.mining_binning_agent import (
    BINNING_METHOD_LABELS,
    BINNING_METHODS,
    build_binning_plotly_chart,
    compute_binning_table,
    export_mining_excel,
    interpret_mining_risks_ai,
    mine_entity_communities,
)
from agents.modeling_sop_agent import (
    SUPPORTED_MODELS,
    advise_baseline_model_ai,
    build_roc_pr_plotly,
    evaluate_threshold_live,
    load_590k_benchmark_summary,
    run_interactive_modeling_sop,
)
from agents.sql_wiki_agent import SQLWikiDataAgent
from agents.workflow import FraudInvestigationWorkflow, build_plotly_subgraph
from feedback_loop.writeback import propagate_fraud_label_local
from knowledge_base.build_kb import get_deepseek_api_key, resolve_project_dir
from knowledge_base.wiki_store import ingest_fp_case_to_wiki, ingest_sql_finding_to_wiki, init_wiki_store


def infer_default_columns(df: pd.DataFrame) -> dict[str, Any]:
    """Auto-detect standard IEEE-CIS columns or sensible fallbacks on arbitrary uploaded CSVs."""
    cols = list(df.columns)
    lower_map = {c.lower(): c for c in cols}

    def _pick(candidates: list[str]) -> str | None:
        for cand in candidates:
            if cand in cols:
                return cand
            if cand.lower() in lower_map:
                return lower_map[cand.lower()]
        return None

    target_col = _pick(["isFraud", "isfraud", "label", "target", "fraud", "y"])
    if target_col is None:
        # Pick first binary 0/1 numeric column if present
        for c in cols:
            if pd.api.types.is_numeric_dtype(df[c]) and set(df[c].dropna().unique()).issubset({0, 1}):
                target_col = c
                break
    target_col = target_col or (cols[-1] if cols else "")

    time_col = _pick(["TransactionDT", "timestamp", "event_time", "dt", "time", "date"])
    amount_col = _pick(["TransactionAmt", "amount", "amt", "price", "gmv"])
    id_col = _pick(["TransactionID", "tx_id", "order_id", "id"])

    entity_defaults = [c for c in ("card1", "DeviceInfo", "P_emaildomain", "addr1") if c in cols]
    if not entity_defaults:
        entity_defaults = [
            c for c in cols
            if c not in {target_col, time_col, amount_col, id_col}
            and (df[c].dtype == "object" or str(df[c].dtype) == "string" or df[c].nunique() < max(500, len(df) * 0.2))
        ][:4]

    mining_defaults = [
        c for c in ("TransactionAmt", "C1", "C5", "D1", "uid_card_addr_tx_cnt", "P_emaildomain")
        if c in cols
    ]
    if not mining_defaults:
        mining_defaults = [c for c in cols if c not in {target_col, time_col, id_col}][:6]

    return {
        "target_col": target_col,
        "time_col": time_col,
        "amount_col": amount_col,
        "id_col": id_col,
        "entity_cols": entity_defaults,
        "mining_cols": mining_defaults,
    }


def compute_gray_threshold(t2: float) -> float:
    """Shared GRAY threshold helper ensuring 0 <= T1 < T2 for every valid slider value."""
    t2_f = float(t2)
    return max(0.0, round(min(t2_f * 0.5, t2_f - 0.005), 4))


STUDIO_CSS = """
:root, body, .dark, .gradio-container {
  --body-background-fill: #090d16 !important;
  --background-fill-primary: #0f172a !important;
  --background-fill-secondary: #131c2e !important;
  --block-background-fill: #0f172a !important;
  --block-border-color: #1e293b !important;
  --block-label-background-fill: #1e293b !important;
  --block-label-text-color: #94a3b8 !important;
  --block-title-text-color: #e2e8f0 !important;
  --body-text-color: #e2e8f0 !important;
  --body-text-color-subdued: #94a3b8 !important;
  --input-background-fill: #0b1220 !important;
  --input-border-color: #334155 !important;
  --table-even-background-fill: #0f172a !important;
  --table-odd-background-fill: #162033 !important;
  --table-border-color: #1e293b !important;
  --table-row-focus: #1e293b !important;
  --checkbox-background-color: #1e293b !important;
  --checkbox-background-color-selected: #0284c7 !important;
  --checkbox-border-color: #475569 !important;
  --checkbox-label-background-fill: #1e293b !important;
  --checkbox-label-background-fill-selected: #0369a1 !important;
  --checkbox-label-text-color: #e2e8f0 !important;
  --checkbox-label-text-color-selected: #ffffff !important;
  --button-secondary-background-fill: #1e293b !important;
  --button-secondary-background-fill-hover: #334155 !important;
  --button-secondary-border-color: #334155 !important;
  --button-secondary-text-color: #e2e8f0 !important;
  --button-cancel-background-fill: #7f1d1d !important;
  --button-cancel-text-color: #fecaca !important;
  --code-background-fill: #1e293b !important;
  --border-color-primary: #1e293b !important;
  --panel-background-fill: #0f172a !important;
}
body, .gradio-container {
  background-color: #090d16 !important;
  color: #e2e8f0 !important;
  max-width: 1420px !important;
  width: 97% !important;
  margin: 0 auto !important;
}
.gradio-container table, .gradio-container thead, .gradio-container tbody,
.gradio-container tr, .gradio-container th, .gradio-container td {
  background-color: #0f172a !important;
  color: #e2e8f0 !important;
  border-color: #1e293b !important;
}
.gradio-container tbody tr:nth-child(even) td { background-color: #162033 !important; }
.gradio-container thead th { background-color: #1e293b !important; color: #38bdf8 !important; font-weight: 600 !important; }
.gradio-container code, .gradio-container pre {
  background-color: #1e293b !important;
  color: #7dd3fc !important;
  border: 1px solid #334155 !important;
  border-radius: 4px !important;
  padding: 1px 5px !important;
}
.gradio-container .token, .gradio-container .wrap-inner .token {
  background-color: #1e293b !important;
  color: #e2e8f0 !important;
  border: 1px solid #38bdf8 !important;
}
.gradio-container .file-preview, .gradio-container .file-preview * {
  background-color: #162033 !important;
  color: #e2e8f0 !important;
}
.gradio-container .tab-nav button {
  color: #94a3b8 !important;
  background-color: #0f172a !important;
  border-color: #1e293b !important;
}
.gradio-container .tab-nav button.selected {
  color: #38bdf8 !important;
  border-bottom: 2px solid #38bdf8 !important;
  background-color: #131c2e !important;
  font-weight: 700 !important;
}
button.primary {
  background: linear-gradient(90deg, #0284c7, #38bdf8) !important;
  color: #090d16 !important;
  font-weight: 700 !important;
}
button.stop {
  background: linear-gradient(90deg, #991b1b, #dc2626) !important;
  color: #ffffff !important;
  font-weight: 700 !important;
}
"""


def _build_studio_theme():
    import gradio as gr

    try:
        return gr.themes.Base(
            primary_hue="sky",
            secondary_hue="indigo",
            neutral_hue="slate",
        ).set(
            body_background_fill="#090d16",
            body_background_fill_dark="#090d16",
            block_background_fill="#0f172a",
            block_background_fill_dark="#0f172a",
            block_border_color="#1e293b",
            block_border_color_dark="#1e293b",
            body_text_color="#e2e8f0",
            body_text_color_dark="#e2e8f0",
            block_label_text_color="#94a3b8",
            block_label_text_color_dark="#94a3b8",
            input_background_fill="#0b101b",
            input_background_fill_dark="#0b101b",
        )
    except Exception:
        return None


@dataclass
class StudioSession:
    project_dir: Path
    active_df: pd.DataFrame | None = None
    data_source_label: str = "未载入"
    target_col: str = "isFraud"
    time_col: str | None = "TransactionDT"
    amount_col: str | None = "TransactionAmt"
    id_col: str | None = "TransactionID"
    entity_cols: list[str] = field(default_factory=lambda: ["card1", "DeviceInfo", "P_emaildomain", "addr1"])
    sql_agent: SQLWikiDataAgent | None = None
    last_sql_result: dict[str, Any] | None = None
    last_mining_binning: pd.DataFrame | None = None
    last_mining_iv: pd.DataFrame | None = None
    last_mining_comm: pd.DataFrame | None = None
    modeling_state: dict[str, Any] | None = None
    active_model_name: str | None = None
    active_threshold_t2: float = 0.25
    last_investigation: dict[str, Any] | None = None
    binning_artifact: Any = None

    def reset_downstream(self, keep_binning_artifact: bool = False) -> None:
        """Clear stale SQL, Mining, Modeling & Investigation state whenever a new dataset is loaded."""
        self.last_sql_result = None
        self.last_mining_binning = None
        self.last_mining_iv = None
        self.last_mining_comm = None
        self.modeling_state = None
        self.active_model_name = None
        self.active_threshold_t2 = 0.25
        self.last_investigation = None
        if not keep_binning_artifact:
            self.binning_artifact = None


SQL_QUICK_PROMPTS = {
    "高危邮箱欺诈率与资损": (
        "统计 active_data 中交易笔数 >= 20 的 P_emaildomain 的欺诈率与欺诈总金额 Top 8",
        """SELECT COALESCE(P_emaildomain, 'MISSING') AS email_domain, COUNT(*) AS tx_cnt,
SUM(CAST(isFraud AS BIGINT)) AS fraud_cnt,
ROUND(AVG(CAST(isFraud AS DOUBLE)), 5) AS fraud_rate,
ROUND(SUM(CASE WHEN isFraud = 1 THEN TransactionAmt ELSE 0 END), 2) AS fraud_usd
FROM active_data GROUP BY 1 HAVING COUNT(*) >= 20
ORDER BY fraud_rate DESC, fraud_usd DESC LIMIT 8""",
    ),
    "冷启动 vs 老客风险": (
        "对比 active_data 中冷启动实体与老客的欺诈率和平均客单价",
        """SELECT CASE WHEN uid_card_addr_tx_cnt = 0 THEN 'cold_start (0)'
WHEN uid_card_addr_tx_cnt BETWEEN 1 AND 4 THEN 'warm (1-4)'
ELSE 'loyal (5+)' END AS entity_tenure,
COUNT(*) AS tx_cnt, SUM(CAST(isFraud AS BIGINT)) AS fraud_cnt,
ROUND(AVG(CAST(isFraud AS DOUBLE)), 5) AS fraud_rate,
ROUND(AVG(TransactionAmt), 2) AS avg_amt_usd
FROM active_data GROUP BY 1 ORDER BY fraud_rate DESC""",
    ),
    "金额分档欺诈聚集": (
        "按金额区间 (<50, 50-200, 200-500, >=500) 统计 active_data 的欺诈率与资损分布",
        """SELECT CASE WHEN TransactionAmt < 50 THEN '1_micro (<$50)'
WHEN TransactionAmt < 200 THEN '2_standard ($50-$200)'
WHEN TransactionAmt < 500 THEN '3_elevated ($200-$500)'
ELSE '4_high_ticket (>=$500)' END AS amt_band,
COUNT(*) AS tx_cnt, SUM(CAST(isFraud AS BIGINT)) AS fraud_cnt,
ROUND(AVG(CAST(isFraud AS DOUBLE)), 5) AS fraud_rate,
ROUND(SUM(CASE WHEN isFraud = 1 THEN TransactionAmt ELSE 0 END), 2) AS fraud_usd
FROM active_data GROUP BY 1 ORDER BY 1""",
    ),
    "设备类型风险对比": (
        "按 DeviceType 对比 active_data 中移动端、桌面端与缺失设备字段的欺诈率",
        """SELECT COALESCE(DeviceType, 'MISSING') AS device_type,
COUNT(*) AS tx_cnt, SUM(CAST(isFraud AS BIGINT)) AS fraud_cnt,
ROUND(AVG(CAST(isFraud AS DOUBLE)), 5) AS fraud_rate,
ROUND(SUM(CASE WHEN isFraud = 1 THEN TransactionAmt ELSE 0 END), 2) AS fraud_usd
FROM active_data GROUP BY 1 ORDER BY fraud_rate DESC LIMIT 10""",
    ),
}


def _read_wiki_catalog_df(project_dir: Path) -> pd.DataFrame:
    cat_path = project_dir / "knowledge_base" / "wiki" / "wiki_catalog.json"
    if not cat_path.exists():
        init_wiki_store(project_dir)
    if not cat_path.exists():
        return pd.DataFrame(columns=["doc_id", "category", "title"])
    pages = json.loads(cat_path.read_text(encoding="utf-8"))
    return pd.DataFrame([{"doc_id": p["doc_id"], "category": p["category"], "title": p["title"]} for p in pages])


def _load_ieee_slice(project_dir: Path, preset: str) -> tuple[pd.DataFrame, str]:
    proc = project_dir / "data" / "processed"
    va_p, oo_p, tr_p = proc / "val.parquet", proc / "oot.parquet", proc / "train.parquet"
    if not oo_p.exists() and not tr_p.exists():
        raise FileNotFoundError(
            f"未在 {proc} 找到预处理后的 IEEE-CIS Parquet 文件；请先运行 Stage 1 预处理，或直接上传自定义 CSV/Parquet。"
        )
    if preset == "OOT 全量 (88,581 行)" and oo_p.exists():
        df = pd.read_parquet(oo_p)
        return df, f"IEEE-CIS 连续 OOT ({len(df):,} 行)"

    cap = 20000 if "20,000" in preset else (50000 if "50,000" in preset else 100000)
    # Use a contiguous chronological slice without skipping `val.parquet` or crossing the train-UID self-count boundary
    if oo_p.exists():
        oo_df = pd.read_parquet(oo_p)
        if cap <= len(oo_df):
            sliced = oo_df.head(cap).reset_index(drop=True)
            return sliced, f"IEEE-CIS 连续时序切片 ({len(sliced):,} 行)"
        if va_p.exists():
            va_df = pd.read_parquet(va_p)
            need = cap - len(oo_df)
            combined = pd.concat([va_df.tail(need), oo_df], ignore_index=True)
            if "TransactionDT" in combined.columns:
                combined = combined.sort_values(["TransactionDT", "TransactionID"]).reset_index(drop=True)
            return combined, f"IEEE-CIS 连续 Val+OOT ({len(combined):,} 行)"
        return oo_df.reset_index(drop=True), f"IEEE-CIS 连续 OOT ({len(oo_df):,} 行)"

    tr_df = pd.read_parquet(tr_p).tail(cap).reset_index(drop=True)
    return tr_df, f"IEEE-CIS 连续 Train ({len(tr_df):,} 行)"


def build_risk_studio(project_dir: Path | None = None):
    """Construct the unified 4-Tab interactive Gradio RiskOps Studio with per-browser session isolation."""
    import gradio as gr

    proj = (project_dir or resolve_project_dir()).resolve()
    init_wiki_store(proj)

    # Load Drive IEEE-CIS OptBinning artifact once (read-only template, attached only for IEEE-CIS presets)
    ieee_binning_artifact = None
    bp_path = proj / "models" / "binning_process.pkl"
    if bp_path.exists():
        try:
            import pickle

            with open(bp_path, "rb") as f:
                ieee_binning_artifact = pickle.load(f)
        except Exception:
            ieee_binning_artifact = None

    session_pool: OrderedDict[str, StudioSession] = OrderedDict()
    max_sessions = 8

    def _get_session(sid: str | None) -> tuple[str, StudioSession]:
        if sid and sid in session_pool:
            session_pool.move_to_end(sid)
            return sid, session_pool[sid]
        new_sid = sid or uuid.uuid4().hex
        s = StudioSession(project_dir=proj)
        s.sql_agent = SQLWikiDataAgent(project_dir=proj, use_llm=True)
        session_pool[new_sid] = s
        while len(session_pool) > max_sessions:
            session_pool.popitem(last=False)
        return new_sid, s

    env_key_detected = bool(get_deepseek_api_key())

    def _resolve_key(ui_key: str | None) -> str:
        # Never mutate global os.environ so user-entered keys stay isolated to the caller's request
        k = (ui_key or "").strip()
        return k if k else (get_deepseek_api_key() or "")

    def _after_load_df(sid: str | None, df: pd.DataFrame, label: str, is_ieee: bool):
        sid, sess = _get_session(sid)
        sess.reset_downstream(keep_binning_artifact=False)
        sess.binning_artifact = ieee_binning_artifact if is_ieee else None
        sess.active_df = df
        sess.data_source_label = label
        defaults = infer_default_columns(df)
        sess.target_col = defaults["target_col"]
        sess.time_col = defaults["time_col"]
        sess.amount_col = defaults["amount_col"]
        sess.id_col = defaults["id_col"]
        sess.entity_cols = defaults["entity_cols"]
        sess.sql_agent.register_dataframe(df, "active_data")

        cols = list(df.columns)
        opt_cols = ["(无)"] + cols
        fr_str = ""
        if sess.target_col in df.columns:
            fr = float(pd.to_numeric(df[sess.target_col], errors="coerce").fillna(0).mean())
            fr_str = f" · 正样本/欺诈率 **{fr*100:.2f}%**"
        status_md = f"✅ **已入库 DuckDB (`active_data`)**：{label} · **{len(df):,} 行 × {df.shape[1]} 列**{fr_str}"
        return (
            sid,
            status_md,
            gr.update(choices=cols, value=sess.target_col),
            gr.update(choices=opt_cols, value=sess.time_col or "(无)"),
            gr.update(choices=opt_cols, value=sess.amount_col or "(无)"),
            gr.update(choices=opt_cols, value=sess.id_col or "(无)"),
            gr.update(choices=cols, value=sess.entity_cols),
            gr.update(choices=cols, value=defaults["mining_cols"]),
            gr.update(choices=cols, value=sess.entity_cols),
        )

    def on_load_builtin(sid: str | None, preset: str):
        try:
            df, label = _load_ieee_slice(proj, preset)
            return _after_load_df(sid, df, label, is_ieee=True)
        except Exception as exc:
            err = f"❌ 载入失败：{exc}"
            return (sid, err, gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update())

    def on_upload_file(sid: str | None, file_obj):
        if file_obj is None:
            return (sid, "⚠️ 请先选择 CSV 或 Parquet 文件。", gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update())
        fpath = Path(file_obj.name if hasattr(file_obj, "name") else str(file_obj))
        try:
            df = pd.read_parquet(fpath) if fpath.suffix.lower() == ".parquet" else pd.read_csv(fpath)
            return _after_load_df(sid, df, f"自定义上传: {fpath.name}", is_ieee=False)
        except Exception as exc:
            return (sid, f"❌ 文件解析失败：{exc}", gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update())

    def on_update_schema(sid: str | None, t_col, tm_col, a_col, i_col, e_cols):
        sid, sess = _get_session(sid)
        sess.target_col = t_col
        sess.time_col = None if tm_col == "(无)" else tm_col
        sess.amount_col = None if a_col == "(无)" else a_col
        sess.id_col = None if i_col == "(无)" else i_col
        sess.entity_cols = list(e_cols or [])
        return (
            sid,
            f"✅ 字段映射已更新：目标=`{sess.target_col}` · 时间=`{sess.time_col}` · 金额=`{sess.amount_col}` · 实体=`{sess.entity_cols}`",
        )

    # ---------- Agent 1 Callbacks ----------
    def on_sql_run(sid: str | None, question: str, custom_sql: str, optimize_on: bool, ui_key: str):
        sid, sess = _get_session(sid)
        if sess.active_df is None:
            return (sid, "", "⚠️ 请先在顶部载入内置数据或上传 CSV/Parquet。", None, pd.DataFrame(), _read_wiki_catalog_df(proj))
        try:
            res = sess.sql_agent.run_interactive_query(
                question=question,
                custom_sql=custom_sql,
                optimize_sql=optimize_on,
                api_key=_resolve_key(ui_key),
            )
            sess.last_sql_result = res
            tips_md = "\n".join(f"- {t}" for t in res["optimization_tips"])
            trunc_note = f"（已截断展示前 {len(res['df_result'])} 行）" if res.get("truncated") else ""
            meta_md = (
                f"**Harness 护栏**：`{res['sql_guard']['reason']}` · **来源**：`{res['sql_source']}` · "
                f"**耗时**：`{res['latency_ms']} ms` · **返回行数**：`{res['row_count']}`{trunc_note}\n\n"
                f"**引用 WikiRAG**：`{', '.join(res['wiki_context_used'])}`\n\n"
                f"**SQL 优化建议**：\n{tips_md}\n\n"
                f"**LLM 状态**：{res['llm_status']}"
            )
            return (sid, res["sql"], meta_md, res["chart_fig"], res["df_result"], _read_wiki_catalog_df(proj))
        except Exception as exc:
            return (sid, custom_sql, f"❌ 执行被拦截或失败：{exc}", None, pd.DataFrame(), _read_wiki_catalog_df(proj))

    def on_save_wiki(sid: str | None, title: str, metric_def: str):
        sid, sess = _get_session(sid)
        if not sess.last_sql_result:
            return sid, "⚠️ 请先执行一次 SQL 查询，再将验证通过的 SQL 与口径沉淀到 WikiRAG。", _read_wiki_catalog_df(proj)
        r = sess.last_sql_result
        t = (title or "").strip() or (r["question"][:42] if r.get("question") else "Custom Risk Metric")
        mdef = (metric_def or "").strip() or f"Verified SQL metric compiled from Studio: {t}"
        preview = r["df_result"].head(5).to_dict(orient="records") if isinstance(r.get("df_result"), pd.DataFrame) else []
        out = ingest_sql_finding_to_wiki(
            title=t,
            question=r.get("question", t),
            sql=r["sql"],
            metric_definition=mdef,
            result_preview=preview,
            project_dir=proj,
        )
        return (
            sid,
            f"✅ 已沉淀至 WikiRAG：`knowledge_base/wiki/{out['written_page']}`（当前知识库共 **{out['wiki_total_pages']}** 篇文档）",
            _read_wiki_catalog_df(proj),
        )

    # ---------- Agent 2 Callbacks ----------
    def on_run_binning(sid: str | None, features: list[str], method: str, max_bins: int):
        sid, sess = _get_session(sid)
        if sess.active_df is None:
            return (sid, pd.DataFrame(), pd.DataFrame(), None, "⚠️ 请先在顶部载入数据。")
        if not features:
            return (sid, pd.DataFrame(), pd.DataFrame(), None, "⚠️ 请至少选择 1 个挖掘特征。")
        df = sess.active_df
        # Strictly fit binning on chronological first 70% (train slice) to avoid leakage
        if sess.time_col and sess.time_col in df.columns:
            sort_cols = [sess.time_col] + ([sess.id_col] if sess.id_col and sess.id_col in df.columns else [])
            df_sorted = df.sort_values(sort_cols).reset_index(drop=True)
        else:
            df_sorted = df.reset_index(drop=True)
        tr_slice = df_sorted.iloc[: max(int(len(df_sorted) * 0.70), 20)]

        all_bins = []
        iv_rows = []
        first_fig = None
        for idx, feat in enumerate(features):
            try:
                bdf, total_iv = compute_binning_table(
                    tr_slice, feat, sess.target_col, method=method, max_bins=int(max_bins)
                )
                all_bins.append(bdf)
                iv_rows.append(
                    {
                        "Feature": feat,
                        "Method": method,
                        "Bins": len(bdf),
                        "Total_IV": total_iv,
                        "Max_Bin_TGI": round(float(bdf["TGI"].max()), 2),
                        "Risk_Signal": "强区分 (IV≥0.3)" if total_iv >= 0.3 else ("中等 (0.1–0.3)" if total_iv >= 0.1 else ("可用 (0.02–0.1)" if total_iv >= 0.02 else "弱特征 (<0.02)")),
                    }
                )
                if idx == 0:
                    first_fig = build_binning_plotly_chart(bdf, feat)
            except Exception as exc:
                iv_rows.append({"Feature": feat, "Method": method, "Bins": 0, "Total_IV": 0.0, "Max_Bin_TGI": 0.0, "Risk_Signal": f"跳过: {exc}"})

        bin_all_df = pd.concat(all_bins, ignore_index=True) if all_bins else pd.DataFrame()
        iv_df = pd.DataFrame(iv_rows).sort_values("Total_IV", ascending=False).reset_index(drop=True)
        if not iv_df.empty and not bin_all_df.empty:
            top_feat = str(iv_df.iloc[0]["Feature"])
            first_fig = build_binning_plotly_chart(bin_all_df[bin_all_df["Feature"] == top_feat], top_feat)

        sess.last_mining_binning = bin_all_df
        sess.last_mining_iv = iv_df
        msg = f"✅ 已在训练集前 70%（{len(tr_slice):,} 行，防泄露）完成 **{len(features)}** 个特征的 `{method}` 分箱与 TGI/IV/WOE 计算。"
        return (sid, iv_df, bin_all_df, first_fig, msg)

    def on_run_graph_mining(sid: str | None, ent_cols: list[str]):
        sid, sess = _get_session(sid)
        if sess.active_df is None:
            return sid, pd.DataFrame(), "⚠️ 请先在顶部载入数据。"
        df = sess.active_df
        if sess.time_col and sess.time_col in df.columns:
            sort_cols = [sess.time_col] + ([sess.id_col] if sess.id_col and sess.id_col in df.columns else [])
            tr_slice = df.sort_values(sort_cols).iloc[: max(int(len(df) * 0.70), 20)]
        else:
            tr_slice = df.iloc[: max(int(len(df) * 0.70), 20)]
        comm_df = mine_entity_communities(tr_slice, ent_cols, sess.target_col, top_k=15)
        sess.last_mining_comm = comm_df
        return sid, comm_df, f"✅ 已基于训练集构图完成 Louvain 社区人群挖掘，发现 **{len(comm_df)}** 个典型社区（按风险 TGI 降序）。"

    def on_export_excel(sid: str | None):
        sid, sess = _get_session(sid)
        if sess.last_mining_binning is None and sess.last_mining_comm is None:
            return sid, None, "⚠️ 请先运行分箱挖掘或图谱人群关联，再导出 Excel。"
        out_path = Path(tempfile.gettempdir()) / f"fraudgraph_mining_{sid[:8]}.xlsx"
        export_mining_excel(
            sess.last_mining_binning if sess.last_mining_binning is not None else pd.DataFrame(),
            sess.last_mining_iv if sess.last_mining_iv is not None else pd.DataFrame(),
            sess.last_mining_comm if sess.last_mining_comm is not None else pd.DataFrame(),
            out_path,
        )
        return sid, str(out_path), f"✅ 已生成 3-Sheet Excel 挖掘报表：`{out_path.name}`（含 `Binning_TGI_IV_WOE` / `Feature_IV_Summary` / `Graph_Communities`）"

    def on_ai_mining_read(sid: str | None, ui_key: str):
        sid, sess = _get_session(sid)
        return sid, interpret_mining_risks_ai(
            sess.last_mining_iv,
            sess.last_mining_binning,
            sess.last_mining_comm,
            api_key=_resolve_key(ui_key),
        )

    # ---------- Agent 3 Callbacks ----------
    def _refresh_threshold_view(sid: str | None, model_name: str, threshold: float):
        sid, sess = _get_session(sid)
        ms = sess.modeling_state
        if not ms or not model_name or model_name not in ms["oot_scores_by_model"]:
            return (sid, "⚠️ 请先在上方运行模型训练 SOP。", None, None, pd.DataFrame(), gr.update())

        sess.active_model_name = model_name
        sess.active_threshold_t2 = float(threshold)
        probs = ms["oot_scores_by_model"][model_name]
        ev = evaluate_threshold_live(ms["y_oot"], probs, ms["amt_oot"], threshold)
        roc_fig, pr_fig = build_roc_pr_plotly(ms["y_oot"], probs, threshold, model_name)

        usd_line = (
            f" | 💰 **拦截欺诈资损**：`${ev['fraud_amt_saved_usd']:,.2f}` | ⚠️ **误杀正常 GMV**：`${ev['normal_gmv_blocked_usd']:,.2f}`"
            if ev["has_amount"]
            else " | *(当前数据集无金额列，展示笔数指标)*"
        )
        metrics_md = (
            f"### 实时阈值评估（模型：`{model_name}` · `T2 = {ev['threshold']:.2f}`）\n"
            f"- **精确率 (Precision)**：`{ev['precision']*100:.2f}%` | **召回率 (Recall)**：`{ev['recall']*100:.2f}%` | "
            f"**误杀率 (FPR)**：`{ev['fpr']*100:.2f}%` | **拦截率**：`{ev['block_rate']*100:.2f}%`{usd_line}\n"
            f"- **OOT 混淆矩阵**：`TP={ev['tp']}` · `FP={ev['fp']}` · `FN={ev['fn']}` · `TN={ev['tn']}`"
        )

        # Dynamically populate Tab 4 High-Risk Queue using shared gray threshold helper
        oot_df = ms["oot_df"].copy()
        oot_df["_risk_score"] = probs
        gray_cut = compute_gray_threshold(threshold)
        high_df = oot_df[oot_df["_risk_score"] >= gray_cut].sort_values("_risk_score", ascending=False).head(30)

        id_col = sess.id_col if (sess.id_col and sess.id_col in high_df.columns) else None
        q_rows = []
        tx_choices = []
        for r_i, (_, r) in enumerate(high_df.iterrows()):
            tid = str(int(r[id_col])) if (id_col and pd.notna(r[id_col]) and isinstance(r[id_col], (int, float, np.number)) and float(r[id_col]).is_integer()) else (str(r[id_col]) if id_col else str(r_i))
            sc = float(r["_risk_score"])
            route = "BLOCK" if sc >= threshold else "GRAY"
            amt_v = round(float(r[sess.amount_col]), 2) if (sess.amount_col and sess.amount_col in high_df.columns and pd.notna(r[sess.amount_col])) else None
            q_rows.append(
                {
                    "TransactionID": tid,
                    "Risk_Score": round(sc, 4),
                    "Route": route,
                    "True_Label": int(r[sess.target_col]),
                    "Amount": amt_v,
                }
            )
            tx_choices.append(tid)
        q_df = pd.DataFrame(q_rows)
        default_tx = tx_choices[0] if tx_choices else None
        return (sid, metrics_md, roc_fig, pr_fig, q_df, gr.update(choices=tx_choices, value=default_tx))

    def on_run_modeling_sop(sid: str | None, selected_models, missing_thresh, inc_graph, inc_woe, ui_key):
        sid, sess = _get_session(sid)
        if sess.active_df is None:
            return (sid, "⚠️ 请先在顶部载入数据。", pd.DataFrame(), gr.update(), gr.update(), "", None, None, "", pd.DataFrame(), gr.update())
        try:
            ms = run_interactive_modeling_sop(
                df=sess.active_df,
                target_col=sess.target_col,
                time_col=sess.time_col,
                amount_col=sess.amount_col,
                id_col=sess.id_col,
                entity_cols=sess.entity_cols,
                selected_models=list(selected_models or []),
                missing_drop_thresh=float(missing_thresh),
                include_graph=bool(inc_graph),
                include_woe=bool(inc_woe),
            )
            sess.modeling_state = ms
            best = ms["recommended_baseline"]
            cr = ms["cleaning_report"]
            warn_line = f"\n\n> {ms['split_warning']}" if ms["split_warning"] else "\n\n✅ **防泄露断言通过**：严格按时间列升序 70/15/15 切分（`train ≤ val ≤ oot`）。"
            clean_md = (
                f"**清洗与特征汇总**：Train `{cr['train_rows']:,}` / Val `{cr['val_rows']:,}` / OOT `{cr['oot_rows']:,}` · "
                f"丢弃高缺失列 `{cr['dropped_high_null_cols']}` · 编码类别列 `{cr['categorical_encoded_cols']}` · "
                f"新增图特征 `{cr['graph_features_added']}` · WOE `{cr['woe_features_added']}` · 总特征 `{cr['final_feature_count']}`"
                f"{warn_line}"
            )
            probs = ms["oot_scores_by_model"][best]
            init_t2 = round(float(np.clip(np.quantile(probs, 0.96), 0.05, 0.85)), 2)
            sid, m_md, roc_f, pr_f, q_df, tx_upd = _refresh_threshold_view(sid, best, init_t2)
            advice = advise_baseline_model_ai(ms["leaderboard_df"], cr, api_key=_resolve_key(ui_key))
            return (
                sid,
                clean_md,
                ms["leaderboard_df"],
                gr.update(choices=list(ms["oot_scores_by_model"].keys()), value=best),
                gr.update(value=init_t2),
                m_md,
                roc_f,
                pr_f,
                advice,
                q_df,
                tx_upd,
            )
        except Exception as exc:
            return (sid, f"❌ 建模 SOP 失败：{exc}", pd.DataFrame(), gr.update(), gr.update(), "", None, None, "", pd.DataFrame(), gr.update())

    def on_load_590k_benchmark():
        res = load_590k_benchmark_summary(proj)
        if not res["available"]:
            return res["message"], pd.DataFrame()
        bi = res.get("business_impact", {})
        lgb_usd = bi.get("lgb_graph_at_fpr_2pct", {})
        extra = (
            f" | LightGBM+Graph @FPR≤2% 挽回资损 **${lgb_usd.get('fraud_amt_saved_usd', 0):,.2f}** (PSI=`{bi.get('lgb_train_oot_psi_fixed', '-')}`)"
            if lgb_usd
            else ""
        )
        return f"⚡ **{res['message']}**{extra}", res["leaderboard_df"]

    # ---------- Agent 4 Callbacks ----------
    def on_run_investigation(sid: str | None, selected_tx_id: str, ui_key: str):
        sid, sess = _get_session(sid)
        ms = sess.modeling_state
        if not ms or not selected_tx_id:
            return (sid, None, "⚠️ 请先在 Tab 3 运行建模 SOP 并选择一笔高危交易。", "", "", "")

        oot_df = ms["oot_df"]
        model_name = sess.active_model_name or ms["recommended_baseline"]
        probs = ms["oot_scores_by_model"][model_name]
        id_col = sess.id_col if (sess.id_col and sess.id_col in oot_df.columns) else None

        match_idx = None
        for idx in range(len(oot_df)):
            if id_col:
                v = oot_df.iloc[idx][id_col]
                vs = str(int(v)) if (pd.notna(v) and isinstance(v, (int, float, np.number)) and float(v).is_integer()) else str(v)
            else:
                vs = str(idx)
            if vs == str(selected_tx_id):
                match_idx = idx
                break
        if match_idx is None:
            return (sid, None, f"⚠️ 未在当前 OOT 集找到交易 `{selected_tx_id}`。", "", "", "")

        row = oot_df.iloc[match_idx].to_dict()
        if "TransactionID" not in row:
            row["TransactionID"] = selected_tx_id
        if sess.amount_col and sess.amount_col in row and "TransactionAmt" not in row:
            row["TransactionAmt"] = row[sess.amount_col]
        score = float(probs[match_idx])

        t2 = float(sess.active_threshold_t2)
        t1 = compute_gray_threshold(t2)
        ent_cfg = [(c.lower(), c) for c in sess.entity_cols if c in oot_df.columns]
        api_key = _resolve_key(ui_key)

        wf = FraudInvestigationWorkflow(
            project_dir=proj,
            nx_graph=ms["train_nx_graph"],
            entity_lookup=ms["train_entity_lookup"],
            binning_artifact=sess.binning_artifact,
            use_llm=bool(api_key),
            gray_threshold=t1,
            block_threshold=t2,
            entity_config=ent_cfg or None,
            api_key=api_key or None,
        )
        res = wf.investigate(row, score)
        sess.last_investigation = res

        if not res.get("investigated"):
            return (sid, None, f"ℹ️ 交易 `{selected_tx_id}` 风险分 `{score:.4f}` 低于当前 GRAY 阈值 `{t1:.3f}`，已直接 PASS 放行。", "", "", "")

        fig = build_plotly_subgraph(res["graph_context"])
        pr = res["policy_report"]
        cr = res["critic_report"]
        hr = res["harness_report"]
        cit = hr["citation_check"]
        llm_st = res.get("llm_status", "")

        critic_md = (
            f"### ⚖️ 正方风险指控 vs Critic 反方质询（耗时 `{res['latency_ms']:.0f} ms` · LLM：`{llm_st}`）\n"
            f"- **最终裁决**：`{pr['risk_level']}` / **`{pr['action']}`** · 5档分层：`{pr['risk_tier_5']}` · 置信度：`{pr['confidence']*100:.1f}%` · HITL 人工审批：`{pr['hitl_required']}`\n"
            f"- **🔴 正方指控**：{'; '.join(cr.get('aggravating_evidence') or ['模型分数触发高危阈值'])}\n"
            f"- **🟢 Critic 反方质询**（误报概率 `{cr['fp_likelihood']*100:.0f}%` · 建议 `{cr['recommended_override']}`）：{cr['defense_argument']}\n"
            f"- **豁免信号**：{'; '.join(cr.get('exculpatory_evidence') or ['无显著老客豁免信号'])}\n\n"
            f"**综合研判摘要**：{pr['summary']}"
        )

        harness_md = (
            f"**Harness 护栏校验**：证据引用无幻觉 = `{'PASS ✅' if cit['passed'] else 'FLAGGED ⚠️'}` "
            f"(核验 {len(cit['cited_ids'])} 个实体 ID，幻觉 {len(cit['hallucinated_ids'])} 个) · "
            f"只读 Cypher 白名单 = `{'PASS ✅' if hr['cypher_guard_passed'] else 'BLOCKED'}`\n\n"
            f"**Root SHA-256 审计指纹**：`{pr['root_sha256']}`\n\n"
            f"**生成只读 MCP Cypher**：\n```cypher\n{res['graph_context'].get('mcp_cypher_query', '')}\n```"
        )
        rules_text = f"# === YAML 规则草案 ===\n{pr['yaml_rule_draft']}\n\n# === DSL 规则草案 ===\n{pr['dsl_rule_draft']}"
        return (sid, fig, critic_md, harness_md, rules_text, "等待人工审核处置（可点击下方 HITL 按钮执行真实 2 跳回写或沉淀误报 Wiki）")

    def on_hitl_confirm_fraud(sid: str | None):
        sid, sess = _get_session(sid)
        inv = sess.last_investigation
        ms = sess.modeling_state
        if not inv or not ms or not inv.get("investigated"):
            return sid, "⚠️ 请先运行一次案件溯源研判。"
        seeds = inv["graph_context"].get("seed_raw_nodes", [])
        tx_id = inv["transaction_id"]
        wb = propagate_fraud_label_local(
            nx_graph=ms["train_nx_graph"],
            entity_lookup=ms["train_entity_lookup"],
            seed_entity_ids=seeds,
            transaction_id=int(tx_id) if str(tx_id).isdigit() else 0,
            confirmed_fraud=True,
        )
        affected_preview = ", ".join(f"{n['node_id']}(hop-{n['hop']}→{n['new_risk']})" for n in wb["affected_nodes"][:8])
        return sid, f"🚫 **已确认欺诈并完成 2 跳图谱风险回写**！受影响实体共 **{wb['affected_count']}** 个：{affected_preview}"

    def on_hitl_mark_fp(sid: str | None):
        sid, sess = _get_session(sid)
        inv = sess.last_investigation
        if not inv or not inv.get("investigated"):
            return sid, "⚠️ 请先运行一次案件溯源研判。", _read_wiki_catalog_df(proj)
        tx_id = inv["transaction_id"]
        cr = inv.get("critic_report", {})
        out = ingest_fp_case_to_wiki(
            case_id=f"STUDIO_{tx_id}",
            transaction_id=int(tx_id) if str(tx_id).isdigit() else 0,
            reason="Analyst HITL False-Positive Override in Risk Agent Studio",
            signals={"fp_likelihood": cr.get("fp_likelihood"), "exculpatory": cr.get("exculpatory_evidence", [])},
            project_dir=proj,
        )
        return (
            sid,
            f"✅ **已标记误报豁免并写入 WikiRAG**：`knowledge_base/wiki/false_positives/{out['written_page']}`（当前知识库共 **{out['wiki_total_pages']}** 篇）",
            _read_wiki_catalog_df(proj),
        )

    # ==================== Gradio Blocks UI (Gradio 4/5/6 Dark Theme Compatible) ====================
    blocks_kwargs: dict[str, Any] = {"title": "FraudGraph Risk Agent Studio — 4-Agent 实时风控交互工作台"}
    studio_theme = _build_studio_theme()
    blocks_sig = inspect.signature(gr.Blocks.__init__)
    if "fill_width" in blocks_sig.parameters:
        blocks_kwargs["fill_width"] = True
    if "theme" in blocks_sig.parameters and studio_theme is not None:
        blocks_kwargs["theme"] = studio_theme
    if "css" in blocks_sig.parameters:
        blocks_kwargs["css"] = STUDIO_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        sid_state = gr.State(value=None)
        gr.Markdown(
            "# 🕸️ FraudGraph Risk Agent Studio\n"
            "**电商 & 互联网安全风控标准化 4-Agent 实时交互工作台** · "
            "DuckDB SQL+WikiRAG → 5法分箱(TGI/IV/WOE)+图谱导Excel → 多模型SOP与阈值调优 → 异构图谱溯源+Critic质询+HITL闭环"
        )

        # Global Data Ingestion Bar
        with gr.Group():
            with gr.Row():
                builtin_dd = gr.Dropdown(
                    choices=["20,000 行 (极速交互)", "50,000 行 (均衡)", "100,000 行 (深度)", "OOT 全量 (88,581 行)"],
                    value="20,000 行 (极速交互)",
                    label="内置 IEEE-CIS 真实数据集（Colab Drive）",
                    scale=2,
                )
                load_builtin_btn = gr.Button("📥 载入内置数据入库 DuckDB", variant="primary", scale=1)
                upload_file = gr.File(label="或上传任意自定义 CSV / Parquet", file_types=[".csv", ".parquet"], scale=2)
            data_status_md = gr.Markdown("ℹ️ 请点击 **「📥 载入内置数据入库 DuckDB」** 或上传你的 CSV/Parquet 文件开始。")

            with gr.Accordion("⚙️ 全局字段映射与 DeepSeek API Key（默认自动适配 IEEE-CIS，上传任意 CSV 可自由切换）", open=False):
                with gr.Row():
                    target_dd = gr.Dropdown(label="目标标签列 (0/1)", value="isFraud", allow_custom_value=True)
                    time_dd = gr.Dropdown(label="时间列 (OOT 严格升序切分)", value="TransactionDT", allow_custom_value=True)
                    amt_dd = gr.Dropdown(label="金额列 (计算资损 $ Saved)", value="TransactionAmt", allow_custom_value=True)
                    id_dd = gr.Dropdown(label="交易 ID 列", value="TransactionID", allow_custom_value=True)
                with gr.Row():
                    ent_dd = gr.Dropdown(
                        label="异构图谱实体列（卡/设备/邮箱/地址等）",
                        multiselect=True,
                        value=["card1", "DeviceInfo", "P_emaildomain", "addr1"],
                        allow_custom_value=True,
                    )
                    api_key_tb = gr.Textbox(
                        label=f"DeepSeek API Key（{'已从环境变量/Secrets自动加载 ✅' if env_key_detected else '未检测到，可在此临时输入'}）",
                        type="password",
                        placeholder="留空则自动使用 Colab Secret `deepseek` / DEEPSEEK_API_KEY",
                    )
                apply_schema_btn = gr.Button("💾 应用字段映射")
                schema_status_md = gr.Markdown("")

        with gr.Tabs():
            # ==================== TAB 1: Agent 1 SQL & WikiRAG ====================
            with gr.Tab("① SQL 取数 & WikiRAG"):
                gr.Markdown("用自然语言向 DuckDB 查数，自动校验只读白名单、给出 SQL 优化建议、生成交互图表，并将确认的口径沉淀进 **WikiRAG**。")
                with gr.Row():
                    q_btn1 = gr.Button("🔥 高危邮箱欺诈率与资损", size="sm")
                    q_btn2 = gr.Button("🧊 冷启动 vs 老客风险", size="sm")
                    q_btn3 = gr.Button("💰 金额分档欺诈聚集", size="sm")
                    q_btn4 = gr.Button("📱 设备类型风险对比", size="sm")
                with gr.Row():
                    with gr.Column(scale=1):
                        sql_question_tb = gr.Textbox(
                            label="自然语言查数问题",
                            placeholder="例如：查一下 active_data 里哪些邮箱域名欺诈率最高、对应多少资损金额？",
                            lines=2,
                        )
                        sql_code_tb = gr.Code(label="可执行只读 SQL（留空则由 AI 自动生成，也可手工修改后运行）", language="sql", lines=6)
                        sql_opt_cb = gr.Checkbox(label="启用 SQL 性能优化建议与只读白名单校验", value=True)
                        sql_run_btn = gr.Button("▶ 生成并执行 SQL + 自动画图", variant="primary")
                        gr.Markdown("#### 沉淀至 WikiRAG 语义层")
                        wiki_title_tb = gr.Textbox(label="口径/指标名称", placeholder="例如：高危邮箱域欺诈敞口口径")
                        wiki_def_tb = gr.Textbox(label="业务口径说明（供后续 Agent 写 SQL 复用）", placeholder="例如：交易量>=20的邮箱域按欺诈率与欺诈总金额排序")
                        wiki_save_btn = gr.Button("💾 沉淀本次口径与 SQL 到 WikiRAG")
                        wiki_save_status = gr.Markdown("")
                    with gr.Column(scale=2):
                        sql_meta_md = gr.Markdown("")
                        sql_plot = gr.Plot(label="自动生成可视化图表")
                        sql_df_out = gr.Dataframe(label="DuckDB 查询结果", interactive=False)
                        wiki_catalog_df = gr.Dataframe(
                            value=_read_wiki_catalog_df(proj),
                            label="当前 WikiRAG 知识库目录（schema / sops / metrics / false_positives）",
                            interactive=False,
                        )

            # ==================== TAB 2: Agent 2 Mining, 5-Method Binning & Excel ====================
            with gr.Tab("② 5法分箱 (TGI/IV/WOE) & 图谱"):
                gr.Markdown("在训练集前 70%（防泄露）上自由选择 5 种分箱方法，计算 **TGI / IV / WOE**，执行异构图谱社区挖掘，支持一键导出 **3-Sheet Excel** 与 AI 风险解读。")
                with gr.Row():
                    mine_feats_dd = gr.Dropdown(
                        label="选择挖掘特征（可多选）",
                        multiselect=True,
                        choices=["TransactionAmt", "C1", "C5", "D1", "uid_card_addr_tx_cnt", "P_emaildomain"],
                        value=["TransactionAmt", "C1", "C5", "D1"],
                        allow_custom_value=True,
                        scale=2,
                    )
                    bin_method_dd = gr.Dropdown(
                        label="分箱算法选择（5 法自由切换）",
                        choices=[(BINNING_METHOD_LABELS[m], m) for m in BINNING_METHODS],
                        value="optbinning",
                        scale=1,
                    )
                    max_bins_sl = gr.Slider(3, 10, value=6, step=1, label="最大分箱数", scale=1)
                with gr.Row():
                    run_bin_btn = gr.Button("▶ 运行分箱与 TGI / IV / WOE 挖掘", variant="primary")
                    mine_ent_dd = gr.Dropdown(
                        label="图谱关联实体列",
                        multiselect=True,
                        choices=["card1", "DeviceInfo", "P_emaildomain", "addr1"],
                        value=["card1", "DeviceInfo", "P_emaildomain", "addr1"],
                        allow_custom_value=True,
                    )
                    run_graph_mine_btn = gr.Button("🕸️ 运行异构图谱人群关联")
                bin_status_md = gr.Markdown("")
                with gr.Row():
                    iv_summary_out = gr.Dataframe(label="特征 IV 与最高风险 TGI 排行", interactive=False)
                    bin_plot_out = gr.Plot(label="Top-1 特征分箱样本量 vs 风险 TGI 曲线")
                bin_detail_out = gr.Dataframe(label="分箱明细表（Count / Dist% / Bad_Rate / TGI / WOE / IV）", interactive=False)
                graph_comm_status = gr.Markdown("")
                graph_comm_out = gr.Dataframe(label="高危 Louvain 关联人群社区（按风险 TGI 降序）", interactive=False)
                with gr.Row():
                    export_xlsx_btn = gr.Button("📥 导出 3-Sheet Excel 挖掘报告 (.xlsx)", variant="secondary")
                    xlsx_file_out = gr.File(label="下载 Excel 报告")
                    ai_mine_btn = gr.Button("🤖 AI 解读潜在风险", variant="primary")
                xlsx_status_md = gr.Markdown("")
                ai_mine_md = gr.Markdown("")

            # ==================== TAB 3: Agent 3 Model Training SOP ====================
            with gr.Tab("③ 模型训练 SOP & 阈值调优"):
                gr.Markdown("完整风控建模 SOP：**严格时间 OOT 切分 → 清洗编码 → 特征开关 → 多模型对比 → 实时阈值 FPR/精确率/资损仿真 → AI 选型建议**。")
                with gr.Row():
                    with gr.Column(scale=1):
                        miss_sl = gr.Slider(0.3, 1.0, value=0.90, step=0.05, label="清洗：丢弃缺失率高于此阈值的列")
                        inc_graph_cb = gr.Checkbox(label="特征工程：加入 Train-Only 异构图谱特征", value=True)
                        inc_woe_cb = gr.Checkbox(label="特征工程：加入 OptBinning WOE 特征（可选对比）", value=False)
                        models_cbg = gr.CheckboxGroup(
                            choices=list(SUPPORTED_MODELS),
                            value=["LogisticRegression", "LightGBM", "XGBoost"],
                            label="自主勾选训练模型（同 OOT 口径横向对比）",
                        )
                        run_sop_btn = gr.Button("▶ 启动建模 SOP 训练与评估", variant="primary")
                        load_590k_btn = gr.Button("⚡ 秒开云端全量 59 万行预训练 OOT 基准", variant="secondary")
                        bench_590k_md = gr.Markdown("")
                        bench_590k_df = gr.Dataframe(label="全量 590K 离线基准参考", interactive=False)
                    with gr.Column(scale=2):
                        sop_clean_md = gr.Markdown("")
                        sop_lb_df = gr.Dataframe(label="实时多模型 OOT 评估排行榜（自动标记优先 Baseline）", interactive=False)
                        with gr.Row():
                            active_model_dd = gr.Dropdown(label="选择模型进行阈值调优（自动同步至 Tab 4）", choices=[])
                            thr_slider = gr.Slider(0.02, 0.95, value=0.25, step=0.01, label="拦截阈值 T2（实时重算 FPR / 精确率 / 资损）")
                        thr_metrics_md = gr.Markdown("")
                        with gr.Row():
                            roc_plot_out = gr.Plot(label="OOT ROC Curve")
                            pr_plot_out = gr.Plot(label="OOT PR Curve")
                        ai_model_advice_md = gr.Markdown("")

            # ==================== TAB 4: Agent 4 Forensics, Critic & Policy ====================
            with gr.Tab("④ 图谱溯源 · Critic · HITL"):
                gr.Markdown("承接 Tab 3 选定模型与阈值 `T2` 的高危队列：执行 **2–3 跳异构知识图谱溯源 → 正方 vs Critic 反方质询 → Harness 无幻觉核验 → YAML/DSL 策略生成 → HITL 真实回写**。")
                with gr.Row():
                    with gr.Column(scale=1):
                        high_queue_df = gr.Dataframe(label="高危待核案件队列（随 Tab 3 模型与 T2 实时更新）", interactive=False)
                        tx_pick_dd = gr.Dropdown(label="选择要研判的 TransactionID", choices=[], allow_custom_value=True)
                        run_inv_btn = gr.Button("▶ 启动多智能体图谱溯源与 Critic 质询", variant="primary")
                        with gr.Row():
                            hitl_fraud_btn = gr.Button("🚫 确认欺诈 & 2 跳风险回写", variant="stop")
                            hitl_fp_btn = gr.Button("✅ 标记误报豁免 & 写 Wiki", variant="secondary")
                        hitl_status_md = gr.Markdown("")
                    with gr.Column(scale=2):
                        subgraph_plot = gr.Plot(label="交互式 2–3 跳异构欺诈知识图谱")
                        critic_md_out = gr.Markdown("")
                        harness_md_out = gr.Markdown("")
                        rules_code_out = gr.Code(label="AI 输出可执行风控策略规则（YAML / DSL）", language="yaml", lines=10)

        # ==================== Event Wiring ====================
        load_outputs = [sid_state, data_status_md, target_dd, time_dd, amt_dd, id_dd, ent_dd, mine_feats_dd, mine_ent_dd]
        load_builtin_btn.click(on_load_builtin, inputs=[sid_state, builtin_dd], outputs=load_outputs)
        upload_file.change(on_upload_file, inputs=[sid_state, upload_file], outputs=load_outputs)
        apply_schema_btn.click(
            on_update_schema,
            inputs=[sid_state, target_dd, time_dd, amt_dd, id_dd, ent_dd],
            outputs=[sid_state, schema_status_md],
        )

        # Quick SQL buttons
        for btn, key in [
            (q_btn1, "高危邮箱欺诈率与资损"),
            (q_btn2, "冷启动 vs 老客风险"),
            (q_btn3, "金额分档欺诈聚集"),
            (q_btn4, "设备类型风险对比"),
        ]:
            q_txt, s_txt = SQL_QUICK_PROMPTS[key]
            btn.click(lambda q=q_txt, s=s_txt: (q, s), outputs=[sql_question_tb, sql_code_tb])

        sql_run_btn.click(
            on_sql_run,
            inputs=[sid_state, sql_question_tb, sql_code_tb, sql_opt_cb, api_key_tb],
            outputs=[sid_state, sql_code_tb, sql_meta_md, sql_plot, sql_df_out, wiki_catalog_df],
        )
        wiki_save_btn.click(
            on_save_wiki,
            inputs=[sid_state, wiki_title_tb, wiki_def_tb],
            outputs=[sid_state, wiki_save_status, wiki_catalog_df],
        )

        # Agent 2 events
        run_bin_btn.click(
            on_run_binning,
            inputs=[sid_state, mine_feats_dd, bin_method_dd, max_bins_sl],
            outputs=[sid_state, iv_summary_out, bin_detail_out, bin_plot_out, bin_status_md],
        )
        run_graph_mine_btn.click(
            on_run_graph_mining,
            inputs=[sid_state, mine_ent_dd],
            outputs=[sid_state, graph_comm_out, graph_comm_status],
        )
        export_xlsx_btn.click(on_export_excel, inputs=[sid_state], outputs=[sid_state, xlsx_file_out, xlsx_status_md])
        ai_mine_btn.click(on_ai_mining_read, inputs=[sid_state, api_key_tb], outputs=[sid_state, ai_mine_md])

        # Agent 3 events (includes thr_slider sync + .input handlers so programmatic updates never clobber init_t2)
        run_sop_btn.click(
            on_run_modeling_sop,
            inputs=[sid_state, models_cbg, miss_sl, inc_graph_cb, inc_woe_cb, api_key_tb],
            outputs=[
                sid_state,
                sop_clean_md,
                sop_lb_df,
                active_model_dd,
                thr_slider,
                thr_metrics_md,
                roc_plot_out,
                pr_plot_out,
                ai_model_advice_md,
                high_queue_df,
                tx_pick_dd,
            ],
        )
        active_model_dd.input(
            _refresh_threshold_view,
            inputs=[sid_state, active_model_dd, thr_slider],
            outputs=[sid_state, thr_metrics_md, roc_plot_out, pr_plot_out, high_queue_df, tx_pick_dd],
        )
        thr_slider.input(
            _refresh_threshold_view,
            inputs=[sid_state, active_model_dd, thr_slider],
            outputs=[sid_state, thr_metrics_md, roc_plot_out, pr_plot_out, high_queue_df, tx_pick_dd],
        )
        load_590k_btn.click(on_load_590k_benchmark, outputs=[bench_590k_md, bench_590k_df])

        # Agent 4 events
        run_inv_btn.click(
            on_run_investigation,
            inputs=[sid_state, tx_pick_dd, api_key_tb],
            outputs=[sid_state, subgraph_plot, critic_md_out, harness_md_out, rules_code_out, hitl_status_md],
        )
        hitl_fraud_btn.click(on_hitl_confirm_fraud, inputs=[sid_state], outputs=[sid_state, hitl_status_md])
        hitl_fp_btn.click(on_hitl_mark_fp, inputs=[sid_state], outputs=[sid_state, hitl_status_md, wiki_catalog_df])

    return demo


def launch_risk_studio(
    project_dir: Path | None = None,
    share: bool = False,
    port: int = 7860,
    debug: bool = False,
):
    """Launch FraudGraph Risk Agent Studio with Gradio 4/5/6-compatible dark theme."""
    demo = build_risk_studio(project_dir)
    launch_kwargs: dict[str, Any] = {
        "server_name": "0.0.0.0",
        "server_port": port,
        "share": share,
        "debug": debug,
        "show_error": True,
    }
    launch_sig = inspect.signature(demo.launch)
    studio_theme = _build_studio_theme()
    if "theme" in launch_sig.parameters and studio_theme is not None:
        launch_kwargs["theme"] = studio_theme
    if "css" in launch_sig.parameters:
        launch_kwargs["css"] = STUDIO_CSS
    return demo.queue().launch(**launch_kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch FraudGraph Risk Agent Studio (Gradio)")
    parser.add_argument("--project-dir", type=str, default=None)
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link (for Colab)")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    launch_risk_studio(resolve_project_dir(args.project_dir), share=args.share, port=args.port)


if __name__ == "__main__":
    main()
