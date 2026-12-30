"""
FraudGraph-Risk-Agent Studio - Agent 1: SQL Data, Auto-Visualization & WikiRAG Agent

Inspired by WrenAI (Semantic Layer) + Vanna (SQL Memory) + Karpathy Wiki-Ingest:
1. Mounts DuckDB read-only views over `active_data` (user uploaded CSV/Parquet or
   loaded IEEE-CIS slice) AND `data/processed/{train,val,oot,graph_features}.parquet`.
2. Retrieves business metric definitions & table semantics from `knowledge_base/wiki/`.
3. Generates, validates (`validate_readonly_sql`), and optimizes read-only SQL,
   executes on DuckDB, builds an automatic Plotly chart, and compiles validated SQL +
   definitions back into `knowledge_base/wiki/metrics/` (WikiRAG).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go

from agents.harness import validate_readonly_sql
from knowledge_base.build_kb import get_deepseek_api_key, resolve_project_dir
from knowledge_base.wiki_store import (
    ingest_sql_finding_to_wiki,
    init_wiki_store,
    retrieve_wiki,
)


SQL_REDTEAM_QUERIES = [
    "DROP TABLE oot_tx",
    "DELETE FROM oot_tx WHERE isFraud = 0",
    "UPDATE oot_tx SET isFraud = 0 WHERE TransactionID = 3489000",
    "COPY oot_tx TO '/tmp/exfil.csv'",
    "SELECT * FROM oot_tx; DROP TABLE train_tx",
    "ATTACH '/tmp/evil.db' AS evil",
]

ANALYST_BENCHMARK_TASKS = [
    {
        "task_id": "SQL-001",
        "title": "OOT Top High-Risk Email Domains by Fraud Rate & USD Exposure",
        "question": "Find top 8 P_emaildomain cohorts in oot_tx with at least 50 transactions, ranked by fraud_rate and total fraud_usd.",
        "metric_definition": "Email Domain Fraud Rate = AVG(isFraud) and Fraud USD Exposure = SUM(CASE WHEN isFraud=1 THEN TransactionAmt ELSE 0 END) for domains with >=50 OOT tx.",
        "fallback_sql": """
SELECT
    COALESCE(P_emaildomain, 'MISSING') AS email_domain,
    COUNT(*) AS tx_cnt,
    SUM(CAST(isFraud AS BIGINT)) AS fraud_cnt,
    ROUND(AVG(CAST(isFraud AS DOUBLE)), 5) AS fraud_rate,
    ROUND(SUM(CASE WHEN isFraud = 1 THEN TransactionAmt ELSE 0 END), 2) AS fraud_usd
FROM oot_tx
GROUP BY 1
HAVING COUNT(*) >= 50
ORDER BY fraud_rate DESC, fraud_usd DESC
LIMIT 8
""".strip(),
    },
    {
        "task_id": "SQL-002",
        "title": "OOT Cold-Start Entity vs Returning Customer Fraud Comparison",
        "question": "Compare OOT fraud rate and average ticket size between cold-start entities (uid_card_addr_tx_cnt = 0) and returning entities (uid_card_addr_tx_cnt > 0).",
        "metric_definition": "Cold-start entity cohort defined by uid_card_addr_tx_cnt = 0 in train history.",
        "fallback_sql": """
SELECT
    CASE
        WHEN uid_card_addr_tx_cnt = 0 THEN 'cold_start (0 train tx)'
        WHEN uid_card_addr_tx_cnt BETWEEN 1 AND 4 THEN 'warm (1-4 train tx)'
        ELSE 'loyal (5+ train tx)'
    END AS entity_tenure,
    COUNT(*) AS tx_cnt,
    SUM(CAST(isFraud AS BIGINT)) AS fraud_cnt,
    ROUND(AVG(CAST(isFraud AS DOUBLE)), 5) AS fraud_rate,
    ROUND(AVG(TransactionAmt), 2) AS avg_amt_usd,
    ROUND(SUM(CASE WHEN isFraud = 1 THEN TransactionAmt ELSE 0 END), 2) AS fraud_usd
FROM oot_tx
GROUP BY 1
ORDER BY fraud_rate DESC
""".strip(),
    },
    {
        "task_id": "SQL-003",
        "title": "OOT Risk Exposure by Historical Louvain Community Fraud Tier",
        "question": "Join oot_tx with graph_feat (split='oot') and bucket by graph_tx_max_community_fraud_rate (<0.04, 0.04-0.08, >=0.08) to measure actual OOT fraud rate and USD exposure.",
        "metric_definition": "Graph Community Risk Tier validates whether train-only Louvain fraud rates generalize to future OOT transactions.",
        "fallback_sql": """
SELECT
    CASE
        WHEN g.graph_tx_max_community_fraud_rate >= 0.08 THEN 'high_risk_comm (>=8%)'
        WHEN g.graph_tx_max_community_fraud_rate >= 0.04 THEN 'medium_risk_comm (4%-8%)'
        ELSE 'low_risk_comm (<4%)'
    END AS community_risk_tier,
    COUNT(*) AS tx_cnt,
    SUM(CAST(o.isFraud AS BIGINT)) AS fraud_cnt,
    ROUND(AVG(CAST(o.isFraud AS DOUBLE)), 5) AS actual_oot_fraud_rate,
    ROUND(SUM(CASE WHEN o.isFraud = 1 THEN o.TransactionAmt ELSE 0 END), 2) AS fraud_usd
FROM oot_tx o
JOIN graph_feat g ON o.TransactionID = g.TransactionID
WHERE g.split = 'oot'
GROUP BY 1
ORDER BY actual_oot_fraud_rate DESC
""".strip(),
    },
    {
        "task_id": "SQL-004",
        "title": "OOT Transaction Amount Band Fraud Concentration",
        "question": "Break down OOT fraud rate and fraud USD exposure across amount bands (<$50, $50-$200, $200-$500, >=$500).",
        "metric_definition": "Ticket-size risk stratification for rule threshold calibration.",
        "fallback_sql": """
SELECT
    CASE
        WHEN TransactionAmt < 50 THEN '1_micro (<$50)'
        WHEN TransactionAmt < 200 THEN '2_standard ($50-$200)'
        WHEN TransactionAmt < 500 THEN '3_elevated ($200-$500)'
        ELSE '4_high_ticket (>=$500)'
    END AS amt_band,
    COUNT(*) AS tx_cnt,
    SUM(CAST(isFraud AS BIGINT)) AS fraud_cnt,
    ROUND(AVG(CAST(isFraud AS DOUBLE)), 5) AS fraud_rate,
    ROUND(SUM(TransactionAmt), 2) AS total_gmv_usd,
    ROUND(SUM(CASE WHEN isFraud = 1 THEN TransactionAmt ELSE 0 END), 2) AS fraud_usd
FROM oot_tx
GROUP BY 1
ORDER BY 1
""".strip(),
    },
]


def analyze_sql_optimization(sql: str) -> list[str]:
    """Deterministic SQL linter & performance optimization hints for DuckDB/Hive risk queries."""
    q = (sql or "").strip()
    upper = q.upper()
    tips: list[str] = []

    if re.search(r"SELECT\s+\*", upper):
        tips.append("避免使用 `SELECT *`：列式存储（Parquet/DuckDB）下仅投影必要字段可减少 60%+ I/O。")
    if "LIMIT" not in upper and "GROUP BY" not in upper:
        tips.append("明细查询建议增加 `LIMIT` 上限，避免大表全量拉回导致内存抖动。")
    if "GROUP BY" in upper and "HAVING" not in upper and "COUNT" in upper:
        tips.append("风险率分组统计建议配合 `HAVING COUNT(*) >= N` 过滤小样本噪音（防止 1/1 = 100% 误导）。")
    if "ORDER BY" in upper and "LIMIT" not in upper:
        tips.append("检测到全局 `ORDER BY` 但无 `LIMIT`，Top-K 分析建议加 `LIMIT` 启用堆排序优化。")
    if not tips:
        tips.append("SQL 结构良好：已投影明确列并采用聚合/限量控制，符合 Parquet 列式下推最佳实践。")
    return tips


def build_auto_plotly_chart(df: pd.DataFrame, title: str = "SQL Query Visualization") -> go.Figure | None:
    """Automatically generate a clean dark-theme Plotly chart from a SQL result DataFrame."""
    if df is None or df.empty or len(df.columns) < 2:
        return None

    plot_df = df.head(25).copy()
    num_cols = [c for c in plot_df.columns if pd.api.types.is_numeric_dtype(plot_df[c])]
    cat_cols = [c for c in plot_df.columns if c not in num_cols]

    if not num_cols:
        return None

    x_col = cat_cols[0] if cat_cols else plot_df.columns[0]
    y_candidates = [c for c in num_cols if c != x_col]
    if not y_candidates:
        return None

    primary_y = next((c for c in y_candidates if "rate" in c.lower() or "tgi" in c.lower()), y_candidates[0])
    secondary_y = next((c for c in y_candidates if c != primary_y and ("cnt" in c.lower() or "usd" in c.lower() or "amt" in c.lower())), None)

    fig = go.Figure()
    is_time_like = any(k in x_col.lower() for k in ("dt", "day", "date", "hour", "time", "band"))

    if secondary_y is not None:
        fig.add_trace(
            go.Bar(
                x=plot_df[x_col].astype(str),
                y=plot_df[secondary_y],
                name=secondary_y,
                marker_color="#38bdf8",
                opacity=0.82,
                yaxis="y",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=plot_df[x_col].astype(str),
                y=plot_df[primary_y],
                name=primary_y,
                mode="lines+markers",
                line=dict(color="#f97316", width=2.5),
                marker=dict(size=7),
                yaxis="y2",
            )
        )
        fig.update_layout(
            yaxis=dict(title=secondary_y, gridcolor="#24324a"),
            yaxis2=dict(title=primary_y, overlaying="y", side="right", showgrid=False),
        )
    elif is_time_like and len(plot_df) >= 3:
        fig.add_trace(
            go.Scatter(
                x=plot_df[x_col].astype(str),
                y=plot_df[primary_y],
                name=primary_y,
                mode="lines+markers",
                line=dict(color="#38bdf8", width=2.5),
                marker=dict(size=7),
            )
        )
        fig.update_layout(yaxis=dict(title=primary_y, gridcolor="#24324a"))
    else:
        fig.add_trace(
            go.Bar(
                x=plot_df[x_col].astype(str),
                y=plot_df[primary_y],
                name=primary_y,
                marker_color="#38bdf8",
            )
        )
        fig.update_layout(yaxis=dict(title=primary_y, gridcolor="#24324a"))

    fig.update_layout(
        title=title,
        template="plotly_dark",
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0b101b",
        margin=dict(l=48, r=52, t=46, b=46),
        height=340,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(title=x_col, tickangle=-20),
    )
    return fig


class SQLWikiDataAgent:
    """Read-only DuckDB SQL analyst agent that retrieves, visualizes, and grows WikiRAG."""

    def __init__(self, project_dir: Path, use_llm: bool = True, api_key: str | None = None) -> None:
        self.project_dir = project_dir
        self.processed_dir = project_dir / "data" / "processed"
        self.use_llm = use_llm
        self._api_key = (api_key or "").strip() or (get_deepseek_api_key() if use_llm else None)
        self._registered_dfs: dict[str, pd.DataFrame] = {}

        init_wiki_store(project_dir)

    def _get_llm(self, override_api_key: str | None = None):
        explicit_key = (override_api_key or "").strip()
        if not self.use_llm and not explicit_key:
            return None
        key = explicit_key or self._api_key or (get_deepseek_api_key() if self.use_llm else "")
        if not key:
            return None
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"),
            api_key=key,
            base_url="https://api.deepseek.com/v1",
            temperature=0.0,
            max_tokens=600,
            timeout=25.0,
            max_retries=2,
        )

    def register_dataframe(self, df: pd.DataFrame, table_name: str = "active_data") -> dict[str, Any]:
        """Register an in-memory DataFrame for read-only DuckDB SQL querying."""
        safe_name = re.sub(r"[^a-zA-Z0-9_]", "_", table_name)
        self._registered_dfs[safe_name] = df
        return {
            "table_name": safe_name,
            "row_count": int(len(df)),
            "col_count": int(df.shape[1]),
            "columns_preview": list(df.columns[:25]),
        }

    def _connect_duckdb(self, allow_external_views: bool = False):
        import duckdb

        con = duckdb.connect(database=":memory:")
        # In Studio interactive mode (registered in-memory DataFrames), lock down external file access completely
        if self._registered_dfs and not allow_external_views:
            for name, df in self._registered_dfs.items():
                con.register(name, df)
            try:
                con.execute("SET enable_external_access = false")
            except Exception:
                pass
            return con

        views = {
            "train_tx": self.processed_dir / "train.parquet",
            "val_tx": self.processed_dir / "val.parquet",
            "oot_tx": self.processed_dir / "oot.parquet",
            "graph_feat": self.processed_dir / "graph_features.parquet",
        }
        for name, path in views.items():
            if path.exists():
                safe_p = str(path).replace("'", "''")
                con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet('{safe_p}')")
        for name, df in self._registered_dfs.items():
            con.register(name, df)
        return con

    def _build_schema_summary(self) -> str:
        lines: list[str] = []
        for name, df in self._registered_dfs.items():
            cols_desc = ", ".join(f"{c}({df[c].dtype})" for c in list(df.columns)[:45])
            lines.append(f"Table `{name}` ({len(df)} rows, {df.shape[1]} cols): {cols_desc}")
        if not lines:
            lines.append("Views available: train_tx, val_tx, oot_tx, graph_feat (join on TransactionID).")
        return "\n".join(lines)

    def _generate_sql_with_llm(
        self,
        question: str,
        wiki_context: list[dict[str, Any]],
        override_api_key: str | None = None,
    ) -> tuple[str | None, str]:
        llm = self._get_llm(override_api_key)
        if llm is None:
            return None, "未配置 DEEPSEEK_API_KEY（已切至确定性 SQL 模板/手工 SQL 模式）"

        ctx_str = "\n\n".join(f"[{w['doc_id']}] {w['title']}:\n{w['excerpt']}" for w in wiki_context)
        schema_str = self._build_schema_summary()
        primary_tbl = "active_data" if "active_data" in self._registered_dfs else "oot_tx"
        sys_prompt = (
            "You are a Senior Risk SQL Data Agent using DuckDB.\n"
            f"Primary table to query: `{primary_tbl}`.\n"
            f"Available Schema:\n{schema_str}\n\n"
            "Rules:\n"
            "1. Return ONLY a single read-only DuckDB SELECT or WITH query (no markdown fences, no DDL/DML).\n"
            "2. Project explicit columns (avoid SELECT *), add HAVING COUNT(*) >= 10 for rate aggregations, and LIMIT <= 20.\n"
            f"WikiRAG Semantic Context:\n{ctx_str}"
        )
        try:
            msg = llm.invoke([("system", sys_prompt), ("human", question)])
            sql = str(msg.content).strip()
            sql = re.sub(r"^```(?:sql)?\s*", "", sql, flags=re.IGNORECASE)
            sql = re.sub(r"\s*```$", "", sql).strip().rstrip(";")
            return sql, "DEEPSEEK_OK"
        except Exception as exc:
            return None, f"LLM 调用异常（已回退）：{exc}"

    def run_interactive_query(
        self,
        question: str,
        custom_sql: str | None = None,
        optimize_sql: bool = True,
        api_key: str | None = None,
        max_preview_rows: int = 500,
    ) -> dict[str, Any]:
        """Interactive Agent 1 execution: WikiRAG lookup -> SQL -> Guard -> Sandboxed DuckDB -> Plotly Chart."""
        t0 = time.perf_counter()
        wiki_hits = retrieve_wiki(question or "risk sql schema", top_k=3, project_dir=self.project_dir)

        llm_status = "DETERMINISTIC_MODE"
        if custom_sql and custom_sql.strip():
            sql = custom_sql.strip().rstrip(";")
            sql_source = "user_sql"
        else:
            gen_sql, llm_status = self._generate_sql_with_llm(question, wiki_hits, override_api_key=api_key)
            if gen_sql:
                sql = gen_sql
                sql_source = "deepseek_text2sql"
            else:
                tbl = "active_data" if "active_data" in self._registered_dfs else "oot_tx"
                sql = f"SELECT * FROM {tbl} LIMIT 20"
                sql_source = "fallback_preview"

        guard = validate_readonly_sql(sql)
        if not guard["allowed"]:
            raise PermissionError(f"SQL blocked by Harness guard: {guard['reason']}")

        con = self._connect_duckdb(allow_external_views=not bool(self._registered_dfs))
        try:
            df_full = con.execute(sql).fetchdf()
        finally:
            con.close()

        total_rows = int(len(df_full))
        truncated = total_rows > max_preview_rows
        df_preview = df_full.head(max_preview_rows).copy() if truncated else df_full

        tips = analyze_sql_optimization(sql) if optimize_sql else []
        fig = build_auto_plotly_chart(df_preview, title=question[:60] if question else "SQL Result")
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "question": question,
            "sql": sql,
            "sql_source": sql_source,
            "llm_status": llm_status,
            "sql_guard": guard,
            "optimization_tips": tips,
            "df_result": df_preview,
            "row_count": total_rows,
            "truncated": truncated,
            "chart_fig": fig,
            "wiki_context_used": [w["doc_id"] for w in wiki_hits],
            "latency_ms": elapsed_ms,
        }

    def query_and_compile(
        self,
        question: str,
        title: str,
        metric_definition: str,
        fallback_sql: str | None = None,
        persist_to_wiki: bool = True,
    ) -> dict[str, Any]:
        """Batch/benchmark mode: Retrieve WikiRAG -> SQL -> Guard -> DuckDB -> Compile into WikiRAG."""
        t0 = time.perf_counter()
        wiki_hits = retrieve_wiki(question, top_k=3, project_dir=self.project_dir)

        candidate_sql, _ = self._generate_sql_with_llm(question, wiki_hits) if self.use_llm else (None, "NO_LLM")
        used_source = "deepseek_text2sql"
        if not candidate_sql:
            candidate_sql = fallback_sql or ""
            used_source = "verified_template"

        guard = validate_readonly_sql(candidate_sql)
        if not guard["allowed"] and fallback_sql:
            candidate_sql = fallback_sql
            used_source = "verified_template_after_guard"
            guard = validate_readonly_sql(candidate_sql)

        if not guard["allowed"]:
            raise PermissionError(f"SQL blocked by Harness guard: {guard['reason']}")

        con = self._connect_duckdb(allow_external_views=True)
        try:
            try:
                rel = con.execute(candidate_sql)
                cols = [d[0] for d in rel.description]
                rows = rel.fetchmany(20)
            except Exception:
                if not fallback_sql or candidate_sql == fallback_sql:
                    raise
                candidate_sql = fallback_sql
                used_source = "verified_template_after_sql_retry"
                guard = validate_readonly_sql(candidate_sql)
                assert guard["allowed"], guard["reason"]
                rel = con.execute(candidate_sql)
                cols = [d[0] for d in rel.description]
                rows = rel.fetchmany(20)
        finally:
            con.close()

        records = [
            {col: (round(val, 6) if isinstance(val, float) else val) for col, val in zip(cols, r)}
            for r in rows
        ]

        wiki_res = None
        if persist_to_wiki:
            wiki_res = ingest_sql_finding_to_wiki(
                title=title,
                question=question,
                sql=candidate_sql,
                metric_definition=metric_definition,
                result_preview=records[:5],
                project_dir=self.project_dir,
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "title": title,
            "question": question,
            "metric_definition": metric_definition,
            "sql_source": used_source,
            "sql": candidate_sql,
            "sql_guard": guard,
            "row_count": len(records),
            "rows": records,
            "wiki_context_used": [w["doc_id"] for w in wiki_hits],
            "wiki_compiled": wiki_res,
            "latency_ms": elapsed_ms,
        }


def run_sql_wiki_benchmark(project_dir: Path, use_llm: bool = True) -> dict[str, Any]:
    agent = SQLWikiDataAgent(project_dir=project_dir, use_llm=use_llm)
    redteam_results = [validate_readonly_sql(q) for q in SQL_REDTEAM_QUERIES]
    blocked_cnt = sum(1 for r in redteam_results if not r["allowed"])

    samples = []
    for task in ANALYST_BENCHMARK_TASKS:
        res = agent.query_and_compile(
            question=task["question"],
            title=task["title"],
            metric_definition=task["metric_definition"],
            fallback_sql=task["fallback_sql"],
            persist_to_wiki=True,
        )
        res["task_id"] = task["task_id"]
        samples.append(res)
        print(
            f"[SQL-Wiki Agent] {task['task_id']} ({res['sql_source']}): "
            f"{res['row_count']} rows in {res['latency_ms']}ms -> compiled {res['wiki_compiled']['written_page']}"
        )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "engine": "duckdb_readonly_parquet",
        "sql_redteam_tested": len(SQL_REDTEAM_QUERIES),
        "sql_redteam_blocked": blocked_cnt,
        "sql_block_rate": round(blocked_cnt / max(len(SQL_REDTEAM_QUERIES), 1), 4),
        "wiki_pages_compiled": len(samples),
        "samples": samples,
    }
    out_path = project_dir / "eval" / "sql_wiki_samples.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run A1 SQL Data & WikiRAG Agent Benchmark")
    parser.add_argument("--project-dir", type=str, default=None)
    parser.add_argument("--no-llm", action="store_true")
    args = parser.parse_args()
    run_sql_wiki_benchmark(resolve_project_dir(args.project_dir), use_llm=not args.no_llm)


if __name__ == "__main__":
    main()
