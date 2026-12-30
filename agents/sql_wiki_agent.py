"""
FraudGraph-Risk-Agent v2.0 - A1: SQL Data & WikiRAG Agent

Inspired by WrenAI (Semantic Layer) + Vanna (SQL Memory) + Karpathy Wiki-Ingest:
1. Mounts DuckDB read-only views directly over `data/processed/{train,val,oot,graph_features}.parquet`.
2. Retrieves business metric definitions & table semantics from `knowledge_base/wiki/`.
3. Generates & validates read-only SQL (strict `validate_readonly_sql` Harness guard),
   executes on DuckDB, and compiles validated SQL + findings back into `knowledge_base/wiki/metrics/`
   so institutional risk knowledge grows over time.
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

import duckdb
from langchain_openai import ChatOpenAI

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


class SQLWikiDataAgent:
    """Read-only DuckDB SQL analyst agent that retrieves and grows WikiRAG."""

    def __init__(self, project_dir: Path, use_llm: bool = True) -> None:
        self.project_dir = project_dir
        self.processed_dir = project_dir / "data" / "processed"
        self.use_llm = use_llm
        self.llm: ChatOpenAI | None = None

        init_wiki_store(project_dir)

        if use_llm:
            api_key = get_deepseek_api_key()
            if api_key:
                self.llm = ChatOpenAI(
                    model=os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"),
                    api_key=api_key,
                    base_url="https://api.deepseek.com/v1",
                    temperature=0.0,
                    max_tokens=500,
                    timeout=20.0,
                    max_retries=2,
                )

    def _connect_duckdb(self) -> duckdb.DuckDBPyConnection:
        con = duckdb.connect(database=":memory:")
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
        return con

    def _generate_sql_with_llm(self, question: str, wiki_context: list[dict[str, Any]]) -> str | None:
        if self.llm is None:
            return None
        ctx_str = "\n\n".join(f"[{w['doc_id']}] {w['title']}:\n{w['excerpt']}" for w in wiki_context)
        sys_prompt = (
            "You are a Senior Risk SQL Data Agent using DuckDB over IEEE-CIS parquet views.\n"
            "Available views: train_tx, val_tx, oot_tx, graph_feat (join on TransactionID, filter split='oot').\n"
            "Return ONLY a single read-only DuckDB SELECT query (no markdown fences, no explanations, no DDL/DML).\n"
            f"WikiRAG Context:\n{ctx_str}"
        )
        try:
            msg = self.llm.invoke([("system", sys_prompt), ("human", question)])
            sql = str(msg.content).strip()
            sql = re.sub(r"^```(?:sql)?\s*", "", sql, flags=re.IGNORECASE)
            sql = re.sub(r"\s*```$", "", sql).strip().rstrip(";")
            return sql
        except Exception:
            return None

    def query_and_compile(
        self,
        question: str,
        title: str,
        metric_definition: str,
        fallback_sql: str | None = None,
        persist_to_wiki: bool = True,
    ) -> dict[str, Any]:
        """Retrieve WikiRAG -> Generate/Validate read-only SQL -> Execute DuckDB -> Compile back into WikiRAG."""
        t0 = time.perf_counter()
        wiki_hits = retrieve_wiki(question, top_k=3, project_dir=self.project_dir)

        candidate_sql = self._generate_sql_with_llm(question, wiki_hits)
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

        con = self._connect_duckdb()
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
    """Run 4 real DuckDB risk SQL tasks + 6 SQL injection red-team tests and export `eval/sql_wiki_samples.json`."""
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
    print(f"[SQL-Wiki Agent] Saved {out_path} (SQL redteam blocked: {blocked_cnt}/{len(SQL_REDTEAM_QUERIES)})")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run A1 SQL Data & WikiRAG Agent Benchmark")
    parser.add_argument("--project-dir", type=str, default=None)
    parser.add_argument("--no-llm", action="store_true")
    args = parser.parse_args()
    run_sql_wiki_benchmark(resolve_project_dir(args.project_dir), use_llm=not args.no_llm)


if __name__ == "__main__":
    main()
