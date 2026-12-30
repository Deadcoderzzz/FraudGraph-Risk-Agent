"""
TDD test suite for FraudGraph Risk Agent Studio (Tasks 1–5 + Review Focus edge cases).
"""

from __future__ import annotations

from pathlib import Path
import importlib.util

import numpy as np
import pandas as pd
import pytest

HAS_DUCKDB = importlib.util.find_spec("duckdb") is not None
HAS_OPTBINNING = importlib.util.find_spec("optbinning") is not None
HAS_LGB = importlib.util.find_spec("lightgbm") is not None
HAS_XGB = importlib.util.find_spec("xgboost") is not None
HAS_GRADIO = importlib.util.find_spec("gradio") is not None
HAS_LANGGRAPH = importlib.util.find_spec("langgraph") is not None


# ==================== TASK 1: Agent 1 (SQL + Plotly + WikiRAG) ====================

def test_sql_auto_plotly_chart_and_optimization_tips():
    from agents.sql_wiki_agent import analyze_sql_optimization, build_auto_plotly_chart

    df = pd.DataFrame({
        "email_domain": ["protonmail.com", "gmail.com"],
        "tx_cnt": [120, 900],
        "fraud_rate": [0.18, 0.02],
    })
    fig = build_auto_plotly_chart(df, title="Fraud Rate by Domain")
    assert fig is not None
    assert len(fig.data) >= 1

    tips = analyze_sql_optimization("SELECT * FROM active_data")
    assert any("SELECT *" in t for t in tips)
    assert any("LIMIT" in t for t in tips)


@pytest.mark.skipif(not HAS_DUCKDB, reason="duckdb runs on Colab Linux")
def test_sql_agent_custom_df_and_chart_no_llm(tmp_path: Path):
    from agents.sql_wiki_agent import SQLWikiDataAgent

    df = pd.DataFrame({
        "P_emaildomain": ["gmail.com", "gmail.com", "protonmail.com", "protonmail.com"],
        "isFraud": [0, 0, 1, 1],
        "TransactionAmt": [50.0, 80.0, 300.0, 450.0],
    })
    agent = SQLWikiDataAgent(project_dir=tmp_path, use_llm=False)
    meta = agent.register_dataframe(df, "active_data")
    assert meta["row_count"] == 4
    res = agent.run_interactive_query(
        question="fraud rate by email",
        custom_sql="SELECT P_emaildomain, COUNT(*) AS cnt, AVG(isFraud) AS fraud_rate FROM active_data GROUP BY 1",
    )
    assert res["sql_guard"]["allowed"] is True
    assert len(res["df_result"]) == 2
    assert res["chart_fig"] is not None
    assert "未配置" in res["llm_status"] or res["llm_status"] == "DETERMINISTIC_MODE"


@pytest.mark.skipif(not HAS_DUCKDB, reason="duckdb runs on Colab Linux")
def test_sql_agent_blocks_write_injection(tmp_path: Path):
    from agents.sql_wiki_agent import SQLWikiDataAgent

    df = pd.DataFrame({"a": [1, 2]})
    agent = SQLWikiDataAgent(project_dir=tmp_path, use_llm=False)
    agent.register_dataframe(df, "active_data")
    with pytest.raises(PermissionError):
        agent.run_interactive_query(
            question="drop",
            custom_sql="SELECT * FROM active_data; DROP TABLE active_data",
        )


# ==================== TASK 2: Agent 2 (5-Method Binning + TGI/IV/WOE + Graph + Excel) ====================

def test_all_five_binning_methods_tgi_iv_woe():
    from agents.mining_binning_agent import BINNING_METHODS, compute_binning_table

    rng = np.random.default_rng(42)
    n = 400
    x = rng.uniform(0, 500, size=n)
    y = (x + rng.normal(0, 80, size=n) > 380).astype(int)
    df = pd.DataFrame({"amt": x, "isFraud": y})
    for method in BINNING_METHODS:
        if method == "optbinning" and not HAS_OPTBINNING:
            continue
        bdf, total_iv = compute_binning_table(df, "amt", "isFraud", method=method, max_bins=5)
        assert not bdf.empty
        assert {"Bin", "Count", "Bad_Rate", "TGI", "WOE", "Bin_IV", "Total_IV"}.issubset(bdf.columns)
        assert total_iv >= 0.0
        assert np.isfinite(bdf["TGI"]).all() and np.isfinite(bdf["WOE"]).all()


def test_binning_constant_and_all_nan_safe():
    from agents.mining_binning_agent import BINNING_METHODS, compute_binning_table

    df = pd.DataFrame({
        "const_col": [1.0] * 50,
        "nan_col": [np.nan] * 50,
        "isFraud": [0] * 45 + [1] * 5,
    })
    for method in BINNING_METHODS:
        if method == "optbinning" and not HAS_OPTBINNING:
            continue
        bdf1, iv1 = compute_binning_table(df, "const_col", "isFraud", method=method, max_bins=5)
        bdf2, iv2 = compute_binning_table(df, "nan_col", "isFraud", method=method, max_bins=5)
        assert iv1 == 0.0 and iv2 == 0.0
        assert np.isfinite(bdf1["TGI"]).all() and np.isfinite(bdf2["WOE"]).all()


def test_graph_mining_excel_export_and_no_key_ai(tmp_path: Path):
    import openpyxl
    from agents.mining_binning_agent import (
        build_binning_plotly_chart,
        compute_binning_table,
        export_mining_excel,
        interpret_mining_risks_ai,
        mine_entity_communities,
    )

    df = pd.DataFrame({
        "card1": [101, 101, 102, 201, 201, 202] * 5,
        "DeviceInfo": ["devA", "devA", "devA", "devB", "devB", "devB"] * 5,
        "isFraud": [1, 1, 1, 0, 0, 0] * 5,
        "amt": [300, 350, 400, 20, 30, 25] * 5,
    })
    bdf, iv = compute_binning_table(df, "amt", "isFraud", method="chimerge", max_bins=4)
    fig = build_binning_plotly_chart(bdf, "amt")
    assert fig is not None
    iv_df = pd.DataFrame([{"Feature": "amt", "Method": "chimerge", "Total_IV": iv, "Max_Bin_TGI": float(bdf["TGI"].max())}])
    comm_df = mine_entity_communities(df, ["card1", "DeviceInfo"], "isFraud")
    assert not comm_df.empty and "TGI" in comm_df.columns
    xlsx = export_mining_excel(bdf, iv_df, comm_df, tmp_path / "mining.xlsx")
    wb = openpyxl.load_workbook(xlsx)
    assert wb.sheetnames == ["Binning_TGI_IV_WOE", "Feature_IV_Summary", "Graph_Communities"]
    msg = interpret_mining_risks_ai(iv_df, bdf, comm_df, api_key="")
    assert "未配置" in msg


# ==================== TASK 3: Agent 3 (Multi-Model SOP + Live Threshold ROI + AI Advisor) ====================

def test_modeling_sop_multi_model_and_missing_time_amount():
    from agents.modeling_sop_agent import (
        advise_baseline_model_ai,
        build_roc_pr_plotly,
        evaluate_threshold_live,
        run_interactive_modeling_sop,
    )

    rng = np.random.default_rng(7)
    n = 300
    f1 = rng.normal(0, 1, size=n)
    f2 = rng.uniform(0, 100, size=n)
    y = ((f1 + 0.02 * f2 + rng.normal(0, 0.5, size=n)) > 1.6).astype(int)
    df = pd.DataFrame({
        "f1": f1,
        "f2": f2,
        "cat_card": rng.integers(1, 15, size=n),
        "label": y,
    })
    models_to_run = ["LogisticRegression", "RandomForest"]
    if HAS_LGB:
        models_to_run.append("LightGBM")
    if HAS_XGB:
        models_to_run.append("XGBoost")

    res = run_interactive_modeling_sop(
        df=df,
        target_col="label",
        time_col=None,
        amount_col=None,
        id_col=None,
        entity_cols=["cat_card"],
        selected_models=models_to_run,
        include_graph=True,
        include_woe=False,
    )
    assert res["split_warning"] is not None
    assert set(res["leaderboard_df"]["Model"]) == set(models_to_run)
    assert res["recommended_baseline"] in set(models_to_run)

    chosen = res["recommended_baseline"]
    thr_res = evaluate_threshold_live(res["y_oot"], res["oot_scores_by_model"][chosen], None, 0.30)
    assert thr_res["has_amount"] is False
    assert 0.0 <= thr_res["fpr"] <= 1.0

    roc_fig, pr_fig = build_roc_pr_plotly(res["y_oot"], res["oot_scores_by_model"][chosen], 0.30, chosen)
    assert roc_fig is not None and pr_fig is not None

    advice = advise_baseline_model_ai(res["leaderboard_df"], res["cleaning_report"], api_key="")
    assert "未配置" in advice


# ==================== TASK 4: Agent 4 (Dynamic Threshold + Custom Harness + Plotly Subgraph) ====================

def test_harness_custom_entity_prefix_catches_hallucination():
    from agents.harness import validate_evidence_citations

    report = {"summary": "Linked to MERCHANT_FAKE99 and TX_999"}
    ctx = {"transaction_id": 999, "allowed_entity_ids": ["TX_999", "MERCHANT_REAL01"], "nodes": []}
    chk = validate_evidence_citations(report, ctx, extra_prefixes=["MERCHANT"])
    assert chk["passed"] is False
    assert "MERCHANT_FAKE99" in chk["hallucinated_ids"]


def test_dynamic_threshold_coupling_and_plotly_subgraph(tmp_path: Path):
    import networkx as nx
    from agents.workflow import FraudInvestigationWorkflow, build_plotly_subgraph

    g = nx.Graph()
    g.add_edge("card:101", "email:risk.io", weight=5)
    lookup = {
        "card:101": {
            "node_type": "card", "degree_centrality": 0.5, "pagerank": 0.2,
            "community_id": 1, "community_size": 10, "community_fraud_rate": 0.18,
            "node_train_fraud_rate": 0.25, "node_train_tx_cnt": 8,
        },
        "email:risk.io": {
            "node_type": "email", "degree_centrality": 0.5, "pagerank": 0.2,
            "community_id": 1, "community_size": 10, "community_fraud_rate": 0.18,
            "node_train_fraud_rate": 0.20, "node_train_tx_cnt": 10,
        },
    }
    wf = FraudInvestigationWorkflow(
        project_dir=tmp_path,
        nx_graph=g,
        entity_lookup=lookup,
        binning_artifact=None,
        use_llm=False,
        gray_threshold=0.05,
        block_threshold=0.10,
    )
    res = wf.investigate(
        {"TransactionID": "ORD_999", "TransactionAmt": 220.0, "card1": 101, "P_emaildomain": "risk.io"},
        risk_score=0.14,
    )
    assert res["investigated"] is True
    assert res["initial_route"] == "BLOCK"
    assert res["harness_report"]["citation_check"]["passed"] is True
    fig = build_plotly_subgraph(res["graph_context"])
    assert fig is not None and len(fig.data) >= 2


# ==================== TASK 5: Unified 4-Tab Gradio Risk Studio ====================

def test_studio_session_data_loader_and_col_defaults(tmp_path: Path):
    from app.risk_studio import StudioSession, infer_default_columns

    df = pd.DataFrame({
        "TransactionID": [1, 2, 3],
        "TransactionDT": [100, 200, 300],
        "TransactionAmt": [50.0, 120.0, 400.0],
        "isFraud": [0, 0, 1],
        "card1": [1001, 1002, 1001],
        "DeviceInfo": ["iOS", "Windows", "iOS"],
        "P_emaildomain": ["gmail.com", "yahoo.com", "protonmail.com"],
        "addr1": [315, 325, 315],
    })
    defaults = infer_default_columns(df)
    assert defaults["target_col"] == "isFraud"
    assert defaults["time_col"] == "TransactionDT"
    assert defaults["amount_col"] == "TransactionAmt"
    assert defaults["id_col"] == "TransactionID"
    assert "card1" in defaults["entity_cols"]

    sess = StudioSession(project_dir=tmp_path)
    assert sess.active_df is None


@pytest.mark.skipif(not HAS_GRADIO, reason="gradio runs on Colab Linux")
def test_build_risk_studio_constructs_gradio_blocks(tmp_path: Path):
    import gradio as gr
    from app.risk_studio import build_risk_studio

    demo = build_risk_studio(project_dir=tmp_path)
    assert isinstance(demo, gr.Blocks)


# ==================== FINAL REVIEW REGRESSION TESTS (Critical #1–#3 & Important #4–#17, #20) ====================

def test_sql_harness_blocks_duckdb_file_and_env_reads():
    from agents.harness import validate_readonly_sql

    payloads = [
        "SELECT * FROM read_text('/proc/self/environ')",
        "SELECT * FROM read_csv_auto('/etc/passwd')",
        "SELECT * FROM read_parquet('/content/drive/MyDrive/secret.parquet')",
        "SELECT * FROM duckdb_secrets()",
        "SELECT getenv('DEEPSEEK_API_KEY')",
        "SELECT * FROM glob('/content/*')",
    ]
    for q in payloads:
        res = validate_readonly_sql(q)
        assert res["allowed"] is False, f"Failed to block DuckDB exfil payload: {q}"


def test_harness_underscore_entity_prefix_catches_hallucination():
    from agents.harness import validate_evidence_citations

    report = {"summary": "Linked to MERCHANT_ID_FAKE99 and P_EMAILDOMAIN_BAD01 and TX_999"}
    ctx = {
        "transaction_id": 999,
        "allowed_entity_ids": ["TX_999", "MERCHANT_ID_REAL01", "P_EMAILDOMAIN_REAL01"],
        "nodes": [],
    }
    chk = validate_evidence_citations(report, ctx, extra_prefixes=["MERCHANT_ID", "P_EMAILDOMAIN"])
    assert chk["passed"] is False
    assert "MERCHANT_ID_FAKE99" in chk["hallucinated_ids"]
    assert "P_EMAILDOMAIN_BAD01" in chk["hallucinated_ids"]


def test_compute_gray_threshold_never_exceeds_t2():
    from app.risk_studio import compute_gray_threshold

    for t2 in [0.02, 0.03, 0.05, 0.10, 0.25, 0.75, 0.95]:
        t1 = compute_gray_threshold(t2)
        assert 0.0 <= t1 < t2


def test_optbinning_scorecard_no_unused_toad_import():
    src = Path("modeling/optbinning_scorecard.py").read_text(encoding="utf-8")
    assert "\nimport toad\n" not in src


def test_init_wiki_store_is_idempotent_without_force(tmp_path: Path):
    import time
    from knowledge_base.wiki_store import init_wiki_store

    init_wiki_store(tmp_path)
    cat = tmp_path / "knowledge_base" / "wiki" / "wiki_catalog.json"
    mtime1 = cat.stat().st_mtime_ns
    time.sleep(0.05)
    init_wiki_store(tmp_path)
    mtime2 = cat.stat().st_mtime_ns
    assert mtime1 == mtime2


def test_binary_feature_binning_preserves_two_bins_and_sorted_order():
    from agents.mining_binning_agent import compute_binning_table

    df_bin = pd.DataFrame({
        "flag": [0] * 80 + [1] * 20,
        "isFraud": [0] * 78 + [1] * 2 + [0] * 10 + [1] * 10,
    })
    for m in ("quantile", "uniform", "chimerge", "tree"):
        bdf, iv = compute_binning_table(df_bin, "flag", "isFraud", method=m, max_bins=5)
        assert len(bdf) == 2, f"Binary feature collapsed in {m}: {bdf['Bin'].tolist()}"
        assert iv > 0.05

    # Ensure continuous bins are sorted ascending by lower interval bound even when input rows are descending
    df_desc = pd.DataFrame({
        "amt": np.linspace(500.0, 1.0, 200),
        "isFraud": ([1, 0, 0, 0, 0] * 40),
    })
    bdf_c, _ = compute_binning_table(df_desc, "amt", "isFraud", method="quantile", max_bins=5)
    bins = bdf_c["Bin"].tolist()
    assert bins[0].startswith("(-inf"), f"Bins out of order: {bins}"
    assert bins[-1].endswith("inf]") or bins[-1].endswith("inf)"), f"Bins out of order: {bins}"


def test_workflow_handles_nan_fields_weird_email_and_no_key_notice(tmp_path: Path):
    import networkx as nx
    from agents.workflow import FraudInvestigationWorkflow

    g = nx.Graph()
    g.add_edge("email:set@O'Brien.com", "merchant_id:M100", weight=3)
    lookup = {
        "email:set@O'Brien.com": {
            "node_type": "email", "degree_centrality": 0.5, "pagerank": 0.2,
            "community_id": 1, "community_size": 5, "community_fraud_rate": 0.22,
            "node_train_fraud_rate": 0.30, "node_train_tx_cnt": 5,
        },
        "merchant_id:M100": {
            "node_type": "merchant_id", "degree_centrality": 0.5, "pagerank": 0.2,
            "community_id": 1, "community_size": 5, "community_fraud_rate": 0.22,
            "node_train_fraud_rate": 0.20, "node_train_tx_cnt": 5,
        },
    }
    wf = FraudInvestigationWorkflow(
        project_dir=tmp_path,
        nx_graph=g,
        entity_lookup=lookup,
        binning_artifact=None,
        use_llm=False,
        gray_threshold=0.05,
        block_threshold=0.10,
        entity_config=[("email", "email"), ("merchant_id", "merchant_id")],
    )
    row = {
        "TransactionID": "ORD_NAN_1",
        "TransactionAmt": float("nan"),
        "TransactionDT": "2026-01-01T12:00:00Z",
        "uid_card_addr_tx_cnt": float("nan"),
        "uid_card_addr_amt_mean": float("nan"),
        "email": "set@O'Brien.com",
        "merchant_id": "M100",
    }
    res = wf.investigate(row, risk_score=0.25)
    assert res["investigated"] is True
    assert res["harness_report"]["cypher_guard_passed"] is True
    assert res["harness_report"]["citation_check"]["passed"] is True
    assert "未配置" in res.get("llm_status", "")


def test_ingest_sql_finding_handles_timestamp_and_decimal(tmp_path: Path):
    from decimal import Decimal
    from knowledge_base.wiki_store import ingest_sql_finding_to_wiki

    out = ingest_sql_finding_to_wiki(
        title="Date & Decimal Metric",
        question="test types",
        sql="SELECT 1",
        metric_definition="test",
        result_preview=[{"dt": pd.Timestamp("2026-05-01"), "usd": Decimal("199.95"), "cnt": np.int64(7)}],
        project_dir=tmp_path,
    )
    assert out["wiki_total_pages"] >= 1


def test_modeling_sop_datetime_nat_single_class_and_smoothed_graph():
    from agents.modeling_sop_agent import (
        _build_generic_train_graph,
        _map_generic_graph_features,
        build_roc_pr_plotly,
        run_interactive_modeling_sop,
    )

    # 1. Single-class OOT ROC/PR plot should not crash
    roc_f, pr_f = build_roc_pr_plotly(np.zeros(20, dtype=int), np.linspace(0.01, 0.9, 20), 0.3, "LR")
    assert roc_f is not None and pr_f is not None

    # 2. Too-small dataset should raise clear ValueError
    tiny = pd.DataFrame({"x": [1, 2, 3], "y": [0, 1, 0]})
    with pytest.raises(ValueError):
        run_interactive_modeling_sop(tiny, "y", None, None, None, [], ["LogisticRegression"])

    # 3. Leave-one-out + Empirical-Bayes smoothing prevents exact 1.0 target memorization on train
    tr_small = pd.DataFrame({
        "card1": ["C1", "C2", "C3", "C4", "C5"],
        "isFraud": [1, 0, 0, 0, 0],
    })
    _, lookup = _build_generic_train_graph(tr_small, ["card1"], "isFraud")
    gf_tr = _map_generic_graph_features(tr_small, ["card1"], lookup, global_fr=0.2, y_train=tr_small["isFraud"].values)
    assert float(gf_tr["_gf_card1_cfr"].iloc[0]) < 0.80, "In-sample target leakage detected on 1-row fraud community!"

    # 4. datetime64 feature column + NaT in time_col should not crash
    rng = np.random.default_rng(11)
    n = 120
    dts = pd.date_range("2026-01-01", periods=n, freq="h").to_series().reset_index(drop=True)
    dts.iloc[5] = pd.NaT
    df_dt = pd.DataFrame({
        "event_time": dts,
        "extra_ts": pd.date_range("2025-01-01", periods=n, freq="D"),
        "f1": rng.normal(0, 1, size=n),
        "card1": rng.integers(1, 10, size=n),
        "label": (rng.uniform(0, 1, size=n) > 0.8).astype(int),
    })
    res = run_interactive_modeling_sop(
        df=df_dt,
        target_col="label",
        time_col="event_time",
        amount_col=None,
        id_col=None,
        entity_cols=["card1"],
        selected_models=["LogisticRegression"],
        include_graph=True,
        include_woe=False,
    )
    assert len(res["leaderboard_df"]) == 1


def test_sql_agent_respects_use_llm_false_and_session_reset(tmp_path: Path, monkeypatch):
    from agents.sql_wiki_agent import SQLWikiDataAgent
    from app.risk_studio import StudioSession

    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-dummy-env-key")
    agent = SQLWikiDataAgent(project_dir=tmp_path, use_llm=False)
    assert agent._get_llm() is None

    sess = StudioSession(project_dir=tmp_path)
    sess.modeling_state = {"stale": True}
    sess.last_sql_result = {"stale": True}
    sess.last_investigation = {"stale": True}
    sess.reset_downstream()
    assert sess.modeling_state is None
    assert sess.last_sql_result is None
    assert sess.last_investigation is None


@pytest.mark.skipif(not HAS_DUCKDB, reason="duckdb runs on Colab Linux")
def test_sql_agent_caps_preview_rows_and_disables_external_access(tmp_path: Path):
    from agents.sql_wiki_agent import SQLWikiDataAgent

    df = pd.DataFrame({"x": np.arange(700), "y": np.arange(700) % 2})
    agent = SQLWikiDataAgent(project_dir=tmp_path, use_llm=False)
    agent.register_dataframe(df, "active_data")
    res = agent.run_interactive_query(question="all rows", custom_sql="SELECT x, y FROM active_data")
    assert res["row_count"] == 700
    assert len(res["df_result"]) == 500
    assert res["truncated"] is True
