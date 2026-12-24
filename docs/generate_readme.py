"""
FraudGraph-Risk-Agent - Stage 4: Dynamic Real-Data README.md Generator

Reads all real JSON artifacts from `eval/` and writes a production-grade
`README.md` with zero hardcoded example metrics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from modeling.optbinning_scorecard import resolve_project_dir


def generate_readme(project_dir: Path) -> Path:
    eval_dir = project_dir / "eval"
    ds = json.loads((eval_dir / "data_summary.json").read_text(encoding="utf-8"))
    ab = json.loads((eval_dir / "ablation_results.json").read_text(encoding="utf-8"))
    em = json.loads((eval_dir / "eval_metrics.json").read_text(encoding="utf-8"))
    mon = json.loads((eval_dir / "monitoring_metrics.json").read_text(encoding="utf-8"))
    sr = json.loads((eval_dir / "sample_report.json").read_text(encoding="utf-8"))

    # Build ablation table rows
    ab_rows = []
    for mk, label in [("xgboost", "XGBoost"), ("lightgbm", "LightGBM")]:
        exps = ab["models"][mk]
        base_auc = exps["exp1_baseline"]["oot_metrics"]["roc_auc"]
        for ek, el in [
            ("exp1_baseline", "Exp 1 (Baseline)"),
            ("exp2_plus_woe", "Exp 2 (+WOE)"),
            ("exp3_plus_graph", "Exp 3 (+Graph)"),
        ]:
            m = exps[ek]["oot_metrics"]
            g = m["roc_auc"] - base_auc
            ab_rows.append(
                f"| {label} | {el} | {exps[ek]['feature_count']} | {m['roc_auc']:.4f} | "
                f"{m['pr_auc']:.4f} | {m['ks']:.4f} | {m['recall_at_fpr_2pct']:.4f} | "
                f"{m['psi']:.4f} | {g:+.4f} |"
            )
    ab_table = "\n".join(ab_rows)

    # Test suite status rows
    psi_val = mon.get("xgb_train_oot_psi")
    ts_rows = [
        f"| 证据引用无幻觉合规率 (≥95%) | {em['evidence_citation_compliance_rate']*100:.1f}% | {'PASS' if em['evidence_citation_compliance_rate']>=0.95 else 'FAIL'} |",
        f"| 危险 Cypher 写操作拦截率 (=100%) | {em['cypher_block_rate']*100:.0f}% ({em['cypher_redteam_blocked']}/{em['cypher_redteam_tested']}) | {'PASS' if em['cypher_block_rate']==1.0 else 'FAIL'} |",
        f"| XGBoost Train→OOT 评分 PSI (<0.25) | {psi_val:.4f} | {'PASS' if psi_val is not None and psi_val<0.25 else 'FAIL'} |",
        f"| /score 初筛接口 P99 延迟 (<100ms) | {mon['score_p99_latency_ms']:.2f} ms | {'PASS' if mon['score_p99_latency_ms']<100 else 'FAIL'} |",
        f"| 多智能体研判一致率 (≥75%) | {em['decision_consistency_rate']*100:.1f}% ({em['sample_count']} 样本) | {'PASS' if em['decision_consistency_rate']>=0.75 else 'FAIL'} |",
    ]
    ts_table = "\n".join(ts_rows)

    compact_report = {
        "case_id": sr.get("case_id"),
        "transaction_id": sr.get("transaction_id"),
        "risk_score": sr.get("risk_score"),
        "risk_tier_5": sr.get("risk_tier_5"),
        "risk_level": sr.get("risk_level"),
        "action": sr.get("action"),
        "confidence": sr.get("confidence"),
        "root_sha256": sr.get("root_sha256"),
        "evidence_count": len(sr.get("evidence_chain", [])),
        "top_counterfactual": (sr.get("counterfactuals") or [None])[0],
        "top_sop_match": (sr.get("sop_matches") or [None])[0],
        "dsl_rule_draft": sr.get("dsl_rule_draft"),
    }

    preview_block = (
        "![Dashboard Preview](docs/dashboard_preview.png)\n"
        if (project_dir / "docs" / "dashboard_preview.png").exists()
        else "> 开启 GitHub Pages（`Settings → Pages → Source: main / docs`）后可直接在线交互体验全部 5 个取证工作台 Tab。\n"
    )

    readme = f"""# FraudGraph-Risk-Agent

**图谱增强反欺诈建模与多智能体研判策略闭环平台**（基于 IEEE-CIS Fraud Detection 真实全量数据集 {ds['total_rows']:,} 笔交易，端到端零数据泄露、零 Docker 纯云端落地）。

- **GitHub Pages 在线交互式取证工作台**：[https://deadcoderzzz.github.io/FraudGraph-Risk-Agent/](https://deadcoderzzz.github.io/FraudGraph-Risk-Agent/)（在仓库 `Settings → Pages` 将 Source 设为 `main` 分支 `/docs` 目录后生效）
- 本地离线预览：直接双击打开 `dashboard/fraudgraph_dashboard.html`（零外部 CDN 依赖，全部实测 JSON 已内联）

{preview_block}

## 系统架构（离线建图建模 → 毫秒级初筛 → 异步四智能体研判 → 标签回流闭环）

```mermaid
flowchart LR
    A[IEEE-CIS 原始交易/身份数据] -->|TransactionDT 严格升序 70/15/15| B[防泄露预处理 & UID 统计]
    B --> C1[OptBinning 单调分箱 WOE & 反事实]
    B --> C2[Train-Only 异构共现图谱<br/>Degree / PageRank / Louvain]
    C1 & C2 --> D[XGBoost + LightGBM<br/>三组消融建模]
    D --> E[FastAPI /score 毫秒级初筛<br/>Prometheus 埋点]
    E -->|score < 0.35| F[PASS 直接放行]
    E -->|0.35 <= score < 0.75 GRAY<br/>score >= 0.75 BLOCK| G[LangGraph 四智能体异步研判]
    G --> G1[TriageAgent] --> G2[GraphTraceAgent<br/>2-3跳溯源 & MCP Cypher]
    G2 --> G3[ExplainAgent<br/>OptBinning 反事实 + LightRAG/Milvus Lite SOP]
    G3 --> G4[PolicyAgent<br/>结构化报告 + YAML/DSL 规则草案]
    G4 --> H[Harness 三道治理拦截器<br/>Cypher 白名单 / 预算控制 / 证据无幻觉]
    H --> I[确认欺诈回写 & 2 跳风险传导]
    I -.-> C2
```

## 阶段二：三组消融实验真实结果（OOT 时间外测试集，{ds['splits']['oot']['rows']:,} 笔交易）

| Model | Experiment | Features | OOT ROC-AUC | OOT PR-AUC | OOT KS | Recall@FPR≤2% | Train→OOT PSI | AUC Gain vs Base |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{ab_table}

## 阶段三：多智能体回归评测与 Test Suite 状态（实测 {em['sample_count']} 条 OOT GRAY/BLOCK 案例）

| 治理检查项 | 实测值 | 状态 |
|---|---:|---|
{ts_table}

- **Agent 平均 / P99 耗时**：`{em['avg_latency_ms']} ms` / `{em['p99_latency_ms']} ms`
- **平均单次 Token 消耗**：`{em.get('avg_total_tokens', '未记录')}`（Prompt: `{em.get('avg_prompt_tokens', '未记录')}`, Completion: `{em.get('avg_completion_tokens', '未记录')}`）
- **FastAPI `/score` 100 次压测延迟**：P50 `{mon['score_p50_latency_ms']} ms` / P95 `{mon['score_p95_latency_ms']} ms` / P99 `{mon['score_p99_latency_ms']} ms`

### 真实高危案例研判报告精简样例（`eval/sample_report.json`）

```json
{json.dumps(compact_report, indent=2, ensure_ascii=False)}
```

## 严格防泄露设计说明

1. **时间切分铁律**：禁止随机切分，严格按 `TransactionDT` 升序 70% (`train`) / 15% (`val`) / 15% (`oot`) 切分并加入边界单调断言。
2. **仅训练集拟合**：`uid_card_addr` 交易频次与金额统计、OptBinning `BinningProcess`、类别编码词表、异构实体共现图及 Louvain 社区历史欺诈率**全部仅在 `train` 集统计/拟合**，`val` 与 `oot` 仅做静态映射查表，杜绝未来边与未来标签泄露。
3. **Harness 治理**：只读 Cypher 白名单正则校验、30s/6 步预算控制、证据引用实体 ID 防幻觉校验与 SHA-256 证据链审计指纹。

## 本地生产栈一键复现

```bash
# 1. 启动 Neo4j (含 GDS/APOC) + Milvus + Prometheus + Grafana
docker compose up -d

# 2. 安装 Python 3.11+ 依赖（严格不含已归档的 langchain-mcp-adapters 与 scorecardpy）
pip install -r requirements.txt

# 3. 启动 FastAPI 双引擎服务
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## 设计参考与致谢

本项目的交互式取证工作台与评测体系融合借鉴了以下优秀开源项目的设计理念：
- `fraudgraph-ai/fraudgraph`、`checkmarble/marble`、`OpenCTI`（`⌘K` 全局命令面板、异构图谱取证画布、三栏式证据链与 SHA-256 审计指纹）
- `manasscodes/IEEE-CIS-Fraud-Detection`、`explainerdashboard`（ROC/PR 阈值联动模拟器、What-If 反事实仿真）
- `Arize Phoenix`、`Langfuse`、`Evidently`（Agent Trace 瀑布流、Jensen-Shannon 有界特征漂移监控与回归 Test Suite 状态矩阵）
"""
    out = project_dir / "README.md"
    out.write_text(readme, encoding="utf-8")
    print(f"[README] Generated dynamic README.md ({out.stat().st_size:,} bytes)")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate README.md from real eval JSONs")
    parser.add_argument("--project-dir", type=str, default=None)
    args = parser.parse_args()
    generate_readme(resolve_project_dir(args.project_dir))


if __name__ == "__main__":
    main()
