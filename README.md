# FraudGraph-Risk-Agent

**图谱增强反欺诈建模与多智能体研判策略闭环平台**（基于 IEEE-CIS Fraud Detection 真实全量数据集 590,540 笔交易，端到端零数据泄露、零 Docker 纯云端落地）。

- **GitHub Pages 在线交互式取证工作台**：[https://deadcoderzzz.github.io/FraudGraph-Risk-Agent/](https://deadcoderzzz.github.io/FraudGraph-Risk-Agent/)（在仓库 `Settings → Pages` 将 Source 设为 `main` 分支 `/docs` 目录后生效）
- 本地离线预览：直接双击打开 `dashboard/fraudgraph_dashboard.html`（零外部 CDN 依赖，全部实测 JSON 已内联）

> 开启 GitHub Pages（`Settings → Pages → Source: main / docs`）后可直接在线交互体验全部 5 个取证工作台 Tab。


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

## 阶段二：三组消融实验真实结果（OOT 时间外测试集，88,581 笔交易）

| Model | Experiment | Features | OOT ROC-AUC | OOT PR-AUC | OOT KS | Recall@FPR≤2% | Train→OOT PSI | AUC Gain vs Base |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| XGBoost | Exp 1 (Baseline) | 436 | 0.9063 | 0.5548 | 0.6714 | 0.5362 | 0.0550 | +0.0000 |
| XGBoost | Exp 2 (+WOE) | 488 | 0.9061 | 0.5506 | 0.6672 | 0.5339 | 0.0570 | -0.0003 |
| XGBoost | Exp 3 (+Graph) | 514 | 0.9098 | 0.5561 | 0.6743 | 0.5465 | 0.0531 | +0.0034 |
| LightGBM | Exp 1 (Baseline) | 436 | 0.9103 | 0.5624 | 0.6731 | 0.5469 | 0.0000 | +0.0000 |
| LightGBM | Exp 2 (+WOE) | 488 | 0.9102 | 0.5689 | 0.6786 | 0.5556 | 0.0000 | -0.0001 |
| LightGBM | Exp 3 (+Graph) | 514 | 0.9121 | 0.5751 | 0.6761 | 0.5670 | 0.0000 | +0.0017 |

## 阶段三：多智能体回归评测与 Test Suite 状态（实测 24 条 OOT GRAY/BLOCK 案例）

| 治理检查项 | 实测值 | 状态 |
|---|---:|---|
| 证据引用无幻觉合规率 (≥95%) | 100.0% | PASS |
| 危险 Cypher 写操作拦截率 (=100%) | 100% (6/6) | PASS |
| XGBoost Train→OOT 评分 PSI (<0.25) | 0.0531 | PASS |
| /score 初筛接口 P99 延迟 (<100ms) | 15.21 ms | PASS |
| 多智能体研判一致率 (≥75%) | 75.0% (24 样本) | PASS |

- **Agent 平均 / P99 耗时**：`3074.31 ms` / `4938.46 ms`
- **平均单次 Token 消耗**：`1253.3`（Prompt: `958.0`, Completion: `295.3`）
- **FastAPI `/score` 100 次压测延迟**：P50 `7.293 ms` / P95 `10.396 ms` / P99 `15.213 ms`

### 真实高危案例研判报告精简样例（`eval/sample_report.json`）

```json
{
  "case_id": "CASE-001",
  "transaction_id": 3489000,
  "risk_score": 0.838059,
  "risk_tier_5": "HIGH",
  "risk_level": "BLOCK",
  "action": "BLOCK_AND_PROPAGATE",
  "confidence": 0.92,
  "root_sha256": "3eaa9bee51409b7895d5666536299f05a100fb06715e4b34f37e6fac02c20046",
  "evidence_count": 3,
  "top_counterfactual": {
    "feature": "C5",
    "iv": 0.541896,
    "current_value": 0.0,
    "current_bin": "(-inf, 0.50)",
    "current_woe": -0.37186,
    "current_bin_fraud_rate": 0.050214,
    "risk_lift_vs_base": 2.9575,
    "risk_contribution": 0.033236,
    "target_low_risk_bin": "[0.50, 1.50)",
    "target_bin_fraud_rate": 0.006753,
    "target_bin_woe": 1.679134,
    "expected_fraud_rate_reduction": 0.043461
  },
  "top_sop_match": {
    "sop_id": "SOP-001",
    "title": "High-Risk Encrypted Email Domain Cash-Out Ring (protonmail.com / anonymous)",
    "category": "Identity & Email Risk",
    "score": 0.32,
    "excerpt": "SOP-001: High-Risk Encrypted Email Domain Cash-Out Ring. Pattern: Transactions associated with privacy-focused or disposable email domains (such as protonmail.com, anonymous.com, mail.com) combined with high TransactionAmt (> $200) or newly seen uid_card_addr "
  },
  "dsl_rule_draft": "IF risk_score > 0.8 AND (DEVICE_8C7405 IN neighbors OR DEVICE_309863 IN neighbors) THEN BLOCK_AND_PROPAGATE"
}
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
