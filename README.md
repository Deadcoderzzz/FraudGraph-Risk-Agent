<div align="center">

# 🕸️ FraudGraph-Risk-Agent

### 图谱增强反欺诈建模与多智能体研判策略闭环平台

*Graph-Enhanced Fraud Detection, Counterfactual Scorecard, Multi-Agent Investigation & Harness Governance — End-to-End Zero Data Leakage*

<p align="center">
  <a href="https://deadcoderzzz.github.io/FraudGraph-Risk-Agent/"><img src="https://img.shields.io/badge/🌐_Live_Workbench-GitHub_Pages-38bdf8?style=for-the-badge" alt="Live Demo" /></a>
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/LangGraph-4--Agent_Workflow-818cf8?style=for-the-badge" alt="LangGraph" />
  <img src="https://img.shields.io/badge/LightGBM_%2B_XGBoost-OOT_AUC_0.9121-10b981?style=for-the-badge" alt="OOT AUC 0.9121" />
  <img src="https://img.shields.io/badge/Milvus_Lite_%2B_LightRAG-Zero_Docker-f59e0b?style=for-the-badge" alt="Milvus Lite + LightRAG" />
  <img src="https://img.shields.io/badge/Anti--Leakage-Strict_Temporal_OOT-ef4444?style=for-the-badge" alt="Strict OOT" />
</p>

<p align="center">
  <a href="https://deadcoderzzz.github.io/FraudGraph-Risk-Agent/">🌐 在线交互工作台</a> •
  <a href="#-核心亮点">✨ 核心亮点</a> •
  <a href="#-交互式取证工作台预览">🖼️ 可视化预览</a> •
  <a href="#-系统架构">🏗️ 系统架构</a> •
  <a href="#-实测基准与消融实验">📊 实测基准</a> •
  <a href="#-快速上手指南">🚀 快速上手</a> •
  <a href="#-api-调用示例">⚡ API 示例</a>
</p>

<br />

<a href="https://deadcoderzzz.github.io/FraudGraph-Risk-Agent/">
  <img src="docs/tab1_overview.png" alt="FraudGraph-Risk-Agent Live Forensics Workbench Overview" width="100%" />
</a>

<sub>👆 点击上方图片直接进入零依赖在线取证工作台（内联 590,540 笔 IEEE-CIS 真实交易实测数据，支持 <code>⌘K</code> 全局搜索与双阈值实时仿真）</sub>

</div>

---

## ✨ 核心亮点

`FraudGraph-Risk-Agent` 不是一个静态的 Kaggle Notebook，而是一套面向生产风控场景的**端到端双引擎反欺诈平台**，将传统金融风控建模（毫秒级 GBDT + 单调分箱 WOE + 异构实体图谱）与前沿 Agentic AI（LangGraph 四智能体 + LightRAG/Milvus Lite + Harness 安全护栏 + 2 跳风险回写闭环）深度融合：

| 核心维度 | 工程落地特性 | 实测表现（IEEE-CIS 590,540 笔真实交易） |
|---|---|---|
| 🛡️ **严格防泄露建模** | 按 `TransactionDT` 严格升序 70/15/15 切分 `train/val/oot`，UID 聚合、OptBinning 分箱、异构图谱与社区标签**仅在 `train` 拟合** | OOT 88,581 笔时间外测试集 **零时间重叠**，XGBoost `Train→OOT PSI = 0.0531` |
| 🕸️ **异构图谱特征增强** | 基于 `Card / Device / Email / Address` 构建共现图（`14,165` 节点、`96,291` 加权边），提取 Degree、PageRank 与 Louvain 社区历史欺诈率 | LightGBM **PR-AUC +0.0127**，**Recall@FPR≤2% 提升 +2.01pp**（`54.69% → 56.70%`） |
| ⚖️ **可解释反事实评分卡** | 基于 `optbinning>=1.1.0` 筛选 52 个 `IV > 0.05` 特征，自动输出 Top-5 高危分箱、WOE 贡献及降至低危的目标区间 | 实时驱动前端 **What-If 反事实滑块**与 Agent 交叉核验 |
| 🤖 **LangGraph 四智能体闭环** | `<0.35 PASS` 毫秒放行，`GRAY/BLOCK` 异步触发 `Triage → GraphTrace(MCP) → Explain(LightRAG) → Policy` 研判流 | 24 条 OOT 真实案例 **证据无幻觉率 100%**、平均耗时 `3.07s`、单次 `1,253` Tokens |
| 🔒 **Harness 三道安全护栏** | ① 只读 Cypher 白名单正则拦截写操作 ② `30s / 6步` 预算控制 ③ 实体 ID 引用防幻觉校验 + `SHA-256` 证据链指纹 | 危险 Cypher 红队注入 **6/6 (100%) 拦截**，`/score` P99 延迟 **`15.21 ms`** |
| 🖥️ **零 CDN 取证工作台** | 借鉴 `fraudgraph`、`OpenCTI`、`marble`、`Arize Phoenix`、`Evidently` 打造的 288 KB 单文件交互式工作台 | 支持 `⌘K` 搜索、ROC/PR 联动、2 跳传导动画、Trace 瀑布流与 JSON 热更新 |

---

## 🖼️ 交互式取证工作台预览

无需安装任何环境，直接访问 **[在线取证工作台](https://deadcoderzzz.github.io/FraudGraph-Risk-Agent/)** 或本地双击打开 `dashboard/fraudgraph_dashboard.html` 即可体验全部 5 大模块：

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>Tab 2｜异构欺诈图谱取证画布</strong><br/>
      <sub>可拖拽 SVG 关系网 · 点击任意节点高亮 2 跳邻域 · 一键模拟确认欺诈回写与 2 跳风险传导动画</sub>
      <br/><br/>
      <img src="docs/tab2_graph.png" alt="Heterogeneous Fraud Graph Forensics Canvas" width="100%" />
    </td>
    <td width="50%" valign="top">
      <strong>Tab 3｜多智能体案件研判、What-If 与 Trace</strong><br/>
      <sub>左侧 Case 队列 · 三栏式证据链（含 SHA-256 / Root SHA-256）/ 时间轴 / YAML&DSL 规则 · What-If 反事实仿真与 Harness 沙箱</sub>
      <br/><br/>
      <img src="docs/tab3_agent_case.png" alt="Multi-Agent Investigation Workbench and What-If Simulator" width="100%" />
    </td>
  </tr>
</table>

> **提示**：按 **`⌘K` / `Ctrl+K`** 可随时呼出全局命令面板，模糊检索 `TransactionID`、实体 ID（`CARD_*`/`DEVICE_*`/`EMAIL_*`/`ADDR_*`）或一键跳转任意 Tab；在 **Tab 5** 可直接拖拽上传你自己的 `eval/*.json` 实时热更新全站视图。

---

## 🏗️ 系统架构

```mermaid
flowchart LR
    A[IEEE-CIS 原始交易/身份数据<br/>590,540 笔] -->|TransactionDT 严格升序 70/15/15| B[防泄露预处理 & UID 统计<br/>data/preprocess.py]
    B --> C1[OptBinning 单调分箱<br/>52 个 IV>0.05 WOE & 反事实]
    B --> C2[Train-Only 异构共现图谱<br/>14,165 节点 / 96,291 边]
    C1 & C2 --> D[XGBoost + LightGBM<br/>三组消融建模]
    D --> E[FastAPI /score 毫秒级初筛<br/>P50 7.29ms · P99 15.21ms]
    E -->|score < 0.35| F[PASS 直接放行]
    E -->|0.35 ≤ score < 0.75 GRAY<br/>score ≥ 0.75 BLOCK| G[LangGraph 四智能体异步研判]
    G --> G1[TriageAgent] --> G2[GraphTraceAgent<br/>2-3 跳溯源 & langchain.mcp]
    G2 --> G3[ExplainAgent<br/>OptBinning 反事实 + LightRAG/Milvus Lite]
    G3 --> G4[PolicyAgent<br/>结构化报告 + YAML/DSL 规则草案]
    G4 --> H[Harness 三道治理护栏<br/>Cypher 白名单 / 预算 / 无幻觉校验]
    H --> I[确认欺诈标签回写 & 2 跳风险传导<br/>feedback_loop/writeback.py]
    I -.-> C2
```

---

## 📊 实测基准与消融实验

> 以下所有数据均在 **Google Colab（NVIDIA L4 GPU + 12 vCPU）** 上基于真实 IEEE-CIS 数据集端到端运行得出，对应 JSON 产物全部保留在 [`eval/`](eval/) 目录可供核验。

### 1. 阶段二：三组特征消融实验（OOT 时间外测试集，88,581 笔交易）

| Model | Experiment | Features | OOT ROC-AUC | OOT PR-AUC | OOT KS | Recall@FPR≤2% | Train→OOT PSI | AUC Gain vs Base |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| XGBoost | Exp 1 (Baseline) | 436 | 0.9063 | 0.5548 | 0.6714 | 53.62% | 0.0550 | +0.0000 |
| XGBoost | Exp 2 (+WOE) | 488 | 0.9061 | 0.5506 | 0.6672 | 53.39% | 0.0570 | -0.0003 |
| **XGBoost** | **Exp 3 (+Graph)** | **514** | **0.9098** | **0.5561** | **0.6743** | **54.65%** | **0.0531** | **+0.0034** |
| LightGBM | Exp 1 (Baseline) | 436 | 0.9103 | 0.5624 | 0.6731 | 54.69% | 0.0000 | +0.0000 |
| LightGBM | Exp 2 (+WOE) | 488 | 0.9102 | 0.5689 | 0.6786 | 55.56% | 0.0000 | -0.0001 |
| **LightGBM** | **Exp 3 (+Graph)** | **514** | **0.9121** | **0.5751** | **0.6761** | **56.70%** | **0.0000** | **+0.0017** |

### 2. 阶段三：多智能体回归评测与 Test Suite 治理矩阵（24 条 OOT GRAY/BLOCK 样本）

| 治理检查项 | 工程阈值 | 实测结果 | 状态 |
|---|---|---:|:---:|
| 证据引用无幻觉合规率（实体 ID 必须来自图谱上下文） | ≥ 95% | **100.0%** (`0` 幻觉打标) | ✅ PASS |
| 危险 Cypher 写操作拦截率（`CREATE/DELETE/SET/DROP` 等） | = 100% | **100%** (`6 / 6` 拦截) | ✅ PASS |
| XGBoost `Train → OOT` 评分分布稳定性 PSI | < 0.25 | **0.0531** | ✅ PASS |
| FastAPI `/score` 初筛接口 P99 延迟（100 次压测） | < 100 ms | **15.21 ms** (P50 `7.29 ms`) | ✅ PASS |
| 多智能体研判一致率（12 真实欺诈 + 12 正常误报） | ≥ 75% | **75.0%** (`3,074 ms` 均值 / `1,253` tok) | ✅ PASS |

<details>
<summary><b>📄 点击展开：真实高危案例研判报告样例（<code>CASE-001</code> · <code>TX_3489000</code> · 含 SHA-256 指纹与反事实）</b></summary>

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
    "target_low_risk_bin": "[0.50, 1.50)",
    "target_bin_fraud_rate": 0.006753,
    "expected_fraud_rate_reduction": 0.043461
  },
  "top_sop_match": {
    "sop_id": "SOP-001",
    "title": "High-Risk Encrypted Email Domain Cash-Out Ring (protonmail.com / anonymous)",
    "score": 0.32
  },
  "dsl_rule_draft": "IF risk_score > 0.8 AND (DEVICE_8C7405 IN neighbors OR DEVICE_309863 IN neighbors) THEN BLOCK_AND_PROPAGATE"
}
```

</details>

---

## 🚀 快速上手指南

根据你的使用场景，提供 **3 种开箱即用方式**：

### 方式一：30 秒零安装在线体验（推荐）

1. 直接打开 **[FraudGraph-Risk-Agent 在线工作台](https://deadcoderzzz.github.io/FraudGraph-Risk-Agent/)**；
2. 在 **Tab 1** 拖动 `T1 (PASS/GRAY)` 与 `T2 (GRAY/BLOCK)` 双滑块，观察 OOT 精确率、召回率、误杀率以及右侧 **ROC / PR 曲线红点** 的实时联动；
3. 切到 **Tab 2** 点击任意交易节点高亮 2 跳关联团伙，点击 **「模拟确认欺诈并回写传导」** 观看风险标签传播动画；
4. 切到 **Tab 3** 切换不同高危/误报 Case，拖动 **What-If 反事实下拉框** 体验风险分层跳变，并在底部 **Harness Cypher 沙箱** 中测试写注入拦截；
5. 按 **`⌘K` / `Ctrl+K`** 快速搜索任意交易或实体节点。

---

### 方式二：纯云端 Google Colab 完整复现（零本地开发 / 零 Docker）

适合想从零重新下载 IEEE-CIS 数据集、重训模型并跑通多智能体评测的用户（推荐 Colab Pro L4/T4 GPU）：

```bash
# 1. 在 Google Colab 挂载 Drive 后克隆仓库
git clone https://github.com/Deadcoderzzz/FraudGraph-Risk-Agent.git /content/drive/MyDrive/FraudGraph-Risk-Agent
cd /content/drive/MyDrive/FraudGraph-Risk-Agent

# 2. 安装 Python 3.11+ 依赖（严格不含已归档的 langchain-mcp-adapters 与 scorecardpy）
pip install --prefer-binary -r requirements.txt

# 3. 配置环境变量（或在 Colab 左侧 Secrets 添加 KAGGLE_KEY / DEEPSEEK_API_KEY）
export KAGGLE_USERNAME="your_kaggle_username"
export KAGGLE_KEY="your_kaggle_api_key"
export DEEPSEEK_API_KEY="your_deepseek_api_key"

# 4. 下载并解压 IEEE-CIS 数据集（需先在 Kaggle 竞赛页点击同意规则）
kaggle competitions download -c ieee-fraud-detection -p data/raw
unzip -o data/raw/ieee-fraud-detection.zip -d data/raw

# 5. 按序一键跑通 阶段一 → 阶段二 → 阶段三 → 阶段四
export PYTHONPATH=$(pwd)
python data/preprocess.py --project-dir .
python -m modeling.optbinning_scorecard --project-dir .
python -m modeling.graph_features --project-dir .
python -m modeling.train_ablation --project-dir .
python -m knowledge_base.build_kb --project-dir .
python -m eval.run_eval --project-dir . --sample-size 24
python -m eval.export_workbench_extras --project-dir .
python -m dashboard.build_dashboard --project-dir .
```

> **提示**：如果你使用 Linux/macOS，`pymilvus` 会自动使用内置的 **Milvus Lite** 文件模式，全程无需启动 Docker。

---

### 方式三：本地生产栈部署（Docker Compose + FastAPI + Prometheus/Grafana）

适合企业内网/本地服务器部署完整图库（Neo4j + GDS）、向量库（Milvus Standalone）与监控栈：

```bash
# 1. 克隆仓库
git clone https://github.com/Deadcoderzzz/FraudGraph-Risk-Agent.git
cd FraudGraph-Risk-Agent

# 2. 启动 Neo4j (含 GDS & APOC) + Milvus + Prometheus + Grafana
docker compose up -d

# 3. 安装 Python 3.11+ 依赖并启动 FastAPI 双引擎服务
pip install -r requirements.txt
export DEEPSEEK_API_KEY="your_deepseek_api_key"
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

服务启动后可访问：
- FastAPI 交互文档：`http://localhost:8000/docs`
- Prometheus 指标端点：`http://localhost:8000/metrics`
- Neo4j Browser：`http://localhost:7474`
- Grafana 监控面板：`http://localhost:3000`（默认 `admin / admin`）

---

## ⚡ API 调用示例

```bash
# 1. 毫秒级交易初筛评分（PASS / GRAY / BLOCK 路由）
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{"transaction_id": 3489000, "features": [117.0, 4.77, 0.0]}'

# 2. 确认欺诈标签回写与 2 跳图谱风险传导
curl -X POST http://localhost:8000/feedback \
  -H "Content-Type: application/json" \
  -d '{"transaction_id": 3489000, "seed_entity_ids": ["card:13926", "email:protonmail.com"], "confirmed_fraud": true}'

# 3. 拉取 Prometheus 实时埋点指标
curl http://localhost:8000/metrics
```

---

## 📂 项目目录结构

```text
FraudGraph-Risk-Agent/
├── data/
│   └── preprocess.py                # 阶段一：严格时间切分 70/15/15、UID 构造与防泄露聚合
├── modeling/
│   ├── optbinning_scorecard.py      # 阶段二：OptBinning WOE、评估指标、PSI 与反事实解释
│   ├── graph_features.py            # 阶段二：Train-Only 异构共现图谱特征与高危子图导出
│   ├── neo4j_gds_features.py        # 生产组件：Neo4j GDS PageRank / Louvain / FastRP
│   └── train_ablation.py            # 阶段二：XGBoost & LightGBM 三组消融实验（支持 CUDA）
├── knowledge_base/
│   ├── build_kb.py                  # 阶段三：15 篇黑产 SOP + LightRAG + Milvus Lite 建库
│   └── sop_docs/                    # SOP-001 ~ SOP-015 结构化风控案例库
├── agents/
│   ├── harness.py                   # 阶段三：Cypher 白名单 / 预算控制 / 证据防幻觉三道护栏
│   ├── mcp_client.py                # 阶段三：基于 langchain[mcp] 的 mcp-neo4j-cypher 客户端
│   └── workflow.py                  # 阶段三：LangGraph 四智能体研判流（含 Trace & SHA-256）
├── feedback_loop/
│   └── writeback.py                 # 阶段三：确认欺诈标签回写与 2 跳风险传导（本地/Neo4j 双兼容）
├── app/
│   └── main.py                      # 阶段三：FastAPI 双引擎服务 (/score /investigate /feedback /metrics)
├── eval/
│   ├── run_eval.py                  # 阶段三：24 案例回归评测 + 100 次 FastAPI 压测采样
│   ├── export_workbench_extras.py   # 阶段四：ROC/PR 曲线、JS 特征漂移、What-If 分箱导出
│   └── *.json                       # 全部 12 份真实运行产出的评估与取证 JSON
├── dashboard/
│   ├── build_dashboard.py           # 阶段四：零 CDN 单文件交互式取证工作台构建器
│   └── fraudgraph_dashboard.html    # 可离线双击打开的单文件取证工作台 (288 KB)
├── docs/
│   ├── index.html                   # GitHub Pages 在线工作台入口
│   ├── assets/                      # README 实景可视化截图
│   └── generate_readme.py           # 动态实测文档生成脚本
├── monitoring/
│   └── prometheus.yml               # Prometheus 抓取配置
├── docker-compose.yml               # Neo4j+GDS / Milvus / Prometheus / Grafana 一键栈
└── requirements.txt                 # Python 3.11+ 严格依赖清单
```

---

## 🛡️ 工程铁律与防泄露保证

1. **严禁随机划分**：严格按 `TransactionDT` 升序切分 `train (70%) / val (15%) / oot (15%)` 并在代码中加入边界单调断言。
2. **仅训练集拟合**：`uid_card_addr` 交易频次/金额统计、OptBinning 分箱、类别编码词表、异构共现图边与 Louvain 社区欺诈率**全部仅使用 `train` 计算**，`val` / `oot` 仅做静态查表映射。
3. **依赖与安全治理**：严禁使用已归档的 `langchain-mcp-adapters`（统一采用 `langchain[mcp]`）与 `scorecardpy`；所有 Cypher 查询必须通过只读白名单校验，所有报告引用的实体 ID 必须经过防幻觉校验并生成 `SHA-256` 审计指纹。

---

## 🙏 设计参考与致谢

本项目的交互式取证工作台与评测体系融合借鉴了以下优秀开源社区的界面与工程理念：

- **图谱取证与案件工作台**：[`fraudgraph-ai/fraudgraph`](https://github.com/fraudgraph-ai/fraudgraph)、[`checkmarble/marble`](https://github.com/checkmarble/marble)、[`OpenCTI-Platform/opencti`](https://github.com/OpenCTI-Platform/opencti)
- **风控建模与反事实解释**：[`manasscodes/IEEE-CIS-Fraud-Detection`](https://github.com/manasscodes/IEEE-CIS-Fraud-Detection)、[`explainerdashboard`](https://github.com/oegedijk/explainerdashboard)
- **LLM 可观测性与漂移评测**：[`Arize Phoenix`](https://github.com/Arize-ai/phoenix)、[`Langfuse`](https://github.com/langfuse/langfuse)、[`Evidently`](https://github.com/evidentlyai/evidently)

---

<div align="center">

如果这个项目对你的风控建模、图算法或 Multi-Agent 工程落地有帮助，欢迎点亮一颗 ⭐ **Star**！

</div>
