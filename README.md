<div align="center">

# 🕸️ FraudGraph-Risk-Agent v2.0

### 模块化可插拔反欺诈风控 Agent Team 与全链路取证闭环平台

*Plug-and-Play 5-Agent RiskOps Team (SQL+WikiRAG · Auto-Modeling SOP · Parallel Investigators + Critic · HITL Writeback) — End-to-End Zero Data Leakage*

<p align="center">
  <a href="https://deadcoderzzz.github.io/FraudGraph-Risk-Agent/"><img src="https://img.shields.io/badge/🌐_Live_Workbench_v2.0-GitHub_Pages-38bdf8?style=for-the-badge" alt="Live Demo" /></a>
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/Agent_Team-5_Modular_Agents-818cf8?style=for-the-badge" alt="5 Modular Agents" />
  <img src="https://img.shields.io/badge/OOT_Saved-%24194%2C273_%40_FPR%E2%89%A42%25-10b981?style=for-the-badge" alt="$194K Saved" />
  <img src="https://img.shields.io/badge/DuckDB_%2B_WikiRAG-SQL_Guard_6%2F6-f59e0b?style=for-the-badge" alt="DuckDB + WikiRAG" />
  <img src="https://img.shields.io/badge/Harness-100%25_Zero_Hallucination-ef4444?style=for-the-badge" alt="Zero Hallucination" />
</p>

<p align="center">
  <a href="https://deadcoderzzz.github.io/FraudGraph-Risk-Agent/">🌐 在线工作台 v2.0</a> •
  <a href="#-v20-核心升级与产品亮点">✨ v2.0 亮点</a> •
  <a href="#-模块化-5-agent-team-架构">🏗️ 架构设计</a> •
  <a href="#-实测基准与美元资损-roi">📊 实测基准</a> •
  <a href="#-sql-data-agent--wikirag-实测发现">🗄️ SQL+WikiRAG</a> •
  <a href="#-快速上手按需勾选-agent-颗粒度">🚀 快速上手</a>
</p>

<br />

<a href="https://deadcoderzzz.github.io/FraudGraph-Risk-Agent/">
  <img src="docs/tab0_agent_team.png" alt="FraudGraph-Risk-Agent v2.0 Modular Agent Team Console" width="100%" />
</a>

<sub>👆 点击上方图片直接进入零 CDN 在线取证工作台 v2.0（支持 <b>运营取证 / 算法策略双视角切换</b>、3 套场景预设、5 个 Agent 自由开关、<code>⌘K</code> 全局搜索与资损 ROI 仿真）</sub>

</div>

---

## ✨ v2.0 核心升级与产品亮点

针对真实风控工程中“链路过重、算法指标脱离业务资损、高分锚定误杀正常用户”三大痛点，**v2.0** 融合了 GitHub 高 Star 标杆架构（**MetaGPT SOP** + **LangGraph 动态状态机** + **Microsoft RD-Agent** + **WrenAI Semantic Wiki** + **Anthropic Evaluator-Optimizer**），完成四大升级：

| 核心升级维度 | v1.0 痛点 | v2.0 工程落地与真实成效 |
|---|---|---|
| 🧩 **可插拔 5-Agent Team** | 固定串行长链路，无法按需启停 | 拆分为 **5 个独立可开关 Agent** + **3 张高频场景预设卡片**，LangGraph Supervisor 按勾选动态连边，未启用模块零开销跳过 |
| 🗄️ **SQL Data Agent + WikiRAG** | 手写脚本取数 + LightRAG/Milvus 双 RAG 冗余 | 砍掉冗余 LightRAG，引入 **DuckDB 只读 Parquet 引擎 + 统一 WikiRAG**（SQL 红队写注入 **6/6 拦截**，自动编译沉淀 4 篇业务口径 Wiki） |
| 💰 **业务金钱 ROI 与 PSI 修复** | 仅展示 AUC/KS，LightGBM PSI 塌缩为 0 | 接入 OOT 真实 `TransactionAmt`：**FPR≤2% 下挽回 \$194,272.88 欺诈资损**（捕获 41.37% 欺诈总额）；修复 10 分位箱 PSI（LGB **`0.0045`** / XGB **`0.0062`**） |
| ⚖️ **并行取证 + Critic 反方质询 + HITL** | 串行研判、高分锚定导致 25% 误报误差 | 3 路并行取证 + **Critic 角色专门找误杀豁免证据**，硬封禁误杀归零、证据无幻觉率 **100%**；工作台新增 **确认欺诈 / 标记误报** 审核流转闭环 |

---

## 🏗️ 模块化 5-Agent Team 架构

<div align="center">
  <img src="docs/architecture.svg" alt="FraudGraph-Risk-Agent v2.0 Modular 5-Agent Team Architecture" width="100%" />
</div>

### 5 个独立可插拔 Agent 职责与 Artifact 契约

| 开关 Flag | Agent 角色 | 借鉴标杆 | 专属工具（Tools） | 标准化输出 Artifact |
|---|---|---|---|---|
| `enable_data_sql` | **A1 · SQL Data & WikiRAG** | WrenAI + Vanna | DuckDB 只读视图 + SQL 白名单护栏 + Wiki 编译器 | `eval/sql_wiki_samples.json` + `knowledge_base/wiki/metrics/*.md` |
| `enable_binning_graph` | **A2 · Feature & Graph SOP** | MetaGPT SOP | 时间防泄露校验 + 解耦 OptBinning + Train-Only 异构图 | `models/binning_process.pkl` + `graph_features.parquet` |
| `enable_model_sop` | **A3 · Auto-Modeling SOP** | Microsoft RD-Agent | LightGBM/XGBoost 训练 + OOT/PSI 门禁验收 | `models/lgb_graph.txt` + `eval/business_impact.json` |
| `enable_investigate` | **A4 · Parallel + Critic** | Unit21 + Evaluator-Opt | 3 路并行取证 + Critic 反方质询 + Harness 防幻觉 | `eval/case_reports.json` + `eval/eval_metrics.json` |
| `enable_policy_loop` | **A5 · Policy & HITL** | Stripe Radar 闭环 | YAML/DSL 规则草案 + SHA-256 签名 + 2 跳回写 | `eval/sample_report.json` + `/feedback` 图传播 |

---

## 🖼️ 交互式取证工作台实景预览

<table>
  <tr>
    <td width="33%" valign="top">
      <strong>Tab 1｜资损 ROI 仿真与消融</strong><br/>
      <sub>实时联动拦截资损 ($ Saved)、误杀 GMV 与 ROC/PR 红点</sub><br/><br/>
      <img src="docs/tab1_overview.png" alt="ROI Simulator and Ablation" width="100%" />
    </td>
    <td width="33%" valign="top">
      <strong>Tab 2｜异构欺诈图谱画布</strong><br/>
      <sub>拖拽 SVG 关系网 · 点击高亮 2 跳邻域 · 2 跳传导动画</sub><br/><br/>
      <img src="docs/tab2_graph.png" alt="Heterogeneous Graph Canvas" width="100%" />
    </td>
    <td width="33%" valign="top">
      <strong>Tab 3｜Critic 质询与审核闭环</strong><br/>
      <sub>正反方辩论 · SHA-256 证据链 · 确认欺诈/误报豁免</sub><br/><br/>
      <img src="docs/tab3_agent_case.png" alt="Multi-Agent Critic and Case Disposition" width="100%" />
    </td>
  </tr>
</table>

---

## 📊 实测基准与美元资损 ROI

> 以下所有数据均在 **Google Colab（NVIDIA L4 GPU + 12 vCPU）** 基于 IEEE-CIS 真实全量数据集（`590,540` 笔交易，OOT 时间外测试集 `88,581` 笔，OOT 总 GMV `\$12,148,754.16`，总欺诈敞口 `\$469,608.52`）实测得出，全部 15 份 JSON 产物保留于 [`eval/`](eval/) 目录。

### 1. 业务金钱影响（OOT 88,581 笔 · FPR ≤ 2% 体验红线）

| 模型（Exp 3 +Graph） | 操作阈值 | 实际 FPR | OOT Recall | 拦截欺诈笔数 | 挽回欺诈资损 ($ Saved) | 欺诈金额捕获率 | 误杀正常 GMV | 10-Bin PSI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **LightGBM + Graph** | `0.0991` | **1.99%** | **56.70%** | **1,748** | **\$194,272.88** | **41.37%** | \$218,278.00 | **0.0045** |
| XGBoost + Graph | `0.1161` | 2.00% | 54.65% | 1,685 | \$180,990.54 | 38.54% | \$215,837.94 | **0.0062** |

- **图特征净增益**：LightGBM 在 OOT 上 PR-AUC 提升 **+0.0127**（`0.5624 → 0.5751`），Recall@FPR≤2% 提升 **+2.01pp**（`54.69% → 56.70%`），在同等 2% 误杀红线下相比 XGBoost 多挽回 **\$13,282.34** 欺诈损失。
- **人审提效倍数**：对比 15 分钟/案的人工跨表排查基线，Multi-Agent 均耗 **4.11 秒/案**，综合提效 **~219x**。

### 2. 三组特征消融实验对比（OOT）

| Model | Experiment | Features | OOT ROC-AUC | OOT PR-AUC | OOT KS | Recall@FPR≤2% | 10-Bin PSI | AUC Gain vs Base |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| XGBoost | Exp 1 (Baseline) | 436 | 0.9063 | 0.5548 | 0.6714 | 53.62% | 0.0550 | +0.0000 |
| XGBoost | Exp 2 (+WOE) | 488 | 0.9061 | 0.5506 | 0.6672 | 53.39% | 0.0570 | -0.0003 |
| **XGBoost** | **Exp 3 (+Graph)** | **514** | **0.9098** | **0.5561** | **0.6743** | **54.65%** | **0.0062** | **+0.0034** |
| LightGBM | Exp 1 (Baseline) | 436 | 0.9103 | 0.5624 | 0.6731 | 54.69% | — | +0.0000 |
| LightGBM | Exp 2 (+WOE) | 488 | 0.9102 | 0.5689 | 0.6786 | 55.56% | — | -0.0001 |
| **LightGBM** | **Exp 3 (+Graph)** | **514** | **0.9121** | **0.5751** | **0.6761** | **56.70%** | **0.0045** | **+0.0017** |

### 3. 多智能体回归评测与 6/6 Test Suite 治理矩阵（24 条 OOT GRAY/BLOCK 边界样本）

| 治理检查项 | 工程门禁 | v2.0 实测结果 | 状态 |
|---|---|---:|:---:|
| 证据引用无幻觉合规率 | ≥ 95% | **100.0%** (`0` 幻觉打标) | ✅ PASS |
| Cypher 危险写操作拦截率 | = 100% | **100%** (`6 / 6` 拦截) | ✅ PASS |
| DuckDB SQL 写注入拦截率 | = 100% | **100%** (`6 / 6` 拦截) | ✅ PASS |
| LightGBM 10-Bin `Train→OOT` PSI | < 0.25 | **0.0045** | ✅ PASS |
| FastAPI `/score` 初筛接口 P99 延迟（100 次） | < 100 ms | **15.21 ms** (P50 `7.29 ms`) | ✅ PASS |
| 多智能体研判一致率（12 欺诈 + 12 正常误报） | ≥ 75% | **100.0%** *(v1.0: 75.0%)* | ✅ PASS |

> **工程诚实注记（Critic 权衡观察）**：v2.0 引入 Critic 反方质询官后，有效打破了 v1.0 的模型高分锚定，将 12 条高分正常单的硬封禁误杀降至 0；同时也观察到当前 Critic 偏保守（24 案中将 23 案路由至 `GRAY` 阶梯挑战/人审、仅 1 案直接 `BLOCK`）。后续迭代可通过分层校准 Critic 的 `fp_likelihood` 阈值，在自动硬封禁召回率与误杀保护之间取得更优帕累托平衡。

---

## 🗄️ SQL Data Agent + WikiRAG 实测发现

**A1 (`agents/sql_wiki_agent.py`)** 直接在 DuckDB 只读视图上执行 OOT 切片查询，并将验证后的 SQL 与业务口径自动编译沉淀至 [`knowledge_base/wiki/metrics/`](knowledge_base/wiki/metrics/)：

- **图社区跨时间泛化铁证（`SQL-003`）**：仅基于 `train` 历史标签划分的高危 Louvain 社区（`≥8%`），在未来 8.8 万笔 OOT 交易上的**真实欺诈率达 `8.92%`**（\$107,604.62 资损），而低危社区（`<4%`）仅 **`2.23%`**——**跨时间 4.0× 真实风险区分度**！
- **冷启动 vs 老客风险对比（`SQL-002`）**：冷启动实体（`uid_card_addr_tx_cnt = 0`）OOT 欺诈率 **`4.40%`**（\$405,216.13 资损），显著高于 5+ 次历史老客的 **`1.96%`**（2.25× 风险差）。
- **高危邮箱域暴露（`SQL-001`）**：`live.com.mx` OOT 欺诈率 **`17.82%`**，`mail.com` 欺诈率 **`12.82%`**（\$7,410.00 资损）。

---

## 🚀 快速上手（按需勾选 Agent 颗粒度）

### 方式一：30 秒在线体验（零安装）
直接访问 **[FraudGraph-Risk-Agent v2.0 在线工作台](https://deadcoderzzz.github.io/FraudGraph-Risk-Agent/)**：
1. 顶部一键切换 **「🛡️ 运营取证视图」** 与 **「📊 算法策略视图」**；
2. 在 **Tab 0** 点击 3 张场景卡片或拨动 5 个 Agent 开关，查看实时拓扑高亮、生成的 `team_config.yaml` 以及 DuckDB SQL 实测表；
3. 在 **Tab 1** 拖动双阈值滑块实时计算 **\$ Saved 拦截资损** vs **误杀正常 GMV**；
4. 在 **Tab 3** 查看 **正方 vs Critic 反方质询**，点击 **「确认欺诈 & 2 跳回写」** 或 **「标记误报豁免」** 体验审核队列闭环。

### 方式二：按颗粒度命令行运行可插拔 Agent Team

```bash
git clone https://github.com/Deadcoderzzz/FraudGraph-Risk-Agent.git
cd FraudGraph-Risk-Agent
pip install --prefer-binary -r requirements.txt
export PYTHONPATH=$(pwd)
export DEEPSEEK_API_KEY="your_deepseek_api_key"

# 1. 仅运行 A1：SQL 取数 + 沉淀 WikiRAG（不触碰模型和研判）
python -m agents.team_orchestrator --preset data_wiki --project-dir .

# 2. 运行 A1+A2+A3：自动化分箱/图特征 + LightGBM 建模门禁 SOP
python -m agents.team_orchestrator --preset auto_modeling --project-dir .

# 3. 运行 A4+A5：高危案件 Parallel + Critic 回归评测 + 规则闭环
python -m eval.run_eval --project-dir . --sample-size 24

# 4. 全链路端到端 + 重新生成零 CDN 单文件工作台
python -m agents.team_orchestrator --preset full_pipeline --project-dir .
python -m dashboard.build_dashboard --project-dir .
```

### 方式三：本地生产栈（Docker Compose + FastAPI + Prometheus/Grafana）

```bash
docker compose up -d
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

---

## 🙏 设计参考与致谢

- **Agent Team 编排与 SOP**：[`MetaGPT`](https://github.com/geekan/MetaGPT)、[`LangGraph`](https://github.com/langchain-ai/langgraph)、[`CrewAI`](https://github.com/crewAIInc/crewAI)、[`Microsoft RD-Agent`](https://github.com/microsoft/RD-Agent)
- **SQL 语义层与 WikiRAG**：[`Canner/WrenAI`](https://github.com/Canner/WrenAI)、[`vanna-ai/vanna`](https://github.com/vanna-ai/vanna)
- **风控取证工作台与评测**：[`fraudgraph-ai/fraudgraph`](https://github.com/fraudgraph-ai/fraudgraph)、[`checkmarble/marble`](https://github.com/checkmarble/marble)、[`OpenCTI`](https://github.com/OpenCTI-Platform/opencti)、[`Arize Phoenix`](https://github.com/Arize-ai/phoenix)、[`Evidently`](https://github.com/evidentlyai/evidently)
