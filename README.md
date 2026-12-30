<div align="center">

# 🕸️ FraudGraph-Risk-Agent

### 电商 & 互联网安全风控标准化 4-Agent 实时交互工作台与取证闭环平台

*Interactive 4-Agent RiskOps Studio (DuckDB SQL+WikiRAG · 5-Method Binning TGI/IV/WOE & Excel · Multi-Model SOP & Threshold ROI · 2-3 Hop Graph Forensics, Critic & HITL Writeback) — End-to-End Zero Data Leakage*

<p align="center">
  <a href="https://colab.research.google.com/github/Deadcoderzzz/FraudGraph-Risk-Agent/blob/main/notebooks/launch_risk_studio_colab.ipynb"><img src="https://img.shields.io/badge/🚀_Open_Live_Studio-Google_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Open Live Studio in Colab" /></a>
  <a href="https://deadcoderzzz.github.io/FraudGraph-Risk-Agent/"><img src="https://img.shields.io/badge/🌐_Static_Workbench-GitHub_Pages-38bdf8?style=for-the-badge" alt="GitHub Pages Workbench" /></a>
  <img src="https://img.shields.io/badge/Tests-22%2F22_Pytest_Passing-10b981?style=for-the-badge" alt="22/22 Pytest Passing" />
  <img src="https://img.shields.io/badge/OOT_Saved-%24194%2C273_%40_FPR%E2%89%A42%25-10b981?style=for-the-badge" alt="$194K Saved" />
  <img src="https://img.shields.io/badge/Harness-100%25_Zero_Hallucination-ef4444?style=for-the-badge" alt="Zero Hallucination" />
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11+" />
</p>

<p align="center">
  <a href="#-50-秒全流程实操演示">🎬 实操演示视频</a> •
  <a href="#-4-agent-实时交互工作台risk-agent-studio">🧩 4-Agent 工作台</a> •
  <a href="#-一键启动方式colab-零本地部署">🚀 一键启动</a> •
  <a href="#-系统架构与防泄露工程约束">🏗️ 架构设计</a> •
  <a href="#-实测基准与美元资损-roi">📊 59万行 OOT 基准</a> •
  <a href="#-sql-data-agent--wikirag-实测发现">🗄️ SQL+WikiRAG</a>
</p>

<br />

## 🎬 50 秒全流程实操演示

<a href="docs/demo_walkthrough.mp4">
  <img src="docs/demo_walkthrough.webp" alt="FraudGraph Risk Agent Studio — Live 4-Agent Walkthrough (50s)" width="100%" />
</a>

<sub>👆 <b>全程真实录屏（Google Colab 实时运行）</b>：载入 20,000 行 IEEE-CIS 入库 DuckDB → Agent 1 自然语言 SQL 取数、画图并沉淀 WikiRAG → Agent 2 5法分箱 (TGI/IV/WOE)、Louvain 团伙挖掘、导出 3-Sheet Excel 与 AI 风险解读 → Agent 3 多模型训练 SOP (LR/XGB/LGB) 与实时阈值滑块联动 ROC/PR 和拦截资损 → Agent 4 同心圆 2-3 跳异构图谱溯源、Critic 反方质询、YAML/DSL 规则生成与 HITL 2 跳回写。</sub>

**[📥 观看 / 下载 720p 高清完整实操视频 `demo_walkthrough.mp4` (1.35 MB)](docs/demo_walkthrough.mp4)** · **[🚀 在 Google Colab 一键启动实时交互 Studio](https://colab.research.google.com/github/Deadcoderzzz/FraudGraph-Risk-Agent/blob/main/notebooks/launch_risk_studio_colab.ipynb)**

</div>

---

## 🧩 4-Agent 实时交互工作台（Risk Agent Studio）

为了覆盖电商风控 / 互联网安全反作弊从**“取数探索 → 特征与人群挖掘 → 建模与阈值上线 → 黑产团伙溯源与策略闭环”**的完整标准化工作流，项目构建了统一交互式 Gradio 工作台 [`app/risk_studio.py`](app/risk_studio.py)，同时支持**内置 IEEE-CIS 真实数据**与**上传任意自定义 CSV / Parquet**：

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>① SQL Data & WikiRAG Agent</strong><br/>
      <sub>自然语言 / 手工 SQL 查 DuckDB · 只读白名单防注入 + 沙箱隔离 · SQL 优化建议 · 自动 Plotly 可视化 · 一键沉淀口径至 <code>knowledge_base/wiki/</code></sub><br/><br/>
      <img src="docs/studio_tab1_sql.png" alt="Tab 1: SQL Data and WikiRAG Agent" width="100%" />
    </td>
    <td width="50%" valign="top">
      <strong>② Feature Mining, 5-Method Binning & Graph Agent</strong><br/>
      <sub><b>5 种分箱自由切换</b>（OptBinning / 等频 / 等距 / 卡方 ChiMerge / 决策树）· 训练集前 70% 防泄露计算 <b>TGI / IV / WOE</b> · Louvain 社区挖掘 · 导出 <b>3-Sheet Excel (.xlsx)</b> · DeepSeek AI 风险解读</sub><br/><br/>
      <img src="docs/studio_tab2_binning.png" alt="Tab 2: 5-Method Binning TGI IV WOE and Graph Mining" width="100%" />
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>③ Standardized Multi-Model Training SOP Agent</strong><br/>
      <sub>严格时间升序 70/15/15 切分 OOT · 训练集内清洗/编码/图特征开关 · 自主勾选 <b>LR / RF / XGBoost / LightGBM</b> · 自动推荐 Baseline · 拖动阈值 <code>T2</code> 实时重算精确率/召回率/FPR/拦截资损与 ROC/PR 红点 · 秒开 59 万行基准</sub><br/><br/>
      <img src="docs/studio_tab3_modeling.png" alt="Tab 3: Multi-Model SOP and Live Threshold ROI" width="100%" />
    </td>
    <td width="50%" valign="top">
      <strong>④ Heterogeneous Graph Forensics, Critic & HITL Agent</strong><br/>
      <sub>动态承接 Tab 3 选定模型与阈值 <code>T2</code> 的高危队列 · 同心圆 2–3 跳异构知识图谱 · <b>正方指控 vs Critic 反方质询</b> · Harness 100% 防幻觉与 <code>Root SHA-256</code> · 输出 YAML/DSL 规则 · <b>HITL 确认欺诈 2 跳回写 / 误报写 Wiki</b></sub><br/><br/>
      <img src="docs/studio_tab4_forensics.png" alt="Tab 4: Heterogeneous Graph Forensics, Critic and HITL" width="100%" />
    </td>
  </tr>
</table>

### 4 大标准化风控 Agent 能力与风控核心考点对照

| Agent | 核心模块 | 用户可调颗粒度 | 标准化产出 Artifact | 覆盖风控工程核心考点 |
|---|---|---|---|---|
| **Agent 1 · SQL & WikiRAG** | [`agents/sql_wiki_agent.py`](agents/sql_wiki_agent.py) | 自然语言提问 / 手工修改 SQL / 开启优化建议 / 一键沉淀口径 | DuckDB 结果表、Plotly 图表、`wiki/metrics/*.md` | DuckDB 沙箱 (`enable_external_access=false`)、SQL 写注入 + 文件读取红队拦截、WrenAI 语义层沉淀 |
| **Agent 2 · 特征挖掘与分箱** | [`agents/mining_binning_agent.py`](agents/mining_binning_agent.py) | 多选特征、**5 法分箱**（OptBinning/等频/等距/卡方/决策树）、最大箱数、实体列 | TGI/IV/WOE 明细表、双轴图、Louvain 社区表、**3-Sheet `.xlsx`**、AI 解读 | 单调分箱与 ChiMerge 原理、Laplace 平滑 WOE/IV、高风险 TGI(>150) 定位、Train-Only 防泄露构图 |
| **Agent 3 · 建模 SOP** | [`agents/modeling_sop_agent.py`](agents/modeling_sop_agent.py) | 缺失率清洗阈值、`+Graph`/`+WOE` 开关、多选模型 (LR/RF/XGB/LGB)、实时阈值滑块 `T2` | 多模型 OOT 排行榜、ROC/PR 联动图、资损 ROI、AI Baseline 选型建议 | 严格 OOT 时序切分断言、Leave-One-Out 经验贝叶斯图特征防过拟合、FPR≤2% 体验红线与资损权衡、10-Bin PSI |
| **Agent 4 · 图谱取证与 Critic** | [`agents/workflow.py`](agents/workflow.py) + [`agents/harness.py`](agents/harness.py) | 动态承接 `T2` 队列、点选任意高危 `TransactionID`、人工 HITL 处置 | 同心圆 2–3 跳 Plotly 图谱、Critic 辩论、SHA-256 证据链、YAML/DSL 规则、2 跳回写 | LangGraph 3 路并行取证 + Evaluator-Optimizer Critic 抑制误杀、自定义前缀防幻觉正则、只读 Cypher 白名单 |

---

## 🚀 一键启动方式（Colab 零本地部署）

### 方式一：Google Colab 一键启动交互式 4-Agent Studio（推荐）
无需本地配环境、无需本地 Docker，点击下方按钮打开 [`notebooks/launch_risk_studio_colab.ipynb`](notebooks/launch_risk_studio_colab.ipynb) 并依次运行 3 个单元格，即可获得 `https://*.gradio.live` 公网交互工作台：

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Deadcoderzzz/FraudGraph-Risk-Agent/blob/main/notebooks/launch_risk_studio_colab.ipynb)

1. **Cell 1**：挂载 Google Drive 并同步最新代码；
2. **Cell 2**：`pip install --prefer-binary` 安装 Studio 依赖（无任何废弃包）；
3. **Cell 3**：自动读取 Colab Secret `deepseek`（也可在网页顶部折叠栏临时填写；不填 Key 时 4 个 Agent 的 DuckDB/分箱/建模/图谱/Harness 依然可完整运行），启动 `launch_risk_studio(share=True)`。

### 方式二：30 秒浏览零安装静态取证看板（GitHub Pages）
直接访问 **[FraudGraph-Risk-Agent 在线取证工作台](https://deadcoderzzz.github.io/FraudGraph-Risk-Agent/)**（纯单文件零 CDN，内置 590,540 笔交易全量离线评测结果、`⌘K` 全局搜索、What-If 反事实滑块与 Agent Trace 瀑布流）。

### 方式三：命令行运行 Studio / 单元测试 / 批量流水线

```bash
git clone https://github.com/Deadcoderzzz/FraudGraph-Risk-Agent.git
cd FraudGraph-Risk-Agent
pip install --prefer-binary -r requirements.txt
export PYTHONPATH=$(pwd)
export DEEPSEEK_API_KEY="your_deepseek_api_key"   # 可选；留空自动运行确定性模式

# 1. 运行全量 22 项自动化回归与安全护栏单测
pytest tests/test_studio_agents.py -v

# 2. 启动 4-Agent 实时交互工作台（本地/云服务器）
python -m app.risk_studio --project-dir . --port 7860

# 3. 命令行按颗粒度执行批量 Agent Team 流水线
python -m agents.team_orchestrator --preset data_wiki --project-dir .
python -m agents.team_orchestrator --preset auto_modeling --project-dir .
python -m eval.run_eval --project-dir . --sample-size 24
```

### 方式四：生产微服务栈（Docker Compose + FastAPI + Prometheus/Grafana）

```bash
docker compose up -d
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

---

## 🏗️ 系统架构与防泄露工程约束

<div align="center">
  <img src="docs/architecture.svg" alt="FraudGraph-Risk-Agent Modular Multi-Agent RiskOps Architecture" width="100%" />
</div>

- **防未来泄露铁律**：严格按 `TransactionDT` 升序切分 `70% Train / 15% Val / 15% OOT`（带 `train_max <= val_min <= oot_min` 断言；上传无时间列的自定义 CSV 时自动降级为行序切分并弹出显式风险警告）；分箱、缺失值过滤、类别编码、中位数填充与异构图构建均严格 `fit on train`，训练集图社区欺诈率采用 **Leave-One-Out + 经验贝叶斯平滑**避免样本内过拟合。
- **四道生产安全护栏（[`agents/harness.py`](agents/harness.py)）**：
  1. **只读 SQL 白名单 + DuckDB 沙箱**：拦截 DDL/DML 写注入及 `read_text`/`read_csv_auto`/`duckdb_secrets`/`getenv`/`glob` 等外部文件与环境变量读取函数，交互模式强制 `SET enable_external_access = false`；
  2. **只读 Cypher 白名单**：拦截 `CREATE / MERGE / DELETE / DETACH / SET / DROP` 等写图操作；
  3. **动态实体前缀防幻觉核验**：核验报告中引用的每个 `TX_*` 与默认/自定义实体 ID（保留下划线如 `P_EMAILDOMAIN_*`、`MERCHANT_ID_*`）均真实存在于图谱上下文中；
  4. **步数（≤6 步）与超时（≤30s）预算控制** + **每浏览器独立会话隔离**（不污染全局环境变量）。

---

## 📊 实测基准与美元资损 ROI

> 以下所有全量基准数据均在 **Google Colab（NVIDIA L4 GPU + 12 vCPU）** 基于 IEEE-CIS 真实全量数据集（`590,540` 笔交易，OOT 时间外测试集 `88,581` 笔，OOT 总 GMV `\$12,148,754.16`，总欺诈敞口 `\$469,608.52`）实测产出，全部 JSON 保留于 [`eval/`](eval/) 目录。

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

### 3. 自动化测试与 6/6 Test Suite 治理门禁

| 治理检查项 | 工程门禁 | 实测结果 | 状态 |
|---|---|---:|:---:|
| Studio 4-Agent + Harness 自动化测试 (`pytest tests/test_studio_agents.py`) | 100% Pass | **22 / 22 PASS** (0 skipped, Colab Linux) | ✅ PASS |
| 证据引用无幻觉合规率（24 条 OOT 边界样本） | ≥ 95% | **100.0%** (`0` 幻觉打标) | ✅ PASS |
| Cypher / DuckDB SQL 写注入与文件读取拦截率 | = 100% | **100%**（红队 + 文件渗漏测试全拦截） | ✅ PASS |
| LightGBM 10-Bin `Train→OOT` PSI | < 0.25 | **0.0045** | ✅ PASS |
| FastAPI `/score` 初筛接口 P99 延迟（100 次） | < 100 ms | **15.21 ms** (P50 `7.29 ms`) | ✅ PASS |
| 多智能体研判一致率（12 欺诈 + 12 正常误报） | ≥ 75% | **100.0%** *(Critic 将硬封禁误杀归零)* | ✅ PASS |

---

## 🗄️ SQL Data Agent + WikiRAG 实测发现

**Agent 1 (`agents/sql_wiki_agent.py`)** 直接在 DuckDB 只读视图上执行 OOT 切片查询，并将验证后的 SQL 与业务口径自动编译沉淀至 [`knowledge_base/wiki/metrics/`](knowledge_base/wiki/metrics/)：

- **图社区跨时间泛化铁证（`SQL-003`）**：仅基于 `train` 历史标签划分的高危 Louvain 社区（`≥8%`），在未来 8.8 万笔 OOT 交易上的**真实欺诈率达 `8.92%`**（\$107,604.62 资损），而低危社区（`<4%`）仅 **`2.23%`**——**跨时间 4.0× 真实风险区分度**。
- **冷启动 vs 老客风险对比（`SQL-002`）**：冷启动实体（`uid_card_addr_tx_cnt = 0`）OOT 欺诈率 **`4.40%`**（\$405,216.13 资损），显著高于 5+ 次历史老客的 **`1.96%`**（2.25× 风险差）。
- **高危邮箱域暴露（`SQL-001`）**：`live.com.mx` OOT 欺诈率 **`17.82%`**，`mail.com` 欺诈率 **`12.82%`**（\$7,410.00 资损）。

---

## 🙏 设计参考与致谢

- **Agent Team 编排与 SOP**：[`MetaGPT`](https://github.com/geekan/MetaGPT)、[`LangGraph`](https://github.com/langchain-ai/langgraph)、[`CrewAI`](https://github.com/crewAIInc/crewAI)、[`Microsoft RD-Agent`](https://github.com/microsoft/RD-Agent)
- **SQL 语义层与 WikiRAG**：[`Canner/WrenAI`](https://github.com/Canner/WrenAI)、[`vanna-ai/vanna`](https://github.com/vanna-ai/vanna)
- **风控取证工作台与评测**：[`fraudgraph-ai/fraudgraph`](https://github.com/fraudgraph-ai/fraudgraph)、[`checkmarble/marble`](https://github.com/checkmarble/marble)、[`OpenCTI`](https://github.com/OpenCTI-Platform/opencti)、[`Arize Phoenix`](https://github.com/Arize-ai/phoenix)、[`Evidently`](https://github.com/evidentlyai/evidently)
