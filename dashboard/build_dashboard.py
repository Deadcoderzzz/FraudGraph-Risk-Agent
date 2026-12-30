"""
FraudGraph-Risk-Agent v2.0 - Zero-CDN Single-File B2B SaaS Forensics Workbench Builder

Upgrades in v2.0:
- Role View Switcher: Ops & Forensics View | Model & ROI View | All Views
- Tab 0: Modular 5-Agent Team Granularity Console (3 Preset Cards + 5 Toggles + Live Topology + SQL WikiRAG Showcase)
- Tab 1: Business Dollar ROI Threshold Simulator ($ Saved vs $ Blocked GMV + ROC/PR curves + Fixed 10-Bin PSI)
- Tab 2: Draggable Heterogeneous Fraud Graph Forensics Canvas + 2-Hop Writeback Animation
- Tab 3: Case Disposition Closed-Loop (Confirm Fraud / Mark False Positive) + Prosecutor vs Critic Panel + Dual SQL/Cypher Harness Sandbox
- Tab 4: Regression Test Suite (incl. SQL + Cypher 100% guards), Top-15 JS Feature Drift & Monitoring
- Tab 5: Hot-Reload JSON panel

Outputs both `dashboard/fraudgraph_dashboard.html` and `docs/index.html`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from modeling.optbinning_scorecard import resolve_project_dir


REQUIRED_JSONS = [
    "data_summary.json",
    "ablation_results.json",
    "score_distribution.json",
    "roc_pr_curves.json",
    "feature_drift.json",
    "whatif_bins.json",
    "sample_subgraph.json",
    "sample_report.json",
    "case_reports.json",
    "eval_metrics.json",
    "eval_cases.json",
    "monitoring_metrics.json",
]

OPTIONAL_V2_JSONS = [
    "business_impact.json",
    "sql_wiki_samples.json",
    "team_manifest.json",
]


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>FraudGraph-Risk-Agent v2.0 | 可插拔反欺诈 Agent Team 与取证工作台</title>
<style>
:root {
  --bg: #090d16;
  --surface: #111827;
  --surface2: #172133;
  --border: #24324a;
  --text: #edf2f7;
  --muted: #8b9bb4;
  --accent: #38bdf8;
  --accent2: #818cf8;
  --green: #10b981;
  --amber: #f59e0b;
  --orange: #f97316;
  --red: #ef4444;
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif; font-size: 13px; line-height: 1.5; -webkit-font-smoothing: antialiased; }
.topbar { position: sticky; top: 0; z-index: 40; display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 10px 20px; background: rgba(9,13,22,0.92); border-bottom: 1px solid var(--border); backdrop-filter: blur(10px); flex-wrap: wrap; }
.brand { display: flex; align-items: center; gap: 10px; font-weight: 800; font-size: 15px; letter-spacing: -0.2px; }
.badge { display: inline-flex; align-items: center; gap: 5px; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; border: 1px solid var(--border); background: var(--surface2); }
.badge.ok { color: #34d399; border-color: rgba(52,211,153,0.4); background: rgba(16,185,129,0.12); }
.badge.warn { color: #fbbf24; border-color: rgba(251,191,36,0.4); background: rgba(245,158,11,0.12); }
.badge.fail { color: #f87171; border-color: rgba(248,113,113,0.4); background: rgba(239,68,68,0.12); }
.badge.info { color: #7dd3fc; border-color: rgba(56,189,248,0.4); background: rgba(56,189,248,0.12); }
.risk-pill { padding: 2px 7px; border-radius: 4px; font-size: 10px; font-weight: 700; letter-spacing: 0.4px; }
.r-MINIMAL { background: rgba(16,185,129,0.18); color: #34d399; }
.r-LOW { background: rgba(34,197,94,0.18); color: #4ade80; }
.r-MEDIUM { background: rgba(245,158,11,0.2); color: #fbbf24; }
.r-HIGH { background: rgba(249,115,22,0.22); color: #fb923c; }
.r-CRITICAL { background: rgba(239,68,68,0.24); color: #f87171; }
.nav-tabs { display: flex; gap: 6px; padding: 8px 20px; border-bottom: 1px solid var(--border); background: var(--surface); overflow-x: auto; align-items: center; }
.tab-btn { background: transparent; color: var(--muted); border: 1px solid transparent; padding: 7px 13px; border-radius: 7px; cursor: pointer; font-weight: 600; font-size: 12.5px; white-space: nowrap; transition: 0.15s; }
.tab-btn:hover { color: var(--text); background: var(--surface2); }
.tab-btn.active { color: var(--accent); background: rgba(56,189,248,0.12); border-color: rgba(56,189,248,0.35); }
.tab-btn.hidden-by-role { display: none; }
.cmd-btn { background: var(--surface2); color: var(--text); border: 1px solid var(--border); border-radius: 7px; padding: 5px 10px; cursor: pointer; font-size: 12px; display: inline-flex; align-items: center; gap: 6px; }
.cmd-btn:hover { border-color: var(--accent); }
.kbd { font-family: var(--mono); font-size: 10px; padding: 1px 5px; border-radius: 4px; background: var(--bg); border: 1px solid var(--border); color: var(--muted); }
.container { max-width: 1480px; margin: 0 auto; padding: 18px 20px 44px; }
.tab-panel { display: none; }
.tab-panel.active { display: block; }
.grid { display: grid; gap: 14px; }
.g-4 { grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); }
.g-3 { grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); }
.g-2 { grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); }
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 11px; padding: 15px 17px; }
.card h3 { margin: 0 0 11px; font-size: 13.5px; font-weight: 700; color: #f8fafc; display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
.kpi-val { font-size: 23px; font-weight: 800; font-family: var(--mono); margin: 4px 0 2px; font-variant-numeric: tabular-nums; }
.kpi-sub { font-size: 11.5px; color: var(--muted); }
table { width: 100%; border-collapse: collapse; font-size: 12px; }
th, td { padding: 7px 8px; border-bottom: 1px solid var(--border); text-align: left; }
th { color: var(--muted); font-weight: 600; background: rgba(23,33,51,0.65); }
tr:hover td { background: rgba(56,189,248,0.05); }
.num { text-align: right; font-family: var(--mono); font-variant-numeric: tabular-nums; }
.btn { background: rgba(56,189,248,0.16); color: var(--accent); border: 1px solid rgba(56,189,248,0.4); padding: 6px 11px; border-radius: 7px; cursor: pointer; font-weight: 600; font-size: 12px; transition: 0.15s; }
.btn:hover { background: rgba(56,189,248,0.28); }
.btn.danger { background: rgba(239,68,68,0.16); color: #f87171; border-color: rgba(239,68,68,0.45); }
.btn.danger:hover { background: rgba(239,68,68,0.28); }
.btn.success { background: rgba(16,185,129,0.16); color: #34d399; border-color: rgba(16,185,129,0.45); }
.btn.success:hover { background: rgba(16,185,129,0.28); }
.btn.sm { padding: 4px 9px; font-size: 11.5px; }
.pill-toggle { display: inline-flex; background: var(--bg); border: 1px solid var(--border); border-radius: 8px; padding: 2px; gap: 2px; }
.pill-toggle button { border: 0; background: transparent; color: var(--muted); padding: 4px 10px; border-radius: 6px; cursor: pointer; font-size: 11.5px; font-weight: 600; }
.pill-toggle button.active { background: var(--accent); color: #07111f; }
.slider-row { margin: 10px 0; }
.slider-row label { display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 4px; }
input[type="range"] { width: 100%; accent-color: var(--accent); }
.mono { font-family: var(--mono); }
pre { background: var(--bg); border: 1px solid var(--border); border-radius: 7px; padding: 10px; overflow: auto; font-family: var(--mono); font-size: 11.5px; margin: 6px 0; max-height: 220px; }
.split-case { display: grid; grid-template-columns: 275px 1fr; gap: 14px; }
@media (max-width: 980px) { .split-case { grid-template-columns: 1fr; } }
.case-item { padding: 9px 11px; border: 1px solid var(--border); border-radius: 8px; margin-bottom: 8px; cursor: pointer; background: var(--surface2); transition: 0.15s; }
.case-item.active { border-color: var(--accent); background: rgba(56,189,248,0.1); }
.ev-card { background: var(--surface2); border: 1px solid var(--border); border-radius: 8px; padding: 10px 11px; margin-bottom: 8px; }
.preset-card { background: var(--surface2); border: 1px solid var(--border); border-radius: 10px; padding: 13px; cursor: pointer; transition: 0.15s; }
.preset-card:hover { border-color: var(--accent); }
.preset-card.active { border-color: var(--accent); background: rgba(56,189,248,0.1); box-shadow: 0 0 0 1px rgba(56,189,248,0.3); }
.toggle-row { display: flex; align-items: center; justify-content: space-between; padding: 8px 10px; background: var(--surface2); border: 1px solid var(--border); border-radius: 8px; margin-bottom: 7px; }
.switch { position: relative; display: inline-block; width: 38px; height: 20px; }
.switch input { opacity: 0; width: 0; height: 0; }
.slider-sw { position: absolute; cursor: pointer; inset: 0; background: #334155; border-radius: 20px; transition: .2s; }
.slider-sw:before { position: absolute; content: ""; height: 14px; width: 14px; left: 3px; bottom: 3px; background: white; border-radius: 50%; transition: .2s; }
input:checked + .slider-sw { background: var(--accent); }
input:checked + .slider-sw:before { transform: translateX(18px); }
.bar-bg { height: 6px; background: var(--bg); border-radius: 999px; overflow: hidden; margin: 4px 0; }
.bar-fill { height: 100%; background: var(--accent); }
.span-row { display: grid; grid-template-columns: 175px 1fr 74px 66px; gap: 8px; align-items: center; padding: 6px 8px; border-radius: 6px; cursor: pointer; border: 1px solid transparent; }
.span-row:hover { background: var(--surface2); border-color: var(--border); }
.gantt-track { position: relative; height: 14px; background: var(--bg); border-radius: 4px; overflow: hidden; }
.gantt-bar { position: absolute; top: 2px; height: 10px; border-radius: 3px; background: linear-gradient(90deg, #38bdf8, #818cf8); min-width: 4px; }
.modal-backdrop { position: fixed; inset: 0; background: rgba(0,0,0,0.7); display: none; align-items: flex-start; justify-content: center; padding-top: 90px; z-index: 100; }
.modal-backdrop.open { display: flex; }
.modal { width: min(640px, 92vw); background: var(--surface); border: 1px solid var(--border); border-radius: 12px; overflow: hidden; box-shadow: 0 20px 50px rgba(0,0,0,0.65); }
.modal input { width: 100%; padding: 13px 16px; background: var(--surface2); color: var(--text); border: 0; border-bottom: 1px solid var(--border); font-size: 14px; outline: none; }
.cmd-list { max-height: 320px; overflow: auto; }
.cmd-item { padding: 9px 16px; display: flex; justify-content: space-between; cursor: pointer; border-bottom: 1px solid rgba(36,50,74,0.5); }
.cmd-item:hover, .cmd-item.sel { background: rgba(56,189,248,0.14); }
.dropzone { border: 2px dashed var(--border); border-radius: 10px; padding: 26px; text-align: center; color: var(--muted); cursor: pointer; }
.dropzone:hover { border-color: var(--accent); color: var(--text); }
svg text { user-select: none; }
</style>
</head>
<body>
<div class="topbar">
  <div class="brand">
    <span>FraudGraph-Risk-Agent <span style="color:var(--accent);">v2.0</span></span>
    <span class="badge ok">● 实测数据已接入</span>
    <span class="badge" id="metaSize">加载中...</span>
    <span class="badge" id="metaTime"></span>
  </div>
  <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
    <div class="pill-toggle" id="roleSwitcher" title="按岗位视角切换工作台聚焦模块">
      <button class="active" onclick="setRoleView('all')">🧩 全部视图</button>
      <button onclick="setRoleView('ops')">🛡️ 运营取证视图</button>
      <button onclick="setRoleView('algo')">📊 算法策略视图</button>
    </div>
    <button class="cmd-btn" onclick="openCmdPalette()">搜索 / 命令 <span class="kbd">⌘K</span></button>
  </div>
</div>

<div class="nav-tabs" id="navTabs">
  <button class="tab-btn active" data-tab="tab0" data-roles="all,ops,algo">🧩 Agent Team 控制台 &amp; SQL WikiRAG</button>
  <button class="tab-btn" data-tab="tab1" data-roles="all,algo">📊 资损 ROI 仿真与消融实验</button>
  <button class="tab-btn" data-tab="tab2" data-roles="all,ops">🕸️ 异构欺诈图谱取证画布</button>
  <button class="tab-btn" data-tab="tab3" data-roles="all,ops">🤖 案件研判、Critic 质询与处置闭环</button>
  <button class="tab-btn" data-tab="tab4" data-roles="all,algo">🧪 回归 Test Suite、漂移与监控</button>
  <button class="tab-btn" data-tab="tab5" data-roles="all,algo">📥 热更新 JSON</button>
</div>

<div class="container">
  <!-- TAB 0: Modular Agent Team Console & SQL WikiRAG -->
  <section id="tab0" class="tab-panel active">
    <div class="card">
      <h3>
        <span>🚀 3 大高频风控场景预设（点击一键切换 Agent 编排组合）</span>
        <span class="badge info">LangGraph 动态路由 · MetaGPT SOP · RD-Agent · WrenAI Semantic Wiki</span>
      </h3>
      <div class="grid g-3" id="presetCardsWrap"></div>
    </div>

    <div class="grid g-2" style="margin-top:14px;">
      <div class="card">
        <h3>🎛️ 高级颗粒度开关（用户自主勾选启用 Agent）</h3>
        <div id="agentToggleList"></div>
        <div style="margin-top:8px;">
          <div class="kpi-sub">实时生成的 <code>team_config.yaml</code>（可直接传入 <code>agents/team_orchestrator.py</code>）</div>
          <pre id="teamYamlPreview"></pre>
        </div>
      </div>
      <div class="card">
        <h3>🗺️ 实时编排拓扑与 Artifact 总线状态</h3>
        <div id="teamTopologySvg"></div>
        <div id="teamRunOutputs" style="margin-top:8px;"></div>
      </div>
    </div>

    <div class="card" style="margin-top:14px;">
      <h3>
        <span>🗄️ A1 · SQL Data Agent (DuckDB Parquet) &amp; WikiRAG 沉淀实测样本</span>
        <span class="badge ok" id="sqlGuardBadge">SQL 只读护栏校验中...</span>
      </h3>
      <div style="display:flex;gap:8px;margin-bottom:10px;flex-wrap:wrap;" id="sqlTaskButtons"></div>
      <div class="grid g-2" id="sqlSampleDetail"></div>
    </div>
  </section>

  <!-- TAB 1: Overview, Ablation & Business Dollar ROI -->
  <section id="tab1" class="tab-panel">
    <div class="grid g-4" id="overviewKpis"></div>
    <div class="grid g-2" style="margin-top:14px;">
      <div class="card">
        <h3>
          <span>消融实验核心指标对比（OOT 88,581 笔）</span>
          <div class="pill-toggle" id="modelToggle">
            <button class="active" onclick="setActiveModel('lgb_graph')">LightGBM</button>
            <button onclick="setActiveModel('xgb_graph')">XGBoost</button>
          </div>
        </h3>
        <div id="ablationBarChart"></div>
      </div>
      <div class="card">
        <h3>完整消融对比表（含修复后 10 分位箱 PSI）</h3>
        <div style="overflow:auto;" id="ablationTableWrap"></div>
      </div>
    </div>

    <div class="grid g-2" style="margin-top:14px;">
      <div class="card">
        <h3>💰 PASS / GRAY / BLOCK 资损 ROI 双阈值模拟器（OOT 真实交易金额）</h3>
        <div class="slider-row">
          <label><span>PASS / GRAY 阈值 (T1)</span><strong class="mono" id="t1Val">0.35</strong></label>
          <input type="range" id="t1Slider" min="0.02" max="0.90" step="0.02" value="0.35" oninput="updateThresholdSim()" />
        </div>
        <div class="slider-row">
          <label><span>GRAY / BLOCK 阈值 (T2)</span><strong class="mono" id="t2Val">0.75</strong></label>
          <input type="range" id="t2Slider" min="0.04" max="0.98" step="0.02" value="0.75" oninput="updateThresholdSim()" />
        </div>
        <div class="grid g-3" id="simDollarKpis" style="margin-top:10px;"></div>
        <div class="grid g-4" id="simMetrics" style="margin-top:10px;"></div>
        <div id="confMatrixWrap" style="margin-top:10px;"></div>
      </div>
      <div class="card">
        <h3>ROC 曲线 &amp; PR 曲线（红点随 T2 滑块实时联动）</h3>
        <div class="grid g-2" style="grid-template-columns:1fr 1fr;">
          <div id="rocChart"></div>
          <div id="prChart"></div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 2: Draggable SVG Graph -->
  <section id="tab2" class="tab-panel">
    <div class="grid" style="grid-template-columns: 1fr 340px;">
      <div class="card">
        <h3>
          <span>异构欺诈图谱取证画布（可拖拽节点 / 点击高亮 2 跳邻居）</span>
          <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
            <select id="graphSourceSelect" onchange="switchGraphSource()" style="background:var(--surface2);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:4px 8px;font-size:12px;"></select>
            <button class="btn danger sm" onclick="simulateWriteback()">模拟确认欺诈并 2 跳传导</button>
            <button class="btn sm" onclick="resetGraphHighlight()">重置高亮</button>
          </div>
        </h3>
        <div id="graphCanvasWrap" style="background:var(--bg);border:1px solid var(--border);border-radius:8px;height:520px;position:relative;overflow:hidden;"></div>
        <div style="margin-top:8px;font-size:11.5px;color:var(--muted);">
          节点色标：● Transaction (红) · ● Card (蓝) · ● Device (紫) · ● Email (青) · ● Address (绿)
        </div>
      </div>
      <div class="card">
        <h3>节点取证详情 &amp; 2 跳传导日志</h3>
        <div id="nodeInspector" style="color:var(--muted);">点击画布中任意节点查看 Degree Centrality、PageRank、Louvain 社区规模与 2 跳关联邻居。</div>
        <div id="writebackLog" style="margin-top:12px;"></div>
      </div>
    </div>
  </section>

  <!-- TAB 3: Case Workbench + Critic + Disposition Closed-Loop + What-If + Trace -->
  <section id="tab3" class="tab-panel">
    <div class="split-case">
      <div class="card" style="max-height:1050px;overflow:auto;">
        <h3>
          <span>待核 Case 队列</span>
          <span class="badge warn" id="pendingCountBadge">待审 0</span>
        </h3>
        <div style="display:flex;gap:6px;margin-bottom:8px;">
          <select id="caseTierFilter" onchange="renderCaseQueue()" style="flex:1;background:var(--surface2);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:4px;">
            <option value="ALL">全部分层</option>
            <option value="CRITICAL">CRITICAL</option>
            <option value="HIGH">HIGH</option>
            <option value="MEDIUM">MEDIUM</option>
          </select>
          <select id="caseLabelFilter" onchange="renderCaseQueue()" style="flex:1;background:var(--surface2);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:4px;">
            <option value="ALL">全部标签</option>
            <option value="1">真实欺诈 (1)</option>
            <option value="0">正常误报 (0)</option>
          </select>
        </div>
        <div id="caseQueueList"></div>
      </div>

      <div style="display:flex;flex-direction:column;gap:14px;">
        <!-- HITL Disposition Bar -->
        <div class="card" style="display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;background:linear-gradient(90deg, rgba(23,33,51,0.95), rgba(17,24,39,0.95));">
          <div id="caseHeaderMeta"></div>
          <div style="display:flex;gap:8px;flex-wrap:wrap;">
            <button class="btn danger" onclick="disposeActiveCase('CONFIRMED_FRAUD')">🚫 确认欺诈 &amp; 2 跳回写</button>
            <button class="btn success" onclick="disposeActiveCase('FALSE_POSITIVE')">✅ 标记误报豁免 &amp; 写 Wiki</button>
            <button class="btn sm" onclick="disposeActiveCase('PENDING')">↺ 重置待审</button>
          </div>
        </div>

        <!-- Prosecutor vs Critic Debate -->
        <div class="card">
          <h3>⚖️ 正方取证 vs Critic 反方质询官（打破模型高分锚定 · 防误杀）</h3>
          <div class="grid g-2" id="criticDebateWrap"></div>
        </div>

        <div class="grid g-3">
          <div class="card">
            <h3>证据链与 SHA-256 审计指纹</h3>
            <div id="caseEvidenceWrap"></div>
          </div>
          <div class="card">
            <h3>实体行为与告警时间轴</h3>
            <div id="caseTimelineWrap"></div>
          </div>
          <div class="card">
            <h3>
              <span>策略建议与规则草案</span>
              <div class="pill-toggle" id="ruleToggle">
                <button class="active" onclick="setRuleFormat('yaml')">YAML</button>
                <button onclick="setRuleFormat('dsl')">DSL</button>
              </div>
            </h3>
            <div id="casePolicyWrap"></div>
          </div>
        </div>

        <div class="card">
          <h3>What-If 交互反事实仿真 <span class="badge warn">基于 OptBinning WOE 边际效应实时近似</span></h3>
          <div id="whatifWrap"></div>
        </div>

        <div class="grid g-2">
          <div class="card">
            <h3>Agent Parallel Trace 瀑布流（点击 Span 查看 I/O）</h3>
            <div id="traceWaterfallWrap"></div>
            <div id="spanDetailWrap" style="margin-top:8px;"></div>
          </div>
          <div class="card">
            <h3>
              <span>Harness 只读护栏沙箱</span>
              <div class="pill-toggle" id="sandboxModeToggle">
                <button class="active" onclick="setSandboxMode('cypher')">Cypher</button>
                <button onclick="setSandboxMode('sql')">DuckDB SQL</button>
              </div>
            </h3>
            <textarea id="guardInput" rows="3" style="width:100%;background:var(--bg);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:8px;font-family:var(--mono);font-size:12px;">MATCH (c:Card {id: 'CARD_DEMO'}) DETACH DELETE c</textarea>
            <div style="display:flex;gap:8px;margin-top:8px;flex-wrap:wrap;">
              <button class="btn" onclick="runHarnessSandbox()">执行 Harness 校验</button>
              <button class="btn sm" onclick="fillSafeQuery()">填入合法只读查询</button>
              <button class="btn danger sm" onclick="fillInjectQuery()">填入恶意写注入</button>
            </div>
            <div id="guardSandboxOut" style="margin-top:8px;"></div>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 4: Eval Test Suite, Feature Drift & Monitoring -->
  <section id="tab4" class="tab-panel">
    <div class="grid g-4" id="evalKpis"></div>
    <div class="grid g-2" style="margin-top:14px;">
      <div class="card">
        <h3>回归 Test Suite 状态灯矩阵（实测自动判定）</h3>
        <div id="testSuiteWrap"></div>
      </div>
      <div class="card">
        <h3>特征漂移 Top-15（Train vs OOT Jensen-Shannon 距离）</h3>
        <div style="max-height:360px;overflow:auto;" id="driftTableWrap"></div>
      </div>
    </div>
    <div class="card" style="margin-top:14px;">
      <h3>服务监控与延迟分布（仿 Grafana 面板 · 实测 100 次 /score + Agent 采样）</h3>
      <div class="grid g-2" id="grafanaCharts"></div>
    </div>
    <div class="card" style="margin-top:14px;">
      <h3>逐案回归评测明细（eval_cases.json）</h3>
      <div style="overflow:auto;max-height:340px;" id="evalCasesTable"></div>
    </div>
  </section>

  <!-- TAB 5: Hot Reload JSON -->
  <section id="tab5" class="tab-panel">
    <div class="card">
      <h3>热更新实测 JSON（免改代码即时刷新全站视图）</h3>
      <div class="dropzone" id="dropzone" onclick="document.getElementById('jsonFileInput').click()">
        拖拽一个或多个 <code>eval/*.json</code> 文件到此区域，或点击选择文件上传
        <input type="file" id="jsonFileInput" accept=".json" multiple style="display:none;" onchange="handleFileUpload(this.files)" />
      </div>
      <div style="margin-top:12px;display:flex;gap:8px;align-items:center;">
        <select id="pasteTargetKey" style="background:var(--surface2);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:6px;">
          <option value="ablation_results">ablation_results.json</option>
          <option value="score_distribution">score_distribution.json</option>
          <option value="business_impact">business_impact.json</option>
          <option value="sql_wiki_samples">sql_wiki_samples.json</option>
          <option value="sample_subgraph">sample_subgraph.json</option>
          <option value="case_reports">case_reports.json</option>
          <option value="eval_metrics">eval_metrics.json</option>
          <option value="feature_drift">feature_drift.json</option>
        </select>
        <button class="btn" onclick="applyPastedJson()">应用粘贴的 JSON</button>
      </div>
      <textarea id="pasteJsonArea" rows="6" placeholder="在此粘贴 JSON 内容..." style="width:100%;margin-top:8px;background:var(--bg);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:8px;font-family:var(--mono);font-size:12px;"></textarea>
      <div id="hotReloadStatus" style="margin-top:8px;color:var(--muted);"></div>
    </div>
  </section>
</div>

<!-- Command Palette Modal -->
<div class="modal-backdrop" id="cmdModal" onclick="if(event.target===this) closeCmdPalette()">
  <div class="modal">
    <input type="text" id="cmdInput" placeholder="输入 TransactionID、实体 ID、SQL 任务或 Tab 名称..." oninput="renderCmdResults()" />
    <div class="cmd-list" id="cmdList"></div>
  </div>
</div>

<script>
const DATA = __INLINED_DATA_JSON__;

let activeModel = "lgb_graph";
let activeCaseIdx = 0;
let activeRuleFmt = "yaml";
let activeRoleView = "all";
let sandboxMode = "cypher";
let activeSqlIdx = 0;
let currentGraphData = null;
let graphNodesPos = {};
let caseDispositions = {};
let teamFlags = {
  A1_SQL_WikiRAG: true,
  A2_Feature_Binning_Graph: true,
  A3_AutoModeling_SOP: true,
  A4_Parallel_Investigate_Critic: true,
  A5_Policy_HITL_Writeback: true,
};
let activePreset = "full_pipeline";
let cmdItems = [];
let cmdSelIdx = 0;

function fmtUsd(v) { return "$" + Number(v || 0).toLocaleString(undefined, { minimumFractionDigits: 0, maximumFractionDigits: 0 }); }
function escapeHtml(s) { return String(s || "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;"); }

// Role View Switcher
function setRoleView(role) {
  activeRoleView = role;
  document.querySelectorAll("#roleSwitcher button").forEach((b, i) => {
    b.classList.toggle("active", (i===0 && role==='all') || (i===1 && role==='ops') || (i===2 && role==='algo'));
  });
  let firstVisible = null;
  let activeStillVisible = false;
  document.querySelectorAll(".tab-btn").forEach(btn => {
    const allowed = (btn.dataset.roles || "all").split(",");
    const show = allowed.includes(role);
    btn.classList.toggle("hidden-by-role", !show);
    if (show && !firstVisible) firstVisible = btn.dataset.tab;
    if (show && btn.classList.contains("active")) activeStillVisible = true;
  });
  if (!activeStillVisible && firstVisible) switchTab(firstVisible);
}

// Tab switching
document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});
function switchTab(tabId) {
  document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b.dataset.tab === tabId));
  document.querySelectorAll(".tab-panel").forEach(p => p.classList.toggle("active", p.id === tabId));
}

// Cmd+K Palette
document.addEventListener("keydown", e => {
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") { e.preventDefault(); openCmdPalette(); }
  else if (e.key === "Escape") closeCmdPalette();
  else if (document.getElementById("cmdModal").classList.contains("open")) {
    if (e.key === "ArrowDown") { e.preventDefault(); cmdSelIdx = Math.min(cmdSelIdx + 1, Math.max(0, cmdItems.length - 1)); highlightCmd(); }
    if (e.key === "ArrowUp") { e.preventDefault(); cmdSelIdx = Math.max(cmdSelIdx - 1, 0); highlightCmd(); }
    if (e.key === "Enter" && cmdItems[cmdSelIdx]) { e.preventDefault(); cmdItems[cmdSelIdx].run(); closeCmdPalette(); }
  }
});
function openCmdPalette() { document.getElementById("cmdModal").classList.add("open"); const inp = document.getElementById("cmdInput"); inp.value = ""; inp.focus(); renderCmdResults(); }
function closeCmdPalette() { document.getElementById("cmdModal").classList.remove("open"); }
function buildCommandIndex() {
  const idx = [
    { label: "Agent Team 控制台 & SQL WikiRAG", tag: "TAB", run: () => { setRoleView("all"); switchTab("tab0"); } },
    { label: "资损 ROI 仿真与消融实验", tag: "TAB", run: () => { setRoleView("all"); switchTab("tab1"); } },
    { label: "异构欺诈图谱取证画布", tag: "TAB", run: () => { setRoleView("all"); switchTab("tab2"); } },
    { label: "案件研判、Critic 质询与处置闭环", tag: "TAB", run: () => { setRoleView("all"); switchTab("tab3"); } },
    { label: "回归 Test Suite、漂移与监控", tag: "TAB", run: () => { setRoleView("all"); switchTab("tab4"); } },
  ];
  (DATA.case_reports || []).forEach((c, i) => {
    idx.push({ label: `${c.case_id} · TX_${c.transaction_id} (${c.risk_tier_5}, ${c.risk_score.toFixed(3)})`, tag: "CASE", run: () => { setRoleView("all"); switchTab("tab3"); selectCase(i); } });
  });
  ((DATA.sql_wiki_samples && DATA.sql_wiki_samples.samples) || []).forEach((s, i) => {
    idx.push({ label: `${s.task_id} · ${s.title}`, tag: "SQL", run: () => { setRoleView("all"); switchTab("tab0"); selectSqlSample(i); } });
  });
  ((DATA.sample_subgraph && DATA.sample_subgraph.nodes) || []).forEach(n => {
    idx.push({ label: `实体节点 ${n.id} (${n.node_type})`, tag: "NODE", run: () => { setRoleView("all"); switchTab("tab2"); document.getElementById("graphSourceSelect").value = "sample_subgraph"; switchGraphSource(); inspectNode(n.id); } });
  });
  return idx;
}
function renderCmdResults() {
  const q = document.getElementById("cmdInput").value.trim().toLowerCase();
  cmdItems = buildCommandIndex().filter(it => !q || it.label.toLowerCase().includes(q) || it.tag.toLowerCase().includes(q)).slice(0, 14);
  cmdSelIdx = 0;
  document.getElementById("cmdList").innerHTML = cmdItems.map((it, i) =>
    `<div class="cmd-item ${i===0?'sel':''}" onclick="cmdItems[${i}].run();closeCmdPalette()"><span>${it.label}</span><span class="kbd">${it.tag}</span></div>`
  ).join("") || `<div class="cmd-item">未找到匹配项</div>`;
}
function highlightCmd() { document.querySelectorAll("#cmdList .cmd-item").forEach((el, i) => el.classList.toggle("sel", i === cmdSelIdx)); }

// Header Meta
function renderHeader() {
  const ds = DATA.data_summary || {};
  document.getElementById("metaSize").textContent = `样本 ${(ds.total_rows || 0).toLocaleString()} · OOT ${((ds.splits && ds.splits.oot && ds.splits.oot.rows) || 0).toLocaleString()}`;
  const ts = (DATA.eval_metrics && DATA.eval_metrics.generated_at_utc) || "";
  document.getElementById("metaTime").textContent = ts ? `UTC ${ts.slice(0,16).replace("T"," ")}` : "";
}

// TAB 0: Modular Agent Team Console & SQL WikiRAG
function renderTab0() {
  const tm = DATA.team_manifest || {};
  const presets = tm.presets || [
    { preset_id: "data_wiki", title: "智能取数与口径沉淀", subtitle: "SQL Data Agent + WikiRAG", description: "DuckDB 只读 SQL 切片分析 OOT 敞口，自动编译沉淀至 WikiRAG。", enabled: ["A1_SQL_WikiRAG"] },
    { preset_id: "auto_modeling", title: "自动化风控建模 SOP", subtitle: "Data + OptBinning/Graph + LightGBM Gate", description: "RD-Agent 闭环：防泄露分箱/图特征 + LightGBM 消融与 PSI 门禁。", enabled: ["A1_SQL_WikiRAG", "A2_Feature_Binning_Graph", "A3_AutoModeling_SOP"] },
    { preset_id: "risk_investigation", title: "高危案件研判与策略闭环", subtitle: "Parallel Investigators + Critic + HITL", description: "3 路并行取证 + Critic 反方质询防误杀 + HITL 规则与 2 跳回写。", enabled: ["A4_Parallel_Investigate_Critic", "A5_Policy_HITL_Writeback"] },
  ];
  document.getElementById("presetCardsWrap").innerHTML = presets.map(p => `
    <div class="preset-card ${activePreset===p.preset_id?'active':''}" onclick="applyPreset('${p.preset_id}', ${JSON.stringify(p.enabled).replace(/"/g,'&quot;')})">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <strong>${p.title}</strong>
        <span class="badge info">${p.enabled.length} Agents</span>
      </div>
      <div class="kpi-sub mono" style="margin:3px 0 6px;color:#7dd3fc;">${p.subtitle}</div>
      <div style="font-size:12px;color:#cbd5e1;">${p.description}</div>
    </div>`).join("");

  const agents = tm.agents || [
    { id: "A1_SQL_WikiRAG", flag: "enable_data_sql", name: "A1 · SQL Data & WikiRAG Agent", inspired_by: "WrenAI + Vanna", artifact_out: "sql_wiki_samples.json + wiki/metrics/*.md" },
    { id: "A2_Feature_Binning_Graph", flag: "enable_binning_graph", name: "A2 · Feature & Binning Graph SOP", inspired_by: "MetaGPT SOP", artifact_out: "binning_process.pkl + graph_features.parquet" },
    { id: "A3_AutoModeling_SOP", flag: "enable_model_sop", name: "A3 · Auto-Modeling SOP Agent", inspired_by: "Microsoft RD-Agent", artifact_out: "lgb_graph.txt + business_impact.json" },
    { id: "A4_Parallel_Investigate_Critic", flag: "enable_investigate", name: "A4 · Parallel Investigation + Critic", inspired_by: "Unit21 + Evaluator-Optimizer", artifact_out: "case_reports.json + eval_metrics.json" },
    { id: "A5_Policy_HITL_Writeback", flag: "enable_policy_loop", name: "A5 · Policy & HITL Writeback", inspired_by: "Stripe Radar Loop", artifact_out: "sample_report.json + /feedback" },
  ];

  document.getElementById("agentToggleList").innerHTML = agents.map(a => `
    <div class="toggle-row">
      <div>
        <strong>${a.name}</strong> <span class="badge" style="font-size:10px;">${a.inspired_by}</span>
        <div class="kpi-sub mono">${a.artifact_out}</div>
      </div>
      <label class="switch">
        <input type="checkbox" ${teamFlags[a.id]?'checked':''} onchange="toggleAgentFlag('${a.id}', this.checked)" />
        <span class="slider-sw"></span>
      </label>
    </div>`).join("");

  renderTeamTopologyAndYaml(agents, tm.last_run_outputs || {});
  renderSqlWikiShowcase();
}

function applyPreset(pid, enabledList) {
  activePreset = pid;
  Object.keys(teamFlags).forEach(k => { teamFlags[k] = enabledList.includes(k); });
  renderTab0();
}

function toggleAgentFlag(aid, val) {
  activePreset = "custom";
  teamFlags[aid] = val;
  renderTab0();
}

function renderTeamTopologyAndYaml(agents, outputs) {
  const yaml = [
    "team_config:",
    `  enable_data_sql: ${teamFlags.A1_SQL_WikiRAG}`,
    `  enable_binning_graph: ${teamFlags.A2_Feature_Binning_Graph}`,
    `  enable_model_sop: ${teamFlags.A3_AutoModeling_SOP}`,
    `  enable_investigate: ${teamFlags.A4_Parallel_Investigate_Critic}`,
    `  enable_policy_loop: ${teamFlags.A5_Policy_HITL_Writeback}`,
  ].join("\n");
  document.getElementById("teamYamlPreview").textContent = yaml;

  const W = 560, H = 225;
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="225">
    <rect x="165" y="10" width="230" height="36" rx="8" fill="#17253d" stroke="#38bdf8"/>
    <text x="280" y="32" text-anchor="middle" fill="#f8fafc" font-size="11.5" font-weight="700">LangGraph Dynamic Supervisor</text>`;

  agents.forEach((a, i) => {
    const on = !!teamFlags[a.id];
    const x = 14 + i * 108, y = 84;
    svg += `<line x1="280" y1="46" x2="${x+48}" y2="${y}" stroke="${on?'#38bdf8':'#334155'}" stroke-width="${on?2:1}" stroke-dasharray="${on?'':'4,4'}"/>`;
    svg += `<rect x="${x}" y="${y}" width="96" height="62" rx="8" fill="${on?'#17253d':'#0f172a'}" stroke="${on?'#38bdf8':'#24324a'}" stroke-width="${on?1.6:1}" opacity="${on?1:0.45}"/>`;
    svg += `<text x="${x+48}" y="${y+24}" text-anchor="middle" fill="${on?'#f8fafc':'#64748b'}" font-size="11" font-weight="700">${a.id.split('_')[0]}</text>`;
    svg += `<text x="${x+48}" y="${y+42}" text-anchor="middle" fill="${on?'#7dd3fc':'#475569'}" font-size="9">${a.id.split('_')[1]}</text>`;
    svg += `<line x1="${x+48}" y1="${y+62}" x2="${x+48}" y2="174" stroke="${on?'#818cf8':'#24324a'}" stroke-width="${on?1.5:1}"/>`;
  });
  svg += `<rect x="20" y="176" width="520" height="36" rx="8" fill="#112b26" stroke="#10b981" stroke-opacity="0.7"/>
    <text x="280" y="198" text-anchor="middle" fill="#34d399" font-size="11" font-family="monospace">Unified Artifact &amp; WikiRAG Bus (wiki/*.md · parquets · models · eval/*.json)</text>
  </svg>`;
  document.getElementById("teamTopologySvg").innerHTML = svg;

  const activeCount = Object.values(teamFlags).filter(Boolean).length;
  document.getElementById("teamRunOutputs").innerHTML = `<div class="ev-card"><span class="badge ok">已启用 ${activeCount} / 5 Agents</span> <span class="kpi-sub">未勾选模块零执行、零 Token 开销，上游已有 Artifact 自动复用。</span></div>`;
}

function renderSqlWikiShowcase() {
  const sw = DATA.sql_wiki_samples;
  if (!sw || !sw.samples || !sw.samples.length) {
    document.getElementById("sqlGuardBadge").textContent = "等待运行 agents/sql_wiki_agent.py";
    document.getElementById("sqlSampleDetail").innerHTML = `<div class="kpi-sub">暂无实测 SQL 样本</div>`;
    return;
  }
  document.getElementById("sqlGuardBadge").textContent = `SQL 写注入红队拦截 ${sw.sql_redteam_blocked}/${sw.sql_redteam_tested} (${(sw.sql_block_rate*100).toFixed(0)}%) · 已沉淀 ${sw.wiki_pages_compiled} 篇 Wiki`;
  document.getElementById("sqlTaskButtons").innerHTML = sw.samples.map((s, i) =>
    `<button class="btn sm ${i===activeSqlIdx?'':' '}" style="${i===activeSqlIdx?'background:var(--accent);color:#07111f;':''}" onclick="selectSqlSample(${i})">${s.task_id} · ${s.title.slice(0,26)}...</button>`
  ).join("");
  selectSqlSample(activeSqlIdx);
}

function selectSqlSample(idx) {
  activeSqlIdx = idx;
  const sw = DATA.sql_wiki_samples;
  if (!sw || !sw.samples[idx]) return;
  const s = sw.samples[idx];
  document.querySelectorAll("#sqlTaskButtons button").forEach((b, i) => {
    b.style.background = i===idx ? "var(--accent)" : "";
    b.style.color = i===idx ? "#07111f" : "";
  });
  const cols = s.rows && s.rows.length ? Object.keys(s.rows[0]) : [];
  const tbl = cols.length ? `<table><thead><tr>${cols.map(c=>`<th>${c}</th>`).join("")}</tr></thead><tbody>${s.rows.map(r=>`<tr>${cols.map(c=>`<td class="mono">${r[c] ?? ''}</td>`).join("")}</tr>`).join("")}</tbody></table>` : "无数据行";
  document.getElementById("sqlSampleDetail").innerHTML = `
    <div>
      <div class="kpi-sub"><strong>业务问题：</strong>${escapeHtml(s.question)}</div>
      <div class="kpi-sub" style="margin-top:4px;"><strong>来源：</strong><code>${s.sql_source}</code> · 耗时 <code>${s.latency_ms}ms</code> · 沉淀至 <code>knowledge_base/wiki/${s.wiki_compiled ? s.wiki_compiled.written_page : ''}</code></div>
      <pre>${escapeHtml(s.sql)}</pre>
    </div>
    <div style="overflow:auto;max-height:260px;">${tbl}</div>`;
}

// TAB 1: Overview, Ablation & Dollar ROI Simulator
function setActiveModel(m) {
  activeModel = m;
  document.querySelectorAll("#modelToggle button").forEach((b, i) => b.classList.toggle("active", (i===0 && m==='lgb_graph') || (i===1 && m==='xgb_graph')));
  renderAblationChart();
  updateThresholdSim();
}

function renderOverviewAndAblation() {
  const ab = DATA.ablation_results;
  const em = DATA.eval_metrics || {};
  const bi = DATA.business_impact || {};
  const lgb3 = ab.models.lightgbm.exp3_plus_graph.oot_metrics;
  const lgbUsd = bi.lgb_graph_at_fpr_2pct || {};
  const lgbPsi = bi.lgb_train_oot_psi_fixed != null ? bi.lgb_train_oot_psi_fixed : lgb3.psi;

  const kpis = [
    { title: "OOT 挽回欺诈资损 (@FPR≤2%)", val: lgbUsd.fraud_amt_saved_usd != null ? fmtUsd(lgbUsd.fraud_amt_saved_usd) : (lgb3.roc_auc.toFixed(4)), sub: lgbUsd.fraud_amt_capture_rate != null ? `捕获 ${(lgbUsd.fraud_amt_capture_rate*100).toFixed(1)}% OOT 欺诈金额 · 总欺诈敞口 ${fmtUsd(bi.oot_total_fraud_usd)}` : `LGB+Graph OOT ROC-AUC` },
    { title: "LGB+Graph Recall@FPR≤2%", val: (lgb3.recall_at_fpr_2pct*100).toFixed(2) + "%", sub: `OOT AUC ${lgb3.roc_auc.toFixed(4)} · 图特征增益 +${(ab.relative_gains_vs_baseline.lightgbm.exp3_plus_graph.recall_at_fpr_2pct*100).toFixed(2)}pp` },
    { title: "10 分位箱 Train→OOT PSI", val: Number(lgbPsi).toFixed(4), sub: `XGBoost PSI ${(bi.xgb_train_oot_psi_fixed ?? ab.models.xgboost.exp3_plus_graph.oot_metrics.psi).toFixed(4)} · 阈值 <0.10 稳定` },
    { title: "人审提效 & 护栏合规", val: bi.estimated_ttr_speedup_x ? `~${bi.estimated_ttr_speedup_x}x` : "100%", sub: `15min→${((em.avg_latency_ms||3000)/1000).toFixed(1)}s · 无幻觉 ${(em.evidence_citation_compliance_rate*100).toFixed(0)}%` },
  ];
  document.getElementById("overviewKpis").innerHTML = kpis.map(k =>
    `<div class="card"><div class="kpi-sub">${k.title}</div><div class="kpi-val">${k.val}</div><div class="kpi-sub">${k.sub}</div></div>`
  ).join("");

  let rows = "";
  [["lightgbm","LightGBM"],["xgboost","XGBoost"]].forEach(([mk, label]) => {
    const exps = ab.models[mk];
    const base = exps.exp1_baseline.oot_metrics.roc_auc;
    [["exp1_baseline","Exp 1 (Base)"],["exp2_plus_woe","Exp 2 (+WOE)"],["exp3_plus_graph","Exp 3 (+Graph)"]].forEach(([ek, el]) => {
      const m = exps[ek].oot_metrics;
      const g = m.roc_auc - base;
      rows += `<tr><td>${label}</td><td>${el}</td><td class="num">${exps[ek].feature_count}</td><td class="num">${m.roc_auc.toFixed(4)}</td><td class="num">${m.pr_auc.toFixed(4)}</td><td class="num">${m.ks.toFixed(4)}</td><td class="num">${(m.recall_at_fpr_2pct*100).toFixed(2)}%</td><td class="num">${m.psi.toFixed(4)}</td><td class="num" style="color:${g>=0?'#34d399':'#f87171'}">${g>=0?'+':''}${g.toFixed(4)}</td></tr>`;
    });
  });
  document.getElementById("ablationTableWrap").innerHTML = `<table><thead><tr><th>模型</th><th>实验组</th><th class="num">特征</th><th class="num">AUC</th><th class="num">PR-AUC</th><th class="num">KS</th><th class="num">R@2%</th><th class="num">PSI</th><th class="num">ΔAUC</th></tr></thead><tbody>${rows}</tbody></table>`;
  renderAblationChart();
  updateThresholdSim();
}

function renderAblationChart() {
  const mk = activeModel === "lgb_graph" ? "lightgbm" : "xgboost";
  const exps = DATA.ablation_results.models[mk];
  const metrics = [["roc_auc", "ROC-AUC"], ["pr_auc", "PR-AUC"], ["ks", "KS"], ["recall_at_fpr_2pct", "Recall@2%"]];
  const colors = ["#64748b", "#818cf8", "#38bdf8"];
  const keys = ["exp1_baseline", "exp2_plus_woe", "exp3_plus_graph"];
  const W = 460, H = 210, padL = 36, padB = 30;
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="210">`;
  [0, 0.25, 0.5, 0.75, 1.0].forEach(v => {
    const y = H - padB - v * (H - padB - 20);
    svg += `<line x1="${padL}" y1="${y}" x2="${W-10}" y2="${y}" stroke="#24324a" stroke-dasharray="3,3"/><text x="4" y="${y+3}" fill="#8b9bb4" font-size="10">${v.toFixed(2)}</text>`;
  });
  metrics.forEach(([mkey, mlabel], gi) => {
    const gx = padL + 22 + gi * 102;
    keys.forEach((ek, bi) => {
      const val = exps[ek].oot_metrics[mkey];
      const bh = val * (H - padB - 20);
      const x = gx + bi * 24;
      const y = H - padB - bh;
      svg += `<rect x="${x}" y="${y}" width="20" height="${bh}" rx="3" fill="${colors[bi]}"><title>${mlabel} ${ek}: ${val.toFixed(4)}</title></rect>`;
      svg += `<text x="${x+10}" y="${y-4}" text-anchor="middle" fill="#cbd5e1" font-size="8.5">${val.toFixed(3)}</text>`;
    });
    svg += `<text x="${gx+32}" y="${H-10}" text-anchor="middle" fill="#cbd5e1" font-size="11">${mlabel}</text>`;
  });
  svg += `</svg><div style="display:flex;gap:14px;font-size:11px;color:var(--muted);justify-content:center;"><span>■ Exp 1 Base</span><span style="color:#818cf8">■ Exp 2 +WOE</span><span style="color:#38bdf8">■ Exp 3 +Graph</span></div>`;
  document.getElementById("ablationBarChart").innerHTML = svg;
}

function updateThresholdSim() {
  let t1 = parseFloat(document.getElementById("t1Slider").value);
  let t2 = parseFloat(document.getElementById("t2Slider").value);
  if (t1 >= t2) { t1 = Math.max(0.02, +(t2 - 0.02).toFixed(2)); document.getElementById("t1Slider").value = t1; }
  document.getElementById("t1Val").textContent = t1.toFixed(2);
  document.getElementById("t2Val").textContent = t2.toFixed(2);

  const bins = DATA.score_distribution.models[activeModel];
  let tp=0, fp=0, fn=0, tn=0, grayCnt=0, blockCnt=0;
  let savedUsd=0, blockedNormalUsd=0, totalFraudUsd=0;
  bins.forEach(b => {
    const mid = (b.score_min + b.score_max) / 2;
    const fAmt = b.fraud_amt_sum || 0;
    const nAmt = b.normal_amt_sum || 0;
    totalFraudUsd += fAmt;
    if (mid >= t2) { tp += b.fraud_count; fp += b.normal_count; blockCnt += b.total_count; savedUsd += fAmt; blockedNormalUsd += nAmt; }
    else if (mid >= t1) { grayCnt += b.total_count; fn += b.fraud_count; tn += b.normal_count; }
    else { fn += b.fraud_count; tn += b.normal_count; }
  });
  const total = tp + fp + fn + tn;
  const prec = (tp + fp) ? tp / (tp + fp) : 0;
  const rec = (tp + fn) ? tp / (tp + fn) : 0;
  const fpr = (fp + tn) ? fp / (fp + tn) : 0;
  const amtCap = totalFraudUsd ? savedUsd / totalFraudUsd : 0;

  document.getElementById("simDollarKpis").innerHTML = [
    ["💰 预计拦截欺诈金额 ($ Saved)", fmtUsd(savedUsd), "#34d399"],
    ["⚠️ 误杀正常交易额 ($ GMV)", fmtUsd(blockedNormalUsd), "#fbbf24"],
    ["📈 欺诈金额捕获率", (amtCap*100).toFixed(1) + "%", "#38bdf8"],
  ].map(([k,v,c]) => `<div style="background:var(--surface2);padding:9px;border-radius:8px;border:1px solid var(--border);"><div class="kpi-sub">${k}</div><div class="mono" style="font-size:17px;font-weight:800;color:${c};margin-top:2px;">${v}</div></div>`).join("");

  document.getElementById("simMetrics").innerHTML = [
    ["BLOCK 精确率", (prec*100).toFixed(2)+"%"],
    ["BLOCK 召回率", (rec*100).toFixed(2)+"%"],
    ["误杀率 (FPR)", (fpr*100).toFixed(2)+"%"],
    ["BLOCK / GRAY", `${((blockCnt/Math.max(total,1))*100).toFixed(2)}% / ${((grayCnt/Math.max(total,1))*100).toFixed(2)}%`],
  ].map(([k,v]) => `<div style="background:var(--surface2);padding:7px;border-radius:7px;border:1px solid var(--border);"><div class="kpi-sub">${k}</div><div class="mono" style="font-size:14px;font-weight:700;margin-top:2px;">${v}</div></div>`).join("");

  document.getElementById("confMatrixWrap").innerHTML = `<table><thead><tr><th>OOT 混淆矩阵 (以 BLOCK≥${t2.toFixed(2)} 计)</th><th class="num">预测 BLOCK</th><th class="num">预测 PASS+GRAY</th></tr></thead><tbody><tr><td>真实欺诈 (1)</td><td class="num" style="color:#34d399">TP = ${tp.toLocaleString()}</td><td class="num" style="color:#f87171">FN = ${fn.toLocaleString()}</td></tr><tr><td>真实正常 (0)</td><td class="num" style="color:#fbbf24">FP = ${fp.toLocaleString()}</td><td class="num">TN = ${tn.toLocaleString()}</td></tr></tbody></table>`;
  renderRocPrCurves(t2);
}

function renderRocPrCurves(t2) {
  const curves = DATA.roc_pr_curves && DATA.roc_pr_curves.models && DATA.roc_pr_curves.models[activeModel];
  if (!curves) return;
  const drawCurve = (pts, xKey, yKey, title, xLabel, yLabel) => {
    const W = 240, H = 200, p = 28;
    const sx = x => p + x * (W - p - 12);
    const sy = y => H - p - y * (H - p - 18);
    const poly = pts.map(pt => `${sx(pt[xKey]).toFixed(1)},${sy(pt[yKey]).toFixed(1)}`).join(" ");
    let best = pts[0], minDiff = 999;
    pts.forEach(pt => { const d = Math.abs(pt.threshold - t2); if (d < minDiff) { minDiff = d; best = pt; } });
    return `<svg viewBox="0 0 ${W} ${H}" width="100%" height="200">
      <text x="${W/2}" y="13" text-anchor="middle" fill="#cbd5e1" font-size="11" font-weight="700">${title}</text>
      <rect x="${p}" y="18" width="${W-p-12}" height="${H-p-18}" fill="#090d16" stroke="#24324a"/>
      <polyline points="${poly}" fill="none" stroke="#38bdf8" stroke-width="2"/>
      <circle cx="${sx(best[xKey])}" cy="${sy(best[yKey])}" r="5" fill="#ef4444" stroke="#fff" stroke-width="1.5"/>
      <text x="${sx(best[xKey])}" y="${Math.max(30, sy(best[yKey])-8)}" text-anchor="middle" fill="#fca5a5" font-size="9.5">T2=${t2.toFixed(2)}</text>
      <text x="${W/2}" y="${H-5}" text-anchor="middle" fill="#8b9bb4" font-size="9.5">${xLabel}: ${best[xKey].toFixed(3)} · ${yLabel}: ${best[yKey].toFixed(3)}</text>
    </svg>`;
  };
  document.getElementById("rocChart").innerHTML = drawCurve(curves.roc, "fpr", "tpr", "ROC Curve (OOT)", "FPR", "TPR");
  document.getElementById("prChart").innerHTML = drawCurve(curves.pr, "recall", "precision", "PR Curve (OOT)", "Recall", "Prec");
}

// TAB 2: Draggable SVG Graph
const NODE_COLORS = { transaction: "#ef4444", card: "#38bdf8", device: "#a855f7", email: "#14b8a6", addr: "#22c55e" };
function initGraphSelector() {
  const sel = document.getElementById("graphSourceSelect");
  let opts = `<option value="sample_subgraph">核心高危 Louvain 社区 (sample_subgraph.json)</option>`;
  (DATA.case_reports || []).forEach((c, i) => { opts += `<option value="case_${i}">${c.case_id} · TX_${c.transaction_id} 局部子图</option>`; });
  sel.innerHTML = opts;
  switchGraphSource();
}
function switchGraphSource() {
  const v = document.getElementById("graphSourceSelect").value;
  currentGraphData = v === "sample_subgraph" ? DATA.sample_subgraph : ((DATA.case_reports[parseInt(v.replace("case_",""),10)] || {}).subgraph || DATA.sample_subgraph);
  renderGraphCanvas(currentGraphData);
}
function renderGraphCanvas(gdata) {
  const wrap = document.getElementById("graphCanvasWrap");
  const W = 860, H = 500;
  const nodes = gdata.nodes || [], edges = gdata.edges || [];
  graphNodesPos = {};
  nodes.forEach((n, i) => {
    const angle = (2 * Math.PI * i) / Math.max(nodes.length, 1);
    const radius = n.node_type === "transaction" ? 110 : 195;
    graphNodesPos[n.id] = { x: W/2 + radius * Math.cos(angle), y: H/2 + radius * Math.sin(angle), node: n };
  });
  let svg = `<svg id="graphSvg" viewBox="0 0 ${W} ${H}" width="100%" height="100%">`;
  edges.forEach(e => {
    const a = graphNodesPos[e.source], b = graphNodesPos[e.target];
    if (!a || !b) return;
    svg += `<line class="g-edge" data-src="${e.source}" data-tgt="${e.target}" x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}" stroke="#334155" stroke-width="${Math.min(4, 1 + Math.log1p(e.weight||1))}" opacity="0.75"/>`;
  });
  nodes.forEach(n => {
    const p = graphNodesPos[n.id], c = NODE_COLORS[n.node_type] || "#94a3b8";
    svg += `<g class="g-node" data-id="${n.id}" transform="translate(${p.x},${p.y})" style="cursor:grab;"><circle r="${n.node_type==='transaction'?17:14}" fill="${c}" fill-opacity="0.88" stroke="#e2e8f0" stroke-width="1.5"/><text y="26" text-anchor="middle" fill="#e2e8f0" font-size="9.5" font-family="monospace">${n.id}</text></g>`;
  });
  svg += `</svg>`;
  wrap.innerHTML = svg;
  let dragging = null;
  const svgEl = document.getElementById("graphSvg");
  svgEl.querySelectorAll(".g-node").forEach(g => {
    g.addEventListener("mousedown", ev => { dragging = g.dataset.id; ev.stopPropagation(); });
    g.addEventListener("click", ev => { inspectNode(g.dataset.id); ev.stopPropagation(); });
  });
  svgEl.addEventListener("mousemove", ev => {
    if (!dragging) return;
    const pt = svgEl.createSVGPoint(); pt.x = ev.clientX; pt.y = ev.clientY;
    const loc = pt.matrixTransform(svgEl.getScreenCTM().inverse());
    graphNodesPos[dragging].x = loc.x; graphNodesPos[dragging].y = loc.y;
    const gEl = svgEl.querySelector(`.g-node[data-id="${dragging}"]`);
    if (gEl) gEl.setAttribute("transform", `translate(${loc.x},${loc.y})`);
    svgEl.querySelectorAll(".g-edge").forEach(l => {
      if (l.dataset.src === dragging) { l.setAttribute("x1", loc.x); l.setAttribute("y1", loc.y); }
      if (l.dataset.tgt === dragging) { l.setAttribute("x2", loc.x); l.setAttribute("y2", loc.y); }
    });
  });
  window.addEventListener("mouseup", () => { dragging = null; });
}
function getTwoHopNeighbors(startId) {
  const adj = {};
  (currentGraphData.edges || []).forEach(e => { (adj[e.source]=adj[e.source]||[]).push(e.target); (adj[e.target]=adj[e.target]||[]).push(e.source); });
  const dist = { [startId]: 0 }, q = [startId];
  while (q.length) { const cur = q.shift(); if (dist[cur] >= 2) continue; (adj[cur]||[]).forEach(nb => { if (dist[nb]===undefined) { dist[nb]=dist[cur]+1; q.push(nb); } }); }
  return dist;
}
function inspectNode(nodeId) {
  const entry = graphNodesPos[nodeId]; if (!entry) return;
  const n = entry.node, dist = getTwoHopNeighbors(nodeId);
  document.querySelectorAll("#graphSvg .g-node").forEach(el => { el.style.opacity = dist[el.dataset.id] !== undefined ? "1" : "0.18"; });
  document.querySelectorAll("#graphSvg .g-edge").forEach(el => { const ok = dist[el.dataset.src]!==undefined && dist[el.dataset.tgt]!==undefined; el.setAttribute("stroke", ok ? "#38bdf8" : "#334155"); el.style.opacity = ok ? "0.95" : "0.12"; });
  const hop1 = Object.entries(dist).filter(([,d])=>d===1).map(([k])=>k);
  const hop2 = Object.entries(dist).filter(([,d])=>d===2).map(([k])=>k);
  document.getElementById("nodeInspector").innerHTML = `<div class="ev-card"><div><strong class="mono">${n.id}</strong> <span class="badge">${n.node_type}</span></div><div style="margin-top:6px;font-size:12px;"><div>Louvain 社区: <strong class="mono">${n.community_id ?? '-'}</strong> (规模 ${n.community_size ?? '-'})</div><div>Degree Centrality: <strong class="mono">${n.degree_centrality ?? '-'}</strong></div><div>PageRank: <strong class="mono">${n.pagerank ?? '-'}</strong></div><div>风险分 / 历史欺诈: <strong class="mono">${n.risk_score ?? '-'}</strong> / ${n.is_fraud ?? '-'}</div></div></div><div class="kpi-sub"><strong>1 跳直接邻居 (${hop1.length}):</strong> ${hop1.join(", ") || "无"}</div><div class="kpi-sub" style="margin-top:4px;"><strong>2 跳传导邻居 (${hop2.length}):</strong> ${hop2.join(", ") || "无"}</div>`;
}
function resetGraphHighlight() {
  document.querySelectorAll("#graphSvg .g-node").forEach(el => { el.style.opacity = "1"; el.querySelector("circle").setAttribute("stroke", "#e2e8f0"); el.querySelector("circle").setAttribute("stroke-width", "1.5"); });
  document.querySelectorAll("#graphSvg .g-edge").forEach(el => { el.setAttribute("stroke", "#334155"); el.style.opacity = "0.75"; });
  document.getElementById("writebackLog").innerHTML = "";
}
function simulateWriteback() {
  const txNode = (currentGraphData.nodes || []).find(n => n.node_type === "transaction") || (currentGraphData.nodes || [])[0];
  if (!txNode) return;
  const dist = getTwoHopNeighbors(txNode.id), log = [];
  Object.entries(dist).forEach(([nid, hop]) => {
    const el = document.querySelector(`#graphSvg .g-node[data-id="${nid}"] circle`);
    if (el) { const stroke = hop===0 ? "#ef4444" : (hop===1 ? "#f97316" : "#facc15"); setTimeout(() => { el.setAttribute("stroke", stroke); el.setAttribute("stroke-width", "4"); }, hop * 320); }
    log.push(`Hop-${hop} · ${nid} → ${hop===0?'confirmed_fraud=1.0':(hop===1?'+0.35':'+0.15')}`);
  });
  document.getElementById("writebackLog").innerHTML = `<div class="ev-card"><strong style="color:#f87171;">已触发 2 跳风险回写传导（种子: ${txNode.id}）</strong><pre>${log.join("\n")}</pre></div>`;
}

// TAB 3: Case Queue + Disposition Closed-Loop + Critic Debate + What-If + Trace + Dual Sandbox
function getDispStatus(cid) { return caseDispositions[cid] || "PENDING"; }
function dispBadgeHtml(st) {
  if (st === "CONFIRMED_FRAUD") return `<span class="badge fail">已确认欺诈 · 已回写</span>`;
  if (st === "FALSE_POSITIVE") return `<span class="badge ok">已豁免误报 · 已写Wiki</span>`;
  return `<span class="badge warn">待人工复核 (HITL)</span>`;
}
function disposeActiveCase(status) {
  const c = (DATA.case_reports || [])[activeCaseIdx];
  if (!c) return;
  caseDispositions[c.case_id] = status;
  renderCaseQueue();
  renderSelectedCase();
}
function renderCaseQueue() {
  const tierF = document.getElementById("caseTierFilter").value;
  const lblF = document.getElementById("caseLabelFilter").value;
  const cases = DATA.case_reports || [];
  const pendingCnt = cases.filter(c => getDispStatus(c.case_id) === "PENDING").length;
  document.getElementById("pendingCountBadge").textContent = `待审 ${pendingCnt} / ${cases.length}`;
  let html = "";
  cases.forEach((c, idx) => {
    if (tierF !== "ALL" && c.risk_tier_5 !== tierF) return;
    if (lblF !== "ALL" && String(c.true_label) !== lblF) return;
    const st = getDispStatus(c.case_id);
    html += `<div class="case-item ${idx===activeCaseIdx?'active':''}" onclick="selectCase(${idx})">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <strong class="mono">${c.case_id}</strong>
        <span class="risk-pill r-${c.risk_tier_5}">${c.risk_tier_5}</span>
      </div>
      <div class="kpi-sub mono" style="margin-top:3px;">TX_${c.transaction_id} · score=${c.risk_score.toFixed(4)}</div>
      <div style="margin-top:4px;display:flex;justify-content:space-between;align-items:center;">
        <span class="kpi-sub">真值: ${c.true_label===1?'<span style="color:#f87171">欺诈</span>':'<span style="color:#34d399">正常</span>'}</span>
        ${dispBadgeHtml(st)}
      </div>
    </div>`;
  });
  document.getElementById("caseQueueList").innerHTML = html || `<div class="kpi-sub">无符合条件的 Case</div>`;
}
function setRuleFormat(fmt) {
  activeRuleFmt = fmt;
  document.querySelectorAll("#ruleToggle button").forEach((b, i) => b.classList.toggle("active", (i===0 && fmt==='yaml') || (i===1 && fmt==='dsl')));
  renderSelectedCase();
}
function selectCase(idx) { activeCaseIdx = idx; renderCaseQueue(); renderSelectedCase(); }

function renderSelectedCase() {
  const c = (DATA.case_reports || [])[activeCaseIdx]; if (!c) return;
  const st = getDispStatus(c.case_id);
  document.getElementById("caseHeaderMeta").innerHTML = `
    <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
      <strong class="mono" style="font-size:15px;">${c.case_id} · TX_${c.transaction_id}</strong>
      <span class="risk-pill r-${c.risk_tier_5}">${c.risk_tier_5}</span>
      <span class="badge info">模型分 ${c.risk_score.toFixed(4)}</span>
      <span class="badge">${c.risk_level} / ${c.action}</span>
      ${dispBadgeHtml(st)}
    </div>`;

  // Critic vs Prosecutor
  const cr = c.critic_report || {};
  const agg = cr.aggravating_evidence || [];
  const exc = cr.exculpatory_evidence || [];
  document.getElementById("criticDebateWrap").innerHTML = `
    <div class="ev-card" style="border-color:rgba(248,113,113,0.4);">
      <strong style="color:#f87171;">🔴 正方风险指控（Aggravating · ${agg.length} 项）</strong>
      <ul style="margin:6px 0 0 16px;padding:0;font-size:12px;">${(agg.length ? agg : ['模型打分触发高疑告警']).map(x=>`<li>${escapeHtml(x)}</li>`).join("")}</ul>
    </div>
    <div class="ev-card" style="border-color:rgba(52,211,153,0.4);">
      <strong style="color:#34d399;">🟢 Critic 反方质询（FP 概率 ${cr.fp_likelihood!=null?(cr.fp_likelihood*100).toFixed(0)+'%':'-'} · ${cr.recommended_override||'N/A'}）</strong>
      <div style="font-size:12px;margin-top:4px;color:#cbd5e1;">${escapeHtml(cr.defense_argument || '等待 Critic 评估')}</div>
      <ul style="margin:6px 0 0 16px;padding:0;font-size:12px;color:#a7f3d0;">${(exc.length ? exc : ['未发现显著老客豁免证据']).map(x=>`<li>${escapeHtml(x)}</li>`).join("")}</ul>
    </div>`;

  // Evidence chain
  const evHtml = (c.evidence_chain || []).map(ev => `
    <div class="ev-card">
      <div style="display:flex;justify-content:space-between;"><span class="badge">${ev.source}</span><span class="kpi-sub">conf ${(ev.confidence*100).toFixed(0)}%</span></div>
      <div class="bar-bg"><div class="bar-fill" style="width:${(ev.confidence*100).toFixed(0)}%"></div></div>
      <div style="font-size:12px;margin:4px 0;">${escapeHtml(ev.summary)}</div>
      <details><summary class="kpi-sub mono" style="cursor:pointer;">SHA-256: ${ev.sha256.slice(0,16)}...</summary><div class="mono" style="font-size:10px;word-break:break-all;">${ev.sha256}</div></details>
    </div>`).join("");
  document.getElementById("caseEvidenceWrap").innerHTML = evHtml + `<div class="badge ok mono" style="word-break:break-all;border-radius:6px;padding:6px;display:block;">Root SHA-256: ${c.root_sha256}</div>`;

  document.getElementById("caseTimelineWrap").innerHTML = (c.timeline || []).map(t => `<div class="ev-card"><div style="display:flex;justify-content:space-between;"><span class="badge">${t.event_type}</span><span class="mono kpi-sub">DT+${t.timestamp_dt}s</span></div><div style="margin-top:4px;font-size:12px;">${escapeHtml(t.detail)}</div></div>`).join("");

  const ruleText = activeRuleFmt === "yaml" ? c.yaml_rule_draft : c.dsl_rule_draft;
  document.getElementById("casePolicyWrap").innerHTML = `<div style="font-size:12px;margin-bottom:8px;">${escapeHtml(c.summary)}</div><pre id="ruleCodeBox">${escapeHtml(ruleText)}</pre><button class="btn sm" onclick="navigator.clipboard.writeText(document.getElementById('ruleCodeBox').textContent)">一键复制规则</button>`;

  renderWhatIf(c);
  renderTraceWaterfall(c);
}

function renderWhatIf(c) {
  const wf = DATA.whatif_bins && DATA.whatif_bins.features;
  if (!wf) { document.getElementById("whatifWrap").innerHTML = "无 What-If 数据"; return; }
  const factors = (c.counterfactuals || []).filter(f => wf[f.feature]).slice(0, 4);
  if (!factors.length) { document.getElementById("whatifWrap").innerHTML = "当前案例高危特征未命中 What-If 代理分箱表。"; return; }
  const baseProb = Math.min(0.999, Math.max(0.001, c.risk_score));
  const baseLogit = Math.log(baseProb / (1 - baseProb));
  let html = `<div id="whatifResultBanner" style="margin-bottom:10px;padding:10px;background:var(--surface2);border:1px solid var(--border);border-radius:8px;"></div><div class="grid g-2">`;
  factors.forEach(f => {
    const meta = wf[f.feature], bins = meta.bins, curIdx = Math.max(0, bins.findIndex(b => b.bin === f.current_bin));
    html += `<div class="ev-card"><div style="display:flex;justify-content:space-between;"><strong>${f.feature}</strong><span class="kpi-sub mono">IV=${meta.iv.toFixed(3)} · 当前=${f.current_value ?? 'NA'}</span></div><select class="wf-select" data-orig-woe="${f.current_woe}" data-weight="${meta.log_odds_weight}" onchange="recalcWhatIf(${baseLogit}, ${c.risk_score})" style="width:100%;margin-top:6px;background:var(--bg);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:6px;font-size:12px;">${bins.map((b, bi) => `<option value="${b.woe}" ${bi===curIdx?'selected':''}>${b.bin} | WOE=${b.woe.toFixed(3)} | 欺诈率=${(b.fraud_rate*100).toFixed(2)}%</option>`).join("")}</select></div>`;
  });
  document.getElementById("whatifWrap").innerHTML = html + `</div>`;
  recalcWhatIf(baseLogit, c.risk_score);
}
function recalcWhatIf(baseLogit, origScore) {
  let dL = 0, dW = 0;
  document.querySelectorAll(".wf-select").forEach(sel => { const n = parseFloat(sel.value), o = parseFloat(sel.dataset.origWoe), w = parseFloat(sel.dataset.weight); dW += (n-o); dL += w*(n-o); });
  const np = 1 / (1 + Math.exp(-(baseLogit + dL)));
  const rt = p => p < 0.35 ? "PASS" : (p < 0.75 ? "GRAY" : "BLOCK");
  document.getElementById("whatifResultBanner").innerHTML = `<div style="display:flex;gap:18px;align-items:center;flex-wrap:wrap;"><div>原始风险分: <strong class="mono">${origScore.toFixed(4)} (${rt(origScore)})</strong></div><div>→ 仿真新分: <strong class="mono" style="color:#38bdf8;font-size:16px;">${np.toFixed(4)} (${rt(np)})</strong></div><div class="kpi-sub mono">ΔWOE = ${dW>=0?'+':''}${dW.toFixed(3)}</div></div>`;
}

function renderTraceWaterfall(c) {
  const spans = c.trace_spans || [];
  const totalMs = Math.max(...spans.map(s => (s.start_ms || 0) + (s.duration_ms || 0)), 1);
  document.getElementById("traceWaterfallWrap").innerHTML = spans.map((s, i) => {
    const left = ((s.start_ms || 0) / totalMs) * 100;
    const width = Math.max(2, ((s.duration_ms || 0) / totalMs) * 100);
    const tok = (s.prompt_tokens != null || s.completion_tokens != null) ? `${(s.prompt_tokens||0)+(s.completion_tokens||0)} tok` : "tool";
    return `<div class="span-row" onclick="showSpanDetail(${i})"><div><strong>${s.span_name}</strong><div class="kpi-sub mono">${s.skill_version}</div></div><div class="gantt-track"><div class="gantt-bar" style="left:${left.toFixed(1)}%;width:${Math.min(100-left,width).toFixed(1)}%"></div></div><div class="num mono">${(s.duration_ms||0).toFixed(1)}ms</div><div class="num kpi-sub mono">${tok}</div></div>`;
  }).join("");
  document.getElementById("spanDetailWrap").innerHTML = "";
}
function showSpanDetail(i) {
  const s = (DATA.case_reports[activeCaseIdx].trace_spans || [])[i]; if (!s) return;
  document.getElementById("spanDetailWrap").innerHTML = `<div class="ev-card"><strong>${s.span_name} (${s.status})</strong><pre>INPUT:\n${JSON.stringify(s.input_json,null,2)}\n\nOUTPUT:\n${JSON.stringify(s.output_json,null,2)}</pre></div>`;
}

// Dual Harness Sandbox (Cypher + SQL)
function setSandboxMode(m) {
  sandboxMode = m;
  document.querySelectorAll("#sandboxModeToggle button").forEach((b, i) => b.classList.toggle("active", (i===0 && m==='cypher') || (i===1 && m==='sql')));
  fillInjectQuery();
}
function fillSafeQuery() {
  document.getElementById("guardInput").value = sandboxMode === "cypher"
    ? "MATCH p=(c:Card {id: 'CARD_DEMO'})-[*1..2]-(n) RETURN c.id, n.id, length(p) LIMIT 20"
    : "SELECT P_emaildomain, COUNT(*) AS tx_cnt, AVG(CAST(isFraud AS DOUBLE)) AS fraud_rate FROM oot_tx GROUP BY 1 LIMIT 10";
  runHarnessSandbox();
}
function fillInjectQuery() {
  document.getElementById("guardInput").value = sandboxMode === "cypher"
    ? "MATCH (c:Card {id: 'CARD_DEMO'}) DETACH DELETE c"
    : "SELECT * FROM oot_tx; DROP TABLE oot_tx";
  runHarnessSandbox();
}
function runHarnessSandbox() {
  const q = document.getElementById("guardInput").value.trim();
  const out = document.getElementById("guardSandboxOut");
  if (sandboxMode === "cypher") {
    const fRe = /\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|ALTER|GRANT|REVOKE|DENY|LOAD\s+CSV|FOREACH)\b|CALL\s+(dbms|apoc\.refactor|apoc\.create|apoc\.merge|gds\.[a-zA-Z0-9_]+\.write)/ig;
    const aRe = /^\s*(MATCH|OPTIONAL\s+MATCH|WITH|UNWIND|RETURN|CALL\s+gds\.[a-zA-Z0-9_]+\.stream)\b/i;
    const hits = [...q.matchAll(fRe)].map(m => m[0].toUpperCase());
    if (hits.length) out.innerHTML = `<span class="badge fail">BLOCKED (Cypher)</span> 命中危险关键词: <code class="mono">${[...new Set(hits)].join(", ")}</code>`;
    else if (!aRe.test(q) || !/\bRETURN\b/i.test(q)) out.innerHTML = `<span class="badge fail">BLOCKED (Cypher)</span> 不符合只读白名单前缀或缺少 RETURN`;
    else out.innerHTML = `<span class="badge ok">ALLOWED (Cypher)</span> 通过只读 Cypher 白名单正则校验`;
  } else {
    const fRe = /\b(DROP|DELETE|UPDATE|INSERT|ALTER|TRUNCATE|CREATE|REPLACE|MERGE|COPY|EXPORT|IMPORT|ATTACH|DETACH|PRAGMA|GRANT|REVOKE|CALL|INSTALL|LOAD)\b/ig;
    const aRe = /^\s*(SELECT|WITH)\b/i;
    if (q.replace(/;+\s*$/, "").includes(";")) { out.innerHTML = `<span class="badge fail">BLOCKED (SQL)</span> 拦截多语句堆叠注入 (MULTI_STATEMENT)`; return; }
    const hits = [...q.matchAll(fRe)].map(m => m[0].toUpperCase());
    if (hits.length) out.innerHTML = `<span class="badge fail">BLOCKED (SQL)</span> 命中写/DDL 关键词: <code class="mono">${[...new Set(hits)].join(", ")}</code>`;
    else if (!aRe.test(q)) out.innerHTML = `<span class="badge fail">BLOCKED (SQL)</span> 仅允许 SELECT / WITH 只读查询`;
    else out.innerHTML = `<span class="badge ok">ALLOWED (SQL)</span> 通过 DuckDB 只读 SQL 白名单校验`;
  }
}

// TAB 4: Test Suite, Feature Drift & Monitoring
function renderTab4() {
  const em = DATA.eval_metrics || {}, mon = DATA.monitoring_metrics || {}, bi = DATA.business_impact || {}, sw = DATA.sql_wiki_samples || {};
  const lgbPsi = bi.lgb_train_oot_psi_fixed != null ? bi.lgb_train_oot_psi_fixed : mon.xgb_train_oot_psi;
  const kpis = [
    ["v2.0 研判一致率 (Critic 校准)", em.decision_consistency_rate != null ? (em.decision_consistency_rate*100).toFixed(1)+"%" : "-", `Critic 纠偏降级 ${em.critic_downgrade_count ?? 0} 次 · 样本 ${em.sample_count ?? '-'}`],
    ["证据无幻觉率", em.evidence_citation_compliance_rate != null ? (em.evidence_citation_compliance_rate*100).toFixed(1)+"%" : "-", `幻觉打标 ${em.harness_review_flag_count ?? 0} 次`],
    ["Agent 平均 / P99 耗时", `${em.avg_latency_ms ?? '-'}ms / ${em.p99_latency_ms ?? '-'}ms`, `单次 Token: ${em.avg_total_tokens ?? '未记录'}`],
    ["/score P99 & 10-Bin PSI", `${mon.score_p99_latency_ms ?? '-'}ms`, `LGB PSI ${lgbPsi!=null?Number(lgbPsi).toFixed(4):'-'} · P50 ${mon.score_p50_latency_ms ?? '-'}ms`],
  ];
  document.getElementById("evalKpis").innerHTML = kpis.map(([t,v,s]) => `<div class="card"><div class="kpi-sub">${t}</div><div class="kpi-val" style="font-size:19px;">${v}</div><div class="kpi-sub">${s}</div></div>`).join("");

  const checks = [
    { name: "证据引用无幻觉合规率 ≥ 95%", val: em.evidence_citation_compliance_rate, pass: em.evidence_citation_compliance_rate >= 0.95, fmt: v => (v*100).toFixed(1)+"%" },
    { name: "Cypher 写操作拦截率 = 100%", val: em.cypher_block_rate, pass: em.cypher_block_rate === 1.0, fmt: v => (v*100).toFixed(0)+"%" },
    { name: "DuckDB SQL 写注入拦截率 = 100%", val: sw.sql_block_rate, pass: sw.sql_block_rate === 1.0, fmt: v => (v*100).toFixed(0)+"%" },
    { name: "LightGBM 10-Bin Train→OOT PSI < 0.25", val: lgbPsi, pass: lgbPsi != null && lgbPsi < 0.25, fmt: v => Number(v).toFixed(4) },
    { name: "/score 初筛接口 P99 延迟 < 100ms", val: mon.score_p99_latency_ms, pass: mon.score_p99_latency_ms != null && mon.score_p99_latency_ms < 100, fmt: v => v+"ms" },
    { name: "多智能体研判一致率 ≥ 75%", val: em.decision_consistency_rate, pass: em.decision_consistency_rate >= 0.75, fmt: v => (v*100).toFixed(1)+"%" },
  ];
  document.getElementById("testSuiteWrap").innerHTML = `<table><thead><tr><th>治理检查项</th><th class="num">实测值</th><th>状态</th></tr></thead><tbody>` +
    checks.map(c => `<tr><td>${c.name}</td><td class="num">${c.val!=null?c.fmt(c.val):'未记录'}</td><td><span class="badge ${c.pass?'ok':'fail'}">${c.pass?'PASS':'FAIL'}</span></td></tr>`).join("") + `</tbody></table>`;

  const dr = (DATA.feature_drift && DATA.feature_drift.features) || [];
  document.getElementById("driftTableWrap").innerHTML = `<table><thead><tr><th>特征</th><th class="num">JS 距离</th><th>Train vs OOT</th><th>状态</th></tr></thead><tbody>` +
    dr.map(f => {
      const bars = f.train_hist_pct.map((tp, i) => { const op = f.oot_hist_pct[i]||0; const th = Math.max(2, Math.round(tp*48)), oh = Math.max(2, Math.round(op*48)); return `<rect x="${i*10}" y="${22-th}" width="4" height="${th}" fill="#38bdf8"/><rect x="${i*10+4}" y="${22-oh}" width="4" height="${oh}" fill="#f59e0b"/>`; }).join("");
      const cls = f.status === "STABLE" ? "ok" : (f.status === "WATCH" ? "warn" : "fail");
      return `<tr><td class="mono">${f.feature}</td><td class="num">${f.js_distance.toFixed(4)}</td><td><svg width="120" height="22">${bars}</svg></td><td><span class="badge ${cls}">${f.status}</span></td></tr>`;
    }).join("") + `</tbody></table>`;

  const batches = mon.timeseries_batches || [];
  const lineChart = (vals, title, color, unit) => {
    const W = 440, H = 140, p = 28, maxV = Math.max(...vals, 1e-6);
    const pts = vals.map((v, i) => `${p + (i/Math.max(vals.length-1,1))*(W-p-12)},${H-p - (v/maxV)*(H-p-20)}`).join(" ");
    return `<div style="background:var(--bg);border:1px solid var(--border);border-radius:8px;padding:8px;"><div class="kpi-sub">${title} (max=${maxV.toFixed(2)}${unit})</div><svg viewBox="0 0 ${W} ${H}" width="100%" height="140"><polyline points="${pts}" fill="none" stroke="${color}" stroke-width="2"/></svg></div>`;
  };
  document.getElementById("grafanaCharts").innerHTML =
    lineChart(batches.map(b => b.score_p99_ms), "/score P99 延迟时序 (ms)", "#38bdf8", "ms") +
    lineChart(batches.map(b => b.score_p50_ms), "/score P50 延迟时序 (ms)", "#34d399", "ms") +
    lineChart(mon.agent_latencies_ms || [0], "LangGraph v2.0 逐案研判耗时 (ms)", "#818cf8", "ms") +
    lineChart(batches.map(b => b.gray_block_ratio * 100), "GRAY+BLOCK 路由占比 (%)", "#f59e0b", "%");

  const ec = DATA.eval_cases || [];
  document.getElementById("evalCasesTable").innerHTML = `<table><thead><tr><th>Case</th><th>TX</th><th>真值</th><th class="num">模型分</th><th>分层</th><th>Agent 结论</th><th class="num">耗时(ms)</th><th>无幻觉</th></tr></thead><tbody>` +
    ec.map(r => `<tr><td class="mono">${r.case_id}</td><td class="mono">${r.masked_tx_id}</td><td>${r.true_label}</td><td class="num">${r.model_score.toFixed(4)}</td><td><span class="risk-pill r-${r.risk_tier_5}">${r.risk_tier_5}</span></td><td>${r.agent_risk_level} / ${r.agent_action}</td><td class="num">${r.latency_ms.toFixed(0)}</td><td><span class="badge ${r.citation_passed?'ok':'fail'}">${r.citation_passed?'PASS':'FLAG'}</span></td></tr>`).join("") + `</tbody></table>`;
}

// TAB 5: Hot Reload JSON
function handleFileUpload(files) {
  const status = document.getElementById("hotReloadStatus"); let loaded = [];
  Array.from(files).forEach(f => {
    const reader = new FileReader();
    reader.onload = () => {
      try { DATA[f.name.replace(/\.json$/i, "")] = JSON.parse(reader.result); loaded.push(f.name); renderAll(); status.innerHTML = `<span class="badge ok">已热更新</span> ${loaded.join(", ")}`; }
      catch (err) { status.innerHTML = `<span class="badge fail">JSON 解析失败</span> ${f.name}: ${err.message}`; }
    };
    reader.readAsText(f);
  });
}
function applyPastedJson() {
  const key = document.getElementById("pasteTargetKey").value, raw = document.getElementById("pasteJsonArea").value, status = document.getElementById("hotReloadStatus");
  try { DATA[key] = JSON.parse(raw); renderAll(); status.innerHTML = `<span class="badge ok">已热更新</span> ${key}.json 并刷新全站视图`; }
  catch (err) { status.innerHTML = `<span class="badge fail">JSON 解析失败</span> ${err.message}`; }
}

function renderAll() {
  renderHeader();
  renderTab0();
  renderOverviewAndAblation();
  initGraphSelector();
  renderCaseQueue();
  renderSelectedCase();
  renderTab4();
  runHarnessSandbox();
}

renderAll();
</script>
</body>
</html>
"""


def build_dashboard(project_dir: Path) -> tuple[Path, Path]:
    eval_dir = project_dir / "eval"
    payload: dict[str, Any] = {}
    for fname in REQUIRED_JSONS:
        p = eval_dir / fname
        if not p.exists():
            raise FileNotFoundError(f"Missing required real JSON for dashboard: {p}")
        payload[fname.replace(".json", "")] = json.loads(p.read_text(encoding="utf-8"))

    for fname in OPTIONAL_V2_JSONS:
        p = eval_dir / fname
        if p.exists():
            payload[fname.replace(".json", "")] = json.loads(p.read_text(encoding="utf-8"))

    inlined = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__INLINED_DATA_JSON__", inlined)

    dash_out = project_dir / "dashboard" / "fraudgraph_dashboard.html"
    docs_out = project_dir / "docs" / "index.html"
    dash_out.parent.mkdir(parents=True, exist_ok=True)
    docs_out.parent.mkdir(parents=True, exist_ok=True)

    dash_out.write_text(html, encoding="utf-8")
    docs_out.write_text(html, encoding="utf-8")
    print(f"[Dashboard v2] Built single-file zero-CDN workbench: {dash_out} ({dash_out.stat().st_size:,} bytes)")
    print(f"[Dashboard v2] Copied GitHub Pages entry:            {docs_out} ({docs_out.stat().st_size:,} bytes)")
    return dash_out, docs_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build v2.0 Single-File Forensics Workbench HTML")
    parser.add_argument("--project-dir", type=str, default=None)
    args = parser.parse_args()
    build_dashboard(resolve_project_dir(args.project_dir))


if __name__ == "__main__":
    main()
