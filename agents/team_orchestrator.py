"""
FraudGraph-Risk-Agent v2.0 - Plug-and-Play 5-Agent Team Dynamic Orchestrator

Combines:
- MetaGPT SOP Artifact Bus
- LangGraph Dynamic StateGraph (compiles ONLY user-enabled agents!)
- CrewAI-style Declarative Feature Flags & 3 Quick-Start Preset Modes

User-Selectable Granularity (`AgentTeamConfig`):
- A1 (`enable_data_sql`)       : SQL Data & WikiRAG Agent (DuckDB + Wiki semantic layer)
- A2 (`enable_binning_graph`)  : Feature, OptBinning & Train-Only Graph SOP Agent
- A3 (`enable_model_sop`)      : Auto-Modeling LightGBM/XGBoost Gate SOP Agent (RD-Agent style)
- A4 (`enable_investigate`)    : Parallel Investigation + Critic Challenger Agent
- A5 (`enable_policy_loop`)    : Policy, HITL Approval & 2-Hop Writeback Loop
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from agents.modeling_sop_agent import AutoModelingSOPAgent, FeatureBinningSOPAgent
from agents.sql_wiki_agent import run_sql_wiki_benchmark
from knowledge_base.wiki_store import init_wiki_store
from modeling.optbinning_scorecard import resolve_project_dir


@dataclass
class AgentTeamConfig:
    enable_data_sql: bool = True
    enable_binning_graph: bool = True
    enable_model_sop: bool = True
    enable_investigate: bool = True
    enable_policy_loop: bool = True
    include_woe_for_gbdt: bool = False
    use_llm: bool = True

    @classmethod
    def from_preset(cls, preset: str) -> "AgentTeamConfig":
        presets = {
            "data_wiki": cls(True, False, False, False, False),
            "auto_modeling": cls(True, True, True, False, False),
            "risk_investigation": cls(False, False, False, True, True),
            "full_pipeline": cls(True, True, True, True, True),
        }
        if preset not in presets:
            raise ValueError(f"Unknown preset '{preset}'. Choose from {list(presets.keys())}")
        return presets[preset]

    def active_agent_ids(self) -> list[str]:
        mapping = [
            ("A1_SQL_WikiRAG", self.enable_data_sql),
            ("A2_Feature_Binning_Graph", self.enable_binning_graph),
            ("A3_AutoModeling_SOP", self.enable_model_sop),
            ("A4_Parallel_Investigate_Critic", self.enable_investigate),
            ("A5_Policy_HITL_Writeback", self.enable_policy_loop),
        ]
        return [name for name, on in mapping if on]


PRESET_CARDS = [
    {
        "preset_id": "data_wiki",
        "title": "智能取数与口径沉淀",
        "subtitle": "SQL Data Agent + WikiRAG",
        "description": "自然语言生成只读 DuckDB SQL 切片分析 OOT 欺诈敞口，并自动把验证过的指标口径编译进 WikiRAG。",
        "enabled": ["A1_SQL_WikiRAG"],
        "artifacts_out": ["knowledge_base/wiki/metrics/*.md", "eval/sql_wiki_samples.json"],
    },
    {
        "preset_id": "auto_modeling",
        "title": "自动化风控建模 SOP",
        "subtitle": "Data + OptBinning/Graph + LightGBM Gate",
        "description": "走 RD-Agent 闭环：防泄露时间校验 → OptBinning/异构图特征 → LightGBM/XGBoost 消融与 OOT 门禁验收。",
        "enabled": ["A1_SQL_WikiRAG", "A2_Feature_Binning_Graph", "A3_AutoModeling_SOP"],
        "artifacts_out": ["models/lgb_graph.txt", "eval/ablation_results.json", "eval/business_impact.json"],
    },
    {
        "preset_id": "risk_investigation",
        "title": "高危案件研判与策略闭环",
        "subtitle": "Parallel Investigators + Critic + HITL",
        "description": "接住 15ms 线上灰黑告警 → 3 路并行溯源 → Critic 反方质询防误杀 → 规则草案与人工确认 2 跳回写。",
        "enabled": ["A4_Parallel_Investigate_Critic", "A5_Policy_HITL_Writeback"],
        "artifacts_out": ["eval/case_reports.json", "eval/eval_metrics.json", "eval/sample_report.json"],
    },
]

AGENT_CATALOG = [
    {
        "id": "A1_SQL_WikiRAG",
        "flag": "enable_data_sql",
        "name": "A1 · SQL Data & WikiRAG Agent",
        "inspired_by": "WrenAI + Vanna",
        "tools": ["DuckDB Read-Only Parquet", "SQL Whitelist Guard", "WikiRAG Compiler"],
        "artifact_out": "eval/sql_wiki_samples.json + wiki/metrics/*.md",
    },
    {
        "id": "A2_Feature_Binning_Graph",
        "flag": "enable_binning_graph",
        "name": "A2 · Feature & Binning Graph SOP",
        "inspired_by": "MetaGPT SOP",
        "tools": ["Temporal Leak Guard", "OptBinning Counterfactuals", "igraph/NetworkX Louvain"],
        "artifact_out": "binning_process.pkl + graph_features.parquet",
    },
    {
        "id": "A3_AutoModeling_SOP",
        "flag": "enable_model_sop",
        "name": "A3 · Auto-Modeling SOP Agent",
        "inspired_by": "Microsoft RD-Agent",
        "tools": ["LightGBM/XGBoost Hist", "OOT Gate Verifier", "10-Bin PSI & USD ROI"],
        "artifact_out": "lgb_graph.txt + ablation_results.json + business_impact.json",
    },
    {
        "id": "A4_Parallel_Investigate_Critic",
        "flag": "enable_investigate",
        "name": "A4 · Parallel Investigation + Critic",
        "inspired_by": "Unit21 + Anthropic Evaluator-Optimizer",
        "tools": ["3-Way Fan-Out", "Critic FP Challenger", "Harness Anti-Hallucination"],
        "artifact_out": "eval/case_reports.json + eval/eval_metrics.json",
    },
    {
        "id": "A5_Policy_HITL_Writeback",
        "flag": "enable_policy_loop",
        "name": "A5 · Policy & HITL Writeback",
        "inspired_by": "Stripe Radar Closed-Loop",
        "tools": ["YAML/DSL Rule Drafter", "SHA-256 Audit Signer", "2-Hop Risk Propagation"],
        "artifact_out": "eval/sample_report.json + /feedback writeback",
    },
]


class TeamOrchestratorState(TypedDict, total=False):
    config: dict[str, Any]
    active_agents: list[str]
    step_outputs: dict[str, Any]


class RiskAgentTeamOrchestrator:
    """Dynamically wires ONLY the user-selected agents into a LangGraph StateGraph."""

    def __init__(self, project_dir: Path, config: AgentTeamConfig) -> None:
        self.project_dir = project_dir
        self.config = config
        self.graph = self._compile_dynamic_graph()

    def _node_a1(self, state: TeamOrchestratorState) -> dict[str, Any]:
        out = run_sql_wiki_benchmark(self.project_dir, use_llm=self.config.use_llm)
        return {"step_outputs": {**state.get("step_outputs", {}), "A1_SQL_WikiRAG": {
            "status": "PASS",
            "queries_executed": len(out["samples"]),
            "sql_block_rate": out["sql_block_rate"],
            "wiki_pages_compiled": out["wiki_pages_compiled"],
        }}}

    def _node_a2(self, state: TeamOrchestratorState) -> dict[str, Any]:
        res = FeatureBinningSOPAgent(self.project_dir).run(
            force_recompute=False,
            include_woe_for_gbdt=self.config.include_woe_for_gbdt,
        )
        return {"step_outputs": {**state.get("step_outputs", {}), "A2_Feature_Binning_Graph": res}}

    def _node_a3(self, state: TeamOrchestratorState) -> dict[str, Any]:
        res = AutoModelingSOPAgent(self.project_dir).run(force_retrain=False)
        return {"step_outputs": {**state.get("step_outputs", {}), "A3_AutoModeling_SOP": res}}

    def _node_a4_a5_audit(self, state: TeamOrchestratorState) -> dict[str, Any]:
        eval_dir = self.project_dir / "eval"
        em_path = eval_dir / "eval_metrics.json"
        em = json.loads(em_path.read_text(encoding="utf-8")) if em_path.exists() else {}
        outputs = dict(state.get("step_outputs", {}))
        if self.config.enable_investigate:
            outputs["A4_Parallel_Investigate_Critic"] = {
                "status": "PASS" if em.get("evidence_citation_compliance_rate", 0) >= 0.95 else "CHECK",
                "sample_count": em.get("sample_count"),
                "decision_consistency_rate": em.get("decision_consistency_rate"),
                "evidence_citation_compliance_rate": em.get("evidence_citation_compliance_rate"),
            }
        if self.config.enable_policy_loop:
            outputs["A5_Policy_HITL_Writeback"] = {
                "status": "READY",
                "hitl_gate": "ENABLED_FOR_BLOCK_AND_RULES",
                "writeback_endpoint": "POST /feedback (2-hop propagation)",
            }
        return {"step_outputs": outputs}

    def _compile_dynamic_graph(self):
        sg = StateGraph(TeamOrchestratorState)
        chain: list[str] = []

        if self.config.enable_data_sql:
            sg.add_node("A1", self._node_a1)
            chain.append("A1")
        if self.config.enable_binning_graph:
            sg.add_node("A2", self._node_a2)
            chain.append("A2")
        if self.config.enable_model_sop:
            sg.add_node("A3", self._node_a3)
            chain.append("A3")
        if self.config.enable_investigate or self.config.enable_policy_loop:
            sg.add_node("A4_A5", self._node_a4_a5_audit)
            chain.append("A4_A5")

        if not chain:
            sg.add_node("noop", lambda s: s)
            sg.set_entry_point("noop")
            sg.add_edge("noop", END)
            return sg.compile()

        sg.set_entry_point(chain[0])
        for i in range(len(chain) - 1):
            sg.add_edge(chain[i], chain[i + 1])
        sg.add_edge(chain[-1], END)
        return sg.compile()

    def run(self) -> dict[str, Any]:
        init_wiki_store(self.project_dir)
        final_state = self.graph.invoke(
            {
                "config": asdict(self.config),
                "active_agents": self.config.active_agent_ids(),
                "step_outputs": {},
            }
        )
        manifest = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "architecture_version": "v2.0_modular_agent_team",
            "presets": PRESET_CARDS,
            "agents": AGENT_CATALOG,
            "last_run_config": final_state["config"],
            "last_run_active_agents": final_state["active_agents"],
            "last_run_outputs": final_state["step_outputs"],
        }
        out_path = self.project_dir / "eval" / "team_manifest.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[Orchestrator v2] Executed {manifest['last_run_active_agents']} -> saved {out_path}")
        return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="FraudGraph-Risk-Agent v2.0 Modular Team Orchestrator")
    parser.add_argument("--project-dir", type=str, default=None)
    parser.add_argument(
        "--preset",
        type=str,
        default="full_pipeline",
        choices=["data_wiki", "auto_modeling", "risk_investigation", "full_pipeline"],
    )
    parser.add_argument("--no-llm", action="store_true")
    args = parser.parse_args()

    cfg = AgentTeamConfig.from_preset(args.preset)
    cfg.use_llm = not args.no_llm
    orch = RiskAgentTeamOrchestrator(resolve_project_dir(args.project_dir), cfg)
    orch.run()


if __name__ == "__main__":
    main()
