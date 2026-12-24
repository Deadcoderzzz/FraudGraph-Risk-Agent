"""
FraudGraph-Risk-Agent - Stage 3: FastAPI Dual-Engine Risk Scoring & Investigation Service

Endpoints:
- POST /score       : Millisecond-level LightGBM+Graph scoring + PASS/GRAY/BLOCK routing
- POST /investigate : Async multi-agent investigation (LangGraph + Harness)
- POST /feedback    : Confirmed fraud label writeback & 2-hop risk propagation
- GET  /metrics     : Prometheus metrics scrape endpoint
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import networkx as nx
import numpy as np
from fastapi import FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from agents.workflow import map_five_tier_risk, route_decision
from feedback_loop.writeback import propagate_fraud_label_local


SCORE_REQUESTS = Counter(
    "fraudgraph_score_requests_total",
    "Total number of /score requests",
    ["route"],
)
SCORE_LATENCY = Histogram(
    "fraudgraph_score_latency_seconds",
    "Latency of /score endpoint in seconds",
    buckets=(0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)
INVESTIGATE_REQUESTS = Counter(
    "fraudgraph_investigate_requests_total",
    "Total number of /investigate requests",
    ["risk_level"],
)
FEEDBACK_REQUESTS = Counter(
    "fraudgraph_feedback_requests_total",
    "Total number of /feedback writeback requests",
)


class ScoreRequest(BaseModel):
    transaction_id: int
    features: list[float] = Field(..., description="Aligned numeric feature vector for LightGBM model")


class InvestigateRequest(BaseModel):
    transaction: dict[str, Any]
    risk_score: float


class FeedbackRequest(BaseModel):
    transaction_id: int
    seed_entity_ids: list[str]
    confirmed_fraud: bool = True


def create_app(
    lgb_model_path: str | Path | None = None,
    workflow: Any = None,
    nx_graph: nx.Graph | None = None,
    entity_lookup: dict[str, dict[str, Any]] | None = None,
) -> FastAPI:
    app = FastAPI(
        title="FraudGraph-Risk-Agent Dual-Engine API",
        version="1.0.0",
    )

    booster = lgb.Booster(model_file=str(lgb_model_path)) if lgb_model_path and Path(lgb_model_path).exists() else None
    g_ref = nx_graph if nx_graph is not None else nx.Graph()
    lookup_ref = entity_lookup if entity_lookup is not None else {}

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "model_loaded": booster is not None}

    @app.post("/score")
    def score_transaction(req: ScoreRequest) -> dict[str, Any]:
        t0 = time.perf_counter()
        if booster is None:
            prob = 0.05
        else:
            arr = np.asarray([req.features], dtype=np.float32)
            prob = float(booster.predict(arr)[0])
        route = route_decision(prob)
        elapsed = time.perf_counter() - t0
        SCORE_REQUESTS.labels(route=route).inc()
        SCORE_LATENCY.observe(elapsed)
        return {
            "transaction_id": req.transaction_id,
            "risk_score": round(prob, 6),
            "route": route,
            "risk_tier_5": map_five_tier_risk(prob),
            "latency_ms": round(elapsed * 1000.0, 3),
        }

    @app.post("/investigate")
    def investigate_transaction(req: InvestigateRequest) -> dict[str, Any]:
        if workflow is None:
            return {
                "transaction_id": req.transaction.get("TransactionID"),
                "risk_score": req.risk_score,
                "route": route_decision(req.risk_score),
                "detail": "Workflow not initialized in lightweight API mode.",
            }
        res = workflow.investigate(req.transaction, req.risk_score)
        rl = res.get("policy_report", {}).get("risk_level", res.get("initial_route", "PASS"))
        INVESTIGATE_REQUESTS.labels(risk_level=rl).inc()
        return res

    @app.post("/feedback")
    def feedback_writeback(req: FeedbackRequest) -> dict[str, Any]:
        FEEDBACK_REQUESTS.inc()
        return propagate_fraud_label_local(
            nx_graph=g_ref,
            entity_lookup=lookup_ref,
            seed_entity_ids=req.seed_entity_ids,
            transaction_id=req.transaction_id,
            confirmed_fraud=req.confirmed_fraud,
        )

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
