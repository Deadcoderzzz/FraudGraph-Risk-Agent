"""
FraudGraph-Risk-Agent - Stage 3: Confirmed Fraud Label Writeback & 2-Hop Risk Propagation

Writes confirmed fraud labels back to the entity graph and propagates decayed
risk tags across 2-hop co-occurring neighbors (hop-1: +0.35, hop-2: +0.15).
Supports in-memory local NetworkX graph by default and automatically syncs to
Neo4j when `NEO4J_URI` is configured.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any

import networkx as nx


def propagate_fraud_label_local(
    nx_graph: nx.Graph,
    entity_lookup: dict[str, dict[str, Any]],
    seed_entity_ids: list[str],
    transaction_id: int,
    confirmed_fraud: bool = True,
    hop1_delta: float = 0.35,
    hop2_delta: float = 0.15,
) -> dict[str, Any]:
    """
    Write confirmed fraud label onto seed entity nodes and propagate decayed
    risk scores to 1-hop and 2-hop neighbors in the local entity graph.
    """
    ts = datetime.now(timezone.utc).isoformat()
    affected: list[dict[str, Any]] = []

    if not confirmed_fraud:
        return {
            "transaction_id": transaction_id,
            "confirmed_fraud": False,
            "timestamp_utc": ts,
            "affected_count": 0,
            "affected_nodes": [],
        }

    hop_updates: dict[str, tuple[int, float]] = {}
    for seed in seed_entity_ids:
        hop_updates[seed] = (0, 1.0)
        if seed in nx_graph:
            lengths = nx.single_source_shortest_path_length(nx_graph, seed, cutoff=2)
            for nbr, dist in lengths.items():
                if dist == 1:
                    prev = hop_updates.get(nbr)
                    if prev is None or prev[0] > 1:
                        hop_updates[nbr] = (1, hop1_delta)
                elif dist == 2:
                    prev = hop_updates.get(nbr)
                    if prev is None:
                        hop_updates[nbr] = (2, hop2_delta)

    for node_id, (hop, delta) in hop_updates.items():
        info = entity_lookup.setdefault(
            node_id,
            {
                "node_type": node_id.split(":", 1)[0] if ":" in node_id else "entity",
                "node_train_fraud_rate": 0.0,
                "community_fraud_rate": 0.0,
            },
        )
        old_risk = float(info.get("propagated_risk_score", info.get("node_train_fraud_rate", 0.0)))
        new_risk = 1.0 if hop == 0 else min(0.99, round(old_risk + delta, 4))
        info["propagated_risk_score"] = new_risk
        info["confirmed_fraud_link"] = True
        info["last_writeback_tx"] = int(transaction_id)
        info["last_writeback_utc"] = ts
        affected.append(
            {
                "node_id": node_id,
                "hop": hop,
                "old_risk": round(old_risk, 4),
                "new_risk": new_risk,
            }
        )

    neo4j_synced = False
    if os.getenv("NEO4J_URI") and os.getenv("NEO4J_PASSWORD"):
        neo4j_synced = _sync_writeback_to_neo4j(seed_entity_ids, transaction_id, hop1_delta, hop2_delta)

    return {
        "transaction_id": int(transaction_id),
        "confirmed_fraud": True,
        "timestamp_utc": ts,
        "neo4j_synced": neo4j_synced,
        "affected_count": len(affected),
        "affected_nodes": affected[:50],
    }


def _sync_writeback_to_neo4j(
    seed_entity_ids: list[str],
    transaction_id: int,
    hop1_delta: float,
    hop2_delta: float,
) -> bool:
    """Optional Neo4j writeback when NEO4J_URI is configured in production."""
    from neo4j import GraphDatabase

    driver = GraphDatabase.driver(
        os.environ["NEO4J_URI"],
        auth=(os.getenv("NEO4J_USER", "neo4j"), os.environ["NEO4J_PASSWORD"]),
    )
    try:
        with driver.session(database=os.getenv("NEO4J_DATABASE", "neo4j")) as session:
            session.run(
                """
                UNWIND $seeds AS sid
                MATCH (s {id: sid})
                SET s.confirmed_fraud = true, s.last_writeback_tx = $tx_id, s.propagated_risk_score = 1.0
                WITH s
                OPTIONAL MATCH (s)-[r1]-(n1)
                SET n1.propagated_risk_score = CASE
                    WHEN coalesce(n1.propagated_risk_score, 0.0) + $h1 > 0.99 THEN 0.99
                    ELSE coalesce(n1.propagated_risk_score, 0.0) + $h1 END
                WITH n1
                OPTIONAL MATCH (n1)-[r2]-(n2)
                SET n2.propagated_risk_score = CASE
                    WHEN coalesce(n2.propagated_risk_score, 0.0) + $h2 > 0.99 THEN 0.99
                    ELSE coalesce(n2.propagated_risk_score, 0.0) + $h2 END
                """,
                {
                    "seeds": seed_entity_ids,
                    "tx_id": int(transaction_id),
                    "h1": float(hop1_delta),
                    "h2": float(hop2_delta),
                },
            )
        return True
    finally:
        driver.close()
