"""
FraudGraph-Risk-Agent - Production Neo4j GDS Feature Pipeline (Reusable Component)

Enterprise production counterpart to in-memory `modeling/graph_features.py`.
Runs PageRank, Louvain community detection, and FastRP embeddings inside Neo4j
Graph Data Science (GDS) over Card / Device / Email / Address co-occurrence graphs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from neo4j import GraphDatabase


@dataclass
class Neo4jGDSConfig:
    uri: str = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user: str = os.getenv("NEO4J_USER", "neo4j")
    password: str = os.getenv("NEO4J_PASSWORD", "password")
    database: str = os.getenv("NEO4J_DATABASE", "neo4j")
    graph_name: str = "fraud_entity_cooccurrence_train"


class Neo4jGDSFeatureExtractor:
    """Orchestrates Neo4j GDS projection + PageRank + Louvain + FastRP."""

    def __init__(self, config: Neo4jGDSConfig | None = None) -> None:
        self.config = config or Neo4jGDSConfig()
        self.driver = GraphDatabase.driver(
            self.config.uri,
            auth=(self.config.user, self.config.password),
        )

    def close(self) -> None:
        self.driver.close()

    def _run(self, query: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        with self.driver.session(database=self.config.database) as session:
            result = session.run(query, params or {})
            return [record.data() for record in result]

    def project_train_graph(self) -> dict[str, Any]:
        """Drop existing projection if present and project train-only entity graph."""
        self._run(
            """
            CALL gds.graph.exists($graph_name) YIELD exists
            WITH exists WHERE exists
            CALL gds.graph.drop($graph_name) YIELD graphName
            RETURN graphName
            """,
            {"graph_name": self.config.graph_name},
        )
        rows = self._run(
            """
            CALL gds.graph.project(
                $graph_name,
                ['Card', 'Device', 'Email', 'Address'],
                {
                    CO_OCCURRED_IN_TRAIN: {
                        orientation: 'UNDIRECTED',
                        properties: ['weight']
                    }
                }
            )
            YIELD graphName, nodeCount, relationshipCount
            RETURN graphName, nodeCount, relationshipCount
            """,
            {"graph_name": self.config.graph_name},
        )
        return rows[0] if rows else {}

    def compute_pagerank(self, max_iterations: int = 20, damping_factor: float = 0.85) -> dict[str, Any]:
        rows = self._run(
            """
            CALL gds.pageRank.write($graph_name, {
                maxIterations: $max_iter,
                dampingFactor: $damping,
                relationshipWeightProperty: 'weight',
                writeProperty: 'gds_pagerank'
            })
            YIELD nodePropertiesWritten, ranIterations
            RETURN nodePropertiesWritten, ranIterations
            """,
            {
                "graph_name": self.config.graph_name,
                "max_iter": max_iterations,
                "damping": damping_factor,
            },
        )
        return rows[0] if rows else {}

    def compute_louvain(self) -> dict[str, Any]:
        rows = self._run(
            """
            CALL gds.louvain.write($graph_name, {
                relationshipWeightProperty: 'weight',
                writeProperty: 'gds_louvain_community'
            })
            YIELD communityCount, modularity, nodePropertiesWritten
            RETURN communityCount, modularity, nodePropertiesWritten
            """,
            {"graph_name": self.config.graph_name},
        )
        return rows[0] if rows else {}

    def compute_fastrp(self, embedding_dim: int = 32) -> dict[str, Any]:
        rows = self._run(
            """
            CALL gds.fastRP.write($graph_name, {
                embeddingDimension: $dim,
                relationshipWeightProperty: 'weight',
                randomSeed: 42,
                writeProperty: 'gds_fastrp_emb'
            })
            YIELD nodePropertiesWritten
            RETURN nodePropertiesWritten
            """,
            {"graph_name": self.config.graph_name, "dim": embedding_dim},
        )
        return rows[0] if rows else {}

    def run_all(self, embedding_dim: int = 32) -> dict[str, Any]:
        proj = self.project_train_graph()
        pr = self.compute_pagerank()
        lv = self.compute_louvain()
        frp = self.compute_fastrp(embedding_dim=embedding_dim)
        return {"projection": proj, "pagerank": pr, "louvain": lv, "fastrp": frp}
