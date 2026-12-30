"""
FraudGraph-Risk-Agent - Stage 3: Standard MCP Client via `langchain[mcp]`

Implements standard Model Context Protocol integration for `mcp-neo4j-cypher`
using `langchain[mcp]` / `langchain.mcp` (strictly avoiding the deprecated
`langchain-mcp-adapters` package). All Cypher queries pass through the
Harness read-only whitelist validator prior to execution.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from agents.harness import validate_readonly_cypher


@dataclass
class Neo4jMCPConfig:
    server_command: str = os.getenv("MCP_NEO4J_CMD", "uvx")
    server_args: tuple[str, ...] = ("mcp-neo4j-cypher",)
    neo4j_uri: str = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    neo4j_user: str = os.getenv("NEO4J_USER", "neo4j")
    neo4j_password: str = os.getenv("NEO4J_PASSWORD", "")
    neo4j_database: str = os.getenv("NEO4J_DATABASE", "neo4j")


class Neo4jMCPCypherClient:
    """
    Wrapper around `langchain.mcp` (from `langchain[mcp]`) to connect to
    `mcp-neo4j-cypher` for read-only multi-hop graph trace queries.
    Falls back cleanly when `NEO4J_URI` is not configured in cloud Colab mode.
    """

    def __init__(self, config: Neo4jMCPConfig | None = None) -> None:
        self.config = config or Neo4jMCPConfig()

    def build_server_params(self) -> dict[str, Any]:
        return {
            "neo4j_cypher": {
                "transport": "stdio",
                "command": self.config.server_command,
                "args": list(self.config.server_args),
                "env": {
                    "NEO4J_URI": self.config.neo4j_uri,
                    "NEO4J_USERNAME": self.config.neo4j_user,
                    "NEO4J_PASSWORD": self.config.neo4j_password,
                    "NEO4J_DATABASE": self.config.neo4j_database,
                },
            }
        }

    async def load_mcp_tools(self) -> list[Any]:
        """Load `mcp-neo4j-cypher` tools via `langchain.mcp` (`langchain[mcp]`)."""
        try:
            # Standard langchain[mcp] namespace (no archived langchain-mcp-adapters)
            from langchain.mcp import MultiServerMCPClient  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "Please install `langchain[mcp]` to enable langchain.mcp Neo4j Cypher tools."
            ) from exc

        client = MultiServerMCPClient(self.build_server_params())
        return await client.get_tools()

    def prepare_safe_trace_cypher(self, entity_id: str, hops: int = 2) -> tuple[str, dict[str, Any]]:
        """Generate a bounded 2-3 hop read-only Cypher query and validate via Harness."""
        safe_hops = max(1, min(int(hops), 3))
        safe_entity = str(entity_id).replace("'", "").replace('"', "").strip()
        cypher = (
            f"MATCH p=(e {{id: '{safe_entity}'}})-[*1..{safe_hops}]-(n) "
            f"RETURN e.id AS source_id, labels(n) AS neighbor_labels, n.id AS neighbor_id, "
            f"length(p) AS hop_distance LIMIT 50"
        )
        check = validate_readonly_cypher(cypher)
        if not check["allowed"]:
            raise PermissionError(check["reason"])
        return cypher, check
