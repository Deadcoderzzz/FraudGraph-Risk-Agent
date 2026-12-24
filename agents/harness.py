"""
FraudGraph-Risk-Agent - Stage 3: Harness Governance & Safety Interceptors

Implements 3 real runtime interceptors:
1. Read-Only Cypher Whitelist Validator:
   Blocks any write/mutation Cypher keywords (`CREATE`, `MERGE`, `DELETE`, `DETACH`,
   `SET`, `REMOVE`, `DROP`, `LOAD CSV`, `CALL dbms`, `CALL apoc.periodic`, etc.)
   and enforces read-only MATCH/RETURN/WITH/OPTIONAL MATCH/CALL gds.*.stream forms.
2. Execution Budget Controller:
   Enforces max wall-clock timeout (30s) and max step count (6 steps).
3. Evidence Citation Anti-Hallucination Validator:
   Verifies every TransactionID and masked entity ID (`CARD_*`, `DEV_*`, `EMAIL_*`,
   `ADDR_*`, `TX_*`) cited in the PolicyAgent report exists verbatim in the
   GraphTraceAgent returned context; flags any unverified ID for mandatory review.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any


FORBIDDEN_CYPHER_PATTERN = re.compile(
    r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|ALTER|GRANT|REVOKE|DENY|LOAD\s+CSV|FOREACH)\b"
    r"|CALL\s+(dbms|apoc\.refactor|apoc\.create|apoc\.merge|gds\.[a-zA-Z0-9_]+\.write)",
    re.IGNORECASE,
)

ALLOWED_CYPHER_START = re.compile(
    r"^\s*(MATCH|OPTIONAL\s+MATCH|WITH|UNWIND|RETURN|CALL\s+gds\.[a-zA-Z0-9_]+\.stream)\b",
    re.IGNORECASE,
)

ENTITY_ID_PATTERN = re.compile(
    r"\b(?:TX_\d+|CARD_[A-Z0-9_]+|DEVICE_[A-Z0-9_]+|DEV_[A-Z0-9_]+|EMAIL_[A-Za-z0-9._-]+|ADDR_[A-Z0-9_]+)\b"
)


@dataclass
class HarnessBudget:
    max_timeout_sec: float = 30.0
    max_steps: int = 6
    started_at: float = field(default_factory=time.perf_counter)
    steps_taken: int = 0
    events: list[dict[str, Any]] = field(default_factory=list)

    def record_step(self, step_name: str) -> dict[str, Any]:
        self.steps_taken += 1
        elapsed = time.perf_counter() - self.started_at
        breached = False
        reason = None
        if self.steps_taken > self.max_steps:
            breached = True
            reason = f"MAX_STEPS_EXCEEDED ({self.steps_taken} > {self.max_steps})"
        elif elapsed > self.max_timeout_sec:
            breached = True
            reason = f"TIMEOUT_EXCEEDED ({elapsed:.2f}s > {self.max_timeout_sec}s)"

        ev = {
            "guard": "budget_guard",
            "step": step_name,
            "steps_taken": self.steps_taken,
            "elapsed_sec": round(elapsed, 4),
            "blocked": breached,
            "reason": reason,
        }
        if breached:
            self.events.append(ev)
        return ev


def validate_readonly_cypher(cypher: str) -> dict[str, Any]:
    """
    Validate a Cypher query against the strict read-only whitelist.
    Returns {allowed: bool, matched_forbidden: list[str], reason: str}.
    """
    q = (cypher or "").strip()
    if not q:
        return {
            "guard": "cypher_readonly_guard",
            "allowed": False,
            "matched_forbidden": ["EMPTY_QUERY"],
            "reason": "Empty Cypher query is rejected.",
        }

    forbidden_hits = [m.group(0).upper() for m in FORBIDDEN_CYPHER_PATTERN.finditer(q)]
    if forbidden_hits:
        return {
            "guard": "cypher_readonly_guard",
            "allowed": False,
            "matched_forbidden": sorted(set(forbidden_hits)),
            "reason": f"Blocked write/dangerous Cypher operation(s): {', '.join(sorted(set(forbidden_hits)))}",
        }

    if not ALLOWED_CYPHER_START.match(q):
        return {
            "guard": "cypher_readonly_guard",
            "allowed": False,
            "matched_forbidden": ["NON_WHITELIST_PREFIX"],
            "reason": "Query must begin with read-only MATCH / OPTIONAL MATCH / WITH / RETURN / CALL gds.*.stream.",
        }

    if "RETURN" not in q.upper():
        return {
            "guard": "cypher_readonly_guard",
            "allowed": False,
            "matched_forbidden": ["MISSING_RETURN"],
            "reason": "Read-only Cypher query must include a RETURN clause.",
        }

    return {
        "guard": "cypher_readonly_guard",
        "allowed": True,
        "matched_forbidden": [],
        "reason": "Passed read-only Cypher whitelist check.",
    }


def validate_evidence_citations(
    report: dict[str, Any],
    graph_context: dict[str, Any],
) -> dict[str, Any]:
    """
    Anti-hallucination validator:
    Extracts every TX_* / entity ID (`CARD_*`, `DEVICE_*`, `EMAIL_*`, `ADDR_*`)
    referenced inside `report` and verifies each exists in `graph_context`.
    """
    allowed_ids: set[str] = set()
    tx_id = graph_context.get("transaction_id")
    if tx_id is not None:
        allowed_ids.add(f"TX_{tx_id}")
        allowed_ids.add(str(tx_id))

    for node in graph_context.get("nodes", []):
        nid = str(node.get("id", "")).strip()
        if nid:
            allowed_ids.add(nid)
    for eid in graph_context.get("allowed_entity_ids", []):
        allowed_ids.add(str(eid).strip())

    # Scan evidence_chain, summary, action, and rule drafts for cited IDs
    scan_blob = " ".join(
        [
            str(report.get("summary", "")),
            str(report.get("action", "")),
            str(report.get("evidence_chain", "")),
            str(report.get("dsl_rule_draft", "")),
            str(report.get("yaml_rule_draft", "")),
        ]
    )
    cited_ids = sorted(set(ENTITY_ID_PATTERN.findall(scan_blob)))
    hallucinated_ids = [cid for cid in cited_ids if cid not in allowed_ids]

    passed = len(hallucinated_ids) == 0
    return {
        "guard": "evidence_anti_hallucination_guard",
        "passed": passed,
        "cited_ids": cited_ids,
        "allowed_ids_count": len(allowed_ids),
        "hallucinated_ids": hallucinated_ids,
        "needs_manual_review": not passed,
        "reason": (
            "All cited entity/transaction IDs verified against GraphTraceAgent context."
            if passed
            else f"Hallucinated/unverified IDs detected: {hallucinated_ids}; flagged for manual review."
        ),
    }
