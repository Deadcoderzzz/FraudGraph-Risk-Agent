"""
FraudGraph-Risk-Agent - Stage 3: Fraud SOP Knowledge Base (LightRAG + Local Vector Store)

Generates 15 structured historical fraud SOP & case study documents covering:
- High-risk email domains (e.g. protonmail.com) cash-out rings
- Same-device rapid multi-card testing (carding)
- Micro-amount / fractional decimal probing attacks
- Isolated high-risk Louvain fraud communities
- Cross-border BIN/address mismatch, velocity spikes, etc.

Uses LightRAG (with DeepSeek OpenAI-compatible API via `DEEPSEEK_API_KEY`) and
local file-based vector persistence (no Docker required). Includes retry logic
and explicit error reporting (never fabricates silent fake responses).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

import httpx


SOP_DOCUMENTS: list[dict[str, str]] = [
    {
        "sop_id": "SOP-001",
        "title": "High-Risk Encrypted Email Domain Cash-Out Ring (protonmail.com / anonymous)",
        "category": "Identity & Email Risk",
        "content": (
            "SOP-001: High-Risk Encrypted Email Domain Cash-Out Ring. "
            "Pattern: Transactions associated with privacy-focused or disposable email domains "
            "(such as protonmail.com, anonymous.com, mail.com) combined with high TransactionAmt (> $200) "
            "or newly seen uid_card_addr entities exhibit 3.5x-6.0x elevated fraud rates. "
            "Graph Signature: Multiple distinct card1 BINs linked to the same P_emaildomain and addr1 cluster "
            "within a 24-hour window. "
            "Action: Route score >= 0.35 to GRAY/BLOCK; require step-up 3DS2 challenge or block card-email pair; "
            "add email-card tuple to 7-day velocity watchlist."
        ),
    },
    {
        "sop_id": "SOP-002",
        "title": "Same-Device Rapid Multi-Card Testing (Carding Burst)",
        "category": "Device & Velocity",
        "content": (
            "SOP-002: Same-Device Rapid Multi-Card Testing (Carding). "
            "Pattern: A single DeviceInfo fingerprint initiates transactions across >= 3 distinct card1 "
            "numbers within 1 hour, often accompanied by elevated C1/C13 counts and low D1 account age. "
            "Graph Signature: High device degree_centrality and PageRank connecting multiple low-history cards. "
            "Action: Immediate BLOCK on device fingerprint; trigger 2-hop risk propagation to all cards "
            "sharing the device in the last 72 hours."
        ),
    },
    {
        "sop_id": "SOP-003",
        "title": "Micro-Amount & Unusual Decimal Probing Attack",
        "category": "Amount Anomaly",
        "content": (
            "SOP-003: Micro-Amount & Unusual Decimal Probing Attack. "
            "Pattern: Fraudsters validate stolen cards using sub-$10 charges or non-standard fractional "
            "TransactionAmt_decimal values (e.g., .37, .83 instead of .00/.95/.99), followed within minutes "
            "by a high-value liquidation charge (> 3x uid_card_addr_amt_mean). "
            "Action: Flag rapid amount escalation after decimal probing; hold settlement for GRAY review."
        ),
    },
    {
        "sop_id": "SOP-004",
        "title": "Isolated High-Risk Louvain Fraud Community Syndicate",
        "category": "Graph Community",
        "content": (
            "SOP-004: Isolated High-Risk Louvain Fraud Community Syndicate. "
            "Pattern: Transaction entities belong to a Louvain community with historical train fraud rate > 8% "
            "(> 2.5x global baseline ~3.5%) and tightly coupled Card-Device-Address-Email co-occurrence edges. "
            "Graph Signature: graph_tx_max_community_fraud_rate >= 0.08 with dense internal edges. "
            "Action: Escalate to BLOCK if score >= 0.75 or GRAY with mandatory graph-analyst review; "
            "propagate community risk score to newly arriving linked cards."
        ),
    },
    {
        "sop_id": "SOP-005",
        "title": "Zero-History Entity Cold-Start High-Value Liquidation",
        "category": "Entity History",
        "content": (
            "SOP-005: Zero-History Entity Cold-Start High-Value Liquidation. "
            "Pattern: uid_card_addr_tx_cnt == 0 (unseen composite card+address+D1-anchor entity) attempting "
            "a single transaction exceeding $500 on digital goods (ProductCD in ['C', 'H', 'R']). "
            "Action: Apply strict step-up verification; block if combined with mismatched R_emaildomain."
        ),
    },
    {
        "sop_id": "SOP-006",
        "title": "Payer vs Recipient Email Domain Mismatch in Digital Goods",
        "category": "Cross-Entity Mismatch",
        "content": (
            "SOP-006: Payer vs Recipient Email Domain Mismatch. "
            "Pattern: P_emaildomain differs from R_emaildomain on ProductCD='C' or 'R' transactions, "
            "especially when R_emaildomain is a free webmail provider and card6='debit' or 'credit' shows "
            "abnormal C-series entity counts (C1, C2, C14 > 5). "
            "Action: Route to GRAY queue; inspect 2-hop email neighbors for prior chargebacks."
        ),
    },
    {
        "sop_id": "SOP-007",
        "title": "Cross-Border Card BIN and Billing Address Divergence",
        "category": "Geo & BIN Anomaly",
        "content": (
            "SOP-007: Cross-Border Card BIN and Billing Address Divergence. "
            "Pattern: card3 (issuer country proxy) indicates non-domestic issuer (card3 != 150) while addr1/addr2 "
            "is missing or inconsistent with historical card1 billing regions, often paired with ProductCD='C'. "
            "Action: Require AVS/CVV match; elevate risk weight when combined with high D-feature drift."
        ),
    },
    {
        "sop_id": "SOP-008",
        "title": "Dormant Account Sudden Reactivation Spike (High D1/D10/D15)",
        "category": "Account Takeover (ATO)",
        "content": (
            "SOP-008: Dormant Account Sudden Reactivation Spike (ATO). "
            "Pattern: Long-dormant account (high D1/D15 delta) suddenly transacts from a new DeviceType/DeviceInfo "
            "with TransactionAmt > 2.5x uid_card_addr_amt_mean. "
            "Action: Trigger ATO verification workflow; send out-of-band confirmation before clearing."
        ),
    },
    {
        "sop_id": "SOP-009",
        "title": "High-Frequency Entity Fan-Out (Abnormal C1/C2/C13/C14 Counters)",
        "category": "Velocity & Enumeration",
        "content": (
            "SOP-009: High-Frequency Entity Fan-Out. "
            "Pattern: Counting features C1, C2, C13, or C14 fall in the top high-risk OptBinning WOE tail "
            "(severe negative WOE), indicating automated bot enumeration or shared mule infrastructure. "
            "Action: Apply rate limiting per card1/addr1; block automated bursts exceeding 5 tx/10min."
        ),
    },
    {
        "sop_id": "SOP-010",
        "title": "Mobile Emulator & Outdated Browser Fingerprint Spoofing",
        "category": "Device Intelligence",
        "content": (
            "SOP-010: Mobile Emulator & Outdated Browser Spoofing. "
            "Pattern: DeviceType='mobile' with suspicious id_31 browser string or headless/rare DeviceInfo "
            "linked to multiple addr1 values in the historical entity graph. "
            "Action: Inspect device PageRank and neighbor fraud ratio; escalate to BLOCK on >= 2 linked fraud cards."
        ),
    },
    {
        "sop_id": "SOP-011",
        "title": "Address Drop-House Aggregation (Shared addr1 Across Many Cards)",
        "category": "Physical/Billing Mule",
        "content": (
            "SOP-011: Address Drop-House Aggregation. "
            "Pattern: Single addr1 node exhibits high degree_centrality and connects >= 10 unrelated card1 entities "
            "with elevated community_fraud_rate, indicating a freight-forwarder or drop-house mule address. "
            "Action: Put addr1 on enhanced due-diligence list; require manual fulfillment hold."
        ),
    },
    {
        "sop_id": "SOP-012",
        "title": "Repeat Chargeback Card1 Re-Entry Under New Email Alias",
        "category": "Repeat Offender",
        "content": (
            "SOP-012: Repeat Chargeback Card1 Re-Entry. "
            "Pattern: card1 already has confirmed historical fraud labels in train graph (node_train_fraud_rate > 15%), "
            "reappearing in OOT under a newly created P_emaildomain alias (unseen uid_card_email). "
            "Action: Immediate BLOCK via entity-level blacklist propagation."
        ),
    },
    {
        "sop_id": "SOP-013",
        "title": "Split-Ticket Structuring Below Manual Review Threshold",
        "category": "Threshold Evasion",
        "content": (
            "SOP-013: Split-Ticket Structuring. "
            "Pattern: Multiple consecutive transactions from the same uid_card_addr clustered just below round "
            "review thresholds ($100, $250, $500) with low inter-transaction intervals (small D4/D10). "
            "Action: Aggregate rolling 24h amount per uid_card_addr; trigger velocity rule on cumulative sum."
        ),
    },
    {
        "sop_id": "SOP-014",
        "title": "False-Positive Mitigation for Loyal Low-Risk Recurring Customers",
        "category": "False Positive Governance",
        "content": (
            "SOP-014: False-Positive Mitigation for Loyal Recurring Customers. "
            "Pattern: Transaction falls in GRAY zone (0.35-0.75) due to temporarily elevated amount, "
            "but uid_card_addr_tx_cnt >= 5 in train, historical community_fraud_rate < 0.04, "
            "and P_emaildomain/DeviceInfo match established clean history. "
            "Action: Downgrade to PASS with passive monitoring to protect customer experience and keep FPR <= 2%."
        ),
    },
    {
        "sop_id": "SOP-015",
        "title": "Post-Confirmation 2-Hop Graph Risk Propagation & Rule Feedback",
        "category": "Closed-Loop Feedback",
        "content": (
            "SOP-015: Post-Confirmation 2-Hop Risk Propagation. "
            "Pattern: Once an analyst or chargeback feed confirms isFraud=1, write back confirmed_fraud=True "
            "to the transaction's Card, Device, Email, and Address nodes, and propagate decayed risk_tag "
            "(hop-1 weight 0.7, hop-2 weight 0.35) across co-occurring neighbors. "
            "Action: Draft YAML/DSL hot-patch rule for immediate staging validation."
        ),
    },
]


def resolve_project_dir(explicit_dir: str | None = None) -> Path:
    if explicit_dir:
        return Path(explicit_dir).resolve()
    drive_dir = Path("/content/drive/MyDrive/FraudGraph-Risk-Agent")
    if Path("/content/drive/MyDrive").exists():
        return drive_dir
    script_parent = Path(__file__).resolve().parent
    if script_parent.name == "knowledge_base":
        return script_parent.parent
    return Path.cwd() / "FraudGraph-Risk-Agent"


def get_deepseek_api_key() -> str | None:
    key = os.environ.get("DEEPSEEK_API_KEY")
    if key:
        return key.strip()
    try:
        from google.colab import userdata  # type: ignore

        for name in ("DEEPSEEK_API_KEY", "deepseek", "DEEPSEEK"):
            try:
                val = userdata.get(name)
                if val:
                    os.environ["DEEPSEEK_API_KEY"] = val.strip()
                    return val.strip()
            except Exception:
                pass
    except Exception:
        pass
    return None


def _hash_embed_text(text: str, dim: int = 128) -> list[float]:
    """Deterministic local bag-of-trigrams/tokens embedding (unit-normalized) for local Milvus Lite / vector store."""
    vec = [0.0] * dim
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    for tok in tokens:
        h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
        vec[idx] += sign
        # Also add character 3-grams for fuzzy domain/feature matching
        for i in range(max(0, len(tok) - 2)):
            tri = tok[i : i + 3]
            h2 = int(hashlib.md5(tri.encode("utf-8")).hexdigest(), 16)
            vec[h2 % dim] += 0.35 if ((h2 >> 8) & 1) == 0 else -0.35
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _write_sop_markdown_files(kb_dir: Path) -> list[Path]:
    docs_dir = kb_dir / "sop_docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for doc in SOP_DOCUMENTS:
        p = docs_dir / f"{doc['sop_id']}.md"
        md = f"# {doc['sop_id']} — {doc['title']}\n\n- Category: {doc['category']}\n\n{doc['content']}\n"
        p.write_text(md, encoding="utf-8")
        paths.append(p)
    (kb_dir / "sop_catalog.json").write_text(
        json.dumps(SOP_DOCUMENTS, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return paths


def _index_milvus_lite(kb_dir: Path) -> dict[str, Any]:
    """Persist all 15 SOP documents into local file-based Milvus Lite (zero Docker)."""
    from pymilvus import MilvusClient

    db_path = str(kb_dir / "fraud_sop_milvus.db")
    client = MilvusClient(db_path)
    collection = "fraud_sop_kb"
    if client.has_collection(collection):
        client.drop_collection(collection)
    client.create_collection(
        collection_name=collection,
        dimension=128,
        metric_type="COSINE",
        auto_id=False,
    )
    rows = []
    for idx, doc in enumerate(SOP_DOCUMENTS, start=1):
        full_text = f"{doc['sop_id']} {doc['title']} {doc['category']} {doc['content']}"
        rows.append(
            {
                "id": idx,
                "vector": _hash_embed_text(full_text, dim=128),
                "sop_id": doc["sop_id"],
                "title": doc["title"],
                "category": doc["category"],
                "content": doc["content"],
            }
        )
    client.insert(collection_name=collection, data=rows)
    client.close()
    return {"backend": "milvus_lite", "db_path": db_path, "collection": collection, "doc_count": len(rows)}


async def _build_lightrag_index(kb_dir: Path, api_key: str) -> dict[str, Any]:
    """Initialize LightRAG with DeepSeek LLM + local embedding & index all 15 SOP documents."""
    import numpy as np
    from lightrag import LightRAG
    from lightrag.utils import EmbeddingFunc

    rag_dir = kb_dir / "lightrag_store"
    rag_dir.mkdir(parents=True, exist_ok=True)

    async def deepseek_llm_func(
        prompt: str,
        system_prompt: str | None = None,
        history_messages: list[dict[str, str]] | None = None,
        **kwargs: Any,
    ) -> str:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if history_messages:
            messages.extend(history_messages)
        messages.append({"role": "user", "content": prompt})

        last_err: Exception | None = None
        for attempt in range(3):
            try:
                async with httpx.AsyncClient(timeout=45.0) as client:
                    resp = await client.post(
                        "https://api.deepseek.com/v1/chat/completions",
                        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                        json={
                            "model": os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"),
                            "messages": messages,
                            "temperature": 0.1,
                            "max_tokens": 1024,
                        },
                    )
                    if resp.status_code == 429:
                        wait_s = 2.0 * (attempt + 1)
                        await asyncio.sleep(wait_s)
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    return str(data["choices"][0]["message"]["content"])
            except Exception as exc:
                last_err = exc
                await asyncio.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"DeepSeek API call failed after retries: {last_err}")

    async def local_embedding_func(texts: list[str]) -> np.ndarray:
        return np.array([_hash_embed_text(t, dim=128) for t in texts], dtype=np.float32)

    rag = LightRAG(
        working_dir=str(rag_dir),
        llm_model_func=deepseek_llm_func,
        embedding_func=EmbeddingFunc(embedding_dim=128, max_token_size=4096, func=local_embedding_func),
    )
    if hasattr(rag, "initialize_storages"):
        await rag.initialize_storages()

    # Batch-insert SOP corpus (combine into 3 compact batches to avoid excessive LLM rate-limit calls)
    batch_size = 5
    for start in range(0, len(SOP_DOCUMENTS), batch_size):
        chunk = "\n\n".join(
            f"[{d['sop_id']}] {d['title']} ({d['category']}): {d['content']}"
            for d in SOP_DOCUMENTS[start : start + batch_size]
        )
        await rag.ainsert(chunk)

    if hasattr(rag, "finalize_storages"):
        await rag.finalize_storages()

    return {"backend": "lightrag_hku", "working_dir": str(rag_dir), "doc_count": len(SOP_DOCUMENTS)}


def build_knowledge_base(project_dir: Path, run_lightrag: bool = True) -> dict[str, Any]:
    kb_dir = project_dir / "knowledge_base"
    kb_dir.mkdir(parents=True, exist_ok=True)

    paths = _write_sop_markdown_files(kb_dir)
    print(f"[KB] Wrote {len(paths)} structured SOP markdown files to {kb_dir / 'sop_docs'}")

    milvus_info = _index_milvus_lite(kb_dir)
    print(f"[KB] Indexed {milvus_info['doc_count']} SOP docs into Milvus Lite: {milvus_info['db_path']}")

    lightrag_info: dict[str, Any] = {"backend": "lightrag_hku", "status": "skipped"}
    api_key = get_deepseek_api_key()
    if run_lightrag:
        if not api_key:
            raise RuntimeError(
                "DEEPSEEK_API_KEY is not configured in environment or Colab Secrets (`deepseek`). "
                "Refusing to silently fabricate LightRAG index."
            )
        t0 = time.perf_counter()
        lightrag_info = asyncio.run(_build_lightrag_index(kb_dir, api_key))
        lightrag_info["status"] = "indexed"
        lightrag_info["elapsed_sec"] = round(time.perf_counter() - t0, 2)
        print(f"[KB] LightRAG indexing complete in {lightrag_info['elapsed_sec']}s: {lightrag_info['working_dir']}")

    meta = {
        "doc_count": len(SOP_DOCUMENTS),
        "milvus_lite": milvus_info,
        "lightrag": lightrag_info,
    }
    (kb_dir / "kb_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def retrieve_fraud_sop(
    query: str,
    top_k: int = 3,
    project_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """
    Retrieve top-k matching fraud SOPs from local Milvus Lite vector store
    (backed by the same 15-document LightRAG corpus).
    """
    proj = project_dir or resolve_project_dir()
    kb_dir = proj / "knowledge_base"
    db_path = kb_dir / "fraud_sop_milvus.db"
    if not db_path.exists():
        _write_sop_markdown_files(kb_dir)
        _index_milvus_lite(kb_dir)

    from pymilvus import MilvusClient

    client = MilvusClient(str(db_path))
    client.load_collection("fraud_sop_kb")
    q_vec = _hash_embed_text(query, dim=128)
    res = client.search(
        collection_name="fraud_sop_kb",
        data=[q_vec],
        limit=top_k,
        output_fields=["sop_id", "title", "category", "content"],
    )
    client.close()

    hits: list[dict[str, Any]] = []
    for item in (res[0] if res else []):
        ent = item.get("entity", {})
        hits.append(
            {
                "sop_id": ent.get("sop_id", ""),
                "title": ent.get("title", ""),
                "category": ent.get("category", ""),
                "score": round(float(item.get("distance", 0.0)), 4),
                "excerpt": str(ent.get("content", ""))[:260],
            }
        )
    return hits


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FraudGraph-Risk-Agent SOP Knowledge Base")
    parser.add_argument("--project-dir", type=str, default=None)
    parser.add_argument("--skip-lightrag", action="store_true", help="Skip LightRAG LLM graph indexing")
    args = parser.parse_args()

    proj = resolve_project_dir(args.project_dir)
    meta = build_knowledge_base(proj, run_lightrag=not args.skip_lightrag)
    sample_hits = retrieve_fraud_sop("protonmail.com high risk Louvain community carding", top_k=3, project_dir=proj)
    print("[KB] Sample retrieval hits:")
    print(json.dumps(sample_hits, indent=2, ensure_ascii=False))
    print("[KB] Meta:", json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
