"""
FraudGraph-Risk-Agent v2.0 - Unified WikiRAG Knowledge Store (Replaces Redundant LightRAG)

Inspired by WrenAI (Semantic Layer) + Karpathy/Wiki-Ingest structured knowledge bases:
- Stores structured Markdown artifacts under `knowledge_base/wiki/`:
  * `wiki/schema/ieee_cis_semantic_layer.md` (table schemas, column meanings, anti-leakage rules)
  * `wiki/sops/SOP-001.md .. SOP-015.md` (historical black-market fraud SOPs & FP exemptions)
  * `wiki/metrics/*.md` (auto-compiled validated SQL queries & business KPI definitions from SQL Data Agent)
  * `wiki/false_positives/*.md` (auto-recorded HITL false-positive overrides to calibrate Critic Agent)
  * `wiki/index.md` (auto-maintained catalog)
- Provides fast local retrieval via Milvus Lite (zero Docker, properly calling `load_collection`)
  with deterministic cosine fallback when Milvus is unavailable.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from knowledge_base.build_kb import SOP_DOCUMENTS, _hash_embed_text, resolve_project_dir


SEMANTIC_LAYER_MD = """# IEEE-CIS Fraud Risk Semantic Layer (DuckDB Parquet Views)

## Available Read-Only Views
1. `train_tx` (`data/processed/train.parquet`): First 70% chronological transactions (`TransactionDT` ascending). Used ONLY for training, UID aggregation, OptBinning fit, and graph construction.
2. `val_tx` (`data/processed/val.parquet`): Middle 15% chronological transactions. Used ONLY for early stopping and threshold tuning.
3. `oot_tx` (`data/processed/oot.parquet`): Final 15% out-of-time transactions (88,581 rows). Strict evaluation benchmark.
4. `graph_feat` (`data/processed/graph_features.parquet`): Train-only heterogeneous entity graph features (`TransactionID`, `split`, `graph_card_degree_centrality`, `graph_card_pagerank`, `graph_tx_max_community_fraud_rate`, `graph_tx_max_community_size`).

## Canonical Business Metric Definitions
- **Fraud Rate**: `AVG(CAST(isFraud AS DOUBLE))`
- **Total GMV (USD)**: `SUM(TransactionAmt)`
- **Total Fraud Exposure (USD)**: `SUM(CASE WHEN isFraud = 1 THEN TransactionAmt ELSE 0 END)`
- **High-Risk Email Cohort**: `P_emaildomain IN ('protonmail.com', 'mail.com', 'anonymous.com', 'outlook.es')`
- **Cold-Start Entity**: `uid_card_addr_tx_cnt = 0` (entity never seen in historical `train_tx`)
- **High-Risk Graph Community**: `graph_tx_max_community_fraud_rate >= 0.08`

## Strict Governance Rules
- Only read-only `SELECT` / `WITH` queries are allowed.
- Never join future `oot_tx` labels back into `train_tx` statistics.
"""


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:48] or hashlib.md5(text.encode("utf-8")).hexdigest()[:10]


def _rebuild_index_and_vectors(wiki_dir: Path) -> dict[str, Any]:
    """Scan all markdown pages under wiki/, rebuild index.md, and refresh local index."""
    pages: list[dict[str, str]] = []
    for sub in ("schema", "sops", "metrics", "false_positives"):
        d = wiki_dir / sub
        d.mkdir(parents=True, exist_ok=True)
        for md_file in sorted(d.glob("*.md")):
            text = md_file.read_text(encoding="utf-8")
            first_line = text.splitlines()[0].lstrip("# ").strip() if text.splitlines() else md_file.stem
            pages.append(
                {
                    "doc_id": f"{sub}/{md_file.stem}",
                    "category": sub,
                    "title": first_line,
                    "rel_path": f"{sub}/{md_file.name}",
                    "content": text,
                }
            )

    # Write wiki/index.md
    idx_lines = [
        "# FraudGraph WikiRAG Index",
        "",
        f"- Updated UTC: `{datetime.now(timezone.utc).isoformat()}`",
        f"- Total Structured Pages: **{len(pages)}**",
        "",
    ]
    for sub in ("schema", "sops", "metrics", "false_positives"):
        sub_pages = [p for p in pages if p["category"] == sub]
        idx_lines.append(f"## {sub.upper()} ({len(sub_pages)})")
        for p in sub_pages:
            idx_lines.append(f"- `{p['doc_id']}`: {p['title']}")
        idx_lines.append("")
    (wiki_dir / "index.md").write_text("\n".join(idx_lines), encoding="utf-8")

    # Persist lightweight JSON catalog + optional Milvus Lite index
    catalog_path = wiki_dir / "wiki_catalog.json"
    catalog_path.write_text(json.dumps(pages, indent=2, ensure_ascii=False), encoding="utf-8")

    milvus_indexed = False
    db_path = wiki_dir.parent / "wiki_milvus.db"
    try:
        from pymilvus import MilvusClient

        client = MilvusClient(str(db_path))
        col = "fraud_wiki_kb"
        if client.has_collection(col):
            client.drop_collection(col)
        client.create_collection(collection_name=col, dimension=128, metric_type="COSINE", auto_id=False)
        rows = [
            {
                "id": i,
                "vector": _hash_embed_text(f"{p['doc_id']} {p['title']} {p['content']}", dim=128),
                "doc_id": p["doc_id"],
                "category": p["category"],
                "title": p["title"],
                "content": p["content"][:1800],
            }
            for i, p in enumerate(pages, start=1)
        ]
        if rows:
            client.insert(collection_name=col, data=rows)
        client.close()
        milvus_indexed = True
    except Exception:
        milvus_indexed = False

    return {
        "wiki_dir": str(wiki_dir),
        "total_pages": len(pages),
        "categories": {
            sub: sum(1 for p in pages if p["category"] == sub)
            for sub in ("schema", "sops", "metrics", "false_positives")
        },
        "milvus_lite_indexed": milvus_indexed,
    }


def init_wiki_store(project_dir: Path | None = None, force: bool = False) -> dict[str, Any]:
    """Initialize unified WikiRAG store with semantic layer & 15 fraud SOPs (idempotent unless force=True)."""
    proj = project_dir or resolve_project_dir()
    wiki_dir = proj / "knowledge_base" / "wiki"
    catalog_path = wiki_dir / "wiki_catalog.json"
    meta_path = proj / "knowledge_base" / "wiki_meta.json"
    schema_path = wiki_dir / "schema" / "ieee_cis_semantic_layer.md"

    if (
        not force
        and catalog_path.exists()
        and schema_path.exists()
        and len(list((wiki_dir / "sops").glob("*.md"))) >= len(SOP_DOCUMENTS)
    ):
        if meta_path.exists():
            try:
                return json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        pages = json.loads(catalog_path.read_text(encoding="utf-8"))
        return {
            "wiki_dir": str(wiki_dir),
            "total_pages": len(pages),
            "categories": {
                sub: sum(1 for p in pages if p.get("category") == sub)
                for sub in ("schema", "sops", "metrics", "false_positives")
            },
            "milvus_lite_indexed": (proj / "knowledge_base" / "wiki_milvus.db").exists(),
        }

    for sub in ("schema", "sops", "metrics", "false_positives"):
        (wiki_dir / sub).mkdir(parents=True, exist_ok=True)

    schema_path.write_text(SEMANTIC_LAYER_MD, encoding="utf-8")
    for doc in SOP_DOCUMENTS:
        p = wiki_dir / "sops" / f"{doc['sop_id']}.md"
        p.write_text(
            f"# {doc['sop_id']} — {doc['title']}\n\n"
            f"- Category: {doc['category']}\n\n"
            f"{doc['content']}\n",
            encoding="utf-8",
        )

    meta = _rebuild_index_and_vectors(wiki_dir)
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return meta


def ingest_sql_finding_to_wiki(
    title: str,
    question: str,
    sql: str,
    metric_definition: str,
    result_preview: Any,
    project_dir: Path | None = None,
) -> dict[str, Any]:
    """Compile a validated SQL query + business definition into `wiki/metrics/`."""
    proj = project_dir or resolve_project_dir()
    wiki_dir = proj / "knowledge_base" / "wiki"
    if not (wiki_dir / "schema" / "ieee_cis_semantic_layer.md").exists():
        init_wiki_store(proj)

    slug = _slugify(title)
    md_path = wiki_dir / "metrics" / f"{slug}.md"
    now_iso = datetime.now(timezone.utc).isoformat()
    md = (
        f"# {title}\n\n"
        f"- Compiled UTC: `{now_iso}`\n"
        f"- Source Question: {question}\n"
        f"- Business Metric Definition: {metric_definition}\n\n"
        f"## Validated Read-Only SQL\n\n```sql\n{sql.strip()}\n```\n\n"
        f"## Observed Result Snapshot\n\n```json\n"
        f"{json.dumps(result_preview, indent=2, ensure_ascii=False, default=str)[:1200]}\n```\n"
    )
    md_path.write_text(md, encoding="utf-8")
    meta = _rebuild_index_and_vectors(wiki_dir)
    return {"written_page": f"metrics/{slug}.md", "wiki_total_pages": meta["total_pages"]}


def ingest_fp_case_to_wiki(
    case_id: str,
    transaction_id: int,
    reason: str,
    signals: dict[str, Any],
    project_dir: Path | None = None,
) -> dict[str, Any]:
    """Record a human-verified false-positive exemption into `wiki/false_positives/`."""
    proj = project_dir or resolve_project_dir()
    wiki_dir = proj / "knowledge_base" / "wiki"
    if not (wiki_dir / "schema" / "ieee_cis_semantic_layer.md").exists():
        init_wiki_store(proj)

    md_path = wiki_dir / "false_positives" / f"fp_{case_id.lower()}_tx_{transaction_id}.md"
    md = (
        f"# False-Positive Exemption: {case_id} (TX_{transaction_id})\n\n"
        f"- Recorded UTC: `{datetime.now(timezone.utc).isoformat()}`\n"
        f"- Analyst Override Reason: {reason}\n\n"
        f"## Exculpatory Signals\n\n```json\n{json.dumps(signals, indent=2, ensure_ascii=False, default=str)}\n```\n"
    )
    md_path.write_text(md, encoding="utf-8")
    meta = _rebuild_index_and_vectors(wiki_dir)
    return {"written_page": md_path.name, "wiki_total_pages": meta["total_pages"]}


def retrieve_wiki(
    query: str,
    category: str | None = None,
    top_k: int = 3,
    project_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Retrieve top-k matching WikiRAG pages (Milvus Lite with deterministic cosine fallback)."""
    proj = project_dir or resolve_project_dir()
    wiki_dir = proj / "knowledge_base" / "wiki"
    catalog_path = wiki_dir / "wiki_catalog.json"
    if not catalog_path.exists():
        init_wiki_store(proj)

    db_path = proj / "knowledge_base" / "wiki_milvus.db"
    q_vec = _hash_embed_text(query, dim=128)

    if db_path.exists():
        try:
            from pymilvus import MilvusClient

            client = MilvusClient(str(db_path))
            client.load_collection("fraud_wiki_kb")
            flt = f'category == "{category}"' if category else ""
            res = client.search(
                collection_name="fraud_wiki_kb",
                data=[q_vec],
                limit=top_k,
                filter=flt,
                output_fields=["doc_id", "category", "title", "content"],
            )
            client.close()
            hits = []
            for item in (res[0] if res else []):
                ent = item.get("entity", {})
                hits.append(
                    {
                        "doc_id": ent.get("doc_id", ""),
                        "sop_id": ent.get("doc_id", "").split("/")[-1],
                        "category": ent.get("category", ""),
                        "title": ent.get("title", ""),
                        "score": round(float(item.get("distance", 0.0)), 4),
                        "excerpt": str(ent.get("content", ""))[:280],
                    }
                )
            if hits:
                return hits
        except Exception:
            pass

    # Deterministic cosine fallback over wiki_catalog.json
    pages = json.loads(catalog_path.read_text(encoding="utf-8"))
    scored = []
    for p in pages:
        if category and p.get("category") != category:
            continue
        p_vec = _hash_embed_text(f"{p['doc_id']} {p['title']} {p['content']}", dim=128)
        sim = float(sum(a * b for a, b in zip(q_vec, p_vec)))
        scored.append((sim, p))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [
        {
            "doc_id": p["doc_id"],
            "sop_id": p["doc_id"].split("/")[-1],
            "category": p["category"],
            "title": p["title"],
            "score": round(sim, 4),
            "excerpt": p["content"][:280],
        }
        for sim, p in scored[:top_k]
    ]
