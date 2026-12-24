"""
FraudGraph-Risk-Agent - Stage 2: Heterogeneous Entity Graph Features & Subgraph Export

Strict Anti-Leakage Rules:
1. Build the heterogeneous Card / Device / Email / Address co-occurrence graph
   STRICTLY from `train` transactions only.
2. Compute Degree Centrality, PageRank, Louvain community size, and Louvain
   community historical fraud rate (using `train` labels ONLY) in memory via
   `python-igraph` + `networkx`.
3. `val` and `oot` transactions ONLY lookup static entity features from the
   historical `train` graph (zero future edges, zero future labels).
4. Export `data/processed/graph_features.parquet` and a real high-risk Louvain
   community subgraph (`eval/sample_subgraph.json`, ~12-20 nodes) near the
   train/oot boundary for the Stage 4 dashboard.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import igraph as ig
import networkx as nx
import numpy as np
import pandas as pd


ENTITY_CONFIG = [
    ("card", "card1"),
    ("device", "DeviceInfo"),
    ("email", "P_emaildomain"),
    ("addr", "addr1"),
]


def resolve_project_dir(explicit_dir: str | None = None) -> Path:
    if explicit_dir:
        return Path(explicit_dir).resolve()
    drive_dir = Path("/content/drive/MyDrive/FraudGraph-Risk-Agent")
    if Path("/content/drive/MyDrive").exists():
        return drive_dir
    script_parent = Path(__file__).resolve().parent
    if script_parent.name == "modeling":
        return script_parent.parent
    return Path.cwd() / "FraudGraph-Risk-Agent"


def _normalize_entity_token(prefix: str, series: pd.Series) -> pd.Series:
    """Convert raw column into prefixed entity node IDs, returning None for missing."""
    if pd.api.types.is_numeric_dtype(series):
        non_null = series.dropna()
        if len(non_null) > 0 and np.all(np.floor(non_null) == non_null):
            clean = series.round().astype("Int64").astype(str).replace("<NA>", "")
        else:
            clean = series.astype("string").fillna("").astype(str)
    else:
        clean = series.astype("string").fillna("").str.strip().astype(str)
    return clean.map(lambda v: f"{prefix}:{v}" if v and v.lower() != "nan" else None)


def _mask_entity_id(node_id: str) -> str:
    """Create readable anonymized ID preserving entity type prefix."""
    prefix, raw = node_id.split(":", 1)
    digest = hashlib.sha256(node_id.encode("utf-8")).hexdigest()[:6].upper()
    if prefix == "email":
        # Domain like gmail.com is already non-PII; keep prefix + short hash
        return f"EMAIL_{raw[:8]}_{digest[:4]}"
    return f"{prefix.upper()}_{digest}"


def build_train_entity_graph(
    train_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], nx.Graph, dict[int, dict[str, Any]]]:
    """
    Build entity co-occurrence graph strictly on `train_df` and compute:
    - Degree Centrality
    - PageRank
    - Louvain community_id, community_size, community_fraud_rate (train labels only)
    """
    print(f"[Graph] Building heterogeneous entity co-occurrence graph from train ({len(train_df)} rows) ...")

    entity_cols: dict[str, list[str | None]] = {}
    for prefix, col in ENTITY_CONFIG:
        if col in train_df.columns:
            entity_cols[prefix] = _normalize_entity_token(prefix, train_df[col]).tolist()
        else:
            entity_cols[prefix] = [None] * len(train_df)

    prefixes = list(entity_cols.keys())
    edge_weights: dict[tuple[str, str], int] = defaultdict(int)
    node_tx_cnt: dict[str, int] = defaultdict(int)
    node_fraud_cnt: dict[str, int] = defaultdict(int)

    frauds = train_df["isFraud"].astype(int).values

    for idx in range(len(train_df)):
        present = [entity_cols[p][idx] for p in prefixes if entity_cols[p][idx] is not None]
        y = int(frauds[idx])
        for n in present:
            node_tx_cnt[n] += 1
            node_fraud_cnt[n] += y
        # Add co-occurrence edges between distinct entity types in the same transaction
        k = len(present)
        for i in range(k):
            u = present[i]
            for j in range(i + 1, k):
                v = present[j]
                edge = (u, v) if u < v else (v, u)
                edge_weights[edge] += 1

    nodes = sorted(node_tx_cnt.keys())
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    edges_idx = [(node_to_idx[u], node_to_idx[v]) for (u, v) in edge_weights.keys()]
    weights = [float(w) for w in edge_weights.values()]

    print(f"[Graph] Train graph built: {len(nodes)} entity nodes, {len(edges_idx)} weighted edges.")

    # Compute fast graph analytics with python-igraph
    g = ig.Graph(n=len(nodes), edges=edges_idx, directed=False)
    g.vs["name"] = nodes
    g.es["weight"] = weights

    n_nodes = max(len(nodes) - 1, 1)
    degrees = g.degree()
    degree_centrality = [d / n_nodes for d in degrees]
    pagerank = g.pagerank(weights=weights, damping=0.85)
    louvain = g.community_multilevel(weights=weights)
    membership = louvain.membership

    # Compute Louvain community statistics strictly from train labels
    comm_nodes: dict[int, list[str]] = defaultdict(list)
    comm_tx_cnt: dict[int, int] = defaultdict(int)
    comm_fraud_cnt: dict[int, int] = defaultdict(int)

    for node, cid in zip(nodes, membership):
        comm_nodes[cid].append(node)

    # Transaction-level community attribution (using card -> device -> addr -> email priority)
    global_train_fraud_rate = float(train_df["isFraud"].mean())
    for idx in range(len(train_df)):
        anchor = (
            entity_cols["card"][idx]
            or entity_cols["device"][idx]
            or entity_cols["addr"][idx]
            or entity_cols["email"][idx]
        )
        if anchor is not None and anchor in node_to_idx:
            cid = membership[node_to_idx[anchor]]
            comm_tx_cnt[cid] += 1
            comm_fraud_cnt[cid] += int(frauds[idx])

    comm_stats: dict[int, dict[str, Any]] = {}
    for cid, members in comm_nodes.items():
        tx_c = comm_tx_cnt.get(cid, 0)
        fr_c = comm_fraud_cnt.get(cid, 0)
        comm_stats[cid] = {
            "community_id": int(cid),
            "community_size": int(len(members)),
            "train_tx_count": int(tx_c),
            "train_fraud_count": int(fr_c),
            "community_fraud_rate": float(fr_c / tx_c) if tx_c > 0 else global_train_fraud_rate,
            "members": members,
        }

    entity_lookup: dict[str, dict[str, Any]] = {}
    for i, node in enumerate(nodes):
        cid = int(membership[i])
        tx_c = node_tx_cnt[node]
        fr_c = node_fraud_cnt[node]
        entity_lookup[node] = {
            "node_type": node.split(":", 1)[0],
            "degree": int(degrees[i]),
            "degree_centrality": float(degree_centrality[i]),
            "pagerank": float(pagerank[i]),
            "community_id": cid,
            "community_size": int(comm_stats[cid]["community_size"]),
            "community_fraud_rate": float(comm_stats[cid]["community_fraud_rate"]),
            "node_train_tx_cnt": int(tx_c),
            "node_train_fraud_rate": float(fr_c / tx_c) if tx_c > 0 else global_train_fraud_rate,
        }

    # Lightweight NetworkX mirror for subgraph extraction
    nx_g = nx.Graph()
    for (u, v), w in edge_weights.items():
        nx_g.add_edge(u, v, weight=int(w))

    entity_df = pd.DataFrame.from_dict(entity_lookup, orient="index")
    entity_df.index.name = "entity_id"
    return entity_df, entity_lookup, nx_g, comm_stats


def map_graph_features_to_split(
    df: pd.DataFrame,
    split_name: str,
    entity_lookup: dict[str, dict[str, Any]],
    global_fraud_rate: float,
) -> pd.DataFrame:
    """
    Map static train-graph entity features onto any split (`train`, `val`, `oot`)
    without introducing any future edges or future labels.
    """
    n = len(df)
    out = pd.DataFrame({"TransactionID": df["TransactionID"].values, "split": split_name})

    per_type_pr: list[np.ndarray] = []
    per_type_deg: list[np.ndarray] = []
    per_type_comm_size: list[np.ndarray] = []
    per_type_comm_fr: list[np.ndarray] = []

    for prefix, col in ENTITY_CONFIG:
        if col in df.columns:
            tokens = _normalize_entity_token(prefix, df[col]).tolist()
        else:
            tokens = [None] * n

        deg_arr = np.zeros(n, dtype=np.float32)
        pr_arr = np.zeros(n, dtype=np.float32)
        csize_arr = np.zeros(n, dtype=np.float32)
        cfr_arr = np.full(n, global_fraud_rate, dtype=np.float32)
        seen_arr = np.zeros(n, dtype=np.int8)

        for i, tok in enumerate(tokens):
            if tok is not None and tok in entity_lookup:
                info = entity_lookup[tok]
                deg_arr[i] = info["degree_centrality"]
                pr_arr[i] = info["pagerank"]
                csize_arr[i] = info["community_size"]
                cfr_arr[i] = info["community_fraud_rate"]
                seen_arr[i] = 1

        out[f"graph_{prefix}_degree_centrality"] = deg_arr
        out[f"graph_{prefix}_pagerank"] = pr_arr
        out[f"graph_{prefix}_community_size"] = csize_arr
        out[f"graph_{prefix}_community_fraud_rate"] = cfr_arr
        out[f"graph_{prefix}_seen_in_train"] = seen_arr

        per_type_deg.append(deg_arr)
        per_type_pr.append(pr_arr)
        per_type_comm_size.append(csize_arr)
        per_type_comm_fr.append(cfr_arr)

    # Transaction-level cross-entity aggregations
    out["graph_tx_max_degree_centrality"] = np.max(np.vstack(per_type_deg), axis=0).astype(np.float32)
    out["graph_tx_mean_degree_centrality"] = np.mean(np.vstack(per_type_deg), axis=0).astype(np.float32)
    out["graph_tx_max_pagerank"] = np.max(np.vstack(per_type_pr), axis=0).astype(np.float32)
    out["graph_tx_max_community_size"] = np.max(np.vstack(per_type_comm_size), axis=0).astype(np.float32)
    out["graph_tx_max_community_fraud_rate"] = np.max(np.vstack(per_type_comm_fr), axis=0).astype(np.float32)
    out["graph_tx_mean_community_fraud_rate"] = np.mean(np.vstack(per_type_comm_fr), axis=0).astype(np.float32)

    return out


def export_sample_fraud_subgraph(
    train_df: pd.DataFrame,
    oot_df: pd.DataFrame,
    entity_lookup: dict[str, dict[str, Any]],
    comm_stats: dict[int, dict[str, Any]],
    nx_g: nx.Graph,
    output_path: Path,
) -> dict[str, Any]:
    """
    Extract 1 realistic high-risk Louvain fraud community near the train/oot boundary
    (~12-20 nodes: transactions, cards, devices, emails, addresses) for visualization.
    """
    # Identify cards present in OOT frauds to ensure community spans train/oot boundary
    oot_fraud_cards = set(
        _normalize_entity_token("card", oot_df[oot_df["isFraud"] == 1]["card1"]).dropna().tolist()
    )

    # Rank candidate communities: high fraud rate, reasonable size, and active in OOT fraud
    candidates = []
    for cid, st in comm_stats.items():
        if st["train_tx_count"] < 15 or st["train_fraud_count"] < 3:
            continue
        overlap_cards = [m for m in st["members"] if m in oot_fraud_cards]
        if not overlap_cards:
            continue
        candidates.append((st["community_fraud_rate"], len(overlap_cards), st["train_fraud_count"], cid))

    if not candidates:
        # Fallback: highest fraud-rate community with >= 10 train transactions
        for cid, st in comm_stats.items():
            if st["train_tx_count"] >= 10 and st["train_fraud_count"] >= 2:
                candidates.append((st["community_fraud_rate"], 0, st["train_fraud_count"], cid))

    candidates.sort(reverse=True)
    chosen_cid = candidates[0][3]
    chosen_comm = comm_stats[chosen_cid]
    comm_member_set = set(chosen_comm["members"])

    # Select up to 6 representative transactions (mix of late train & early OOT frauds)
    train_tail = train_df.tail(80000).copy()
    train_tail["_card_tok"] = _normalize_entity_token("card", train_tail["card1"])
    oot_head = oot_df.head(50000).copy()
    oot_head["_card_tok"] = _normalize_entity_token("card", oot_head["card1"])

    train_hits = train_tail[train_tail["_card_tok"].isin(comm_member_set)]
    oot_hits = oot_head[oot_head["_card_tok"].isin(comm_member_set)]

    selected_txs: list[tuple[str, pd.Series]] = []
    for _, row in train_hits[train_hits["isFraud"] == 1].head(3).iterrows():
        selected_txs.append(("train", row))
    for _, row in oot_hits[oot_hits["isFraud"] == 1].head(3).iterrows():
        selected_txs.append(("oot", row))
    if len(selected_txs) < 5:
        for _, row in train_hits.head(5 - len(selected_txs)).iterrows():
            selected_txs.append(("train", row))

    nodes_map: dict[str, dict[str, Any]] = {}
    edges_list: list[dict[str, Any]] = []
    edge_seen: set[tuple[str, str, str]] = set()

    entity_nodes_raw: list[str] = []

    for split_tag, row in selected_txs:
        tx_id = f"TX_{int(row['TransactionID'])}"
        is_fraud = int(row["isFraud"])
        amt = round(float(row["TransactionAmt"]), 2)
        nodes_map[tx_id] = {
            "id": tx_id,
            "node_type": "transaction",
            "split": split_tag,
            "amount": amt,
            "transaction_dt": int(row["TransactionDT"]),
            "community_id": int(chosen_cid),
            "community_size": int(chosen_comm["community_size"]),
            "risk_score": round(float(chosen_comm["community_fraud_rate"]), 4),
            "is_fraud": is_fraud,
        }

        for prefix, col in ENTITY_CONFIG:
            raw_val = row.get(col, np.nan)
            if pd.isna(raw_val) or str(raw_val).strip() == "":
                continue
            val_str = str(int(raw_val)) if isinstance(raw_val, (int, float, np.number)) and float(raw_val).is_integer() else str(raw_val).strip()
            raw_node = f"{prefix}:{val_str}"
            masked_id = _mask_entity_id(raw_node)

            if len(nodes_map) >= 19 and masked_id not in nodes_map:
                continue

            if masked_id not in nodes_map:
                info = entity_lookup.get(raw_node, {})
                nodes_map[masked_id] = {
                    "id": masked_id,
                    "node_type": prefix,
                    "community_id": int(info.get("community_id", chosen_cid)),
                    "community_size": int(info.get("community_size", chosen_comm["community_size"])),
                    "pagerank": round(float(info.get("pagerank", 0.0)), 6),
                    "degree_centrality": round(float(info.get("degree_centrality", 0.0)), 6),
                    "risk_score": round(float(info.get("node_train_fraud_rate", chosen_comm["community_fraud_rate"])), 4),
                    "is_fraud": int(info.get("node_train_fraud_rate", 0.0) >= 0.2),
                }
                entity_nodes_raw.append(raw_node)

            ekey = (tx_id, masked_id, f"uses_{prefix}")
            if ekey not in edge_seen:
                edge_seen.add(ekey)
                edges_list.append(
                    {"source": tx_id, "target": masked_id, "relation": f"uses_{prefix}", "weight": 1}
                )

    # Add historical entity-to-entity co-occurrence edges among included entities
    raw_to_masked = {r: _mask_entity_id(r) for r in set(entity_nodes_raw)}
    unique_raws = list(raw_to_masked.keys())
    for i in range(len(unique_raws)):
        for j in range(i + 1, len(unique_raws)):
            u, v = unique_raws[i], unique_raws[j]
            if nx_g.has_edge(u, v):
                mu, mv = raw_to_masked[u], raw_to_masked[v]
                ekey = (mu, mv, "co_occurred_in_train")
                if ekey not in edge_seen:
                    edge_seen.add(ekey)
                    edges_list.append(
                        {
                            "source": mu,
                            "target": mv,
                            "relation": "co_occurred_in_train",
                            "weight": int(nx_g[u][v].get("weight", 1)),
                        }
                    )

    subgraph_payload = {
        "community_id": int(chosen_cid),
        "community_size": int(chosen_comm["community_size"]),
        "community_train_tx_count": int(chosen_comm["train_tx_count"]),
        "community_train_fraud_count": int(chosen_comm["train_fraud_count"]),
        "community_historical_fraud_rate": round(float(chosen_comm["community_fraud_rate"]), 6),
        "node_count": len(nodes_map),
        "edge_count": len(edges_list),
        "nodes": list(nodes_map.values()),
        "edges": edges_list,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(subgraph_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[Graph] Exported sample high-risk subgraph to {output_path} "
        f"(community={chosen_cid}, nodes={len(nodes_map)}, edges={len(edges_list)}, "
        f"hist_fraud_rate={chosen_comm['community_fraud_rate']:.4f})."
    )
    return subgraph_payload


def run_graph_feature_pipeline(project_dir: Path) -> Path:
    processed_dir = project_dir / "data" / "processed"
    eval_dir = project_dir / "eval"

    train_df = pd.read_parquet(processed_dir / "train.parquet")
    val_df = pd.read_parquet(processed_dir / "val.parquet")
    oot_df = pd.read_parquet(processed_dir / "oot.parquet")

    global_fraud_rate = float(train_df["isFraud"].mean())
    _, entity_lookup, nx_g, comm_stats = build_train_entity_graph(train_df)

    print("[Graph] Mapping static train-graph features to train / val / oot ...")
    train_gf = map_graph_features_to_split(train_df, "train", entity_lookup, global_fraud_rate)
    val_gf = map_graph_features_to_split(val_df, "val", entity_lookup, global_fraud_rate)
    oot_gf = map_graph_features_to_split(oot_df, "oot", entity_lookup, global_fraud_rate)

    all_gf = pd.concat([train_gf, val_gf, oot_gf], ignore_index=True)
    gf_path = processed_dir / "graph_features.parquet"
    all_gf.to_parquet(gf_path, index=False, engine="pyarrow")
    print(f"[Graph] Saved {gf_path} with shape {all_gf.shape}.")

    export_sample_fraud_subgraph(
        train_df=train_df,
        oot_df=oot_df,
        entity_lookup=entity_lookup,
        comm_stats=comm_stats,
        nx_g=nx_g,
        output_path=eval_dir / "sample_subgraph.json",
    )
    return gf_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2.2 Heterogeneous Graph Features")
    parser.add_argument("--project-dir", type=str, default=None)
    args = parser.parse_args()
    run_graph_feature_pipeline(resolve_project_dir(args.project_dir))


if __name__ == "__main__":
    main()
