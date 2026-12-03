"""
05_graph_construct.py

Rebuild the graph from LLM clustering results:

1. Read:
   - cluster/clusters.json
2. Direct mapping
3. Visualization
   - _process_chains (count edges)
   - _build_graph (build and prune the NetworkX graph)
   - _export_graph_json / PNG visualization
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt  # type: ignore
import networkx as nx  # type: ignore
import numpy as np  # type: ignore



def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            records.append(rec)
    return records


def _load_clusters(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)




def _role_id_to_text(role_data: dict[str, Any]) -> dict[str, str]:
    id_to_text = role_data.get("id_to_text")
    if isinstance(id_to_text, dict):
        return {str(k): str(v) for k, v in id_to_text.items()}

    texts = role_data.get("texts", [])
    out: dict[str, str] = {}
    if isinstance(texts, list):
        for item in texts:
            if not isinstance(item, dict):
                continue
            mid = str(item.get("id", "")).strip()
            text = str(item.get("text", "")).strip()
            if mid and text:
                out[mid] = text
    return out


def _build_text_to_cluster_from_members(
    role_data: dict[str, Any],
    role_texts: list[str],
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    id_to_text = _role_id_to_text(role_data)
    cluster_list = role_data.get("clusters", []) or []
    if not id_to_text or not isinstance(cluster_list, list):
        return {}, []

    text_counts: dict[str, int] = defaultdict(int)
    for text in role_texts:
        text_counts[text] += 1

    text_to_cluster: dict[str, str] = {}
    debug_rows: list[dict[str, Any]] = []
    for cluster in cluster_list:
        if not isinstance(cluster, dict):
            continue
        cid = str(cluster.get("id", "")).strip()
        repr_text = str(cluster.get("repr", "")).strip()
        members_raw = cluster.get("members", [])
        if not cid or not isinstance(members_raw, list):
            continue

        texts_payload: list[dict[str, Any]] = []
        for mid in members_raw:
            mid_str = str(mid).strip()
            text = id_to_text.get(mid_str, "").strip()
            if not text:
                continue
            text_to_cluster[text] = cid
            texts_payload.append(
                {
                    "id": mid_str,
                    "text": text,
                    "count": int(text_counts.get(text, 0)),
                }
            )

        texts_payload.sort(key=lambda x: (-int(x["count"]), str(x["text"])))
        debug_rows.append(
            {
                "cluster_id": cid,
                "cluster_repr": repr_text,
                "assigned_total_count": sum(int(x["count"]) for x in texts_payload),
                "assigned_unique_count": len(texts_payload),
                "texts": texts_payload,
            }
        )

    return text_to_cluster, debug_rows


def _export_assignment_debug(data: dict[str, Any], path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _collect_role_texts(records: list[dict[str, Any]]) -> dict[str, List[str]]:
    """
    Collect raw node texts by role from the original JSONL records (no deduplication; keep everything for mapping).
    """
    role_texts: dict[str, List[str]] = {
        "obs": [],
        "goal": [],
        "r1": [],
        "r2": [],
        "strat": [],
    }
    for rec in records:
        nodes = rec.get("nodes")
        if not isinstance(nodes, dict):
            continue
        obs = str(nodes.get("Observation", "")).strip()
        r1 = str(nodes.get("Intermediate reasoning 1", "")).strip()
        goal = str(nodes.get("Opponent goal", "")).strip()
        r2 = str(nodes.get("Intermediate reasoning 2", "")).strip()
        strat = str(nodes.get("Strategy decision", "")).strip()

        if obs:
            role_texts["obs"].append(obs)
        if r1:
            role_texts["r1"].append(r1)
        if goal:
            role_texts["goal"].append(goal)
        if r2:
            role_texts["r2"].append(r2)
        if strat:
            role_texts["strat"].append(strat)
    return role_texts


def _process_chains(
    records: list[dict[str, Any]],
    t2c: dict[str, dict[str, str]],
) -> tuple[dict[tuple[str, str, str], float], dict[tuple[str, str], float]]:
    """
    Count edges along the full chain.
    If an intermediate node is missing, connect the adjacent existing nodes directly:
      - obs -> goal (when r1 is missing)
      - goal -> strat (when r2 is missing)
    """
    edge_counts: dict[tuple[str, str, str], float] = defaultdict(float)
    source_counts: dict[tuple[str, str], float] = defaultdict(float)

    edge_type_map = {
        ("obs", "r1"): "obs_to_r1",
        ("obs", "goal"): "obs_to_goal",
        ("r1", "goal"): "r1_to_goal",
        ("goal", "r2"): "goal_to_r2",
        ("goal", "strat"): "goal_to_strat",
        ("r2", "strat"): "r2_to_strat",
    }

    for rec in records:
        nodes = rec.get("nodes")
        if not isinstance(nodes, dict):
            continue

        obs = str(nodes.get("Observation", "")).strip()
        r1 = str(nodes.get("Intermediate reasoning 1", "")).strip()
        goal = str(nodes.get("Opponent goal", "")).strip()
        r2 = str(nodes.get("Intermediate reasoning 2", "")).strip()
        strat = str(nodes.get("Strategy decision", "")).strip()

        path_nodes: list[tuple[str, str | None]] = [
            ("obs", t2c["obs"].get(obs) if obs else None),
            ("r1", t2c["r1"].get(r1) if r1 else None),
            ("goal", t2c["goal"].get(goal) if goal else None),
            ("r2", t2c["r2"].get(r2) if r2 else None),
            ("strat", t2c["strat"].get(strat) if strat else None),
        ]
        existing = [(role, cid) for role, cid in path_nodes if cid]
        weight = rec.get("score_weight_exp", rec.get("score_weight", 1.0))
        try:
            sample_weight = float(weight)
        except (TypeError, ValueError):
            sample_weight = 1.0

        for (src_role, src_c), (dst_role, dst_c) in zip(existing, existing[1:]):
            edge_type = edge_type_map.get((src_role, dst_role))
            if not edge_type:
                continue
            source_counts[(edge_type, src_c)] += sample_weight
            edge_counts[(edge_type, src_c, dst_c)] += sample_weight

    return edge_counts, source_counts


def _build_graph(
    clusters: dict[str, Any],
    edge_counts: dict[tuple[str, str, str], float],
    source_counts: dict[tuple[str, str], float],
    min_count: int,
    min_prob: float,
    top_k: int,
) -> nx.DiGraph:
    """
    Build the graph from edge_counts / source_counts, while using the repr field as the node label.
    
    """
    G = nx.DiGraph()

    # cluster_id -> (type, label)
    id_to_info: dict[str, tuple[str, str]] = {}
    for role, ntype in [
        ("obs", "observation"),
        ("goal", "goal"),
        ("r1", "intermediate_r1"),
        ("r2", "intermediate_r2"),
        ("strat", "strategy"),
    ]:
        role_data = clusters.get(role, {})
        for c in role_data.get("clusters", []):
            cid = str(c.get("id"))
            label = str(c.get("repr", ""))  # Use the representative text chosen by LLM clustering
            id_to_info[cid] = (ntype, label)

    grouped: dict[str, dict[str, list[tuple[str, int, float]]]] = {}
    for (edge_type, src, dst), cnt in edge_counts.items():
        src_total = source_counts.get((edge_type, src), 0)
        if src_total <= 0:
            continue
        prob = cnt / src_total
        grouped.setdefault(edge_type, {}).setdefault(src, []).append((dst, cnt, prob))

    selected_edges: set[tuple[str, str, str, float, float]] = set()
    for edge_type, src_dict in grouped.items():
        for src, edges in src_dict.items():
            edges_sorted = sorted(edges, key=lambda x: (-x[1], -x[2]))
            candidates = edges_sorted[:top_k] if top_k > 0 else edges_sorted
            kept = [
                (dst, cnt, prob)
                for (dst, cnt, prob) in candidates
                if cnt >= min_count and prob >= min_prob
            ]
            if not kept and edges_sorted:
                kept = [edges_sorted[0]]
            for dst, cnt, prob in kept:
                selected_edges.add((edge_type, src, dst, float(cnt), float(prob)))

    for edge_type, src, dst, cnt, prob in selected_edges:
        if src not in G:
            ntype, label = id_to_info.get(src, ("unknown", src))
            G.add_node(src, type=ntype, label=label)
        if dst not in G:
            ntype, label = id_to_info.get(dst, ("unknown", dst))
            G.add_node(dst, type=ntype, label=label)
        G.add_edge(
            src,
            dst,
            relation=edge_type,
            count=cnt,
            prob=prob,
        )

    return G


def _export_graph_json(G: nx.DiGraph, path: Path) -> None:
    data = {
        "nodes": [],
        "edges": [],
    }
    for n, attrs in G.nodes(data=True):
        data["nodes"].append(
            {
                "id": n,
                "type": attrs.get("type", ""),
                "label": attrs.get("label", ""),
            }
        )
    for u, v, attrs in G.edges(data=True):
        data["edges"].append(
            {
                "source": u,
                "target": v,
                "relation": attrs.get("relation", ""),
                "count": attrs.get("count", 0.0),
                "prob": attrs.get("prob", 0.0),
            }
        )
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _layered_layout(
    rows: list[list[str]],
    y_gap: float = 1.5,
    alt_dy: float = 0.25,
) -> dict[str, tuple[float, float]]:
    pos: dict[str, tuple[float, float]] = {}
    num_rows = len(rows)
    for row_idx, row in enumerate(rows):
        if not row:
            continue
        base_y = (num_rows - 1 - row_idx) * y_gap
        n = len(row)
        xs = np.linspace(0, 1, n) if n > 1 else np.array([0.5])
        for i, (x, node) in enumerate(zip(xs, row)):
            delta = alt_dy if (i % 2 == 0) else -alt_dy
            y = base_y + delta
            pos[node] = (float(x), float(y))
    return pos


def _draw_graph_png(G: nx.DiGraph, path: Path) -> None:
    rows = [
        [n for n, d in G.nodes(data=True) if d.get("type") == "observation"],
        [n for n, d in G.nodes(data=True) if d.get("type") == "intermediate_r1"],
        [n for n, d in G.nodes(data=True) if d.get("type") == "goal"],
        [n for n, d in G.nodes(data=True) if d.get("type") == "intermediate_r2"],
        [n for n, d in G.nodes(data=True) if d.get("type") == "strategy"],
    ]
    pos = _layered_layout(rows)

    plt.figure(figsize=(16, 10))
    edge_colors = []
    edge_widths = []
    edge_weights = [float(attrs.get("count", 0.0)) for _, _, attrs in G.edges(data=True)]
    if edge_weights:
        w_min = min(edge_weights)
        w_max = max(edge_weights)
    else:
        w_min = 0.0
        w_max = 0.0

    def _map_width(weight: float) -> float:
        # Map edge weights to the visible line-width range [0.1, 9]
        if w_max <= w_min:
            return 1.5
        ratio = (weight - w_min) / (w_max - w_min)
        return 0.1 + ratio * (9 - 0.1)

    for u, v, attrs in G.edges(data=True):
        et = attrs.get("relation", "")
        if et == "obs_to_r1":
            edge_colors.append("tab:blue")
        elif et == "obs_to_goal":
            edge_colors.append("deepskyblue")
        elif et == "r1_to_goal":
            edge_colors.append("tab:green")
        elif et == "goal_to_r2":
            edge_colors.append("tab:orange")
        elif et == "goal_to_strat":
            edge_colors.append("goldenrod")
        elif et == "r2_to_strat":
            edge_colors.append("tab:red")
        else:
            edge_colors.append("gray")
        edge_widths.append(_map_width(float(attrs.get("count", 0.0))))

    nx.draw_networkx_nodes(G, pos, node_size=300, node_color="lightgray")
    nx.draw_networkx_edges(
        G,
        pos,
        edge_color=edge_colors,
        width=edge_widths,
        arrows=True,
        alpha=0.9,
    )
    labels = {n: d.get("label", "") for n, d in G.nodes(data=True)}
    nx.draw_networkx_labels(G, pos, labels, font_size=7)

    plt.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def main() -> None:
    p = argparse.ArgumentParser(description="Build a graph from LLM clustering results")
    p.add_argument(
        "--nodes",
        type=Path,
        default=Path("reflections/reflections_gpt_nodes.jsonl"),
        help="Raw node JSONL generated by 03_node_extract.py",
    )
    p.add_argument(
        "--clusters",
        type=Path,
        default=Path("cluster/clusters.json"),
        help="Cluster results generated by 04_node_cluster.py (includes repr)",
    )
    p.add_argument(
        "--embedding-model",
        default="openai:text-embedding-3-large",
        help="Embedding model used to align nodes with cluster reprs",
    )
    p.add_argument(
        "--embedding-prefix",
        type=str,
        default="The following is an analysis of a strategic dialogue scenario:  ",
        help="Prefix added before each node phrase to guide the embedding space",
    )
    p.add_argument(
        "--embedding-batch-size",
        type=int,
        default=1024,
        help="Batch size for embedding API calls",
    )
    p.add_argument(
        "--min-count",
        type=int,
        default=0,
        help="Minimum threshold for edge counts",
    )
    p.add_argument(
        "--min-prob",
        type=float,
        default=0.00,
        help="Minimum threshold for edge transition probabilities",
    )
    p.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Maximum number of outgoing edges kept per (edge_type, src)",
    )
    p.add_argument(
        "--output-json",
        type=Path,
        default=Path("cluster/graph_schema.json"),
        help="Path to the exported graph JSON",
    )
    p.add_argument(
        "--output-png",
        type=Path,
        default=Path("cluster/graph_schema.png"),
        help="Path to the exported graph PNG",
    )
    p.add_argument(
        "--output-assignment-debug",
        type=Path,
        default=Path("cluster/cluster_assignment_debug.json"),
        help="Path to the cluster-assignment debug JSON used to inspect which raw texts belong to each cluster",
    )
    args = p.parse_args()

    if not args.nodes.exists():
        raise SystemExit(f"Node file does not exist: {args.nodes}")
    if not args.clusters.exists():
        raise SystemExit(f"Cluster file does not exist: {args.clusters}")

    print(f"Reading node file: {args.nodes}")
    records = _read_jsonl(args.nodes)
    print(f"Total records: {len(records)}")

    print(f"Reading cluster file: {args.clusters}")
    clusters = _load_clusters(args.clusters)

    print("Collecting raw node texts by role...")
    role_texts = _collect_role_texts(records)
    for role in ["obs", "goal", "r1", "r2", "strat"]:
        print(f"  role={role}, raw_texts={len(role_texts[role])}")

    # Compute `text_to_cluster` for each role.
    role_maps: dict[str, dict[str, str]] = {}
    for role in ["obs", "goal", "r1", "r2", "strat"]:
        role_data = clusters.get(role, {})
        cluster_list = role_data.get("clusters", []) or []
        if not cluster_list:
            role_maps[role] = {}
            continue

        member_text_to_cluster, member_debug = _build_text_to_cluster_from_members(
            role_data,
            role_texts[role],
        )
        if member_text_to_cluster:
            print(f"Role {role}: directly mapping members from clusters.json")
            role_maps[role] = member_text_to_cluster
            role_data["text_to_cluster"] = member_text_to_cluster
            clusters[role] = role_data
            continue

        # If `clusters.json` has no `members`, fall back to a simple frequency-based mapping.
        print(f"Role {role}: no members in clusters; falling back to a frequency-based `text_to_cluster` mapping")
        # Here we simply assign each text in `role_texts` to cluster_ids[0] to keep the structure complete;
        # for a more precise alignment, write `text_to_cluster` directly in 04_node_cluster.py.
        cluster_ids = [str(c.get("id")) for c in cluster_list]
        if not cluster_ids:
            role_maps[role] = {}
            continue
        fallback_cluster = cluster_ids[0]
        text_to_cluster = {text: fallback_cluster for text in role_texts[role]}
        role_maps[role] = text_to_cluster
        role_data["text_to_cluster"] = text_to_cluster
        clusters[role] = role_data

    # Use the new `text_to_cluster` to count edges in the chains.
    edge_counts, source_counts = _process_chains(records, role_maps)

    print("Building and pruning the graph...")
    G = _build_graph(
        clusters=clusters,
        edge_counts=edge_counts,
        source_counts=source_counts,
        min_count=args.min_count,
        min_prob=args.min_prob,
        top_k=args.top_k,
    )

    print(f"Export graph JSON: {args.output_json}")
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    _export_graph_json(G, args.output_json)

    print(f"Export graph PNG: {args.output_png}")
    args.output_png.parent.mkdir(parents=True, exist_ok=True)
    _draw_graph_png(G, args.output_png)

    print("? Graph construction complete.")


if __name__ == "__main__":
    main()

