from __future__ import annotations

import argparse
import asyncio
from datetime import datetime
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sotopia_fast.env_util import setup_env
from sotopia_fast.graph_artifacts import (
    repo_root,
    resolve_clusters_path,
    resolve_embeddings_path,
    resolve_graph_path,
    versioned_graph_path,
    write_latest_graph_pointer,
)


def _read_trace_events(paths: list[Path]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for path in paths:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("kind") == "rollout_step":
                    events.append(row)
    return events


def _build_prompt_lookup(dataset_path: Path | None) -> dict[str, dict[str, str]]:
    if dataset_path is None or not dataset_path.exists():
        return {}
    out: dict[str, dict[str, str]] = {}
    with dataset_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            messages = row.get("messages")
            if not isinstance(messages, list):
                continue
            key = json.dumps(messages, ensure_ascii=False, sort_keys=True)
            env_config = row.get("env_config") or {}
            env_id = str(env_config.get("env_id") or "").strip()
            agent_ids = env_config.get("agent_ids") or []
            test_index = env_config.get("test_index")
            if env_id and isinstance(agent_ids, list) and len(agent_ids) == 2 and test_index is not None:
                out[key] = {
                    "env_id": env_id,
                    "agent_ids": [str(agent_ids[0]), str(agent_ids[1])],
                    "test_index": int(test_index),
                }
    return out


def _trace_paths_from_args(trace_dir: Path | None, trace_files: list[Path]) -> list[Path]:
    out: list[Path] = []
    for p in trace_files:
        if p.exists():
            out.append(p.resolve())
    if trace_dir and trace_dir.exists():
        out.extend(sorted(x.resolve() for x in trace_dir.glob("*.jsonl")))
    return list(dict.fromkeys(out))


def _terminal_reward_from_episode(ep: Any, trainee_idx: int) -> float | None:
    rewards = getattr(ep, "rewards", None)
    if not isinstance(rewards, list) or trainee_idx < 0 or trainee_idx >= len(rewards):
        return None
    item = rewards[trainee_idx]
    try:
        if isinstance(item, (list, tuple)) and len(item) >= 1:
            return float(item[0])
        return float(item)
    except Exception:
        return None


def _episode_reward_map(trace_ids: set[str]) -> dict[str, float]:
    setup_env()
    import os
    from sotopia.database import EpisodeLog  # type: ignore

    target_test_model = str(os.environ.get("SOTOPIA_TEST_MODEL", "")).strip().lower()
    out: dict[str, float] = {}
    for trace_id in trace_ids:
        if not trace_id:
            continue
        try:
            ep = EpisodeLog.get(trace_id)
        except Exception:
            ep = None
        if ep is None:
            continue
        models = list(getattr(ep, "models", None) or [])
        test_idx = 0
        if len(models) >= 3:
            m1 = str(models[1])
            m2 = str(models[2])
            if target_test_model:
                m1_base = m1.split("#", 1)[0].lower()
                m2_base = m2.split("#", 1)[0].lower()
                if m2_base == target_test_model and m1_base != target_test_model:
                    test_idx = 1
                elif "#test" in m2 and "#test" not in m1:
                    test_idx = 1
            elif "#test" in m2 and "#test" not in m1:
                test_idx = 1
        reward = _terminal_reward_from_episode(ep, test_idx)
        if reward is not None:
            out[str(trace_id)] = float(reward)
    return out


def _join_rewards(
    events: list[dict[str, Any]],
    reward_map: dict[str, float],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in events:
        trace_id = str(row.get("trace_id") or row.get("trajectory_id") or "").strip()
        reward = reward_map.get(trace_id)
        if reward is None:
            continue
        item = dict(row)
        item["terminal_reward"] = float(reward)
        out.append(item)
    return out


def _stable_group_key_from_prompt(prompt: str) -> str:
    digest = hashlib.sha1((prompt or "").encode("utf-8", errors="ignore")).hexdigest()
    return f"promptsha1:{digest}"


def _safe_name(raw: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in str(raw)).strip("._")
    return safe or "graph"


def _default_run_dir(root: Path, name: str) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return (root / "cluster" / "graph_versions" / f"graph_update__{_safe_name(name)}__{ts}").resolve()


def _layered_layout(rows: list[list[str]], y_gap: float = 1.5, alt_dy: float = 0.25) -> dict[str, tuple[float, float]]:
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
            pos[node] = (float(x), float(base_y + delta))
    return pos


def _draw_graph_png_from_data(graph_data: dict[str, Any], path: Path) -> str | None:
    try:
        import matplotlib.pyplot as plt
        import networkx as nx
    except Exception as e:
        return f"skip graph png (missing deps): {e}"

    G = nx.DiGraph()
    for node in graph_data.get("nodes", []) or []:
        nid = str(node.get("id", "")).strip()
        if not nid:
            continue
        G.add_node(nid, **dict(node))
    for edge in graph_data.get("edges", []) or []:
        src = str(edge.get("source", "")).strip()
        dst = str(edge.get("target", "")).strip()
        if not src or not dst:
            continue
        G.add_edge(src, dst, **dict(edge))

    rows = [
        [n for n, d in G.nodes(data=True) if d.get("type") == "observation"],
        [n for n, d in G.nodes(data=True) if d.get("type") == "intermediate_r1"],
        [n for n, d in G.nodes(data=True) if d.get("type") == "goal"],
        [n for n, d in G.nodes(data=True) if d.get("type") == "intermediate_r2"],
        [n for n, d in G.nodes(data=True) if d.get("type") == "strategy"],
    ]
    pos = _layered_layout(rows)
    for n in G.nodes():
        if n not in pos:
            pos[n] = (0.5, -1.0)

    plt.figure(figsize=(16, 10))
    edge_colors: list[str] = []
    edge_widths: list[float] = []
    edge_weights = [float(attrs.get("prob", attrs.get("count", 0.0))) for _, _, attrs in G.edges(data=True)]
    w_min = min(edge_weights) if edge_weights else 0.0
    w_max = max(edge_weights) if edge_weights else 0.0

    def _map_width(weight: float) -> float:
        if w_max <= w_min:
            return 1.5
        ratio = (weight - w_min) / (w_max - w_min)
        return 0.2 + ratio * 8.0

    for _, _, attrs in G.edges(data=True):
        rel = str(attrs.get("relation", ""))
        if rel == "obs_to_r1":
            edge_colors.append("tab:blue")
        elif rel == "obs_to_goal":
            edge_colors.append("deepskyblue")
        elif rel == "r1_to_goal":
            edge_colors.append("tab:green")
        elif rel == "goal_to_r2":
            edge_colors.append("tab:orange")
        elif rel == "goal_to_strat":
            edge_colors.append("goldenrod")
        elif rel == "r2_to_strat":
            edge_colors.append("tab:red")
        else:
            edge_colors.append("gray")
        edge_widths.append(_map_width(float(attrs.get("prob", attrs.get("count", 0.0)))))

    nx.draw_networkx_nodes(G, pos, node_size=300, node_color="lightgray")
    nx.draw_networkx_edges(G, pos, edge_color=edge_colors, width=edge_widths, arrows=True, alpha=0.9)
    labels = {n: str(d.get("label", "")) for n, d in G.nodes(data=True)}
    nx.draw_networkx_labels(G, pos, labels, font_size=7)

    plt.axis("off")
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=200)
    plt.close()
    return None


def _annotate_group_keys(rows: list[dict[str, Any]], prompt_lookup: dict[str, dict[str, str]] | None = None) -> list[dict[str, Any]]:
    by_trace: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        trace_id = str(row.get("trace_id") or row.get("trajectory_id") or "").strip()
        if trace_id:
            by_trace[trace_id].append(row)

    for trace_id, items in by_trace.items():
        items.sort(key=lambda x: (int(x.get("turn_number", 10**9)), float(x.get("ts", 0.0))))
        first = items[0]
        env_id = str(first.get("env_id") or "").strip()
        agent_ids = first.get("agent_ids") or []
        test_index = first.get("test_index")
        if env_id and isinstance(agent_ids, list) and len(agent_ids) == 2 and test_index is not None:
            group_key = f"{env_id}|{str(agent_ids[0])}|{str(agent_ids[1])}|{int(test_index)}"
        else:
            messages = first.get("messages") or []
            key = json.dumps(messages, ensure_ascii=False, sort_keys=True) if isinstance(messages, list) else ""
            lookup_hit = (prompt_lookup or {}).get(key, {})
            lookup_env_id = str(lookup_hit.get("env_id") or "").strip()
            lookup_agent_ids = lookup_hit.get("agent_ids") or []
            lookup_test_index = lookup_hit.get("test_index")
            if lookup_env_id and isinstance(lookup_agent_ids, list) and len(lookup_agent_ids) == 2 and lookup_test_index is not None:
                group_key = (
                    f"{lookup_env_id}|{str(lookup_agent_ids[0])}|"
                    f"{str(lookup_agent_ids[1])}|{int(lookup_test_index)}"
                )
                for row in items:
                    if not row.get("env_id"):
                        row["env_id"] = lookup_env_id
                    if not row.get("agent_ids"):
                        row["agent_ids"] = [str(lookup_agent_ids[0]), str(lookup_agent_ids[1])]
                    if row.get("test_index") is None:
                        row["test_index"] = int(lookup_test_index)
            else:
                prompt = ""
                if isinstance(messages, list) and messages and isinstance(messages[0], dict):
                    prompt = str(messages[0].get("content") or "")
                group_key = _stable_group_key_from_prompt(prompt)
        for row in items:
            row["group_key"] = group_key
    return rows


def _write_trajectory_summary(rows: list[dict[str, Any]], path: Path) -> None:
    by_trace: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        trace_id = str(row.get("trace_id") or "").strip()
        if trace_id:
            by_trace[trace_id].append(row)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for trace_id, items in sorted(by_trace.items()):
            items.sort(key=lambda x: (int(x.get("turn_number", 10**9)), float(x.get("ts", 0.0))))
            first = items[0]
            payload = {
                "trace_id": trace_id,
                "group_key": str(first.get("group_key") or ""),
                "terminal_reward": float(first.get("terminal_reward", 0.0)),
                "num_steps": len(items),
                "env_id": first.get("env_id"),
                "agent_ids": first.get("agent_ids"),
                "test_index": first.get("test_index"),
                "actor_name": first.get("actor_name"),
                "prompt_preview": (
                    str((first.get("messages") or [{}])[0].get("content") or "")[:240]
                    if isinstance(first.get("messages"), list) and first.get("messages")
                    else ""
                ),
            }
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _select_trace_ids(events: list[dict[str, Any]], top_pct: float, min_reward: float | None) -> set[str]:
    by_trace: dict[str, tuple[str, float]] = {}
    for row in events:
        trace_id = str(row.get("trace_id") or "")
        if not trace_id:
            continue
        group_key = str(row.get("group_key") or "").strip() or trace_id
        reward = float(row.get("terminal_reward", 0.0))
        prev = by_trace.get(trace_id)
        if prev is None or reward > prev[1]:
            by_trace[trace_id] = (group_key, reward)

    by_group: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for trace_id, (group_key, reward) in by_trace.items():
        by_group[group_key].append((trace_id, reward))

    pct = max(0.0, min(1.0, float(top_pct)))
    selected: set[str] = set()
    for group_items in by_group.values():
        if min_reward is not None:
            group_items = [x for x in group_items if x[1] >= float(min_reward)]
        if not group_items:
            continue
        group_items.sort(key=lambda x: x[1], reverse=True)
        keep = max(1, int(round(len(group_items) * pct)))
        selected.update(trace_id for trace_id, _ in group_items[:keep])
    return selected


async def _assign_step_distributions(runtime: Any, selected_events: list[dict[str, Any]]):
    texts: list[str] = []
    roles: list[str] = []
    valid_rows: list[dict[str, Any]] = []
    for row in selected_events:
        nodes = row.get("thinking_nodes") or {}
        obs = str(nodes.get("Observation", "")).strip()
        r1 = str(nodes.get("Inference_1", "")).strip()
        goal = str(nodes.get("Partner_state", nodes.get("Opponent_goal", ""))).strip()
        r2 = str(nodes.get("Inference_2", "")).strip()
        strat = str(nodes.get("Strategy", "")).strip()
        if not all([obs, r1, goal, r2, strat]):
            continue
        valid_rows.append(row)
        texts.extend([obs, r1, goal, r2, strat])
        roles.extend(["obs", "r1", "goal", "r2", "strat"])

    if not texts:
        return valid_rows, []
    assigned = await runtime.assign_many_nodes_to_clusters(
        texts=texts,
        roles=roles,
        top_neighbors=32,
        top_clusters=3,
        embedding_batch_size=256,
    )
    return valid_rows, assigned


def _accumulate_soft_edges(
    valid_rows: list[dict[str, Any]],
    assigned: list[list[dict[str, Any]]],
) -> dict[tuple[str, str], dict[str, float]]:
    relation_specs = [
        ("obs_to_r1", 0, 1),
        ("r1_to_goal", 1, 2),
        ("goal_to_r2", 2, 3),
        ("r2_to_strat", 3, 4),
    ]
    counts: dict[tuple[str, str], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    offset = 0
    for row in valid_rows:
        weight = float(row.get("terminal_reward", 0.0))
        if weight <= 0:
            weight = 1e-6
        for relation, src_idx, dst_idx in relation_specs:
            src_dist = assigned[offset + src_idx]
            dst_dist = assigned[offset + dst_idx]
            for su in src_dist:
                src = str(su.get("cluster_id", "")).strip()
                ps = float(su.get("prob", 0.0))
                if not src or ps <= 0:
                    continue
                for dv in dst_dist:
                    dst = str(dv.get("cluster_id", "")).strip()
                    pd = float(dv.get("prob", 0.0))
                    if not dst or pd <= 0:
                        continue
                    counts[(relation, src)][dst] += weight * ps * pd
        offset += 5
    return counts


def _blend_graph(
    graph_data: dict[str, Any],
    counts: dict[tuple[str, str], dict[str, float]],
    *,
    alpha: float,
) -> dict[str, Any]:
    old_probs: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    edge_extra: dict[tuple[str, str, str], dict[str, Any]] = {}
    for edge in graph_data.get("edges", []) or []:
        relation = str(edge.get("relation", "")).strip()
        src = str(edge.get("source", "")).strip()
        dst = str(edge.get("target", "")).strip()
        if not relation or not src or not dst:
            continue
        old_probs[(relation, src)][dst] = float(edge.get("prob", 0.0))
        edge_extra[(relation, src, dst)] = dict(edge)

    blended: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    key_set = set(old_probs.keys()) | set(counts.keys())
    for key in key_set:
        recent = counts.get(key, {})
        if recent:
            total = sum(recent.values())
            recent_probs = {dst: val / total for dst, val in recent.items() if val > 0}
        else:
            recent_probs = {}
        old = old_probs.get(key, {})
        dsts = set(old.keys()) | set(recent_probs.keys())
        if not dsts:
            continue
        merged = {
            dst: (1.0 - alpha) * float(old.get(dst, 0.0)) + alpha * float(recent_probs.get(dst, 0.0))
            for dst in dsts
        }
        denom = sum(max(v, 0.0) for v in merged.values())
        if denom <= 0:
            continue
        blended[key] = {dst: max(v, 0.0) / denom for dst, v in merged.items()}

    new_edges: list[dict[str, Any]] = []
    for (relation, src), dst_probs in blended.items():
        for dst, prob in sorted(dst_probs.items(), key=lambda x: -x[1]):
            row = dict(edge_extra.get((relation, src, dst), {}))
            row.update(
                {
                    "relation": relation,
                    "source": src,
                    "target": dst,
                    "prob": float(prob),
                }
            )
            new_edges.append(row)

    out = dict(graph_data)
    out["edges"] = new_edges
    return out


def _prune_graph_edges(
    graph_data: dict[str, Any],
    *,
    top_k: int,
    min_prob: float,
    min_count: float,
) -> dict[str, Any]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for edge in graph_data.get("edges", []) or []:
        relation = str(edge.get("relation", "")).strip()
        src = str(edge.get("source", "")).strip()
        dst = str(edge.get("target", "")).strip()
        if not relation or not src or not dst:
            continue
        grouped[(relation, src)].append(dict(edge))

    pruned_edges: list[dict[str, Any]] = []
    for (relation, src), edges in grouped.items():
        edges_sorted = sorted(
            edges,
            key=lambda e: (
                -float(e.get("prob", 0.0)),
                -float(e.get("count", 0.0)),
                str(e.get("target", "")),
            ),
        )
        candidates = edges_sorted[:top_k] if int(top_k) > 0 else edges_sorted
        kept = [
            e
            for e in candidates
            if float(e.get("prob", 0.0)) >= float(min_prob) and float(e.get("count", 0.0)) >= float(min_count)
        ]
        if not kept and edges_sorted:
            # Keep the best edge for each source even if thresholds would otherwise prune everything, to avoid breaking the chain.
            kept = [edges_sorted[0]]

        denom = sum(max(0.0, float(e.get("prob", 0.0))) for e in kept)
        for e in kept:
            row = dict(e)
            if denom > 0:
                row["prob"] = max(0.0, float(row.get("prob", 0.0))) / denom
            pruned_edges.append(row)

    out = dict(graph_data)
    out["edges"] = pruned_edges
    return out


async def _main_async(args: argparse.Namespace) -> None:
    root = repo_root()
    run_dir = (args.run_dir.expanduser().resolve() if args.run_dir else _default_run_dir(root, args.name))
    run_dir.mkdir(parents=True, exist_ok=True)

    rewarded_steps_out = (
        args.rewarded_steps_out.expanduser().resolve()
        if args.rewarded_steps_out
        else (run_dir / "rewarded_rollout_steps.jsonl")
    )
    trajectory_summary_out = (
        args.trajectory_summary_out.expanduser().resolve()
        if args.trajectory_summary_out
        else (run_dir / "rewarded_trajectory_summary.jsonl")
    )

    prompt_lookup = _build_prompt_lookup(args.dataset)
    trace_paths = _trace_paths_from_args(args.trace_dir, args.trace_file)
    if not trace_paths:
        raise SystemExit("No rollout trace files found.")

    events = _read_trace_events(trace_paths)
    trace_ids = {str(row.get("trace_id") or "").strip() for row in events if row.get("trace_id")}
    reward_map = _episode_reward_map(trace_ids)
    rewarded_events = _join_rewards(events, reward_map)
    if not rewarded_events:
        raise SystemExit("No rewarded rollout steps matched EpisodeLog data.")
    rewarded_events = _annotate_group_keys(rewarded_events, prompt_lookup=prompt_lookup)

    rewarded_steps_out.parent.mkdir(parents=True, exist_ok=True)
    with rewarded_steps_out.open("w", encoding="utf-8") as f:
        for row in rewarded_events:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    _write_trajectory_summary(rewarded_events, trajectory_summary_out)

    selected_trace_ids = _select_trace_ids(rewarded_events, args.top_pct, args.min_reward)
    selected_events = [row for row in rewarded_events if str(row.get("trace_id") or "") in selected_trace_ids]
    if not selected_events:
        raise SystemExit("No rollout steps selected for graph update.")

    graph_path = resolve_graph_path(args.graph, root=root)
    clusters_path = resolve_clusters_path(args.clusters, root=root)
    embeddings_path = resolve_embeddings_path(args.embeddings, root=root)
    from sotopia_fast.graph_utils import GraphRuntime

    runtime = GraphRuntime(
        root=root,
        graph_relpath=str(graph_path),
        clusters_relpath=str(clusters_path),
        embeddings_relpath=str(embeddings_path),
    )

    valid_rows, assigned = await _assign_step_distributions(runtime, selected_events)
    if not valid_rows:
        raise SystemExit("Selected rollout steps do not contain usable thinking nodes.")
    counts = _accumulate_soft_edges(valid_rows, assigned)

    with graph_path.open("r", encoding="utf-8") as f:
        graph_data = json.load(f)
    updated = _blend_graph(graph_data, counts, alpha=float(args.alpha))
    updated = _prune_graph_edges(
        updated,
        top_k=int(args.top_k),
        min_prob=float(args.min_prob),
        min_count=float(args.min_count),
    )

    graph_out = (run_dir / f"graph_schema__{_safe_name(args.name)}.json").resolve()
    with graph_out.open("w", encoding="utf-8") as f:
        json.dump(updated, f, ensure_ascii=False, indent=2)
    graph_png_path = (run_dir / f"graph_schema__{_safe_name(args.name)}.png").resolve()
    graph_png_error = _draw_graph_png_from_data(updated, graph_png_path)

    meta = {
        "run_dir": str(run_dir),
        "base_graph": str(graph_path),
        "rewarded_steps": str(rewarded_steps_out),
        "trajectory_summary": str(trajectory_summary_out),
        "selected_trace_count": len(selected_trace_ids),
        "selected_step_count": len(selected_events),
        "alpha": float(args.alpha),
        "top_pct": float(args.top_pct),
        "min_reward": args.min_reward,
        "top_k": int(args.top_k),
        "min_prob": float(args.min_prob),
        "min_count": float(args.min_count),
        "output_graph": str(graph_out),
        "graph_png": (str(graph_png_path) if graph_png_error is None else None),
        "graph_png_error": graph_png_error,
    }
    meta_path = (run_dir / "graph_update.meta.json").resolve()
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    if args.set_latest:
        write_latest_graph_pointer(graph_out, root=root)

    print(json.dumps(meta, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Update schema graph from rollout traces without overwriting base graph.")
    parser.add_argument("--trace-dir", type=Path, default=Path("result/rollout_traces"), help="Directory of rollout trace jsonl files.")
    parser.add_argument("--trace-file", type=Path, nargs="*", default=[], help="Optional explicit trace jsonl files.")
    parser.add_argument(
        "--rewarded-steps-out",
        type=Path,
        default=None,
        help="Joined rollout-step dataset with terminal rewards. Default: <run_dir>/rewarded_rollout_steps.jsonl",
    )
    parser.add_argument(
        "--trajectory-summary-out",
        type=Path,
        default=None,
        help="Per-trajectory reward/group summary for manual inspection. Default: <run_dir>/rewarded_trajectory_summary.jsonl",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Directory to store this update version (graph/meta/rewarded files). Default auto-generated under cluster/graph_versions/",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data_prepare/grpo_dataset_from_train_test_split.jsonl"),
        help="Optional macro training dataset used to recover existing prompt_id/group_id by prompt content.",
    )
    parser.add_argument("--graph", type=str, default="", help="Base graph path. Defaults to active/latest graph.")
    parser.add_argument("--clusters", type=str, default="", help="Clusters path.")
    parser.add_argument("--embeddings", type=str, default="", help="Embeddings cache path.")
    parser.add_argument("--name", type=str, default="macro_update", help="Version name suffix for the output graph.")
    parser.add_argument("--alpha", type=float, default=0.5, help="EMA-style blending ratio for recent transitions.")
    parser.add_argument("--top-pct", type=float, default=0.2, help="Top reward trajectory fraction used for graph update.")
    parser.add_argument("--min-reward", type=float, default=None, help="Optional minimum terminal reward filter.")
    parser.add_argument("--top-k", type=int, default=5, help="Per (relation, source) max out-edges to keep. Same default as baseline graph builder.")
    parser.add_argument("--min-prob", type=float, default=0.0, help="Minimum edge probability threshold. Same default as baseline graph builder.")
    parser.add_argument("--min-count", type=float, default=0.0, help="Minimum edge count threshold. Same default as baseline graph builder.")
    parser.add_argument("--set-latest", action="store_true", help="Update latest graph pointer to the newly generated graph.")
    args = parser.parse_args()
    asyncio.run(_main_async(args))


if __name__ == "__main__":
    main()

# python 09_update_graph_from_rollouts.py --trace-file output/rollout_traces/traj_20260414_172654.jsonl --set-latest 
