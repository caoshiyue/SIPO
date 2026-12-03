from __future__ import annotations

import math
import re
from typing import Any, Iterable

from .graph_utils import GraphRuntime


_THINKING_RE = re.compile(r"(?is)<thinking>(.*?)</thinking>")


def _extract_thinking_nodes(raw: str) -> dict[str, str]:
    """Parse the five-node `<thinking>` block used by `SIPO_Agent_v2`.

    Returns these keys:
      `Observation`, `Inference_1`, `Partner_state`, `Inference_2`, `Strategy`
    """
    raw = (raw or "").strip()
    m = _THINKING_RE.search(raw)
    if not m:
        raise ValueError("missing thinking block")
    body = m.group(1).strip()
    if not body:
        raise ValueError("empty thinking block")

    label_patterns: list[tuple[str, str]] = [
        ("Observation", r"observation"),
        ("Inference_1", r"inference_1"),
        ("Partner_state", r"(?:partner_state|opponent_goal)"),
        ("Inference_2", r"inference_2"),
        ("Strategy", r"strategy"),
    ]
    matches: list[tuple[str, int, int]] = []
    for std_label, pat in label_patterns:
        mm = re.search(rf"(?im)^\s*{pat}\s*[:：]\s*", body)
        if not mm:
            raise ValueError(f"missing thinking node: {std_label}")
        matches.append((std_label, mm.start(), mm.end()))
    matches.sort(key=lambda x: x[1])

    out: dict[str, str] = {}
    for i, (label, _s, header_end) in enumerate(matches):
        next_start = matches[i + 1][1] if i + 1 < len(matches) else len(body)
        val = body[header_end:next_start].strip()
        if not val:
            raise ValueError(f"empty thinking node: {label}")
        out[label] = val
    return out


def _assistant_messages(messages: list[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    for m in messages or []:
        if m.get("role") != "assistant":
            continue
        c = m.get("content", "")
        if isinstance(c, str) and c.strip():
            out.append(c)
    return out


def _geo_mean(values: Iterable[float], *, eps: float) -> float:
    logs: list[float] = []
    for v in values:
        vv = max(float(v), float(eps))
        logs.append(math.log(vv))
    if not logs:
        return 0.0
    return float(math.exp(sum(logs) / len(logs)))


def _expected_transition(
    runtime: GraphRuntime,
    *,
    relation: str,
    src_dist: list[dict[str, Any]],
    dst_dist: list[dict[str, Any]],
    eps: float,
) -> float:
    s = 0.0
    for su in src_dist:
        src = str(su.get("cluster_id", "")).strip()
        try:
            ps = float(su.get("prob", 0.0))
        except Exception:
            ps = 0.0
        if not src or ps <= 0:
            continue
        for dv in dst_dist:
            dst = str(dv.get("cluster_id", "")).strip()
            try:
                pd = float(dv.get("prob", 0.0))
            except Exception:
                pd = 0.0
            if not dst or pd <= 0:
                continue
            p_edge = runtime.edge_prob(relation=relation, src=src, dst=dst)
            s += ps * max(p_edge, eps) * pd
    return float(s)


async def graph_rewards_for_batch(
    *,
    runtime: GraphRuntime,
    messages_batch: list[list[dict[str, Any]]],
    top_neighbors: int = 32,
    top_clusters: int = 3,
    eps: float = 1e-6,
    embedding_batch_size: int = 256,
) -> list[float]:
    """Compute GraphReward for a batch of episodes (one scalar per episode)."""
    # 1) Parse the five-node text for each assistant turn in each episode.
    #    `turn_nodes[i] = list[dict{role->text}]` for episode `i`.
    turn_nodes: list[list[dict[str, str]]] = []
    for messages in messages_batch:
        turns: list[dict[str, str]] = []
        for raw in _assistant_messages(messages):
            try:
                nodes = _extract_thinking_nodes(raw)
            except Exception:
                continue
            turns.append(
                {
                    "obs": nodes["Observation"],
                    "r1": nodes["Inference_1"],
                    "goal": nodes["Partner_state"],
                    "r2": nodes["Inference_2"],
                    "strat": nodes["Strategy"],
                }
            )
        turn_nodes.append(turns)

    # 2) Collect all texts for batch embedding + cluster assignment.
    flat_texts: list[str] = []
    flat_roles: list[str] = []
    # Record the starting offset of each turn in the flattened list
    # (fixed length of 5).
    offsets: list[list[int]] = []
    for ep_turns in turn_nodes:
        ep_offsets: list[int] = []
        for t in ep_turns:
            ep_offsets.append(len(flat_texts))
            for role in ["obs", "r1", "goal", "r2", "strat"]:
                flat_texts.append(t[role])
                flat_roles.append(role)
        offsets.append(ep_offsets)

    if not flat_texts:
        return [0.0 for _ in messages_batch]

    assigned = await runtime.assign_many_nodes_to_clusters(
        texts=flat_texts,
        roles=flat_roles,
        top_neighbors=top_neighbors,
        top_clusters=top_clusters,
        embedding_batch_size=embedding_batch_size,
    )

    # 3) For each episode: compute the geometric mean of the 4 transitions per
    #    turn, then average across turns within the episode.
    out: list[float] = []
    for ep_idx, ep_turns in enumerate(turn_nodes):
        if not ep_turns:
            out.append(0.0)
            continue
        turn_scores: list[float] = []
        for t_idx, _t in enumerate(ep_turns):
            base = offsets[ep_idx][t_idx]
            obs_d = assigned[base + 0]
            r1_d = assigned[base + 1]
            goal_d = assigned[base + 2]
            r2_d = assigned[base + 3]
            strat_d = assigned[base + 4]

            r01 = _expected_transition(runtime, relation="obs_to_r1", src_dist=obs_d, dst_dist=r1_d, eps=eps)
            r12 = _expected_transition(runtime, relation="r1_to_goal", src_dist=r1_d, dst_dist=goal_d, eps=eps)
            r23 = _expected_transition(runtime, relation="goal_to_r2", src_dist=goal_d, dst_dist=r2_d, eps=eps)
            r34 = _expected_transition(runtime, relation="r2_to_strat", src_dist=r2_d, dst_dist=strat_d, eps=eps)
            turn_scores.append(_geo_mean([r01, r12, r23, r34], eps=eps))

        out.append(float(sum(turn_scores) / max(1, len(turn_scores))))
    return out
