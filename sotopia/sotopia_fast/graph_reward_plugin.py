from __future__ import annotations

import math
import os
import re
import time

import numpy as np
from swift.rewards.orm import ORM, orms


from sotopia_fast.graph_artifacts import (
    repo_root,
    resolve_clusters_path,
    resolve_embeddings_path,
    resolve_graph_path,
)
from sotopia_fast.graph_reward import _expected_transition
from sotopia_fast.graph_utils import GraphRuntime
from sotopia_fast.response import get_embedding


_THINKING_RE = re.compile(r"(?is)<thinking>(.*?)</thinking>")
_ARGUMENT_RE = re.compile(r"(?is)<argument>(.*?)</argument>")


def _extract_nodes_and_argument(raw: str) -> tuple[dict[str, str], str]:
    text = (raw or "").strip()
    thinking_match = _THINKING_RE.search(text)
    argument_match = _ARGUMENT_RE.search(text)
    if not thinking_match or not argument_match:
        raise ValueError("missing thinking or argument block")

    body = thinking_match.group(1).strip()
    argument = argument_match.group(1).strip()
    if not body or not argument:
        raise ValueError("empty thinking or argument block")

    label_patterns: list[tuple[str, str]] = [
        ("Observation", r"observation"),
        ("Inference_1", r"inference_1"),
        ("Partner_state", r"(?:partner_state|opponent_goal)"),
        ("Inference_2", r"inference_2"),
        ("Strategy", r"strategy"),
    ]
    matches: list[tuple[str, int, int]] = []
    for std_label, pat in label_patterns:
        mm = re.search(rf"(?im)^\s*{pat}\s*(?::|\uFF1A)\s*", body)
        if not mm:
            raise ValueError(f"missing node: {std_label}")
        matches.append((std_label, mm.start(), mm.end()))
    matches.sort(key=lambda x: x[1])

    nodes: dict[str, str] = {}
    for i, (label, _s, end) in enumerate(matches):
        next_start = matches[i + 1][1] if i + 1 < len(matches) else len(body)
        value = body[end:next_start].strip()
        if not value:
            raise ValueError(f"empty node: {label}")
        nodes[label] = value
    return nodes, argument


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return -1.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
    return float(np.dot(a, b) / denom)


def _reward_wall_debug(name: str, t0: float, n_completions: int) -> None:
    elapsed = time.perf_counter() - t0
    rank = os.environ.get("LOCAL_RANK", os.environ.get("RANK", "?"))
    print(
        f"[{name}] wall_s={elapsed:.4f} n_completions={n_completions} rank={rank}",
        flush=True,
    )


def _cosine_to_log_score(sim: float, eps: float = 1e-6) -> float:
    # Map cosine from [-1, 1] to a probability-like score in [0, 1], then log-scale it.
    prob = max((float(sim) + 1.0) / 2.0, eps)
    return float(math.log(prob))


class _MicroRewardBase(ORM):
    def __init__(self, args=None):
        self.args = args
        root = repo_root()
        graph_path = resolve_graph_path(root=root)
        clusters_path = resolve_clusters_path(root=root)
        embeddings_path = resolve_embeddings_path(root=root)
        self.runtime = GraphRuntime(
            root=root,
            graph_relpath=str(graph_path),
            clusters_relpath=str(clusters_path),
            embeddings_relpath=str(embeddings_path),
        )


class SchemaTransitionReward(_MicroRewardBase):
    async def __call__(self, completions, **kwargs):
        del kwargs
        t0 = time.perf_counter()
        parsed_rows: list[tuple[dict[str, str], str] | None] = []
        texts: list[str] = []
        roles: list[str] = []
        for completion in completions:
            try:
                nodes, argument = _extract_nodes_and_argument(str(completion or ""))
            except Exception:
                parsed_rows.append(None)
                continue
            parsed_rows.append((nodes, argument))
            texts.extend(
                [
                    nodes["Observation"],
                    nodes["Inference_1"],
                    nodes["Partner_state"],
                    nodes["Inference_2"],
                    nodes["Strategy"],
                ]
            )
            roles.extend(["obs", "r1", "goal", "r2", "strat"])

        if not texts:
            _reward_wall_debug("SchemaTransitionReward", t0, len(completions))
            return [-10.0 for _ in completions]

        assigned = await self.runtime.assign_many_nodes_to_clusters(
            texts=texts,
            roles=roles,
            top_neighbors=32,
            top_clusters=3,
            embedding_batch_size=256,
        )

        out: list[float] = []
        offset = 0
        eps = 1e-6
        for row in parsed_rows:
            if row is None:
                out.append(-10.0)
                continue
            obs_d = assigned[offset + 0]
            r1_d = assigned[offset + 1]
            goal_d = assigned[offset + 2]
            r2_d = assigned[offset + 3]
            strat_d = assigned[offset + 4]
            offset += 5

            trans = [
                _expected_transition(self.runtime, relation="obs_to_r1", src_dist=obs_d, dst_dist=r1_d, eps=eps),
                _expected_transition(self.runtime, relation="r1_to_goal", src_dist=r1_d, dst_dist=goal_d, eps=eps),
                _expected_transition(self.runtime, relation="goal_to_r2", src_dist=goal_d, dst_dist=r2_d, eps=eps),
                _expected_transition(self.runtime, relation="r2_to_strat", src_dist=r2_d, dst_dist=strat_d, eps=eps),
            ]
            score = float(sum(math.log(max(v, eps)) for v in trans) / 4.0)
            out.append(score)
        _reward_wall_debug("SchemaTransitionReward", t0, len(completions))
        return out


class SchemaConsistencyReward(_MicroRewardBase):
    async def __call__(self, completions, **kwargs):
        del kwargs
        t0 = time.perf_counter()
        pairs: list[tuple[str, str] | None] = []
        embed_inputs: list[str] = []
        for completion in completions:
            try:
                nodes, argument = _extract_nodes_and_argument(str(completion or ""))
            except Exception:
                pairs.append(None)
                continue
            strategy = nodes["Strategy"]
            pairs.append((strategy, argument))
            embed_inputs.append(strategy)
            embed_inputs.append(argument)

        if not embed_inputs:
            _reward_wall_debug("SchemaConsistencyReward", t0, len(completions))
            return [-1.0 for _ in completions]

        resp = await get_embedding(model=self.runtime._embedding_model, input=embed_inputs)
        vecs: list[np.ndarray] = []
        for item in resp:
            vec = getattr(item, "embedding", None)
            if vec is None and isinstance(item, dict):
                vec = item.get("embedding")
            if isinstance(vec, list):
                vecs.append(np.array([float(x) for x in vec], dtype="float32"))

        out: list[float] = []
        idx = 0
        for pair in pairs:
            if pair is None or idx + 1 >= len(vecs):
                out.append(-1.0)
                continue
            sim = _cosine_similarity(vecs[idx], vecs[idx + 1])
            idx += 2
            out.append(_cosine_to_log_score(sim))
        _reward_wall_debug("SchemaConsistencyReward", t0, len(completions))
        return out


orms["schema_transition_reward"] = SchemaTransitionReward
orms["schema_consistency_reward"] = SchemaConsistencyReward
