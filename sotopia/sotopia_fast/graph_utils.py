from __future__ import annotations

import asyncio
import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from .prompts import (

    TEACHER_PROMPT_WITH_PATHS_TEMPLATE,
    GOT_REASONING_PROMPT_TEMPLATE_2,
)
from .response import openai_response, get_embedding
from .utils import extract_json

OBS_MATCH_MODEL = "openai:gpt-4o-mini"
DEFAULT_REASONING_MODEL = "openai:gpt-4o"
_GRAPH_RUNTIME_CACHE: dict[tuple[str, str, str], dict[str, Any]] = {}


def _parse_json_block(text: str) -> dict[str, Any] | None:
    try:
        obj = extract_json(text, first=False)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def load_graph_runtime(
    *,
    root: Path | None = None,
    graph_relpath: str = "cluster/graph_schema.json",
    clusters_relpath: str = "cluster/clusters.json",
) -> dict[str, Any]:
    root = root or Path(__file__).resolve().parents[1]
    cache_key = (str(root), graph_relpath, clusters_relpath)
    cached = _GRAPH_RUNTIME_CACHE.get(cache_key)
    if cached is not None:
        return cached

    graph_path = root / graph_relpath
    clusters_path = root / clusters_relpath
    if not graph_path.exists() or not clusters_path.exists():
        raise RuntimeError("Required cluster files for graph utils do not exist")

    with graph_path.open("r", encoding="utf-8") as f:
        graph_data = json.load(f)
    with clusters_path.open("r", encoding="utf-8") as f:
        clusters = json.load(f)

    node_labels = {n["id"]: n.get("label", n["id"]) for n in graph_data.get("nodes", [])}
    observation_nodes = [
        {
            "id": str(n.get("id", "")),
            "label": str(n.get("label", n.get("id", ""))),
        }
        for n in graph_data.get("nodes", [])
        if str(n.get("type", "")) == "observation"
    ]
    edges = build_edge_index(graph_data)
    obs_ttc = (clusters.get("obs") or {}).get("text_to_cluster") or {}
    candidate_obs_texts = list(obs_ttc.keys())

    runtime = {
        "root": root,
        "graph_data": graph_data,
        "clusters": clusters,
        "node_labels": node_labels,
        "observation_nodes": observation_nodes,
        "edges": edges,
        "obs_text_to_cluster": obs_ttc,
        "candidate_obs_texts": candidate_obs_texts,
    }
    _GRAPH_RUNTIME_CACHE[cache_key] = runtime
    return runtime


class GraphRuntime:
    """
    Graph runtime: load the schema/clusters once in `__init__`, then obtain reasoning chains through `get_reasoning_chain`.
    Intended for `GraphCOTAgent` and similar users; each batch creates a new instance, so no cross-process graph synchronization is needed.
    """

    def __init__(
        self,
        *,
        root: Path | None = None,
        graph_relpath: str = "cluster/graph_schema.json",
        clusters_relpath: str = "cluster/clusters.json",
        embeddings_relpath: str = "cluster/node_embeddings.npz",
        embedding_model: str = "openai:text-embedding-3-large",
        subsample_ratio: float = 0.25,
    ) -> None:
        self._runtime = load_graph_runtime(
            root=root,
            graph_relpath=graph_relpath,
            clusters_relpath=clusters_relpath,
        )
        self._root = root or Path(__file__).resolve().parents[1]
        self._embeddings_path = self._root / embeddings_relpath
        self._embedding_model = embedding_model
        self._subsample_ratio = subsample_ratio
        # role -> {"texts": [...], "embeddings": np.ndarray[N,D], "clusters": [...]}
        self._role_embeddings: dict[str, dict[str, Any]] = {}
        # (relation, src, dst) -> probability
        self._edge_prob: dict[tuple[str, str, str], float] = {}
        # Load only offline-computed embeddings from disk; do not call any LLM API during synchronous initialization.
        self._load_or_build_embeddings()
        self._build_edge_prob_map()

    def _build_edge_prob_map(self) -> None:
        graph_data = self._runtime.get("graph_data") or {}
        edge_prob: dict[tuple[str, str, str], float] = {}
        for e in graph_data.get("edges", []) or []:
            rel = str(e.get("relation", "")).strip()
            src = str(e.get("source", "")).strip()
            dst = str(e.get("target", "")).strip()
            if not rel or not src or not dst:
                continue
            try:
                p = float(e.get("prob", 0.0))
            except Exception:
                p = 0.0
            edge_prob[(rel, src, dst)] = p
        self._edge_prob = edge_prob

    def edge_prob(self, *, relation: str, src: str, dst: str) -> float:
        return float(self._edge_prob.get((relation, src, dst), 0.0))

    async def get_reasoning_chain(
        self,
        *,
        agent: str,
        history: str,
        agent_goal: str,
        obs_match_model: str = OBS_MATCH_MODEL,
        reasoning_model: str = DEFAULT_REASONING_MODEL,
        top_paths: int = 1,
    ) -> str:
        """
        Standard Graph-COT pipeline:
        1) `select_top_observations_with_weights` selects several observation nodes
        2) `enumerate_complete_paths` enumerates full paths from those obs nodes and sorts them by weighted score
        3) `format_path_block` formats the selected path into `path_block`
        4) `rewrite_weighted_cot_with_model` verbalizes the reasoning text based on `path_block`
        Return an empty string when the pipeline fails or no path exists.
        """
        observation_nodes = self._runtime["observation_nodes"]
        edges = self._runtime["edges"]
        node_labels = self._runtime["node_labels"]

        # 1) Select observation nodes with weights.
        weighted_obs = await select_top_observations_with_weights(
            agent=agent,
            history=history,
            observation_nodes=observation_nodes,
            model=obs_match_model,
        )
        if not weighted_obs:
            return ""

        # 2) Enumerate all full paths and sort them by score.
        all_paths: list[dict[str, Any]] = []
        for row in weighted_obs:
            all_paths.extend(
                enumerate_complete_paths(
                    row["id"],
                    float(row.get("weight", 1.0)),
                    edges,
                )
            )
        if not all_paths:
            return ""

        all_paths.sort(key=lambda x: -float(x["score"]))
        # Select `top_paths` completely distinct paths: no node ID may repeat
        # across different paths. (If paths do not reuse nodes, their `obs_id`
        # values are also necessarily different.)
        selected_paths: list[dict[str, Any]] = []
        used_nodes: set[str] = set()
        for p in all_paths:
            path_nodes = {
                str(p.get("obs_id", "")),
                str(p.get("r1_id", "")),
                str(p.get("goal_id", "")),
                str(p.get("r2_id", "")),
                str(p.get("strat_id", "")),
            }
            # Skip the path if some IDs are missing (avoid treating empty
            # strings as reused nodes).
            if "" in path_nodes:
                continue
            if used_nodes.intersection(path_nodes):
                continue
            selected_paths.append(p)
            used_nodes.update(path_nodes)
            if len(selected_paths) >= top_paths:
                break

        # It may still be impossible to select `top_paths`; in that case, return
        # the best selected subset.
        if not selected_paths:
            return ""

        # 3) Build `path_block`.
        path_block, _templates = format_path_block(selected_paths, node_labels)
        if not path_block:
            return ""

        # 4) Rewrite the reasoning text.
        try:
            return await rewrite_weighted_cot_with_model(
                agent=agent,
                history=history,
                agent_goal=agent_goal,
                path_block=path_block,
                model=reasoning_model,
            )
        except Exception:
            # Fallback: return the first path template directly.
            p = selected_paths[0]
            return build_cot_template(
                node_labels.get(p["obs_id"], p["obs_id"]),
                node_labels.get(p["r1_id"], p["r1_id"]),
                node_labels.get(p["goal_id"], p["goal_id"]),
                node_labels.get(p["r2_id"], p["r2_id"]),
                node_labels.get(p["strat_id"], p["strat_id"]),
            )

    # ---------- Embeddings & cluster assignment ----------

    def _load_or_build_embeddings(self) -> None:
        """Load the embeddings cache from disk only; keep empty if it does not exist.

        `embeddings.npz` structure:
          - `roles`: `np.array[list[str]]`
          - For each role:
              `f"{role}_texts"`: `np.array([...], dtype=object)`
              `f"{role}_emb"`: `np.ndarray[N, D]`
              `f"{role}_clusters"`: `np.array([...], dtype=object)`
        """
        if not self._embeddings_path.exists():
            return
        data = np.load(self._embeddings_path, allow_pickle=True)
        roles = list(data["roles"])
        for role in roles:
            texts = list(data[f"{role}_texts"])
            embs = np.asarray(data[f"{role}_emb"], dtype="float32")
            clusters = list(data[f"{role}_clusters"])
            if embs.ndim == 2 and embs.shape[0] > 0:
                base_norm = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8)
            else:
                base_norm = np.zeros_like(embs, dtype="float32")
            self._role_embeddings[role] = {
                "texts": texts,
                "embeddings": embs,
                "clusters": clusters,
                "base_norm": base_norm,
            }

    async def assign_new_node_to_clusters(
        self,
        *,
        text: str,
        role: str,
        top_neighbors: int = 32,
        top_clusters: int = 3,
    ) -> list[dict[str, Any]]:
        """Map a new node text to existing clusters via embeddings and return the
        top `top_clusters` candidate clusters.

        - `role` must be one of `"obs"` / `"goal"` / `"r1"` / `"r2"` / `"strat"`
        - Use node embeddings sampled by role for KNN
        - Weight neighbors by similarity and normalize the weighted sum as each
          cluster's probability
        """
        role = role.strip()
        info = self._role_embeddings.get(role)
        if not info:
            return []

        base_embs: np.ndarray = info["embeddings"]
        clusters: list[str] = info["clusters"]
        if base_embs.size == 0:
            return []

        # Compute the new node embedding (async LLM API call).
        resp = await get_embedding(model=self._embedding_model, input=[text])
        if not resp:
            return []
        item0 = resp[0]
        vec = getattr(item0, "embedding", None)
        if vec is None and isinstance(item0, dict):
            vec = item0.get("embedding")
        if not isinstance(vec, list):
            return []
        new_emb = np.array([float(x) for x in vec], dtype="float32")
        new_norm = new_emb / (np.linalg.norm(new_emb) + 1e-8)
        base_norm = base_embs / (np.linalg.norm(base_embs, axis=1, keepdims=True) + 1e-8)
        sims = base_norm @ new_norm

        # Keep the top `top_neighbors` nearest neighbors.
        if top_neighbors < len(sims):
            idx = np.argpartition(-sims, top_neighbors)[:top_neighbors]
        else:
            idx = np.arange(len(sims))
        neighbor_sims = sims[idx]
        neighbor_clusters = [clusters[int(i)] for i in idx]

        # Aggregate weighted similarity by cluster.
        cluster_scores: dict[str, float] = {}
        for c, s in zip(neighbor_clusters, neighbor_sims):
            cluster_scores[c] = cluster_scores.get(c, 0.0) + float(max(s, 0.0))
        if not cluster_scores:
            return []

        total = sum(cluster_scores.values())
        if total <= 0:
            total = 1.0
        items = [(cid, score / total) for cid, score in cluster_scores.items()]
        items.sort(key=lambda x: -x[1])
        top = items[:top_clusters]
        return [{"cluster_id": cid, "prob": prob} for cid, prob in top]

    def assign_vector_to_clusters(
        self,
        *,
        vector: np.ndarray,
        role: str,
        top_neighbors: int = 32,
        top_clusters: int = 3,
    ) -> list[dict[str, Any]]:
        """Same as `assign_new_node_to_clusters`, but reuse a precomputed embedding vector
        to avoid duplicate online requests."""
        role = role.strip()
        info = self._role_embeddings.get(role)
        if not info:
            return []

        base_embs: np.ndarray = info["embeddings"]
        base_norm: np.ndarray = info.get("base_norm")
        clusters: list[str] = info["clusters"]
        if base_embs.size == 0:
            return []
        if base_norm is None or base_norm.shape != base_embs.shape:
            base_norm = base_embs / (np.linalg.norm(base_embs, axis=1, keepdims=True) + 1e-8)
            info["base_norm"] = base_norm

        vec = vector.astype("float32")
        new_norm = vec / (np.linalg.norm(vec) + 1e-8)
        sims = base_norm @ new_norm

        if top_neighbors < len(sims):
            idx = np.argpartition(-sims, top_neighbors)[:top_neighbors]
        else:
            idx = np.arange(len(sims))
        neighbor_sims = sims[idx]
        neighbor_clusters = [clusters[int(i)] for i in idx]

        cluster_scores: dict[str, float] = {}
        for c, s in zip(neighbor_clusters, neighbor_sims):
            cluster_scores[c] = cluster_scores.get(c, 0.0) + float(max(s, 0.0))
        if not cluster_scores:
            return []

        total = sum(cluster_scores.values())
        if total <= 0:
            total = 1.0
        items = [(cid, score / total) for cid, score in cluster_scores.items()]
        items.sort(key=lambda x: -x[1])
        top = items[:top_clusters]
        return [{"cluster_id": cid, "prob": prob} for cid, prob in top]

    async def assign_many_nodes_to_clusters(
        self,
        *,
        texts: list[str],
        roles: list[str],
        top_neighbors: int = 32,
        top_clusters: int = 3,
        embedding_batch_size: int = 256,
        embedding_concurrency: int = 8,
    ) -> list[list[dict[str, Any]]]:
        """Batch node mapping: one or a few embedding requests plus local batch
        similarity computation.

        - `texts` and `roles` must have the same length; `role` is one of
          `"obs"` / `"r1"` / `"goal"` / `"r2"` / `"strat"`
        - Returns the Top-K cluster probability distribution aligned with `texts`
        """
        if not texts:
            return []
        if len(texts) != len(roles):
            raise ValueError("texts and roles must have same length")

        outputs: list[list[dict[str, Any]]] = [[] for _ in range(len(texts))]

        def _assign_batch_vectors(batch_start: int, vecs: list[np.ndarray]) -> None:
            role_to_local_idx: dict[str, list[int]] = {}
            for j in range(len(vecs)):
                role = str(roles[batch_start + j]).strip()
                role_to_local_idx.setdefault(role, []).append(j)

            for role, local_idxs in role_to_local_idx.items():
                info = self._role_embeddings.get(role)
                if not info:
                    continue
                base_embs: np.ndarray = info["embeddings"]
                base_norm: np.ndarray = info.get("base_norm")
                clusters: list[str] = info["clusters"]
                if base_embs.ndim != 2 or base_embs.shape[0] == 0:
                    continue
                if base_norm is None or base_norm.shape != base_embs.shape:
                    base_norm = base_embs / (np.linalg.norm(base_embs, axis=1, keepdims=True) + 1e-8)
                    info["base_norm"] = base_norm

                dim = int(base_embs.shape[1]) if base_embs.ndim == 2 else 0
                valid_local: list[int] = []
                mat: list[np.ndarray] = []
                for j in local_idxs:
                    v = vecs[j]
                    if isinstance(v, np.ndarray) and v.ndim == 1 and v.shape[0] == dim:
                        valid_local.append(j)
                        mat.append(v.astype("float32", copy=False))
                if not mat:
                    continue

                batch_vecs = np.stack(mat, axis=0)
                batch_norm = batch_vecs / (np.linalg.norm(batch_vecs, axis=1, keepdims=True) + 1e-8)
                sims = batch_norm @ base_norm.T  # [B, N]

                n_base = int(sims.shape[1])
                if n_base <= 0:
                    continue
                k = min(max(1, int(top_neighbors)), n_base)
                if k < n_base:
                    nn_idx = np.argpartition(-sims, k - 1, axis=1)[:, :k]
                else:
                    nn_idx = np.tile(np.arange(n_base), (sims.shape[0], 1))

                for r, j in enumerate(valid_local):
                    cluster_scores: dict[str, float] = {}
                    row_idx = nn_idx[r]
                    for base_i in row_idx:
                        sim = float(sims[r, int(base_i)])
                        if sim <= 0:
                            continue
                        cid = clusters[int(base_i)]
                        cluster_scores[cid] = cluster_scores.get(cid, 0.0) + sim
                    if not cluster_scores:
                        continue
                    total = sum(cluster_scores.values())
                    if total <= 0:
                        total = 1.0
                    items = [(cid, score / total) for cid, score in cluster_scores.items()]
                    items.sort(key=lambda x: -x[1])
                    outputs[batch_start + j] = [
                        {"cluster_id": cid, "prob": prob}
                        for cid, prob in items[: max(1, int(top_clusters))]
                    ]

        batch_size = max(1, int(embedding_batch_size))
        concurrency = max(1, int(embedding_concurrency))
        semaphore = asyncio.Semaphore(concurrency)

        async def _embed_batch(batch_start: int, batch_end: int) -> tuple[int, list[np.ndarray]]:
            batch_texts = texts[batch_start:batch_end]
            async with semaphore:
                resp = await get_embedding(model=self._embedding_model, input=batch_texts)
            vecs: list[np.ndarray] = []
            for item in resp:
                vec = getattr(item, "embedding", None)
                if vec is None and isinstance(item, dict):
                    vec = item.get("embedding")
                if isinstance(vec, list):
                    vecs.append(np.array([float(x) for x in vec], dtype="float32"))
            if len(vecs) != len(batch_texts):
                vecs = [np.zeros((1,), dtype="float32") for _ in batch_texts]
            return batch_start, vecs

        tasks: list[asyncio.Task[tuple[int, list[np.ndarray]]]] = []
        for batch_start in range(0, len(texts), batch_size):
            batch_end = min(len(texts), batch_start + batch_size)
            tasks.append(asyncio.create_task(_embed_batch(batch_start, batch_end)))

        for fut in asyncio.as_completed(tasks):
            batch_start, vecs = await fut
            _assign_batch_vectors(batch_start, vecs)

        return outputs


def build_edge_index(graph_data: dict[str, Any]) -> dict[str, dict[str, list[tuple[str, float]]]]:
    index: dict[str, dict[str, list[tuple[str, float]]]] = {}
    for e in graph_data.get("edges", []):
        rel = e.get("relation", "")
        src = e.get("source", "")
        tgt = e.get("target", "")
        prob = float(e.get("prob", 0))
        if rel and src and tgt:
            index.setdefault(rel, {}).setdefault(src, []).append((tgt, prob))
    return index


async def build_role_embeddings(
    *,
    root: Path | None = None,
    graph_relpath: str = "cluster/graph_schema.json",
    clusters_relpath: str = "cluster/clusters.json",
    embeddings_relpath: str = "cluster/node_embeddings.npz",
    embedding_model: str = "openai:text-embedding-3-large",
    subsample_ratio: float = 0.25,
) -> None:
    """Build the node embedding cache offline (stratified by role) and write it to an `npz` file.

    Example usage (in a script):
      import asyncio
      from sotopia_fast.graph_utils import build_role_embeddings
      asyncio.run(build_role_embeddings())
    """
    root = root or Path(__file__).resolve().parents[1]
    emb_path = root / embeddings_relpath
    # Return immediately if the embedding file already exists.
    if emb_path.exists():
        return
    runtime = load_graph_runtime(
        root=root,
        graph_relpath=graph_relpath,
        clusters_relpath=clusters_relpath,
    )
    clusters = runtime["clusters"]
    roles = ["obs", "goal", "r1", "r2", "strat"]

    role_texts: dict[str, list[str]] = {}
    role_clusters: dict[str, list[str]] = {}

    for role in roles:
        role_map = (clusters.get(role) or {}).get("text_to_cluster") or {}
        items = list(role_map.items())
        if not items:
            continue
        random.shuffle(items)
        keep = max(1, int(len(items) * subsample_ratio))
        sampled = items[:keep]
        texts, cls = zip(*sampled)
        role_texts[role] = list(texts)
        role_clusters[role] = list(cls)

    # Call the embedding API asynchronously.
    async def _embed_batch(texts_batch: list[str]) -> np.ndarray:
        if not texts_batch:
            return np.zeros((0, 1), dtype="float32")
        resp = await get_embedding(model=embedding_model, input=texts_batch)
        vecs: list[list[float]] = []
        for item in resp:
            vec = getattr(item, "embedding", None)
            if vec is None and isinstance(item, dict):
                vec = item.get("embedding")
            if isinstance(vec, list):
                vecs.append([float(x) for x in vec])
        return np.array(vecs, dtype="float32") if vecs else np.zeros((0, 1), dtype="float32")



    role_embeddings: dict[str, dict[str, Any]] = {}
    for role, texts in role_texts.items():
        embs = await _embed_batch(texts)
        role_embeddings[role] = {
            "texts": texts,
            "embeddings": embs,
            "clusters": role_clusters[role],
        }

    # Write the cache to disk.
    emb_path = root / embeddings_relpath
    save_data: dict[str, Any] = {
        "roles": np.array(list(role_embeddings.keys()), dtype=object),
    }
    for role, info in role_embeddings.items():
        save_data[f"{role}_texts"] = np.array(info["texts"], dtype=object)
        save_data[f"{role}_emb"] = info["embeddings"]
        save_data[f"{role}_clusters"] = np.array(info["clusters"], dtype=object)
    emb_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(emb_path, **save_data)


def _sample_next(node: str, edges: dict[str, list[tuple[str, float]]], top_k: int) -> str | None:
    cands = edges.get(node, [])
    if not cands:
        return None
    cands = sorted(cands, key=lambda x: -x[1])[:top_k]
    probs = np.array([c[1] for c in cands], dtype="float64")
    probs = probs / (probs.sum() + 1e-8)
    idx = random.choices(range(len(cands)), weights=probs, k=1)[0]
    return cands[idx][0]


def activate_q1_path(
    obs_id: str,
    edges: dict[str, dict[str, list[tuple[str, float]]]],
    top_k: int,
) -> tuple[str, str, str] | None:
    r1_id = _sample_next(obs_id, edges.get("obs_to_r1", {}), top_k)
    if not r1_id:
        return None
    goal_id = _sample_next(r1_id, edges.get("r1_to_goal", {}), top_k)
    if not goal_id:
        return None
    return (obs_id, r1_id, goal_id)


def activate_q2_path(
    obs_id: str,
    goal_id: str,
    edges: dict[str, dict[str, list[tuple[str, float]]]],
    top_k: int,
) -> tuple[str, str] | None:
    goal_to_r2 = edges.get("goal_to_r2", {}).get(goal_id, [])
    if not goal_to_r2:
        return None
    cands = sorted(goal_to_r2, key=lambda x: -x[1])[:top_k]
    probs = np.array([c[1] for c in cands], dtype="float64")
    probs = probs / (probs.sum() + 1e-8)
    idx = random.choices(range(len(cands)), weights=probs, k=1)[0]
    r2_id = cands[idx][0]
    strat_id = _sample_next(r2_id, edges.get("r2_to_strat", {}), top_k)
    if not strat_id:
        return None
    return (r2_id, strat_id)


def build_cot_template(
    obs_label: str,
    r1_label: str,
    goal_label: str,
    r2_label: str,
    strat_label: str,
) -> str:
    return (
        f"Having Observed {obs_label}, it indicates that {r1_label}. "
        f"Consequently, the partner state may be {goal_label}, which implies {r2_label}. "
        f"Therefore, I should {strat_label}."
    )


def build_reasoning_prompt(
    *,
    agent: str,
    history: str,
    agent_goal: str,
    turn_number: int = 0,
) -> str:

    return GOT_REASONING_PROMPT_TEMPLATE_2.format(
        agent=agent,
        history=history,
        turn_number=int(turn_number),
    )


def build_teacher_prompt_with_paths(
    *,
    agent: str,
    history: str,
    agent_goal: str,
    path_block: str,
) -> str:
    prompt = TEACHER_PROMPT_WITH_PATHS_TEMPLATE.format(
        agent=agent,
        history=history,
        agent_goal=agent_goal,
        path_block=path_block,
    )
    return prompt

async def rewrite_weighted_cot_with_model(
    *,
    agent: str,
    history: str,
    agent_goal: str,
    path_block: str,
    model: str,
) -> str:
    prompt = build_teacher_prompt_with_paths(
        agent=agent,
        history=history,
        agent_goal=agent_goal,
        path_block=path_block,
    )
    raw = await openai_response(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        max_tokens=512,
    )
    text = str(raw).strip()
    return text


async def select_top_observations_with_weights(
    *,
    agent: str,
    history: str,
    observation_nodes: list[dict[str, str]],
    model: str,
) -> list[dict[str, Any]]:
    if not observation_nodes:
        return []

    candidate_block = "\n".join(
        f'- id: "{item["id"]}", text: "{item["label"]}"'
        for item in observation_nodes
    )
    prompt = (
        f"You are acting as {agent or 'the agent'}.\n\n"
        f"Here is the environment input / dialogue history:\n"
        f"<history>\n{history}\n</history>\n\n"
        f"Below is a list of candidate observation nodes.\n"
        f"Your task is to choose 3 candidate descriptions from the following list that best matches "
        f"the other person's speaking/behavioral pattern and the current situation.\n\n"
        f"You must also assign normalized similarity weight to 3 candidates so that the sum of weight is exactly 1.\n\n"
        f"<candidate_observations>\n{candidate_block}\n</candidate_observations>\n\n"
        f'Output JSON only in the following format:\n{{"observations":[{{"id":"obs_cluster_x","weight":0.5}},{{"id":"obs_cluster_y","weight":0.3}},{{"id":"obs_cluster_z","weight":0.2}}]}}'
    )
    raw = await openai_response(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=4096,
    )
    data = _parse_json_block(str(raw))
    if not isinstance(data, dict):
        return []

    rows = data.get("observations", [])
    if not isinstance(rows, list):
        return []
    valid_ids = {item["id"] for item in observation_nodes}

    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        oid = str(row.get("id", "")).strip()
        if not oid or oid not in valid_ids or oid in seen:
            continue
        try:
            weight = float(row.get("weight", 0.0))
        except Exception:
            continue
        if weight < 0:
            continue
        selected.append({"id": oid, "weight": weight})
        seen.add(oid)
        if len(selected) >= 3:
            break

    if not selected:
        return []
    total = sum(float(item["weight"]) for item in selected)
    if total <= 0:
        uniform = 1.0 / len(selected)
        for item in selected:
            item["weight"] = uniform
    else:
        for item in selected:
            item["weight"] = float(item["weight"]) / total
    return selected


def enumerate_complete_paths(
    obs_id: str,
    obs_weight: float,
    edges: dict[str, dict[str, list[tuple[str, float]]]],
) -> list[dict[str, Any]]:
    paths: list[dict[str, Any]] = []
    for r1_id, p1 in edges.get("obs_to_r1", {}).get(obs_id, []):
        for goal_id, p2 in edges.get("r1_to_goal", {}).get(r1_id, []):
            for r2_id, p3 in edges.get("goal_to_r2", {}).get(goal_id, []):
                for strat_id, p4 in edges.get("r2_to_strat", {}).get(r2_id, []):
                    score = float(obs_weight) * float(p1) * float(p2) * float(p3) * float(p4)
                    paths.append(
                        {
                            "obs_id": obs_id,
                            "r1_id": r1_id,
                            "goal_id": goal_id,
                            "r2_id": r2_id,
                            "strat_id": strat_id,
                            "obs_weight": float(obs_weight),
                            "edge_probs": [float(p1), float(p2), float(p3), float(p4)],
                            "score": score,
                        }
                    )
    return paths


def format_path_block(
    top_paths: list[dict[str, Any]],
    node_labels: dict[str, str],
) -> tuple[str, list[str]]:
    blocks: list[str] = []
    templates: list[str] = []
    for idx, path in enumerate(top_paths, 1):
        template = build_cot_template(
            node_labels.get(path["obs_id"], path["obs_id"]),
            node_labels.get(path["r1_id"], path["r1_id"]),
            node_labels.get(path["goal_id"], path["goal_id"]),
            node_labels.get(path["r2_id"], path["r2_id"]),
            node_labels.get(path["strat_id"], path["strat_id"]),
        )
        blocks.append(
            f"Path {idx}: {template}"
        )
        templates.append(template)
    return "\n\n".join(blocks), templates

