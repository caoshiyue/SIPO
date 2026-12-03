"""
04_node_cluster.py

LLM clustering with multi-round randomly overlapping batches:

1. Collect unique texts by role and assign each text a unique ID.
2. Shuffle each role for multiple rounds; split by a fixed batch_size in each round, allowing overlap across rounds.
3. For each batch, the LLM outputs only member IDs, not representative text.
4. Track:
   - C[i][j]: the number of times i and j appear together in a batch
   - M[i][j]: the number of times i and j are assigned to the same cluster
5. Compute the semantic similarity matrix S[i][j] = M[i][j] / C[i][j].
6. Treat S as a weighted graph and use Louvain for final community detection.
7. For each final cluster, choose the cluster "center text" as the repr:
   the text with the highest average similarity to other members.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List

import networkx as nx  # type: ignore
import numpy as np  # type: ignore

from sotopia_fast.response import llm_service
from sotopia_fast.utils import extract_json


def _read_nodes_file(path: Path) -> list[dict[str, Any]]:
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


def _collect_texts(records: list[dict[str, Any]]) -> dict[str, list[str]]:
    role_sets: dict[str, dict[str, None]] = {
        "obs": {},
        "goal": {},
        "r1": {},
        "r2": {},
        "strat": {},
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
            role_sets["obs"].setdefault(obs, None)
        if r1:
            role_sets["r1"].setdefault(r1, None)
        if goal:
            role_sets["goal"].setdefault(goal, None)
        if r2:
            role_sets["r2"].setdefault(r2, None)
        if strat:
            role_sets["strat"].setdefault(strat, None)

    return {k: list(v.keys()) for k, v in role_sets.items()}


def _chunks(seq: List[Any], size: int) -> Iterable[List[Any]]:
    for i in range(0, len(seq), size):
        yield seq[i : i + size]


class LLMClusterer:
    def __init__(
        self,
        model: str,
        batch_size: int = 30,
        num_rounds: int = 3,
        max_concurrency: int = 8,
        llm_retries: int = 3,
        retry_delay: float = 2.0,
        random_seed: int = 42,
        edge_threshold: float = 0.0,
    ) -> None:
        self.model = model
        self.batch_size = batch_size
        self.num_rounds = num_rounds
        self.semaphore = asyncio.Semaphore(max_concurrency)
        self.llm_retries = max(1, llm_retries)
        self.retry_delay = max(0.0, retry_delay)
        self.random_seed = random_seed
        self.edge_threshold = edge_threshold

        self.role_batch_prompts: Dict[str, str] = {
            "obs": (
                "You cluster short descriptions about conversation content "
                "in a social dialogue."
            ),
            "goal": (
                "You cluster short texts describing the someone's underlying goal or intention "
                "in a social dialogue."
            ),
            "r1": (
                "You cluster thought, inference or reasoning steps text "
                "in a social dialogue."
            ),
            "r2": (
                "You cluster thought, inference or reasoning steps text "
                "in a social dialogue."
            ),
            "strat": (
                "You cluster short texts describing high-level strategic choices in a social dialogue."
            ),
        }

    async def _call_llm(self, messages: List[Dict[str, Any]]) -> str:
        last_exc: Exception | None = None
        for attempt in range(1, self.llm_retries + 1):
            try:
                async with self.semaphore:
                    return await llm_service.text_generation(
                        model=self.model,
                        messages=messages,
                    )
            except Exception as e:
                last_exc = e
                if attempt >= self.llm_retries:
                    break
                wait_s = self.retry_delay * attempt
                print(
                    f"    LLM request failed; retrying in {wait_s:.1f}s "
                    f"({attempt}/{self.llm_retries}): {e}"
                )
                await asyncio.sleep(wait_s)
        assert last_exc is not None
        raise last_exc

    def _make_batches(self, items: List[dict[str, str]], role: str) -> List[dict[str, Any]]:
        rng = random.Random(f"{self.random_seed}:{role}:{len(items)}")
        batches: List[dict[str, Any]] = []
        for round_idx in range(self.num_rounds):
            shuffled = list(items)
            rng.shuffle(shuffled)
            for batch_idx, batch in enumerate(_chunks(shuffled, self.batch_size)):
                batches.append(
                    {
                        "round": round_idx,
                        "batch": batch_idx,
                        "items": list(batch),
                    }
                )
        return batches

    async def _cluster_batch(
        self,
        role: str,
        batch_info: dict[str, Any],
    ) -> dict[str, Any] | None:
        items = batch_info["items"]
        if not items:
            return None

        valid_ids = {str(item["id"]) for item in items}
        base_instr = self.role_batch_prompts.get(
            role,
            "You cluster semantically similar short texts.",
        )
        user_content = {
            "instruction": (
                "Cluster the items by semantic meaning.\n"
                "Requirements:\n"
                "1. Use ONLY the provided ids in the output.\n"
                "2. Every id must appear exactly once across all clusters.\n"
                "3. Do not invent new ids or omit ids.\n"
                "4. Output ONLY one JSON object.\n"
                "5. The JSON format must be:\n"
                '{"clusters": [{"members": ["id1", "id2"]}, ...]}'
            ),
            "items": items,
        }
        messages = [
            {"role": "system", "content": base_instr},
            {"role": "user", "content": json.dumps(user_content, ensure_ascii=False)},
        ]

        try:
            raw = await self._call_llm(messages)
            data = extract_json(raw)
        except Exception as e:
            print(
                f"    role={role} round={batch_info['round']} batch={batch_info['batch']} "
                f"Clustering failed; skipped this batch: {e}"
            )
            return None

        clusters_raw = data.get("clusters") or []
        used_ids: set[str] = set()
        parsed_clusters: list[list[str]] = []
        for cluster in clusters_raw:
            members_raw = cluster.get("members", []) if isinstance(cluster, dict) else []
            if not isinstance(members_raw, list):
                continue
            members: list[str] = []
            for mid in members_raw:
                mid_str = str(mid).strip()
                if mid_str in valid_ids and mid_str not in used_ids:
                    members.append(mid_str)
                    used_ids.add(mid_str)
            if members:
                parsed_clusters.append(members)

        missing_ids = sorted(valid_ids - used_ids)
        for mid in missing_ids:
            parsed_clusters.append([mid])

        return {
            "round": batch_info["round"],
            "batch": batch_info["batch"],
            "batch_ids": [str(item["id"]) for item in items],
            "clusters": parsed_clusters,
        }

    def _build_similarity_matrix(
        self,
        n: int,
        batch_results: list[dict[str, Any]],
        id_to_idx: dict[str, int],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        same_cluster = np.zeros((n, n), dtype="float32")
        co_appear = np.zeros((n, n), dtype="float32")

        for result in batch_results:
            batch_ids = result["batch_ids"]
            batch_indices = [id_to_idx[mid] for mid in batch_ids if mid in id_to_idx]
            for pos_i, i in enumerate(batch_indices):
                for j in batch_indices[pos_i + 1 :]:
                    co_appear[i, j] += 1.0
                    co_appear[j, i] += 1.0

            for members in result["clusters"]:
                member_indices = [id_to_idx[mid] for mid in members if mid in id_to_idx]
                for pos_i, i in enumerate(member_indices):
                    for j in member_indices[pos_i + 1 :]:
                        same_cluster[i, j] += 1.0
                        same_cluster[j, i] += 1.0

        similarity = np.zeros((n, n), dtype="float32")
        mask = co_appear > 0
        similarity[mask] = same_cluster[mask] / co_appear[mask]
        np.fill_diagonal(similarity, 1.0)
        return same_cluster, co_appear, similarity

    def _run_louvain(
        self,
        ids: list[str],
        similarity: np.ndarray,
    ) -> list[list[str]]:
        graph = nx.Graph()
        graph.add_nodes_from(ids)
        for i, src in enumerate(ids):
            for j in range(i + 1, len(ids)):
                weight = float(similarity[i, j])
                if weight > self.edge_threshold:
                    graph.add_edge(src, ids[j], weight=weight)

        try:
            communities = nx.community.louvain_communities(
                graph,
                weight="weight",
                seed=self.random_seed,
            )
        except AttributeError as e:
            raise RuntimeError("The installed networkx version does not support `louvain_communities`") from e

        out = [sorted(list(comm)) for comm in communities]
        out.sort(key=lambda xs: (-len(xs), xs))
        return out

    def _choose_center_text(
        self,
        members: list[str],
        id_to_text: dict[str, str],
        id_to_idx: dict[str, int],
        similarity: np.ndarray,
    ) -> str:
        if len(members) == 1:
            return id_to_text[members[0]]

        best_mid = members[0]
        best_score = -1.0
        for mid in members:
            i = id_to_idx[mid]
            others = [id_to_idx[oid] for oid in members if oid != mid]
            avg_sim = float(np.mean(similarity[i, others])) if others else 1.0
            candidate_text = id_to_text[mid]
            best_text = id_to_text[best_mid]
            if avg_sim > best_score or (
                abs(avg_sim - best_score) < 1e-8 and candidate_text < best_text
            ):
                best_score = avg_sim
                best_mid = mid
        return id_to_text[best_mid]

    async def cluster_role(self, role: str, role_texts: List[str]) -> Dict[str, Any]:
        if not role_texts:
            return {"texts": [], "clusters": [], "text_to_cluster": {}, "id_to_text": {}}

        items = [
            {"id": f"{role}_text_{i}", "text": text}
            for i, text in enumerate(role_texts)
        ]
        ids = [item["id"] for item in items]
        id_to_text = {item["id"]: item["text"] for item in items}
        id_to_idx = {mid: i for i, mid in enumerate(ids)}

        batches = self._make_batches(items, role)
        print(
            f"    role={role}: unique texts={len(items)}, "
            f"random rounds={self.num_rounds}, total batches={len(batches)}"
        )

        tasks = [self._cluster_batch(role, batch_info) for batch_info in batches]
        batch_results_raw = await asyncio.gather(*tasks)
        batch_results = [res for res in batch_results_raw if res is not None]
        print(f"    role={role}: successful batches={len(batch_results)}/{len(batches)}")

        if not batch_results:
            clusters = []
            text_to_cluster: dict[str, str] = {}
            for item in items:
                cid = f"{role}_cluster_{len(clusters)}"
                clusters.append(
                    {
                        "id": cid,
                        "repr": item["text"],
                        "members": [item["id"]],
                    }
                )
                text_to_cluster[item["text"]] = cid
            return {
                "texts": items,
                "id_to_text": id_to_text,
                "clusters": clusters,
                "text_to_cluster": text_to_cluster,
                "meta": {
                    "num_batches": len(batches),
                    "successful_batches": 0,
                    "num_rounds": self.num_rounds,
                    "batch_size": self.batch_size,
                },
            }

        same_cluster, co_appear, similarity = self._build_similarity_matrix(
            len(items),
            batch_results,
            id_to_idx,
        )
        communities = self._run_louvain(ids, similarity)

        clusters = []
        text_to_cluster: dict[str, str] = {}
        for cluster_idx, members in enumerate(communities):
            repr_text = self._choose_center_text(
                members,
                id_to_text,
                id_to_idx,
                similarity,
            )
            cid = f"{role}_cluster_{cluster_idx}"
            clusters.append(
                {
                    "id": cid,
                    "repr": repr_text,
                    "members": members,
                }
            )
            for mid in members:
                text_to_cluster[id_to_text[mid]] = cid

        return {
            "texts": items,
            "id_to_text": id_to_text,
            "clusters": clusters,
            "text_to_cluster": text_to_cluster,
            "meta": {
                "num_batches": len(batches),
                "successful_batches": len(batch_results),
                "num_rounds": self.num_rounds,
                "batch_size": self.batch_size,
                "co_appear_nonzero": int(np.count_nonzero(np.triu(co_appear, k=1))),
                "same_cluster_nonzero": int(np.count_nonzero(np.triu(same_cluster, k=1))),
                "num_final_clusters": len(clusters),
            },
        }


async def _main_async(args: argparse.Namespace) -> None:
    if not args.nodes.exists():
        raise SystemExit(f"Node file does not exist: {args.nodes}")
    args.output_clusters.parent.mkdir(parents=True, exist_ok=True)

    print(f"Reading node file: {args.nodes}")
    records = _read_nodes_file(args.nodes)
    print(f"Total records: {len(records)}")

    role_texts = _collect_texts(records)
    for role in ["obs", "goal", "r1", "r2", "strat"]:
        print(f"Role {role}: text count={len(role_texts[role])}")

    clusterer = LLMClusterer(
        model=args.model,
        batch_size=args.batch_size,
        num_rounds=args.num_rounds,
        max_concurrency=args.max_concurrency,
        llm_retries=args.llm_retries,
        retry_delay=args.retry_delay,
        random_seed=args.seed,
        edge_threshold=args.edge_threshold,
    )

    print("Starting LLM-based clustering by role...")
    role_results: Dict[str, Any] = {}
    for role in ["obs", "goal", "r1", "r2", "strat"]:
        texts = role_texts[role]
        print(f"  Processing role {role}, text count={len(texts)}")
        role_results[role] = await clusterer.cluster_role(role, texts)

        role_results["meta"] = {
            "llm_model": args.model,
            "batch_size": args.batch_size,
            "num_rounds": args.num_rounds,
            "max_concurrency": args.max_concurrency,
            "llm_retries": args.llm_retries,
            "retry_delay": args.retry_delay,
            "seed": args.seed,
            "edge_threshold": args.edge_threshold,
        }
        with args.output_clusters.open("w", encoding="utf-8") as f:
            json.dump(role_results, f, ensure_ascii=False, indent=2)

    print("Final cluster counts by role:")
    for role in ["obs", "goal", "r1", "r2", "strat"]:
        cluster_count = len((role_results.get(role) or {}).get("clusters", []) or [])
        print(f"  {role}: {cluster_count}")
    print(f"? LLM clustering complete; results saved to {args.output_clusters}")


def main() -> None:
    p = argparse.ArgumentParser(description="Cluster node texts with multi-round random batches + Louvain")
    p.add_argument(
        "--nodes",
        type=Path,
        default=Path("reflections/reflections_gpt_nodes.jsonl"),
        help="Output JSONL from 03_node_extract.py",
    )
    p.add_argument(
        "--model",
        type=str,
        default="openai:gpt-4o",
        help="Model used for batch clustering (called via sotopia_fast/response.py)",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=50,
        help="Maximum number of texts in each random batch",
    )
    p.add_argument(
        "--num-rounds",
        type=int,
        default=3,
        help="Number of rounds after shuffling and batching",
    )
    p.add_argument(
        "--max-concurrency",
        type=int,
        default=25,
        help="Maximum number of concurrently running batches",
    )
    p.add_argument(
        "--llm-retries",
        type=int,
        default=3,
        help="Maximum retry count for one LLM request",
    )
    p.add_argument(
        "--retry-delay",
        type=float,
        default=2.0,
        help="Base wait time after an LLM request fails (increases by retry round)",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for batch sampling and Louvain",
    )
    p.add_argument(
        "--edge-threshold",
        type=float,
        default=0.0,
        help="Threshold for pruning the similarity matrix; keep only edges above this value",
    )
    p.add_argument(
        "--output-clusters",
        type=Path,
        default=Path("cluster/clusters.json"),
        help="Path to save clustering results (JSON)",
    )
    args = p.parse_args()
    asyncio.run(_main_async(args))


if __name__ == "__main__":
    main()

