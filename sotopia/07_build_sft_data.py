"""
07_build_sft_data.py

Schema-path SFT data generation script built on the shared graph utilities.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np

from sotopia_fast.graph_utils import (
    build_role_embeddings,
    build_reasoning_prompt,
    GraphRuntime,
)


async def _main_async(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)

    if not args.input.exists():
        raise SystemExit(f"Input file does not exist: {args.input}")

    runtime = GraphRuntime(
        root=Path.cwd(),
        graph_relpath=str(args.graph),
        clusters_relpath=str(args.clusters),
    )

    records: list[dict[str, Any]] = []
    with args.input.open("r", encoding="utf-8") as fin:
        for line in fin:
            if args.limit is not None and len(records) >= args.limit:
                break
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            records.append(rec)

    if not records:
        print(f"✅ Generated 0 SFT rows -> {args.output} (input empty or all parsing failed)")
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(args.workers)
    write_lock = asyncio.Lock()
    count = 0

    with args.output.open("w", encoding="utf-8") as fout:

        async def _write_result(sft: dict[str, Any]) -> None:
            nonlocal count
            async with write_lock:
                fout.write(json.dumps(sft, ensure_ascii=False) + "\n")
                fout.flush()
                os.fsync(fout.fileno())
                count += 1

        async def _process_one(idx: int, rec: dict[str, Any]) -> None:
            agent = rec.get("agent", rec.get("my_name", ""))
            history = rec.get("history", rec.get("conversation_history", ""))
            agent_goal = rec.get("agent_goal", rec.get("my_goal", ""))
            turn_raw = rec.get("turn", 0)
            try:
                turn_number = int(turn_raw)
            except (TypeError, ValueError):
                turn_number = 0
            if not agent or not history:
                return

            async with sem:
                cot = await runtime.get_reasoning_chain(
                    agent=agent,
                    history=history,
                    agent_goal=agent_goal,
                    obs_match_model=args.obs_match_model,
                    reasoning_model=args.cot_model,
                    top_paths=args.top_paths,
                )
                if not cot:
                    return

                user_prompt = build_reasoning_prompt(
                    agent=agent,
                    history=history,
                    agent_goal=agent_goal,
                    turn_number=turn_number,
                )

                sft: dict[str, Any] = {
                    "messages": [
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": cot},
                    ]
                }
                await _write_result(sft)

        tasks = [asyncio.create_task(_process_one(idx, rec)) for idx, rec in enumerate(records)]
        for fut in asyncio.as_completed(tasks):
            try:
                await fut
            except Exception as e:
                print(f"Skipping one record due to processing error: {e}")

    print(f"✅ Generated {count} SFT rows (from {len(records)} input rows) -> {args.output}")


def main() -> None:
    p = argparse.ArgumentParser(description="Generate Graph-COT SFT data by verbalizing sampled schema paths")
    p.add_argument("--input", type=Path, default=Path("sft_input.jsonl"), help="Input JSONL (each line contains agent, history, and agent_goal)")
    p.add_argument("--output", type=Path, default=Path("sft_data.jsonl"), help="Output SFT JSONL")
    p.add_argument("--graph", type=Path, default=Path("cluster/graph_schema.json"), help="Graph JSON")
    p.add_argument("--clusters", type=Path, default=Path("cluster/clusters.json"), help="Clusters JSON")
    p.add_argument("--obs-match-model", default="openai:gpt-4o-mini", help="Model used to select the top-3 observation ids and weights")
    p.add_argument("--cot-model", default="openai:gpt-4o", help="Model used to verbalize a sampled schema path")
    p.add_argument("--embedding-model", default="openai:text-embedding-3-large", help="Model name used for node embeddings")
    p.add_argument(
        "--embedding-subsample-ratio",
        type=float,
        default=0.25,
        help="Sampling ratio for node texts by role (used to build node_embeddings)",
    )
    p.add_argument(
        "--embeddings-path",
        type=Path,
        default=Path("cluster/node_embeddings.npz"),
        help="Path to the node embedding cache file",
    )
    p.add_argument("--top-paths", type=int, default=1, help="Number of highest-scoring paths to verbalize")
    p.add_argument("--limit", type=int, default=10, help="Maximum number of records to process")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--workers", type=int, default=50, help="Maximum concurrency for parallel processing")
    p.add_argument("--debug", action="store_true", help="Include debug information in the output")

    args = p.parse_args()

    # Build or refresh the node embedding cache from the current graph/clusters first.
    asyncio.run(
        build_role_embeddings(
            root=Path.cwd(),
            graph_relpath=str(args.graph),
            clusters_relpath=str(args.clusters),
            embeddings_relpath=str(args.embeddings_path),
            embedding_model=args.embedding_model,
            subsample_ratio=args.embedding_subsample_ratio,
        )
    )
    asyncio.run(_main_async(args))


if __name__ == "__main__":
    main()
# python 07_build_sft_data.py --limit 10
