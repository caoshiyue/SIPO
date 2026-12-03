"""

Input file example (from the output of 02_reflection_turn_by_turn.py):
- One episode-level record per line
- Contains fields:
  - tag, pk, env_id, agents, test_index, test_agent_name, partner_agent_name, ...
  - turn_reflections: [
      {
        "turn": <int>,
        "partial_score": {...},
        "reflection": "```json\\n{\\n  \\"Q1\\": \\"...\\",\\n  \\"Q2\\": \\"...\\"\\n}\\n```"
      },
      ...
    ]

"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any


DEFAULT_MODEL = os.environ.get("NODE_EXTRACT_MODEL", "openai:gpt-4o")
Q1 = """
You are an expert at extracting structured reasoning from reflection texts from {my_name}'s perspective.

Your task is to extract the reflection text into one reasoning node chain:
The reflection text describes how background and conversation of the opponent {opponent_name} can indicate {opponent_name}'s goal or intention, based on this information, how to adjust strategy of {my_name} to achieve {my_name}'s goal.
The reasoning node chain represents reasoning from Observation to inferred  {opponent_name}'s goal and to Strategy decision.

Structure:
Observation → Intermediate reasoning 1(optional) → Opponent goal → Intermediate reasoning 2(optional) → Strategy decision

Requirements:
- Each node must be a short sentence (10-20 words)
- Do not mention names and specific envents.
- Nodes should represent conceptual reasoning steps
- You may insert at most 2 intermediate reasoning nodes if necessary
- Use the EXACT tone and sentence starters as shown in the example.

Example Output (JSON only), Do not include explanations:
{{
"nodes": {{ "Observation":"Observed ...", "Intermediate reasoning 1":"This indicates that...", "Opponent goal":"Opponent goal may be ...", "Intermediate reasoning 2":"This indicates that...", "Strategy decision":"I should ..." }}
}}

"""



async def _call_llm(model: str, prompt: str, max_tokens: int = 512) -> str:
    """Asynchronously call the LLM and return the response text."""
    from sotopia_fast.response import openai_response

    messages = [{"role": "user", "content": prompt}]
    return str(
        await openai_response(
            model=model,
            messages=messages,
            temperature=0.3,
            max_tokens=max_tokens,
        )
    ).strip()


def _parse_json_from_block(text: str) -> dict[str, Any] | None:
    """Parse a JSON object from text that may contain ```json ... ``` or raw JSON. Return None on failure."""
    if not text:
        return None
    try:
        from sotopia_fast.utils import extract_json
        return extract_json(text, first=True)
    except Exception:
        return None


def _build_prompt(
    base_prompt: str,
    reflection_text: str,
    my_name: str,
    opponent_name: str,
) -> str:
    """Build the full prompt for extracting a node chain."""
    formatted = base_prompt.format(my_name=my_name, opponent_name=opponent_name)
    return f"{formatted.strip()}\n\nReflection text:\n{reflection_text.strip()}"


def _parse_node_output(text: str) -> Any | None:
    """
    Parse the node-extraction model output and return the final node structure.

    The LLM output format is standardized as:
    {
      "nodes": {
        "type1": "node1",
        "type2": "node2",
        ...
      }
    }

    Therefore, this function only parses standard JSON and returns obj["nodes"] (a dict).
    Return None if parsing fails or the structure does not match.
    """
    obj = _parse_json_from_block(text)
    if not isinstance(obj, dict):
        return None
    nodes = obj.get("nodes")
    if isinstance(nodes, dict):
        return nodes
    return None


def _clean_nodes(nodes: dict[str, Any]) -> dict[str, Any] | None:
    """
    Clean node text by removing the fixed prefix.
    If a known field exists but does not match the expected prefix, drop the whole record (return None).

    Conventions:
    - Observation: starts with "Observed opponent "
    - Intermediate reasoning 1: starts with "This indicates that " (optional)
    - Opponent goal: starts with "Opponent goal may be "
    - Intermediate reasoning 2: starts with "This indicates that " (optional)
    - Strategy decision: starts with "I should "
    """

    def _strip_prefix(value: Any, prefix: str) -> str | None:
        if not isinstance(value, str):
            return None
        v = value.strip()
        if not v.startswith(prefix):
            return None
        # Remove the prefix, then strip leading and trailing whitespace again.
        return v[len(prefix) :].lstrip()

    cleaned: dict[str, Any] = dict(nodes)

    if "Observation" in cleaned:
        new_val = _strip_prefix(cleaned["Observation"], "Observed opponent ")
        if new_val is None:
            return None
        cleaned["Observation"] = new_val

    if "Intermediate reasoning 1" in cleaned:
        prefixes = [
            "This indicates that ",
            "This suggests that ",
            "This indicates ",
            "This suggests ",
            "This implies that ",
            "This implies ",
        ]
        value = cleaned["Intermediate reasoning 1"]
        new_val = None
        for prefix in prefixes:
            new_val = _strip_prefix(value, prefix)
            if new_val is not None:
                break
        if new_val is None:
            return None
        cleaned["Intermediate reasoning 1"] = new_val

    if "Opponent goal" in cleaned:
        new_val = _strip_prefix(cleaned["Opponent goal"], "Opponent goal may be ")
        if new_val is None:
            return None
        cleaned["Opponent goal"] = new_val

    if "Intermediate reasoning 2" in cleaned:
        prefixes = [
            "This indicates that ",
            "This suggests that ",
            "This indicates ",
            "This suggests ",
            "This implies that ",
            "This implies ",
        ]
        value = cleaned["Intermediate reasoning 2"]
        new_val = None
        for prefix in prefixes:
            new_val = _strip_prefix(value, prefix)
            if new_val is not None:
                break
        if new_val is None:
            return None
        cleaned["Intermediate reasoning 2"] = new_val

    if "Strategy decision" in cleaned:
        new_val = _strip_prefix(cleaned["Strategy decision"], "I should ")
        if new_val is None:
            return None
        cleaned["Strategy decision"] = new_val

    return cleaned


async def _main_async() -> None:
    p = argparse.ArgumentParser(description="Extract a full node chain from turn-by-turn reflection JSONL")
    p.add_argument(
        "--input",
        type=Path,
        default=Path("reflections/reflections_gpt.jsonl"),
        help="Input turn-by-turn reflection JSONL path (for example, the output of 02_reflection_turn_by_turn.py)",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path("reflections/reflections_gpt_nodes.jsonl"),
        help="Output node-chain JSONL path (one full-chain node result per turn)",
    )
    p.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Model name used for node extraction",
    )
    p.add_argument(
        "--workers",
        "-j",
        type=int,
        default=25,
        help="Number of concurrent worker threads",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Process only the first N episodes (mainly for debugging)",
    )
    p.add_argument(
        "--debug",
        action="store_true",
        help="Debug mode: keep episode meta information in the output",
    )
    p.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Print parsing and call details",
    )
    args = p.parse_args()

    chain_prompt = Q1

    if not args.input.exists():
        raise SystemExit(f"Input file does not exist: {args.input}")

    args.output.parent.mkdir(parents=True, exist_ok=True)

    # First load episodes (with optional limit), then expand them into turn-level full-chain extraction tasks.
    episodes: list[dict[str, Any]] = []
    with args.input.open("r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                if args.verbose:
                    print("Skipping one line with invalid JSON")
                continue
            episodes.append(rec)
            if args.limit is not None and len(episodes) >= args.limit:
                break

    tasks: list[dict[str, Any]] = []
    for epi_idx, rec in enumerate(episodes):
        base_meta = {
            "tag": rec.get("tag", ""),
            "pk": rec.get("pk", ""),
            "env_id": rec.get("env_id", ""),
            "agents": rec.get("agents", []),
            "test_index": rec.get("test_index", -1),
            "test_agent_name": rec.get("test_agent_name", ""),
            "partner_agent_name": rec.get("partner_agent_name", ""),
        }
        turns = rec.get("turn_reflections") or []
        if not isinstance(turns, list):
            continue
        for turn_idx, t in enumerate(turns):
            turn_id = t.get("turn")
            reflection_raw = t.get("reflection", "")
            q_obj = _parse_json_from_block(str(reflection_raw))
            if not isinstance(q_obj, dict):
                if args.verbose:
                    print(f"[pk={base_meta['pk']}] turn {turn_idx + 1} reflection JSON parsing failed; skipping")
                continue
            q1_text = str(q_obj.get("Q1", "")).strip()
            q2_text = str(q_obj.get("Q2", "")).strip()
            reflection_parts = []
            if q1_text:
                reflection_parts.append(f"Q1:\n{q1_text}")
            if q2_text:
                reflection_parts.append(f"Q2:\n{q2_text}")
            if reflection_parts:
                tasks.append(
                    {
                        "episode_index": epi_idx,
                        "turn": turn_id,
                        "text": "\n\n".join(reflection_parts),
                        "meta": base_meta,
                    }
                )

    if args.verbose:
        print(
            f"Loaded episodes: {len(episodes)}, full-chain tasks: {len(tasks)}, workers={args.workers}"
        )

    sem = asyncio.Semaphore(args.workers)

    async def _worker(task: dict[str, Any]) -> dict[str, Any]:
        text = task["text"]
        meta = task["meta"]
        my_name = str(meta.get("test_agent_name", "")).strip()
        opponent_name = str(meta.get("partner_agent_name", "")).strip()
        prompt = _build_prompt(chain_prompt, text, my_name, opponent_name)
        async with sem:
            resp = await _call_llm(args.model, prompt, max_tokens=512)
        nodes_raw = _parse_node_output(resp)
        # Return an empty result when extraction fails or the structure is invalid; the caller will drop it.
        if nodes_raw is not None:
            nodes_clean = _clean_nodes(nodes_raw)
            # Also drop the record if cleaning fails (it does not match the expected pattern).
            if nodes_clean is not None:
                print("nodes is empty or parsing failed", nodes_raw)

                return {"nodes": nodes_clean}
        return {}

    async def _worker_with_task(task: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        return task, await _worker(task)

    total_done = 0
    with args.output.open("w", encoding="utf-8") as fout:
        if not tasks:
            if args.verbose:
                print("No Q1/Q2 text to process; exiting early")
        else:
            running_tasks = [asyncio.create_task(_worker_with_task(task)) for task in tasks]
            for coro in asyncio.as_completed(running_tasks):
                task, result = await coro
                meta = task["meta"]
                turn_id = task["turn"]
                try:
                    nodes = result.get("nodes") if isinstance(result, dict) else None
                    # Skip this record directly if nodes are empty or parsing failed.
                    if not isinstance(nodes, dict) or not nodes:
                        continue

                    if args.debug:
                        # Debug mode: keep episode + turn meta.
                        record: dict[str, Any] = {
                            "tag": meta.get("tag", ""),
                            "pk": meta.get("pk", ""),
                            "env_id": meta.get("env_id", ""),
                            "agents": meta.get("agents", []),
                            "test_index": meta.get("test_index", -1),
                            "test_agent_name": meta.get("test_agent_name", ""),
                            "partner_agent_name": meta.get("partner_agent_name", ""),
                            "turn": turn_id,
                            "nodes": nodes,
                        }
                    else:
                        # Non-debug mode: keep only the node result, without meta.
                        record = {
                            "nodes": nodes,
                        }
                except Exception as e:
                    if args.verbose:
                        print(
                            f"[pk={meta.get('pk','')}] turn={turn_id} node extraction failed: {e}"
                        )
                    # On exception, do not write any record; skip the task directly.
                    continue
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                total_done += 1
                if args.verbose and total_done % 20 == 0:
                    print(f"Completed {total_done}/{len(tasks)} full-chain extractions")

    print(
        f"? Extraction complete: episodes={len(episodes)}, tasks={len(tasks)}, rows written={total_done} -> {args.output}"
    )


def main() -> None:
    asyncio.run(_main_async())


if __name__ == "__main__":
    main()

# python 03_node_extract.py --limit 1000
