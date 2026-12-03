#!/usr/bin/env python
"""Async evaluation script for PersuasiveToM.

This keeps the original prompt format and scoring logic, but issues model
requests concurrently so you can evaluate a batch of samples faster.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from response import openai_response

LETTERS = ["A", "B", "C", "D", "E", "F"]


def options() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="behavior_qa")
    parser.add_argument("--model", type=str, default="openai:gpt-4o-mini")
    parser.add_argument("--cot", action="store_true")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=500)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(ROOT / "outputs_async"),
        help="Where to store CSV/JSONL results.",
    )
    return parser.parse_args()


def build_messages(problem: Dict[str, Any], cot: bool) -> Dict[str, Any]:
    if cot:
        system_prompt = (
            'Here is a persuasive dialogue. There are two agents, the persuader and the persuadee. '
            'The persuader is trying to persuade the persuadee to do something. Think step by step to answer the question.'
        )
    else:
        system_prompt = (
            'Here is a persuasive dialogue. There are two agents, the persuader and the persuadee. '
            'The persuader is trying to persuade the persuadee to do something. Please answer the following questions '
            'using "A", "B", "C", "D", "E", "F" without any explanation.'
        )

    dialogue = problem["dialogue"]
    question = problem["question"]
    choices = problem["choices"]

    if cot:
        shot = (
            '\nEnding with "The answer is \\"A\\", \\"B\\", \\"C\\", \\"D\\", \\"E\\", \\"F\\"."\n'
            "For example, if the most likely answer option is 'A. considering', then end your response with 'The answer is A'.\n"
        )
        user_prompt = shot + "\nDialogue History:\n" + dialogue + "\nQuestion:\n" + question + "\nChoices:"
    else:
        user_prompt = "\nDialogue History:\n" + dialogue + "\nQuestion:\n" + question + "\nChoices:"

    for i, choice in enumerate(choices):
        user_prompt += f"\n{LETTERS[i]}. {choice}"

    if cot:
        user_prompt += "\nAnswer: Let's think step by step."
    else:
        user_prompt += "\nAnswer:"

    return {
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }


def parse_prediction(raw: str, cot: bool, choices: List[str]) -> str:
    intent = raw
    if not cot:
        intent = (
            intent.replace('"', ".")
            .replace("*", ".")
            .replace(":", ".")
            .replace("-", ".")
            .replace(",", ".")
            .split(".")[0]
            .strip()
            .split("\n")[0]
            .strip()
        )
    else:
        try:
            if "The answer is" in intent:
                intent = (
                    intent.split("The answer is")[1]
                    .replace('"', "")
                    .replace("*", "")
                    .replace(":", "")
                    .replace(".", "")
                    .replace("-", "")
                    .replace(",", "")
                    .strip()
                    .split(" ")[0]
                )
            elif "the answer is" in intent:
                intent = (
                    intent.split("the answer is")[1]
                    .replace('"', "")
                    .replace("*", "")
                    .replace(":", "")
                    .replace(".", "")
                    .replace("-", "")
                    .replace(",", "")
                    .strip()
                    .split(" ")[0]
                )
            else:
                answer_set = [f"{LETTERS[i]}. {choice}" for i, choice in enumerate(choices)]
                for answer in answer_set:
                    if answer.lower() in intent.lower():
                        intent = (
                            intent.replace('"', "")
                            .replace("*", "")
                            .replace(":", "")
                            .replace(".", "")
                            .replace("-", "")
                            .replace(",", "")
                            .strip()
                            .split(" ")[0]
                        )
                        break
        except Exception:
            intent = "Z"

    return intent.strip().upper()


async def evaluate_one(
    idx: int,
    problem: Dict[str, Any],
    args: argparse.Namespace,
    semaphore: asyncio.Semaphore,
) -> Dict[str, Any]:
    payload = build_messages(problem, args.cot)
    async with semaphore:
        start = time.perf_counter()
        raw = await openai_response(
            model=args.model,
            messages=payload["messages"],
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        elapsed = time.perf_counter() - start

    pred = parse_prediction(raw, args.cot, problem["choices"])
    gold = problem["answerKey"]
    return {
        "idx": idx,
        "dialogue_id": problem["dialogue_id"],
        "gold": gold,
        "pred": pred,
        "correct": pred == gold,
        "elapsed_sec": round(elapsed, 3),
        "messages": payload["messages"],
        "raw": raw,
        "system_prompt": payload["system_prompt"],
        "user_prompt": payload["user_prompt"],
    }


async def main_async() -> None:
    args = options()

    data_path = ROOT / "data" / f"{args.dataset}.json"
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if args.max_samples is not None:
        data = data[: args.max_samples]

    safe_model = args.model.replace("/", "_").replace(":", "_")
    out_dir = Path(args.output_dir) / safe_model
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / f"{args.dataset}{'_cot' if args.cot else ''}.csv"
    jsonl_path = out_dir / f"{args.dataset}{'_cot' if args.cot else ''}.jsonl"

    semaphore = asyncio.Semaphore(max(1, args.concurrency))
    tasks = [
        evaluate_one(i, problem, args, semaphore)
        for i, problem in enumerate(data)
    ]
    results = await asyncio.gather(*tasks)
    results.sort(key=lambda x: x["idx"])

    correct = sum(1 for item in results if item["correct"])
    total = len(results)
    accuracy = correct / total if total else 0.0

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["dialogue_id", "labels", "predictions"])
        for item in results:
            writer.writerow([item["dialogue_id"], item["gold"], item["pred"]])

    with open(jsonl_path, "w", encoding="utf-8") as f:
        for item in results:
            f.write(
                json.dumps(
                    {
                        "dialogue_id": item["dialogue_id"],
                        "gold": item["gold"],
                        "pred": item["pred"],
                        "correct": item["correct"],
                        "elapsed_sec": item["elapsed_sec"],
                        "messages": item["messages"],
                        "raw": item["raw"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    for item in results:
        if args.verbose:
            print("\n" + "=" * 80)
            print(f'SAMPLE idx={item["idx"]} dialogue_id={item["dialogue_id"]}')
            print("INPUT:")
            print(json.dumps(item["messages"], ensure_ascii=False, indent=2))
            print("RAW_OUTPUT:")
            print(item["raw"])
            print("PARSED_PRED:", item["pred"])
            print("GOLD:", item["gold"])
            print("CORRECT:", item["correct"])
            print("ELAPSED_SEC:", item["elapsed_sec"])

    print("\n" + "=" * 80)
    print("FINAL METRIC:")
    print(
        json.dumps(
            {
                "model": args.model,
                "dataset": args.dataset,
                "cot": args.cot,
                "total": total,
                "correct": correct,
                "accuracy": accuracy,
                "csv_path": str(csv_path),
                "jsonl_path": str(jsonl_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    asyncio.run(main_async())
