#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(
        description=(
            "Convert `train_test_split.json` into a Swift GRPO-readable JSONL "
            "(one scenario config per line for `sotopia_native` scheduler)."
        )
    )
    p.add_argument(
        "--scenario-file",
        type=Path,
        default=Path(__file__).resolve().parent / "train_test_split.json",
        help="Path to `train_test_split.json` (defaults to the same directory)",
    )
    p.add_argument(
        "--split",
        type=str,
        default="train_set",
        help="Top-level key in `train_test_split.json` (for example `train_set` / `test_set`)",
    )
    p.add_argument(
        "--play-mode",
        type=str,
        default="all",
        help="When `split` is a dict, choose the sub-key (for example `all`). Ignored when `split` itself is a list.",
    )
    p.add_argument("--max-examples", type=int, default=0, help="Maximum number of rows to write; 0 means no truncation")
    p.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "grpo_dataset_from_train_test_split.jsonl",
        help="Output JSONL path (defaults to `data_prepare/`). Format: `messages + env_config`.",
    )
    args = p.parse_args()

    obj = json.loads(args.scenario_file.read_text(encoding="utf-8"))
    base = obj.get(args.split)
    if isinstance(base, list):
        rows = base
    elif isinstance(base, dict):
        rows = base.get(args.play_mode) or []
    else:
        rows = []
    if not isinstance(rows, list):
        raise SystemExit(f"Unexpected structure: {args.split} is not a list or dict")

    if args.max_examples and args.max_examples > 0:
        rows = rows[: args.max_examples]

    out_path: Path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    kept = 0
    with out_path.open("w", encoding="utf-8") as w:
        for r in rows:
            env_id = str((r or {}).get("env_id") or "").strip()
            agents = (r or {}).get("agents") or (r or {}).get("agent_ids") or []
            test_index = int((r or {}).get("test_index", 0))
            if not env_id or not isinstance(agents, list) or len(agents) != 2:
                continue

            rec = {
                "messages": [{"role": "user", "content": "placeholder"}],
                "env_config": {
                    "env_id": env_id,
                    "agent_ids": [str(agents[0]), str(agents[1])],
                    "test_index": test_index,
                },
            }
            w.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1

    if kept == 0:
        raise SystemExit("No valid rows were written. Please check `split` / `play-mode` and the source file.")
    print(f"Wrote {kept} rows to {out_path}")


if __name__ == "__main__":
    main()

