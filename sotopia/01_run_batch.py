#!/usr/bin/env python3
"""
Environment entry point: load settings from train_test_split using split + play_mode, run Sotopia, and write to Redis.

- --scenario-file: path to train_test_split.json
- --split: train | test_all | test_hard (which split to use)
- --play-mode: self_play (only test_index==0) | partner_play (run both 0 and 1)
- Silent by default; use --verbose-episode to print dialogues
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import tensorboard
from sotopia_fast.env_util import (
    setup_env,
    setup_quiet_logging,
    load_scenario_slots,
    filter_slots_by_play_mode,
    build_env_agent_combo_storage_index_list_from_slots,
    build_env_agent_combo_list,
)

setup_env()

from sotopia.server import arun_one_episode


async def run_benchmark(
    *,
    env_model: str,
    test_model: str,
    partner_model: str,
    test_agent_type: str,
    partner_agent_type: str,
    max_concurrency: int,
    tag: str,
    push_to_db: bool,
    scenario_file: str,
    split: str,
    play_mode: str,
    limit: int | None,
    overlap: bool,
    max_turn_number: int,
) -> None:
    slots = load_scenario_slots(scenario_file, split)
    slots = filter_slots_by_play_mode(slots, play_mode)
    if limit is not None:
        slots = slots[:limit]
    index_list = build_env_agent_combo_storage_index_list_from_slots(slots)

    # In self_play, explicitly mirror partner to test so the LLM and agent stay aligned.
    t_model = test_model
    p_model = partner_model
    t_agent = test_agent_type
    p_agent = partner_agent_type
    if play_mode.strip().lower() == "self_play":
        p_model = t_model
        p_agent = t_agent

    model_names = {
        "env": env_model,
        "test_model": t_model,
        "partner_model": p_model,
    }

    combo_list = build_env_agent_combo_list(
        model_names=model_names,
        env_agent_combo_storage_index_list=index_list,
        tag=tag,
        test_agent_type=t_agent,
        partner_agent_type=p_agent,
        overlap=overlap,
        max_turn_number=max_turn_number,
    )

    if not combo_list:
        logging.info("No new episodes to run (all already exist or empty list)")
        return

    logging.info(
        "Running %d episodes (split=%s, play_mode=%s, max_concurrency=%d)",
        len(combo_list),
        split,
        play_mode,
        max_concurrency,
    )

    semaphore = asyncio.Semaphore(max_concurrency)

    async def _run_one(env, agent_list):
        async with semaphore:
            try:
                return await arun_one_episode(
                    env=env,
                    agent_list=agent_list,
                    omniscient=False,  # temporary override
                    tag=tag,
                    push_to_db=push_to_db,
                )
            except Exception as e:
                logging.warning(
                    "Skipping this episode (for example, content_filter / API errors): %s",
                    e,
                    exc_info=False,
                )
                return None

    tasks = [asyncio.create_task(_run_one(env, agents)) for env, agents in combo_list]
    await asyncio.gather(*tasks)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Sotopia entry point: schedule runs by train_test_split + split + play_mode"
    )
    p.add_argument(
        "--scenario-file",
        default=os.environ.get("SOTOPIA_SCENARIO_FILE", "data_prepare/train_test_split.json"),
        help="Path to train_test_split.json",
    )
    p.add_argument(
        "--split",
        choices=["train", "test_all", "test_hard"],
        required=True,
        help="Which split to use: train / test_all / test_hard",
    )
    p.add_argument(
        "--play-mode",
        choices=["self_play", "partner_play"],
        default="partner_play",
        help="self_play runs only test_index==0; partner_play runs both 0 and 1",
    )
    p.add_argument(
        "--env-model",
        default=os.environ.get("SOTOPIA_ENV_MODEL", "custom/gpt-4o@https://openai.com/v1"),
    )
    p.add_argument(
        "--test-model",
        default=os.environ.get("SOTOPIA_TEST_MODEL", "local:Qwen2.5-7B-Instruct"),
    )
    p.add_argument(
        "--partner-model",
        default=os.environ.get(
            "SOTOPIA_PARTNER_MODEL",
            "local:Qwen2.5-7B-Instruct",
        ),
    )
    p.add_argument(
        "--test-agent",
        choices=["llm", "sipo_v2", "rollout_sipo_v2"],
        default=os.environ.get("SOTOPIA_TEST_AGENT", "llm"),
        help="Agent type on the test side",
    )
    p.add_argument(
        "--partner-agent",
        choices=["llm", "sipo_v2", "rollout_sipo_v2"],
        default=os.environ.get("SOTOPIA_PARTNER_AGENT", "llm"),
        help="Agent type on the partner side",
    )
    p.add_argument(
        "--max-concurrency",
        type=int,
        default=10,
    )
    p.add_argument("--tag", required=True, help="Tag for this batch, e.g. xxx-train or xxx-test-all")
    p.add_argument(
        "--push-to-db",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether to write to the storage backend; enabled by default and can be disabled with --no-push-to-db",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Run only the first N settings for debugging; if omitted, run all items in the current split + play_mode",
    )
    p.add_argument(
        "--overlap",
        action="store_true",
        default=False,
        help="Do not skip combos that already exist for the tag; allow reruns",
    )
    p.add_argument(
        "--max-turn-number",
        type=int,
        default=int(os.environ.get("SOTOPIA_MAX_TURN_NUMBER", "20")),
        help="Maximum number of turns for RuleBasedTerminatedEvaluator (kept consistent with the training-side env)",
    )
    p.add_argument("--verbose-episode", action="store_true", default=False)
    args = p.parse_args()

    setup_quiet_logging(args.verbose_episode)

    asyncio.run(
        run_benchmark(
            env_model=args.env_model,
            test_model=args.test_model,
            partner_model=args.partner_model,
            test_agent_type=args.test_agent,
            partner_agent_type=args.partner_agent,
            max_concurrency=args.max_concurrency,
            tag=args.tag,
            push_to_db=args.push_to_db,
            scenario_file=args.scenario_file,
            split=args.split,
            play_mode=args.play_mode,
            limit=args.limit,
            overlap=args.overlap,
            max_turn_number=args.max_turn_number,
        )
    )


if __name__ == "__main__":
    main()
