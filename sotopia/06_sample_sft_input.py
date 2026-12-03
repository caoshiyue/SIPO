from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

from collections.abc import Sequence
from typing import Any

os.environ.setdefault("SOTOPIA_STORAGE_BACKEND", "redis")
os.environ.setdefault("REDIS_OM_URL", os.environ.get("REDIS_OM_URL", "redis://127.0.0.1:6379"))

from sotopia.database import AgentProfile, EnvironmentProfile, EpisodeLog  # type: ignore


def _normalize_model_name(name: str) -> str:
    """Strip suffixes such as `#test` / `#partner` and return the base model name."""
    return str(name or "").split("#", 1)[0]


def _find_test_agent_index(ep: EpisodeLog, test_model: str) -> int | None:
    """
    Determine which side matches `test_model` based on `EpisodeLog.models`.
    - `EpisodeLog.models` looks like `[env_model, model_for_agent_0, model_for_agent_1]`
    - If the model names are the same, the agent side carries `#test` / `#partner`
      suffixes
    """
    models = getattr(ep, "models", None) or []
    if not isinstance(models, (list, tuple)) or len(models) < 3:
        return None
    target = _normalize_model_name(test_model)
    for agent_idx, m in enumerate(models[1:3]):
        if _normalize_model_name(m) == target:
            return agent_idx  # 0 or 1 (index in the `agents` list)
    return None


def _get_agent_goal(env_id: str, agent_index: int) -> str:
    """Return the goal for the given agent from `EnvironmentProfile`."""
    if not env_id:
        return ""
    try:
        env_profile = EnvironmentProfile.get(env_id)
    except Exception:  # noqa: BLE001
        return ""
    goals = getattr(env_profile, "agent_goals", None) or []
    if isinstance(goals, (list, tuple)) and 0 <= agent_index < len(goals):
        return str(goals[agent_index] or "")
    return ""


def _load_run_order(run_order_path: Path) -> list[tuple[str, tuple[str, ...], int]]:
    """
    Load `data_prepare/train_test_split.json` and return
    a list of `(env_id, agents_tuple, test_index)`.
    """
    if not run_order_path.exists():
        return []
    with run_order_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        return []

    # The training-data construction pipeline always uses `train_set`.
    rows = list(data.get("train_set") or [])

    result: list[tuple[str, tuple[str, ...], int]] = []
    for item in rows:
        if not isinstance(item, dict):
            continue
        env_id = item.get("env_id")
        agents = item.get("agents")
        if not env_id or not agents:
            continue
        test_index = int(item.get("test_index", 0))
        result.append((str(env_id), tuple(agents), test_index))
    return result


def _episode_run_order_key(ep: EpisodeLog, test_model: str) -> tuple[str, tuple[str, ...], int]:
    """Return `(environment, agents, test_index)` for run-order matching."""
    env_id = str(getattr(ep, "environment", "") or "")
    agents = getattr(ep, "agents", None) or []
    agents_tuple = tuple(agents) if isinstance(agents, (list, tuple)) else ()
    idx = _find_test_agent_index(ep, test_model)
    test_index = idx if idx is not None else 0
    return (env_id, agents_tuple, test_index)


def _episode_env_agents_key(ep: EpisodeLog) -> tuple[str, tuple[str, ...]]:
    """Return only `(environment, agents)` for non-`model` `--test-side` modes."""
    env_id = str(getattr(ep, "environment", "") or "")
    agents = getattr(ep, "agents", None) or []
    agents_tuple = tuple(agents) if isinstance(agents, (list, tuple)) else ()
    return (env_id, agents_tuple)


def _select_one_episode_per_run_order_slot(
    episodes_all: list[Any],
    run_order: list[tuple[str, tuple[str, ...], int]],
    test_model: str,
    *,
    match_test_index: bool = True,
) -> list[tuple[int, Any]]:
    """
    Select one episode per run-order slot, returning
    `[(slot_index, episode), ...]` in run-order sequence.

    If multiple episodes map to the same slot, keep the first one.
    `match_test_index=True` means the full `(env_id, agents, test_index)` tuple
    must match, which requires the same inference as `--test-model`.
    `match_test_index=False` matches only `(env_id, agents)` so that
    `--test-side random/0/1` ignores slot-side inference.
    """
    used_pk: set[str] = set()
    selected: list[tuple[int, Any]] = []
    for slot_index, key in enumerate(run_order):
        env_id, agents_tuple, _ro_test_idx = key
        for ep in episodes_all:
            pk = str(getattr(ep, "pk", "") or "")
            if pk in used_pk:
                continue
            if match_test_index:
                if _episode_run_order_key(ep, test_model) != key:
                    continue
            else:
                ep_env, ep_agents = _episode_env_agents_key(ep)
                if ep_env != env_id or ep_agents != agents_tuple:
                    continue
            selected.append((slot_index, ep))
            used_pk.add(pk)
            break
    return selected


def _guess_participants_from_messages(messages: Any) -> list[str]:
    """
    Infer the participant name list from `EpisodeLog.messages` so it matches
    the speaker field in the dialogue instead of using the Agent PK encoding.
    """
    if not isinstance(messages, Sequence):
        return []
    names: list[str] = []
    for turn in messages:
        if not isinstance(turn, Sequence):
            continue
        for msg in turn:
            if not isinstance(msg, (list, tuple)) or len(msg) < 3:
                continue
            speaker = str(msg[0]).strip()
            if not speaker or speaker == "Environment":
                continue
            if speaker not in names:
                names.append(speaker)
                if len(names) >= 2:
                    return names
    return names


def _get_environment_text_for_agent(turn: Any, my_name: str) -> str | None:
    """
    Extract the `Environment -> my_name` content from one `messages[i]` turn.
    Convention: each turn begins with `(Environment, agent_a, ...)` and
    `(Environment, agent_b, ...)`.
    """
    if not isinstance(turn, Sequence):
        return None
    for msg in turn:
        if not isinstance(msg, (list, tuple)) or len(msg) < 3:
            continue
        speaker, recipient, content = msg[0], msg[1], msg[2]
        if speaker == "Environment" and str(recipient) == str(my_name):
            return str(content)
    return None


def _build_history_from_environment_chain(
    messages: Any,
    my_name: str,
    last_turn_inclusive: int,
) -> str:
    """
    Match the online behavior: when the tested agent is about to process turn
    `t`, the visible history is the concatenation of every Environment message
    sent to that agent in `messages[0]..messages[t]`.

    The first turn contains the full scenario; later turns are usually
    incremental `Turn #k` summaries.

    `last_turn_inclusive` aligns with the SFT sample field `turn`, taking
    `messages[0..t]` as `t + 1` Environment text blocks.
    """
    if not isinstance(messages, Sequence) or last_turn_inclusive < 0:
        return ""
    parts: list[str] = []
    for ti in range(min(last_turn_inclusive + 1, len(messages))):
        block = _get_environment_text_for_agent(messages[ti], my_name)
        if block and block.strip():
            parts.append(block.rstrip())
    return "\n\n".join(parts)


def _has_my_speak_at_turn(
    messages: Any,
    my_name: str,
    target_turn_t: int,
) -> bool:
    """Check whether `messages[target_turn_t]` contains a valid utterance by the tested agent."""
    if not isinstance(messages, Sequence) or target_turn_t < 0 or target_turn_t >= len(messages):
        return False
    turn = messages[target_turn_t]
    if not isinstance(turn, Sequence):
        return False
    for msg in turn:
        if not isinstance(msg, (list, tuple)) or len(msg) < 3:
            continue
        speaker, _, content = msg[0], msg[1], msg[2]
        if str(speaker) != str(my_name):
            continue
        text = str(content).strip()
        if not text or text == "did nothing":
            continue
        if text.startswith("said:") or "left the conversation" in text.lower():
            return True
    return False


def _get_turns_where_any_speaks(messages: Any, participants: Sequence[str]) -> list[int]:
    """Return the turn indices where any participant speaks."""
    turns: list[int] = []
    if not isinstance(messages, Sequence):
        return turns
    pset = set(participants)
    for ti, turn in enumerate(messages):
        if not isinstance(turn, Sequence):
            continue
        for msg in turn:
            if not isinstance(msg, (list, tuple)) or len(msg) < 3:
                continue
            speaker, _recipient, content = msg[0], msg[1], msg[2]
            if speaker not in pset:
                continue
            text = str(content).strip()
            if not text or text == "did nothing":
                continue
            if text.startswith("said:") or "left the conversation" in text.lower():
                turns.append(ti)
                break
    return turns


def main():
    p = argparse.ArgumentParser(description="Extract SFT input JSONL from `EpisodeLog`")
    p.add_argument("--tag", default="sft_round_1_gpt-4_gpt-4_clean", help="`EpisodeLog.tag`")
    p.add_argument("--test-model", default="gpt-4", help="Test model name (used to infer the slot only when `--test-side model` is selected)")
    p.add_argument(
        "--test-side",
        choices=["model", "random", "0", "1"],
        default="random",
        help=(
            "Which side of `agents[0]` / `agents[1]` to process: "
            "`model` = align by `models` and `--test-model`; "
            "`random` = randomly choose 0 or 1 per episode; "
            "`0` / `1` = fixed slot (does not depend on model inference and covers both positions)"
        ),
    )
    p.add_argument("-o", "--output", type=Path, default=Path("sft_input.jsonl"), help="Output JSONL path")
    p.add_argument(
        "--run-order",
        type=Path,
        default=Path("data_prepare/train_test_split.json"),
        help="Run-order file path (recommended: `data_prepare/train_test_split.json`)",
    )
    p.add_argument("--limit", type=int, default=2000, help="Maximum number of steps to process")
    p.add_argument(
        "--turn-sample-prob",
        type=float,
        default=0.25,
        help="Turn sampling probability (aligned with `06_reflection_turn_by_turn`); `1.0` keeps all turns",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for turn sampling (aligned with `06_reflection_turn_by_turn`)",
    )
    args = p.parse_args()

    episodes = list(EpisodeLog.find(EpisodeLog.tag == args.tag).all())
    run_order = _load_run_order(args.run_order)

    match_ro_test_idx = args.test_side == "model"
    if run_order:
        selected_pairs = _select_one_episode_per_run_order_slot(
            episodes,
            run_order,
            args.test_model,
            match_test_index=match_ro_test_idx,
        )
        selected = [ep for (_slot_index, ep) in selected_pairs]
    else:
        selected = list(episodes)

    if args.limit:
        selected = selected[: args.limit]

    if not (0.0 <= args.turn_sample_prob <= 1.0):
        raise SystemExit(f"`--turn-sample-prob` must be within [0, 1]; current value is {args.turn_sample_prob}")
    random.seed(args.seed)

    count = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fout:
        for ep in selected:
            if args.test_side == "model":
                test_index = _find_test_agent_index(ep, args.test_model)
                if test_index is None:
                    continue
            elif args.test_side == "random":
                test_index = random.randint(0, 1)
            else:
                test_index = int(args.test_side)

            agents = getattr(ep, "agents", None) or []
            if not isinstance(agents, (list, tuple)) or len(agents) < 2:
                continue

            messages = getattr(ep, "messages", None)

            # Prefer inferring the dialogue speaker names directly from `messages`
            # (for example Ava / Noah) so they match the `speaker` field.
            participants: list[str] = _guess_participants_from_messages(messages)

            # Fall back to `AgentProfile` / `agent_id` if the names cannot be inferred reliably.
            if len(participants) < 2:
                try:
                    agent_profiles = [AgentProfile.get(aid) for aid in agents]
                except Exception:  # noqa: BLE001
                    agent_profiles = []

                participants = []
                for i, aid in enumerate(agents):
                    name = ""
                    if i < len(agent_profiles):
                        ap = agent_profiles[i]
                        name = getattr(ap, "name", "") or getattr(ap, "agent_name", "")
                    participants.append(name or str(aid))

            if len(participants) < 2 or test_index >= len(participants):
                continue

            my_name = participants[test_index]
            env_id = str(getattr(ep, "environment", "") or "")
            my_goal = _get_agent_goal(env_id, test_index)
            # Used to compare against the slot inferred from `models` when
            # `--test-side random/0/1` is selected.
            model_inferred_test_index = _find_test_agent_index(ep, args.test_model)

            # Sample turns where either the test or partner side speaks.
            # The history is built by chaining Environment -> my_name messages.
            speak_turns = _get_turns_where_any_speaks(messages, participants)
            # Randomly sample turns used for SFT generation; when `t >= 10`,
            # the probability is doubled (capped at 1.0) to slightly increase
            # the share of later turns.
            p0 = args.turn_sample_prob
            speak_turns = [
                t
                for t in speak_turns
                if random.random() < min(1.0, p0 * (3.0 if t >= 10 else 1.0))
            ]

            for t in speak_turns:
                # Keep only steps where the tested agent speaks in this turn so
                # the sample aligns with the action to be predicted.
                if not _has_my_speak_at_turn(messages, my_name, t):
                    continue
                history = _build_history_from_environment_chain(messages, my_name, t)
                if not history.strip():
                    history = "(no conversation yet)"
                speak_ordinal = (t - test_index) // 2 if test_index in (0, 1) else 0
                rec = {
                    "agent": my_name,
                    "history": history,
                    "agent_goal": my_goal,
                    "episode_id": str(getattr(ep, "pk", "")),
                    "turn": t,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                count += 1

    print(f"? Extracted {count} SFT samples -> {args.output}")


if __name__ == "__main__":
    main()
