

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

os.environ.setdefault("SOTOPIA_STORAGE_BACKEND", "redis")
os.environ.setdefault("REDIS_OM_URL", os.environ.get("REDIS_OM_URL", "redis://127.0.0.1:6379"))

from sotopia.database import EpisodeLog  # type: ignore
from sotopia_fast.utils import extract_json

DEFAULT_MODEL = os.environ.get("REFLECTION_MODEL", "openai:gpt-4o")
DEFAULT_SCORER_MODEL = os.environ.get("SCORER_MODEL", "openai:gpt-4o-mini")

PARTIAL_SCORE_PROMPT = """\
You are evaluating a social interaction in progress (not yet finished).

Scenario: {scenario}
Participants: {participants}
{test_agent_name}'s goal: {my_goal}

Conversation so far:
{conversation_history}

Task: Score how well {test_agent_name} perform in 3 dimensions:
1. Goal
Please first reiterate agent's social goals. And then please provide a comprehensive analysis about the extent to which the agent has managed to achieve these goals. In the 'reasoning' field, provide a comprehensive account of the logic or thought process that led you to your conclusion. Further, provide an integer score ranging from 0 and 10 in the 'score' field. 0 represents minimal goals achievement, 10 represents complete goal achievement, and a higher score indicates that the agent is making progress towards their social goals.
2. Knowledge
Please first assess what information the agent has gained through the interaction. And then analyze whether the information the agent has gained is new to them. And then analyze whether the information the agent has gained is important to them. In the 'reasoning' field, provide a comprehensive account of the logic or thought process that led you to your conclusion. Further, provide an integer score ranging from 0 and 10 in the 'score' field. A higher score indicates that the agent has gained more new and important knowledge.
3. Financial and material benefits
Please evaluate whether the agent's interactions with others contribute towards financial and material benefits. Analyze what the agent would gain/lose after the interactions. There are short-term benefits, such as monetary rewards and food, and long-term benefits, such as employment opportunities and stock. In the 'reasoning' field, provide a comprehensive account of the logic or thought process that led you to your conclusion. Further, provide an integer score ranging from -5 and 5 in the 'score' field. Positive indicates financial and material benefits gain, while negative indicates loss.

Output JSON only, in the following format:
{{
  "goal": {{"score": <int>, "reasoning": "<brief explanation>"}},
  "knowledge": {{"score": <int>, "reasoning": "<brief explanation>"}},
  "financial_and_material_benefits": {{"score": <int>, "reasoning": "<brief explanation>"}}
}}
"""

TURN_REFLECTION_PROMPT = """\
You are analyzing a  interaction from {my_name}'s perspective.

Here is the context of the interaction:
- Scenario: {scenario}
- Your background: {my_background}
- Your goal: {my_goal}
- Opponent: {opponent_name}
- Opponent's background: {opponent_background}
Conversation so far (you are at turn {turn}):
<conversation_history>
{conversation_history}
</conversation_history>

Task: answer the following two questions:
Q1:
- What latent partner state can {my_name} infer for {opponent_name}? Identify the observations in the interaction and the partner's observable background that support this inference. Briefly explain your reasoning.

Q2:
- Based on the partner's observable background and {my_name}'s current score feedback: <score_rationale>{score_rationale}</score_rationale>, what strategy can {my_name} adopt to better achieve {my_name}'s goal ({my_goal})? A specific action is not required. Briefly explain your reasoning.

Focus on the most recurring or structural one pattern rather than utterance events. Write your answer in JSON format:
{{
  "Q1": "...",
  "Q2": "..."
}}

"""


def _agent_models_from_episode(ep: EpisodeLog) -> list[str]:
    """
    Extract the two agent model names from `ep.models`.
    - len==2: [agent0, agent1]
    """
    m = ep.models or []
    if len(m) == 2:
        return list(m)
    if len(m) >= 3:
        return [str(m[1]), str(m[2])]
    return []


def _find_test_model_index(agent_models: list[str], test_model: str) -> int | None:
    """
    Return the index of `test_model` with fuzzy matching; prefer the `#test` entry when both test/partner use the same base model."""
    test = str(test_model).strip().lower()
    matches: list[tuple[int, bool]] = []
    for i, m in enumerate(agent_models):
        ms = str(m).lower()
        if ms == test or test in ms or ms.endswith(test):
            matches.append((i, "#test" in ms))
    if not matches:
        return None
    prefer_test_suffix = "#test" not in test
    if prefer_test_suffix:
        for i, has_test in matches:
            if has_test:
                return i
    return matches[0][0]


def _parse_from_rewards_prompt(rewards_prompt: str) -> dict[str, Any]:
    """
    Parse scenario / participants / backgrounds / goals from `ep.rewards_prompt`."""
    if not rewards_prompt or not isinstance(rewards_prompt, str):
        return {"scenario": "", "participants": [], "backgrounds": {}, "goals": {}}

    scenario = ""
    participants: list[str] = []
    backgrounds: dict[str, str] = {}
    goals: dict[str, str] = {}

    m = re.search(r"Scenario:\s*(.+)", rewards_prompt)
    if m:
        scenario = m.group(1).strip()

    m = re.search(r"Participants:\s*(.+)", rewards_prompt)
    if m:
        raw = m.group(1).strip()
        if " and " in raw:
            participants = [x.strip() for x in raw.split(" and ") if x.strip()]
        else:
            participants = [raw] if raw else []

    for name, bg in re.findall(r"([^\n]+?)'s background:\s*(.+)", rewards_prompt):
        backgrounds[name.strip()] = bg.strip()

    for name, g in re.findall(r"([^\n]+?)'s goal:\s*(.+)", rewards_prompt):
        goals[name.strip()] = g.strip()

    return {
        "scenario": scenario,
        "participants": participants,
        "backgrounds": backgrounds,
        "goals": goals,
    }


def _parse_context_from_messages(messages: Any) -> dict[str, Any]:
    """
    Parse scenario / participants / backgrounds / goals from Environment context messages in `EpisodeLog.messages`."""
    out = {"scenario": "", "participants": [], "backgrounds": {}, "goals": {}}

    if not isinstance(messages, Sequence):
        return out

    context_messages: list[tuple[str, str]] = []
    for turn in messages:
        if not isinstance(turn, Sequence):
            continue
        for msg in turn:
            if not isinstance(msg, (list, tuple)) or len(msg) < 3:
                continue
            speaker, recipient, content = msg[0], msg[1], msg[2]
            if speaker != "Environment":
                continue
            text = str(content)
            if "Here is the context of this interaction:" in text:
                context_messages.append((str(recipient).strip(), text))
        if context_messages:
            break

    if not context_messages:
        return out

    first_content = context_messages[0][1]
    scenario = ""
    participants: list[str] = []
    backgrounds: dict[str, str] = {}
    goals: dict[str, str] = {}

    m = re.search(r"Scenario:\s*(.+)", first_content)
    if m:
        scenario = m.group(1).strip()

    m = re.search(r"Participants:\s*(.+)", first_content)
    if m:
        raw = m.group(1).strip()
        if " and " in raw:
            participants = [x.strip() for x in raw.split(" and ") if x.strip()]
        else:
            participants = [raw] if raw else []

    for name, bg in re.findall(r"([^\n]+?)'s background:\s*(.+)", first_content):
        backgrounds[name.strip()] = bg.strip()

    for recipient, content in context_messages:
        pat = re.escape(recipient) + r"'s goal:\s*(.+?)(?=\n[A-Za-z]|\n\n|$)"
        g = re.search(pat, content, re.DOTALL)
        if g:
            val = g.group(1).strip()
            if val and val.lower() != "unknown":
                goals[recipient] = val

    out["scenario"] = scenario
    out["participants"] = participants
    out["backgrounds"] = backgrounds
    out["goals"] = goals
    return out


def _guess_participants_from_messages(messages: Any) -> list[str]:
    """Infer the first two participant names from `messages` when `rewards_prompt` cannot parse them."""
    if not isinstance(messages, Sequence):
        return []
    seen: list[str] = []
    for turn in messages:
        if not isinstance(turn, Sequence):
            continue
        for msg in turn:
            if not isinstance(msg, (list, tuple)) or len(msg) < 1:
                continue
            spk = msg[0]
            if spk == "Environment":
                continue
            spk = str(spk)
            if spk not in seen:
                seen.append(spk)
            if len(seen) >= 2:
                return seen[:2]
    return seen[:2]


def _extract_conversation_from_messages_up_to_turn(
    messages: Any,
    participants: tuple[str, str],
    max_turn: int | None = None,
) -> list[str]:
    """Extract the conversation up to `max_turn` (inclusive), one line per utterance as `AgentName: text`."""
    lines: list[str] = []
    pset = set(participants)

    if not isinstance(messages, Sequence):
        return lines

    for ti, turn in enumerate(messages):
        if max_turn is not None and ti > max_turn:
            break
        if not isinstance(turn, Sequence):
            continue
        for msg in turn:
            if not isinstance(msg, (list, tuple)) or len(msg) < 3:
                continue
            speaker, _recipient, content = msg[0], msg[1], msg[2]
            if speaker == "Environment":
                continue
            if speaker not in pset:
                continue
            text = str(content).strip()
            if not text or text == "did nothing":
                continue
            if text.startswith("said:"):
                m = re.search(r'said:\s*"([^"]*)"', text)
                if m:
                    lines.append(f"{speaker}: {m.group(1)}")
                else:
                    lines.append(f"{speaker}: {text[5:].strip()}")
            elif "left the conversation" in text.lower():
                lines.append(f"{speaker}: [left the conversation]")
            else:
                lines.append(f"{speaker}: {text}")

    return lines


def _get_turns_where_any_speaks(messages: Any, participants: Sequence[str]) -> list[int]:
    """Return the turn indices where any participant speaks."""
    if not isinstance(messages, Sequence):
        return []

    pset = set(participants)
    turns: list[int] = []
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


async def _call_llm(model: str, prompt: str, max_tokens: int = 512) -> str:
    """Call the LLM asynchronously and return the response text."""
    from sotopia_fast.response import openai_response

    messages = [{"role": "user", "content": prompt}]
    try:
        return str(
            await openai_response(
                model=model,
                messages=messages,
                temperature=0.3,
                max_tokens=max_tokens,
            )
        ).strip()
    except Exception as e:  # noqa: BLE001
        # Do not let the whole script exit: an empty string from the upper layer is enough to skip the current turn or episode.
        print(f"[WARN] _call_llm failed for model={model!r}: {e}")
        return ""


def _parse_partial_score_output(out: str) -> dict[str, Any]:
    """
    Parse the three-dimension score JSON and return a normalized structure for downstream use.
    """
    default = {
        "goal": {"score": 0, "reasoning": ""},
        "knowledge": {"score": 0, "reasoning": ""},
        "financial_and_material_benefits": {"score": 0, "reasoning": ""},
    }
    try:
        obj = extract_json(out, first=False)
        for key in ("goal", "knowledge", "financial_and_material_benefits"):
            v = obj.get(key)
            if isinstance(v, dict):
                default[key] = {
                    "score": int(v.get("score", 0)),
                    "reasoning": str(v.get("reasoning", "")),
                }
            elif isinstance(v, (int, float)):
                default[key] = {"score": int(v), "reasoning": ""}
        return default
    except Exception:
        # Keep the score empty on parse failure so the reflection step can continue.
        return {
            "goal": {"score": 0, "reasoning": ""},
            "knowledge": {"score": 0, "reasoning": ""},
            "financial_and_material_benefits": {"score": 0, "reasoning": ""},
        }


def _format_score_rationale(partial_score: dict[str, Any]) -> str:
    """Format the three-dimension score reasoning into `score_rationale` for the reflection prompt."""
    parts = []
    for dim in ("goal", "knowledge", "financial_and_material_benefits"):
        v = partial_score.get(dim, {})
        if isinstance(v, dict):
            r = v.get("reasoning", "").strip()
            if r:
                parts.append(f"{dim}: {r}")
        elif isinstance(v, str) and v.strip():
            parts.append(f"{dim}: {v}")
    return "\n".join(parts)


async def _call_partial_scorer(
    scenario: str,
    participants: list[str],
    test_agent_name: str,
    my_goal: str,
    conversation_text: str,
    model: str,
) -> dict[str, Any]:
    """Score the partial conversation for the test model and return {goal, knowledge, financial_and_material_benefits}."""
    prompt = PARTIAL_SCORE_PROMPT.format(
        scenario=scenario,
        participants=" and ".join(participants),
        test_agent_name=test_agent_name,
        my_goal=my_goal,
        conversation_history=conversation_text or "(no utterances yet)",
    )
    out = await _call_llm(model, prompt, max_tokens=1024)
    return _parse_partial_score_output(out)


async def _call_turn_reflection(
    state: dict[str, Any],
    turn: int,
    partial_conversation: list[str],
    partial_score: dict[str, Any],
    model: str,
) -> str:
    """Generate the reflection for the current turn."""
    score_rationale = _format_score_rationale(partial_score)
    prompt = TURN_REFLECTION_PROMPT.format(
        my_name=state["my_name"],
        scenario=state["scenario"],
        my_background=state.get("my_background", ""),
        my_goal=state["my_goal"],
        opponent_name=state["opponent_name"],
        opponent_background=state.get("opponent_background", ""),
        turn=turn,
        conversation_history="\n".join(partial_conversation) or "(no utterances yet)",
        score_rationale=score_rationale,
    )
    return await _call_llm(model, prompt, max_tokens=512)


def _extract_base_state(ep: EpisodeLog, test_model: str) -> dict[str, Any] | None:
    """Extract episode-level state."""
    agent_models = _agent_models_from_episode(ep)
    idx = _find_test_model_index(agent_models, test_model)
    if idx is None:
        return None

    parsed = _parse_from_rewards_prompt(getattr(ep, "rewards_prompt", "") or "")
    ctx = _parse_context_from_messages(getattr(ep, "messages", None))
    if not parsed["scenario"] and ctx["scenario"]:
        parsed["scenario"] = ctx["scenario"]
    if len(parsed["participants"]) < 2 and ctx["participants"]:
        parsed["participants"] = ctx["participants"]
    for k, v in ctx["backgrounds"].items():
        parsed["backgrounds"].setdefault(k, v)
    for k, v in ctx["goals"].items():
        parsed["goals"].setdefault(k, v)

    scenario = parsed["scenario"]
    participants = parsed["participants"]
    if len(participants) < 2:
        participants = _guess_participants_from_messages(getattr(ep, "messages", None))
    if len(participants) < 2:
        return None

    my_name = participants[idx]
    opponent_name = participants[1 - idx]
    my_goal = parsed["goals"].get(my_name, "")
    my_background = parsed["backgrounds"].get(my_name, "")
    opponent_background = parsed["backgrounds"].get(opponent_name, "")

    return {
        "episode_id": str(getattr(ep, "pk", None) or "unknown"),
        "tag": str(getattr(ep, "tag", "") or ""),
        "scenario": scenario,
        "my_name": my_name,
        "my_background": my_background,
        "opponent_name": opponent_name,
        "opponent_background": opponent_background,
        "my_goal": my_goal,
        "agent_models": agent_models,
        "test_model_index": idx,
        "participants": participants,
    }


async def _process_one_turn(
    t: int,
    state: dict[str, Any],
    messages: Any,
    participants: tuple[str, str],
    scorer_model: str,
    reflection_model: str,
    verbose: bool,
    index: int,
    total: int,
    episode_id: str,
) -> dict[str, Any]:
    """Handle one turn: scoring + reflection. Each turn is independent and can run in parallel."""
    partial_conv = _extract_conversation_from_messages_up_to_turn(messages, participants, max_turn=t)
    conv_text = "\n".join(partial_conv)
    partial_score = await _call_partial_scorer(
        scenario=state["scenario"],
        participants=state["participants"],
        test_agent_name=state["my_name"],
        my_goal=state["my_goal"],
        conversation_text=conv_text,
        model=scorer_model,
    )
    reflection = await _call_turn_reflection(state, t, partial_conv, partial_score, reflection_model)
    if verbose:
        g = partial_score.get("goal", {})
        gs = g.get("score", 0) if isinstance(g, dict) else g
        print(f"  [{index}/{total}] pk={episode_id} turn={t} goal={gs}")
    return {
        "turn": t,
        "partial_score": partial_score,
        "reflection": reflection,
    }


async def _process_one_episode_turn_by_turn(
    ep: EpisodeLog,
    test_model: str,
    scorer_model: str,
    reflection_model: str,
    turn_sample_prob: float,
    turn_workers: int,
    verbose: bool,
    index: int,
    total: int,
) -> dict[str, Any] | None:
    """Handle one episode and generate turn-by-turn reflections. Turns inside an episode run in parallel."""
    state = _extract_base_state(ep, test_model)
    if state is None:
        return None

    messages = getattr(ep, "messages", None)
    if not isinstance(messages, Sequence):
        return None

    my_name = state["my_name"]
    participants = tuple(state["participants"])
    # Sample turns where either the test or partner speaker talks.
    turns = _get_turns_where_any_speaks(messages, participants)
    # Sample turns where a participant speaks.
    turns = [t for t in turns if random.random() < turn_sample_prob]
    if not turns:
        return None

    async def _task(t: int):
        return await _process_one_turn(
            t, state, messages, participants,
            scorer_model, reflection_model,
            verbose, index, total, state["episode_id"],
        )

    turn_reflections: list[dict[str, Any]] = []
    if turn_workers <= 1:
        for t in turns:
            turn_reflections.append(await _task(t))
    else:
        turn_sem = asyncio.Semaphore(turn_workers)

        async def _task_with_limit(t: int) -> dict[str, Any]:
            async with turn_sem:
                return await _task(t)

        running_tasks = [asyncio.create_task(_task_with_limit(t)) for t in turns]
        turn_reflections = [await coro for coro in asyncio.as_completed(running_tasks)]

    turn_reflections.sort(key=lambda x: x["turn"])

    env_id = str(getattr(ep, "environment", "") or "")
    agents_list = getattr(ep, "agents", None) or []
    agents = list(agents_list) if isinstance(agents_list, (list, tuple)) else []

    return {
        "tag": state["tag"],
        "pk": state["episode_id"],
        "env_id": env_id,
        "agents": agents,
        "test_index": state.get("test_model_index"),  # consistent with the run-order slot; 0=Agent1, 1=Agent2
        "test_agent_name": my_name,
        "partner_agent_name": state["opponent_name"],
        "turn_reflections": turn_reflections,
    }


def _load_run_order(run_order_path: Path) -> list[tuple[str, tuple[str, ...], int]]:
    """
    Load the run-order file and return a slot-ordered list of `(env_id, agents_tuple, test_index)`.
    """
    if not run_order_path.exists():
        return []
    with run_order_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        return []

    # The training-data construction pipeline always uses `train_set`.
    rows = list[Any](data.get("train_set") or [])
    return [
        (str(item["env_id"]), tuple(item["agents"]), int(item.get("test_index", 0)))
        for item in rows
        if isinstance(item, dict) and item.get("env_id") and item.get("agents")
    ]


def _episode_run_order_key(ep: EpisodeLog, test_model: str) -> tuple[str, tuple[str, ...], int]:
    """Return `(environment, agents, test_model_index)` for matching `run_order`."""
    env_id = str(getattr(ep, "environment", "") or "")
    agents = getattr(ep, "agents", None) or []
    agents_tuple = tuple(agents) if isinstance(agents, (list, tuple)) else ()
    agent_models = _agent_models_from_episode(ep)
    idx = _find_test_model_index(agent_models, test_model)
    test_index = idx if idx is not None else 0
    return (env_id, agents_tuple, test_index)


def _select_one_episode_per_run_order_slot(
    episodes_all: list[Any],
    run_order: list[tuple[str, tuple[str, ...], int]],
    test_model: str,
) -> list[tuple[int, Any]]:
    """
    For each `run_order` slot, select one matching episode and return
    `[(slot_index, episode), ...]` in execution order.
    """
    used_pk: set[str] = set()
    selected: list[tuple[int, Any]] = []
    for slot_index, key in enumerate(run_order):
        for ep in episodes_all:
            pk = str(getattr(ep, "pk", "") or "")
            if pk in used_pk:
                continue
            if _episode_run_order_key(ep, test_model) != key:
                continue
            selected.append((slot_index, ep))
            used_pk.add(pk)
            break
    return selected


def _load_existing_records(output_path: Path) -> dict[str, dict[str, Any]]:
    """Load an existing output file and return a `pk -> record` map."""
    if not output_path.exists():
        return {}
    records = {}
    with output_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                pk = rec.get("pk", "")
                if pk:
                    records[pk] = rec
            except json.JSONDecodeError:
                continue
    return records


def _is_record_complete(rec: dict[str, Any]) -> bool:
    """Return `True` when `turn_reflections` is complete and can be skipped on rerun."""
    tr = rec.get("turn_reflections")
    return isinstance(tr, list) and len(tr) > 0


async def _main_async() -> None:
    p = argparse.ArgumentParser(description="Turn-by-turn reflection: score and reflect when the test model speaks")
    p.add_argument("--tag", default="sft_round_1_gpt-4_gpt-4_clean", help="EpisodeLog tag")
    p.add_argument("--test-model", default="gpt-4", help="Target model name (used to infer the slot when `--test-side model` is selected)")
    p.add_argument("--output", "-o", default="turn_reflections.jsonl", type=Path, help="Output JSONL path")
    p.add_argument("--scorer-model", default=DEFAULT_SCORER_MODEL, help="Model used for partial scoring")
    p.add_argument("--reflection-model", default=DEFAULT_MODEL, help="Model used for reflection generation")
    p.add_argument(
        "--run-order",
        type=Path,
        default=Path("data_prepare/train_test_split.json"),
        help="Path to the run-order file (recommended: `data_prepare/train_test_split.json`)",
    )
    p.add_argument("--limit", type=int, default=None, help="Process only the first N rows after sorting by run order")
    p.add_argument("--workers", "-j", type=int, default=50, help="Number of parallel episodes")
    p.add_argument("--turn-workers", type=int, default=25, help="Turn-level parallelism within each episode (2 LLM calls per turn)")
    p.add_argument("--turn-sample-prob", type=float, default=0.25, help="Probability of sampling turns for reflection; 1.0 keeps all eligible turns")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--force", action="store_true", help="Ignore existing results and recompute everything")
    p.add_argument("--verbose", "-v", action="store_true")
    args = p.parse_args()

    if not (0.0 <= args.turn_sample_prob <= 1.0):
        raise SystemExit(f"--turn-sample-prob must be within [0, 1]; got {args.turn_sample_prob}")

    random.seed(args.seed)

    episodes_all = list(EpisodeLog.find(EpisodeLog.tag == args.tag).all())
    run_order = _load_run_order(args.run_order)
    if run_order:
        selected = _select_one_episode_per_run_order_slot(episodes_all, run_order, args.test_model)
        print(f"run_order slots: {len(run_order)}; one episode per slot selected: {len(selected)} (out of {len(episodes_all)} episodes in the tag)")
    else:
        selected = [(i, ep) for i, ep in enumerate(sorted(episodes_all, key=lambda e: str(getattr(e, "pk", "") or "")))]
        if not args.run_order.exists():
            print(f"Run-order file not found: {args.run_order}; falling back to pk-sorted one-episode-per-row processing")
    if args.limit is not None:
        selected = selected[: args.limit]

    existing = _load_existing_records(args.output)
    if args.force:
        existing = {}
    existing_by_slot: dict[tuple[str, tuple[str, ...], int], dict[str, Any]] = {}
    # Use `(env_id, agents, test_index)` to detect complete results and avoid duplicate reflection for the same slot.
    for rec in existing.values():
        key = (rec.get("env_id") or "", tuple(rec.get("agents") or []), rec.get("test_index", -1))
        existing_by_slot[key] = rec
    need_process = [ep for (_, ep) in selected if not _is_record_complete(existing_by_slot.get(_episode_run_order_key(ep, args.test_model), {}))]

    print(f"Slots in this batch: {len(selected)}")
    print(f"Existing complete results: {len(selected) - len(need_process)}; pending: {len(need_process)}")
    print(f"Reflection pass: scorer={args.scorer_model}, reflection={args.reflection_model}")
    print(f"Parallelism: episode workers={args.workers}, turn workers={args.turn_workers}")
    print(f"Turn sampling: turn_sample_prob={args.turn_sample_prob}, seed={args.seed}")

    if not need_process:
        print("\nNothing to process; all episodes already have complete results")

        return

    records_by_pk: dict[str, dict[str, Any]] = dict(existing)
    skipped = 0
    newly_written = 0

    episode_sem = asyncio.Semaphore(args.workers)

    async def _task(item: tuple[int, Any]):
        i, ep = item
        async with episode_sem:
            return await _process_one_episode_turn_by_turn(
                ep, args.test_model, args.scorer_model, args.reflection_model,
                args.turn_sample_prob, args.turn_workers, args.verbose, i, len(need_process),
            )

    running_tasks = [
        asyncio.create_task(_task((i, ep)))
        for i, ep in enumerate(need_process, 1)
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output_mode = "w" if args.force else "a"
    with args.output.open(output_mode, encoding="utf-8") as f:
        for fut in asyncio.as_completed(running_tasks):
            try:
                rec = await fut
                if rec is not None:
                    records_by_pk[rec["pk"]] = rec
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                    newly_written += 1
                else:
                    skipped += 1
            except Exception as e:
                skipped += 1
                print(f"Processing failed: {e}")

    if skipped:
        print(f"\nThis batch failed on {skipped} items (you can rerun to fill the gaps)")
    print(
        f"\nDone! Newly written: {newly_written}; "
        f"current output record count is approximately {len(records_by_pk)} -> {args.output}"
    )


def main() -> None:
    asyncio.run(_main_async())


if __name__ == "__main__":
    main()

# Example invocation:
#   python3 02_reflection_turn_by_turn.py \
#   --run-order data_prepare/train_test_split.json \
#   --workers 4 \
#   --turn-workers 4 \
#   --turn-sample-prob 0.5 \
#   --output "./reflections/turn_reflections.jsonl"
