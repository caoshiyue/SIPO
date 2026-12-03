"""
Read EpisodeLog entries for a given tag from Redis and compute the average
reward and goal scores for the tested model (`--test-model`) and its partner.

This pairs with `07_run_fast` / `07_run_batch`: it separates the test model
from the partner model and prints statistics for both sides.

Rules:
- Only episodes whose total reward sum is not 0 are counted.
- Use `ep.models` to identify each agent's model and aggregate scores for the
  test model and the partner on the other side.

Examples:
  python 07_read_score.py --tag deepseek-v3-hard --test-model deepseek-v3
  python 07_read_score.py --tag deepseek-v3-hard --test-model deepseek-v3 -v
"""

import os
from collections.abc import Sequence
from typing import Any

os.environ.setdefault("SOTOPIA_STORAGE_BACKEND", "redis")
os.environ.setdefault("REDIS_OM_URL", "redis://127.0.0.1:6379")

from sotopia.database import EpisodeLog  # type: ignore


def _top_level_rewards(rewards: Sequence[Any]) -> list[float]:
    """Flatten `EpisodeLog.rewards` into a one-dimensional list of scalars."""
    out: list[float] = []
    for x in rewards:
        if isinstance(x, (list, tuple)) and len(x) >= 1:
            x = x[0]
        try:
            out.append(float(x))
        except (TypeError, ValueError):
            continue
    return out


def _agent_models_from_episode(ep: EpisodeLog) -> list[str]:
    """Extract the two agent model names from `ep.models`."""
    m = ep.models or []
    if len(m) == 2:
        return list(m)
    if len(m) >= 3:
        return [str(m[1]), str(m[2])]
    return []


def _find_test_model_index(agent_models: list[str], test_model: str) -> int | None:
    """Return the agent index for `test_model` with fuzzy matching.

    This supports cases like `deepseek-v3` matching `local:deepseek-v3`.
    When test/partner share the same base model and `env_util` adds
    `#test` / `#partner` suffixes automatically, prefer the entry containing
    `#test`.
    """
    test = str(test_model).strip().lower()
    matches: list[tuple[int, bool]] = []  # (index, has_test_suffix)
    for i, m in enumerate(agent_models):
        ms = str(m).lower()
        if ms == test or test in ms or ms.endswith(test):
            matches.append((i, "#test" in ms))
    if not matches:
        return None
    # If the input is a base model name (without `#test`) and a stored name
    # with `#test` exists, prefer that one.
    prefer_test_suffix = "#test" not in test
    if prefer_test_suffix:
        for i, has_test in matches:
            if has_test:
                return i
    return matches[0][0]


def _extract_goal_scores(ep: EpisodeLog) -> list[float]:
    """Extract goal scores from `ep.rewards`."""
    goal_scores: list[float] = []

    if not isinstance(ep.rewards, Sequence):
        return goal_scores
    if len(ep.rewards) < 2:
        return goal_scores

    for idx in (0, 1):
        try:
            item = ep.rewards[idx]
            if (
                isinstance(item, Sequence)
                and len(item) >= 2
                and isinstance(item[1], dict)
                and "goal" in item[1]
            ):
                val = item[1]["goal"]
                goal_scores.append(float(val))
        except (TypeError, ValueError, IndexError):
            continue

    return goal_scores


def main(
    tag: str = "test04_local",
    test_model: str | None = None,
    verbose: bool = False,
) -> None:
    if not test_model:
        raise SystemExit("`07_read_score` requires `--test-model` (consistent with `07_run_* --test-model`).")

    episodes = list(EpisodeLog.find(EpisodeLog.tag == tag).all())
    episodes.sort(key=lambda ep: ep.pk or "")

    print(f"Found {len(episodes)} episodes for tag={tag!r}")
    if len(episodes) == 0:
        print("  (If the simulation just finished, wait a few seconds and try again; each conversation is written to Redis after the episode ends.)")
        return

    reward_sum_test = 0.0
    goal_sum_test = 0.0
    reward_sum_partner = 0.0
    goal_sum_partner = 0.0
    test_counted = 0
    skipped_no_match = 0

    for ep in episodes:
        rewards = _top_level_rewards(ep.rewards or [])
        if len(rewards) < 2:
            continue

        total_reward = sum(rewards)
        if total_reward == 0:
            continue

        goal_scores = _extract_goal_scores(ep)
        agent_models = _agent_models_from_episode(ep)

        idx = _find_test_model_index(agent_models, test_model)
        if idx is None:
            skipped_no_match += 1
            continue

        partner_idx = 1 - idx

        reward_sum_test += rewards[idx]
        if len(goal_scores) > idx:
            goal_sum_test += goal_scores[idx]
        reward_sum_partner += rewards[partner_idx]
        if len(goal_scores) > partner_idx:
            goal_sum_partner += goal_scores[partner_idx]
        test_counted += 1

        if verbose:
            print(
                f"episode {ep.pk}: models={agent_models} -> test index={idx}, partner index={partner_idx}, "
                f"test reward={rewards[idx]:.4f}, goal={goal_scores[idx] if len(goal_scores) > idx else 'N/A'}; "
                f"partner reward={rewards[partner_idx]:.4f}, goal={goal_scores[partner_idx] if len(goal_scores) > partner_idx else 'N/A'}"
            )

    if skipped_no_match:
        print(f"\nSkipped {skipped_no_match} episodes (no `--test-model` match in `ep.models`)")

    print(f"\nNumber of episodes included in the statistics (excluding entries with total reward 0): {test_counted}")
    if test_counted == 0:
        print("No qualifying episodes were found, so the average cannot be computed.")
        return

    avg_reward_test = reward_sum_test / test_counted
    avg_goal_test = goal_sum_test / test_counted
    avg_reward_partner = reward_sum_partner / test_counted
    avg_goal_partner = goal_sum_partner / test_counted

    print(f"\nTest model {test_model!r} average reward: {avg_reward_test:.4f}")
    print(f"Test model {test_model!r} average goal:   {avg_goal_test:.4f}")
    print(f"Partner average reward: {avg_reward_partner:.4f}")
    print(f"Partner average goal:   {avg_goal_partner:.4f}")

    # Average the test and partner sides again to obtain an overall reward / goal score.
    overall_avg_reward = (avg_reward_test + avg_reward_partner) / 2.0
    overall_avg_goal = (avg_goal_test + avg_goal_partner) / 2.0
    print(f"\nCombined Test+Partner average reward: {overall_avg_reward:.4f}")
    print(f"Combined Test+Partner average goal:   {overall_avg_goal:.4f}")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(
        description="Compute the average reward and goal scores for the test model by tag (paired with `run_*`)."
    )
    p.add_argument("--tag", default="test04_local", help="`EpisodeLog.tag`")
    p.add_argument(
        "--test-model",
        required=True,
        help="Test model name",
    )
    p.add_argument("--verbose", "-v", action="store_true", help="Print details for each episode")
    args = p.parse_args()
    main(tag=args.tag, test_model=args.test_model, verbose=args.verbose)
