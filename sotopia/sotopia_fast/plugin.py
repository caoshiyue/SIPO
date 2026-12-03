from __future__ import annotations

"""
Sotopia-specific ms-swift plugin:
- Register Env-driven scheduler: multi_turn_scheduler = "sotopia_native"
- Register reward func that directly uses rollout_infos["total_reward"]
"""

from swift.rollout.multi_turn import multi_turns
from swift.rewards.orm import ORM, orms

from sotopia_fast.sotopia_native_scheduler import SotopiaNativeScheduler


class SotopiaTotalReward(ORM):
    """Use pre-computed total_reward from rollout_infos (one scalar per sample)."""

    def __call__(self, completions, total_reward=None, **kwargs):
        if total_reward is None:
            # Fall back to 0; upstream should have filtered missing reward already.
            return [0.0 for _ in completions]
        # total_reward is a list[float] aligned with completions
        return [float(x) for x in total_reward]


multi_turns["sotopia_native"] = SotopiaNativeScheduler
orms["sotopia_total_reward"] = SotopiaTotalReward

