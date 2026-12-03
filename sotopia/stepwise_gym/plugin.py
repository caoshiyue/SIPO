from __future__ import annotations

"""
This plugin file needs to be adapted for your own environment.

Usage (example):
  swift rlhf --rlhf_type grpo \
    --external_plugins /path/to/PROJECT/stepwise_gym/plugin.py \
    --multi_turn_scheduler stepwise_gym \
    --use_gym_env true \
    ...
This plugin registers:
- multi_turns["stepwise_gym"] = StepWiseGymScheduler
and exposes project-local env/context registries (stepwise_gym.env).
"""

"""
Framework-only plugin placeholder.

IMPORTANT:
- stepwise_gym/ must remain environment-agnostic.
- Do NOT register environment-specific schedulers here.

Environment-specific plugins should live alongside the environment adapter,
e.g. `sotopia_fast/plugin.py`.
"""

