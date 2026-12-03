# Agent Trajectory Mode

When `SWIFT_AGENT_TRAJECTORY_MODE=1` is enabled, this branch uses a GRPO training flow designed for agentic tasks.

## Files to Replace

Replace `grpo_trainer.py` and `rollout_mixin.py` with the versions in:

- `.conda/envs/st/lib/python3.10/site-packages/swift/rlhf_trainers/grpo_trainer.py`
- `.conda/envs/st/lib/python3.10/site-packages/swift/rlhf_trainers/rollout_mixin.py`

## Environment Variables

### Required

```bash
export SWIFT_AGENT_TRAJECTORY_MODE="${SWIFT_AGENT_TRAJECTORY_MODE:-1}"
```

### Optional debug output

```bash
export AGENT_DEBUG_PATH="${AGENT_DEBUG_PATH:-$./output/agent_debug.jsonl}"
```

## Goal of the Modification

Swift's original dynamic multi-turn logic is better suited to scenarios where one request returns multiple completions or multi-turn outputs. Our agentic task setting instead requires:

- Computing reward / advantage over the full trajectory
- Sharing the same advantage across all steps in one trajectory
- Treating each step as an independent sample during Transformer training

## Core Logic

1. Add `trajectory_id` to rollout outputs
   - This identifies steps from the same trajectory for advantage aggregation

2. Turn each step into an independent training sample
   - After rollout parsing, assign a unique step-level `request_id` to each step
   - This makes every `(S_t, A_t)` pair an independent training sample

3. Assign after rollout gather and global reconstruction

## Why This Change Is Needed

This design satisfies two requirements at the same time:

- Preserve the trajectory-level credit assignment needed by agentic tasks
- Avoid duplicate gradient reduction errors triggered by Swift's native dynamic multi-turn path under DeepSpeed

