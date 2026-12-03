from __future__ import annotations

import logging
import os
import uuid
from typing import Any, Dict, Optional

from swift.infer_engine.protocol import RequestConfig, RolloutInferRequest, RolloutOutput
from swift.rollout.multi_turn import RolloutScheduler
from swift.template import Messages

from stepwise_gym.infer_engine_context import InferEngineContext
from stepwise_gym.trajectory_log import clear_episode_events, pop_all_events, pop_episode_events


def _use_agent_trajectory_mode() -> bool:
    return True#os.environ.get("SWIFT_AGENT_TRAJECTORY_MODE", "0").strip() in {"1", "true", "True"}


def _trainee_r0_plus_goal(rewards: Any, trainee_idx: int) -> float | None:
    """
    Parse the trained side's `(R0 + goal)` from `EpisodeLog.rewards`.

    The structure matches `04_read_score._extract_goal_scores` /
    `_top_level_rewards`:
    `rewards[i]` can be `(scalar_score, {..., "goal": float, ...})`.
    If only a scalar is present, `goal` is treated as 0.
    """
    if not isinstance(rewards, list) or trainee_idx < 0 or len(rewards) <= trainee_idx:
        return None
    item = rewards[trainee_idx]
    try:
        if isinstance(item, (list, tuple)) and len(item) >= 1:
            r0 = float(item[0])
            goal = 0.0
            if (
                len(item) >= 2
                and isinstance(item[1], dict)
                and "goal" in item[1]
            ):
                goal = float(item[1]["goal"])
            return r0 + goal*0.1
        return float(item)
    except (TypeError, ValueError):
        return None


def setup_quiet_logging(verbose_episode: bool = False) -> None:
    """
    Silence noisy output from Sotopia / LLM-related components.
    - Set the root logger to WARNING
    - Force `sotopia.generation` and similar loggers to WARNING
    - Hide `sotopia.server`'s `rich.print` when not verbose
    """
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    noisy_loggers = [
        "sotopia",
        "sotopia.envs",
        "sotopia.server",
        "sotopia.agents",
        "sotopia.messages",
        "sotopia.generation",
        "httpx",
        "openai",
        "litellm",
    ]
    for name in noisy_loggers:
        logger = logging.getLogger(name)
        logger.setLevel(logging.WARNING)
        for h in logger.handlers:
            h.setLevel(logging.WARNING)

    if not verbose_episode:
        import sotopia.server as _sotopia_server

        def _quiet_print(*_args, **_kwargs) -> None:
            return None

        _sotopia_server.rich.print = _quiet_print  # type: ignore[assignment]


class SotopiaNativeScheduler(RolloutScheduler):
    """
    Scheduler for the Sotopia environment adaptation layer (`Env-driven`).
    - It does not run a step loop; instead it calls `sotopia.server.arun_one_episode`
      directly so Sotopia's native logic can schedule agents / turns.
    - The trained agent uses the current rollout worker's `infer_engine`
      through `InferEngineContext` (colocate), which provides `token_ids`.
    - After an episode finishes, each step `(S_t=messages, A_t=raw)` is
      extracted from trajectory events and converted into `List[RolloutOutput]`.
    """

    def __init__(self, infer_engine=None, max_turns: Optional[int] = None, **kwargs: Any) -> None:
        setup_quiet_logging()
        super().__init__(infer_engine=infer_engine, max_turns=max_turns, **kwargs)

    async def run(self, infer_request: RolloutInferRequest, request_config: RequestConfig, **kwargs: Any):
        # Delay imports to avoid pulling in Sotopia dependencies / side effects
        # when only the plugin is imported, and to stay compatible with multiple
        # Swift versions.
        from sotopia.server import arun_one_episode
        from sotopia_fast.env_util import setup_env, resolve_agent_class
        from sotopia.envs.evaluators import SotopiaDimensions

        setup_env()

        dd = infer_request.data_dict or {}
        env_config: Dict[str, Any] = dd.get("env_config", {}) or {}
        ctx_config: Dict[str, Any] = dd.get("ctx_config", {}) or {}
        _ = ctx_config  # reserved for future context strategy; keep GYM-style request shape.

        # Align with the GYMScheduler-style request schema:
        # the scenario identity must come from `data_dict.env_config`.
        env_id = str(env_config.get("env_id") or "").strip()
        agent_ids = env_config.get("agent_ids") or []
        test_index = int(env_config.get("test_index", 0))
        request_id = str(getattr(infer_request, "uuid", "") or dd.get("request_id") or "").strip()
        if not request_id:
            request_id = f"chatcmpl-{uuid.uuid4().hex}"

        if not env_id or not isinstance(agent_ids, list) or len(agent_ids) != 2:
            import logging
            logging.getLogger(__name__).warning(
                "Dropping rollout request because `env_id` / `agent_ids` is invalid. "
                "Expected `env_config` with `env_id` and `agent_ids` (len=2). request_id=%s",
                request_id,
            )
            return []

        # Runtime knobs come from environment variables to avoid duplicated config sources.
        tag_prefix = str(os.environ.get("SOTOPIA_TAG_PREFIX", "grpo")).strip()
        tag = tag_prefix or "swift_rollout"

        env_model = str(os.environ.get("SOTOPIA_ENV_MODEL", "")).strip()
        test_model = str(os.environ.get("SOTOPIA_TEST_MODEL", "")).strip()
        partner_model = str(os.environ.get("SOTOPIA_PARTNER_MODEL", "")).strip()
        test_agent_type = str(os.environ.get("SOTOPIA_TEST_AGENT_TYPE", "rollout_sipo_v2")).strip()
        partner_agent_type = str(os.environ.get("SOTOPIA_PARTNER_AGENT_TYPE", "llm")).strip()
        # In mix mode, two partner models can be configured separately; otherwise
        # the defaults from the requirements are used.
        partner_sipo_model = str(
            os.environ.get("SOTOPIA_PARTNER_SIPO_MODEL", "remote:y01_grpo_700")
        ).strip()
        partner_llm_model = str(
            os.environ.get("SOTOPIA_PARTNER_LLM_MODEL", "openai:gpt-4o-mini")
        ).strip()

        partner_mix_choice = None
        partner_mix_key = None
        if partner_agent_type.strip().lower() == "mix":
            # Use a stable existing ID for deterministic 50/50 routing so the
            # same group always selects the same partner type.
            # Key priority: `group_id` > `trajectory_id` > `request_id`.
            partner_mix_key = str(dd.get("group_id") or dd.get("trajectory_id") or request_id).strip()
            key_lower = partner_mix_key.lower()
            hex_chars = "0123456789abcdef"
            hex_tail = next((ch for ch in reversed(key_lower) if ch in hex_chars), "0")
            bucket = int(hex_tail, 16) % 2
            use_sipo_partner = bucket == 0
            partner_mix_choice = "rollout_sipo_v2" if use_sipo_partner else "llm"
            partner_agent_type = partner_mix_choice
            partner_model = partner_sipo_model if use_sipo_partner else partner_llm_model

        if not env_model or not test_model or not partner_model:
            raise ValueError(
                "missing env_model/test_model/partner_model. "
                "Set env vars: SOTOPIA_ENV_MODEL / SOTOPIA_TEST_MODEL / SOTOPIA_PARTNER_MODEL."
            )

        from sotopia.database import AgentProfile, EnvironmentProfile
        from sotopia.envs.evaluators import (
            EpisodeLLMEvaluator,
            EvaluationForTwoAgents,
            RuleBasedTerminatedEvaluator,
            SotopiaDimensions,
        )
        from sotopia.envs.parallel import ParallelSotopiaEnv

        env_profile = EnvironmentProfile.get(env_id)
        max_turns_raw = os.environ.get("MAX_TURNS", "20")
        try:
            max_turn_number = int(max_turns_raw)
        except Exception:
            max_turn_number = 20

        env = ParallelSotopiaEnv(
            env_profile=env_profile,
            model_name=env_model,
            action_order="round-robin",
            evaluators=[RuleBasedTerminatedEvaluator(max_turn_number=max_turn_number, max_stale_turn=2)],
            terminal_evaluators=[EpisodeLLMEvaluator[SotopiaDimensions](env_model, EvaluationForTwoAgents[SotopiaDimensions])],
        )

        agent_profiles = [AgentProfile.get(str(aid)) for aid in agent_ids]
        t_name = test_model
        p_name = partner_model
        if t_name == p_name:
            t_name = f"{t_name}#test"
            p_name = f"{p_name}#partner"

        if str(test_index) == "0":
            model_order = [t_name, p_name]
            agent_type_order = [test_agent_type, partner_agent_type]
        else:
            model_order = [p_name, t_name]
            agent_type_order = [partner_agent_type, test_agent_type]

        agents = []
        for ap, mo, at in zip(agent_profiles, model_order, agent_type_order):
            cls = resolve_agent_class(at)
            agent_kwargs: dict[str, Any] = {"agent_profile": ap, "model_name": mo}

            agents.append(cls(**agent_kwargs))

        # Use PK as the canonical episode identifier for reward lookup and debugging.
        # We proactively set it so we can EpisodeLog.get(pk) later.
        episode_pk = str(uuid.uuid4().hex)
        clear_episode_events(episode_pk)

        # Try to inject `episode_id` into the trained agent if the object
        # supports dynamic attributes.
        trainee = agents[0] if str(test_index) == "0" else agents[1]
        try:
            setattr(trainee, "episode_id", episode_pk)
        except Exception:
            pass

        infer_kw = dict(kwargs or {})
        push_to_db = os.environ.get("SOTOPIA_PUSH_TO_DB", "1").strip() not in {"0", "false", "False"}
        # `episode_pk` is only used for logging / in-memory aggregation / DB
        # reward lookup and is not passed into `infer_async` kwargs.
        with InferEngineContext(
            self.infer_engine,
            request_config,
            infer_kwargs=infer_kw,
            meta={
                "trace_id": episode_pk,
                "episode_pk": episode_pk,
                "env_id": env_id,
                "agent_ids": [str(agent_ids[0]), str(agent_ids[1])],
                "test_index": int(test_index),
                "tag": tag,
                "partner_agent_type": partner_agent_type,
                "partner_model": partner_model,
                "partner_mix_choice": partner_mix_choice,
                "partner_mix_key": partner_mix_key,
            },
        ):
            await arun_one_episode(
                env=env,
                agent_list=agents,
                omniscient=False,
                tag=tag,
                push_to_db=push_to_db,
                episode_pk=episode_pk,
            )

        terminal_reward: float | None = None
        try:
            from sotopia.database import EpisodeLog

            ep = EpisodeLog.get(episode_pk)
            if ep is not None and isinstance(ep.rewards, list) and len(ep.rewards) >= 2:
                trainee_idx = 0 if str(test_index) == "0" else 1
                terminal_reward = _trainee_r0_plus_goal(ep.rewards, trainee_idx)
        except Exception:
            terminal_reward = None

        if terminal_reward is None or terminal_reward == 0.0:
            import logging

            logging.getLogger(__name__).warning(
                "Drop trajectory because terminal reward is missing (request_id=%s, pk=%s, tag=%s, env_id=%s)",
                request_id,
                episode_pk,
                tag,
                env_id,
            )
            return []

        events = pop_episode_events(episode_pk) or pop_all_events()
        step_events = [e for e in events if e.get("kind") == "rollout_step"]

        # Self-play: optionally use partner steps as training data; not supported for now.
        train_both_sides = os.environ.get("SOTOPIA_TRAIN_BOTH_SIDES", "0").strip() in {"1", "true", "True"} 
        if not train_both_sides:
            trainee_name = str(getattr(trainee, "agent_name", "") or "")
            if trainee_name:
                step_events = [e for e in step_events if str(e.get("actor_name") or "") == trainee_name]

        if not step_events:
            import logging

            logging.getLogger(__name__).warning(
                "Empty trajectory (no rollout_step). Drop. (request_id=%s, pk=%s, env_id=%s, test_index=%s, tag=%s)",
                request_id,
                episode_pk,
                env_id,
                test_index,
                tag,
            )
            return []

        outputs: list[RolloutOutput] = []
        from swift.infer_engine.protocol import (
            ChatCompletionResponse,
            ChatCompletionResponseChoice,
            ChatMessage,
            UsageInfo,
        )

        for i, e in enumerate(step_events, start=1):
            msgs = e.get("messages") or []
            raw = str(e.get("raw") or "")
            token_ids = list(e.get("token_ids") or [])
            loss_mask = [1] * len(token_ids)
            step_request_id = request_id
            if _use_agent_trajectory_mode():
                step_request_id = f"{request_id}-step-{i}"

            out_messages: Messages = []
            for m in msgs:
                if isinstance(m, dict) and m.get("role") in {"system", "user"}:
                    out_messages.append({"role": m["role"], "content": str(m.get("content") or "")})
            out_messages.append({"role": "assistant", "content": raw})

            # Manually construct a trainer-like `RolloutInferRequest` payload here.
            # Why:
            # 1) the rollout server runs an env-driven scheduler, not a pure single-turn infer flow;
            # 2) scheduler parameters should go through `data_dict.env_config` / `ctx_config` (GYM-style);
            # 3) we want to validate the same protocol boundary that the trainer uses for `/infer/`.
            #
            # Trainer-side key validation path (`swift/rlhf_trainers/rollout_mixin.py`):
            # - It maps local inputs by `input_data['request_id']`.
            # - It then requires each `RolloutOutput.response.id` to be in that map.
            # - If they do not match, it raises: "Request ID ... not found in inputs".
            # Therefore this test keeps the request shape aligned with trainer expectations.
            resp = ChatCompletionResponse(
                id=request_id,
                model=str(e.get("model_name") or "manual"),
                choices=[
                    ChatCompletionResponseChoice(
                        index=0,
                        message=ChatMessage(role="assistant", content=raw),
                        finish_reason="stop",
                        token_ids=token_ids,
                    )
                ],
                usage=UsageInfo(prompt_tokens=0, completion_tokens=len(token_ids), total_tokens=len(token_ids)),
            )

            outputs.append(
                RolloutOutput(
                    response=resp,
                    messages=out_messages,
                    response_token_ids=token_ids,
                    response_loss_mask=loss_mask,
                    rollout_infos={
                        "request_id": request_id,
                        "step_request_id": step_request_id,
                        "trajectory_id": episode_pk,
                        "episode_pk": episode_pk,
                        "tag": tag,
                        "step_index": i,
                        "total_reward": float(terminal_reward),
                    },
                )
            )

        return outputs


class SotopiaNativeDummyTrajectoryScheduler(RolloutScheduler):
    """Minimal trajectory debug scheduler: no LLM call, only constructs `RolloutOutput` with trajectory fields."""

    def __init__(self, infer_engine=None, max_turns: Optional[int] = None, **kwargs: Any) -> None:
        setup_quiet_logging()
        super().__init__(infer_engine=infer_engine, max_turns=max_turns, **kwargs)

    async def run(self, infer_request: RolloutInferRequest, request_config: RequestConfig, **kwargs: Any):
        _ = request_config
        _ = kwargs
        from swift.infer_engine.protocol import (
            ChatCompletionResponse,
            ChatCompletionResponseChoice,
            ChatMessage,
            UsageInfo,
        )

        dd = infer_request.data_dict or {}
        base_request_id = str(getattr(infer_request, "uuid", "") or dd.get("request_id") or "").strip()
        if not base_request_id:
            base_request_id = f"chatcmpl-{uuid.uuid4().hex}"
        trajectory_id = str(dd.get("trajectory_id") or uuid.uuid4().hex)

        # Generate two to six steps by default to verify shared `trajectory_id`
        # and distinct `step_request_id` values.
        import random
        num_steps = random.randint(3, 6)
        use_traj_mode = _use_agent_trajectory_mode()

        base_messages = list(infer_request.messages or [])
        outputs: list[RolloutOutput] = []
        total_reward = random.random()
        for i in range(1, num_steps + 1):
            step_request_id = f"{base_request_id}-step-{i}" if use_traj_mode else base_request_id
            text = f"dummy_step_{i}"
            out_messages: Messages = list(base_messages) + [{"role": "assistant", "content": text}]
            token_ids = [i, i + 1]
            loss_mask = [1, 1]

            resp = ChatCompletionResponse(
                id=base_request_id,
                model="dummy",
                choices=[
                    ChatCompletionResponseChoice(
                        index=0,
                        message=ChatMessage(role="assistant", content=text),
                        finish_reason="stop",
                        token_ids=token_ids,
                    )
                ],
                usage=UsageInfo(prompt_tokens=0, completion_tokens=len(token_ids), total_tokens=len(token_ids)),
            )

            outputs.append(
                RolloutOutput(
                    response=resp,
                    messages=out_messages,
                    response_token_ids=token_ids,
                    response_loss_mask=loss_mask,
                    rollout_infos={
                        "request_id": base_request_id,
                        "step_request_id": step_request_id,
                        "trajectory_id": trajectory_id,
                        "step_index": i,
                        "total_reward": total_reward,
                    },
                ))

        return outputs
