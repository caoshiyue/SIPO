from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

from .graph_utils import GraphRuntime
from .utils import extract_json
from .response import openai_response, retry
from sotopia.agents.base_agent import BaseAgent
from sotopia.messages import AgentAction, Observation

from .prompts import (
    ACTION_JSON_PROMPT_TEMPLATE,
    PROMPT_DELIM_SYSTEM_END,
    PROMPT_DELIM_USER_2,
    GOT_REASONING_PROMPT_TEMPLATE_2,
)

logger = logging.getLogger(__name__)


def prompt_to_messages(full_prompt: str) -> list[dict[str, str]]:
    """
    Split the delimiter-based full prompt from `prompts.py` into the `messages` list required by the API.
    Conventions follow `prompts.PROMPT_DELIM_*`:
    - If `PROMPT_DELIM_SYSTEM_END` is present, everything before it becomes the system message and the rest becomes the user part.
    - If `PROMPT_DELIM_USER_2` is present in the user part, split it into two user messages.
    Returns `[{"role": "system"|"user", "content": str}, ...]`, which can be passed directly to `openai_response(..., messages=...)`.
    """
    system_content: str | None = None
    user_part = full_prompt
    if PROMPT_DELIM_SYSTEM_END in full_prompt:
        before, user_part = full_prompt.split(PROMPT_DELIM_SYSTEM_END, 1)
        system_content = before.strip()
        user_part = user_part.strip()
    if PROMPT_DELIM_USER_2 in user_part:
        user1, user2 = user_part.split(PROMPT_DELIM_USER_2, 1)
        user1, user2 = user1.strip(), user2.strip()
        user_contents = [user1, user2]
    else:
        user_contents = [user_part] if user_part else []
    messages: list[dict[str, str]] = []
    if system_content:
        messages.append({"role": "system", "content": system_content})
    for c in user_contents:
        if c:
            messages.append({"role": "user", "content": c})
    return messages if messages else [{"role": "user", "content": full_prompt}]


def _log_llm_io(*, prompt: str, response: str, model: str, agent_name: str | None) -> None:
    """Lightweight LLM I/O logging: optionally write to JSONL."""
    log_path = os.environ.get("SOTOPIA_LLM_IO_LOG","llm_log.jsonl")
    if not log_path:
        return
    record = {
        "model": model,
        "agent_name": agent_name or "",
        "prompt": prompt,
        "response": response,
    }
    try:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:  # noqa: BLE001
        logger.debug("failed to write llm io log", exc_info=True)


class LLMOnlyAgent(BaseAgent[Observation, AgentAction]):
    """
    LLM-only Sotopia agent (exposes only structured `AgentAction`):
    - Use local/remote OpenAI-compatible ChatCompletions to generate raw text
    - Extract action JSON via `extract_json`
    - Return `AgentAction(action_type, argument)`
    """

    def __init__(
        self,
        agent_name: str | None = None,
        uuid_str: str | None = None,
        agent_profile: Any | None = None,
        model_name: str = "local:Meta-Llama-3.1-8B-Instruct",
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> None:
        super().__init__(agent_name=agent_name, uuid_str=uuid_str, agent_profile=agent_profile)
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens

    def act(self, obs: Observation) -> AgentAction:
        raise Exception("Sync act is not used; call aact().")

    @staticmethod
    def _only_none_available(obs: Observation) -> bool:
        return len(obs.available_actions) == 1 and obs.available_actions[0] == "none"

    def _build_prompt(self, obs: Observation, *, history: str) -> str:
        action_list = "\n".join(obs.available_actions)
        action_list_inline = ", ".join(f'"{a}"' for a in obs.available_actions)
        return ACTION_JSON_PROMPT_TEMPLATE.format(
            agent=self.agent_name,
            history=history,
            goal=self.goal,
            turn_number=obs.turn_number,
            action_list=action_list,
            action_list_inline=action_list_inline,
        )

    def _validate_action(self, obs: Observation, *, action_type: Any, argument: Any, raw: str) -> AgentAction:
        """Validate the parsed result; raise `ValueError` on invalid output to trigger outer retries."""
        if not isinstance(action_type, str) or not isinstance(argument, str):
            raise ValueError(
                f"missing/invalid keys; parsed={action_type!r},{argument!r} raw={raw[:400]!r}"
            )
        if action_type not in obs.available_actions:
            raise ValueError(
                f"illegal action_type {action_type!r} not in {obs.available_actions!r}"
            )
        return AgentAction(action_type=action_type, argument=argument)

    async def _aact_impl(self, obs: Observation) -> AgentAction:
        history = "\n".join(y.to_natural_language() for _, y in self.inbox)
        prompt = self._build_prompt(obs, history=history)
        messages = prompt_to_messages(prompt)
        raw = await openai_response(
            model=self.model_name,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        try:
            _log_llm_io(
                prompt=prompt,
                response=raw,
                model=self.model_name,
                agent_name=self.agent_name,
            )
        except Exception:  # noqa: BLE001
            logger.debug("failed to log llm io", exc_info=True)
        data = extract_json(raw, first=False)
        if not isinstance(data, dict):
            raise ValueError(f"parsed json is not dict: {type(data)!r}")
        return self._validate_action(
            obs,
            action_type=data.get("action_type"),
            argument=data.get("argument"),
            raw=raw,
        )

    async def aact(self, obs: Observation) -> AgentAction:
        self.recv_message("Environment", obs)
        if self._only_none_available(obs):
            return AgentAction(action_type="none", argument="")
        try:
            return await self._aact_impl(obs)
        except Exception:
            return AgentAction(action_type="none", argument="")


def _extract_thinking_and_argument(raw: str) -> dict[str, Any]:
    """
    Strictly parse the new output structure:
    <thinking>...</thinking>
    <Argument>...</Argument>

    Constraints:
    - `thinking` and `argument` must both be extracted
    - `thinking` must contain 5 sub-structures:
      Observation, Inference_1, Partner_state, Inference_2, Strategy
    - Raise `ValueError` if any part is missing or empty
    """
    if not raw or not raw.strip():
        raise ValueError("empty model output")

    m_thinking = re.search(r"<thinking>([\s\S]*?)</thinking>", raw, re.IGNORECASE)
    if not m_thinking:
        raise ValueError("missing <thinking>...</thinking> block")
    thinking_body = m_thinking.group(1).strip()
    if not thinking_body:
        raise ValueError("empty thinking block")

    m_arg = re.search(r"<Argument>([\s\S]*?)</Argument>", raw, re.IGNORECASE)
    if not m_arg:
        raise ValueError("missing <Argument>...</Argument> block")
    argument = m_arg.group(1).strip()
    if not argument:
        raise ValueError("empty Argument block")

    # Match case-insensitively, but normalize the final output keys.
    label_patterns: list[tuple[str, str]] = [
        ("Observation", r"observation"),
        ("Inference_1", r"inference_1"),
        ("Partner_state", r"(?:partner_state|opponent_goal)"),
        ("Inference_2", r"inference_2"),
        ("Strategy", r"strategy"),
    ]
    matches: list[tuple[str, int, int]] = []
    for std_label, label_pattern in label_patterns:
        m = re.search(rf"(?im)^\s*{label_pattern}\s*[:：]\s*", thinking_body)
        if not m:
            raise ValueError(f"missing thinking node: {std_label}")
        matches.append((std_label, m.start(), m.end()))

    matches.sort(key=lambda x: x[1])
    thinking_nodes: dict[str, str] = {}
    for i, (label, _start, end_of_header) in enumerate(matches):
        next_start = matches[i + 1][1] if i + 1 < len(matches) else len(thinking_body)
        value = thinking_body[end_of_header:next_start].strip()
        if not value:
            raise ValueError(f"empty thinking node: {label}")
        thinking_nodes[label] = value

    return {
        "thinking": thinking_nodes,
        "argument": argument,
    }


class SIPO_Agent_v2(LLMOnlyAgent):
    """
    Single-stage SIPO: the COT (`<thinking>` with five nodes) and the utterance
    are produced in the same LLM output (`GOT_REASONING_PROMPT_TEMPLATE_2`).
    The text after `Argument:` is treated as the utterance, and the agent always
    returns `action_type="speak"` to match the environment interface.
    """

    def _build_prompt(self, obs: Observation, *, history: str) -> str:
        return GOT_REASONING_PROMPT_TEMPLATE_2.format(
            agent=self.agent_name,
            history=history,
            turn_number=obs.turn_number,
        )

    def __init__(
        self,
        agent_name: str | None = None,
        uuid_str: str | None = None,
        agent_profile: Any | None = None,
        model_name: str = "local:Meta-Llama-3.1-8B-Instruct",
        temperature: float = 0.7,
        max_tokens: int = 512,
    ) -> None:
        super().__init__(
            agent_name=agent_name,
            uuid_str=uuid_str,
            agent_profile=agent_profile,
            model_name=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    async def _aact_impl(self, obs: Observation) -> AgentAction:
        history = "\n".join(y.to_natural_language() for _, y in self.inbox)
        prompt = self._build_prompt(obs, history=history)
        messages = prompt_to_messages(prompt)
        raw = await openai_response(
            model=self.model_name,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        try:
            _log_llm_io(
                prompt=prompt,
                response=raw,
                model=self.model_name,
                agent_name=self.agent_name,
            )
        except Exception:  # noqa: BLE001
            logger.debug("failed to log sipo v2 io", exc_info=True)

        parsed = _extract_thinking_and_argument(raw)
        argument = str(parsed["argument"])

        action_type = "speak"
        if action_type not in obs.available_actions:
            raise ValueError(
                f"SIPO_Agent_v2: 'speak' not in available_actions={obs.available_actions!r}"
            )
        return self._validate_action(
            obs,
            action_type=action_type,
            argument=argument,
            raw=raw,
        )

    async def aact(self, obs: Observation) -> AgentAction:
        self.recv_message("Environment", obs)
        if self._only_none_available(obs):
            return AgentAction(action_type="none", argument="")
        try:
            return await self._aact_impl(obs)
        except Exception:
            return AgentAction(action_type="none", argument="")


class RolloutSIPO_Agent_v2(SIPO_Agent_v2):
    """
    Same prompt / parsing logic as `SIPO_Agent_v2`, but replaces model calls
    with ms-swift rollout `/infer/` and records each step's `(S_t=messages,
    A_t=raw)` for offline reward shaping / aligned training samples.
    """

    async def _aact_impl(self, obs: Observation) -> AgentAction:
        from stepwise_gym.infer_engine_context import (
            current_infer_engine,
            current_infer_kwargs,
            current_rollout_meta,
            current_request_config,
        )
        from stepwise_gym.swift_rollout_client import swift_rollout_infer_async
        from stepwise_gym.trajectory_log import append_traj_event

        history = "\n".join(y.to_natural_language() for _, y in self.inbox)
        prompt = self._build_prompt(obs, history=history)
        messages = prompt_to_messages(prompt)

        # Prefer in-process infer_engine (token_ids available); fallback to HTTP /infer/.
        token_ids: list[int] = []
        raw_item: dict[str, Any] = {}
        request_id: str = ""
        raw: str = ""
        actor_id = ""

        engine = current_infer_engine.get()
        rc = current_request_config.get()
        kw = dict(current_infer_kwargs.get() or {})
        meta = dict(current_rollout_meta.get() or {})
        trace_id = str(meta.get("trace_id") or meta.get("episode_pk") or "")
        env_id = str(meta.get("env_id") or "")
        agent_ids = meta.get("agent_ids")
        test_index = meta.get("test_index")
        if engine is not None and rc is not None:
            try:
                from swift.infer_engine.protocol import RolloutInferRequest
            except ImportError:
                from swift.llm.template.template_inputs import RolloutInferRequest  # type: ignore

            request_id = kw.get("request_id") or ""
            data_dict = {
                "request_id": request_id,
                "actor_name": self.agent_name,
                "turn_number": int(getattr(obs, "turn_number", -1)),
            }
            req = RolloutInferRequest(messages=messages, data_dict=data_dict)
            resp = await engine.infer_async(req, rc, **kw)
            choice0 = resp.choices[0]
            raw = str(choice0.message.content or "")
            token_ids = list(choice0.token_ids or [])
        else:
            raw, request_id, raw_item = await swift_rollout_infer_async(
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                data_dict={
                    "actor_name": self.agent_name,
                    "turn_number": int(getattr(obs, "turn_number", -1)),
                },
            )

        parsed = _extract_thinking_and_argument(raw)
        argument = str(parsed["argument"])

        try:
            await append_traj_event(
                {
                    "kind": "rollout_step",
                    "trace_id": trace_id,
                    "env_id": env_id,
                    "agent_ids": agent_ids,
                    "test_index": test_index,
                    "actor_name": self.agent_name,
                    "model_name": self.model_name,
                    "turn_number": int(getattr(obs, "turn_number", -1)),
                    "request_id": request_id,
                    "messages": messages,  # `S_t` (matches what is sent to `/infer/`)
                    "raw": raw,  # `A_t` (raw text, including `thinking` + `Argument`)
                    "token_ids": token_ids,
                    "thinking_nodes": parsed.get("thinking"),
                    "argument": argument,
                    "rollout_item0": raw_item,  # Helps with debugging / protocol validation
                }
            )
        except Exception:  # noqa: BLE001
            logger.debug("failed to append rollout traj event", exc_info=True)

        action_type = "speak"
        if action_type not in obs.available_actions:
            raise ValueError(
                f"RolloutSIPO_Agent_v2: 'speak' not in available_actions={obs.available_actions!r}"
            )
        return self._validate_action(
            obs,
            action_type=action_type,
            argument=argument,
            raw=raw,
        )
