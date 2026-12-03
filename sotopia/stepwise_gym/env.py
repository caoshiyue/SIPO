from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Tuple

from swift.infer_engine.protocol import RolloutInferRequest
from swift.template import Messages


class ContextManager(ABC):
    """Optional context manager: compress `history` into state `S_t`."""

    def __init__(self, ctx_config: dict[str, Any]):
        self.ctx_config = ctx_config

    @abstractmethod
    def manage_context(self, history: Messages, trajectory_id: str) -> Messages:
        raise NotImplementedError


class DummyContextManager(ContextManager):
    def manage_context(self, history: Messages, trajectory_id: str) -> Messages:
        return history


class Env(ABC):
    """Standardized Gym-style env in this project: `step()` only receives action text `A_t`."""

    def __init__(self, env_config: dict[str, Any]):
        self.env_config = env_config

    @abstractmethod
    async def reset(self, config: RolloutInferRequest) -> Tuple[str, Dict[str, Any], str]:
        """Return `(observation/state_text, info, system_message)`."""
        raise NotImplementedError

    @abstractmethod
    async def step(self, action_text: str) -> Tuple[str, float, bool, Dict[str, Any]]:
        """Execute one step: input `A_t`, return `(S_{t+1}, r_t, done, info)`."""
        raise NotImplementedError

    @abstractmethod
    async def close(self) -> None:
        raise NotImplementedError


# Registries (project-local)
context_managers: dict[str, type[ContextManager]] = {"dummy": DummyContextManager}
envs: dict[str, type[Env]] = {}

