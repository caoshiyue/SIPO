from __future__ import annotations

from contextvars import ContextVar
from typing import Any


current_infer_engine: ContextVar[Any | None] = ContextVar("current_infer_engine", default=None)
current_request_config: ContextVar[Any | None] = ContextVar("current_request_config", default=None)
current_infer_kwargs: ContextVar[dict[str, Any]] = ContextVar("current_infer_kwargs", default={})
current_rollout_meta: ContextVar[dict[str, Any]] = ContextVar("current_rollout_meta", default={})


class InferEngineContext:
    """Provide `infer_engine` to Sotopia agents in the same process.

    This avoids HTTP and allows access to `token_ids` and similar internals.
    """

    def __init__(
        self,
        infer_engine: Any,
        request_config: Any,
        *,
        infer_kwargs: dict[str, Any] | None = None,
        meta: dict[str, Any] | None = None,
    ):
        self._engine = infer_engine
        self._rc = request_config
        self._kw = dict(infer_kwargs or {})
        # `meta` is only used for logging / aggregation and is not forwarded to
        # `infer_async` as kwargs.
        self._meta = dict(meta or {})
        self._tok_engine = None
        self._tok_rc = None
        self._tok_kw = None
        self._tok_meta = None

    def __enter__(self):
        self._tok_engine = current_infer_engine.set(self._engine)
        self._tok_rc = current_request_config.set(self._rc)
        self._tok_kw = current_infer_kwargs.set(self._kw)
        self._tok_meta = current_rollout_meta.set(self._meta)
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._tok_engine is not None:
            current_infer_engine.reset(self._tok_engine)
        if self._tok_rc is not None:
            current_request_config.reset(self._tok_rc)
        if self._tok_kw is not None:
            current_infer_kwargs.reset(self._tok_kw)
        if self._tok_meta is not None:
            current_rollout_meta.reset(self._tok_meta)
        return False

