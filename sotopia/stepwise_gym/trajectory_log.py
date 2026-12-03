from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from typing import Any


_LOCK = asyncio.Lock()
_PATH_LOCK = threading.Lock()
_MEM_EVENTS: dict[str, list[dict[str, Any]]] = {}
# Determine the path on the first trace write in-process, then keep writing to the same file
# (for example `traj_20260411_215647.jsonl`).
_SESSION_TRAJ_PATH: str | None = None


def _default_log_path() -> str:
    global _SESSION_TRAJ_PATH
    if _SESSION_TRAJ_PATH is not None:
        return _SESSION_TRAJ_PATH
    with _PATH_LOCK:
        if _SESSION_TRAJ_PATH is not None:
            return _SESSION_TRAJ_PATH
        base = (os.environ.get("ROLLOUT_TRACE_LOG_DIR") or "output/rollout_traces").strip()
        os.makedirs(base, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        _SESSION_TRAJ_PATH = os.path.join(base, f"traj_{ts}.jsonl")
        return _SESSION_TRAJ_PATH


async def append_traj_event(event: dict[str, Any], *, path: str | None = None) -> None:
    """
    Append a trajectory event to a JSONL file.

    Configuration:
    - `ROLLOUT_TRACE_LOG_DIR`: default directory; when `ROLLOUT_TRACE_LOG_PATH`
      is not set, the first write creates `traj_YYYYMMDD_HHMMSS.jsonl` in this
      directory and reuses it for the whole session
    - `ROLLOUT_TRACE_LOG_PATH`: force writing to a single path (higher priority)
    """
    p = path or os.environ.get("ROLLOUT_TRACE_LOG_PATH") or _default_log_path()
    payload = dict(event)
    payload.setdefault("ts", time.time())

    # In-memory side channel for schedulers in the same process.
    # Use a generic `trace_id` key for grouping. Backward compatibility:
    # accept `episode_id` as an alias.
    trace_id = payload.get("trace_id")

    key = trace_id if isinstance(trace_id, str) and trace_id else "__all__"
    _MEM_EVENTS.setdefault(key, []).append(payload)

    line = json.dumps(payload, ensure_ascii=False)
    async with _LOCK:
        with open(p, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def pop_episode_events(trace_id: str) -> list[dict[str, Any]]:
    """Pop and clear the in-memory event list for one `trace_id` (same-process use)."""
    if not trace_id:
        return []
    return _MEM_EVENTS.pop(trace_id, [])


def pop_all_events() -> list[dict[str, Any]]:
    """Pop and clear the in-memory events without a `trace_id`."""
    return _MEM_EVENTS.pop("__all__", [])


def clear_episode_events(trace_id: str) -> None:
    if trace_id:
        _MEM_EVENTS.pop(trace_id, None)

