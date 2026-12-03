from __future__ import annotations

import os
import uuid
from typing import Any

import httpx


class SwiftRolloutHTTPError(RuntimeError):
    pass


def _text_from_rollout_infer_item(item: dict[str, Any]) -> str:
    """Extract the text from one item returned by the Swift rollout `POST /infer/` API."""
    if "response" in item:
        r = item["response"]
        choices = r.get("choices") or []
    else:
        choices = item.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return ""
    msg = choices[0].get("message") or {}
    if not isinstance(msg, dict):
        return ""
    return (msg.get("content") or "") or ""


async def swift_rollout_infer_async(
    *,
    messages: list[dict[str, Any]],
    temperature: float,
    max_tokens: int,
    request_id: str | None = None,
    base_url: str | None = None,
    timeout_s: float | None = None,
    data_dict: dict[str, Any] | None = None,
) -> tuple[str, str, dict[str, Any]]:
    """
    Fetch model output from the ms-swift rollout service via `POST /infer/`.

    Configuration:
    - `SWIFT_ROLLOUT_BASE_URL`: rollout service base URL
      (for example `http://127.0.0.1:8000`)
    - `SWIFT_ROLLOUT_TIMEOUT`: HTTP timeout in seconds

    Returns `(text, request_id, raw_item_dict)`:
    - `text`: `choices[0].message.content`
    - `request_id`: request ID for this call (generated automatically if omitted)
    - `raw_item_dict`: first item in the returned list, useful for debugging
    """
    base = (base_url or os.environ.get("SWIFT_ROLLOUT_BASE_URL") or "").strip().rstrip("/")
    if not base:
        raise SwiftRolloutHTTPError("missing SWIFT_ROLLOUT_BASE_URL")
    url = f"{base}/infer/"

    rid = (request_id or "").strip() or str(uuid.uuid4())
    body: dict[str, Any] = {
        "infer_requests": [
            {
                "messages": messages,
                "data_dict": {"request_id": rid, **(data_dict or {})},
            }
        ],
        "request_config": {
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "stream": False,
        },
    }

    timeout = float(timeout_s or os.environ.get("SWIFT_ROLLOUT_TIMEOUT", "1200"))
    async with httpx.AsyncClient(timeout=timeout) as client:
        r = await client.post(url, json=body)
    if r.status_code != 200:
        raise SwiftRolloutHTTPError(f"http:{r.status_code}:{r.text[:500]}")
    data = r.json()
    if not isinstance(data, list) or not data:
        raise SwiftRolloutHTTPError(f"bad_response:{type(data)!r}")
    if not isinstance(data[0], dict):
        raise SwiftRolloutHTTPError(f"bad_item:{type(data[0])!r}")
    item0 = data[0]
    return _text_from_rollout_infer_item(item0), rid, item0

