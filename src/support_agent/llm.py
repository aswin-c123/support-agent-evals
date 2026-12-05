"""Model calls through LiteLLM, with an on-disk response cache.

The cache key includes the model, messages, tools, temperature and a `cache_tag`
(we pass the trial number), so repeated runs of the same trial are free while
different trials still sample independently.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

CACHE_DIR = Path(os.environ.get("LLM_CACHE_DIR", ".cache/llm"))


@dataclass
class LLMResponse:
    content: str | None
    tool_calls: list[dict] = field(default_factory=list)  # [{id, name, arguments(dict)}]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost: float = 0.0
    latency_s: float = 0.0
    cached: bool = False

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def _key(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def complete(
    model: str,
    messages: list[dict],
    tools: list[dict] | None = None,
    temperature: float = 0.0,
    cache_tag: str = "",
    use_cache: bool = True,
    max_retries: int = 5,
) -> LLMResponse:
    payload = {"model": model, "messages": messages, "tools": tools, "temperature": temperature, "tag": cache_tag}
    path = CACHE_DIR / f"{_key(payload)}.json"
    if use_cache and path.exists():
        data = json.loads(path.read_text())
        data["cached"] = True
        return LLMResponse(**data)

    import litellm  # imported lazily so offline tests don't need it configured

    # Some models (e.g. Gemini 3.5) reject `temperature`; drop unsupported params instead of failing.
    litellm.drop_params = True
    litellm.suppress_debug_info = True

    kwargs = {"model": model, "messages": messages, "temperature": temperature}
    if tools:
        kwargs["tools"] = tools
    start = time.time()
    for attempt in range(max_retries):
        try:
            resp = litellm.completion(**kwargs)
            break
        except (litellm.RateLimitError, litellm.ServiceUnavailableError, litellm.APIConnectionError,
                litellm.InternalServerError):
            if attempt == max_retries - 1:
                raise
            time.sleep(min(60, 2 ** attempt * 5))  # free tiers rate-limit hard; back off
    latency = time.time() - start

    msg = resp.choices[0].message
    tool_calls = []
    for tc in msg.tool_calls or []:
        try:
            args = json.loads(tc.function.arguments or "{}")
        except json.JSONDecodeError:
            args = {"__raw__": tc.function.arguments}
        tool_calls.append({"id": tc.id, "name": tc.function.name, "arguments": args})
    try:
        cost = float(litellm.completion_cost(completion_response=resp) or 0.0)
    except Exception:  # noqa: BLE001 - unknown pricing for some models
        cost = 0.0
    usage = getattr(resp, "usage", None)
    out = LLMResponse(
        content=msg.content,
        tool_calls=tool_calls,
        prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
        completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
        cost=cost,
        latency_s=round(latency, 3),
    )
    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out.to_dict()))
    return out
