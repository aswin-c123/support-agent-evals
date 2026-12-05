"""Serving the router (Project 03, M5).

- route_request(text, preset): pick a model for a new support conversation (used by /v1/chat with model="auto")
- openai_compatible(body): /v1/chat/completions with model="auto" or "auto:cheap|balanced|quality"
Every decision is appended to routing/decisions.jsonl (features, choice, scores, router version).
Cold start (no trained router yet): the prompt file's model is used and the decision says so.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROUTER_PATH = Path(os.environ.get("ROUTER_PATH", ROOT / "routing" / "artifacts" / "router.json"))
DECISIONS = Path(os.environ.get("ROUTER_DECISIONS", ROOT / "routing" / "decisions.jsonl"))
PRESETS = ("cheap", "balanced", "quality")

_lock = threading.Lock()
_cache: dict = {"mtime": None, "router": None, "presets": None, "meta": None}


def _load():
    with _lock:
        try:
            mtime = ROUTER_PATH.stat().st_mtime
        except FileNotFoundError:
            return None, None, None
        if mtime != _cache["mtime"]:
            from routing.routers import load_router
            r, presets, meta = load_router(ROUTER_PATH)
            _cache.update(mtime=mtime, router=r, presets=presets, meta=meta)
        return _cache["router"], _cache["presets"], _cache["meta"]


def parse_preset(model: str) -> str:
    if model == "auto":
        return "balanced"
    if model.startswith("auto:") and model.split(":", 1)[1] in PRESETS:
        return model.split(":", 1)[1]
    raise ValueError(f'model must be "auto" or one of {[f"auto:{p}" for p in PRESETS]}')


def route_request(text: str, preset: str = "auto", fallback_model: str | None = None) -> dict:
    preset = parse_preset(preset)
    start = time.perf_counter()
    router, presets, meta = _load()
    if router is None:
        from support_agent.prompts import load_prompt
        model = fallback_model or load_prompt("agent").model
        decision = {"chosen_model": model, "ranked": [model], "preset": preset, "router_version": None,
                    "reason": "cold start: no trained router, using the prompt's model", "scores": {}}
    else:
        lam = presets[preset]
        scores = router.scores(text)
        ranked = router.ranked(text, lam)
        decision = {"chosen_model": ranked[0], "ranked": ranked, "preset": preset, "lambda": lam,
                    "router_version": meta.get("version"),
                    "scores": {m: {"p_correct": round(p, 3), "cost": round(c, 6)} for m, (p, c) in scores.items()}}
    decision["router_ms"] = round((time.perf_counter() - start) * 1000, 2)
    decision["decision_id"] = uuid.uuid4().hex
    _log({"ts": time.time(), "text_len": len(text or ""), **decision})
    return decision


def _log(row: dict) -> None:
    try:
        DECISIONS.parent.mkdir(parents=True, exist_ok=True)
        with _lock, DECISIONS.open("a") as f:
            f.write(json.dumps(row) + "\n")
    except OSError:
        pass  # logging must never fail a request


def openai_compatible(body: dict, mock: bool = False, complete_fn=None) -> dict:
    """Minimal OpenAI chat.completions: routes when model starts with "auto"; tries the next-best on failure."""
    from support_agent.llm import LLMResponse, complete

    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    model = body.get("model") or "auto"
    last_user = next((m.get("content") for m in reversed(messages) if m.get("role") == "user"), "") or ""
    if model.startswith("auto"):
        decision = route_request(str(last_user), model)
        chain = decision["ranked"]
    else:
        decision, chain = None, [model]
    if mock:
        resp = LLMResponse(content="(mock) routed reply", prompt_tokens=10, completion_tokens=5, model=chain[0])
    else:
        fn = complete_fn or complete
        resp = fn(model=chain[0], messages=messages, tools=body.get("tools"),
                  temperature=body.get("temperature"), fallbacks=chain[1:], use_cache=False)
    msg = {"role": "assistant", "content": resp.content}
    if resp.tool_calls:
        msg["tool_calls"] = [{"id": t["id"], "type": "function",
                              "function": {"name": t["name"], "arguments": json.dumps(t["arguments"])}}
                             for t in resp.tool_calls]
    if decision:
        _log({"ts": time.time(), "decision_id": decision["decision_id"], "outcome": {
            "served_by": resp.model, "fallback_used": resp.fallback_used, "cost": resp.cost,
            "latency_s": resp.latency_s}})
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}", "object": "chat.completion", "created": int(time.time()),
        "model": resp.model or chain[0],
        "choices": [{"index": 0, "message": msg, "finish_reason": resp.finish_reason or "stop"}],
        "usage": {"prompt_tokens": resp.prompt_tokens, "completion_tokens": resp.completion_tokens,
                  "total_tokens": resp.prompt_tokens + resp.completion_tokens, "cost_usd": resp.cost},
        "x_router": decision,
    }
