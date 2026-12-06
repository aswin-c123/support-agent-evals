"""Model calls through LiteLLM: on-disk cache, timeouts, retries, fallback and a circuit breaker.

`complete()` is the only way the rest of the code talks to a model.

- Cache: the key covers model, messages, tools, temperature and a `cache_tag` (we pass
  the trial number), so re-running a finished trial is free while trials stay independent.
- Retries: only on retryable errors (429, 5xx, timeouts, connection errors), with
  exponential backoff + jitter, honouring Retry-After. Never on 400s. A daily quota
  error is not retried (it won't clear in seconds); we move on to the fallback.
- Fallback: `fallbacks` is an ordered list of other models. Evals pass none, so a run
  always measures the model it says it measures. The service passes the configured chain.
- Circuit breaker: after N consecutive failures a model is skipped for a cool-down period.
- Observers: functions registered with `add_observer` get one event per attempt
  (used for Prometheus metrics and tracing in the service).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

CACHE_DIR = Path(os.environ.get("LLM_CACHE_DIR", ".cache/llm"))
DEFAULT_TIMEOUT_S = float(os.environ.get("LLM_TIMEOUT_S", 60))
MAX_OUTPUT_TOKENS = int(os.environ.get("LLM_MAX_OUTPUT_TOKENS", 2048))

RETRYABLE = {"rate_limit", "timeout", "provider_5xx", "connection"}


@dataclass
class LLMResponse:
    content: str | None
    tool_calls: list[dict] = field(default_factory=list)  # [{id, name, arguments(dict)}]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost: float = 0.0
    latency_s: float = 0.0
    cached: bool = False
    model: str = ""            # the model that actually served the response
    fallback_used: bool = False
    attempts: int = 1
    finish_reason: str | None = None

    def to_dict(self) -> dict:
        return self.__dict__.copy()


class LLMError(Exception):
    def __init__(self, error_class: str, message: str, model: str = "", retry_after: float | None = None):
        super().__init__(message)
        self.error_class = error_class
        self.model = model
        self.retry_after = retry_after


class AllModelsFailed(LLMError):
    pass


# ---------------------------------------------------------------- error classification
def classify(exc: Exception) -> tuple[str, float | None]:
    """Map a provider exception to an error class and an optional Retry-After (seconds)."""
    import litellm

    retry_after = None
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None) or {}
    try:
        ra = headers.get("retry-after") if hasattr(headers, "get") else None
        retry_after = float(ra) if ra is not None else None
    except (TypeError, ValueError):
        retry_after = None
    msg = str(exc).lower()
    if isinstance(exc, litellm.RateLimitError):
        if "per day" in msg or "perday" in msg or "quota exceeded" in msg and "day" in msg:
            return "quota_exhausted", None
        return "rate_limit", retry_after
    if isinstance(exc, litellm.Timeout):
        return "timeout", None
    if isinstance(exc, (litellm.AuthenticationError, litellm.PermissionDeniedError)):
        return "auth", None
    if isinstance(exc, litellm.NotFoundError):
        return "not_found", None
    if isinstance(exc, litellm.ContextWindowExceededError):
        return "context_window", None
    if isinstance(exc, litellm.BadRequestError):
        return "bad_request", None
    if isinstance(exc, litellm.APIConnectionError):
        return "connection", None
    if isinstance(exc, (litellm.ServiceUnavailableError, litellm.InternalServerError)):
        return "provider_5xx", retry_after
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and status >= 500:
        return "provider_5xx", retry_after
    return "other", None


# ---------------------------------------------------------------- circuit breaker
class CircuitBreaker:
    def __init__(self, threshold: int = 5, cooldown_s: float = 30.0, clock: Callable[[], float] = time.monotonic):
        self.threshold, self.cooldown_s, self.clock = threshold, cooldown_s, clock
        self._fails: dict[str, int] = {}
        self._opened: dict[str, float] = {}
        self._lock = threading.Lock()

    def allow(self, model: str) -> bool:
        with self._lock:
            opened = self._opened.get(model)
            if opened is None:
                return True
            if self.clock() - opened >= self.cooldown_s:  # half-open: let one try through
                del self._opened[model]
                self._fails[model] = self.threshold - 1
                return True
            return False

    def success(self, model: str) -> None:
        with self._lock:
            self._fails[model] = 0
            self._opened.pop(model, None)

    def failure(self, model: str) -> None:
        with self._lock:
            self._fails[model] = self._fails.get(model, 0) + 1
            if self._fails[model] >= self.threshold:
                self._opened[model] = self.clock()

    def state(self) -> dict[str, str]:
        with self._lock:
            return {m: "open" for m in self._opened}


BREAKER = CircuitBreaker()
_OBSERVERS: list[Callable[[dict], None]] = []


def add_observer(fn: Callable[[dict], None]) -> None:
    _OBSERVERS.append(fn)


def _emit(event: dict) -> None:
    for fn in list(_OBSERVERS):
        try:
            fn(event)
        except Exception:  # noqa: BLE001 - observers must never break a request
            pass


# ---------------------------------------------------------------- raw call
DEFAULT_VLLM_API_BASE = "http://localhost:8001/v1"


def provider_kwargs(model: str) -> dict:
    """Extra LiteLLM arguments for self-hosted providers.

    `hosted_vllm/<model>` is a vLLM server on your own GPU (ops/vllm/). It speaks the OpenAI API,
    so LiteLLM only needs where it is. vLLM accepts any key unless it was started with --api-key.
    """
    if model.startswith("hosted_vllm/"):
        return {"api_base": os.environ.get("VLLM_API_BASE") or DEFAULT_VLLM_API_BASE,
                "api_key": os.environ.get("VLLM_API_KEY") or "EMPTY"}
    return {}


def _call_litellm(model: str, messages: list[dict], tools: list[dict] | None, temperature: float | None,
                  timeout: float) -> LLMResponse:
    import litellm

    # Some models (e.g. Gemini 3.5) reject `temperature`; drop unsupported params instead of failing.
    litellm.drop_params = True
    litellm.suppress_debug_info = True
    kwargs = {"model": model, "messages": messages, "timeout": timeout, "max_tokens": MAX_OUTPUT_TOKENS,
              "num_retries": 0}
    kwargs.update(provider_kwargs(model))
    if temperature is not None:
        kwargs["temperature"] = temperature
    if tools:
        kwargs["tools"] = tools
    start = time.time()
    resp = litellm.completion(**kwargs)
    latency = time.time() - start

    choice = resp.choices[0]
    msg = choice.message
    tool_calls = []
    for i, tc in enumerate(msg.tool_calls or []):
        try:
            args = json.loads(tc.function.arguments or "{}")
        except json.JSONDecodeError:
            args = {"__raw__": tc.function.arguments}
        tool_calls.append({"id": tc.id or f"call_{i}", "name": tc.function.name, "arguments": args})
    try:
        cost = float(litellm.completion_cost(completion_response=resp) or 0.0)
    except Exception:  # noqa: BLE001 - unknown pricing for some models
        cost = 0.0
    usage = getattr(resp, "usage", None)
    return LLMResponse(
        content=msg.content, tool_calls=tool_calls,
        prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
        completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
        cost=cost, latency_s=round(latency, 3), model=model,
        finish_reason=getattr(choice, "finish_reason", None),
    )


RawCall = Callable[..., LLMResponse]


def _backoff(attempt: int, retry_after: float | None, base: float, cap: float) -> float:
    if retry_after is not None:
        return min(cap, retry_after)
    return random.uniform(0, min(cap, base * 2 ** attempt))  # full jitter


# ---------------------------------------------------------------- public entry point
class TokenRateLimiter:
    """Client-side input-tokens-per-minute throttle, per model.

    Free tiers cap input tokens per minute (Gemma 4 on the Gemini API: ~16k TPM). One agent turn
    re-sends the policy and tool schemas (~5k tokens), so a fast eval blows the limit within a
    conversation. Set LLM_TPM_LIMIT (e.g. 14000) to wait before a call instead of getting a 429.
    Self-hosted models (hosted_vllm/) are never throttled.
    """

    def __init__(self, limit: int | None = None, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep, window_s: float = 60.0):
        self.limit, self.clock, self.sleep, self.window = limit, clock, sleep, window_s
        self._log: dict[str, list[tuple[float, int]]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def estimate(messages: list[dict], tools: list[dict] | None) -> int:
        return len(json.dumps(messages, default=str)) // 4 + len(json.dumps(tools or [], default=str)) // 4

    def acquire(self, model: str, tokens: int) -> float:
        """Block until `tokens` fit in the last-minute budget for `model`; returns seconds waited."""
        limit = self.limit if self.limit is not None else int(os.environ.get("LLM_TPM_LIMIT") or 0)
        if not limit or model.startswith("hosted_vllm/"):
            return 0.0
        tokens = min(tokens, limit)  # a single oversized call still goes through once the window is empty
        waited = 0.0
        while True:
            with self._lock:
                now = self.clock()
                log = [(t, n) for t, n in self._log.get(model, []) if now - t < self.window]
                used = sum(n for _, n in log)
                if used + tokens <= limit:
                    log.append((now, tokens))
                    self._log[model] = log
                    return waited
                wait = self.window - (now - log[0][0]) + 0.05
                self._log[model] = log
            self.sleep(wait)
            waited += wait


TPM = TokenRateLimiter()


def complete(
    model: str,
    messages: list[dict],
    tools: list[dict] | None = None,
    temperature: float | None = 0.0,
    cache_tag: str = "",
    use_cache: bool = True,
    max_retries: int = 4,
    fallbacks: list[str] | tuple[str, ...] = (),
    timeout: float = DEFAULT_TIMEOUT_S,
    backoff_base: float = 2.0,
    backoff_cap: float = 60.0,
    raw_call: RawCall | None = None,
    breaker: CircuitBreaker | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> LLMResponse:
    payload = {"model": model, "messages": messages, "tools": tools, "temperature": temperature, "tag": cache_tag}
    path = CACHE_DIR / f"{hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()}.json"
    if use_cache and path.exists():
        data = json.loads(path.read_text())
        data["cached"] = True
        data.setdefault("model", model)
        return LLMResponse(**{k: v for k, v in data.items() if k in LLMResponse.__dataclass_fields__})

    raw_call = raw_call or _call_litellm
    breaker = breaker or BREAKER
    chain = [model, *[m for m in fallbacks if m != model]]
    last: LLMError | None = None
    total_attempts = 0
    for idx, m in enumerate(chain):
        if not breaker.allow(m):
            _emit({"model": m, "outcome": "skipped", "error_class": "circuit_open"})
            last = LLMError("circuit_open", f"circuit open for {m}", m)
            continue
        for attempt in range(max_retries + 1):
            total_attempts += 1
            TPM.acquire(m, TokenRateLimiter.estimate(messages, tools))
            try:
                out = raw_call(model=m, messages=messages, tools=tools, temperature=temperature, timeout=timeout)
            except Exception as exc:  # noqa: BLE001
                err_class, retry_after = (exc.error_class, exc.retry_after) if isinstance(exc, LLMError) else classify(exc)
                breaker.failure(m)
                _emit({"model": m, "outcome": "error", "error_class": err_class, "attempt": attempt,
                       "fallback": idx > 0})
                last = LLMError(err_class, f"{type(exc).__name__}: {exc}", m, retry_after)
                if err_class in ("bad_request", "context_window"):
                    raise last from exc  # the request itself is wrong; another model won't fix it
                if err_class in RETRYABLE and attempt < max_retries and breaker.allow(m):
                    sleep(_backoff(attempt, retry_after, backoff_base, backoff_cap))
                    continue
                break  # give up on this model, try the next one
            breaker.success(m)
            out.model, out.fallback_used, out.attempts = m, idx > 0, total_attempts
            _emit({"model": m, "outcome": "ok", "attempt": attempt, "fallback": idx > 0,
                   "latency_s": out.latency_s, "prompt_tokens": out.prompt_tokens,
                   "completion_tokens": out.completion_tokens, "cost": out.cost,
                   "finish_reason": out.finish_reason})
            if use_cache:
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(out.to_dict()))
            return out
    raise AllModelsFailed(last.error_class if last else "other",
                          f"all models failed ({', '.join(chain)}): {last}", model)
