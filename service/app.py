"""FastAPI service for the support agent.

    uvicorn service.app:app --port 8000        # or: make serve / docker compose up

Endpoints
- POST /v1/chat                 one customer message in, one agent reply out (sessions kept in memory)
- POST /v1/sessions/{id}/end    finish a session (it may be sampled for online evals)
- GET  /v1/sessions/{id}        the session's trajectory (debugging)
- POST /v1/chat/completions     OpenAI-compatible, model="auto" / "auto:cheap|balanced|quality" routes (see routing/)
- GET  /healthz, /readyz, /metrics

Every response carries prompt_version, model, git_sha and the release track (stable/canary).
Each session gets its own copy of the demo store, so sessions never interfere.
"""

from __future__ import annotations

import functools
import logging
import os
import threading
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

from service import metrics, online_eval  # noqa: E402
from service.config import ConfigWatcher, git_sha, has_provider_key  # noqa: E402
from support_agent import llm, telemetry  # noqa: E402
from support_agent.agent import Agent, AgentConfig, load_policy  # noqa: E402
from support_agent.db import RetailDB  # noqa: E402
from support_agent.prompts import load_prompt  # noqa: E402
from support_agent.tools import RetailTools  # noqa: E402

log = logging.getLogger("support_agent.service")
logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(message)s")

GIT_SHA = git_sha()
CONFIG = ConfigWatcher()
POLICY = load_policy()
BASE_DB = RetailDB.from_json(ROOT / "data" / "retail" / "db.json")
LLM_MODE = os.environ.get("LLM_MODE", "live")  # "mock" = no model calls (load tests, demos)
API_KEYS = {k.strip() for k in os.environ.get("SERVICE_API_KEYS", "").split(",") if k.strip()}
TRACING = telemetry.setup()
llm.add_observer(metrics.observe_llm)


# ---------------------------------------------------------------- state
@dataclass
class Session:
    id: str
    agent: Agent
    prompt_version: str
    track: str
    model: str
    trajectory: list[dict] = field(default_factory=list)
    turns: int = 0
    cost: float = 0.0
    last_seen: float = field(default_factory=time.time)
    router: dict | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


SESSIONS: dict[str, Session] = {}
_sessions_lock = threading.Lock()


class Budget:
    def __init__(self):
        self.day, self.spent = None, 0.0
        self._lock = threading.Lock()

    def _roll(self):
        today = datetime.now(timezone.utc).date()
        if today != self.day:
            self.day, self.spent = today, 0.0

    def add(self, usd: float) -> None:
        with self._lock:
            self._roll()
            self.spent += usd
            metrics.BUDGET_SPENT.set(self.spent)

    def exceeded(self, limit: float | None) -> bool:
        with self._lock:
            self._roll()
            return limit is not None and self.spent >= limit


BUDGET = Budget()


class RateLimiter:
    """Token bucket per client key."""

    def __init__(self):
        self.buckets: dict[str, tuple[float, float]] = defaultdict(lambda: (-1.0, 0.0))
        self._lock = threading.Lock()

    def allow(self, client: str, per_minute: int) -> bool:
        with self._lock:
            tokens, ts = self.buckets[client]
            now = time.monotonic()
            if tokens < 0:
                tokens, ts = float(per_minute), now
            tokens = min(per_minute, tokens + (now - ts) * per_minute / 60.0)
            if tokens < 1:
                self.buckets[client] = (tokens, now)
                return False
            self.buckets[client] = (tokens - 1, now)
            return True


LIMITER = RateLimiter()


# ---------------------------------------------------------------- helpers
def client_id(authorization: str | None = Header(default=None)) -> str:
    if not API_KEYS:
        return "anonymous"  # auth disabled in dev; /readyz reports it
    token = (authorization or "").removeprefix("Bearer ").strip()
    if token not in API_KEYS:
        raise HTTPException(401, "invalid or missing API key")
    return "key:" + token[-6:]


class TracedTools(RetailTools):
    def call(self, name, arguments):
        with telemetry.span(f"tool {name}", **{"gen_ai.tool.name": name}) as s:
            out, err = super().call(name, arguments)
            telemetry.set_attrs(s, **{"app.tool.error": err})
        metrics.TOOL_CALLS.labels(name, "error" if err else "ok").inc()
        return out, err


def _mock_model(**kwargs) -> llm.LLMResponse:
    time.sleep(float(os.environ.get("MOCK_LATENCY_S", 0.2)))
    return llm.LLMResponse(content="Thanks for reaching out. Could you tell me the email on your account?",
                           prompt_tokens=1500, completion_tokens=20, cost=0.0, latency_s=0.2,
                           model="mock", finish_reason="stop")


def make_model_fn(session_cost_cb, fallbacks: list[str] | None = None):
    cfg = CONFIG.get()
    if LLM_MODE == "mock":
        base = _mock_model
    else:
        chain = cfg.active_fallbacks if fallbacks is None else [m for m in fallbacks if has_provider_key(m)]
        base = functools.partial(llm.complete, fallbacks=chain, use_cache=False,
                                 timeout=cfg.limit("timeout_s", 60))

    def call(**kwargs):
        with telemetry.span("gen_ai.chat", **{"gen_ai.operation.name": "chat",
                                              "gen_ai.request.model": kwargs.get("model")}) as s:
            resp = base(**kwargs)
            telemetry.set_attrs(s, **telemetry.llm_span_attrs(resp))
        if LLM_MODE == "mock":
            metrics.observe_llm({"model": "mock", "outcome": "ok", "latency_s": resp.latency_s,
                                 "prompt_tokens": resp.prompt_tokens, "completion_tokens": resp.completion_tokens})
        session_cost_cb(resp.cost or 0.0)
        return resp
    return call


def _expire_sessions(ttl_s: float) -> None:
    now = time.time()
    with _sessions_lock:
        for sid in [s for s, v in SESSIONS.items() if now - v.last_seen > ttl_s]:
            _finish(SESSIONS.pop(sid))
        metrics.ACTIVE_SESSIONS.set(len(SESSIONS))


def _finish(sess: Session) -> dict | None:
    if not sess.trajectory:
        return None
    return online_eval.maybe_grade(sess.id, sess.prompt_version, sess.model, sess.trajectory)


def _resolve_model(requested: str | None, first_message: str, spec_model: str) -> tuple[str, dict | None]:
    cfg = CONFIG.get()
    want = requested or cfg.default_model
    if want in (None, "", "prompt"):
        return spec_model, None
    if want.startswith("auto"):
        from routing.serve import route_request  # imported lazily: the router is optional
        decision = route_request(first_message, preset=want)
        metrics.ROUTER_DECISIONS.labels(want, decision["chosen_model"]).inc()
        return decision["chosen_model"], decision
    return want, None


# ---------------------------------------------------------------- API
app = FastAPI(title="Support agent", version=GIT_SHA)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    session_id: str | None = None
    model: str | None = Field(default=None, description='"auto", "auto:cheap|balanced|quality" or a LiteLLM model')


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    transferred: bool
    meta: dict


@app.post("/v1/chat", response_model=ChatResponse)
def chat(req: ChatRequest, client: str = Depends(client_id)):
    cfg = CONFIG.get()
    start = time.time()
    if not LIMITER.allow(client, int(cfg.limit("rate_limit_per_minute", 30))):
        metrics.ERRORS.labels("rate_limited").inc()
        raise HTTPException(429, "rate limit exceeded", headers={"Retry-After": "5"})
    if len(req.message) > int(cfg.limit("max_input_chars", 4000)):
        metrics.ERRORS.labels("input_too_long").inc()
        raise HTTPException(413, "message too long")
    limit = cfg.budget.get("daily_usd")
    metrics.BUDGET_LIMIT.set(limit or 0)
    if BUDGET.exceeded(limit):
        metrics.ERRORS.labels("budget_exceeded").inc()
        raise HTTPException(503, "daily model budget exceeded")
    _expire_sessions(60 * float(cfg.limit("session_ttl_minutes", 60)))

    with _sessions_lock:
        sess = SESSIONS.get(req.session_id) if req.session_id else None
    if req.session_id and sess is None:
        raise HTTPException(404, "unknown or expired session")
    if sess is None:
        sid = uuid.uuid4().hex
        version, track = cfg.release.pick(sid)
        spec = load_prompt("agent", version)
        model, router = _resolve_model(req.model, req.message, spec.model)
        holder: dict = {}

        def add_cost(usd: float) -> None:
            holder["session"].cost += usd
            BUDGET.add(usd)

        agent = Agent(AgentConfig(model=model, prompt_version=version), POLICY,
                      TracedTools(BASE_DB.clone()), spec=spec,
                      model_fn=make_model_fn(add_cost, router["ranked"][1:] + cfg.active_fallbacks if router else None))
        sess = Session(sid, agent, version, track, model, router=router)
        holder["session"] = sess
        with _sessions_lock:
            SESSIONS[sid] = sess
            metrics.ACTIVE_SESSIONS.set(len(SESSIONS))

    with sess.lock:
        if sess.turns >= int(cfg.limit("max_turns_per_session", 30)):
            raise HTTPException(409, "session turn limit reached; start a new session")
        sess.turns += 1
        sess.last_seen = time.time()
        sess.trajectory.append({"role": "user", "content": req.message})
        before = len(sess.trajectory)
        status = "ok"
        with telemetry.span("chat", **{"app.session_id": sess.id, "app.prompt_version": sess.prompt_version,
                                       "app.track": sess.track, "app.git_sha": GIT_SHA,
                                       "gen_ai.request.model": sess.model}):
            try:
                reply = sess.agent.respond(req.message, sess.trajectory, cache_tag=sess.id)
            except llm.LLMError as e:
                status = "error"
                metrics.ERRORS.labels(e.error_class).inc()
                log.warning("session=%s model error %s: %s", sess.id, e.error_class, e)
                sess.agent.messages.pop()  # drop the unanswered user message so the session can retry
                sess.trajectory.pop()
                raise HTTPException(503, f"model unavailable ({e.error_class}); please retry") from e
            finally:
                elapsed = time.time() - start
                metrics.REQUESTS.labels(status, sess.prompt_version, sess.track).inc()
                metrics.REQUEST_LATENCY.labels(sess.prompt_version, sess.track).observe(elapsed)

    new = sess.trajectory[before:]
    usage = [m["usage"] for m in new if "usage" in m]
    transferred = any(m.get("name") == "transfer_to_human_agents" for m in new if m["role"] == "tool")
    models_used = sorted({m["usage"].get("model") for m in new if m.get("usage", {}).get("model")})
    log.info("session=%s track=%s prompt=%s model=%s git=%s latency=%.2fs", sess.id, sess.track,
             sess.prompt_version, sess.model, GIT_SHA, elapsed)
    return ChatResponse(session_id=sess.id, reply=reply, transferred=transferred, meta={
        "prompt_version": sess.prompt_version, "track": sess.track, "model": sess.model, "git_sha": GIT_SHA,
        "models_used": models_used, "router": sess.router, "latency_ms": round(elapsed * 1000),
        "tokens_in": sum(u["prompt_tokens"] for u in usage), "tokens_out": sum(u["completion_tokens"] for u in usage),
        "cost_usd": round(sum(u["cost"] for u in usage), 6), "session_cost_usd": round(sess.cost, 6),
        "tool_calls": [m["name"] for m in new if m["role"] == "tool"],
    })


@app.post("/v1/sessions/{session_id}/end")
def end_session(session_id: str, client: str = Depends(client_id)):
    with _sessions_lock:
        sess = SESSIONS.pop(session_id, None)
        metrics.ACTIVE_SESSIONS.set(len(SESSIONS))
    if sess is None:
        raise HTTPException(404, "unknown session")
    graded = _finish(sess)
    return {"session_id": session_id, "turns": sess.turns, "cost_usd": round(sess.cost, 6),
            "online_eval": graded}


@app.get("/v1/sessions/{session_id}")
def get_session(session_id: str, client: str = Depends(client_id)):
    sess = SESSIONS.get(session_id)
    if sess is None:
        raise HTTPException(404, "unknown session")
    return {"session_id": sess.id, "prompt_version": sess.prompt_version, "track": sess.track,
            "model": sess.model, "trajectory": sess.trajectory}


@app.post("/v1/chat/completions")
async def chat_completions(request: Request, client: str = Depends(client_id)):
    from routing.serve import openai_compatible
    body = await request.json()
    cfg = CONFIG.get()
    if not LIMITER.allow(client, int(cfg.limit("rate_limit_per_minute", 30))):
        raise HTTPException(429, "rate limit exceeded", headers={"Retry-After": "5"})
    if BUDGET.exceeded(cfg.budget.get("daily_usd")):
        raise HTTPException(503, "daily model budget exceeded")
    try:
        out = openai_compatible(body, mock=LLM_MODE == "mock")
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    except llm.LLMError as e:
        metrics.ERRORS.labels(e.error_class).inc()
        raise HTTPException(503, f"model unavailable ({e.error_class})") from e
    BUDGET.add(out.get("usage", {}).get("cost_usd", 0.0))
    return JSONResponse(out)


@app.get("/healthz")
def healthz():
    return {"status": "ok", "git_sha": GIT_SHA}


@app.get("/readyz")
def readyz():
    cfg = CONFIG.get()
    problems = []
    if CONFIG.last_error:
        problems.append(CONFIG.last_error)
    try:
        load_prompt("agent", cfg.release.stable)
        if cfg.release.canary:
            load_prompt("agent", cfg.release.canary)
    except Exception as e:  # noqa: BLE001
        problems.append(str(e))
    if LLM_MODE == "live" and not any(os.environ.get(k) for k in ("GEMINI_API_KEY", "OPENAI_API_KEY",
                                                                   "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY")):
        problems.append("no model API key configured")
    body = {"ready": not problems, "problems": problems, "git_sha": GIT_SHA, "mode": LLM_MODE,
            "auth": "on" if API_KEYS else "off (set SERVICE_API_KEYS)", "tracing": TRACING,
            "release": cfg.release.__dict__, "circuits_open": llm.BREAKER.state(),
            "fallbacks_active": cfg.active_fallbacks,
            "fallbacks_skipped_no_key": [m for m in cfg.fallbacks if m not in cfg.active_fallbacks]}
    return JSONResponse(body, status_code=200 if not problems else 503)


@app.get("/metrics")
def prom_metrics():
    return Response(generate_latest(metrics.REGISTRY), media_type=CONTENT_TYPE_LATEST)
