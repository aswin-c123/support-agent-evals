"""Prometheus metrics for the service. Scraped at /metrics."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

REGISTRY = CollectorRegistry()

REQUESTS = Counter("app_requests_total", "Chat requests", ["status", "prompt_version", "track"], registry=REGISTRY)
REQUEST_LATENCY = Histogram("app_request_latency_seconds", "End-to-end chat request latency",
                            ["prompt_version", "track"],
                            buckets=(0.5, 1, 2, 4, 8, 15, 30, 60, 120), registry=REGISTRY)
ERRORS = Counter("app_errors_total", "Request errors by class", ["error_class"], registry=REGISTRY)

LLM_CALLS = Counter("llm_calls_total", "Model call attempts", ["model", "outcome"], registry=REGISTRY)
LLM_ERRORS = Counter("llm_errors_total", "Model call errors by class", ["model", "error_class"], registry=REGISTRY)
LLM_LATENCY = Histogram("llm_call_latency_seconds", "Latency of successful model calls", ["model"],
                        buckets=(0.25, 0.5, 1, 2, 4, 8, 15, 30, 60), registry=REGISTRY)
LLM_TOKENS = Counter("llm_tokens_total", "Tokens", ["model", "direction"], registry=REGISTRY)
LLM_COST = Counter("llm_cost_usd_total", "Model spend in USD (list price)", ["model"], registry=REGISTRY)
FALLBACKS = Counter("llm_fallback_total", "Calls served by a fallback model", ["model"], registry=REGISTRY)

TOOL_CALLS = Counter("agent_tool_calls_total", "Agent tool calls", ["tool", "outcome"], registry=REGISTRY)
ROUTER_DECISIONS = Counter("router_decisions_total", "Router choices", ["preset", "model"], registry=REGISTRY)
BUDGET_SPENT = Gauge("app_budget_spent_usd_today", "Spend so far today (UTC)", registry=REGISTRY)
BUDGET_LIMIT = Gauge("app_budget_limit_usd_daily", "Daily budget", registry=REGISTRY)
ACTIVE_SESSIONS = Gauge("app_active_sessions", "Sessions in memory", registry=REGISTRY)

# Online evals (M7): reference-free graders on sampled live sessions.
ONLINE_GRADED = Counter("online_eval_graded_total", "Sessions graded online", ["prompt_version"], registry=REGISTRY)
ONLINE_FAILED = Counter("online_eval_failed_total", "Sampled sessions failing a reference-free grader",
                        ["prompt_version", "grader"], registry=REGISTRY)


def observe_llm(event: dict) -> None:
    model = event.get("model", "unknown")
    outcome = event.get("outcome", "unknown")
    LLM_CALLS.labels(model, outcome).inc()
    if outcome == "error" or outcome == "skipped":
        LLM_ERRORS.labels(model, event.get("error_class", "other")).inc()
        return
    if outcome == "ok":
        LLM_LATENCY.labels(model).observe(event.get("latency_s") or 0.0)
        LLM_TOKENS.labels(model, "input").inc(event.get("prompt_tokens") or 0)
        LLM_TOKENS.labels(model, "output").inc(event.get("completion_tokens") or 0)
        LLM_COST.labels(model).inc(event.get("cost") or 0.0)
        if event.get("fallback"):
            FALLBACKS.labels(model).inc()
