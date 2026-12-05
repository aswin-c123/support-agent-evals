"""Offline tests for the LLM gateway, routers and the FastAPI service (mock models only)."""

from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from support_agent import llm  # noqa: E402
from support_agent.llm import CircuitBreaker, LLMError, LLMResponse  # noqa: E402


# ---------------------------------------------------------------- gateway
def _raw(script):
    """Fake provider: script is a list of ("ok"|error_class) consumed per call, recorded per model."""
    calls = []

    def fn(model, **kw):
        calls.append(model)
        step = script.pop(0)
        if step == "ok":
            return LLMResponse(content="hi", model=model, prompt_tokens=3, completion_tokens=1)
        raise LLMError(step, step, model, retry_after=0.5 if step == "rate_limit" else None)
    return fn, calls


def test_retries_then_succeeds_honouring_retry_after(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path)
    fn, calls = _raw(["rate_limit", "provider_5xx", "ok"])
    slept = []
    out = llm.complete("a", [{"role": "user", "content": "x"}], raw_call=fn, breaker=CircuitBreaker(),
                       sleep=slept.append, use_cache=False)
    assert out.content == "hi" and calls == ["a", "a", "a"] and out.attempts == 3
    assert slept[0] == 0.5  # Retry-After honoured


def test_no_retry_on_bad_request():
    fn, calls = _raw(["bad_request", "ok"])
    with pytest.raises(LLMError) as e:
        llm.complete("a", [], raw_call=fn, breaker=CircuitBreaker(), sleep=lambda s: None, use_cache=False,
                     fallbacks=["b"])
    assert e.value.error_class == "bad_request" and calls == ["a"]


def test_fallback_on_auth_and_quota():
    fn, calls = _raw(["auth", "quota_exhausted", "ok"])
    out = llm.complete("a", [], raw_call=fn, breaker=CircuitBreaker(), sleep=lambda s: None, use_cache=False,
                       fallbacks=["b", "c"])
    assert calls == ["a", "b", "c"] and out.model == "c" and out.fallback_used


def test_circuit_breaker_skips_dead_model():
    t = [0.0]
    br = CircuitBreaker(threshold=2, cooldown_s=10, clock=lambda: t[0])
    fn, calls = _raw(["timeout", "timeout", "ok", "ok"])
    llm.complete("a", [], raw_call=fn, breaker=br, sleep=lambda s: None, use_cache=False, fallbacks=["b"], max_retries=1)
    assert calls == ["a", "a", "b"] and br.state() == {"a": "open"}
    llm.complete("a", [], raw_call=fn, breaker=br, sleep=lambda s: None, use_cache=False, fallbacks=["b"])
    assert calls[-1] == "b"  # a skipped while open
    t[0] = 11
    assert br.allow("a")  # half-open after cool-down


def test_all_models_failed():
    fn, _ = _raw(["auth", "auth"])
    with pytest.raises(llm.AllModelsFailed):
        llm.complete("a", [], raw_call=fn, breaker=CircuitBreaker(), sleep=lambda s: None, use_cache=False,
                     fallbacks=["b"])


def test_observer_events():
    events = []
    llm.add_observer(events.append)
    fn, _ = _raw(["timeout", "ok"])
    llm.complete("z", [], raw_call=fn, breaker=CircuitBreaker(), sleep=lambda s: None, use_cache=False)
    llm._OBSERVERS.remove(events.append)
    assert [e["outcome"] for e in events] == ["error", "ok"]


# ---------------------------------------------------------------- routing
MODELS = ["gemini/gemma-4-26b-a4b-it", "gemini/gemini-3.1-flash-lite", "gemini/gemini-3.5-flash",
          "gemini/gemini-3.1-pro-preview"]
COST = dict(zip(MODELS, [0.0, 0.004, 0.03, 0.05]))
TYPES = {"return": "I want to return the {x} I bought", "exchange": "Please exchange my {x} for another size",
         "cancel": "Cancel my order with the {x}", "modify_address": "Change the shipping address for my {x} order"}


@pytest.fixture()
def matrix(tmp_path):
    """Synthetic matrix: small models do easy returns well, only big models do exchanges."""
    rng = random.Random(0)
    rows = []
    for i in range(120):
        t = list(TYPES)[i % 4]
        text = TYPES[t].format(x=rng.choice(["lamp", "chair", "keyboard", "shoes", "jacket", "kettle"]))
        split = "holdout" if i % 3 == 0 else "dev"
        for j, m in enumerate(MODELS):
            skill = {"return": 0.9, "cancel": 0.8, "modify_address": 0.7, "exchange": 0.2}[t] + 0.15 * j
            for run in range(2):
                rows.append({"prompt_id": f"p{i}", "task_type": t, "split": split, "model": m, "run": run,
                             "correct": int(rng.random() < min(skill, 0.98)), "input_tokens": 1000,
                             "output_tokens": 100, "cost": COST[m], "latency_s": 1.0, "prompt_text": text})
    path = tmp_path / "matrix.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def test_router_evaluation_end_to_end(matrix, tmp_path, monkeypatch):
    from routing import evaluate as ev
    monkeypatch.setattr(ev, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(ev, "ARTIFACTS", tmp_path / "art")
    res = ev.run(matrix, ood_type="cancel")
    b = res["baselines"]
    assert b["oracle"]["quality"] >= b["always_best"]["quality"] >= b["always_cheapest"]["quality"]
    assert res["n_prompts"]["ood"] > 0 and res["ood"]["n"] > 0
    assert 0 <= res["ece"] <= 1
    assert res["label_noise"]["label_noise_rate"] is not None
    assert (tmp_path / "reports" / "pareto.png").exists() and (tmp_path / "reports" / "routing.md").exists()
    # the router should spend less than always-best on the cheap preset
    assert res["presets_on_test"]["cheap"]["cost"] <= b["always_best"]["cost"]
    # artifact round trip + promotion
    assert (tmp_path / "art" / "candidate.json").exists()
    assert ev.promote_if_better({}) is True
    assert (tmp_path / "art" / "router.json").exists()


def test_routers_route_easy_and_hard_differently(matrix):
    from routing.matrix import aggregate, load_matrix
    from routing.routers import KNNRouter, LogRegRouter, StaticTableRouter, classify_task_type
    prompts, _ = aggregate(load_matrix(matrix))
    lam = 1 / 0.05 * 0.3  # moderate cost pressure
    for R in (KNNRouter(k=5), LogRegRouter(), StaticTableRouter()):
        r = R.fit(prompts)
        cheap_pick = r.route("I want to return the lamp I bought", lam)
        hard_pick = r.route("Please exchange my chair for another size", lam)
        assert MODELS.index(hard_pick) >= MODELS.index(cheap_pick), R.name
    assert classify_task_type("I'd like to cancel my order") == "cancel"
    assert classify_task_type("return this and exchange that") == "multi_action"


def test_serve_cold_start_and_trained(matrix, tmp_path, monkeypatch):
    from routing import serve
    from routing.matrix import aggregate, load_matrix
    from routing.routers import KNNRouter, save_router
    monkeypatch.setattr(serve, "ROUTER_PATH", tmp_path / "router.json")
    monkeypatch.setattr(serve, "DECISIONS", tmp_path / "decisions.jsonl")
    serve._cache.update(mtime=None)
    d = serve.route_request("return my lamp", "auto")
    assert d["router_version"] is None and "cold start" in d["reason"]
    prompts, _ = aggregate(load_matrix(matrix))
    save_router(KNNRouter(k=5).fit(prompts), {"cheap": 20.0, "balanced": 5.0, "quality": 0.0},
                tmp_path / "router.json", {"version": "test"})
    d = serve.route_request("return my lamp", "auto:cheap")
    assert d["router_version"] == "test" and d["chosen_model"] in MODELS and len(d["ranked"]) == 4
    with pytest.raises(ValueError):
        serve.parse_preset("auto:turbo")
    out = serve.openai_compatible({"model": "auto", "messages": [{"role": "user", "content": "exchange my chair"}]},
                                  mock=True)
    assert out["x_router"]["chosen_model"] in MODELS and out["choices"][0]["message"]["content"]
    assert len((tmp_path / "decisions.jsonl").read_text().splitlines()) >= 3


# ---------------------------------------------------------------- service
@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_MODE", "mock")
    monkeypatch.setenv("MOCK_LATENCY_S", "0")
    monkeypatch.setenv("SERVICE_API_KEYS", "test-key-123456")
    monkeypatch.setenv("REVIEW_QUEUE", str(tmp_path / "queue.jsonl"))
    cfg = tmp_path / "service.yaml"
    cfg.write_text((ROOT / "config" / "service.yaml").read_text())
    monkeypatch.setenv("SERVICE_CONFIG", str(cfg))
    for mod in [m for m in list(sys.modules) if m.startswith("service")]:
        del sys.modules[mod]
    from fastapi.testclient import TestClient
    import service.app as app_mod
    app_mod.API_KEYS = {"test-key-123456"}
    return TestClient(app_mod.app), app_mod, cfg


AUTH = {"Authorization": "Bearer test-key-123456"}


def test_service_chat_flow(client):
    c, app_mod, _ = client
    assert c.get("/healthz").json()["status"] == "ok"
    assert c.post("/v1/chat", json={"message": "hi"}).status_code == 401
    r = c.post("/v1/chat", json={"message": "I want to return something"}, headers=AUTH)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["meta"]["prompt_version"] == "v1" and body["meta"]["track"] == "stable" and body["meta"]["git_sha"]
    sid = body["session_id"]
    r2 = c.post("/v1/chat", json={"message": "my email is x@example.com", "session_id": sid}, headers=AUTH)
    assert r2.json()["session_id"] == sid
    assert len(c.get(f"/v1/sessions/{sid}", headers=AUTH).json()["trajectory"]) == 4
    assert c.post("/v1/chat", json={"message": "x", "session_id": "nope"}, headers=AUTH).status_code == 404
    assert c.post("/v1/chat", json={"message": "x" * 5000}, headers=AUTH).status_code == 413
    m = c.get("/metrics").text
    assert "app_requests_total" in m and "llm_calls_total" in m
    assert c.post(f"/v1/sessions/{sid}/end", headers=AUTH).status_code == 200
    assert c.get("/readyz").json()["mode"] == "mock"


def test_service_canary_and_hot_rollback(client):
    c, app_mod, cfg = client
    text = cfg.read_text().replace("canary: null", "canary: v1").replace("canary_weight: 0.0", "canary_weight: 1.0")
    cfg.write_text(text)
    import os
    import time
    os.utime(cfg, (time.time() + 5, time.time() + 5))
    assert c.post("/v1/chat", json={"message": "hi"}, headers=AUTH).json()["meta"]["track"] == "canary"
    cfg.write_text(text.replace("canary_weight: 1.0", "canary_weight: 0.0"))
    os.utime(cfg, (time.time() + 10, time.time() + 10))
    assert c.post("/v1/chat", json={"message": "hi"}, headers=AUTH).json()["meta"]["track"] == "stable"


def test_service_rate_limit_and_budget(client):
    c, app_mod, _ = client
    app_mod.LIMITER.buckets.clear()
    cfg = app_mod.CONFIG.get()
    cfg.limits["rate_limit_per_minute"] = 2
    codes = [c.post("/v1/chat", json={"message": "hi"}, headers=AUTH).status_code for _ in range(3)]
    assert codes[-1] == 429
    cfg.limits["rate_limit_per_minute"] = 1000
    app_mod.LIMITER.buckets.clear()
    app_mod.BUDGET.add(1e9)
    assert c.post("/v1/chat", json={"message": "hi"}, headers=AUTH).status_code == 503


def test_online_eval_queues_bad_sessions(tmp_path, monkeypatch):
    from service import online_eval
    monkeypatch.setattr(online_eval, "QUEUE", tmp_path / "q.jsonl")
    bad = [{"role": "user", "content": "cancel it"},
           {"role": "assistant", "content": "Your order #W1234567 has been cancelled."}]
    res = online_eval.maybe_grade("s1", "v1", "m", bad, rate=1.0)
    assert "hallucination" in res["failed"]
    assert (tmp_path / "q.jsonl").exists()
    assert online_eval.maybe_grade("s2", "v1", "m", bad, rate=0.0) is None
