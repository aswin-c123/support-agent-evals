"""Offline tests for self-hosted vLLM wiring. No server and no model calls."""

from __future__ import annotations

import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

VLLM = "hosted_vllm/Qwen/Qwen2.5-1.5B-Instruct-AWQ"


def test_provider_kwargs_points_litellm_at_vllm(monkeypatch):
    from support_agent.llm import DEFAULT_VLLM_API_BASE, provider_kwargs

    monkeypatch.delenv("VLLM_API_BASE", raising=False)
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    assert provider_kwargs(VLLM) == {"api_base": DEFAULT_VLLM_API_BASE, "api_key": "EMPTY"}
    monkeypatch.setenv("VLLM_API_BASE", "http://vllm:8000/v1")
    assert provider_kwargs(VLLM)["api_base"] == "http://vllm:8000/v1"
    assert provider_kwargs("gemini/gemini-3.5-flash") == {}  # other providers untouched


def test_call_litellm_passes_api_base(monkeypatch):
    from support_agent import llm

    monkeypatch.setenv("VLLM_API_BASE", "http://localhost:9999/v1")
    seen = {}

    def fake_completion(**kwargs):
        seen.update(kwargs)
        msg = types.SimpleNamespace(content="hi", tool_calls=None)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg, finish_reason="stop")],
                                     usage=types.SimpleNamespace(prompt_tokens=3, completion_tokens=1),
                                     model=VLLM)

    import litellm
    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setattr(litellm, "completion_cost", lambda **_: 0.0)
    out = llm._call_litellm(VLLM, [{"role": "user", "content": "x"}], None, 0.0, 5)
    assert out.content == "hi"
    assert seen["api_base"] == "http://localhost:9999/v1" and seen["model"] == VLLM


def test_vllm_fallback_skipped_until_configured_and_default_model_from_env(monkeypatch):
    from service.config import ServiceConfig

    monkeypatch.delenv("VLLM_API_BASE", raising=False)
    monkeypatch.delenv("DEFAULT_MODEL", raising=False)
    d = {"default_model": "${DEFAULT_MODEL:-prompt}", "fallbacks": [VLLM, "gemini/gemini-3.1-flash-lite"]}
    cfg = ServiceConfig.from_dict(d)
    assert cfg.default_model == "prompt"
    assert VLLM not in cfg.active_fallbacks
    monkeypatch.setenv("VLLM_API_BASE", "http://localhost:8001/v1")
    monkeypatch.setenv("DEFAULT_MODEL", VLLM)
    cfg = ServiceConfig.from_dict(d)
    assert cfg.default_model == VLLM and VLLM in cfg.active_fallbacks


def test_breakeven_math():
    from ops.breakeven import breakeven, own_gpu_usd_per_hour

    r = breakeven(gpu_usd_per_hour=1.0, api_usd_per_1m=1.0, tokens_per_s=1000)
    assert abs(r["breakeven_tokens_per_month"] - 730e6) < 1  # $730/month buys 730M API tokens
    assert abs(r["breakeven_utilisation"] - 730e6 / (1000 * 3600 * 730)) < 1e-9
    assert breakeven(1.0, 0.0, 1000)["breakeven_tokens_per_month"] is None  # free API never loses
    assert abs(own_gpu_usd_per_hour(100, 0.2, 0, 36) - 0.02) < 1e-9


def test_vllm_check_reports_unreachable(monkeypatch, capsys):
    from ops.vllm import check

    monkeypatch.setenv("VLLM_API_BASE", "http://127.0.0.1:9/v1")  # nothing listens on port 9
    assert check.main() == 1
    assert "not reachable" in capsys.readouterr().out


def test_eval_plot_from_outcomes(tmp_path):
    import json as _json

    from evals.plot import bootstrap_ci, plot

    run = tmp_path / "run-a"
    run.mkdir()
    rows = [{"task_id": f"t{i}", "trial": 0, "status": "ok", "success": i % 2 == 0,
             "grades": {"db_state": {"pass": i % 2 == 0}, "policy": {"pass": True}}} for i in range(6)]
    rows.append({"task_id": "t9", "trial": 0, "status": "error", "success": False, "grades": {}})
    (run / "outcomes.jsonl").write_text("\n".join(_json.dumps(r) for r in rows))
    m, lo, hi = bootstrap_ci([r for r in rows if r["status"] != "error"])
    assert m == 0.5 and 0 <= lo <= m <= hi <= 1
    out = tmp_path / "chart.png"
    res = plot([run], out)
    assert out.stat().st_size > 1000
    assert res[str(run)]["graders"] == {"db_state": 0.5, "policy": 1.0}


def test_tpm_limiter_waits_instead_of_429():
    from support_agent.llm import TokenRateLimiter

    now = [0.0]
    slept = []

    def sleep(s):
        slept.append(s)
        now[0] += s

    lim = TokenRateLimiter(limit=10_000, clock=lambda: now[0], sleep=sleep)
    assert lim.acquire("gemini/gemma-4-26b-a4b-it", 5000) == 0
    assert lim.acquire("gemini/gemma-4-26b-a4b-it", 5000) == 0
    now[0] = 10.0
    waited = lim.acquire("gemini/gemma-4-26b-a4b-it", 5000)  # third call must wait for the first to age out
    assert 49 < waited < 51 and now[0] >= 60
    assert lim.acquire("gemini/other-model", 5000) == 0  # budgets are per model
    assert lim.acquire("hosted_vllm/x", 10**6) == 0       # self-hosted is never throttled
    assert TokenRateLimiter(limit=0).acquire("gemini/x", 10**6) == 0
