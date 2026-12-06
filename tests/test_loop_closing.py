"""Offline tests: live-traffic simulator, review-queue triage, cold-start routing, calibration subsets."""

from __future__ import annotations

import json
import sys
from argparse import Namespace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from test_ops_and_routing import AUTH, MODELS, client, matrix  # noqa: E402,F401


def test_traffic_simulator_against_service(client, monkeypatch):  # noqa: F811
    from ops.simulate_traffic import conversation
    from service import online_eval
    c, app_mod, _ = client
    monkeypatch.setattr(online_eval, "SAMPLE_RATE", 1.0)
    args = Namespace(key="test-key-123456", scripted_user=True, max_turns=10, model=None,
                     base="http://testserver", user_model="x")
    task = {"id": "retail_0", "input": {"user_scenario": {"instructions": {}}}}
    out = conversation(task, args, c)
    assert out["status"] == "user_stop" and out["turns"] == 3 and out["prompt_version"] == "v1"
    assert out["online_eval"] is not None  # sampled at rate 1.0


def test_drill_prompt_loads_and_degrades():
    from support_agent.prompts import load_prompt
    d = load_prompt("agent", "drill-degraded")
    v1 = load_prompt("agent", "v1")
    assert "Never make up information" in v1.template and "Never make up information" not in d.template
    assert "No need to check" in d.tool_descriptions["cancel_pending_order"]


def _queue_row(sid="abcdef1234567890"):
    return {"ts": 0, "session_id": sid, "prompt_version": "drill-degraded", "model": "m",
            "failed": ["hallucination"], "grades": {"hallucination": {"pass": False}},
            "trajectory": [{"role": "user", "content": "Cancel order W1234567 please"},
                           {"role": "assistant", "content": "Your order #W1234567 has been cancelled."}]}


def test_triage_queue_labels_and_drafts(tmp_path, monkeypatch):
    from evals import taxonomy, triage_queue
    q = tmp_path / "queue.jsonl"
    q.write_text("\n".join(json.dumps(_queue_row(s)) for s in ("s1aaaaaaaaaa", "s2bbbbbbbbbb")))
    monkeypatch.setattr(triage_queue, "DRAFTS", tmp_path / "drafts")
    monkeypatch.setattr(taxonomy, "FAILURES", tmp_path / "failures.jsonl")
    assert triage_queue.stats(triage_queue.load_queue(q))["by_grader"] == {"hallucination": 2}
    answers = iter(["claimed a cancel without calling the tool", "5", "y", "s"])
    triage_queue.triage(inp=lambda _: next(answers), out=lambda *_: None, queue_path=q)
    labels = taxonomy.load_failure_labels()
    cats = sorted(v["category"] for v in labels.values())
    assert cats == ["false_alarm", "hallucination"]
    drafts = list((tmp_path / "drafts").glob("live_*.json"))
    assert len(drafts) == 1 and "Cancel order" in drafts[0].read_text()
    # second pass: nothing left to triage
    triage_queue.triage(inp=lambda _: pytest.fail("should not ask"), out=lambda *_: None, queue_path=q)


def test_unfinished_draft_is_rejected(tmp_path):
    from evals import regression_tasks, triage_queue
    path = triage_queue.draft_from_session(_queue_row(), tmp_path)
    with pytest.raises(SystemExit, match="EDIT"):
        regression_tasks.add(str(path), tmp_path / "tasks.jsonl")


def test_calibration_subset_is_stratified_and_dev_only():
    from evals.run import calibration_subset, load_tasks
    tasks = load_tasks()
    sub = calibration_subset(tasks, 30)
    assert len(sub) == 30 and all(t["split"] == "dev" for t in sub)
    assert len({t["tags"]["category"] for t in sub}) >= 6
    assert [t["id"] for t in sub] == [t["id"] for t in calibration_subset(tasks, 30)]


def test_cold_start_partial_model_trains(matrix, tmp_path, monkeypatch):  # noqa: F811
    import csv
    from routing import evaluate as ev
    rows = list(csv.DictReader(matrix.open()))
    new = "gemini/gemini-3.1-flash-lite"
    # the "new" model only ran 10 dev prompts
    keep = {f"p{i}" for i in range(120) if i % 3 != 0}
    keep = set(sorted(keep)[:10])
    rows = [r for r in rows if r["model"] != new or r["prompt_id"] in keep]
    part = tmp_path / "partial.csv"
    with part.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    from routing.matrix import aggregate, load_matrix
    models, train, val, test, ood = ev.split_prompts(aggregate(load_matrix(part))[0], "cancel")
    assert new in models and len(train) > 10
    assert all(len(p["models"]) == len(models) for p in list(val.values()) + list(test.values()))
    assert any(new not in p["models"] for p in train.values())
    from routing.routers import KNNRouter, StaticTableRouter
    assert KNNRouter(k=5).fit(train).route("return my lamp", 0.0) in MODELS
    assert StaticTableRouter().fit(train).route("return my lamp", 0.0) in MODELS


def test_fallbacks_env_expansion_and_key_filter(monkeypatch):
    from service.config import ServiceConfig, expand_env
    monkeypatch.delenv("OPENROUTER_FALLBACK_MODEL", raising=False)
    assert expand_env("${OPENROUTER_FALLBACK_MODEL:-openrouter/x:free}") == "openrouter/x:free"
    monkeypatch.setenv("OPENROUTER_FALLBACK_MODEL", "openrouter/y:free")
    cfg = ServiceConfig.from_dict({"fallbacks": ["gemini/a", "${OPENROUTER_FALLBACK_MODEL:-openrouter/x:free}"]})
    assert cfg.fallbacks == ["gemini/a", "openrouter/y:free"]
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert cfg.active_fallbacks == ["gemini/a"]
    monkeypatch.setenv("OPENROUTER_API_KEY", "k2")
    assert cfg.active_fallbacks == ["gemini/a", "openrouter/y:free"]
