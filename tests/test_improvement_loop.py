"""Offline tests for M4-M6: judge validation, taxonomy, gate, regression tasks, exemplars, prompts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from evals import gate as gate_mod  # noqa: E402
from evals import judge_validation as jv  # noqa: E402
from evals import regression_tasks as rt  # noqa: E402
from evals import taxonomy as tx  # noqa: E402
from evals.report import diff_runs  # noqa: E402
from support_agent.agent import Agent, AgentConfig, load_policy  # noqa: E402
from support_agent.db import RetailDB  # noqa: E402
from support_agent.exemplars import ExemplarStore, build  # noqa: E402
from support_agent.llm import LLMResponse  # noqa: E402
from support_agent.prompts import load_prompt  # noqa: E402
from support_agent.tools import TOOL_SCHEMAS, RetailTools  # noqa: E402

from test_graders import _fake_results, good_traj  # noqa: E402


def _write_run(dir_: Path, results: list[dict]) -> Path:
    dir_.mkdir(parents=True, exist_ok=True)
    (dir_ / "trajectories.jsonl").write_text("\n".join(json.dumps(r) for r in results))
    return dir_


def _with_traj(results):
    for r in results:
        r["trajectory"] = good_traj()
        r["grades"].update({"communicate_info": {"pass": True},
                            "tool_selection": {"missing_writes": [], "unexpected_writes": []},
                            "efficiency": {"looped": False}})
    return results


# ---------------------------------------------------------------- M4
def test_agreement_metrics():
    pairs = [(False, False)] * 8 + [(False, True)] * 2 + [(True, True)] * 9 + [(True, False)]
    m = jv.agreement(pairs)
    assert m["tpr"] == 0.8 and m["tnr"] == 0.9 and 0.6 < m["kappa"] < 0.8


def test_label_and_validate(tmp_path, monkeypatch):
    monkeypatch.setattr(jv, "LABELS", tmp_path / "labels.jsonl")
    monkeypatch.setattr(jv, "DOC", tmp_path / "judge.md")
    run = _write_run(tmp_path / "run", _with_traj(_fake_results({f"t{i}": [i % 2 == 0] for i in range(12)})))
    answers = iter(["f", "", "p", ""] * 20)
    jv.cmd_label(str(run), "refusal", n=12, inp=lambda _: next(answers), out=lambda *_: None)
    labels = jv.load_labels("refusal")
    assert len(labels) == 12 and {v["split"] for v in labels.values()} <= {"judge-dev", "judge-test"}

    always_pass = lambda **kw: LLMResponse(content='{"verdict": "PASS", "reason": "ok"}')  # noqa: E731
    res = jv.cmd_validate(str(run), "refusal", model_fn=always_pass)
    total = res["judge-dev"]["n"] + res["judge-test"]["n"]
    assert total == 12
    assert "Cohen" in (tmp_path / "judge.md").read_text()
    bias = jv.cmd_bias(str(run), "refusal", model_fn=always_pass)
    assert bias["pad_replies"]["flips"] == 0


def test_bias_probes_do_not_add_facts():
    t = good_traj()
    padded = jv.pad_replies(t)
    assert all(p.get("content", "") .startswith(o.get("content") or "") for p, o in zip(padded, t)
               if o["role"] == "assistant" and o.get("content") and not o.get("greeting"))
    rev = jv.reverse_evidence(t)
    assert sorted(m["name"] for m in rev if m["role"] == "tool") == sorted(m["name"] for m in t if m["role"] == "tool")


# ---------------------------------------------------------------- M5
def test_taxonomy_auto_and_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(tx, "FAILURES", tmp_path / "failures.jsonl")
    monkeypatch.setattr(tx, "DOC", tmp_path / "tax.md")
    rs = _with_traj(_fake_results({f"t{i}": [False] for i in range(5)}))
    rs[0]["grades"]["policy"]["rules_broken"] = ["R3"]
    run = _write_run(tmp_path / "run", rs)
    tx.cmd_auto(str(run))
    tx.cmd_auto(str(run))  # idempotent
    labels = tx.load_failure_labels()
    assert len(labels) == 5
    text = tx.cmd_summarize()
    assert "skipped_verification" in text and "wrong_args" in text

    answers = iter(["agent never asked", "3"])
    tx.cmd_review(str(run), n=1, inp=lambda _: next(answers), out=lambda *_: None)
    human = [v for v in tx.load_failure_labels().values() if v["source"] == "human"]
    assert human and human[0]["category"] == list(tx.CATEGORIES)[3]


# ---------------------------------------------------------------- M6 gate
def _run_pair(tmp_path, a_pat, b_pat):
    a = _fake_results(a_pat)
    b = _fake_results(b_pat)
    for r in a + b:
        r["split"] = "holdout" if r["task_id"].endswith(("0", "5")) else "dev"
    return diff_runs(_write_run(tmp_path / "a", a), _write_run(tmp_path / "b", b))


def test_gate_promotes_real_improvement(tmp_path):
    d = _run_pair(tmp_path, {f"t{i}": [i < 10] for i in range(30)}, {f"t{i}": [i < 25] for i in range(30)})
    res = gate_mod.gate(d)
    assert res["promote"], res


def test_gate_rejects_noise_and_regressions(tmp_path):
    d = _run_pair(tmp_path, {f"t{i}": [i < 10] for i in range(30)}, {f"t{i}": [i < 11] for i in range(30)})
    res = gate_mod.gate(d)
    assert not res["promote"] and any("significant" in r for r in res["reasons"])
    d["by_category"]["exchange"] = {"n_tasks": 5, "delta": -0.4}
    assert gate_mod.gate(d)["regressed"]


def test_gate_records_changelog(tmp_path, monkeypatch):
    monkeypatch.setattr(gate_mod, "CHANGELOG", tmp_path / "CHANGELOG.md")
    d = _run_pair(tmp_path, {f"t{i}": [i < 10] for i in range(30)}, {f"t{i}": [i < 25] for i in range(30)})
    res = gate_mod.gate(d)
    gate_mod.record("results/a", "results/b", "better tool descriptions", res, d, {}, {})
    gate_mod.record("results/b", "results/c", "second change", res, d, {}, {})
    text = (tmp_path / "CHANGELOG.md").read_text()
    assert text.index("second change") < text.index("better tool descriptions")  # newest first


# ---------------------------------------------------------------- M6 dataset growth
def test_regression_task_add_dedupes_and_bumps(tmp_path, monkeypatch):
    tasks = tmp_path / "tasks.jsonl"
    src = [json.loads(line) for line in (ROOT / "evals" / "tasks.jsonl").read_text().splitlines()][:3]
    tasks.write_text("\n".join(json.dumps(t) for t in src) + "\n")
    monkeypatch.setattr(rt, "VERSION", tmp_path / "DATASET_VERSION")
    dup = {**src[0], "id": "dup_1", "split": "dev"}
    draft = tmp_path / "d.json"
    draft.write_text(json.dumps(dup))
    with pytest.raises(SystemExit, match="Too similar"):
        rt.add(str(draft), tasks)
    new = json.loads(json.dumps(dup))
    new["input"]["user_scenario"]["instructions"]["reason_for_call"] = "Completely different words about a lamp refund"
    new["input"]["user_scenario"]["instructions"]["task_instructions"] = "Be brief"
    new["input"]["user_scenario"]["instructions"]["known_info"] = "unknown"
    draft.write_text(json.dumps(new))
    assert rt.add(str(draft), tasks) == "v2"
    assert len(tasks.read_text().splitlines()) == 4
    holdout = {**new, "id": "h_1", "split": "holdout"}
    draft.write_text(json.dumps(holdout))
    with pytest.raises(SystemExit, match="dev split"):
        rt.add(str(draft), tasks)


# ---------------------------------------------------------------- exemplars + prompts
def test_exemplars_dev_only_and_retrieval(tmp_path):
    rs = _with_traj(_fake_results({"t1": [True], "t2": [True], "t3": [False]}))
    rs[1]["split"] = "holdout"
    run = _write_run(tmp_path / "run", rs)
    n = build(str(run), str(tmp_path / "ex.jsonl"))
    assert n == 1  # t2 is holdout, t3 failed
    store = ExemplarStore.load(tmp_path / "ex.jsonl")
    assert store.search("I want to return an item", k=2)
    assert not store.search("I want to return an item", k=2, exclude_task="t1")


def test_prompt_registry_and_overrides(tmp_path, monkeypatch):
    spec = load_prompt("agent", "v1")
    assert spec.version == "v1" and "{policy}" in spec.template
    spec.tool_descriptions = {"calculate": "NEW"}
    schemas = spec.tool_schemas(TOOL_SCHEMAS)
    assert next(t for t in schemas if t["function"]["name"] == "calculate")["function"]["description"] == "NEW"
    assert next(t for t in TOOL_SCHEMAS if t["function"]["name"] == "calculate")["function"]["description"] != "NEW"
    with pytest.raises(FileNotFoundError):
        load_prompt("agent", "v999")


def test_agent_uses_prompt_and_exemplars(tmp_path):
    ex = tmp_path / "ex.jsonl"
    ex.write_text(json.dumps({"task_id": "other", "request": "return my keyboard", "tool_sequence": ["a", "b"]}) + "\n")
    spec = load_prompt("agent", "v1")
    spec.exemplars = str(ex)  # absolute path works with Path / abs
    seen = {}

    def fake(**kw):
        seen.update(kw)
        return LLMResponse(content="hello")
    db = RetailDB.from_json(ROOT / "data" / "retail" / "db.json")
    agent = Agent(AgentConfig(), load_policy(), RetailTools(db), model_fn=fake, spec=spec, task_id="t")
    agent.respond("I want to return my keyboard", [])
    assert seen["model"] == spec.model
    assert "<examples>" in seen["messages"][0]["content"] and "a -> b" in seen["messages"][0]["content"]


def test_gate_regression_only_mode(tmp_path):
    same = {f"t{i}": [i < 20] for i in range(30)}
    d = _run_pair(tmp_path, same, same)
    assert gate_mod.gate(d, regression_only=True)["promote"]
    assert not gate_mod.gate(d)["promote"]  # no improvement -> not promotable as a change
    worse = _run_pair(tmp_path / "w", same, {f"t{i}": [i < 15] for i in range(30)})
    assert not gate_mod.gate(worse, regression_only=True)["promote"]
