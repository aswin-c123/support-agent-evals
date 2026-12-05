"""Offline tests: no API key or network needed.

They check the tools, the graders and the runner with scripted "models":
- an oracle agent that makes exactly the reference tool calls must pass every task;
- an agent that does nothing must fail every task that needs a database change.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from evals.graders import expected_state_hash, set_base_db  # noqa: E402
from evals.run import DATA, load_tasks, run_trial, summarize  # noqa: E402
from support_agent.db import RetailDB  # noqa: E402
from support_agent.llm import LLMResponse  # noqa: E402
from support_agent.tools import WRITE_TOOLS, RetailTools  # noqa: E402

CFG = {"agent_model": "fake", "user_model": "fake", "temperature": 0.0, "user_temperature": 0.0, "max_turns": 5}


@pytest.fixture(scope="module")
def base_db():
    db = RetailDB.from_json(DATA / "db.json")
    set_base_db(db)
    return db


@pytest.fixture(scope="module")
def tasks():
    return load_tasks()


def test_task_file_shape(tasks):
    assert len(tasks) >= 50
    holdout = [t for t in tasks if t["split"] == "holdout"]
    assert len(holdout) / len(tasks) >= 0.30
    for t in tasks:
        assert {"id", "input", "expected", "tags", "split"} <= t.keys()
        assert t["tags"]["category"] and t["tags"]["difficulty"]


def test_reference_write_actions_mostly_succeed(base_db, tasks):
    # Two tau2 tasks (64, 105) expect a write that the tools reject; everything else must apply.
    failures = []
    for t in tasks:
        tools = RetailTools(base_db.clone())
        for a in t["expected"]["actions"]:
            out, err = tools.call(a["name"], a["arguments"])
            if err and a["name"] in WRITE_TOOLS:
                failures.append(t["id"])
    assert sorted(failures) == ["retail_105", "retail_64"]


def test_clone_isolates_state(base_db):
    db = base_db.clone()
    before = base_db.state_hash()
    RetailTools(db).modify_user_address("noah_brown_6181", "1 A St", "", "X", "CA", "USA", "00000")
    assert base_db.state_hash() == before
    assert db.state_hash() != before


def test_tool_errors_are_returned_not_raised(base_db):
    tools = RetailTools(base_db.clone())
    out, err = tools.call("get_order_details", {"order_id": "#W0000000"})
    assert err and "not found" in out
    out, err = tools.call("cancel_pending_order", {"order_id": "#W2611340", "reason": "because"})
    assert err
    out, err = tools.call("no_such_tool", {})
    assert err
    out, err = tools.call("get_order_details", {"wrong_arg": 1})
    assert err


def _oracle_agent(task):
    """Scripted agent: emits each reference action as a tool call, then the info to communicate."""
    queue = [dict(a) for a in task["expected"]["actions"]]
    info = " ".join(str(x) for x in task["expected"]["communicate_info"])

    def fn(**_):
        if queue:
            a = queue.pop(0)
            return LLMResponse(content=None, tool_calls=[{"id": f"c{len(queue)}", "name": a["name"],
                                                          "arguments": a["arguments"]}])
        return LLMResponse(content=f"All done. {info}")
    return fn


def _scripted_user():
    said = []

    def fn(**_):
        said.append(1)
        return LLMResponse(content="I need help with my order." if len(said) == 1 else "###STOP###")
    return fn


def _idle_agent(**_):
    return LLMResponse(content="Sorry, I can't help with that.")


def test_oracle_agent_passes_every_task(base_db, tasks):
    results = [run_trial(t, 0, base_db, CFG, agent_fn=_oracle_agent(t), user_fn=_scripted_user()) for t in tasks]
    failed = [r["task_id"] for r in results if not r["success"]]
    assert not failed, failed
    assert summarize(results)["success_rate"] == 1.0


def test_idle_agent_fails_write_tasks(base_db, tasks):
    write_tasks = [t for t in tasks if any(a["name"] in WRITE_TOOLS for a in t["expected"]["actions"])]
    assert write_tasks
    for t in write_tasks[:20]:
        r = run_trial(t, 0, base_db, CFG, agent_fn=_idle_agent, user_fn=_scripted_user())
        assert not r["success"], t["id"]
        assert not r["grades"]["db_state"]["pass"]


def test_expected_state_differs_from_initial_for_write_tasks(base_db, tasks):
    initial = base_db.state_hash()
    for t in tasks:
        has_write = any(a["name"] in WRITE_TOOLS for a in t["expected"]["actions"])
        if t["id"] in ("retail_64", "retail_105"):
            continue
        assert (expected_state_hash(t) != initial) == has_write, t["id"]
