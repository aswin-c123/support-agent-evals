"""Outcome graders, plus `grade()` which runs every grader for a trial.

- db_state: replay the task's reference actions on a clean DB and compare the final
  state hash with the agent's final DB state (the tau-bench method).
- communicate_info: every required value (e.g. a total) appears in the agent's messages.
"""

from __future__ import annotations

import json
from functools import lru_cache

from support_agent.db import RetailDB
from support_agent.tools import WRITE_TOOLS, RetailTools

_BASE_DB: RetailDB | None = None


def set_base_db(db: RetailDB) -> None:
    global _BASE_DB
    _BASE_DB = db
    _expected_hash.cache_clear()


@lru_cache(maxsize=None)
def _expected_hash(actions_json: str) -> str:
    assert _BASE_DB is not None, "call set_base_db first"
    db = _BASE_DB.clone()
    tools = RetailTools(db)
    for action in json.loads(actions_json):
        if action["name"] in WRITE_TOOLS:
            # Like tau2-bench, a reference action that errors leaves the DB unchanged.
            # A few tasks expect exactly that (e.g. an exchange the policy forbids).
            tools.call(action["name"], action["arguments"])
    return db.state_hash()


def expected_state_hash(task: dict) -> str:
    return _expected_hash(json.dumps(task["expected"]["actions"], sort_keys=True))


def grade_db_state(task: dict, final_db: RetailDB) -> dict:
    expected = expected_state_hash(task)
    actual = final_db.state_hash()
    return {"pass": expected == actual, "expected_hash": expected[:12], "actual_hash": actual[:12]}


def grade_communicate_info(task: dict, trajectory: list[dict]) -> dict:
    required = task["expected"].get("communicate_info") or []
    said = " ".join((m.get("content") or "") for m in trajectory if m["role"] == "assistant").lower().replace(",", "")
    missing = [s for s in required if str(s).lower().replace(",", "") not in said]
    return {"pass": not missing, "missing": missing}


OUTCOME_GRADERS = ("db_state", "communicate_info")


def grade(task: dict, trajectory: list[dict], final_db: RetailDB, judges: tuple[str, ...] = (),
          judge_fn=None) -> dict:
    """All graders for one trial. `success` is outcome-only; the rest is diagnostics."""
    from evals.hallucination import grade_hallucination
    from evals.trajectory_graders import grade_trajectory

    results = {
        "db_state": grade_db_state(task, final_db),
        "communicate_info": grade_communicate_info(task, trajectory),
    }
    results["success"] = all(results[g]["pass"] for g in OUTCOME_GRADERS)
    results.update(grade_trajectory(task, trajectory))
    results["hallucination"] = grade_hallucination(trajectory)
    if judges:
        from evals.judges import JUDGES
        kwargs = {"model_fn": judge_fn} if judge_fn else {}
        for name in judges:
            results[f"judge_{name}"] = JUDGES[name](trajectory, cache_tag=task["id"], **kwargs)
    return results
