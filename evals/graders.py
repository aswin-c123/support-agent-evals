"""Graders. M0 has the two outcome graders; trajectory graders, hallucination checks
and LLM judges come in later milestones.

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


def grade(task: dict, trajectory: list[dict], final_db: RetailDB) -> dict:
    results = {
        "db_state": grade_db_state(task, final_db),
        "communicate_info": grade_communicate_info(task, trajectory),
    }
    results["success"] = all(r["pass"] for r in results.values())
    return results
