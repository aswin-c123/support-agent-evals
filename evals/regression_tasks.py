"""Grow the dataset from new failure modes (M6 step 3).

    python -m evals.regression_tasks draft results/<run> retail_12 0   # writes evals/drafts/<id>.json to edit
    python -m evals.regression_tasks add evals/drafts/<id>.json         # validate, dedupe, append, bump version

A draft copies the failed task's scenario and expected actions. Edit it so it targets
the failure mode (new scenario wording, different order, adversarial twist) and set
the correct reference actions. `add` then checks:
- the reference actions run cleanly on the database,
- it isn't a near-duplicate of an existing task (word-set Jaccard on the scenario >= 0.8),
- the split is dev (new tasks never go to the frozen holdout),
and bumps evals/DATASET_VERSION (v1 -> v2 ...).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "evals" / "tasks.jsonl"
DRAFTS = ROOT / "evals" / "drafts"
VERSION = ROOT / "evals" / "DATASET_VERSION"
DUP_THRESHOLD = 0.8


def _words(task: dict) -> set[str]:
    ins = task["input"]["user_scenario"].get("instructions") or {}
    text = " ".join(str(ins.get(k) or "") for k in ("reason_for_call", "known_info", "task_instructions"))
    return set(re.findall(r"[a-z0-9#]+", text.lower()))


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


def nearest_duplicate(task: dict, tasks: list[dict]) -> tuple[str | None, float]:
    w = _words(task)
    best = (None, 0.0)
    for t in tasks:
        s = jaccard(w, _words(t))
        if s > best[1]:
            best = (t["id"], s)
    return best


def bump_version() -> str:
    cur = VERSION.read_text().strip() if VERSION.exists() else "v1"
    new = f"v{int(cur.lstrip('v')) + 1}"
    VERSION.write_text(new + "\n")
    return new


def draft(run_dir: str, task_id: str, trial: int) -> Path:
    from evals.report import load_results
    from evals.run import load_tasks
    task = next(t for t in load_tasks() if t["id"] == task_id)
    if task["split"] != "dev":
        raise SystemExit("Refusing to draft from a holdout task (leakage rule).")
    r = next(r for r in load_results(run_dir) if r["task_id"] == task_id and r["trial"] == trial)
    existing = {t["id"] for t in load_tasks()}
    n = 1
    while f"{task_id}_reg{n}" in existing or (DRAFTS / f"{task_id}_reg{n}.json").exists():
        n += 1
    new = {**task, "id": f"{task_id}_reg{n}", "split": "dev", "source": f"regression from {Path(run_dir).name}/{task_id}:{trial}",
           "tags": {**task["tags"], "regression": True, "failure_category": None},
           "_failure_summary": {k: v for k, v in r["grades"].items() if isinstance(v, dict) and not v.get("pass", True)}}
    DRAFTS.mkdir(parents=True, exist_ok=True)
    path = DRAFTS / f"{new['id']}.json"
    path.write_text(json.dumps(new, indent=2))
    print(f"Draft written to {path}. Edit the scenario/expected actions, then run `add`.")
    return path


def add(draft_path: str, tasks_path: Path = TASKS) -> str:
    from support_agent.db import RetailDB
    from support_agent.tools import RetailTools, WRITE_TOOLS

    raw = Path(draft_path).read_text()
    task = json.loads(raw)
    if "_todo" in task or '"EDIT' in raw:
        raise SystemExit("Draft still has EDIT placeholders or a _todo note; finish editing it first.")
    if not task["expected"]["actions"] and not task["expected"].get("communicate_info"):
        print("Warning: no reference actions; the task will only pass if the agent changes nothing.")
    task.pop("_failure_summary", None)
    if task.get("split") != "dev":
        raise SystemExit("New tasks must be in the dev split.")
    tasks = [json.loads(line) for line in tasks_path.read_text().splitlines() if line.strip()]
    if any(t["id"] == task["id"] for t in tasks):
        raise SystemExit(f"Task id {task['id']} already exists.")
    dup, score = nearest_duplicate(task, tasks)
    if score >= DUP_THRESHOLD:
        raise SystemExit(f"Too similar to {dup} (Jaccard {score:.2f}). Change the scenario to target the new failure mode.")
    tools = RetailTools(RetailDB.from_json(ROOT / "data" / "retail" / "db.json"))
    for a in task["expected"]["actions"]:
        out, err = tools.call(a["name"], a["arguments"])
        if err and a["name"] in WRITE_TOOLS:
            raise SystemExit(f"Reference action {a['name']} fails: {out}")
    with tasks_path.open("a") as f:
        f.write(json.dumps(task) + "\n")
    version = bump_version()
    print(f"Added {task['id']} (nearest existing {dup}, Jaccard {score:.2f}). Dataset is now {version}.")
    return version


def main(argv: list[str]) -> int:
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT))
    if not argv or argv[0] not in ("draft", "add"):
        print(__doc__)
        return 2
    if argv[0] == "draft":
        draft(argv[1], argv[2], int(argv[3]) if len(argv) > 3 else 0)
    else:
        add(argv[1])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
