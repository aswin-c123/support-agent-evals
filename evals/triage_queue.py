"""Close the loop: triage live sessions flagged by online evals (labels/review_queue.jsonl).

    python -m evals.triage_queue            # review each flagged session: note + taxonomy category,
                                            # optionally draft a regression task from it
    python -m evals.triage_queue --stats    # counts by grader and prompt version, nothing written

Labels go to labels/failures.jsonl with run="live", so `python -m evals.taxonomy summarize`
counts live and offline failures together. A drafted task lands in evals/drafts/live_<id>.json
with the customer's messages as the scenario; fill in the reference actions, then
`python -m evals.regression_tasks add <draft>` validates, dedupes and bumps the dataset version.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUEUE = Path(os.environ.get("REVIEW_QUEUE", ROOT / "labels" / "review_queue.jsonl"))
DRAFTS = ROOT / "evals" / "drafts"


def load_queue(path: Path | None = None) -> list[dict]:
    path = path or QUEUE
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def stats(rows: list[dict]) -> dict:
    return {"sessions": len(rows),
            "by_grader": dict(Counter(g for r in rows for g in r["failed"])),
            "by_prompt_version": dict(Counter(r["prompt_version"] for r in rows)),
            "by_model": dict(Counter(r.get("model") for r in rows))}


def draft_from_session(row: dict, drafts_dir: Path | None = None) -> Path:
    """A dev-split task skeleton from a live transcript. Reference actions must be filled in by hand."""
    drafts_dir = drafts_dir or DRAFTS
    customer = [m["content"] for m in row["trajectory"] if m["role"] == "user" and m.get("content")]
    task = {
        "id": f"live_{row['session_id'][:10]}",
        "input": {"user_scenario": {"persona": None, "instructions": {
            "reason_for_call": " ".join(customer)[:1500],
            "known_info": "EDIT: what the customer knows (name, zip, email, order ids)",
            "unknown_info": None,
            "task_instructions": "EDIT: how the customer behaves",
            "domain": "retail"}}},
        "expected": {"actions": [], "communicate_info": []},
        "tags": {"category": "EDIT", "difficulty": "EDIT", "adversarial": False, "regression": True,
                 "failure_category": None},
        "split": "dev",
        "source": f"live session {row['session_id']} ({row['prompt_version']}, flagged: {', '.join(row['failed'])})",
        "_failure_summary": {g: row["grades"][g] for g in row["failed"]},
        "_todo": "Fill expected.actions with the correct tool calls, fix tags, then remove this key "
                 "and run `python -m evals.regression_tasks add <this file>`.",
    }
    drafts_dir.mkdir(parents=True, exist_ok=True)
    path = drafts_dir / f"{task['id']}.json"
    path.write_text(json.dumps(task, indent=2))
    return path


def triage(inp=input, out=print, queue_path: Path | None = None) -> int:
    from evals import taxonomy
    from evals.judge_validation import _render_trial

    rows = load_queue(queue_path)
    done = {v["key"] for v in taxonomy.load_failure_labels().values() if v["run"] == "live"}
    todo = [r for r in rows if r["session_id"] not in done]
    cats = list(taxonomy.CATEGORIES)
    out(f"{len(todo)} flagged live sessions to triage.")
    taxonomy.FAILURES.parent.mkdir(parents=True, exist_ok=True)
    with taxonomy.FAILURES.open("a") as f:
        for i, row in enumerate(todo, 1):
            fake = {"task_id": row["session_id"][:10], "trial": 0, "success": None, "trajectory": row["trajectory"]}
            out(_render_trial(fake))
            out(f"Flagged by: {row['failed']}  (prompt {row['prompt_version']}, model {row.get('model')})")
            out("Categories: " + ", ".join(f"{j}={c}" for j, c in enumerate(cats)))
            note = inp(f"[{i}/{len(todo)}] What went wrong? (s = false alarm, q = quit) ").strip()
            if note.lower() == "q":
                break
            if note.lower() == "s":
                cat, note = "false_alarm", "grader flagged a session that was fine"
            else:
                ans = inp("category number or new name: ").strip()
                cat = cats[int(ans)] if ans.isdigit() and int(ans) < len(cats) else (ans or "misread_user")
            f.write(json.dumps({"run": "live", "key": row["session_id"], "category": cat, "note": note,
                                "source": "human", "tags": {"prompt_version": row["prompt_version"]}}) + "\n")
            if cat != "false_alarm" and inp("draft a regression task from it? [y/N] ").strip().lower() == "y":
                out(f"Draft: {draft_from_session(row)}")
    return 0


def main(argv=None) -> int:
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT))
    p = argparse.ArgumentParser()
    p.add_argument("--stats", action="store_true")
    a = p.parse_args(argv)
    if a.stats:
        print(json.dumps(stats(load_queue()), indent=2))
        return 0
    return triage()


if __name__ == "__main__":
    raise SystemExit(main())
