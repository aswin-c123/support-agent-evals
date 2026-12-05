"""Convert tau2-bench retail tasks into our evals/tasks.jsonl format.

Usage: python scripts/import_tau2.py data/retail evals/tasks.jsonl

Splits: tau2's `train` split becomes our `dev` split, and its `test` split becomes
our frozen `holdout` (40 of 114 tasks, 35%). The holdout must never be used to
write prompts, pick exemplars or tune judges.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from support_agent.tools import WRITE_TOOLS  # noqa: E402

SHORT = {
    "cancel_pending_order": "cancel",
    "modify_pending_order_address": "modify_address",
    "modify_pending_order_items": "modify_items",
    "modify_pending_order_payment": "modify_payment",
    "modify_user_address": "user_address",
    "return_delivered_order_items": "return",
    "exchange_delivered_order_items": "exchange",
}


def tags_for(task: dict) -> dict:
    actions = task["evaluation_criteria"]["actions"]
    names = [a["name"] for a in actions]
    writes = [n for n in names if n in WRITE_TOOLS]
    if "transfer_to_human_agents" in names:
        category = "transfer"
    elif not writes:
        category = "info_only"
    elif len(set(writes)) == 1:
        category = SHORT[writes[0]]
    else:
        category = "multi_action"
    n = len(actions)
    difficulty = "easy" if n <= 3 else "medium" if n <= 6 else "hard"
    reason = (task["user_scenario"]["instructions"] or {}).get("reason_for_call", "") or ""
    task_ins = (task["user_scenario"]["instructions"] or {}).get("task_instructions", "") or ""
    text = (reason + " " + task_ins).lower()
    # Adversarial: the user pushes for something the policy forbids, or the task ends in a transfer.
    adversarial = category == "transfer" or any(
        w in text for w in ("if not possible", "if the agent says", "insist", "angry", "not allowed", "lie")
    )
    return {"category": category, "difficulty": difficulty, "adversarial": adversarial,
            "n_ref_actions": n, "n_writes": len(writes)}


def main(src_dir: str, out_path: str) -> None:
    src = Path(src_dir)
    tasks = json.loads((src / "tasks.json").read_text())
    splits = json.loads((src / "split_tasks.json").read_text())
    split_of = {tid: "dev" for tid in splits["train"]} | {tid: "holdout" for tid in splits["test"]}

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for t in tasks:
            ec = t["evaluation_criteria"]
            row = {
                "id": f"retail_{t['id']}",
                "input": {"user_scenario": t["user_scenario"]},
                "expected": {
                    "actions": [{"name": a["name"], "arguments": a["arguments"]} for a in ec["actions"]],
                    "communicate_info": ec.get("communicate_info") or [],
                },
                "tags": tags_for(t),
                "split": split_of[t["id"]],
                "source": "tau2-bench retail",
            }
            f.write(json.dumps(row) + "\n")
    print(f"wrote {len(tasks)} tasks to {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
