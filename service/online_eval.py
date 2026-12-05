"""Online evals (M7): grade a sample of finished live sessions with reference-free graders.

No ground truth exists for live traffic, so only checks that need none run here:
- hallucination: fabricated entities and fabricated actions (deterministic)
- policy: rules R1-R7 (deterministic)
- loops: repeated identical tool calls or hitting the step limit
- tool errors: share of tool calls that returned an error
Failing sessions go to a review queue (labels/review_queue.jsonl). From there they are
triaged with the failure taxonomy and turned into regression tasks (evals/regression_tasks.py).
"""

from __future__ import annotations

import json
import os
import random
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUEUE = Path(os.environ.get("REVIEW_QUEUE", ROOT / "labels" / "review_queue.jsonl"))
SAMPLE_RATE = float(os.environ.get("ONLINE_EVAL_SAMPLE_RATE", 0.2))
TOOL_ERROR_THRESHOLD = 0.5
_lock = threading.Lock()

_NO_REFERENCE = {"id": "live", "expected": {"actions": [], "communicate_info": []}}


def grade_live(traj: list[dict]) -> dict:
    from evals.hallucination import grade_hallucination
    from evals.trajectory_graders import grade_efficiency, grade_policy

    calls = [m for m in traj if m["role"] == "tool"]
    tool_err = sum(bool(m.get("error")) for m in calls) / len(calls) if calls else 0.0
    eff = grade_efficiency(_NO_REFERENCE, traj)
    return {
        "hallucination": grade_hallucination(traj),
        "policy": grade_policy(_NO_REFERENCE, traj),
        "loops": {"pass": not eff["looped"], "repeated_calls": eff["repeated_calls"]},
        "tool_errors": {"pass": tool_err < TOOL_ERROR_THRESHOLD, "rate": round(tool_err, 3)},
    }


def maybe_grade(session_id: str, prompt_version: str, model: str, traj: list[dict],
                rate: float | None = None, rng: random.Random | None = None) -> dict | None:
    """Grade the session with probability `rate`; queue it for review if any grader fails."""
    from service import metrics

    rate = SAMPLE_RATE if rate is None else rate
    if (rng or random).random() >= rate:
        return None
    grades = grade_live(traj)
    metrics.ONLINE_GRADED.labels(prompt_version).inc()
    failed = [name for name, g in grades.items() if not g["pass"]]
    for name in failed:
        metrics.ONLINE_FAILED.labels(prompt_version, name).inc()
    if failed:
        with _lock:
            QUEUE.parent.mkdir(parents=True, exist_ok=True)
            with QUEUE.open("a") as f:
                f.write(json.dumps({"ts": time.time(), "session_id": session_id, "prompt_version": prompt_version,
                                    "model": model, "failed": failed, "grades": grades, "trajectory": traj}) + "\n")
    return {"failed": failed, "grades": grades}
