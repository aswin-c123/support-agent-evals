"""Print one trial's full trajectory and grades.

    python -m evals.show results/<run> retail_12 0
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from evals.judge_validation import _render_trial
    from evals.report import load_results

    run_dir, task_id = argv[0], argv[1]
    trial = int(argv[2]) if len(argv) > 2 else 0
    for r in load_results(run_dir):
        if r["task_id"] == task_id and r["trial"] == trial:
            print(_render_trial(r))
            print("\nGrades:")
            print(json.dumps(r["grades"], indent=2))
            return 0
    print(f"No trial {task_id}:{trial} in {run_dir}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
