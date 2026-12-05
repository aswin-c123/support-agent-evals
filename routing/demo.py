"""Demo (Project 03, M5): send mixed prompts through model="auto" and compare with always-best.

    python -m routing.demo            # offline replay on holdout prompts using the matrix outcomes
    python -m routing.demo --n 50 --preset auto:cheap

Offline: quality and cost come from the routing matrix (what each model actually did on
that task), so the demo makes no model calls.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT))
    from routing.matrix import MATRIX, aggregate, load_matrix
    from routing.serve import route_request

    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--preset", default="auto")
    a = p.parse_args(argv)
    prompts, _ = aggregate(load_matrix(MATRIX))
    test = [p for p in prompts.values() if p["split"] == "holdout"][: a.n]
    if not test:
        print("No holdout prompts in the matrix.")
        return 1
    models = sorted({m for p in test for m in p["models"]})
    best = max(models, key=lambda m: sum(p["models"].get(m, {}).get("p_correct", 0) for p in test))
    q = c = qb = cb = 0.0
    mix = Counter()
    for pr in test:
        d = route_request(pr["text"], a.preset)
        m = d["chosen_model"] if d["chosen_model"] in pr["models"] else best
        mix[m] += 1
        print(f"{m:<34} {pr['type']:<14} {pr['text'][:70]!r}")
        q += pr["models"][m]["p_correct"]
        c += pr["models"][m]["cost"]
        qb += pr["models"][best]["p_correct"]
        cb += pr["models"][best]["cost"]
    n = len(test)
    print(f"\nRouted ({a.preset}): quality {q / n:.1%}, total cost ${c:.4f}")
    print(f"Always-best ({best}): quality {qb / n:.1%}, total cost ${cb:.4f}")
    print("Mix: " + ", ".join(f"{k}: {v}" for k, v in mix.most_common()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
