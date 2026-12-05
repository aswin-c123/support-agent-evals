"""Improvement gate (M6): promote a candidate only if it really is better.

    python -m evals.gate results/<baseline> results/<candidate> --change "tool descriptions v2"

Rules (all must hold):
1. Significant overall: McNemar p < --alpha, or the paired-bootstrap 95% CI of the
   success delta (all shared tasks) is above zero.
2. The improvement is bigger than the noise floor: delta >= --min-delta (set it from
   the flip rate of two identical runs; see `python -m evals.report flip`).
3. Holdout doesn't get worse: holdout delta >= 0.
4. No category regresses by more than --max-regression (categories with < 3 tasks skipped).

Exit code 0 = promote, 1 = reject. With --record, appends an entry to CHANGELOG.md either way.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHANGELOG = ROOT / "CHANGELOG.md"
DATASET_VERSION = ROOT / "evals" / "DATASET_VERSION"


def gate(diff: dict, alpha: float = 0.05, min_delta: float = 0.03, max_regression: float = 0.10,
         regression_only: bool = False, max_drop: float = 0.02) -> dict:
    """regression_only=True is the CI mode: pass unless success drops by more than max_drop."""
    o, h = diff["overall"], diff.get("holdout", {})
    reasons = []
    if not o.get("n_tasks"):
        return {"promote": False, "reasons": ["no shared tasks between runs"]}
    if regression_only:
        if o["delta"] < -max_drop:
            reasons.append(f"success dropped {o['delta']:+.3f} (limit -{max_drop:.3f})")
    else:
        significant = o["mcnemar_p"] < alpha or o["delta_ci95"][0] > 0
        if not significant:
            reasons.append(f"not significant (McNemar p={o['mcnemar_p']:.3f}, "
                           f"delta CI {o['delta_ci95'][0]:+.3f}…{o['delta_ci95'][1]:+.3f})")
        if o["delta"] < min_delta:
            reasons.append(f"delta {o['delta']:+.3f} below noise floor {min_delta:.3f}")
    if h.get("n_tasks") and h["delta"] < (-max_drop if regression_only else 0):
        reasons.append(f"holdout got worse ({h['delta']:+.3f})")
    elif not h.get("n_tasks"):
        reasons.append("no holdout results in both runs")
    regressed = {c: round(x["delta"], 3) for c, x in diff["by_category"].items()
                 if x.get("n_tasks", 0) >= 3 and x["delta"] < -max_regression}
    if regressed:
        reasons.append(f"categories regressed: {regressed}")
    return {"promote": not reasons, "reasons": reasons, "overall_delta": o["delta"],
            "holdout_delta": h.get("delta"), "regressed": regressed}


def dataset_version() -> str:
    return DATASET_VERSION.read_text().strip() if DATASET_VERSION.exists() else "v1"


def record(base: str, cand: str, change: str, result: dict, diff: dict, base_rep: dict, cand_rep: dict) -> None:
    def m(rep, k):
        v = rep.get(k)
        return "n/a" if v is None else (f"{v:.1%}" if isinstance(v, float) and v <= 1 else str(v))

    o = diff["overall"]
    entry = [
        f"## {date.today().isoformat()}: {change} — {'PROMOTED' if result['promote'] else 'REJECTED'}", "",
        f"- Runs: `{Path(base).name}` → `{Path(cand).name}`, dataset {dataset_version()}",
        f"- Success (shared tasks): {o['a_rate']:.1%} → {o['b_rate']:.1%} (Δ {o['delta']:+.1%}, "
        f"95% CI {o['delta_ci95'][0]:+.1%}…{o['delta_ci95'][1]:+.1%}, McNemar p={o['mcnemar_p']:.3f})",
        f"- Holdout Δ: {result['holdout_delta']:+.1%}" if result.get("holdout_delta") is not None else "- Holdout Δ: n/a",
        f"- Hallucination (fabricated entity): {m(base_rep, 'fabricated_entity_rate')} → {m(cand_rep, 'fabricated_entity_rate')}",
        f"- Policy violations: {m(base_rep, 'policy_violation_rate')} → {m(cand_rep, 'policy_violation_rate')}",
        f"- Cost per success: {m(base_rep, 'cost_per_success')} → {m(cand_rep, 'cost_per_success')}",
    ]
    if result["reasons"]:
        entry.append(f"- Rejected because: {'; '.join(result['reasons'])}")
    text = CHANGELOG.read_text() if CHANGELOG.exists() else "# Changelog\n\nOne entry per gated change (see `evals/gate.py`).\n"
    head, _, rest = text.partition("\n## ")
    text = head.rstrip() + "\n\n" + "\n".join(entry) + "\n" + (("\n## " + rest) if rest else "")
    CHANGELOG.write_text(text)


def main(argv=None) -> int:
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT))
    from evals.report import build_report, diff_runs, load_results, render_diff

    p = argparse.ArgumentParser()
    p.add_argument("baseline")
    p.add_argument("candidate")
    p.add_argument("--change", default="unnamed change")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--min-delta", type=float, default=0.03)
    p.add_argument("--max-regression", type=float, default=0.10)
    p.add_argument("--regression-only", action="store_true",
                   help="CI mode: fail only on a drop > --max-drop or on cost/latency regressions")
    p.add_argument("--max-drop", type=float, default=0.02)
    p.add_argument("--max-cost-increase", type=float, default=0.15)
    p.add_argument("--max-latency-increase", type=float, default=0.15)
    p.add_argument("--record", action="store_true", help="append the result to CHANGELOG.md")
    a = p.parse_args(argv)

    diff = diff_runs(a.baseline, a.candidate)
    result = gate(diff, a.alpha, a.min_delta, a.max_regression, a.regression_only, a.max_drop)
    base_rep, cand_rep = build_report(load_results(a.baseline)), build_report(load_results(a.candidate))
    for key, limit in (("cost_per_success", a.max_cost_increase), ("latency_p95_s", a.max_latency_increase)):
        b, c = base_rep.get(key), cand_rep.get(key)
        if b and c and c > b * (1 + limit):
            result["promote"] = False
            result["reasons"].append(f"{key} rose {c / b - 1:+.0%} (limit +{limit:.0%})")
    print(render_diff(diff, Path(a.baseline).name, Path(a.candidate).name))
    print(json.dumps(result, indent=2))
    if a.record:
        record(a.baseline, a.candidate, a.change, result, diff, base_rep, cand_rep)
    print("PROMOTE" if result["promote"] else "REJECT")
    return 0 if result["promote"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
