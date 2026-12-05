"""Reports for eval runs.

    python -m evals.report results/<run>               # write results/<run>/report.md (+ report.json)
    python -m evals.report diff results/<a> results/<b>  # paired comparison, per category
    python -m evals.report flip results/<a> results/<b>  # noise floor between identical runs
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

from evals.stats import (bootstrap_ci, flip_rate, mean_pass_k, paired_compare, per_task_counts,
                         task_success_rates)


def load_results(run_dir: str | Path) -> list[dict]:
    """Full trajectories if present, else the committed compact outcomes (no transcripts)."""
    path = Path(run_dir) / "trajectories.jsonl"
    if not path.exists():
        path = Path(run_dir) / "outcomes.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for r in rows:
        r.setdefault("trajectory", [])
    return rows


def _rate(rs: list[dict], key) -> float | None:
    vals = [key(r) for r in rs]
    vals = [v for v in vals if v is not None]
    return round(sum(map(bool, vals)) / len(vals), 4) if vals else None


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def _p95(xs: list[float]) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(0.95 * len(xs)))]


def build_report(results: list[dict]) -> dict:
    ok = [r for r in results if r.get("status") != "error"]
    counts = per_task_counts(ok)
    max_n = min((n for n, _ in counts.values()), default=0)
    mean, lo, hi = bootstrap_ci(task_success_rates(ok))
    g = lambda r: r["grades"]  # noqa: E731

    def group(dim):
        out = defaultdict(list)
        for r in ok:
            key = r["tags"][dim] if dim in r["tags"] else r.get(dim)
            out[str(key)].append(r)
        return {k: {"n_trials": len(v), "success_rate": _rate(v, lambda r: r["success"]),
                    "ci95": bootstrap_ci(task_success_rates(v))[1:]} for k, v in sorted(out.items())}

    rules = defaultdict(int)
    for r in ok:
        for rule in g(r).get("policy", {}).get("rules_broken", []):
            rules[rule] += 1

    successes = sum(r["success"] for r in ok)
    total_cost = sum(r["metrics"]["cost"] for r in ok)
    judged = [r for r in ok if "judge_claims" in g(r) and g(r)["judge_claims"].get("pass") is not None]
    n_claims = sum(g(r)["judge_claims"]["n_claims"] for r in judged)
    n_uns = sum(g(r)["judge_claims"]["n_unsupported"] + g(r)["judge_claims"]["n_contradicted"] for r in judged)

    return {
        "config": results[0].get("config") if results else None,
        "n_trials": len(ok), "n_tasks": len(counts), "infra_errors": len(results) - len(ok),
        "success_rate": round(mean, 4) if ok else None, "success_ci95": (round(lo, 4), round(hi, 4)) if ok else None,
        "pass_hat_k": {k: mean_pass_k(counts, k) for k in range(1, max_n + 1)},
        "pass_at_k": {k: mean_pass_k(counts, k, hat=False) for k in range(1, max_n + 1)},
        "by_split": group("split"), "by_category": group("category"), "by_difficulty": group("difficulty"),
        "graders": {
            name: _rate(ok, lambda r, n=name: g(r).get(n, {}).get("pass"))
            for name in ("db_state", "communicate_info", "tool_selection", "arguments", "policy",
                         "efficiency", "hallucination", "judge_claims", "judge_refusal")
        },
        "policy_violation_rate": _rate(ok, lambda r: not g(r)["policy"]["pass"]) if ok and "policy" in g(ok[0]) else None,
        "policy_rules_broken": dict(sorted(rules.items())),
        "tool_precision": _avg(ok, lambda r: g(r).get("tool_selection", {}).get("precision")),
        "tool_recall": _avg(ok, lambda r: g(r).get("tool_selection", {}).get("recall")),
        "schema_valid_rate": _avg(ok, lambda r: g(r).get("arguments", {}).get("schema_valid_rate")),
        "step_ratio": _avg(ok, lambda r: g(r).get("efficiency", {}).get("step_ratio")),
        "loop_rate": _rate(ok, lambda r: g(r).get("efficiency", {}).get("looped")),
        "fabricated_entity_rate": _rate(ok, lambda r: g(r).get("hallucination", {}).get("n_fabricated_entities")),
        "fabricated_action_rate": _rate(ok, lambda r: g(r).get("hallucination", {}).get("n_fabricated_actions")),
        "hallucination_rate_judge": _rate(judged, lambda r: not g(r)["judge_claims"]["pass"]) if judged else None,
        "claim_unsupported_rate_judge": round(n_uns / n_claims, 4) if n_claims else None,
        "total_cost": round(total_cost, 4),
        "cost_per_success": round(total_cost / successes, 4) if successes else None,
        "latency_p50_s": _p50([r["metrics"]["latency_s"] for r in ok]),
        "latency_p95_s": _p95([r["metrics"]["latency_s"] for r in ok]),
    }


def _avg(rs, key):
    vals = [key(r) for r in rs]
    vals = [v for v in vals if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def _p50(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2] if xs else None


def render_markdown(rep: dict, title: str = "Eval report") -> str:
    lo, hi = rep["success_ci95"] or (None, None)
    lines = [f"# {title}", ""]
    if rep.get("config"):
        c = rep["config"]
        lines += [f"Agent `{c.get('agent_model')}`, user `{c.get('user_model')}`, prompt `{c.get('prompt_version')}`, "
                  f"split `{c.get('split')}`, trials/task {c.get('trials')}.", ""]
    lines += [
        f"**Success: {_pct(rep['success_rate'])}** (95% CI {_pct(lo)}–{_pct(hi)}, bootstrap over tasks), "
        f"{rep['n_trials']} trials on {rep['n_tasks']} tasks, {rep['infra_errors']} infra errors excluded.", "",
        "| k | pass^k | pass@k |", "|---|---|---|",
    ]
    for k in rep["pass_hat_k"]:
        lines.append(f"| {k} | {_pct(rep['pass_hat_k'][k])} | {_pct(rep['pass_at_k'][k])} |")
    for dim in ("by_split", "by_category", "by_difficulty"):
        lines += ["", f"### {dim.replace('by_', 'By ')}", "", "| group | trials | success | 95% CI |", "|---|---|---|---|"]
        for k, v in rep[dim].items():
            ci = v["ci95"]
            lines.append(f"| {k} | {v['n_trials']} | {_pct(v['success_rate'])} | {_pct(ci[0])}–{_pct(ci[1])} |")
    lines += ["", "### Graders (pass rate)", "", "| grader | pass |", "|---|---|"]
    lines += [f"| {k} | {_pct(v)} |" for k, v in rep["graders"].items() if v is not None]
    lines += ["", "### Diagnostics", "", "| metric | value |", "|---|---|"]
    for k in ("policy_violation_rate", "fabricated_entity_rate", "fabricated_action_rate",
              "hallucination_rate_judge", "claim_unsupported_rate_judge", "loop_rate"):
        lines.append(f"| {k} | {_pct(rep[k])} |")
    for k in ("tool_precision", "tool_recall", "schema_valid_rate", "step_ratio", "total_cost",
              "cost_per_success", "latency_p50_s", "latency_p95_s"):
        lines.append(f"| {k} | {rep[k]} |")
    if rep["policy_rules_broken"]:
        lines += ["", "Policy rules broken (trials): " + ", ".join(f"{k}: {v}" for k, v in rep["policy_rules_broken"].items())]
    return "\n".join(lines) + "\n"


def write_report(run_dir: str | Path) -> dict:
    run_dir = Path(run_dir)
    results = load_results(run_dir)
    summary_path = run_dir / "summary.json"
    rep = build_report(results)
    if summary_path.exists():
        rep["config"] = json.loads(summary_path.read_text()).get("config")
    (run_dir / "report.json").write_text(json.dumps(rep, indent=2))
    (run_dir / "report.md").write_text(render_markdown(rep, f"Eval report: {run_dir.name}"))
    return rep


def diff_runs(a_dir: str | Path, b_dir: str | Path) -> dict:
    a, b = load_results(a_dir), load_results(b_dir)
    out = {"overall": paired_compare(a, b), "by_category": {}}
    cats = sorted({r["tags"]["category"] for r in a} & {r["tags"]["category"] for r in b})
    for c in cats:
        out["by_category"][c] = paired_compare([r for r in a if r["tags"]["category"] == c],
                                               [r for r in b if r["tags"]["category"] == c])
    for split in ("dev", "holdout"):
        out[split] = paired_compare([r for r in a if r["split"] == split], [r for r in b if r["split"] == split])
    return out


def render_diff(d: dict, a_name: str, b_name: str) -> str:
    lines = [f"# Diff: {a_name} → {b_name}", "", "| slice | tasks | A | B | Δ | Δ 95% CI | McNemar p |",
             "|---|---|---|---|---|---|---|"]

    def row(name, x):
        if not x.get("n_tasks"):
            return
        lo, hi = x["delta_ci95"]
        lines.append(f"| {name} | {x['n_tasks']} | {_pct(x['a_rate'])} | {_pct(x['b_rate'])} | "
                     f"{x['delta']:+.1%} | {lo:+.1%}…{hi:+.1%} | {x['mcnemar_p']:.3f} |")
    row("overall", d["overall"])
    row("dev", d["dev"])
    row("holdout", d["holdout"])
    for c, x in d["by_category"].items():
        row(f"cat:{c}", x)
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    if argv[0] == "diff":
        d = diff_runs(argv[1], argv[2])
        print(render_diff(d, Path(argv[1]).name, Path(argv[2]).name))
        return 0
    if argv[0] == "flip":
        print(json.dumps(flip_rate(load_results(argv[1]), load_results(argv[2])), indent=2))
        return 0
    rep = write_report(argv[0])
    print(render_markdown(rep, f"Eval report: {Path(argv[0]).name}"))
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    raise SystemExit(main(sys.argv[1:]))
