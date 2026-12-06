"""Charts for one or more eval runs, for the README.

    python -m evals.plot results/vllm-qwen3b results/gemini-flash --out docs/images/eval-results.png

Left: success rate per run with a 95% bootstrap CI over tasks (n shown under each bar).
Right: per-grader pass rate per run (DB state, policy rules, no fabrication, ...), so you can
see *why* a run fails, not just that it does. Reads outcomes.jsonl (committed, no transcripts).
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def load_outcomes(run: Path) -> list[dict]:
    rows = [json.loads(line) for line in (run / "outcomes.jsonl").read_text().splitlines() if line.strip()]
    return [r for r in rows if r.get("status") != "error"]  # infra errors aren't agent failures


def bootstrap_ci(rows: list[dict], n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean success with a percentile CI, resampling tasks (trials of one task stay together)."""
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task_id"]].append(1.0 if r["success"] else 0.0)
    tasks = [sum(v) / len(v) for v in by_task.values()]
    if not tasks:
        return 0.0, 0.0, 0.0
    mean = sum(tasks) / len(tasks)
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(tasks) for _ in tasks) / len(tasks) for _ in range(n_boot))
    return mean, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]


def grader_pass_rates(rows: list[dict]) -> dict[str, float]:
    counts = defaultdict(lambda: [0, 0])
    for r in rows:
        for name, g in (r.get("grades") or {}).items():
            if isinstance(g, dict) and isinstance(g.get("pass"), bool):
                counts[name][0] += g["pass"]
                counts[name][1] += 1
    return {k: p / n for k, (p, n) in sorted(counts.items()) if n}


def label(run: Path) -> str:
    try:
        cfg = json.loads((run / "summary.json").read_text())["config"]
        return f"{run.name}\n{cfg.get('agent_model', '').split('/')[-1]}"
    except Exception:  # noqa: BLE001
        return run.name


def plot(runs: list[Path], out: Path) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = {r: load_outcomes(r) for r in runs}
    stats = {r: bootstrap_ci(rows) for r, rows in data.items()}
    graders = {r: grader_pass_rates(rows) for r, rows in data.items()}
    names = sorted({g for gs in graders.values() for g in gs})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1, 1.6]})
    xs = range(len(runs))
    means = [stats[r][0] for r in runs]
    err = [[stats[r][0] - stats[r][1] for r in runs], [stats[r][2] - stats[r][0] for r in runs]]
    ax1.bar(xs, means, yerr=err, capsize=6, color="#4C78A8")
    ax1.set_xticks(list(xs), [f"{label(r)}\nn={len({x['task_id'] for x in data[r]})} tasks" for r in runs],
                   fontsize=8)
    ax1.set_ylim(0, 1)
    ax1.set_ylabel("task success (pass^1)")
    ax1.set_title("Success rate, 95% bootstrap CI")
    for x, m in zip(xs, means):
        ax1.text(x, min(m + 0.04, 0.95), f"{m:.0%}", ha="center", fontsize=9)

    width = 0.8 / max(len(runs), 1)
    for i, r in enumerate(runs):
        ax2.bar([j + i * width for j in range(len(names))], [graders[r].get(n, 0) for n in names], width,
                label=r.name)
    ax2.set_xticks([j + width * (len(runs) - 1) / 2 for j in range(len(names))], names, rotation=30, ha="right",
                   fontsize=8)
    ax2.set_ylim(0, 1.05)
    ax2.set_title("Pass rate by grader")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    return {str(r): {"success": stats[r], "graders": graders[r]} for r in runs}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=Path("docs/images/eval-results.png"))
    a = p.parse_args(argv)
    for run, s in plot(a.runs, a.out).items():
        m, lo, hi = s["success"]
        print(f"{run}: success {m:.0%} [{lo:.0%}, {hi:.0%}]")
    print(f"Wrote {a.out}")


if __name__ == "__main__":
    main()
