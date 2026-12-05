"""Statistics for eval results: pass^k, pass@k, bootstrap CIs over tasks, McNemar, flip rate.

Pure Python (no numpy/scipy) so it runs anywhere, including CI.
"""

from __future__ import annotations

import random
from collections import defaultdict
from math import comb
from typing import Iterable


def pass_hat_k(n: int, c: int, k: int) -> float:
    """P(all k sampled trials succeed). tau-bench's pass^k."""
    if k > n:
        raise ValueError(f"k={k} > n={n}")
    return comb(c, k) / comb(n, k)


def pass_at_k(n: int, c: int, k: int) -> float:
    """P(at least one of k sampled trials succeeds)."""
    if k > n:
        raise ValueError(f"k={k} > n={n}")
    return 1 - comb(n - c, k) / comb(n, k)


def per_task_counts(results: Iterable[dict]) -> dict[str, tuple[int, int]]:
    """task_id -> (n_trials, n_successes), ignoring infra errors."""
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in results:
        if r.get("status") == "error":
            continue
        counts[r["task_id"]][0] += 1
        counts[r["task_id"]][1] += int(bool(r["success"]))
    return {t: (n, c) for t, (n, c) in counts.items()}


def mean_pass_k(counts: dict[str, tuple[int, int]], k: int, hat: bool = True) -> float | None:
    fn = pass_hat_k if hat else pass_at_k
    vals = [fn(n, c, k) for n, c in counts.values() if n >= k]
    return sum(vals) / len(vals) if vals else None


def bootstrap_ci(task_scores: dict[str, float], iters: int = 2000, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float, float]:
    """Mean and (1-alpha) CI, resampling tasks (not trials). task_scores: task -> mean success."""
    vals = list(task_scores.values())
    if not vals:
        return (float("nan"),) * 3
    rng = random.Random(seed)
    n = len(vals)
    means = sorted(sum(rng.choice(vals) for _ in range(n)) / n for _ in range(iters))
    lo = means[int(alpha / 2 * iters)]
    hi = means[min(iters - 1, int((1 - alpha / 2) * iters))]
    return sum(vals) / n, lo, hi


def task_success_rates(results: Iterable[dict]) -> dict[str, float]:
    return {t: c / n for t, (n, c) in per_task_counts(results).items() if n}


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value. b = A pass/B fail, c = A fail/B pass."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def paired_compare(a: Iterable[dict], b: Iterable[dict], iters: int = 2000, seed: int = 0) -> dict:
    """Compare two runs on the tasks they share.

    Per-task success is the majority over trials (ties count as fail) for McNemar,
    and the mean over trials for the paired bootstrap on the difference.
    """
    ra, rb = task_success_rates(a), task_success_rates(b)
    shared = sorted(set(ra) & set(rb))
    if not shared:
        return {"n_tasks": 0}
    pa = {t: ra[t] > 0.5 for t in shared}
    pb = {t: rb[t] > 0.5 for t in shared}
    b_ = sum(pa[t] and not pb[t] for t in shared)
    c_ = sum(pb[t] and not pa[t] for t in shared)
    diffs = [rb[t] - ra[t] for t in shared]
    rng = random.Random(seed)
    n = len(diffs)
    boot = sorted(sum(rng.choice(diffs) for _ in range(n)) / n for _ in range(iters))
    return {
        "n_tasks": n,
        "a_rate": sum(ra[t] for t in shared) / n,
        "b_rate": sum(rb[t] for t in shared) / n,
        "delta": sum(diffs) / n,
        "delta_ci95": (boot[int(0.025 * iters)], boot[min(iters - 1, int(0.975 * iters))]),
        "a_only_pass": b_,
        "b_only_pass": c_,
        "mcnemar_p": mcnemar_exact(b_, c_),
    }


def flip_rate(a: Iterable[dict], b: Iterable[dict]) -> dict:
    """Share of (task, trial) outcomes that differ between two identical-config runs."""
    oa = {(r["task_id"], r["trial"]): r["success"] for r in a if r.get("status") != "error"}
    ob = {(r["task_id"], r["trial"]): r["success"] for r in b if r.get("status") != "error"}
    shared = set(oa) & set(ob)
    flips = sum(oa[k] != ob[k] for k in shared)
    return {"n": len(shared), "flips": flips, "flip_rate": flips / len(shared) if shared else None}
