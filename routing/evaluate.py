"""Evaluate routers against baselines (Project 03, M2-M4) and write the serving artifact.

    python -m routing.evaluate                       # reads data/routing/matrix.csv
    python -m routing.evaluate --ood-type cancel --promote

Splits are by prompt and reuse the eval splits, so the frozen holdout stays frozen:
- train/val: dev tasks (val = a stable 20% by hash), used to fit and tune routers and presets
- test: holdout tasks, reported only
- OOD: one task type removed from train/val entirely, reported separately
Writes reports/routing.md, reports/pareto.png, reports/calibration.png and
routing/artifacts/candidate.json. With --promote, the candidate replaces
routing/artifacts/router.json only if it is no worse on test at the balanced preset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
ARTIFACTS = ROOT / "routing" / "artifacts"


def split_prompts(prompts: dict, ood_type: str | None):
    """Val, test and OOD need every model's outcome. Train may be partial: a newly added model
    with only a calibration subset of dev tasks (cold start) still trains the kNN router."""
    models = sorted({m for p in prompts.values() for m in p["models"]})
    train, val, test, ood = {}, {}, {}, {}
    for pid, p in prompts.items():
        full = len(p["models"]) == len(models)
        if ood_type and p["type"] == ood_type:
            if full:
                ood[pid] = p
        elif p["split"] == "holdout":
            if full:
                test[pid] = p
        elif full and int(hashlib.sha256(pid.encode()).hexdigest(), 16) % 5 == 0:
            val[pid] = p
        else:
            train[pid] = p
    return models, train, val, test, ood


def evaluate(router, prompts: dict, lam: float = 0.0) -> dict:
    picks = {pid: router.route(p["text"], lam) for pid, p in prompts.items()}
    q = [prompts[pid]["models"][m]["p_correct"] for pid, m in picks.items()]
    c = [prompts[pid]["models"][m]["cost"] for pid, m in picks.items()]
    return {"quality": float(np.mean(q)) if q else float("nan"), "cost": float(np.mean(c)) if c else float("nan"),
            "picks": picks}


def oracle(prompts: dict, models: list[str], mean_cost: dict) -> dict:
    """Cheapest model with the best observed success on each prompt (the routing ceiling).

    With several runs per (prompt, model), "got it right" is the highest mean success any
    model reached, so the oracle is an upper bound on every router and baseline.
    """
    q, c = [], []
    for p in prompts.values():
        top = max(p["models"][m]["p_correct"] for m in models)
        m = min((m for m in models if p["models"][m]["p_correct"] == top), key=lambda m: p["models"][m]["cost"])
        q.append(top)
        c.append(p["models"][m]["cost"])
    return {"quality": float(np.mean(q)), "cost": float(np.mean(c))}


def lam_grid(max_cost: float) -> list[float]:
    scale = 1.0 / max(max_cost, 1e-9)
    return [0.0] + [float(x) * scale for x in np.logspace(-3, 3, 49)]


def sweep(router, prompts: dict, lams: list[float]) -> list[dict]:
    return [{"lam": lam, **{k: v for k, v in evaluate(router, prompts, lam).items() if k != "picks"}} for lam in lams]


def pareto_auc(curve: list[dict], c_max: float) -> float:
    """Area under quality vs normalized cost (higher = better tradeoff)."""
    pts = sorted((p["cost"] / max(c_max, 1e-12), p["quality"]) for p in curve)
    xs, ys, best = [0.0], [pts[0][1]], pts[0][1]
    for x, y in pts:
        best = max(best, y)
        xs.append(min(x, 1.0))
        ys.append(best)
    xs.append(1.0)
    ys.append(best)
    return float(np.trapezoid(ys, xs))


def interp_quality_at_cost(curve: list[dict], cost: float) -> float | None:
    feasible = [p["quality"] for p in curve if p["cost"] <= cost + 1e-12]
    return max(feasible) if feasible else None


def min_cost_at_quality(curve: list[dict], quality: float) -> float | None:
    feasible = [p["cost"] for p in curve if p["quality"] >= quality - 1e-12]
    return min(feasible) if feasible else None


def choose_presets(curve_val: list[dict], best_q: float) -> dict[str, float]:
    def lam_for(target):
        ok = [p for p in curve_val if p["quality"] >= target]
        return max(ok, key=lambda p: (-p["cost"], p["lam"]))["lam"] if ok else 0.0
    return {"quality": 0.0, "balanced": lam_for(0.98 * best_q), "cheap": lam_for(0.90 * best_q)}


def ece(pairs: list[tuple[float, int]], bins: int = 10) -> tuple[float, list]:
    edges = np.linspace(0, 1, bins + 1)
    total, err, diagram = len(pairs), 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = [(p, y) for p, y in pairs if lo <= p < hi or (hi == 1 and p == 1)]
        if b:
            conf, acc = float(np.mean([p for p, _ in b])), float(np.mean([y for _, y in b]))
            err += len(b) / total * abs(conf - acc)
            diagram.append((conf, acc, len(b)))
    return err, diagram


def bootstrap(prompts: dict, picks: dict, iters: int = 1000, seed: int = 0):
    rng = np.random.default_rng(seed)
    pids = list(picks)
    q = np.array([prompts[p]["models"][picks[p]]["p_correct"] for p in pids])
    c = np.array([prompts[p]["models"][picks[p]]["cost"] for p in pids])
    idx = rng.integers(0, len(pids), size=(iters, len(pids)))
    qs, cs = q[idx].mean(1), c[idx].mean(1)
    return (float(np.percentile(qs, 2.5)), float(np.percentile(qs, 97.5))), \
           (float(np.percentile(cs, 2.5)), float(np.percentile(cs, 97.5)))


def run(matrix_path: Path, ood_type: str | None, ks=(3, 5, 10, 20), plots: bool = True) -> dict:
    from routing.matrix import aggregate, load_matrix
    from routing.routers import (FixedRouter, KNNRouter, LogRegRouter, RandomAtCostRouter, StaticTableRouter,
                                 classify_task_type)

    prompts, noise = aggregate(load_matrix(matrix_path))
    models, train, val, test, ood = split_prompts(prompts, ood_type)
    if len(models) < 2 or not train or not test:
        raise SystemExit(f"Need >= 2 models and train/test prompts; got models={models}, "
                         f"train={len(train)}, val={len(val)}, test={len(test)}")
    val = val or train  # tiny matrices: tune on train rather than fail
    base = FixedRouter(models[0], "x").fit(train)
    max_cost = max(base.mean_cost.values())
    lams = lam_grid(max_cost)

    # ---- tune kNN k on val
    tuned = {}
    for k in ks:
        r = KNNRouter(k=k).fit(train)
        tuned[k] = pareto_auc(sweep(r, val, lams), max_cost)
    best_k = max(tuned, key=tuned.get)

    cheapest = min(models, key=lambda m: base.mean_cost[m])
    best_val_model = max(models, key=lambda m: np.mean([p["models"][m]["p_correct"] for p in val.values()]))
    best_test_model = max(models, key=lambda m: np.mean([p["models"][m]["p_correct"] for p in test.values()]))
    knn = KNNRouter(k=best_k).fit(train)
    logreg = LogRegRouter().fit(train)
    static = StaticTableRouter().fit(train)
    best_val_q = np.mean([p["models"][best_val_model]["p_correct"] for p in val.values()])
    presets = choose_presets(sweep(knn, val, lams), best_val_q)

    # ---- test-set results
    curves = {"knn": sweep(knn, test, lams), "logreg": sweep(logreg, test, lams)}
    always_best = FixedRouter(best_test_model, "always_best").fit(train)
    points = {
        "always_cheapest": evaluate(FixedRouter(cheapest, "always_cheapest").fit(train), test),
        "always_best": evaluate(always_best, test),
        "static_table": evaluate(static, test),
        "oracle": oracle(test, models, base.mean_cost),
    }
    bal = evaluate(knn, test, presets["balanced"])
    points["random_matched_cost"] = evaluate(RandomAtCostRouter(cheapest, best_test_model, bal["cost"]).fit(train), test)
    presets_test = {name: {k: v for k, v in evaluate(knn, test, lam).items() if k != "picks"}
                    for name, lam in presets.items()}

    ab_q, ab_c = points["always_best"]["quality"], points["always_best"]["cost"]
    knn_curve = curves["knn"]
    cost_at_parity = min_cost_at_quality(knn_curve, 0.98 * ab_q)
    q_at_static_cost = interp_quality_at_cost(knn_curve, points["static_table"]["cost"])
    q_at_best_cost = interp_quality_at_cost(knn_curve, ab_c)
    orc = points["oracle"]["quality"]
    gap_closed = (q_at_best_cost - ab_q) / (orc - ab_q) if q_at_best_cost is not None and orc > ab_q else None

    # ---- per type, OOD, calibration, overhead, CIs
    per_type = {}
    for pid, m in bal["picks"].items():
        t = test[pid]["type"]
        d = per_type.setdefault(t, {"n": 0, "router_q": 0.0, "static_q": 0.0, "mix": {}})
        d["n"] += 1
        d["router_q"] += test[pid]["models"][m]["p_correct"]
        d["static_q"] += test[pid]["models"][static.route(test[pid]["text"])]["p_correct"]
        d["mix"][m] = d["mix"].get(m, 0) + 1
    for d in per_type.values():
        d["router_q"] /= d["n"]
        d["static_q"] /= d["n"]
    ood_res = None
    if ood:
        ood_res = {"type": ood_type, "n": len(ood), "router": evaluate(knn, ood, presets["balanced"])["quality"],
                   "always_best": evaluate(always_best, ood)["quality"],
                   "in_distribution_router": bal["quality"]}
    pairs = [(knn.scores(p["text"])[m][0], p["models"][m]["label"]) for p in test.values() for m in models]
    ece_val, diagram = ece(pairs)
    times = []
    for p in list(test.values())[:200]:
        t0 = time.perf_counter()
        knn.route(p["text"], presets["balanced"])
        times.append((time.perf_counter() - t0) * 1000)
    q_ci, c_ci = bootstrap(test, bal["picks"])
    task_type_acc = float(np.mean([classify_task_type(p["text"]) == p["type"] for p in test.values()]))

    result = {
        "models": models, "n_prompts": {"train": len(train), "val": len(val), "test": len(test), "ood": len(ood)},
        "label_noise": noise, "knn_k_auc_on_val": tuned, "best_k": best_k, "presets": presets,
        "presets_on_test": presets_test, "baselines": {k: {"quality": v["quality"], "cost": v["cost"]} for k, v in points.items()},
        "always_best_model": best_test_model, "cheapest_model": cheapest,
        "headline": {
            "cost_savings_at_98pct_quality": (1 - cost_at_parity / ab_c) if cost_at_parity is not None and ab_c else None,
            "quality_gain_vs_static_at_equal_cost": (q_at_static_cost - points["static_table"]["quality"])
            if q_at_static_cost is not None else None,
            "oracle_gap_closed_at_best_cost": gap_closed,
            "balanced_quality_ci95": q_ci, "balanced_cost_ci95": c_ci,
        },
        "per_type": per_type, "ood": ood_res, "ece": ece_val,
        "router_overhead_ms": {"p50": float(np.percentile(times, 50)), "p95": float(np.percentile(times, 95))},
        "task_type_classifier_accuracy": task_type_acc,
        "curves": curves,
    }
    if plots:
        _plots(result, diagram)
    final = KNNRouter(k=best_k).fit({**train, **val})
    meta = {"version": datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"),
            "matrix_sha": hashlib.sha256(Path(matrix_path).read_bytes()).hexdigest()[:12],
            "trained_on": len(train) + len(val), "models": models}
    from routing.routers import save_router
    save_router(final, presets, ARTIFACTS / "candidate.json", meta)
    _write_md(result)
    return result


def _plots(res: dict, diagram) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    REPORTS.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, curve in res["curves"].items():
        pts = sorted((p["cost"], p["quality"]) for p in curve)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=".", label=f"{name} router (λ sweep)")
    for name, p in res["baselines"].items():
        ax.scatter([p["cost"]], [p["quality"]], s=60, zorder=3)
        ax.annotate(name, (p["cost"], p["quality"]), textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.set_xlabel("cost per conversation (USD, list price)")
    ax.set_ylabel("success rate on test (holdout)")
    ax.set_title("Cost vs quality")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(REPORTS / "pareto.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], "--", color="grey")
    if diagram:
        ax.plot([d[0] for d in diagram], [d[1] for d in diagram], marker="o")
    ax.set_xlabel("predicted P(correct)")
    ax.set_ylabel("observed success")
    ax.set_title(f"kNN calibration (ECE {res['ece']:.3f})")
    fig.tight_layout()
    fig.savefig(REPORTS / "calibration.png", dpi=150)
    plt.close(fig)


def _fmt(x, pct=True):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    return f"{x:.1%}" if pct else f"{x:.4f}"


def _write_md(r: dict) -> None:
    h = r["headline"]
    lines = ["# Routing report", "", "![cost vs quality](pareto.png)", "",
             f"Models: {', '.join(r['models'])}. Prompts: {r['n_prompts']}. kNN k={r['best_k']} (tuned on val).",
             f"Label noise: {r['label_noise']}.", "",
             "## Headline (test = holdout tasks)", "",
             f"- Cost savings vs always-best at ≥98% of its quality: **{_fmt(h['cost_savings_at_98pct_quality'])}**",
             f"- Quality vs static task-type table at equal cost: **{_fmt(h['quality_gain_vs_static_at_equal_cost'])}** (points)",
             f"- Oracle gap closed at always-best cost: **{_fmt(h['oracle_gap_closed_at_best_cost'])}**",
             f"- Balanced preset quality 95% CI: {_fmt(h['balanced_quality_ci95'][0])}–{_fmt(h['balanced_quality_ci95'][1])}; "
             f"cost CI ${h['balanced_cost_ci95'][0]:.4f}–${h['balanced_cost_ci95'][1]:.4f}",
             f"- Calibration ECE: {r['ece']:.3f}; router overhead p50 {r['router_overhead_ms']['p50']:.2f} ms, "
             f"p95 {r['router_overhead_ms']['p95']:.2f} ms (TF-IDF, no model calls)",
             f"- Task-type keyword classifier accuracy (static baseline): {_fmt(r['task_type_classifier_accuracy'])}", "",
             "## Baselines and presets", "", "| policy | quality | cost/conv |", "|---|---|---|"]
    for k, v in {**r["baselines"], **{f"knn:{k}": v for k, v in r["presets_on_test"].items()}}.items():
        lines.append(f"| {k} | {_fmt(v['quality'])} | ${v['cost']:.4f} |")
    lines += ["", "## Per task type (balanced preset)", "", "| type | n | router | static table | routing mix |",
              "|---|---|---|---|---|"]
    for t, d in sorted(r["per_type"].items()):
        mix = ", ".join(f"{m.split('/')[-1]}:{n}" for m, n in d["mix"].items())
        lines.append(f"| {t} | {d['n']} | {_fmt(d['router_q'])} | {_fmt(d['static_q'])} | {mix} |")
    if r["ood"]:
        o = r["ood"]
        lines += ["", f"## OOD: `{o['type']}` held out of training (n={o['n']})", "",
                  f"Router {_fmt(o['router'])} vs always-best {_fmt(o['always_best'])} "
                  f"(in-distribution router: {_fmt(o['in_distribution_router'])})."]
    lines += ["", "![calibration](calibration.png)", ""]
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "routing.md").write_text("\n".join(lines))
    (REPORTS / "routing.json").write_text(json.dumps({k: v for k, v in r.items() if k != "curves"}, indent=2, default=str))


def promote_if_better(test_prompts: dict | None = None) -> bool:
    """Shadow-evaluate candidate vs current router on the test prompts; switch only if not worse."""
    from routing.matrix import aggregate, load_matrix, MATRIX
    from routing.routers import load_router
    cand_path, cur_path = ARTIFACTS / "candidate.json", ARTIFACTS / "router.json"
    if not cur_path.exists():
        cand_path.replace(cur_path)
        print("No current router; candidate promoted.")
        return True
    if test_prompts is None:
        prompts, _ = aggregate(load_matrix(MATRIX))
        test_prompts = {k: p for k, p in prompts.items() if p["split"] == "holdout"}
    cand, cp, _ = load_router(cand_path)
    cur, up, _ = load_router(cur_path)
    shared_models = set(cand.models) == set(cur.models)
    a = evaluate(cur, test_prompts, up["balanced"])
    b = evaluate(cand, test_prompts, cp["balanced"])
    ok = shared_models and b["quality"] >= a["quality"] - 0.01 and b["cost"] <= a["cost"] * 1.05
    print(f"current q={a['quality']:.3f} c={a['cost']:.4f} | candidate q={b['quality']:.3f} c={b['cost']:.4f} "
          f"-> {'PROMOTE' if ok else 'KEEP CURRENT'}")
    if ok:
        cand_path.replace(cur_path)
    return ok


def main(argv=None) -> int:
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT))
    from routing.matrix import MATRIX
    p = argparse.ArgumentParser()
    p.add_argument("--matrix", default=str(MATRIX))
    p.add_argument("--ood-type", default="cancel")
    p.add_argument("--promote", action="store_true")
    a = p.parse_args(argv)
    res = run(Path(a.matrix), a.ood_type or None)
    print((REPORTS / "routing.md").read_text())
    print(json.dumps(res["headline"], indent=2, default=str))
    if a.promote:
        promote_if_better()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
