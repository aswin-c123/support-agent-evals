"""Routing matrix (Project 03, M1): how every pool model did on every task.

    # 1. run the evals once per pool model (same tasks, ideally >= 2 trials for label noise)
    make eval ARGS="--agent-model gemini/gemini-3.5-flash --trials 2 --out results/m-gemini-3.5-flash"
    # 2. build the matrix from those runs
    python -m routing.matrix results/m-*            # -> data/routing/matrix.csv + stats

One row per (prompt_id, model, run). Cost is recomputed from actual token usage x the
dated price table in config/models.yaml, so free-tier runs still get comparable costs.
Router features use the customer's first message (what a router sees at request time).
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MATRIX = ROOT / "data" / "routing" / "matrix.csv"
FIELDS = ["prompt_id", "task_type", "split", "model", "run", "correct", "input_tokens", "output_tokens",
          "cost", "latency_s", "prompt_text"]


def _first_user_message(traj: list[dict]) -> str:
    return next((m.get("content") or "" for m in traj if m["role"] == "user"), "")


def rows_from_runs(run_dirs: list[str], pool=None) -> list[dict]:
    from evals.report import load_results
    from routing.pool import load_pool

    pool = pool or load_pool()
    texts: dict[str, str] = {}
    rows = []
    for d in run_dirs:
        summary = Path(d) / "summary.json"
        model = json.loads(summary.read_text())["config"]["agent_model"] if summary.exists() else None
        for r in load_results(d):
            if r.get("status") == "error":
                continue
            m = model or r.get("config", {}).get("agent_model")
            if m not in pool:
                print(f"skipping {d}: model {m} not in config/models.yaml", file=sys.stderr)
                break
            if not r["trajectory"]:
                raise SystemExit(f"{d} has no trajectories (only outcomes.jsonl); rerun it locally to build the matrix")
            usage = [x["usage"] for x in r["trajectory"] if "usage" in x]
            tin = sum(u.get("prompt_tokens") or 0 for u in usage)
            tout = sum(u.get("completion_tokens") or 0 for u in usage)
            text = texts.setdefault(r["task_id"], _first_user_message(r["trajectory"]))
            rows.append({"prompt_id": r["task_id"], "task_type": r["tags"]["category"], "split": r["split"],
                         "model": m, "run": r["trial"], "correct": int(bool(r["success"])),
                         "input_tokens": tin, "output_tokens": tout, "cost": round(pool[m].cost(tin, tout), 6),
                         "latency_s": r["metrics"]["latency_s"], "prompt_text": text})
    # Every row of a prompt gets the same text, whichever model's run saw it first.
    for row in rows:
        row["prompt_text"] = texts[row["prompt_id"]]
    return rows


def write_matrix(rows: list[dict], path: Path = MATRIX) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def load_matrix(path: Path = MATRIX) -> list[dict]:
    with Path(path).open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["run"], r["correct"] = int(r["run"]), int(r["correct"])
        r["input_tokens"], r["output_tokens"] = int(r["input_tokens"]), int(r["output_tokens"])
        r["cost"], r["latency_s"] = float(r["cost"]), float(r["latency_s"])
    return rows


def aggregate(rows: list[dict]) -> tuple[dict, dict]:
    """Per prompt: {models: {m: {p_correct, label, cost}}, text, type, split}; plus label-noise stats.

    Label rule: label = 1 if the model succeeded in at least half its runs (mean >= 0.5);
    p_correct keeps the mean for kNN. Noise = share of (prompt, model) pairs with mixed outcomes.
    """
    by = defaultdict(lambda: defaultdict(list))
    meta = {}
    for r in rows:
        by[r["prompt_id"]][r["model"]].append(r)
        meta[r["prompt_id"]] = {"text": r["prompt_text"], "type": r["task_type"], "split": r["split"]}
    prompts, mixed, multi = {}, 0, 0
    for pid, models in by.items():
        entry = {**meta[pid], "models": {}}
        for m, rs in models.items():
            p = sum(x["correct"] for x in rs) / len(rs)
            if len(rs) > 1:
                multi += 1
                mixed += 0 < p < 1
            entry["models"][m] = {"p_correct": p, "label": int(p >= 0.5), "cost": sum(x["cost"] for x in rs) / len(rs),
                                  "latency_s": sum(x["latency_s"] for x in rs) / len(rs), "runs": len(rs)}
        prompts[pid] = entry
    noise = {"pairs_with_multiple_runs": multi, "mixed_outcome_pairs": mixed,
             "label_noise_rate": round(mixed / multi, 4) if multi else None,
             "label_rule": "correct if the model succeeded in >= half of its runs"}
    return prompts, noise


def main(argv: list[str]) -> int:
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT))
    if not argv:
        print(__doc__)
        return 2
    rows = rows_from_runs(argv)
    write_matrix(rows)
    prompts, noise = aggregate(rows)
    models = sorted({r["model"] for r in rows})
    complete_prompts = sum(len(p["models"]) == len(models) for p in prompts.values())
    print(f"Wrote {len(rows)} rows to {MATRIX}: {len(prompts)} prompts x {len(models)} models "
          f"({complete_prompts} prompts have every model)")
    print(json.dumps(noise, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
