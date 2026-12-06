"""Eval runner: run every task n times, log full trajectories, grade, and report.

    python -m evals.run                      # all tasks, 1 trial each
    python -m evals.run --split dev --trials 4 --concurrency 2
    python -m evals.run --limit 5            # quick smoke test
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

from evals.graders import grade, set_base_db  # noqa: E402
from support_agent.agent import Agent, AgentConfig, load_policy  # noqa: E402
from support_agent.prompts import load_prompt  # noqa: E402
from support_agent.db import RetailDB  # noqa: E402
from support_agent.tools import RetailTools  # noqa: E402
from support_agent.user_sim import SimulatedUser, format_scenario  # noqa: E402

DATA = ROOT / "data" / "retail"
TASKS = ROOT / "evals" / "tasks.jsonl"


def load_tasks(path: Path = TASKS, split: str | None = None, limit: int | None = None) -> list[dict]:
    tasks = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if split and split != "all":
        tasks = [t for t in tasks if t["split"] == split]
    return tasks[:limit] if limit else tasks


def calibration_subset(tasks: list[dict], n: int) -> list[dict]:
    """n dev tasks spread across categories, deterministic. Used to cold-start a new model in the router."""
    import hashlib
    by_cat: dict[str, list[dict]] = {}
    for t in sorted((t for t in tasks if t["split"] == "dev"),
                    key=lambda t: hashlib.sha256(t["id"].encode()).hexdigest()):
        by_cat.setdefault(t["tags"]["category"], []).append(t)
    picked: list[dict] = []
    while len(picked) < n and any(by_cat.values()):
        for cat in sorted(by_cat):
            if by_cat[cat] and len(picked) < n:
                picked.append(by_cat[cat].pop(0))
    return picked


def run_trial(task: dict, trial: int, base_db: RetailDB, cfg: dict, agent_fn=None, user_fn=None) -> dict:
    db = base_db.clone()
    kwargs = {"model_fn": agent_fn} if agent_fn else {}
    agent = Agent(AgentConfig(model=cfg["agent_model"], temperature=cfg.get("temperature"),
                              prompt_version=cfg.get("prompt_version")),
                  load_policy(DATA / "policy.md"), RetailTools(db), task_id=task["id"], **kwargs)
    ukwargs = {"model_fn": user_fn} if user_fn else {}
    user = SimulatedUser(model=cfg["user_model"], scenario=format_scenario(task["input"]["user_scenario"]),
                         temperature=cfg["user_temperature"], **ukwargs)
    log: list[dict] = []
    tag = f"{task['id']}:{trial}"
    start = time.time()
    status, error = "max_turns", None
    try:
        agent_text = "Hi! How can I help you today?"
        log.append({"role": "assistant", "content": agent_text, "greeting": True})
        for turn in range(cfg["max_turns"]):
            user_text = user.reply(agent_text, cache_tag=f"{tag}:u{turn}")
            log.append({"role": "user", "content": user_text})
            if SimulatedUser.is_done(user_text):
                status = "user_stop"
                break
            agent_text = agent.respond(user_text, log, cache_tag=f"{tag}:a{turn}")
    except Exception as e:  # noqa: BLE001 - record infra errors instead of crashing the run
        status, error = "error", f"{type(e).__name__}: {e}"

    try:
        grades = grade(task, log, db, judges=tuple(cfg.get("judges") or ()))
    except Exception as e:  # noqa: BLE001 - a judge outage must not lose the trajectory
        grades = grade(task, log, db)
        grades["judge_error"] = f"{type(e).__name__}: {e}"
    usages = [m["usage"] for m in log if "usage" in m]
    return {
        "task_id": task["id"], "trial": trial, "split": task["split"], "tags": task["tags"],
        "status": status, "error": error, "success": grades["success"] and status != "error",
        "grades": grades, "trajectory": log,
        "metrics": {
            "latency_s": round(time.time() - start, 2),
            "agent_steps": sum(1 for m in log if m["role"] == "assistant" and not m.get("greeting")),
            "tool_calls": sum(1 for m in log if m["role"] == "tool"),
            "prompt_tokens": sum(u["prompt_tokens"] for u in usages),
            "completion_tokens": sum(u["completion_tokens"] for u in usages),
            "cost": round(sum(u["cost"] for u in usages), 6),
        },
    }


def summarize(results: list[dict]) -> dict:
    """Infra errors (rate limits, outages) are reported separately, not counted as agent failures."""
    errors = [r for r in results if r["status"] == "error"]
    results = [r for r in results if r["status"] != "error"]

    def rate(rs):
        return round(sum(r["success"] for r in rs) / len(rs), 4) if rs else None

    by = defaultdict(lambda: defaultdict(list))
    for r in results:
        by["split"][r["split"]].append(r)
        by["category"][r["tags"]["category"]].append(r)
        by["difficulty"][r["tags"]["difficulty"]].append(r)
    return {
        "n_trials": len(results),
        "n_tasks": len({r["task_id"] for r in results}),
        "success_rate": rate(results),
        "errors": len(errors),
        "total_cost": round(sum(r["metrics"]["cost"] for r in results), 4),
        "by": {dim: {k: {"n": len(v), "success_rate": rate(v)} for k, v in sorted(groups.items())}
               for dim, groups in by.items()},
    }


def main(argv=None) -> int:
    load_dotenv(ROOT / ".env")
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="all", choices=["all", "dev", "holdout"])
    p.add_argument("--trials", type=int, default=1)
    p.add_argument("--limit", type=int)
    p.add_argument("--calibration", type=int, help="run only N dev tasks spread across categories (router cold start)")
    p.add_argument("--concurrency", type=int, default=int(os.environ.get("EVAL_CONCURRENCY", 1)))
    p.add_argument("--max-turns", type=int, default=30)
    p.add_argument("--prompt-version", default=os.environ.get("AGENT_PROMPT_VERSION", "v1"),
                   help="agent prompt file prompts/agent/<version>.yaml")
    p.add_argument("--agent-model", default=os.environ.get("AGENT_MODEL"),
                   help="overrides the prompt file's model")
    p.add_argument("--user-model", default=os.environ.get("USER_MODEL", "gemini/gemini-3.5-flash-lite"))
    p.add_argument("--judges", default="", help="comma list of LLM judges to run: claims,refusal (costs extra calls)")
    p.add_argument("--out", default=None)
    p.add_argument("--resume", action="store_true",
                   help="keep finished trials in --out and only run missing or errored ones")
    a = p.parse_args(argv)

    spec = load_prompt("agent", a.prompt_version)
    cfg = {"agent_model": a.agent_model or spec.model, "user_model": a.user_model, "temperature": None,
           "user_temperature": 0.0, "max_turns": a.max_turns, "trials": a.trials,
           "prompt_version": spec.version, "split": a.split,
           "judges": [j for j in a.judges.split(",") if j]}
    tasks = load_tasks(split=a.split, limit=a.limit)
    if a.calibration:
        tasks = calibration_subset(load_tasks(), a.calibration)
        cfg["split"] = f"calibration-{a.calibration}"
    base_db = RetailDB.from_json(DATA / "db.json")
    set_base_db(base_db)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_dir = Path(a.out or ROOT / "results" / run_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Running {len(tasks)} tasks x {a.trials} trials with {cfg['agent_model']} "
          f"(prompt {cfg['prompt_version']}) -> {out_dir}")

    traj_path = out_dir / "trajectories.jsonl"
    results, done = [], set()
    if a.resume and (out_dir / "summary.json").exists():
        old_cfg = json.loads((out_dir / "summary.json").read_text()).get("config", {})
        changed = {k: (old_cfg.get(k), cfg[k]) for k in ("agent_model", "user_model", "prompt_version")
                   if old_cfg.get(k) != cfg[k]}
        if changed:
            raise SystemExit(f"--resume with a different config would mix runs: {changed}. Use a new --out.")
    if a.resume and traj_path.exists():
        for line in traj_path.read_text().splitlines():
            r = json.loads(line)
            if r["status"] != "error":
                results.append(r)
                done.add((r["task_id"], r["trial"]))
        print(f"Resuming: {len(done)} finished trials kept")
    todo = [(t, i) for t in tasks for i in range(a.trials) if (t["id"], i) not in done]
    with ThreadPoolExecutor(max_workers=a.concurrency) as pool, traj_path.open("w") as traj_f:
        for r in results:
            traj_f.write(json.dumps(r) + "\n")
        futures = [pool.submit(run_trial, t, i, base_db, cfg) for t, i in todo]
        for n, fut in enumerate(as_completed(futures), 1):
            r = fut.result()
            results.append(r)
            traj_f.write(json.dumps(r) + "\n")
            traj_f.flush()
            mark = "PASS" if r["success"] else ("ERR " if r["status"] == "error" else "FAIL")
            print(f"[{n}/{len(futures)}] {mark} {r['task_id']} trial={r['trial']}"
                  + (f"  {r['error']}" if r["error"] else ""))

    summary = {"config": cfg, **summarize(results)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    # Compact per-trial outcomes (no transcripts) are committed, so CI can gate against them.
    with (out_dir / "outcomes.jsonl").open("w") as f:
        for r in sorted(results, key=lambda r: (r["task_id"], r["trial"])):
            f.write(json.dumps({**{k: v for k, v in r.items() if k != "trajectory"},
                                "grades": {k: ({"pass": v.get("pass")} | {x: v[x] for x in ("rules_broken",
                                           "n_fabricated_entities", "n_fabricated_actions", "precision",
                                           "recall", "schema_valid_rate", "step_ratio", "looped") if x in v})
                                           if isinstance(v, dict) else v for k, v in r["grades"].items()}}) + "\n")
    from evals.report import write_report
    rep = write_report(out_dir)
    print(f"Report: {out_dir / 'report.md'}  (pass^1 {rep['pass_hat_k'].get(1)}, "
          f"policy violations {rep['policy_violation_rate']})")
    print("\nBy category:")
    for k, v in summary["by"]["category"].items():
        print(f"  {k:<16} n={v['n']:<4} success={v['success_rate']:.0%}" if v["success_rate"] is not None else f"  {k:<16} n=0")
    rate = summary["success_rate"]
    print(f"\nSuccess rate: {rate:.1%} over {summary['n_trials']} completed trials" if rate is not None
          else "\nNo completed trials")
    if summary["errors"]:
        print(f"{summary['errors']} trials hit infra errors (e.g. rate limits); rerun with --resume to finish them")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
