"""Simulated live traffic against the running service (Project 02 M7, Project 01 drills).

Each conversation: a simulated customer (LLM, same as offline evals) talks to the service's
/v1/chat until it says ###STOP### (or max turns), then the session is ended, which lets the
service sample it for online evals (reference-free graders -> review queue + metrics).

    # live: needs the service running and a model key for the simulated customer
    python -m ops.simulate_traffic --base http://localhost:8000 --key $SERVICE_KEY --n 20
    # plumbing only (no model calls on this side): scripted customer
    python -m ops.simulate_traffic --scripted-user --n 50

Uses dev-split task scenarios by default, so it never exposes the holdout.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SCRIPTED = ["Hi, I need help with an order.", "My email is noah.brown7922@example.com.",
            "Can you tell me the status of my order?", "###STOP###"]


def conversation(task: dict, args, client) -> dict:
    from support_agent.user_sim import SimulatedUser, format_scenario

    headers = {"Authorization": f"Bearer {args.key}"} if args.key else {}
    user = None if args.scripted_user else SimulatedUser(
        model=args.user_model, scenario=format_scenario(task["input"]["user_scenario"]))
    agent_text, sid, turns, status = "Hi! How can I help you today?", None, 0, "max_turns"
    meta = {}
    start = time.time()
    for turn in range(args.max_turns):
        text = SCRIPTED[min(turn, len(SCRIPTED) - 1)] if user is None else \
            user.reply(agent_text, cache_tag=f"traffic:{task['id']}:{random.random()}")
        if SimulatedUser.is_done(text):
            status = "user_stop"
            break
        body = {"message": text, **({"session_id": sid} if sid else {}), **({"model": args.model} if args.model else {})}
        r = client.post(f"{args.base}/v1/chat", json=body, headers=headers, timeout=300)
        if r.status_code != 200:
            status = f"http_{r.status_code}"
            break
        data = r.json()
        sid, agent_text, meta = data["session_id"], data["reply"], data["meta"]
        turns += 1
    ended = None
    if sid:
        ended = client.post(f"{args.base}/v1/sessions/{sid}/end", headers=headers, timeout=60).json()
    return {"task_id": task["id"], "session_id": sid, "status": status, "turns": turns,
            "seconds": round(time.time() - start, 1), "prompt_version": meta.get("prompt_version"),
            "track": meta.get("track"), "model": meta.get("model"),
            "online_eval": (ended or {}).get("online_eval")}


def main(argv=None) -> int:
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT))
    from dotenv import load_dotenv
    import httpx

    from evals.run import load_tasks

    load_dotenv(ROOT / ".env")
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="http://localhost:8000")
    p.add_argument("--key", default=os.environ.get("SERVICE_KEY", ""))
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--max-turns", type=int, default=20)
    p.add_argument("--model", default=None, help='e.g. "auto" or "auto:cheap" to exercise the router')
    p.add_argument("--user-model", default=os.environ.get("USER_MODEL", "gemini/gemini-3.5-flash-lite"))
    p.add_argument("--scripted-user", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(ROOT / "results" / "traffic.jsonl"))
    a = p.parse_args(argv)

    tasks = load_tasks(split="dev")
    rng = random.Random(a.seed)
    picks = [rng.choice(tasks) for _ in range(a.n)]
    with httpx.Client() as client, ThreadPoolExecutor(a.concurrency) as pool:
        results = list(pool.map(lambda t: conversation(t, a, client), picks))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with Path(a.out).open("a") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    by_version: dict = {}
    for r in results:
        v = by_version.setdefault(r["prompt_version"], {"n": 0, "graded": 0, "flagged": 0})
        v["n"] += 1
        if r["online_eval"]:
            v["graded"] += 1
            v["flagged"] += bool(r["online_eval"]["failed"])
    print(json.dumps({"conversations": len(results),
                      "statuses": {s: sum(r["status"] == s for r in results) for s in {r["status"] for r in results}},
                      "by_prompt_version": by_version}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
