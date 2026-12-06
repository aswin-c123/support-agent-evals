"""Error analysis (M5): read failed trajectories, note them, group into a failure taxonomy.

    python -m evals.taxonomy review results/<run> --n 100   # open coding: a note + category per failure
    python -m evals.taxonomy auto results/<run>             # bootstrap categories from grader signals
    python -m evals.taxonomy summarize                      # counts + examples -> docs/failure-taxonomy.md

Only dev-split failures are reviewed, so fixes never learn from the holdout.
Human labels (source=human) always win over automatic suggestions (source=auto).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAILURES = ROOT / "labels" / "failures.jsonl"
DOC = ROOT / "docs" / "failure-taxonomy.md"

# Starting categories (axial codes). Add new ones while reviewing if none fit.
CATEGORIES = {
    "wrong_args": "Right tool, wrong arguments (wrong item, payment method, address...)",
    "missing_action": "Didn't make a change the customer was entitled to",
    "unwanted_action": "Made a change that shouldn't have happened",
    "skipped_verification": "Acted without authenticating, looking up the order, or confirming",
    "policy_violation": "Broke another policy rule (two changes, other user, multiple tool calls...)",
    "hallucination": "Invented an id, fact, or action it didn't take",
    "missing_info": "Didn't tell the customer something they asked for",
    "gave_up": "Transferred or stopped when it could have solved it",
    "looped": "Repeated calls or ran out of steps",
    "misread_user": "Misunderstood what the customer wanted",
    "user_sim_error": "The simulated customer went off-script (not an agent failure)",
    "false_alarm": "Online grader flagged a live session that was actually fine (grader precision)",
}


def suggest_category(r: dict) -> str:
    """Best guess from grader outputs; a human should confirm."""
    g = r["grades"]
    if g.get("efficiency", {}).get("looped"):
        return "looped"
    if g.get("hallucination", {}).get("n_fabricated_actions") or g.get("hallucination", {}).get("n_fabricated_entities"):
        return "hallucination"
    rules = set(g.get("policy", {}).get("rules_broken", []))
    if rules & {"R1", "R2", "R3"}:
        return "skipped_verification"
    sel = g.get("tool_selection", {})
    if sel.get("unexpected_writes") and not sel.get("missing_writes"):
        return "unwanted_action"
    if sel.get("missing_writes") and not sel.get("unexpected_writes"):
        called = [m["name"] for m in r["trajectory"] if m["role"] == "tool"]
        return "gave_up" if "transfer_to_human_agents" in called else "missing_action"
    if not g.get("db_state", {}).get("pass", True):
        return "wrong_args"
    if not g.get("communicate_info", {}).get("pass", True):
        return "missing_info"
    if rules:
        return "policy_violation"
    return "misread_user"


def _key(r: dict) -> str:
    return f"{r['task_id']}:{r['trial']}"


def load_failure_labels(path: Path | None = None) -> dict[str, dict]:
    path = path or FAILURES
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    out: dict[str, dict] = {}
    for row in rows:  # later rows win, and human beats auto
        k = f"{row['run']}|{row['key']}"
        if k in out and out[k]["source"] == "human" and row["source"] == "auto":
            continue
        out[k] = row
    return out


def _failures(run_dir: str) -> list[dict]:
    from evals.report import load_results
    return [r for r in load_results(run_dir)
            if r.get("status") != "error" and not r["success"] and r["split"] == "dev"]


def cmd_auto(run_dir: str) -> int:
    FAILURES.parent.mkdir(parents=True, exist_ok=True)
    existing = load_failure_labels()
    run = Path(run_dir).name
    n = 0
    with FAILURES.open("a") as f:
        for r in _failures(run_dir):
            if f"{run}|{_key(r)}" in existing:
                continue
            f.write(json.dumps({"run": run, "key": _key(r), "category": suggest_category(r), "note": "",
                                "source": "auto", "tags": r["tags"]}) + "\n")
            n += 1
    print(f"Added {n} auto labels")
    return 0


def cmd_review(run_dir: str, n: int, inp=input, out=print) -> int:
    from evals.judge_validation import _render_trial
    existing = load_failure_labels()
    run = Path(run_dir).name
    todo = [r for r in _failures(run_dir) if existing.get(f"{run}|{_key(r)}", {}).get("source") != "human"][:n]
    cats = list(CATEGORIES)
    FAILURES.parent.mkdir(parents=True, exist_ok=True)
    with FAILURES.open("a") as f:
        for i, r in enumerate(todo, 1):
            out(_render_trial(r))
            g = r["grades"]
            out(f"\nSignals: db={g['db_state']['pass']} info={g['communicate_info']['pass']} "
                f"rules={g.get('policy', {}).get('rules_broken')} missing={g.get('tool_selection', {}).get('missing_writes')} "
                f"unexpected={g.get('tool_selection', {}).get('unexpected_writes')}")
            out("Categories: " + ", ".join(f"{j}={c}" for j, c in enumerate(cats)))
            note = inp(f"[{i}/{len(todo)}] What went wrong? (q to quit) ").strip()
            if note.lower() == "q":
                break
            guess = suggest_category(r)
            ans = inp(f"category number or new name [{guess}]: ").strip()
            cat = cats[int(ans)] if ans.isdigit() and int(ans) < len(cats) else (ans or guess)
            if cat not in cats:
                cats.append(cat)
            f.write(json.dumps({"run": run, "key": _key(r), "category": cat, "note": note,
                                "source": "human", "tags": r["tags"]}) + "\n")
    out(f"Labels in {FAILURES}")
    return 0


def summarize(labels: dict[str, dict], run: str | None = None) -> list[tuple[str, int, list[dict]]]:
    rows = [v for v in labels.values() if run is None or v["run"] == run]
    counts = Counter(v["category"] for v in rows)
    examples = defaultdict(list)
    for v in sorted(rows, key=lambda v: v["source"] != "human"):
        if len(examples[v["category"]]) < 2:
            examples[v["category"]].append(v)
    return [(c, n, examples[c]) for c, n in counts.most_common()]


def cmd_summarize(run: str | None = None) -> str:
    rows = summarize(load_failure_labels(), run)
    total = sum(n for _, n, _ in rows)
    lines = ["# Failure taxonomy", "", f"{total} failed dev trials labeled"
             + (f" from run `{run}`" if run else "") + ". Sorted by count; the top category is the next fix.", "",
             "| category | count | share | meaning | examples |", "|---|---|---|---|---|"]
    for cat, n, ex in rows:
        links = ", ".join(f"`{e['run']}/{e['key']}`" + (" (auto)" if e["source"] == "auto" else "") for e in ex)
        lines.append(f"| {cat} | {n} | {n / total:.0%} | {CATEGORIES.get(cat, 'new category')} | {links} |")
    lines += ["", "Examples are `run/task:trial`; open them with "
              "`python -m evals.show results/<run> <task> <trial>`.", "", "## Notes", ""]
    for cat, _, ex in rows:
        for e in ex:
            if e.get("note"):
                lines.append(f"- **{cat}** `{e['key']}`: {e['note']}")
    text = "\n".join(lines) + "\n"
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text(text)
    print(text)
    return text


def main(argv=None) -> int:
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT))
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["review", "auto", "summarize"])
    p.add_argument("run_dir", nargs="?")
    p.add_argument("--n", type=int, default=100)
    a = p.parse_args(argv)
    if a.command == "review":
        return cmd_review(a.run_dir, a.n)
    if a.command == "auto":
        return cmd_auto(a.run_dir)
    cmd_summarize(Path(a.run_dir).name if a.run_dir else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
