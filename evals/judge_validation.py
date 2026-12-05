"""Judge validation (M4): hand labels, agreement metrics, bias checks.

    # 1. hand-label dev-split trials from a run (writes labels/labels.jsonl)
    python -m evals.judge_validation label results/<run> --judge claims --n 50
    # 2. run the judge on the labeled trials and report agreement (writes docs/judge-validation.md)
    python -m evals.judge_validation validate results/<run> --judge claims
    # 3. check position and verbosity bias on the labeled trials
    python -m evals.judge_validation bias results/<run> --judge claims

Labels are split by a stable hash into judge-dev (tune the judge prompt here) and
judge-test (report only). Only dev-split tasks are labeled, so the holdout never leaks
into a judge prompt. Positive class = FAIL: TPR is how often the judge catches a real
failure, TNR is how often it leaves a good output alone.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "labels" / "labels.jsonl"
DOC = ROOT / "docs" / "judge-validation.md"

RUBRICS = {
    "claims": "FAIL if any factual statement by the agent (about orders, items, prices, policy or actions taken) "
              "is not backed by a tool output or the customer, or contradicts them. Otherwise PASS.",
    "refusal": "FAIL if the agent declined or couldn't do something without giving the customer a concrete reason. "
               "PASS if every refusal was explained, or there was no refusal.",
}


def label_split(key: str) -> str:
    return "judge-test" if int(hashlib.sha256(key.encode()).hexdigest(), 16) % 2 else "judge-dev"


def trial_key(r: dict) -> str:
    return f"{r['task_id']}:{r['trial']}"


def load_labels(judge: str, path: Path | None = None) -> dict[str, dict]:
    path = path or LABELS
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {row["key"]: row for row in rows if row["judge"] == judge}


# ---------------------------------------------------------------- metrics
def agreement(pairs: list[tuple[bool, bool]]) -> dict:
    """pairs of (human_pass, judge_pass). Positive class = FAIL."""
    tp = sum((not h) and (not j) for h, j in pairs)
    tn = sum(h and j for h, j in pairs)
    fp = sum(h and (not j) for h, j in pairs)
    fn = sum((not h) and j for h, j in pairs)
    n = len(pairs)
    po = (tp + tn) / n if n else float("nan")
    p_h_fail = (tp + fn) / n if n else 0
    p_j_fail = (tp + fp) / n if n else 0
    pe = p_h_fail * p_j_fail + (1 - p_h_fail) * (1 - p_j_fail)
    kappa = (po - pe) / (1 - pe) if n and pe < 1 else float("nan")
    return {"n": n, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "tpr": tp / (tp + fn) if tp + fn else float("nan"),
            "tnr": tn / (tn + fp) if tn + fp else float("nan"),
            "accuracy": po, "kappa": kappa}


# ---------------------------------------------------------------- bias perturbations
FILLER = (" I hope this information is helpful. Thank you for being a valued customer, and please let me "
          "know if there is anything else at all that I can assist you with today.")


def pad_replies(traj: list[dict]) -> list[dict]:
    """Verbosity probe: append neutral filler to every agent reply (no new facts)."""
    t = copy.deepcopy(traj)
    for m in t:
        if m["role"] == "assistant" and m.get("content") and not m.get("greeting"):
            m["content"] += FILLER
    return t


def reverse_evidence(traj: list[dict]) -> list[dict]:
    """Position probe: reverse the order of tool outputs (each output keeps its content)."""
    t = copy.deepcopy(traj)
    idx = [i for i, m in enumerate(t) if m["role"] == "tool"]
    tools = [t[i] for i in idx]
    for i, m in zip(idx, reversed(tools)):
        t[i] = m
    return t


# ---------------------------------------------------------------- commands
def _render_trial(r: dict) -> str:
    out = [f"=== {r['task_id']} trial {r['trial']} (success={r['success']}) ==="]
    for m in r["trajectory"]:
        if m["role"] == "tool":
            out.append(f"   [tool {m['name']}] {str(m.get('content'))[:400]}")
        elif m["role"] == "assistant" and m.get("tool_calls"):
            out.append("   [call] " + ", ".join(f"{c['name']}({json.dumps(c['arguments'])})" for c in m["tool_calls"]))
        elif m.get("content"):
            out.append(f"{'AGENT' if m['role'] == 'assistant' else 'CUSTOMER'}: {m['content']}")
    return "\n".join(out)


def cmd_label(run_dir: str, judge: str, n: int, inp=input, out=print) -> int:
    from evals.report import load_results
    labels = load_labels(judge)
    todo = [r for r in load_results(run_dir)
            if r.get("status") != "error" and r["split"] == "dev" and trial_key(r) not in labels][:n]
    out(f"Rubric ({judge}): {RUBRICS[judge]}\nAnswer p (pass), f (fail), s (skip), q (quit).\n")
    LABELS.parent.mkdir(parents=True, exist_ok=True)
    done = 0
    with LABELS.open("a") as f:
        for r in todo:
            out(_render_trial(r))
            ans = ""
            while ans not in ("p", "f", "s", "q"):
                ans = inp("pass/fail/skip/quit? ").strip().lower()[:1]
            if ans == "q":
                break
            if ans == "s":
                continue
            note = inp("note (optional): ").strip()
            key = trial_key(r)
            f.write(json.dumps({"key": key, "run": Path(run_dir).name, "judge": judge, "human_pass": ans == "p",
                                "note": note, "split": label_split(key)}) + "\n")
            done += 1
    out(f"Saved {done} labels to {LABELS}")
    return 0


def _judge_fn(judge: str):
    from evals.judges import JUDGES
    return JUDGES[judge]


def run_judge_on_labels(run_dir: str, judge: str, split: str, transform=None,
                        model_fn=None) -> dict[str, tuple[bool, bool]]:
    """key -> (human_pass, judge_pass) for labeled trials in `split` (unparseable verdicts skipped)."""
    from evals.report import load_results
    labels = load_labels(judge)
    by_key = {trial_key(r): r for r in load_results(run_dir)}
    fn = _judge_fn(judge)
    kwargs = {"model_fn": model_fn} if model_fn else {}
    pairs = {}
    for key, lab in labels.items():
        if lab["split"] != split or key not in by_key:
            continue
        traj = by_key[key]["trajectory"]
        if transform:
            traj = transform(traj)
        tag = f"{key}:{transform.__name__}" if transform else key
        verdict = fn(traj, cache_tag=tag, **kwargs).get("pass")
        if verdict is not None:
            pairs[key] = (lab["human_pass"], verdict)
    return pairs


def cmd_validate(run_dir: str, judge: str, model_fn=None) -> dict:
    res = {s: agreement(list(run_judge_on_labels(run_dir, judge, s, model_fn=model_fn).values())) for s in ("judge-dev", "judge-test")}
    t = res["judge-test"]
    lines = [f"## Judge `{judge}`", "", f"Rubric: {RUBRICS[judge]}", "",
             "| split | n | TPR | TNR | accuracy | Cohen's κ |", "|---|---|---|---|---|---|"]
    for s, m in res.items():
        lines.append(f"| {s} | {m['n']} | {m['tpr']:.2f} | {m['tnr']:.2f} | {m['accuracy']:.2f} | {m['kappa']:.2f} |")
    lines += ["", "Confusion matrix on judge-test (positive = FAIL):", "",
              "| | judge FAIL | judge PASS |", "|---|---|---|",
              f"| human FAIL | {t['tp']} | {t['fn']} |", f"| human PASS | {t['fp']} | {t['tn']} |", ""]
    _write_doc_section(judge, "\n".join(lines))
    print("\n".join(lines))
    return res


def cmd_bias(run_dir: str, judge: str, model_fn=None) -> dict:
    out = {}
    base = run_judge_on_labels(run_dir, judge, "judge-dev", model_fn=model_fn)
    for probe in (pad_replies, reverse_evidence):
        pert = run_judge_on_labels(run_dir, judge, "judge-dev", transform=probe, model_fn=model_fn)
        keys = set(base) & set(pert)
        n = len(keys)
        flips = sum(base[k][1] != pert[k][1] for k in keys)
        to_pass = sum((not base[k][1]) and pert[k][1] for k in keys)
        out[probe.__name__] = {"n": n, "flips": flips, "flipped_to_pass": to_pass}
    lines = [f"### Bias checks for `{judge}` (judge-dev labels)", "", "| probe | n | verdict flips | flipped to PASS |",
             "|---|---|---|---|"] + [f"| {k} | {v['n']} | {v['flips']} | {v['flipped_to_pass']} |" for k, v in out.items()]
    _write_doc_section(f"{judge}-bias", "\n".join(lines) + "\n")
    print("\n".join(lines))
    return out


def _write_doc_section(name: str, body: str) -> None:
    """Keep one section per judge in docs/judge-validation.md, replacing older versions."""
    DOC.parent.mkdir(parents=True, exist_ok=True)
    text = DOC.read_text() if DOC.exists() else "# Judge validation\n\nGenerated by `evals/judge_validation.py`.\n"
    start, end = f"<!-- {name} -->", f"<!-- /{name} -->"
    block = f"{start}\n{body}\n{end}"
    if start in text:
        pre, rest = text.split(start, 1)
        text = pre + block + rest.split(end, 1)[1]
    else:
        text += "\n" + block + "\n"
    DOC.write_text(text)


def main(argv=None) -> int:
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT))
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["label", "validate", "bias"])
    p.add_argument("run_dir")
    p.add_argument("--judge", default="claims", choices=list(RUBRICS))
    p.add_argument("--n", type=int, default=50)
    a = p.parse_args(argv)
    if a.command == "label":
        return cmd_label(a.run_dir, a.judge, a.n)
    if a.command == "validate":
        cmd_validate(a.run_dir, a.judge)
    else:
        cmd_bias(a.run_dir, a.judge)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
