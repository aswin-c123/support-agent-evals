"""Exemplar memory (an M6 fix option): retrieve similar successful trajectories as few-shot hints.

    python -m support_agent.exemplars build results/<run> exemplars/v1.jsonl

Only successful DEV-split trials are stored; building from holdout trials is refused
(leakage rule). At runtime the agent retrieves the k most similar exemplars to the
customer's first message (TF-IDF cosine, no extra model calls) and adds them to its
system prompt.
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z]+", (text or "").lower())


def summarize_trajectory(traj: list[dict]) -> dict:
    first_user = next((m["content"] for m in traj if m["role"] == "user"), "")
    steps = [m["name"] for m in traj if m["role"] == "tool" and not m.get("error")]
    return {"request": first_user, "tool_sequence": steps}


class ExemplarStore:
    def __init__(self, items: list[dict]):
        self.items = items
        docs = [Counter(_tokens(it["request"])) for it in items]
        df = Counter(w for d in docs for w in d)
        n = max(1, len(docs))
        self.idf = {w: math.log((1 + n) / (1 + c)) + 1 for w, c in df.items()}
        self.vecs = [self._vec(d) for d in docs]

    def _vec(self, counts: Counter) -> dict[str, float]:
        v = {w: c * self.idf.get(w, 0.0) for w, c in counts.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {w: x / norm for w, x in v.items()}

    @classmethod
    def load(cls, path: str | Path) -> "ExemplarStore":
        return cls([json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()])

    def search(self, query: str, k: int = 2, exclude_task: str | None = None) -> list[dict]:
        q = self._vec(Counter(_tokens(query)))
        scored = []
        for it, v in zip(self.items, self.vecs):
            if exclude_task and it.get("task_id") == exclude_task:
                continue
            scored.append((sum(q.get(w, 0.0) * x for w, x in v.items()), it))
        scored.sort(key=lambda s: -s[0])
        return [it for s, it in scored[:k] if s > 0]

    @staticmethod
    def format(exemplars: list[dict]) -> str:
        if not exemplars:
            return ""
        lines = ["\n<examples>", "Past conversations handled correctly (for the steps to follow, not the data):"]
        for e in exemplars:
            lines.append(f"- Customer: {e['request'][:300]}\n  Steps: {' -> '.join(e['tool_sequence'])}")
        lines.append("</examples>")
        return "\n".join(lines)


def build(run_dir: str, out_path: str) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evals.report import load_results
    items, skipped = [], 0
    for r in load_results(run_dir):
        if r["split"] != "dev":
            skipped += 1
            continue
        if r["success"] and r.get("status") != "error":
            items.append({"task_id": r["task_id"], **summarize_trajectory(r["trajectory"])})
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text("\n".join(json.dumps(i) for i in items) + "\n")
    print(f"Wrote {len(items)} exemplars to {out_path} ({skipped} non-dev trials ignored)")
    return len(items)


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "build":
        print(__doc__)
        raise SystemExit(2)
    build(sys.argv[2], sys.argv[3])
