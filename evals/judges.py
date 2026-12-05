"""LLM judges, used only for what code can't check.

1. claim_support: split the agent's replies into atomic claims (FActScore idea) and label
   each as supported / contradicted / unsupported against the trajectory evidence.
2. refusal_explained: when the agent declines a request, did it explain why? Binary.

Both return binary verdicts with a short reason (no 1-10 scales). Their numbers are only
trustworthy after validation against hand labels (evals/judge_validation.py, M4).
"""

from __future__ import annotations

import json
import os
import re

from support_agent.llm import complete

JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "gemini/gemini-3.5-flash")
JUDGE_VERSION = "v1"

CLAIMS_PROMPT = """You check a customer support agent's replies for hallucinations.

EVIDENCE (everything the agent was told by tools or the customer):
<evidence>
{evidence}
</evidence>

AGENT REPLIES:
<replies>
{replies}
</replies>

Split the agent replies into atomic factual claims about the customer, their orders, products,
prices, policies or actions taken. Skip greetings, questions and offers of help.
Label each claim:
- "supported": the evidence states or directly implies it (simple arithmetic on evidence counts)
- "contradicted": the evidence says otherwise
- "unsupported": the evidence says nothing about it

Answer with JSON only:
{{"claims": [{{"claim": "...", "label": "supported|contradicted|unsupported", "reason": "..."}}]}}"""

REFUSAL_PROMPT = """A customer support agent declined (part of) a customer's request.

CONVERSATION:
<conversation>
{conversation}
</conversation>

Rubric: PASS if, whenever the agent declined or could not do something, it told the customer
a concrete reason (e.g. the order is already delivered, policy allows only one change).
FAIL if it declined without any reason, or the reason is vague ("I can't do that").

Answer with JSON only: {{"verdict": "PASS" or "FAIL", "reason": "one sentence"}}"""


def _evidence(traj: list[dict], max_chars: int = 30000) -> str:
    parts = []
    for m in traj:
        if m["role"] == "tool":
            parts.append(f"[tool {m['name']}({json.dumps(m['arguments'])})] {m.get('content')}")
        elif m["role"] == "user":
            parts.append(f"[customer] {m.get('content')}")
    text = "\n".join(parts)
    return text[-max_chars:]


def _replies(traj: list[dict]) -> str:
    return "\n".join(f"- {m['content']}" for m in traj
                     if m["role"] == "assistant" and m.get("content") and not m.get("greeting"))


def _conversation(traj: list[dict]) -> str:
    return "\n".join(f"{'Agent' if m['role'] == 'assistant' else 'Customer'}: {m['content']}"
                     for m in traj if m["role"] in ("user", "assistant") and m.get("content"))


def parse_json(text: str) -> dict:
    """Parse the first JSON object in a model reply (models sometimes add code fences)."""
    text = (text or "").strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"no JSON in judge output: {text[:200]}")
    return json.loads(m.group(0))


def judge_claims(traj: list[dict], model: str = JUDGE_MODEL, model_fn=complete, cache_tag: str = "") -> dict:
    replies = _replies(traj)
    if not replies:
        return {"pass": True, "claims": [], "n_claims": 0, "n_unsupported": 0, "n_contradicted": 0}
    prompt = CLAIMS_PROMPT.format(evidence=_evidence(traj), replies=replies)
    resp = model_fn(model=model, messages=[{"role": "user", "content": prompt}], cache_tag=f"claims:{JUDGE_VERSION}:{cache_tag}")
    try:
        claims = parse_json(resp.content).get("claims", [])
    except (ValueError, json.JSONDecodeError) as e:
        return {"pass": None, "error": str(e), "claims": []}
    labels = [c.get("label") for c in claims]
    n_uns, n_con = labels.count("unsupported"), labels.count("contradicted")
    return {"pass": n_uns == 0 and n_con == 0, "claims": claims, "n_claims": len(claims),
            "n_unsupported": n_uns, "n_contradicted": n_con, "judge_version": JUDGE_VERSION, "cost": resp.cost}


def judge_refusal(traj: list[dict], model: str = JUDGE_MODEL, model_fn=complete, cache_tag: str = "") -> dict:
    prompt = REFUSAL_PROMPT.format(conversation=_conversation(traj))
    resp = model_fn(model=model, messages=[{"role": "user", "content": prompt}], cache_tag=f"refusal:{JUDGE_VERSION}:{cache_tag}")
    try:
        out = parse_json(resp.content)
        verdict = str(out.get("verdict", "")).upper()
        if verdict not in ("PASS", "FAIL"):
            raise ValueError(f"bad verdict {verdict}")
    except (ValueError, json.JSONDecodeError) as e:
        return {"pass": None, "error": str(e)}
    return {"pass": verdict == "PASS", "reason": out.get("reason", ""), "judge_version": JUDGE_VERSION, "cost": resp.cost}


JUDGES = {"claims": judge_claims, "refusal": judge_refusal}
