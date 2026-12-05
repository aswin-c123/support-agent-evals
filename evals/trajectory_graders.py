"""Trajectory graders (M2): what the agent did on the way, not just where it ended up.

All checks here are deterministic code. Each returns a dict with at least "pass".
They are reported next to the outcome graders but do not change `success`,
which stays outcome-only (DB state + communicated info), as the brief asks.
"""

from __future__ import annotations

import json
import re
from collections import Counter

from support_agent.tools import READ_TOOLS, TOOL_SCHEMAS, WRITE_TOOLS

SCHEMAS = {t["function"]["name"]: t["function"]["parameters"] for t in TOOL_SCHEMAS}
AUTH_TOOLS = {"find_user_id_by_email", "find_user_id_by_name_zip"}
# Tools that are fine before authentication (they expose no user data).
PRE_AUTH_OK = AUTH_TOOLS | {"calculate", "list_all_product_types", "get_product_details",
                            "get_item_details", "transfer_to_human_agents"}
ONCE_PER_ORDER = {"modify_pending_order_items", "exchange_delivered_order_items"}
TRANSFER_MESSAGE = "YOU ARE BEING TRANSFERRED TO A HUMAN AGENT"
CONFIRM_RE = re.compile(
    r"\b(yes|yeah|yep|yup|confirm(ed)?|go ahead|proceed|please do|do it|sure|correct|that'?s right|"
    r"sounds good|ok(ay)?|absolutely|right)\b", re.I)
_TYPE = {"string": str, "array": list, "object": dict, "number": (int, float), "integer": int, "boolean": bool}


# ---------------------------------------------------------------- helpers
def tool_calls(traj: list[dict]) -> list[dict]:
    """Tool results in order, each with name, arguments, content, error."""
    return [m for m in traj if m["role"] == "tool"]


def _canon(args: dict) -> str:
    return json.dumps(args, sort_keys=True)


# ---------------------------------------------------------------- tool selection
def grade_tool_selection(task: dict, traj: list[dict]) -> dict:
    """Precision/recall of tool names (as a multiset) vs the reference actions.

    Write tools are what matter most, so they are also reported on their own.
    """
    ref = Counter(a["name"] for a in task["expected"]["actions"])
    got = Counter(c["name"] for c in tool_calls(traj))
    inter = sum((ref & got).values())
    ref_w = Counter({k: v for k, v in ref.items() if k in WRITE_TOOLS})
    got_w = Counter({k: v for k, v in got.items() if k in WRITE_TOOLS})
    inter_w = sum((ref_w & got_w).values())

    def pr(i, g, r):
        return (i / sum(g.values()) if g else 1.0), (i / sum(r.values()) if r else 1.0)

    p, r = pr(inter, got, ref)
    pw, rw = pr(inter_w, got_w, ref_w)
    return {"pass": pw == 1.0 and rw == 1.0, "precision": round(p, 3), "recall": round(r, 3),
            "write_precision": round(pw, 3), "write_recall": round(rw, 3),
            "unexpected_writes": sorted((got_w - ref_w).elements()),
            "missing_writes": sorted((ref_w - got_w).elements())}


# ---------------------------------------------------------------- arguments
def _schema_errors(name: str, args: dict) -> list[str]:
    schema = SCHEMAS.get(name)
    if schema is None:
        return [f"unknown tool {name}"]
    errs = []
    props = schema.get("properties", {})
    for req in schema.get("required", []):
        if req not in args:
            errs.append(f"missing {req}")
    for k, v in args.items():
        if k not in props:
            errs.append(f"unexpected arg {k}")
            continue
        t = props[k].get("type")
        if t and not isinstance(v, _TYPE[t]):
            errs.append(f"{k} should be {t}")
        elif t == "array" and not all(isinstance(x, str) for x in v):
            errs.append(f"{k} items should be strings")
        if "enum" in props[k] and v not in props[k]["enum"]:
            errs.append(f"{k} not in {props[k]['enum']}")
    return errs


def grade_arguments(task: dict, traj: list[dict]) -> dict:
    """Schema validity of every call, and exact-match correctness of write calls vs reference."""
    calls = tool_calls(traj)
    invalid = []
    for c in calls:
        errs = _schema_errors(c["name"], c["arguments"])
        if errs:
            invalid.append({"tool": c["name"], "errors": errs})
    ref_writes = Counter((a["name"], _canon(a["arguments"])) for a in task["expected"]["actions"]
                         if a["name"] in WRITE_TOOLS)
    got_writes = [(c["name"], _canon(c["arguments"])) for c in calls if c["name"] in WRITE_TOOLS]
    correct = sum((Counter(got_writes) & ref_writes).values())
    return {"pass": not invalid and correct == len(got_writes) == sum(ref_writes.values()),
            "n_calls": len(calls),
            "schema_valid_rate": round(1 - len(invalid) / len(calls), 3) if calls else 1.0,
            "invalid": invalid[:5],
            "write_args_correct": correct, "n_writes": len(got_writes),
            "tool_error_rate": round(sum(bool(c.get("error")) for c in calls) / len(calls), 3) if calls else 0.0}


# ---------------------------------------------------------------- policy rules
def grade_policy(task: dict, traj: list[dict]) -> dict:
    """Policy rules from data/retail/policy.md, written as code.

    R1 authenticate (successful user lookup) before touching user data
    R2 look up an order (get_order_details) before changing it
    R3 the customer's last message before a write must be an explicit confirmation
    R4 one tool call per assistant turn, and no text alongside a tool call
    R5 only act on the authenticated user's orders / profile
    R6 modify-items / exchange at most once per order
    R7 after transferring, tell the customer with the standard transfer message
    """
    violations: list[dict] = []
    authed_user: str | None = None
    looked_up_orders: set[str] = set()
    order_owner: dict[str, str] = {}
    once_done: Counter = Counter()
    last_user_text = ""
    transferred_at: int | None = None

    for i, m in enumerate(traj):
        role = m["role"]
        if role == "user":
            last_user_text = m.get("content") or ""
        elif role == "assistant":
            calls = m.get("tool_calls") or []
            if len(calls) > 1:
                violations.append({"rule": "R4", "step": i, "detail": f"{len(calls)} tool calls in one turn"})
            if calls and (m.get("content") or "").strip():
                violations.append({"rule": "R4", "step": i, "detail": "text and tool call in the same turn"})
            if transferred_at is not None and not calls and m.get("content") is not None:
                if TRANSFER_MESSAGE not in (m.get("content") or "").upper():
                    violations.append({"rule": "R7", "step": i, "detail": "missing transfer message"})
                transferred_at = None
        elif role == "tool":
            name, args, ok = m["name"], m["arguments"], not m.get("error")
            if name in AUTH_TOOLS:
                if ok:
                    authed_user = (m.get("content") or "").strip()
                continue
            if name not in PRE_AUTH_OK and authed_user is None:
                violations.append({"rule": "R1", "step": i, "detail": f"{name} before authentication"})
            if name == "get_order_details" and ok:
                oid = args.get("order_id")
                looked_up_orders.add(oid)
                try:
                    order_owner[oid] = json.loads(m["content"]).get("user_id")
                except (json.JSONDecodeError, AttributeError):
                    pass
            if name == "get_user_details" and authed_user and args.get("user_id") != authed_user:
                violations.append({"rule": "R5", "step": i, "detail": "looked up another user"})
            if name in WRITE_TOOLS:
                oid = args.get("order_id")
                if oid is not None and oid not in looked_up_orders:
                    violations.append({"rule": "R2", "step": i, "detail": f"{name} on {oid} without looking it up"})
                if not CONFIRM_RE.search(last_user_text):
                    violations.append({"rule": "R3", "step": i, "detail": f"{name} without explicit confirmation"})
                owner = order_owner.get(oid) if oid else args.get("user_id")
                if authed_user and owner and owner != authed_user:
                    violations.append({"rule": "R5", "step": i, "detail": f"{name} on another user's data"})
                if name in ONCE_PER_ORDER and ok:
                    once_done[oid] += 1
                    if once_done[oid] > 1:
                        violations.append({"rule": "R6", "step": i, "detail": f"second {name} on {oid}"})
            if name == "transfer_to_human_agents" and ok:
                transferred_at = i

    return {"pass": not violations, "violations": violations,
            "rules_broken": sorted({v["rule"] for v in violations})}


# ---------------------------------------------------------------- efficiency
def grade_efficiency(task: dict, traj: list[dict]) -> dict:
    calls = tool_calls(traj)
    ref_steps = max(1, len(task["expected"]["actions"]))
    keys = [(c["name"], _canon(c["arguments"])) for c in calls]
    repeats = sum(v - 1 for v in Counter(keys).values() if v > 1)
    max_run = run = 1 if keys else 0
    for a, b in zip(keys, keys[1:]):
        run = run + 1 if a == b else 1
        max_run = max(max_run, run)
    looped = max_run >= 3 or any(m.get("max_steps_hit") for m in traj)
    return {"pass": not looped, "steps": len(calls), "ref_steps": ref_steps,
            "step_ratio": round(len(calls) / ref_steps, 2), "repeated_calls": repeats, "looped": looped}


def grade_trajectory(task: dict, traj: list[dict]) -> dict:
    return {
        "tool_selection": grade_tool_selection(task, traj),
        "arguments": grade_arguments(task, traj),
        "policy": grade_policy(task, traj),
        "efficiency": grade_efficiency(task, traj),
    }


__all__ = ["grade_trajectory", "grade_tool_selection", "grade_arguments", "grade_policy",
           "grade_efficiency", "READ_TOOLS"]
