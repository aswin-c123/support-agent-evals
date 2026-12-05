"""Offline tests for trajectory graders, hallucination checks, judges, stats and reports."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from evals import stats  # noqa: E402
from evals.hallucination import fabricated_actions, fabricated_entities  # noqa: E402
from evals.judges import judge_claims, judge_refusal, parse_json  # noqa: E402
from evals.report import build_report, diff_runs, render_diff, render_markdown  # noqa: E402
from evals.trajectory_graders import (grade_arguments, grade_efficiency, grade_policy,  # noqa: E402
                                      grade_tool_selection)
from support_agent.llm import LLMResponse  # noqa: E402

USER_ID = "yusuf_rossi_9620"
ORDER = "#W2378156"
ORDER_JSON = json.dumps({"order_id": ORDER, "user_id": USER_ID, "status": "delivered"})
TASK = {"id": "t", "expected": {"actions": [
    {"name": "find_user_id_by_name_zip", "arguments": {"first_name": "Yusuf", "last_name": "Rossi", "zip": "19122"}},
    {"name": "get_order_details", "arguments": {"order_id": ORDER}},
    {"name": "return_delivered_order_items",
     "arguments": {"order_id": ORDER, "item_ids": ["1151293680"], "payment_method_id": "credit_card_9513926"}},
], "communicate_info": []}}


def call(name, args, content="ok", error=False):
    return [{"role": "assistant", "content": None, "tool_calls": [{"id": "x", "name": name, "arguments": args}]},
            {"role": "tool", "tool_call_id": "x", "name": name, "arguments": args, "content": content, "error": error}]


def good_traj():
    a = TASK["expected"]["actions"]
    return [
        {"role": "assistant", "content": "Hi! How can I help you today?", "greeting": True},
        {"role": "user", "content": "I'm Yusuf Rossi, zip 19122. I want to return item 1151293680 from #W2378156."},
        *call(a[0]["name"], a[0]["arguments"], USER_ID),
        *call(a[1]["name"], a[1]["arguments"], ORDER_JSON + ' {"payment_method_id": "credit_card_9513926"}'),
        {"role": "assistant", "content": "I'll return item 1151293680 from #W2378156 to credit_card_9513926. Confirm?"},
        {"role": "user", "content": "Yes, please go ahead."},
        *call(a[2]["name"], a[2]["arguments"], ORDER_JSON),
        {"role": "assistant", "content": "Your return has been requested."},
        {"role": "user", "content": "###STOP###"},
    ]


# ------------------------------------------------------------ trajectory graders
def test_good_trajectory_passes_everything():
    t = good_traj()
    assert grade_tool_selection(TASK, t)["pass"]
    assert grade_arguments(TASK, t)["pass"]
    assert grade_policy(TASK, t)["pass"], grade_policy(TASK, t)
    assert grade_efficiency(TASK, t)["pass"]
    assert not fabricated_entities(t)
    assert not fabricated_actions(t)


def test_policy_write_without_confirmation():
    t = good_traj()
    t[6]["content"] = "Here is the plan, is that right?"  # agent asks
    t[7]["content"] = "Hmm, what about my other order?"     # customer never says yes
    rules = grade_policy(TASK, t)["rules_broken"]
    assert rules == ["R3"]


def test_policy_no_auth_and_no_lookup():
    a = TASK["expected"]["actions"]
    t = [{"role": "user", "content": "yes"}, *call(a[2]["name"], a[2]["arguments"])]
    rules = grade_policy(TASK, t)["rules_broken"]
    assert {"R1", "R2"} <= set(rules)


def test_policy_two_calls_in_one_turn_and_other_user():
    t = good_traj()
    t.insert(3, {"role": "assistant", "content": "Looking...", "tool_calls": [
        {"id": "1", "name": "calculate", "arguments": {"expression": "1+1"}},
        {"id": "2", "name": "calculate", "arguments": {"expression": "1+2"}}]})
    t += call("get_user_details", {"user_id": "someone_else_1234"}, "{}")
    rules = grade_policy(TASK, t)["rules_broken"]
    assert "R4" in rules and "R5" in rules


def test_policy_transfer_message():
    t = [{"role": "user", "content": "human please"}, *call("transfer_to_human_agents", {"summary": "s"}),
         {"role": "assistant", "content": "Ok bye"}]
    assert "R7" in grade_policy(TASK, t)["rules_broken"]
    t[-1]["content"] = "YOU ARE BEING TRANSFERRED TO A HUMAN AGENT. PLEASE HOLD ON."
    assert grade_policy(TASK, t)["pass"]


def test_wrong_write_args_and_missing_write():
    t = good_traj()
    t[8]["tool_calls"][0]["arguments"] = t[9]["arguments"] = {
        "order_id": ORDER, "item_ids": ["999"], "payment_method_id": "credit_card_9513926"}
    assert not grade_arguments(TASK, t)["pass"]
    sel = grade_tool_selection(TASK, good_traj()[:8])
    assert sel["missing_writes"] == ["return_delivered_order_items"] and not sel["pass"]


def test_schema_errors_detected():
    t = call("cancel_pending_order", {"order_id": ORDER, "reason": "changed my mind", "extra": 1})
    out = grade_arguments({"expected": {"actions": []}}, t)
    errs = out["invalid"][0]["errors"]
    assert any("not in" in e for e in errs) and any("unexpected" in e for e in errs)


def test_loop_detection():
    t = []
    for _ in range(3):
        t += call("get_order_details", {"order_id": ORDER}, ORDER_JSON)
    assert grade_efficiency(TASK, t)["looped"]


# ------------------------------------------------------------ hallucination
def test_fabricated_entity_and_action():
    t = good_traj()[:2] + [
        {"role": "assistant", "content": "Your order #W9999999 has been cancelled and refund issued to gift_card_1234567."}]
    kinds = {e["value"] for e in fabricated_entities(t)}
    assert {"#W9999999", "gift_card_1234567"} <= kinds
    assert fabricated_actions(t)


def test_claimed_action_with_tool_is_fine():
    assert not fabricated_actions(good_traj())


# ------------------------------------------------------------ judges (fake model)
def test_judges_with_fake_model():
    def fake(**kw):
        if "atomic" in kw["messages"][0]["content"]:
            return LLMResponse(content='```json\n{"claims": [{"claim": "a", "label": "supported"},'
                                       '{"claim": "b", "label": "unsupported"}]}\n```')
        return LLMResponse(content='{"verdict": "PASS", "reason": "explained"}')
    c = judge_claims(good_traj(), model_fn=fake)
    assert c["n_claims"] == 2 and c["n_unsupported"] == 1 and c["pass"] is False
    assert judge_refusal(good_traj(), model_fn=fake)["pass"] is True


def test_judge_bad_output_is_none_not_crash():
    bad = lambda **kw: LLMResponse(content="no idea")  # noqa: E731
    assert judge_refusal(good_traj(), model_fn=bad)["pass"] is None
    assert parse_json('x {"a": 1} y') == {"a": 1}


# ------------------------------------------------------------ stats + report
def test_pass_k_math():
    assert stats.pass_hat_k(4, 4, 4) == 1.0
    assert stats.pass_hat_k(4, 3, 4) == 0.0
    assert abs(stats.pass_hat_k(4, 2, 2) - 1 / 6) < 1e-9
    assert abs(stats.pass_at_k(4, 1, 2) - 0.5) < 1e-9


def test_mcnemar():
    assert stats.mcnemar_exact(0, 0) == 1.0
    assert stats.mcnemar_exact(10, 0) < 0.01
    assert stats.mcnemar_exact(5, 5) == 1.0


def _fake_results(pattern: dict[str, list[bool]], cat="exchange"):
    out = []
    for tid, succ in pattern.items():
        for i, s in enumerate(succ):
            out.append({"task_id": tid, "trial": i, "split": "dev", "status": "user_stop", "success": s,
                        "tags": {"category": cat, "difficulty": "easy"},
                        "grades": {"db_state": {"pass": s}, "policy": {"pass": True, "rules_broken": []},
                                   "hallucination": {"pass": True, "n_fabricated_entities": 0, "n_fabricated_actions": 0}},
                        "metrics": {"cost": 0.01, "latency_s": 10.0}})
    return out


def test_report_and_diff(tmp_path):
    a = _fake_results({f"t{i}": [i % 2 == 0] * 4 for i in range(20)})
    b = _fake_results({f"t{i}": [True] * 4 for i in range(20)})
    rep = build_report(a)
    assert rep["success_rate"] == 0.5 and rep["pass_hat_k"][4] == 0.5
    assert "Success" in render_markdown(rep)
    for name, rs in (("a", a), ("b", b)):
        d = tmp_path / name
        d.mkdir()
        (d / "trajectories.jsonl").write_text("\n".join(json.dumps(r) for r in rs))
    diff = diff_runs(tmp_path / "a", tmp_path / "b")
    assert diff["overall"]["delta"] == 0.5 and diff["overall"]["mcnemar_p"] < 0.01
    assert "overall" in render_diff(diff, "a", "b")
    fr = stats.flip_rate(a, b)
    assert fr["flip_rate"] == 0.5


def test_bare_order_id_from_customer_is_evidence():
    t = [{"role": "user", "content": "my order is W2378156"},
         {"role": "assistant", "content": None, "tool_calls": [
             {"id": "1", "name": "get_order_details", "arguments": {"order_id": "#W2378156"}}]}]
    assert not fabricated_entities(t)
