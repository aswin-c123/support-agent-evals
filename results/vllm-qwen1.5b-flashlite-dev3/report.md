# Eval report: vllm-qwen1.5b-flashlite-dev3

Agent `hosted_vllm/Qwen/Qwen2.5-1.5B-Instruct-AWQ`, user `gemini/gemini-3.5-flash-lite`, prompt `v1`, split `dev`, trials/task 1.

**Success: 0.0%** (95% CI 0.0%–0.0%, bootstrap over tasks), 3 trials on 3 tasks, 0 infra errors excluded.

| k | pass^k | pass@k |
|---|---|---|
| 1 | 0.0% | 0.0% |

### By split

| group | trials | success | 95% CI |
|---|---|---|---|
| dev | 3 | 0.0% | 0.0%–0.0% |

### By category

| group | trials | success | 95% CI |
|---|---|---|---|
| exchange | 2 | 0.0% | 0.0%–0.0% |
| return | 1 | 0.0% | 0.0%–0.0% |

### By difficulty

| group | trials | success | 95% CI |
|---|---|---|---|
| hard | 1 | 0.0% | 0.0%–0.0% |
| medium | 2 | 0.0% | 0.0%–0.0% |

### Graders (pass rate)

| grader | pass |
|---|---|
| db_state | 0.0% |
| communicate_info | 66.7% |
| tool_selection | 0.0% |
| arguments | 0.0% |
| policy | 66.7% |
| efficiency | 100.0% |
| hallucination | 100.0% |

### Diagnostics

| metric | value |
|---|---|
| policy_violation_rate | 33.3% |
| fabricated_entity_rate | 0.0% |
| fabricated_action_rate | 0.0% |
| hallucination_rate_judge | n/a |
| claim_unsupported_rate_judge | n/a |
| loop_rate | 0.0% |
| tool_precision | 0.8333 |
| tool_recall | 0.0667 |
| schema_valid_rate | 1.0 |
| step_ratio | 0.1333 |
| total_cost | 0.0 |
| cost_per_success | None |
| latency_p50_s | 22.58 |
| latency_p95_s | 50.34 |

Policy rules broken (trials): R1: 1
