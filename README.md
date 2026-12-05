# Customer support agent + evals

A tool-using customer support agent for an online store (orders, cancellations, returns, exchanges, address changes) and the system that measures it. Built from [Project 02 — Agent Evals](https://github.com/rasswanth-lyzr/ship-ai-projects/blob/main/projects/02-agent-evals/BRIEF.md), option A.

The agent is deliberately simple. **The eval system is the project.**

> Status: **M0** (agent + tasks + `make eval`). Headline numbers go here once the full baseline run is done.

## Quick start

```bash
make setup                 # virtualenv + dependencies
cp .env.example .env       # then put your GEMINI_API_KEY in .env (never commit it)
make test                  # offline tests, no key needed
make smoke                 # 3 tasks against the real model
make eval                  # all 114 tasks, 1 trial each, prints the success rate
make eval SPLIT=dev TRIALS=4
```

Each run writes `results/<run_id>/summary.json` (committed) and `trajectories.jsonl` (full logs, git-ignored).

## How it works

```
simulated customer (LLM)  <->  agent loop (LLM + 16 tools)  ->  SQLite store
                                        |
                              trajectory log (every message, tool call, output, tokens, cost, latency)
                                        |
                       graders: final DB state  +  required info communicated
```

- **Agent** (`src/support_agent/agent.py`): a plain loop of model call → tool calls → tool results → repeat, with a step limit. The system prompt is the written store policy (`data/retail/policy.md`).
- **Tools** (`src/support_agent/tools.py`): 8 read tools, 7 write tools and a human hand-off, over a SQLite store (`db.py`). Each trial gets a fresh copy of the database.
- **Simulated customer** (`src/support_agent/user_sim.py`): an LLM playing the task's scenario, as in τ-bench. It ends the chat with `###STOP###`.
- **Models** go through [LiteLLM](https://github.com/BerriAI/litellm), so any provider works. Defaults: `gemini/gemini-3.5-flash` for the agent and `gemini/gemini-3.5-flash-lite` for the customer. Responses are cached on disk in `.cache/` per trial, so re-running a finished trial costs nothing.

## Tasks

`evals/tasks.jsonl` has **114 tasks** converted from τ²-bench's retail domain (`make data`). Each has `id`, `input` (customer scenario), `expected` (reference actions + info the agent must say), `tags` and `split`.

| Split | Tasks | Use |
|---|---|---|
| `dev` | 74 | Everything: reading failures, prompt changes, exemplars, judge tuning |
| `holdout` | 40 (35%) | **Frozen.** Only for reporting. Never used to write prompts or pick examples |

Tags: `category` (exchange, return, modify_items, cancel, multi_action, transfer, info_only, …), `difficulty` (easy ≤3 reference actions, medium ≤6, hard >6) and `adversarial` (the customer pushes for something the policy forbids, or the right answer is a hand-off).

## Grading (M0)

A trial **succeeds** when both pass:

1. **DB state**: the task's reference actions are replayed on a clean database, and the agent's final database must hash to the same state. Wrong item, wrong payment method, a missed or extra change all fail.
2. **Communicated info**: any value the customer asked for (e.g. a refund total) appears in the agent's replies.

Trajectory graders, hallucination checks, a validated LLM judge, pass^k and confidence intervals come in M1–M4.

## Roadmap

- [x] M0 agent + tasks + `make eval`
- [ ] M1 n≥4 trials, flip rate (noise floor), trace logging
- [ ] M2 layered graders (tool selection, args, policy rules, efficiency)
- [ ] M3 hallucination detection
- [ ] M4 judge validation against hand labels
- [ ] M5 failure taxonomy
- [ ] M6 improvement loop with a gated holdout
- [ ] M7 online evals with a simulated user

## Data and credits

Domain data, policy and tasks come from [τ²-bench](https://github.com/sierra-research/tau2-bench) (MIT, Sierra Research), commit `65e418b`; see `data/retail/LICENSE-tau2-bench`. The tools are a port of its retail toolkit onto SQLite, with identical behaviour so the expected states match.
