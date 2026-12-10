# Customer support agent: evals, LLM Ops and auto routing as one system

A tool-using customer support agent for an online store (cancellations, returns, exchanges, order and address changes), plus everything needed to run it like production: an eval system that measures how often it's right and how often it makes things up, a service with SLOs, tracing and a CI eval gate, and a router that sends each conversation to the cheapest model that will handle it.

It follows the "build all three as one system" plan in [ship-ai-projects](https://github.com/rasswanth-lyzr/ship-ai-projects): Project 02 (Agent Evals, option A), Project 01 (LLM Ops, workload C) and Project 03 (Auto Routing).

> **Status:** all three projects are built, covered by 61 offline tests, and running on a laptop: the agent service, Prometheus/Grafana and a self-hosted model on an RTX 3050 with vLLM. **First real numbers are in, but they are tiny** (7 tasks across two runs of one small local model, plus a graded Gemini chat). The full baseline needs several days of free-tier quota; see "Next steps". Every headline number will come with a baseline, a sample size and a CI.

```mermaid
flowchart LR
    U[Customer / simulated customer] --> API["FastAPI service<br/>auth, rate limits, budget"]
    API --> RT{"Router (03)<br/>kNN, model=auto"}
    RT --> GW["Gateway<br/>retries, fallback, breaker"]
    GW --> M1[gemma-4 / flash-lite] & M2[gemini-3.5-flash] & M3[gemini-3.1-pro]
    GW --> M0["Self-hosted vLLM<br/>Qwen2.5-1.5B AWQ, RTX 3050"]
    GW -.->|failover| OR[OpenRouter free model]
    API --> AG["Agent (02)<br/>prompts/agent/vN.yaml + 16 tools"] --> DB[(SQLite store)]
    API --> OBS["Prometheus, Grafana, OTel traces (01)"]
    API --> ON["Online evals: sampled sessions<br/>→ review queue"]
    ON --> DS[(tasks.jsonl, versioned)]
    DS --> EV["Offline evals: graders, judges,<br/>pass^k, CIs (02)"] --> GATE{"Gate: CI + improvement loop"}
    EV --> MX[(Routing matrix)] --> RT
```

## How it works

- **A customer conversation** (`/v1/chat` or `scripts/chat.py`)
  - The service checks the API key, rate limit, input size and the daily budget.
  - It picks a prompt version (stable or canary, from `config/service.yaml`) and a model: the prompt's model, `DEFAULT_MODEL` (e.g. the local vLLM model), or `model="auto"` for the router.
  - The agent reads the policy, calls tools against the store's SQLite database (find user, get order, cancel, return, exchange, change address ...) and answers.
  - Every model call goes through the gateway: timeout, retries with backoff on retryable errors, then the fallback chain (Gemma 4 → OpenRouter free model → Flash-Lite), with a circuit breaker per model.
  - Metrics go to Prometheus, spans to OpenTelemetry, and a sample of finished sessions is graded online; flagged ones land in a review queue.
- **Offline evals** (`make eval`)
  - 114 τ²-bench retail tasks; a simulated customer (an LLM with a hidden goal) talks to the agent.
  - Each trial runs on a fresh copy of the database. Success = the final database matches the reference **and** the agent told the customer what it had to.
  - Trajectory graders (tool choice, arguments, 7 policy rules, loops) and hallucination checks explain *why* a trial failed.
  - `make report`, `make plot`, `make diff` turn runs into tables, charts and paired comparisons with CIs.
- **Improvement loop**
  - Read failures → label them into a taxonomy (`make taxonomy`) → fix the top category in a new prompt version → `make gate` re-runs dev and holdout and promotes only on a significant gain with no category regressing → entry in `CHANGELOG.md`.
  - New failure modes from live traffic become regression tasks; the dataset version is bumped.
- **Release**
  - CI runs the tests on every PR and the eval gate on PRs labelled `run-evals`; `main` publishes a Docker image to GHCR.
  - A new prompt goes out as a canary by editing `config/service.yaml` (hot reload); `make rollback` sends all traffic back to stable.
- **Routing**
  - One eval run per pool model builds a routing matrix (task × model → success, cost).
  - kNN and logistic-regression routers are compared with fixed, static, random and oracle baselines; the chosen router serves `model="auto"`.
- **Self-hosting**
  - vLLM serves an open-weights model on your own GPU (`make vllm`); the agent uses it as `hosted_vllm/<model>`, with the cloud models as fallbacks. `make breakeven` says when that's cheaper than an API.

## First results

![Eval results](docs/images/eval-results.png)

- **Run:** `results/vllm-qwen1.5b-dev5`. Agent = Qwen2.5-1.5B-Instruct (AWQ) on vLLM on an RTX 3050 laptop GPU (4 GB, 1.9 GB used, 8192-token context); simulated customer = Gemma 4 (Gemini API).
- **Success: 0% on 4 dev tasks** (1 more task excluded as an infra error: vLLM stopped mid-run). With n = 4 this only says "a 1.5B model can't do these tasks", which is expected; it's a smoke test of the pipeline, not a benchmark.
- **Why it fails** (pass rate by grader): it never reached the right final database state, never picked the right tools with the right arguments, and passed the hallucination and communicate-info checks only half the time. It did pass the policy and efficiency checks on every task.
- **Chat with the same model** (screenshot below): it found the right user from the email and the right order, but called the user ID an "order number" and said a delivered order was "ready for pickup". The README keeps the transcript as it happened.
- **Chat with Gemini 3.5 Flash** (the default agent model, `docs/images/chat-gemini.png`, 7 model calls): found the right customer and order, said it was delivered, and every detail it gave (tracking number, address, 3 items and prices, $514.48 total, PayPal) matches the store data. No invented facts.
- **Second run:** `results/vllm-qwen1.5b-flashlite-dev3`, the same agent with Gemini 3.5 Flash-Lite as the customer: **0% on 3 dev tasks**, 0 errors, 1.5 minutes, ~22 customer messages. No made-up facts and no wasted steps; 2 of 3 gave the right info and followed policy (one skipped identity verification); tool choice, tool arguments and final database were wrong every time. Typical failure: the customer gave order number, name and zip, the agent said "please wait" twice without calling a tool, then searched for the order without its `#`. The two Qwen runs used different customer models, so they aren't directly comparable.
- **Takeaway:** the whole pipeline works end to end on a laptop GPU; a 1.5B model is too small to be a support agent. Gemini 3.5 Flash got every fact right in the chat test.
- **Not run yet:** a Gemma 4 comparison. Gemma's free tier allows ~16k input tokens per minute and each agent turn sends ~5k, so a normal-speed eval gets 429s in the first conversation. `LLM_TPM_LIMIT=14000` now makes the gateway wait instead; the run is next.
- **Local model speed:** ~34 output tokens/s, ~0.4 s to first token, 2.0 GB of 4 GB VRAM.

## Screenshots

Which images are real and which are not:

- **Real model output:** the two chat screenshots (Gemini 3.5 Flash, and Qwen2.5-1.5B on the local GPU) and the eval chart in "First results".
- **Mock mode (fake model, canned reply, no API calls):** the Grafana, Prometheus and API screenshots. They were taken after a one-off burst of 30 simulated conversations, to show the monitoring stack working. They say nothing about answer quality.
- **Why the Grafana lines drop and then go flat:** every panel is a 5-minute rolling rate. The 30 conversations arrived in a burst and then traffic stopped, so the rate falls off as the burst leaves the window. With no traffic the panels show nothing (Fallback rate: "No data"). On your own machine they only look like this if you send the same burst.
- **Why the latency lines are flat steps:** p50/p95/p99 are estimated from histogram buckets (0.5, 1, 2, 4, 8 s ...). With only a few dozen requests, Prometheus interpolates inside a bucket, so you get straight lines instead of a curve.
- **vLLM shows DOWN in the targets screenshot:** the GPU server wasn't running when it was taken. Prometheus keeps it in the list either way.

- **LLM Ops dashboard (Grafana):** request rate, chat latency p50/p95/p99 against the 30 s SLO, errors by class, fallback rate, tokens and spend per hour.

  ![Grafana dashboard](docs/images/grafana-dashboard.png)

- **Alert rules (Prometheus):** SLO burn rate (fast and slow), p95 latency, cost spike, budget, fallback rate, online hallucination rate.

  ![Prometheus alerts](docs/images/prometheus-alerts.png)

- **Scrape targets:** the agent service is UP. The vLLM target is DOWN in this shot because the GPU server wasn't running yet.

  ![Prometheus targets](docs/images/prometheus-targets.png)

- **API (FastAPI docs):** `/v1/chat`, the OpenAI-compatible `/v1/chat/completions` with `model="auto"`, sessions, health and metrics.

  ![API docs](docs/images/api-docs.png)

- **Chatbot (terminal, `scripts/chat.py`), real conversation with Gemini 3.5 Flash** (the default agent): tool calls are shown inline.

  ![Chat with Gemini](docs/images/chat-gemini.png)

- **Same conversation with Qwen2.5-1.5B on vLLM (local GPU):** same lookups, but the wording mistakes ("order number" for a user ID, "ready for pickup" for a delivered order) are the small model's own.

  ![Chat](docs/images/chat.png)

## Quick start

```bash
make setup                 # virtualenv + dependencies
cp .env.example .env       # put GEMINI_API_KEY in .env (never commit it)
make test                  # offline tests, no key needed  (step-by-step checks: docs/verify.md)
make smoke                 # 3 tasks against the real model
make eval ARGS=--resume    # all 114 tasks; --resume finishes a run interrupted by rate limits
make serve-mock            # API on :8000 with a fake model (no quota used)
make up                    # app + Prometheus (:9090) + Grafana (:3000) via docker compose
```

## Project 02: Agent + evals

| Piece | Where |
|---|---|
| Agent loop, 16 tools over SQLite, simulated customer | `src/support_agent/` |
| 114 tasks (τ²-bench retail), dev 74 / frozen holdout 40 | `evals/tasks.jsonl`, `evals/DATASET_VERSION` |
| Runner: n trials, parallel, cached, resumable, per-trial trajectories | `evals/run.py` |
| Outcome graders: final DB state, required info said | `evals/graders.py` |
| Trajectory graders: tool P/R, arg validity, 7 policy rules, loops | `evals/trajectory_graders.py` |
| Hallucination: fabricated entities and actions (deterministic), claim support (judge) | `evals/hallucination.py`, `evals/judges.py` |
| pass^k, pass@k, bootstrap CIs, McNemar, flip rate, reports and diffs | `evals/stats.py`, `evals/report.py` |
| Judge validation: hand labels, TPR/TNR/κ, bias probes | `evals/judge_validation.py` → `docs/judge-validation.md` |
| Failure taxonomy | `evals/taxonomy.py` → `docs/failure-taxonomy.md` |
| Improvement gate + changelog, regression tasks, exemplar memory | `evals/gate.py`, `evals/regression_tasks.py`, `src/support_agent/exemplars.py` |
| Online evals: simulated live traffic, sampled reference-free grading, review-queue triage | `ops/simulate_traffic.py`, `service/online_eval.py`, `evals/triage_queue.py` |

`success` = final DB state matches the replayed reference actions **and** the required info was communicated. Everything else is diagnostics. Infra errors (rate limits) are excluded and reported separately.

**Leakage rule:** nothing derived from the holdout is used in a fix: labeling, taxonomy review, exemplars and regression drafts all refuse holdout trials.

## Project 01: LLM Ops

- **Service** (`service/app.py`): `/v1/chat` (sessions), `/v1/chat/completions` (OpenAI-compatible, `model="auto"`), `/healthz`, `/readyz`, `/metrics`. API keys, per-key rate limits, input and turn caps, daily USD budget. Every response carries `prompt_version`, `model`, `git_sha` and release track.
- **Versioned prompts** in `prompts/agent/vN.yaml` (template, model, params, tool-description overrides).
- **Gateway** (`src/support_agent/llm.py`): timeouts, retries only on retryable errors with jitter and Retry-After, no retry on 400s, fallback chain, circuit breaker.
- **Canary and rollback**: `config/service.yaml` sets stable/canary prompt and weight; the service hot-reloads it, so `make rollback` needs no rebuild.
- **Observability**: Prometheus metrics, Grafana dashboard `ops/grafana/support-agent.json`, burn-rate, latency, cost-spike, fallback and online-hallucination alerts in `ops/alerts.yml`, OpenTelemetry GenAI spans (set `OTEL_EXPORTER_OTLP_ENDPOINT`, e.g. Langfuse).
- **CI** (`.github/workflows/ci.yml`): tests on every PR; the eval gate runs on PRs labelled `run-evals` and fails on a >2 pt drop or >15% cost/latency rise vs `results/baseline`.
- **Load test**: `ops/k6/load.js`. **Runbook**: `RUNBOOK.md`. **Postmortems**: `postmortems/`. **Drills** (online-eval regression, failover, canary rollback): `docs/drills.md`.
- **Self-hosted model (vLLM)**: serve an open-weights model on your own GPU as `hosted_vllm/<model>`, with Gemini/OpenRouter as fallbacks. Setup for a 4 GB RTX 3050: `ops/vllm/README.md`. `make vllm`, `make vllm-check`, `make breakeven`.

## Project 03: Auto routing

- Pool with dated prices: `config/models.yaml`.
- Routing matrix from per-model eval runs (cost recomputed from actual tokens × price table): `routing/matrix.py`.
- Routers: kNN (TF-IDF, k tuned on val) and logistic regression, against always-cheapest, always-best, random at matched cost, static task-type table and oracle: `routing/routers.py`, `routing/evaluate.py` → `reports/routing.md`, `reports/pareto.png`.
- Splits reuse the eval splits (test = holdout) plus one task type held out as OOD. Reports cost savings at parity, quality vs the static table, oracle gap closed, ECE, overhead and CIs.
- Serving: `model="auto" | "auto:cheap|balanced|quality"`, decision log, next-best fallback, shadow-eval promotion (`make router`), offline demo (`make router-demo`).
- Adding a model with a small calibration run (`--calibration 30`): `docs/adding-a-model.md`.

## Deliverables checklist

Tracked against the "artifacts to commit" lists in the three briefs. `[x]` is done and in this repo; `[ ]` needs real model runs or a recording.

**Project 01: LLM Ops**
- [x] Architecture diagram (Mermaid, above)
- [x] `ops/grafana/*.json` dashboard, Prometheus alerts, docker compose stack
- [x] `RUNBOOK.md` and a postmortem (`postmortems/001-free-tier-quota-blocked-baseline.md`)
- [x] CI with an eval gate (`.github/workflows/ci.yml`) and image publish to GHCR
- [x] Self-hosted serving with vLLM (`ops/vllm/`) and a break-even calculator (`make breakeven`)
- [x] First real run committed (`results/vllm-qwen1.5b-dev5`) with report and chart
- [ ] `README.md` headline numbers, each with a baseline
- [ ] `results/` with baseline and current eval JSON, plus k6 load-test output
- [x] Grafana screenshot (mock traffic, above)
- [ ] Grafana screenshot under real load
- [ ] Link to a CI run where the eval gate blocked a PR
- [ ] 2-minute video of the failover or canary-rollback drill

**Project 02: Agent Evals**
- [x] `evals/tasks.jsonl` (versioned, `DATASET_VERSION`), graders, runner, and `make eval`
- [x] Trajectory graders, hallucination checks, LLM judges and the judge-validation tooling
- [x] Improvement gate and regression-task tooling
- [ ] `README.md` with the improvement chart above the fold
- [ ] `docs/failure-taxonomy.md` with counts and example traces
- [ ] `docs/judge-validation.md` with the agreement table and confusion matrix
- [ ] `CHANGELOG.md` with one entry per improvement iteration
- [ ] Run reports in `results/` (one per version) and a diff between two of them
- [ ] 2-minute video: failing trace → taxonomy label → fix → gate passing

**Project 03: Auto Routing**
- [x] `config/models.yaml` with dated prices, and `make matrix` to rebuild the routing matrix
- [x] Routers behind one interface (kNN, logistic regression, static, random, fixed, oracle)
- [x] Serving code for `model="auto"` with a demo script (`make router-demo`)
- [x] `docs/adding-a-model.md` describing the cold-start procedure
- [ ] `README.md` with the hero plot (cost vs. success) above the fold
- [ ] `reports/` plots regenerated by `make router`

## Next steps (needs real model runs; on the free tier, spread over several days with `--resume`)

1. Comparison runs on 5 dev tasks once the quota resets (Gemma 4 and Gemini 3.5 Flash as the agent), then `make plot RUNS="results/vllm-qwen1.5b-dev5 results/<run>"`.
1. `make smoke`, then a baseline: `make eval ARGS="--resume --out results/baseline"`; commit `results/baseline/{summary,outcomes,report}*`.
2. Noise floor: a second identical run, then `make flip A=results/baseline B=results/baseline-2`.
3. Judges: `make label RUN=results/baseline`, then `make validate-judge RUN=results/baseline`.
4. Error analysis: `make taxonomy RUN=results/baseline`; fix the top category in `prompts/agent/v2.yaml`; `make gate A=... B=...`.
5. Routing: one run per pool model (`--agent-model ... --out results/m-<name>`), `make matrix RUNS="results/m-*"`, `make router`.
6. Service: `make up`, k6 load test, then the three drills in `docs/drills.md`.

## Data and credits

Domain data, policy and tasks come from [τ²-bench](https://github.com/sierra-research/tau2-bench) (MIT, Sierra Research), commit `65e418b`; see `data/retail/LICENSE-tau2-bench`. The tools are a port of its retail toolkit onto SQLite with identical behaviour, so expected states match.
