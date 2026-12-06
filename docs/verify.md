# How to run and verify everything

Steps marked **free** make no model calls. Steps marked **uses quota** call Gemini. On the free tier each Gemini model allows about **20 requests a day**, and one support conversation uses about 10–16. Run the quota steps one at a time and stop when you hit the limit; the next day's quota resets at midnight Pacific.

Tip: the simulated customer and the agent use separate models, so they use separate quotas. If one runs out, point the customer at Gemma: add `USER_MODEL=gemini/gemma-4-26b-a4b-it` to `.env`.

## 0. Set up (once)

Needs Python 3.11+ and git. `make` is on macOS/Linux; on Windows use WSL, or run the `python ...` command shown next to each step.

```bash
git clone https://github.com/aswin-c123/support-agent-evals.git
cd support-agent-evals
make setup                      # or: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env            # then edit .env: GEMINI_API_KEY, OPENROUTER_API_KEY, OPENROUTER_FALLBACK_MODEL
```

## 1. Everything is wired correctly (free)

```bash
make test                       # or: .venv/bin/python -m pytest -q tests
```
**Works if:** the last line says `55 passed` (the number grows as tests are added) and nothing failed. This exercises the agent, tools, graders, reports, gate, service, router and failover with fake models.

## 2. The chatbot itself (uses quota: ~3–6 calls per message)

```bash
.venv/bin/python scripts/chat.py --mock     # free: checks the plumbing
.venv/bin/python scripts/chat.py            # live Gemini
```
Type: `Hi, my email is noah.brown7922@example.com. What orders do I have?`

**Works if:** you see `[tool] find_user_id_by_email(...) -> noah_brown_6181`, then `get_user_details`, and the agent mentions order **#W7678072**. Then try `Cancel it, I ordered by mistake`: that order is already delivered, so per the policy it should look it up and **refuse to cancel**, offering a return or exchange instead. Then say `OK, return it`: it should list the item and payment method and **ask you to confirm (yes) before returning**. Type `quit` to stop.

## 3. Project 02, Agent evals (uses quota: ~16 calls per task)

```bash
make eval ARGS="--limit 1 --out results/check"     # or: .venv/bin/python -m evals.run --limit 1 --out results/check
```
**Works if:** it prints `[1/1] PASS retail_0 trial=0` (FAIL is also a valid result; `ERR` means a rate limit or key problem), then a category table and `Success rate: ...`, and writes `results/check/report.md`.

Look at what happened in that conversation, step by step:
```bash
.venv/bin/python -m evals.show results/check retail_0 0
```
**Works if:** you see the conversation, every tool call, and grades for `db_state`, `policy`, `hallucination`, and so on.

The full baseline (114 tasks) takes days on the free tier. Run this once a day until it reports 0 infra errors:
`make eval ARGS="--resume --out results/baseline"`

## 4. Project 01, the service (free in mock mode)

```bash
make serve-mock                 # or: LLM_MODE=mock PYTHONPATH=src:. .venv/bin/python -m uvicorn service.app:app --port 8000
```
In a second terminal:
```bash
curl localhost:8000/readyz
curl -X POST localhost:8000/v1/chat -H 'Content-Type: application/json' -d '{"message":"I want to return my lamp"}'
curl localhost:8000/metrics | grep app_requests_total
```
**Works if:** `/readyz` shows `"ready": true` and `fallbacks_active`, the chat reply has `meta.prompt_version`, `meta.git_sha` and `meta.track`, and `app_requests_total` counts your request.

Live: stop it and run `make serve`, then send the same chat request (uses quota). `/readyz` should list the OpenRouter model under `fallbacks_active`.

Dashboards (needs Docker): `make up`, then open Grafana at http://localhost:3000 (admin/admin) → dashboard "Support agent". Prometheus is at http://localhost:9090 → Alerts.

Rollback check (free): set `canary: drill-degraded` and `canary_weight: 1.0` in `config/service.yaml`. New chats now show `"track": "canary"`. Run `make rollback` and they go back to `"stable"`, with no restart.

## 5. Project 03, routing (free until you have real results)

Without a trained router the service still works and says so:
```bash
curl -X POST localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"auto","messages":[{"role":"user","content":"exchange my keyboard"}]}'
```
**Works if:** `x_router.reason` says `cold start`. The router logic itself is checked by `make test` on a synthetic matrix.

The real router needs one eval run per pool model (see `config/models.yaml`), which takes days on the free tier:
```bash
make eval ARGS="--agent-model gemini/gemini-3.1-flash-lite --resume --out results/m-flash-lite"
# ... repeat for each model in config/models.yaml
make matrix RUNS="results/m-*"
make router                     # writes reports/routing.md and reports/pareto.png
make router-demo
```
**Works if:** `reports/routing.md` has the baselines table and the hero plot, and after `make router` the cold-start request above returns a real `chosen_model` and a `router_version`.

## 6. The three together (uses quota)

With `make serve` (live) running:
```bash
make traffic KEY= N=3           # 3 simulated customers through the service
.venv/bin/python -m evals.triage_queue --stats
```
**Works if:** traffic prints `"conversations": 3` with `user_stop` statuses, and Grafana shows the requests. If online evals flag any session, it appears in the triage stats. Then follow `docs/drills.md`.
