# Runbook

How to carry the pager for the support agent service. Alerts are defined in `ops/alerts.yml`, the dashboard is `ops/grafana/support-agent.json` (Grafana → "Support agent").

First checks for any alert:
1. `curl localhost:8000/readyz` shows config errors, missing keys, open circuits and the current release.
2. Grafana: "Errors by class", "Fallback rate", "Requests by release track".
3. Recent sessions: `GET /v1/sessions/<id>`; failing sampled sessions are in `labels/review_queue.jsonl`.

## SLOBurnRate
**Means:** chat requests are failing fast enough to use the 7-day 1% error budget early (fast = 14x, slow = 6x).
**Check:** "Errors by class". `rate_limited` = our own per-key limit; `quota_exhausted`/`rate_limit` = provider 429s; `auth` = bad key; `provider_5xx`/`timeout` = provider trouble; `budget_exceeded` = the daily cap.
**Mitigate:**
- Provider 429/quota: confirm the fallback chain in `config/service.yaml` has a model with headroom; lower traffic or raise limits; on the free tier, wait for the daily reset (midnight Pacific).
- Bad key: rotate `GEMINI_API_KEY` in `.env` and restart the app container.
- Started after a canary: `make rollback` (no rebuild; the service reloads the file).

## LatencyP95High
**Means:** p95 of a chat turn is over 30 s.
**Check:** "Chat latency" by track (canary vs stable), "Tool calls" (loops make many calls), the slowest trace in Langfuse if tracing is on.
**Mitigate:** roll back a slow canary (`make rollback`); route to a faster model (`default_model` or `auto:cheap`); lower `timeout_s` so dead calls fail over sooner.

## CostSpike
**Means:** spend rate is 3x the 6-hour average, or 80% of the daily budget is used.
**Check:** "Spend per hour" by model and "Tokens per minute": input tokens usually dominate (system prompt + history).
**Mitigate:** route more traffic to cheaper models (`model: auto:cheap`), roll back a canary that uses a bigger model, lower `budget.daily_usd` to cap the damage. The service returns 503 once the daily budget is spent.

## FallbackRateHigh
**Means:** over 20% of calls are served by a fallback model, so the primary is unhealthy or rate-limited.
**Check:** `/readyz` → `circuits_open`; "Errors by class" for the primary model.
**Mitigate:** usually nothing; that's what fallback is for. If it lasts, make the fallback the primary in the prompt file or `default_model`, and check quality on the online-eval panel.

## OnlineHallucinationRateHigh
**Means:** over 10% of sampled sessions mention an id the conversation never showed or claim an action with no tool call.
**Check:** entries in `labels/review_queue.jsonl` with `"failed": ["hallucination", ...]`; compare by `prompt_version`.
**Mitigate:** roll back a recent prompt change; then triage the queue (`python -m evals.taxonomy`), add regression tasks (`python -m evals.regression_tasks`), fix, and gate the fix (`make gate`).
