# Drills

Record each drill's date, numbers and screenshots here; they're the evidence the specs ask for.

## 1. Online-eval regression drill (Project 02, M7)

Goal: a deliberately degraded agent shows up on the online dashboard and lands in the review queue.

1. `make up` (app + Prometheus + Grafana). Put `SERVICE_API_KEYS=<key>` in `.env`.
2. Baseline traffic on the stable prompt:
   `python -m ops.simulate_traffic --key <key> --n 10`
3. In `config/service.yaml` set `canary: drill-degraded` and `canary_weight: 0.5` (hot reload, no restart).
   `prompts/agent/drill-degraded.yaml` tells the agent to guess instead of admitting it doesn't know, and makes order lookups and confirmations optional.
4. More traffic: `python -m ops.simulate_traffic --key <key> --n 20`.
5. Check:
   - Grafana "Online evals: failing share by grader" and "Requests by release track" show the canary failing more.
   - `python -m evals.triage_queue --stats` shows flagged sessions with `prompt_version: drill-degraded`.
   - The alert `OnlineHallucinationRateHigh` fires if it lasts 15 minutes.
6. Roll back: `make rollback`. Triage the queue: `python -m evals.triage_queue`.

To cut cost on the free tier, set `ONLINE_EVAL_SAMPLE_RATE=1.0` so every session is graded. The online graders are code, so grading costs no model calls.

## 2. Provider failover drill (Project 01, M2)

Needs `OPENROUTER_API_KEY` in `.env`; `/readyz` → `fallbacks_active` must list the OpenRouter model.

1. Put a deliberately wrong `GEMINI_API_KEY` in `.env` and restart the app. Every Gemini model now fails with an auth error, like a Google outage.
2. Send traffic (`make traffic KEY=... N=5`). Requests should still succeed, `meta.models_used` should show the OpenRouter model, Grafana "Fallback rate" should jump, and `/readyz` should list the Gemini models under `circuits_open`.
3. Restore the key. Note: the simulated customer also uses Gemini, so for this drill run it with `--user-model openrouter/...` or `--scripted-user`.

## 3. Canary rollback drill (Project 01, M5)

1. Write the rollback criteria first, e.g. "canary p95 latency more than 1.5x stable, or online failing share more than 2x stable, over 20 sessions".
2. Set a canary (`canary: v2`, `canary_weight: 0.1`), send traffic, and compare the tracks in Grafana.
3. If it breaks the criteria: `make rollback` (no rebuild). Note the time from decision to recovery.
