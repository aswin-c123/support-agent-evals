# 001: First baseline run blocked by retired model and free-tier quota

**Date:** 2026-12-05 · **Severity:** low (no users; development) · **Status:** resolved in code, baseline still pending

## Impact
The first full baseline eval (114 tasks) produced no usable numbers. 38 of 40 trials that started failed with provider errors, and the run reported them as agent failures (2/40 = 5% "success"), which would have been a badly wrong baseline if anyone had trusted it.

## Timeline (UTC)
- 19:5x: smoke test with `gemini/gemini-2.5-flash` fails: 404 "no longer available to new users". Switched default to `gemini-3.5-flash`; that model rejected `temperature`, fixed with `drop_params`.
- 20:0x: 2-task smoke test passes (2/2).
- 20:05: full run started at concurrency 6. Every model call after the first ~20 returns 429 "Generate content requests per day limit exceeded on Free Tier" (limit 20/day/model). One conversation needs ~16 calls.
- 20:15: diagnosis confirmed from the error body; the free tier can run about one conversation per model per day.
- 20:20: Gemma 4 (`gemma-4-26b-a4b-it`) tried as a free alternative; also rate-limited at that concurrency.

## Root cause
1. Model choice was taken from memory instead of the provider's live model list.
2. The runner counted infrastructure errors (429s) as agent failures, and retried a daily quota error as if it were a per-minute limit.
3. No estimate of request volume vs quota before starting a 114-task run.

## What we changed
- Runner: infra errors are reported separately and excluded from success rates; `--resume` reruns only missing/errored trials, so a run can be finished across days (commit 821f625).
- Gateway: daily-quota 429s are classified as `quota_exhausted` and skip straight to the fallback instead of retrying; per-minute 429s back off with jitter and honour Retry-After.
- Defaults now point at models listed by the key's own `models` endpoint; the pool and prices live in `config/models.yaml` with a date.
- Budget: the service has a daily USD cap and alerts at 80%.

## Follow-ups
- Run the baseline over several days with `--resume`, or with a paid key, before quoting any number.
- Spread agent and simulated-user traffic over different models so they don't share one quota.
