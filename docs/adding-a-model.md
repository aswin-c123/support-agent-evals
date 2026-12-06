# Adding a model to the router (cold start)

The kNN router only needs outcome labels for the new model on some training prompts, so a new model can join the pool after a small calibration run instead of the full eval suite.

1. **Add it to the pool** in `config/models.yaml` with its tier and prices per 1M tokens, and update `prices_checked` to today's date. Check the provider's pricing page; LiteLLM's built-in prices can be stale.
2. **Check it can call tools:**
   `make smoke ARGS="--agent-model <litellm/model-name>"`
   A model that can't call tools can't run this agent, so stop here if it fails.
3. **Calibration run** on 30 dev tasks spread across categories:
   `make eval ARGS="--agent-model <model> --calibration 30 --trials 2 --resume --out results/m-<name>-cal"`
   On the free tier this takes a few days of `--resume`.
4. **Rebuild the matrix** with every per-model run, old and new:
   `make matrix RUNS="results/m-*"`
   Prompts the new model hasn't seen stay in training; for them the router uses that model's average.
5. **Evaluate and promote:** `make router`.
   Val and test need every model's results, so the new model is only scored on test once it has run the holdout too:
   `make eval ARGS="--agent-model <model> --split holdout --trials 2 --resume --out results/m-<name>-holdout"`.
   Until then the report covers the models that have complete results. `--promote` only replaces `routing/artifacts/router.json` if the candidate is no worse on test at the balanced preset.
6. **Serve:** the service picks up the new `router.json` on the next request (no restart). Watch "Router decisions by model" and the online-eval panel in Grafana.

Removing a model: delete it from `config/models.yaml`, rebuild the matrix without its runs, and run `make router`.
