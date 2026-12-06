PY ?= .venv/bin/python
SPLIT ?= all
TRIALS ?= 1
ARGS ?=
.DEFAULT_GOAL := test

.PHONY: plot vllm vllm-check breakeven setup data test eval eval-dev smoke report diff flip gate label validate-judge taxonomy \
	serve serve-mock up rollback matrix router router-demo traffic triage load clean

serve:            ## run the API locally (live models)
	PYTHONPATH=src:. $(PY) -m uvicorn service.app:app --port 8000 --reload

serve-mock:       ## run the API with a fake model (no quota used)
	LLM_MODE=mock PYTHONPATH=src:. $(PY) -m uvicorn service.app:app --port 8000

up:               ## app + Prometheus + Grafana (docker compose)
	GIT_SHA=$$(git rev-parse --short HEAD) docker compose up --build

rollback:         ## send all traffic back to the stable prompt (hot reload, no rebuild)
	$(PY) scripts/rollback.py

matrix:           ## routing matrix from per-model runs: make matrix RUNS="results/m-a results/m-b"
	$(PY) -m routing.matrix $(RUNS)

router:           ## evaluate routers vs baselines, write reports/routing.md, promote if not worse
	$(PY) -m routing.evaluate --promote

router-demo:      ## 50 holdout prompts through model=auto (offline replay)
	$(PY) -m routing.demo --n 50

traffic:          ## simulated customers against the running service: make traffic KEY=... N=20
	$(PY) -m ops.simulate_traffic --key $(KEY) --n $(or $(N),20)

triage:           ## review live sessions flagged by online evals
	$(PY) -m evals.triage_queue

load:             ## k6 load test against a running service: make load KEY=...
	k6 run -e BASE=http://localhost:8000 -e KEY=$(KEY) ops/k6/load.js

plot:             ## eval charts for the README: make plot RUNS="results/a results/b"
	$(PY) -m evals.plot $(RUNS)

vllm:             ## start vLLM on your GPU (Linux/WSL2): see ops/vllm/README.md
	ops/vllm/serve.sh

vllm-check:       ## is vLLM up, which model, KV-cache use (generates nothing)
	$(PY) -m ops.vllm.check

breakeven:        ## self-host vs API cost: make breakeven ARGS="--tokens-per-s 60"
	$(PY) -m ops.breakeven $(ARGS)

setup:            ## create the virtualenv and install dependencies
	python3 -m venv .venv
	.venv/bin/pip install -q -r requirements.txt

data:             ## rebuild evals/tasks.jsonl from the tau2-bench retail data
	$(PY) scripts/import_tau2.py data/retail evals/tasks.jsonl

test:             ## offline tests (no API key needed)
	$(PY) -m pytest -q tests

smoke:            ## 3 tasks, 1 trial: checks the key and model work
	$(PY) -m evals.run --limit 3 --concurrency 1 $(ARGS)

eval:             ## run every task once and print the success rate
	$(PY) -m evals.run --split $(SPLIT) --trials $(TRIALS) $(ARGS)

eval-dev:         ## dev split only (use this while iterating; never tune on holdout)
	$(PY) -m evals.run --split dev --trials $(TRIALS) $(ARGS)

report:           ## make report RUN=results/<run>
	$(PY) -m evals.report $(RUN)

diff:             ## make diff A=results/<a> B=results/<b>
	$(PY) -m evals.report diff $(A) $(B)

flip:             ## noise floor between two identical runs: make flip A=... B=...
	$(PY) -m evals.report flip $(A) $(B)

gate:             ## make gate A=<baseline> B=<candidate> CHANGE="what changed"
	$(PY) -m evals.gate $(A) $(B) --change "$(CHANGE)" --record

label:            ## hand-label trials for a judge: make label RUN=... JUDGE=claims
	$(PY) -m evals.judge_validation label $(RUN) --judge $(or $(JUDGE),claims)

validate-judge:   ## judge agreement vs your labels: make validate-judge RUN=... JUDGE=claims
	$(PY) -m evals.judge_validation validate $(RUN) --judge $(or $(JUDGE),claims)
	$(PY) -m evals.judge_validation bias $(RUN) --judge $(or $(JUDGE),claims)

taxonomy:         ## review failures then write docs/failure-taxonomy.md: make taxonomy RUN=...
	$(PY) -m evals.taxonomy review $(RUN)
	$(PY) -m evals.taxonomy summarize $(RUN)

clean:
	rm -rf .cache .pytest_cache
