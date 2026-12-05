PY ?= .venv/bin/python
SPLIT ?= all
TRIALS ?= 1
ARGS ?=

.PHONY: setup data test eval eval-dev smoke clean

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

clean:
	rm -rf .cache .pytest_cache
