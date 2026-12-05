PY ?= .venv/bin/python
SPLIT ?= all
TRIALS ?= 1
ARGS ?=

.PHONY: setup data test eval eval-dev smoke report diff flip gate label validate-judge taxonomy clean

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
