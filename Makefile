.DEFAULT_GOAL := help
COMPOSE ?= docker compose
APP     ?= app

# Prefer the project virtualenv when it exists, so `make test` works from a
# clean shell without anyone having to remember to activate it. CI and the app
# container install into the interpreter on PATH and have no .venv, so they fall
# through to python3. Override with `make test PY=/some/other/python`.
VENV_PY := $(wildcard .venv/bin/python)
ifeq ($(VENV_PY),)
PY ?= python3
else
PY ?= $(VENV_PY)
endif

.PHONY: help up down test lint typecheck migrate revision seed corpus shell cost \
        extract score score-commit record-extraction record-prose \
        match score-matching record-matching score-risk score-risk-commit \
        score-consensus record-consensus conversations record-conversations \
        eval eval-check eval-golden eval-commit golden golden-append \
        demo demo-commit holdout-dry

help:  ## List targets
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  %-12s %s\n", $$1, $$2}'

up:  ## Start app, db and redis
	$(COMPOSE) up --build -d
	@echo "app on http://localhost:8000/health"

down:  ## Stop everything (volumes preserved)
	$(COMPOSE) down

test:  ## Run the test suite
	$(PY) -m pytest

lint:  ## ruff + the two architectural lint rules
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .
	$(PY) scripts/check_time_usage.py src
	$(PY) scripts/check_layering.py src/titrate

typecheck:  ## mypy
	$(PY) -m mypy

migrate:  ## alembic upgrade head inside the app container
	$(COMPOSE) run --rm $(APP) alembic upgrade head

revision:  ## Autogenerate a migration: make revision m="add quote_line"
	$(COMPOSE) run --rm $(APP) alembic revision --autogenerate -m "$(m)"

# `python`, not $(PY): this runs inside the app container, which installs into
# the interpreter on PATH and has no .venv. $(PY) would resolve to the host's
# .venv/bin/python and not exist there.
seed:  ## Seed catalogue, price history and suppliers (idempotent)
	$(COMPOSE) run --rm $(APP) python -m titrate.domain.seed

# Regenerating overwrites fixtures/quotes/ in place and is byte-identical from
# the master seed, so running this by accident is harmless — and the frozen
# holdout checksum test is what makes that claim checkable rather than hoped for.
# Runs on the host: the generator needs no database and no network.
corpus:  ## Regenerate the 120-quote synthetic corpus into fixtures/quotes/
	$(PY) -m titrate.simulation.generator

shell:  ## Interactive shell in the app container
	$(COMPOSE) run --rm $(APP) bash

# Read-only: it never records, never calls a provider and never rewrites the
# ledger, so it is safe to run in the middle of a recording pass.
cost:  ## Recording budget burn-down against the USD 10.00 ceiling
	$(PY) scripts/show_cost.py

# --- extraction: measure, then (when funded) record ------------------------
#
# `extract` is free and offline: it serves every model call from the committed
# fixtures and reports the ones that have none, so it answers "how much of the
# baseline can be produced without spending anything" before any key is used.
# `record-extraction` is the same driver with the recording client attached —
# it SPENDS MONEY, so check `make cost` first and read AGENT_CONTRACT §3.1.
#
# Both load the whole Settings object, which requires database.url even though
# neither script opens a connection — so these targets supply the local
# development URL rather than failing on a database they do not use. Override
# with `make extract DB_URL=...`; an exported DATABASE__URL still wins.
DB_URL ?= postgresql+psycopg://titrate:titrate@localhost:5433/titrate

extract:  ## Extract the train split from fixtures only (free, offline)
	DATABASE__URL="$${DATABASE__URL:-$(DB_URL)}" $(PY) scripts/record_extraction.py --replay-only

record-extraction:  ## SPENDS MONEY: record extraction fixtures for the train split
	DATABASE__URL="$${DATABASE__URL:-$(DB_URL)}" $(PY) scripts/record_extraction.py

record-prose:  ## SPENDS MONEY: record model-written prose and rewrite fixtures/quotes/
	DATABASE__URL="$${DATABASE__URL:-$(DB_URL)}" $(PY) scripts/record_prose_corpus.py --write

score:  ## Score eval/predictions/train.json against the corpus ground truth
	$(PY) -m eval.score_extraction --split train

# Writes eval/baselines/extraction.json. Refused on the holdout by the scorer
# itself, and refused on a partial run — the baseline is the number every later
# change is judged against, so it may only ever describe a complete pass.
score-commit:  ## Score the train split and commit the baseline
	$(PY) -m eval.score_extraction --split train --commit

# --- matching: the cascade, and where its lines resolve --------------------
#
# All four of these need a database migrated to head (`make migrate`) and a
# seeded catalogue (`make seed`); the scorer seeds one itself if the table is
# empty and rolls everything back.
#
# `match` is free by construction rather than by configuration: --stop-after
# embedding builds a cascade that does not contain the adjudication tier, so no
# model call is possible, and it reports exactly how many lines WOULD escalate.
# Run it before record-matching and multiply by the per-call cost in
# eval/baselines/matching.json — AGENT_CONTRACT §3.1's probe-first rule.
match:  ## Run tiers 1-3 over the train split (free, no model call possible)
	DATABASE__URL="$${DATABASE__URL:-$(DB_URL)}" $(PY) -m eval.score_matching \
		--split train --stop-after embedding

record-matching:  ## SPENDS MONEY: record tier-4 adjudication fixtures for the train split
	DATABASE__URL="$${DATABASE__URL:-$(DB_URL)}" LLM__MODE=record $(PY) -m eval.score_matching \
		--split train --stop-after llm

# Replay-only and therefore free: every adjudication call is served from
# fixtures/llm/adjudication/. Add --commit to rewrite eval/baselines/matching.json.
score-matching:  ## Score the cascade over the train split from committed fixtures
	DATABASE__URL="$${DATABASE__URL:-$(DB_URL)}" LLM__MODE=replay $(PY) -m eval.score_matching \
		--split train

# --- risk: per-rule trigger rates ------------------------------------------
#
# Free, always: decision/risk/ contains no model client. The driver builds its
# quotations from the committed manifest, evaluates all eight rules, and rolls
# the whole transaction back.
score-risk:  ## Per-rule risk trigger rates over the train split
	DATABASE__URL="$${DATABASE__URL:-$(DB_URL)}" $(PY) -m eval.score_risk --split train

score-risk-commit:  ## Score risk over the train split and commit the baseline
	DATABASE__URL="$${DATABASE__URL:-$(DB_URL)}" $(PY) -m eval.score_risk --split train --commit

# --- consensus: the second opinion on the three expensive fields -----------
#
# Recorded over 20 of the 90 train quotes and NOT the whole split — the measured
# full-split price is $1.877 and Wave 8's holdout run has first claim on what is
# left (AGENT_CONTRACT §3.1). eval/baselines/consensus.json says so in its first
# key; do not quote its disagreement rate as a corpus-wide number.
#
# `score-consensus` is free: every call is served from fixtures/llm/consensus/
# and it reproduces the committed baseline exactly. `record-consensus` SPENDS —
# it carries its own run-scoped --max-spend on top of the $10.00 lifetime
# ceiling, refuses the holdout split outright, and 20 quotes cost $0.417120 when
# they were recorded. Probe with --limit 2 first and read `make cost`.
score-consensus:  ## Reproduce the consensus baseline from committed fixtures (free)
	DATABASE__URL="$${DATABASE__URL:-$(DB_URL)}" LLM__MODE=replay $(PY) scripts/record_consensus.py \
		--limit 20 --replay-only --commit

record-consensus:  ## SPENDS MONEY: record consensus fixtures for 20 train quotes
	DATABASE__URL="$${DATABASE__URL:-$(DB_URL)}" LLM__MODE=record $(PY) scripts/record_consensus.py \
		--limit 20 --max-spend 0.38

# --- conversations: the seven personas, three rounds each ------------------
#
# `conversations` is free and is the command that checks the committed
# artefacts: it re-runs all seven personas from fixtures/llm/simulation/ and
# diffs the result against fixtures/conversations/. `record-conversations`
# re-records only what has no LLM fixture, so today it costs $0.00 — but it is
# the target that would spend if the scripted chases or the personas moved.
conversations:  ## Verify the seven committed conversations from fixtures (free)
	DATABASE__URL="$${DATABASE__URL:-$(DB_URL)}" $(PY) scripts/record_conversations.py --verify

record-conversations:  ## SPENDS MONEY: re-record any conversation with no LLM fixture
	DATABASE__URL="$${DATABASE__URL:-$(DB_URL)}" LLM__MODE=record \
		$(PY) scripts/record_conversations.py

# --- the end-to-end autonomous run -----------------------------------------
#
# plan.md Prompt 31: every quotation of the train split from a file on disk to a
# settled outcome, through the real pipeline, executor, drafter and scheduler.
#
# `end-to-end` is FREE and reproduces eval/baselines/end_to_end.json BYTE FOR
# BYTE from committed fixtures in about nine seconds. --replay-only makes the
# drafter replay-only as well, so a fixture miss is an error rather than a
# charge; extraction is replay-only at every flag, by construction.
#
# `end-to-end-standin` swaps the Sonnet drafter for the free stand-in. Wave 6
# proved the two outcome-identical QUOTATION BY QUOTATION over all 90 — statuses,
# run states, escalation reasons, mean rounds and draft count — so a wave with no
# budget can still measure this corpus. The one thing the stand-in cannot produce
# is the spec §4.5 guard-rejection rate, because it never invents a value.
#
# `record-end-to-end` SPENDS: it buys a real claude-sonnet-5 draft for every
# chase with no fixture, at a measured $0.004638 each. Read `make cost` first —
# Wave 8's $1.89 holdout reserve has first claim on what is left.
end-to-end:  ## Reproduce the end-to-end baseline from committed fixtures (free)
	DATABASE__URL="$${DATABASE__URL:-$(DB_URL)}" $(PY) scripts/run_corpus.py \
		--split train --replay-only

end-to-end-standin:  ## Same run on the free stand-in drafter, no fixtures needed
	DATABASE__URL="$${DATABASE__URL:-$(DB_URL)}" $(PY) scripts/run_corpus.py \
		--split train --drafter stand-in --replay-only

record-end-to-end:  ## SPENDS MONEY: buy a real Sonnet draft for every unrecorded chase
	DATABASE__URL="$${DATABASE__URL:-$(DB_URL)}" LLM__MODE=record $(PY) scripts/run_corpus.py \
		--split train --max-spend 0.25 --commit

ui-corpus:  ## Populate a database with the whole train split so the UI has something to show (free)
	DATABASE__URL="$${DATABASE__URL:-$(DB_URL)}" $(PY) scripts/run_corpus.py \
		--split train --replay-only --drafter stand-in --commit --no-reference

serve:  ## Run the API and the spec §9 review/approvals/metrics/alerts pages on :8000
	DATABASE__URL="$${DATABASE__URL:-$(DB_URL)}" $(PY) -m titrate.main serve --reload

# --- the evaluation harness -------------------------------------------------
#
# spec §10.4 / plan.md Prompts 38 and 39. All six targets below are FREE and
# structurally incapable of billing: run_eval forces LLM__MODE=replay before
# settings load, asserts the provider SDK was never imported, blocks every
# socket but the database, and prints the lifetime ledger before and after.
# `eval-check` is what .github/workflows/eval.yml runs on every push.
#
# They need a database migrated to head (`make migrate`). Without one, pass
# --no-database: the four golden sets still gate, the ten dashboard metrics
# cannot be produced, and the run says so and names each one it could not make.

eval:  ## Golden sets + the train split end to end, replay only (free)
	DATABASE__URL="$${DATABASE__URL:-$(DB_URL)}" $(PY) -m eval.run_eval

eval-check:  ## The CI gate: exit 1 on a regression, 2 if it cannot prove it was offline
	DATABASE__URL="$${DATABASE__URL:-$(DB_URL)}" $(PY) -m eval.run_eval --check

eval-golden:  ## The four golden sets alone, no database and no pipeline (free)
	$(PY) -m eval.run_eval --golden-only --no-database

# Rewrites eval/baselines/eval.json. Behind a typed-in-full confirmation,
# refused on a run with regressions, and refused on the holdout split by
# eval.score_extraction.ensure_committable — one rule in one place.
eval-commit:  ## Move the eval baseline to what this run measured
	DATABASE__URL="$${DATABASE__URL:-$(DB_URL)}" $(PY) -m eval.run_eval --commit

# Regenerates eval/golden/**/cases.json from fixtures/quotes/ and the committed
# conversations. Filters on split == "train" and refuses every holdout record.
golden:  ## Rebuild the golden sets from the fixtures they are seeded from
	$(PY) -m eval.golden.build

# Reports the correction-to-golden queue and writes nothing. Add --write to
# append; the drain is deliberately a deliberate act, so no CI job passes it.
golden-append:  ## What reviewer corrections are waiting to become regression cases
	DATABASE__URL="$${DATABASE__URL:-$(DB_URL)}" $(PY) -m eval.append_golden --include-open

# --- the demo ---------------------------------------------------------------
#
# spec §14 / plan.md Prompt 40. One seeded world, three narrated threads in
# virtual time, ~2s, $0.00 — only ReplayLLMClient is ever constructed. Needs
# `alembic upgrade head` and nothing else; it seeds the catalogue, the price
# history and the suppliers itself.

demo:  ## The narrated end-to-end demo (free, ~2s, leaves no rows)
	DATABASE__URL="$${DATABASE__URL:-$(DB_URL)}" $(PY) scripts/demo.py

demo-commit:  ## Same, keeping the rows so `make serve` can show them
	DATABASE__URL="$${DATABASE__URL:-$(DB_URL)}" $(PY) scripts/demo.py --commit

# --- the holdout ------------------------------------------------------------
#
# THE HOLDOUT IS SPENT. It ran once, in Wave 8, for $1.959510, and $0.015445
# remains of the $10.00 ceiling — less than one extraction call. There is
# deliberately NO target here that records: the dry run is all that is left, and
# it dispatches nothing. See docs/HOLDOUT.md for what it measured.

holdout-dry:  ## Project what a holdout recording would cost. Dispatches nothing (free)
	DATABASE__URL="$${DATABASE__URL:-$(DB_URL)}" $(PY) scripts/record_holdout.py --dry-run
