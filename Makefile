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

.PHONY: help up down test lint typecheck migrate revision seed shell cost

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

seed:  ## Seed catalogue, price history and suppliers
	$(COMPOSE) run --rm $(APP) $(PY) -m titrate.domain.seed

shell:  ## Interactive shell in the app container
	$(COMPOSE) run --rm $(APP) bash

# Read-only: it never records, never calls a provider and never rewrites the
# ledger, so it is safe to run in the middle of a recording pass.
cost:  ## Recording budget burn-down against the USD 10.00 ceiling
	$(PY) scripts/show_cost.py
