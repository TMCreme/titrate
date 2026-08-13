# Wave 0 — Foundations

**Status: green.** 170 tests pass, zero skipped, zero errors. `ruff check`,
`ruff format --check`, `mypy`, `check_time_usage.py` and `check_layering.py` are
all clean. No live API call was made at any point in this wave.

Wave 0 corresponds to plan.md Chunk A (steps A1–A6) and delivers spec §11
Stage 1 minus the catalogue seed, which needs a domain model and therefore
belongs to Wave 1.

---

## 1. What landed

Three agents built in parallel; this report is the integrated result.

| Area | Modules | Notes |
|---|---|---|
| Repository skeleton | `pyproject.toml`, `ruff.toml`, `Dockerfile`, `docker-compose.yml`, `Makefile`, CI workflow | Package root is `src/titrate/`, per AGENT_CONTRACT §0 — **not** `src/sqa/` as plan.md Prompt 01 says |
| Layered package | `src/titrate/{infra,domain,enrichment,decision,orchestration,simulation,presentation,telemetry}/` | Empty below `infra/`; the layout exists so it is never retrofitted |
| Configuration | `infra/config.py`, `config/default.yaml`, `.env.example` | pydantic-settings, nested `__` delimiter, YAML overlay, cached singleton |
| Clock (seam I1) | `infra/clock.py` | `Clock` protocol, `SystemClock`, `VirtualClock`; the only file permitted to read real time |
| LLM (seam I2) | `infra/llm/{base,errors,pricing,hashing,anthropic_adapter,recording,replay,factory}.py` | `effort`, never `temperature`; `Decimal` money; record/replay; `anthropic` imported in exactly one file |
| Embeddings | `infra/embeddings/{base,hashing_embedder,voyage_embedder,local_embedder,factory}.py` | AGENT_CONTRACT §4's separate seam; three adapters behind the same record/replay decorators |
| Persistence | `infra/db.py`, `alembic/`, `alembic.ini` | SQLAlchemy 2.x `Base`/engine/`SessionLocal`/`get_session`; Alembic reads its URL from settings, never from `alembic.ini` |
| Test harness | `tests/conftest.py`, `tests/fixtures_db.py` | `db_engine`, savepoint-backed `db_session`, `virtual_clock`, `llm_client`, `embedding_client` |
| Architectural lint | `scripts/check_time_usage.py`, `scripts/check_layering.py` | Both wired into `make lint` and CI; both verified to fail on a planted violation (§3) |

### The three decisions that override the written plan

1. **`effort`, not `temperature`.** `temperature`, `top_p` and `top_k` are HTTP
   400 on `claude-opus-5`. Everywhere spec.md or plan.md says "temperature",
   this build reads "effort", and determinism comes from the record/replay layer
   rather than from a sampling parameter. AGENT_CONTRACT §2 I2.
2. **Embeddings are a separate seam with a lexical default.** Anthropic has no
   embeddings API. `HashingEmbeddingClient` — character-n-gram TF-IDF — is the
   default: free, offline, reproducible. `VoyageEmbeddingClient` and
   `LocalEmbeddingClient` exist behind it. AGENT_CONTRACT §4; rationale in the
   README.
3. **Selective consensus diverges by prompt and effort, not by sampling.**
   AGENT_CONTRACT §5; rationale in the README. Nothing in Wave 0 implements
   consensus — this only records that the mechanism is settled so Wave 3 does not
   relitigate it.

---

## 2. Exit criteria

Every one of these was executed, not inspected.

### (a) `docker compose config` validates — **yes, and the stack actually boots**

`docker compose config -q` exits 0. Docker was available, so the stronger claim
was checked as well: `docker compose build app` succeeds, `make migrate` runs
`alembic upgrade head` inside the app container, `docker compose up -d` brings
all three services healthy, and `GET /health` returns `200 {"status":"ok"}`.

### (b) pytest collects and runs with zero errors — **yes**

```
170 tests collected in 0.17s
170 passed in 3.03s
```

Zero skips. Before this wave the ten DB-backed tests skipped because a natively
installed PostgreSQL held `127.0.0.1:5432` and shadowed the published container
port; see §4.

### (c) the time-usage rule fails on a planted `datetime.now()` and passes once removed — **yes**

A real file was written to `src/titrate/telemetry/_planted_violation.py`, the
script was run, the file was deleted, and the script was run again:

```
$ python scripts/check_time_usage.py src          # with the plant
check_time_usage: direct time reads are only permitted in infra/clock.py
  src/titrate/telemetry/_planted_violation.py:9: banned time read datetime.now( -> return datetime.now()
check_time_usage: 1 violation(s)
exit=1

$ python scripts/check_time_usage.py src          # after removal
check_time_usage: OK (1 root(s) clean)
exit=0
```

The same was done for the layering rule, which gates every future wave and is
worth the same confidence:

```
$ python scripts/check_layering.py src/titrate    # decision/ importing infra/
check_layering: layer violations found
  src/titrate/decision/_planted_layering.py:5: titrate.decision._planted_layering imports titrate.infra.db; decision/ is pure and must not touch infra
exit=1                                            # exit=0 after removal
```

Neither planted file remains in the tree.

### (d) record-then-replay round-trips — **yes, across two processes**

Beyond the unit tests in `tests/infra/test_llm_replay.py`, this was demonstrated
end to end in two separate interpreters: process A wrapped a stub provider in
`RecordingLLMClient` and wrote a fixture; process B built its client through the
real `build_llm_client(settings)` factory and read it back.

- Replayed `value` and every `ModelCall` field equal the recorded ones, with
  `cost_usd` surviving the JSON round trip as `Decimal("0.001725")` rather than
  degrading to a float.
- Effort resolved to `low` for `purpose="extraction"` from `config/default.yaml`,
  and the resolved model and effort are part of the request hash — so a recording
  and its replay cannot disagree on the two fields the hash depends on.
- A prompt differing only in whitespace hits the same fixture.
- An unrecorded prompt raises `ReplayMissError` naming the hash; it never falls
  through to the network.

### (e) `alembic upgrade head` succeeds — **yes**

Against the container database: single head `0001_baseline`, `alembic_version`
stamped, `pg_trgm 1.6` present in `pg_extension`, and a second `upgrade head` is
a clean no-op. Also verified through `make migrate`, which runs it inside the app
container.

---

## 3. What is deferred, and to where

Nothing was cut. These are simply not Wave 0 work.

| Deferred | Lands in | Note |
|---|---|---|
| Every domain model | Wave 1 (Prompt 07) | `Base.metadata` is empty; the baseline migration creates no tables |
| `QuoteDocument` / `ExtractedLine` (seam I3), normalisation | Wave 1 (Prompt 08) | |
| WHO EML catalogue, price history, supplier seed | Wave 1 (Prompt 09) | The `make seed` target and `python -m titrate.domain.seed` entrypoint already exist and currently have nothing to run |
| Repositories and guarded status transitions | Wave 1 (Prompt 10) | |
| `eval/` tree | Prompt 15 | `[tool.mypy] files` must gain `"eval"` when it appears |
| `sentence-transformers` in the Docker image | If ever wanted | The `semantic` extra is deliberately excluded to keep the default image small; `LocalEmbeddingClient` imports it lazily |
| A README written as an engineering post-mortem | Chunk L | The current README states only what is true now, plus the two claims AGENT_CONTRACT §4 and §5 require |

---

## 4. What the next wave needs to know

**PostgreSQL is published on 5433, not 5432.** A natively installed PostgreSQL
commonly already owns `127.0.0.1:5432`, and a published container port loses that
race silently: connections reach the other server and fail on a missing role,
which reads like a broken image rather than a port clash. `docker-compose.yml`
publishes `${POSTGRES_PORT:-5433}` and `tests/conftest.py` matches it. In-cluster
traffic still uses `db:5432`. CI has the runner's loopback to itself and stays on
5432.

**The test suite owns a separate database.** `tests/fixtures_db.py` derives its
URL by appending `_test` to the configured database name, so no environment can
point the suite at data that matters. `TITRATE_TEST_DATABASE_URL` overrides.
`db_engine` drops and recreates schema `public` once per session, then runs
`alembic upgrade head` — so **a model added without a migration fails in the test
suite**, not on deploy. Write the migration.

**Skips are failures in CI.** `db_engine` skips when PostgreSQL is unreachable,
which is right on a laptop and wrong in CI, where it would produce a green build
in which no persistence test ran. `TITRATE_REQUIRE_DATABASE=1` (set in the
workflow) turns that skip into a `UsageError` before the first test executes.

**The suite cannot make a paid call.** `tests/conftest.py` forces `LLM__MODE` to
`replay` at import time — assignment, not `setdefault`, so a developer's shell or
`.env` cannot override it — and the `settings` fixture asserts the resolved mode.
`build_llm_client` returns `ReplayLLMClient` before it looks at a provider or a
key. Use the `llm_client` and `embedding_client` fixtures rather than building
clients by hand.

**Ownership of shared files still applies.** `pyproject.toml`, `Makefile`,
`docker-compose.yml`, `Dockerfile`, `.github/workflows/ci.yml`,
`tests/conftest.py`, `config/default.yaml`, `alembic/versions/*` and re-exporting
`__init__.py` files belong to the wave integrator. Report a `HANDOFF:` line
instead of editing them. **Never hand-author a migration** — the one exception,
the empty baseline, is noted in §5.

**Two duplications are held together by a test.** `infra/config.py` and
`infra/llm/base.py` each declare the seven-purpose `Purpose` literal, because
config must not depend on the LLM layer. `config/default.yaml` restates the
per-purpose model and effort table from AGENT_CONTRACT §3.
`tests/test_wave0_seams.py` asserts they all agree, and that every configured
model has a price. If you add a purpose, you are changing a frozen seam — stop
and report it rather than editing one copy.

**CI gate order** is ruff → mypy → `check_time_usage.py` → `check_layering.py` →
pytest: cheapest and most localising first.

---

## 5. Deviations carried forward

Recorded here because they outlive the reports that raised them.

1. **`api_key` is required only when `llm.mode != "replay"`.** plan.md Prompt 02
   makes it unconditional. In replay mode no request can reach the provider, so
   demanding a key would force a dummy secret into CI and into every offline dev
   run. The error still names the key exactly, and `Settings.require_api_key()`
   raises the same named error at the point of use. `database.url` **is**
   unconditionally required, and is deliberately absent from
   `config/default.yaml` so it can only come from the environment.

2. **`alembic/versions/20260813_0001_baseline.py` was hand-authored**, which
   AGENT_CONTRACT §6 forbids. The task assigned the baseline file explicitly and
   required `pg_trgm` in it, and there was no model to autogenerate from.
   `alembic revision --autogenerate` chains onto it correctly. Every subsequent
   migration is autogenerated by the wave integrator, as the contract says.

3. **Implementations declare `effort: Effort | None = None`** while the
   `LLMClient` protocol keeps the contract's exact `effort: Effort = "low"`.
   Parameter types are contravariant, so this is structurally compatible and
   mypy confirms it. It is what makes `llm.effort.<purpose>` live: with a literal
   `"low"` default the client cannot distinguish "caller wants low" from "caller
   said nothing", and the per-purpose config would be dead. `None` means "use
   config".

4. **`ModelCall.purpose` is the frozen seven-value `Purpose` literal**, but
   AGENT_CONTRACT §4's `EmbeddingClient` takes `purpose: str` and returns a
   `ModelCall`; embedding purposes (`catalogue_warmup`, `query`) are outside the
   literal. Resolved with one documented `cast` inside
   `embeddings.base.embedding_call()` rather than at call sites. Neither seam
   was changed. **This is a real contradiction in the contract and should be
   settled deliberately** when `quote_event.purpose` is designed in Chunk J.

5. **`VoyageEmbeddingClient` reports `cost_usd = Decimal("0")`** and records the
   token count. AGENT_CONTRACT §3's pricing table covers chat models only, and
   inventing an embedding rate would put a fabricated number into spec §10.2's
   cost-per-quote figure. Fix by adding a real rate to the pricing table when
   Voyage is actually used.

6. **`get_clock()` returns a fresh `SystemClock`** and exists as a FastAPI
   dependency to be replaced via `app.dependency_overrides`;
   `build_clock(virtual_start=...)` constructs the runtime's clock explicitly.
   plan.md Prompt 03 asks for "the configured clock", but AGENT_CONTRACT §2 I1
   forbids a module-level mutable global, and the contract wins.

7. **mypy targets 3.12 while `requires-python = ">=3.11"`.** numpy's shipped
   stubs use `type` statements that a 3.11 target refuses to parse, and 3.12 is
   what the container and CI pin. Commented in `pyproject.toml`.

8. **ruff config lives in `ruff.toml`, not `pyproject.toml`** (per plan.md
   Prompt 01), with `extend-exclude = ["docs", ".venv"]` — `ruff format` was
   otherwise rewriting the fenced Python blocks inside `docs/AGENT_CONTRACT.md`.
   `alembic/versions/*` ignores `F401` because the autogenerate template always
   emits `import sqlalchemy as sa`, used or not.

9. **mypy prints `unused section(s)`** for the `ignore_missing_imports`
   overrides covering `pdfplumber`, `rapidfuzz`, `reportlab`, `celery` and
   `sentence_transformers`. They are declared ahead of the layers that import
   them. The note disappears as those modules land; do not delete the overrides.
