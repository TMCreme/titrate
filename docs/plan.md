# Implementation Plan — Supplier Quote Agent

**Companion to** `spec.md`
**Purpose** Turn the specification into a sequenced, safe, test-driven build, expressed as a series of prompts for a code-generation LLM.
**Audience** The developer (or codegen agent) implementing the system.

---

# Part 1 — Blueprint

## 1.1 Architectural principles

Five rules govern every decision below. They come directly from the spec's design thesis and they resolve most ambiguity an implementer will hit.

**P1 — The model parses and composes; it never decides anything auditable.**
Extraction and drafting are model work. Completeness gating, risk assessment, confidence scoring and stopping conditions are deterministic code.

**P2 — Purity at the centre, I/O at the edges.**
`select_action` is a pure function. So is the risk engine. So is confidence scoring. So is merge. These are the parts that must be provable, so nothing in them touches a database, a clock, or a network.

**P3 — Time is injected, never read.**
`datetime.now()` exists in exactly one file. Everything else takes a `Clock`.

**P4 — Every model call is traced before it returns.**
Cost, tokens, latency, purpose tag. No exceptions, no untraced call paths.

**P5 — Nothing is built without a way to measure it.**
Each layer ships with the metric that proves it works. A layer without a metric is not done.

## 1.2 Layered architecture

Dependencies point downward only. A lower layer never imports from a higher one. This is enforceable with an import-lint rule and worth enforcing.

```
Layer 6  Presentation      review UI · metrics dashboard · demo driver
Layer 5  Orchestration     agent executor · scheduler · loop re-entry
Layer 4  Decision (pure)   policy · risk engine · merge · confidence
Layer 3  Enrichment        extraction · matching cascade
Layer 2  Domain            SQLAlchemy models · repositories · schemas
Layer 1  Infrastructure    clock · LLM client · config · db session · telemetry
```

The interesting property: Layer 4 — the part the whole project exists to demonstrate — has no dependencies below Layer 2 schemas. It can be tested exhaustively with hand-built objects and no fixtures.

## 1.3 Implementation strategy

**Walking skeleton first, then flesh.** By the end of Chunk C a quote can travel from a file to a validated database record. Every later chunk adds a layer to a path that already runs end to end. There is never a period where the system doesn't work.

**Test-first on the pure layers, test-after on the I/O layers.** The policy function, risk engine and merge logic are written test-first — the tests are the specification and they are cheap to write. Adapters and routes get tests after, at a lower bar.

**Record early, replay always.** The LLM recording decorator lands in Chunk A, before any prompt is written. Every subsequent development run populates fixtures for free, so by the time CI needs deterministic replay data, it already exists.

**Baselines are committed artefacts.** Every measurement — extraction accuracy, tier distribution, cost per quote — is written to a committed JSON file when first measured. Later runs report deltas against it. This is what makes the README's "here is what I changed and what it did" section possible without reconstructing history.

**Integration is continuous, not a phase.** Each chunk ends with the new layer wired into the running path. Nothing is built to be integrated later.

## 1.4 Integration points

The eight seams where components meet. Each is a defined interface; each is where mistakes are expensive if the contract is vague.

| # | Seam | Contract | Consumers |
|---|---|---|---|
| I1 | `Clock` | `now()`, plus `advance()` on the virtual implementation | Executor, scheduler, all timestamps, simulator, demo driver |
| I2 | `LLMClient` | `structured()` / `text()` returning value + cost + tokens + latency | Extraction, adjudication, drafting, consensus, simulator |
| I3 | `QuoteDocument` | Pydantic model; the single structured representation of a quote | Extraction output, matching input, merge, ground truth, eval |
| I4 | `MatchResult` | Matched product id + tier + similarity | Confidence scoring, risk engine, review UI |
| I5 | `AgentState` | Immutable snapshot: outstanding fields, risk findings, budgets, round | `select_action` input; built by the executor, hand-built in tests |
| I6 | `Action` | Sealed union: `Accept` / `Chase` / `Escalate` / `Abandon` | Executor dispatch, trace payloads, policy tests |
| I7 | `SupplierReply \| Silence` | Simulator output | Ingestion of replies, merge |
| I8 | `quote_event` | Append-only trace row | Metrics, alerts, review UI trace pane, eval |

**The critical seam is I5/I6.** If `AgentState` is easy to construct by hand, the policy is easy to test exhaustively, and the project's core claim is provable. If it drags in ORM objects or a session, the tests become fixtures and the claim gets weaker. Keep it a plain frozen dataclass built from primitives.

## 1.5 Risk register

| Risk | Mitigation |
|---|---|
| Review UI consumes the schedule | Hard cap of one working day (spec §9.2). Server-rendered, no build step, no framework. If it runs over, freeze it. |
| Extraction quality blocks progress | Baseline is committed in Chunk C and never re-tuned until Chunk L. Quality work is a scheduled activity, not an ambient one. |
| Model API cost during development | Recording lands before the first prompt. Development runs against replay by default; live calls are opt-in via env var. |
| Simulator complexity creeping | Personas are data (prompt fragment + seed), not classes. Adding one is a dict entry. |
| Virtual clock leaking wall time | CI lint rule from Chunk A, not retrofitted. |
| Scope drift into negotiation features | Spec §12 names them as forbidden-by-design. Re-read before adding agent capability. |

---

# Part 2 — Chunks

Twelve chunks. Each is independently valuable, ends with something demonstrable, and leaves the system in a working state.

| Chunk | Name | Delivers | Depends on |
|---|---|---|---|
| **A** | Foundations | Runnable container, config, clock, LLM interface, record/replay, CI | — |
| **B** | Domain & catalogue | All tables, migrations, WHO EML seed, price history, repositories | A |
| **C** | Ingestion & extraction | Quote generator with ground truth, PDF/email parsing, validated extraction, accuracy baseline | B |
| **D** | Matching & confidence | Four-tier cascade, provenance confidence, selective consensus, tier-distribution baseline | C |
| **E** | Risk engine | Eight deterministic rules, findings persistence, trigger-rate baseline | D |
| **F** | Agent core | `AgentState`, `Action`, `select_action` — pure, exhaustively tested | E |
| **G** | Supplier simulation | Seven personas, simulator, conversation recording | C |
| **H** | Loop execution | Executor, merge, chase drafting, scheduler, end-to-end autonomous run | F, G |
| **I** | Human loop | Review/approval tables, four UI views, correction write-back, loop re-entry | H |
| **J** | Telemetry | Trace completeness, metrics dashboard, both alerts | H |
| **K** | Evaluation | Golden sets, eval runner, delta reporting, CI gate | J |
| **L** | Iterate & ship | Threshold tuning on real data, README, recording, deploy | K |

**Sequencing note.** G (simulation) depends only on C, not on F. It can be built in parallel with D/E/F if two people work on this, or slotted wherever convenient by one person. It is placed after F because H needs both, and F is the higher-value work to do while fresh.

---

# Part 3 — Refined steps

Each step is sized to a single focused session: small enough to hold in your head and revert cleanly, large enough to move the project. Every step names its exit condition.

### Chunk A — Foundations

| Step | Work | Exit |
|---|---|---|
| A1 | Repo skeleton, `pyproject.toml`, package layout, ruff + mypy + pytest config, `docker-compose.yml` (app, Postgres, Redis), `Makefile` | `docker compose up` starts all three; `pytest` runs and collects zero tests without error |
| A2 | Typed config loader (env + YAML), all spec §6.3 and §7.4 values, `Settings` singleton | Config loads in test and container; a missing required key fails loudly at startup |
| A3 | `Clock` protocol, `SystemClock`, `VirtualClock` with `advance`/`advance_to`; CI lint rule banning direct time reads outside `clock.py` | Virtual clock unit-tested; lint rule fails on a deliberately planted `datetime.now()` |
| A4 | `LLMClient` protocol, `StructuredResult`/`TextResult`, one live adapter, cost table | A live structured call returns a parsed model with populated cost and token fields |
| A5 | `RecordingLLMClient` and `ReplayLLMClient` decorators, deterministic request hashing, fixture layout | Record-then-replay round-trips identically; replay raises a clear error on an unrecorded hash |
| A6 | Alembic wired, empty baseline migration, SQLAlchemy session factory and per-test transaction rollback fixture | `alembic upgrade head` succeeds; a test writing a row leaves the DB clean |

### Chunk B — Domain & catalogue

| Step | Work | Exit |
|---|---|---|
| B1 | SQLAlchemy models for `catalogue_product`, `supplier`, `quote`, `quote_line` + migration + indexes (trigram on `inn_normalised`, GIN on `synonyms`) | Migration applies; indexes present; round-trip test per model |
| B2 | `QuoteDocument` / `QuoteLine` Pydantic schemas (I3), normalisation helpers (strength parsing, INN normalisation, currency, incoterm enum) | Normalisation unit-tested against a table of messy inputs |
| B3 | WHO EML catalogue loader → `catalogue_product` rows with synonyms; idempotent re-run | Seed populates a documented row count; second run is a no-op |
| B4 | `price_history` table + synthetic seed giving every catalogue product a plausible price distribution | Every product has ≥ 30 history points; mean and σ queryable |
| B5 | Repository layer: quote/line/supplier read-write, status transitions emitting a placeholder event row | Status cannot change without an event (enforced in the repository, tested) |

### Chunk C — Ingestion & extraction

| Step | Work | Exit |
|---|---|---|
| C1 | Synthetic quote generator: 120 quotes with ground truth, format/layout/naming variation, planted anomalies per spec §5.4; 30-quote holdout split written to a manifest | Generated corpus committed as fixtures; holdout manifest fixed and never regenerated |
| C2 | PDF native-text extraction (pdfplumber) and email parsing → `RawDocument` | Both source types yield text; a scanned-image PDF returns a clear `NoTextLayer` error |
| C3 | Extraction service: prompt, structured output into `QuoteDocument`, span capture where locatable | Extraction runs against the training corpus and persists lines |
| C4 | Validation and single repair retry; unrecoverable failures flagged `extraction_failed_after_repair` | Deliberately malformed output triggers exactly one repair, then flags |
| C5 | Extraction accuracy scorer against ground truth; **baseline committed** to `eval/baselines/extraction.json` | Per-field accuracy table printed and committed |

### Chunk D — Matching & confidence

| Step | Work | Exit |
|---|---|---|
| D1 | Tier 1 exact match on the normalised tuple; `MatchResult` type (I4) | Exact matches resolve; misses fall through cleanly |
| D2 | Tier 2 fuzzy (RapidFuzz over INN + synonyms, threshold 0.88) | Known misspellings resolve; below-threshold falls through |
| D3 | Tier 3 embeddings with a cached catalogue embedding table; ambiguity rule (top-2 within 0.03) | Cache warms once; ambiguous pairs escalate to tier 4 |
| D4 | Tier 4 LLM adjudication over a 5-candidate shortlist, may return null | Adjudication picks or abstains; abstention yields tier `none` |
| D5 | Provenance confidence scoring (spec §7.1, §7.3) — pure function | Table-driven tests over every tier and provenance class |
| D6 | Selective consensus on `unit_price`, `quantity`, `strength_value`; disagreement clamps to 0.40 | Induced disagreement forces escalation-eligible confidence |
| D7 | Tier distribution + cost-per-quote metric; **baseline committed** | Distribution shows the majority resolving without a model call |

### Chunk E — Risk engine

| Step | Work | Exit |
|---|---|---|
| E1 | `RiskFinding` type, severity enum, `RiskReport` with `has_blocking()` / `has_advisory()` | Pure types; no I/O |
| E2 | Five blocking rules (spec §8.1) as pure predicates over line + supplier + price history | Each rule unit-tested at boundary values |
| E3 | Three advisory rules | As above |
| E4 | Evaluation orchestrator persisting `risk_finding` rows with observed value and expected bound | Findings render with enough detail to explain themselves |
| E5 | Trigger-rate metric over the corpus; **baseline committed** | Every rule fires at least once somewhere in the corpus (adjust the generator if not) |

### Chunk F — Agent core (the centre of the project)

| Step | Work | Exit |
|---|---|---|
| F1 | `AgentState` frozen dataclass (I5) constructible from primitives; `Action` sealed union (I6) | Constructing a state in a test requires no database and no mocks |
| F2 | `select_action` implementing spec §4.3 rules 1–3 (risk stops, extraction failure, accept) | Tests cover each branch and the precedence between them |
| F3 | Rules 4–6 (round budget, time budget, no-progress, chase) | Independence of the two budgets explicitly tested: each expires alone |
| F4 | Exhaustive precedence matrix test — every plausible state combination asserts exactly one action | A table test enumerates the space; no state yields ambiguity |
| F5 | `AgentState` builder from persisted rows (the only impure part), plus `agent_run` model and migration | Builder tested against database fixtures; policy remains pure |

### Chunk G — Supplier simulation

| Step | Work | Exit |
|---|---|---|
| G1 | `Persona` as data (prompt fragment, behaviour parameters, seed handling); the seven-persona registry | Adding a persona is a dict entry; registry tested for completeness |
| G2 | `SupplierSimulator.reply()` returning `SupplierReply \| Silence` (I7), seeing only supplier-visible context | Information-boundary test: simulator never receives agent internals |
| G3 | Per-persona behaviour tests — each produces its intended reply shape, reproducibly from a seed | Same seed, same reply, twice |
| G4 | Conversation recording to `fixtures/conversations/`, replay loader | A recorded multi-round conversation replays identically and free |

### Chunk H — Loop execution

| Step | Work | Exit |
|---|---|---|
| H1 | Executor skeleton: build state → `select_action` → persist decision **before** execution → dispatch | A crash after the decision still leaves the decision traced |
| H2 | `ACCEPT` path: offer rows, status transition, run resolved | Complete risk-clear quote auto-accepts end to end |
| H3 | Chase drafting with the price-invention guard (regenerate once, then escalate) | Guard test: a draft inventing a price is caught |
| H4 | `CHASE` path: approval task, status, round increment, `next_wake_virtual` | Chase queues a draft and does not send |
| H5 | Merge semantics (spec §4.6): fill nulls, never overwrite, contradiction → escalate, no-progress counter | Each rule separately tested; `misunderstands` persona produces no false progress |
| H6 | `ESCALATE` and `ABANDON` paths with reason codes | Every reason code reachable and traced |
| H7 | Scheduler: Celery beat tick selecting `next_wake_virtual <= clock.now()`, re-entry on reply | `silent` persona reaches time-budget expiry with no wall-clock waiting |
| H8 | End-to-end autonomous run over the corpus with the simulator | Every quote reaches a terminal state; distribution of outcomes reported |

### Chunk I — Human loop

| Step | Work | Exit |
|---|---|---|
| I1 | `review_task`, `approval_task`, `correction` models + migration | Round-trip tests |
| I2 | `GET /review` list and `GET /review/{id}` three-pane detail (source + spans, editable lines with confidence and tier, findings + trace) | Renders a real escalated quote |
| I3 | Correction write-back: `correction` row, line update, completeness recompute, **loop re-entry** | A correction demonstrably unsticks a quote |
| I4 | Advisory override with mandatory reason; force-escalate; dismiss | Override recorded with its reason, never silent |
| I5 | `GET /approvals` list and detail: approve / edit-then-approve / reject; rejection escalates | All three paths exercised |
| I6 | One-day cap review: if over, freeze and move on | Explicit go/no-go checkpoint |

### Chunk J — Telemetry

| Step | Work | Exit |
|---|---|---|
| J1 | `quote_event` model + migration; event emission at every site in spec §10.1 with both timestamps | No untraced state change (audited by a test that walks a full run) |
| J2 | Metrics module computing all ten metrics in spec §10.2 from events + corrections | Each metric unit-tested against a synthetic event stream |
| J3 | `GET /metrics` server-rendered tables, split by purpose for cost | Dashboard renders from a real run |
| J4 | Alert 1 — escalation-rate drift beyond 2σ over a trailing 20-quote window | Fires on injected drift in both directions |
| J5 | Alert 2 — confidently wrong (confidence ≥ 0.85, later corrected), per occurrence | Fires on an induced case; `alert` row written |

### Chunk K — Evaluation

| Step | Work | Exit |
|---|---|---|
| K1 | Golden set layout: `extraction/`, `matching/`, `policy/`, `conversations/`; seeded from existing fixtures | Directory populated and committed |
| K2 | `run_eval.py` executing the full pipeline over the holdout under `ReplayLLMClient` | Runs offline, free, deterministic |
| K3 | Delta reporting against `eval/baselines/*.json` | Output shows metric, current, baseline, delta |
| K4 | CI gate failing on regression in extraction accuracy or confidently-wrong rate | Injected regression fails the build |
| K5 | Correction → golden case appender | A reviewer correction becomes an eval case on the next run |

### Chunk L — Iterate & ship

| Step | Work | Exit |
|---|---|---|
| L1 | Run the holdout. Record observed metrics. **Do not tune yet.** | Honest first-run numbers captured |
| L2 | Tune thresholds against observed data; record every change with before/after | At least one documented wrong-then-corrected threshold |
| L3 | Demo driver: seeded scenario advancing the virtual clock through a full multi-round story | Reproducible one-command demo |
| L4 | README as engineering post-mortem: results, the cascade distribution, what was wrong, the alert rationale, scoped-out work | Written, not generated |
| L5 | Deploy; three-minute recording of the full arc | Public URL, public repo, video |

---

# Part 4 — Codegen prompts

## How to use these

Run them in order in a single session with the repository in context. Each prompt assumes everything before it exists and integrates with it. None produces orphaned code — every prompt ends by wiring its output into something that already runs.

Two standing instructions for whoever runs these: after each prompt, run the full test suite before moving on, and do not let the model skip ahead. If a prompt's output references something not yet built, that is a defect in the run, not permission to build it early.

---

## Prompt 01 — Repository skeleton

*Rationale: establishes tooling and the layered package layout before any logic exists, so structure is never retrofitted.*

```text
Create the foundation for a Python 3.11 project called `supplier-quote-agent`.

Requirements:

1. `pyproject.toml` using hatchling, with dependencies: fastapi, uvicorn, sqlalchemy>=2.0,
   alembic, psycopg[binary], pydantic>=2, pydantic-settings, celery, redis, jinja2,
   pdfplumber, rapidfuzz, httpx, structlog, python-dateutil, pyyaml.
   Dev dependencies: pytest, pytest-asyncio, pytest-cov, ruff, mypy, freezegun.

2. Package layout under `src/sqa/` with empty `__init__.py` files, mirroring the
   architecture's layers:
     infra/        (config, clock, db, llm)
     domain/       (models, schemas, repositories)
     enrichment/   (ingestion, extraction, matching)
     decision/     (policy, risk, merge, confidence)
     orchestration/(executor, scheduler)
     simulation/
     presentation/ (routes, templates)
     telemetry/

3. `docker-compose.yml` with three services: `app` (built from a Dockerfile,
   mounting the source, running uvicorn with reload), `db` (postgres:15 with a
   named volume and healthcheck), `redis` (redis:7). App depends on both healthchecks.

4. A `Dockerfile` for the app service.

5. `ruff.toml` and mypy config in pyproject: line length 100, strict-ish mypy
   (disallow_untyped_defs true, warn_return_any true), ruff rules E, F, I, N, UP, B, SIM.

6. pytest config: `testpaths = ["tests"]`, asyncio_mode auto, and a `tests/`
   directory with `conftest.py` (empty for now).

7. A `Makefile` with targets: up, down, test, lint, typecheck, migrate, shell.

8. A minimal `src/sqa/main.py` exposing a FastAPI app with a single `GET /health`
   returning `{"status": "ok"}`.

Add a test in `tests/test_health.py` that asserts the health endpoint returns 200.

Do not implement any domain logic. This prompt establishes structure only.
```

---

## Prompt 02 — Configuration

*Rationale: every tunable in the spec is loaded from one typed place, so later prompts reference config rather than inventing constants.*

```text
Implement typed configuration in `src/sqa/infra/config.py`.

Use pydantic-settings. Define nested settings models:

- `DatabaseSettings`: url, echo (default False), pool_size
- `RedisSettings`: url
- `LLMSettings`: provider, model_id, embedding_model_id, api_key (SecretStr),
  mode (Literal["live", "record", "replay"], default "replay"),
  fixtures_dir (Path, default "fixtures/llm")
- `AgentSettings`: rounds_budget=3, time_budget_hours=120,
  chase_interval_hours=48, no_progress_limit=2
- `ConfidenceSettings`: auto_accept_min=0.85, fuzzy_threshold=0.88,
  embedding_threshold=0.82, ambiguity_delta=0.03,
  consensus_fields=["unit_price","quantity","strength_value"]
- `RiskSettings`: min_shelf_life_months=24, price_band_sigma=2.5,
  quantity_multiple_limit=100, max_lead_time_days=180
- `Settings` composing all of the above, loaded from environment with nested
  delimiter `__`, and optionally overlaid from a YAML file at `config/default.yaml`.

Provide `get_settings()` returning a cached singleton.

Requirements:
- A missing required value (api_key, database url) must raise at startup with a
  message naming the missing key. Do not fall back to defaults for these.
- Commit `config/default.yaml` containing the non-secret defaults above.
- Commit `.env.example` listing every environment variable.

Add `tests/test_config.py`: settings load from a temp YAML plus env overrides; a
missing required key raises with the key name in the message.

Wire `get_settings()` into `main.py` so startup fails fast on bad config.
```

---

## Prompt 03 — Clock and the time lint rule

*Rationale: spec §6 is architecturally invasive. It lands before any code that reads time, and the lint rule prevents regression from day one.*

```text
Implement the injected clock in `src/sqa/infra/clock.py`. This is the ONLY module
in the project permitted to read real time.

1. `Clock` Protocol with `now() -> datetime` (always timezone-aware, UTC).

2. `SystemClock` implementing it via `datetime.now(timezone.utc)`.

3. `VirtualClock`:
   - constructed with an initial datetime
   - `now()` returns the current virtual instant
   - `advance(delta: timedelta)` moves it forward
   - `advance_to(when: datetime)` moves it forward to an absolute instant;
     raises ValueError if `when` is in the past relative to the virtual now
   - thread-safe via a lock

4. A module-level `get_clock()` returning the configured clock, and a way to
   override it in tests (dependency-injection friendly — do not use a global
   mutable singleton that tests must monkeypatch).

5. A lint guard: add `scripts/check_time_usage.py` that walks `src/`, and fails
   with a non-zero exit and a file:line report if it finds `datetime.now(`,
   `datetime.utcnow(`, `time.time(`, or `date.today(` anywhere except
   `src/sqa/infra/clock.py`. Add it to the Makefile `lint` target and to CI.

Tests in `tests/test_clock.py`:
- VirtualClock advances correctly and rejects backwards movement
- SystemClock returns tz-aware UTC
- The lint script fails on a temp file containing a banned call and passes without

Add a GitHub Actions workflow `.github/workflows/ci.yml` running: ruff, mypy,
the time-usage check, and pytest.
```

---

## Prompt 04 — LLM client interface and live adapter

*Rationale: integration seam I2. Every model call in the project goes through this, so it must carry cost and trace data from the first call.*

```text
Implement the LLM abstraction in `src/sqa/infra/llm/`.

`base.py`:
- `ModelCall` dataclass: prompt_tokens, completion_tokens, cost_usd, latency_ms,
  model_id, purpose
- `StructuredResult[T]` generic: `value: T`, `call: ModelCall`
- `TextResult`: `value: str`, `call: ModelCall`
- `LLMClient` Protocol with two async methods, matching spec §2.3:
    structured(*, system, user, schema: type[BaseModel], temperature=0.0,
               purpose: str) -> StructuredResult
    text(*, system, user, temperature, purpose: str) -> TextResult
  plus `embed(*, texts: list[str], purpose: str) -> tuple[list[list[float]], ModelCall]`
- `LLMError`, `SchemaValidationError`, `ReplayMissError` exception types

`pricing.py`: a table mapping model_id to input/output cost per million tokens,
and a `compute_cost(model_id, prompt_tokens, completion_tokens) -> Decimal`.

`live.py`: `LiveLLMClient` implementing the protocol against the configured
provider. Use the provider's native structured-output/function-calling mechanism
to enforce the schema — do not ask for JSON in the prompt and parse it. Populate
ModelCall fully on every call, including latency measured around the request.

`factory.py`: `build_llm_client(settings)` returning the right stack based on
`settings.llm.mode` (live / record / replay). For now, only "live" is implemented;
raise NotImplementedError for the others with a clear message. The next prompt
completes it.

Tests in `tests/test_llm_base.py`: cost computation is correct for known token
counts; the protocol is structurally satisfied by a hand-written fake client.

Do not call a real API in tests.
```

---

## Prompt 05 — Recording and replay

*Rationale: lands before the first prompt is written, so development runs populate CI fixtures for free and cost nothing to repeat.*

```text
Complete the LLM stack with recording and replay in `src/sqa/infra/llm/`.

`hashing.py`: `request_hash(method, system, user, schema_name, temperature, model_id)`
returning a stable hex digest. It must be deterministic across processes — sort
any dict keys, normalise whitespace, and do not include timestamps or object ids.

`recording.py`: `RecordingLLMClient` — a decorator wrapping any LLMClient. On each
call it delegates, then writes a JSON file to
`{fixtures_dir}/{purpose}/{hash}.json` containing the request fields, the raw
response, the parsed value, and the ModelCall. It never overwrites an existing
file (first recording wins, so fixtures are stable).

`replay.py`: `ReplayLLMClient` — reads the fixture by hash and reconstructs the
result without any network call. On a miss it raises `ReplayMissError` naming the
hash, the purpose, and the first 200 characters of the user prompt, so the
developer can see exactly what was unrecorded.

Update `factory.py` so all three modes work:
  live    -> LiveLLMClient
  record  -> RecordingLLMClient(LiveLLMClient)
  replay  -> ReplayLLMClient

Tests in `tests/test_llm_replay.py`:
- hashing is stable across two processes for identical input, and differs on any
  changed field
- record-then-replay round-trips: the replayed value and ModelCall equal the
  recorded ones
- a replay miss raises ReplayMissError with the hash in the message
- recording does not overwrite an existing fixture

Add `fixtures/llm/.gitkeep`. Default the test suite to replay mode via conftest.
```

---

## Prompt 06 — Database, migrations, test isolation

*Rationale: last piece of Chunk A. The rollback fixture keeps every later test cheap and order-independent.*

```text
Set up persistence in `src/sqa/infra/db.py` and Alembic.

1. SQLAlchemy 2.x: `Base` declarative class, engine construction from settings,
   `SessionLocal` factory, and a `get_session()` FastAPI dependency.

2. Initialise Alembic in `alembic/` configured to read the database URL from
   settings (not from alembic.ini) and to autogenerate against `Base.metadata`.
   Create an empty baseline revision.

3. In `tests/conftest.py`, add fixtures:
   - `db_engine` (session-scoped): creates the schema once against a test database
   - `db_session` (function-scoped): opens a connection, begins a transaction,
     yields a session bound to it, and rolls back afterwards so no test leaks state
   - `settings` fixture overriding LLM mode to replay and pointing at the test DB
   - `virtual_clock` fixture returning a VirtualClock fixed at 2026-01-05T09:00:00Z

4. A `Makefile` target `migrate` running `alembic upgrade head` inside the app
   container, and `revision` for autogeneration.

Test in `tests/test_db.py`: the rollback fixture genuinely isolates — write a row
in one test, assert it is absent in the next.

This completes the foundations. State clearly in the output that no domain model
exists yet.
```

---

## Prompt 07 — Core domain models

*Rationale: the tables from spec §3 land together because they are mutually referential; splitting them would mean throwaway migrations.*

```text
Implement the core domain models in `src/sqa/domain/models.py` per spec §3, with
a single Alembic migration.

Tables: `catalogue_product`, `supplier`, `quote`, `quote_line` — columns exactly
as specified in spec §3.1–§3.3.

Requirements:
- UUID primary keys with server-side defaults
- `quote.status` and `supplier.persona` as Python enums persisted as text, with a
  check constraint listing the permitted values
- `quote_line`: unique (quote_id, line_no); every extracted field nullable, since
  absence is meaningful and drives the outstanding-field logic
- `quote_line.field_confidence` and `quote.raw_text` sized appropriately;
  field_confidence is JSONB
- Indexes: trigram GIN on `catalogue_product.inn_normalised` (enable pg_trgm in
  the migration), GIN on `catalogue_product.synonyms`, btree on
  `quote.status`, `quote.supplier_id`, `quote_line.quote_id`
- Both `created_at` and any virtual timestamps are timezone-aware

Define the `QuoteStatus` enum with exactly the states in spec §3.4 and a
module-level `ALLOWED_TRANSITIONS` mapping encoding the permitted state graph.

Tests in `tests/domain/test_models.py`: round-trip each model; the unique
constraint on (quote_id, line_no) is enforced; an invalid status is rejected by
the check constraint.
```

---

## Prompt 08 — Schemas and normalisation

*Rationale: integration seam I3. Normalisation is where messy supplier text becomes comparable data — it is pure, table-testable, and everything downstream depends on it.*

```text
Implement Pydantic schemas and normalisation in `src/sqa/domain/schemas.py` and
`src/sqa/domain/normalise.py`.

Schemas (seam I3 — the single structured representation of a quote):
- `ExtractedLine`: every field from spec §3.3's extracted set, all optional, plus
  `source_spans: dict[str, tuple[int, int]]` recording where in the source text a
  value was found when locatable
- `QuoteDocument`: supplier_ref, quote_ref, currency hint, `lines: list[ExtractedLine]`
- `Incoterm` and `DosageForm` as enums with an `UNKNOWN` member
- Field validators: currency is ISO-4217 uppercase; quantity and pack_size positive;
  unit_price non-negative with 4 decimal places; shelf_life_months positive

Normalisation functions, all pure:
- `normalise_inn(text) -> str`: lowercase, strip punctuation and extra whitespace,
  remove common salt suffixes (hydrochloride, sodium, sulfate) into a separate
  returned component rather than discarding them
- `parse_strength(text) -> tuple[Decimal, str] | None`: handles "500mg", "500 mg",
  "0.5g", "5mg/ml", "1,000 IU", "10%"
- `normalise_dosage_form(text) -> DosageForm`: maps "tabs", "tablet", "tablets",
  "film-coated tablet" to TABLET, and similar families for capsule, injection,
  oral solution, suspension, cream, ointment
- `parse_incoterm(text) -> Incoterm`
- `normalise_pack_size(text) -> int | None`: handles "30s", "box of 30", "30 x 1"

Tests in `tests/domain/test_normalise.py`: a parametrised table of at least 40
messy real-world inputs per function with expected outputs, including the cases
that must return None rather than guessing.

This module is pure. It must not import from infra or touch the database.
```

---

## Prompt 09 — Catalogue and price history seeding

*Rationale: the matching cascade needs a real reference set; using the WHO EML rather than a toy catalogue is itself a signal, and the price history gives the risk rules something to fire against on day one.*

```text
Implement catalogue seeding in `src/sqa/domain/seed/`.

1. `catalogue.py`: load the WHO Model List of Essential Medicines from a committed
   `data/who_eml.csv` (create this file with at least 200 representative entries:
   INN, strength, unit, dosage form, route, ATC code where known). For each row,
   write a `catalogue_product` with `inn_normalised` computed by `normalise_inn`
   and a `synonyms` array containing common brand names and spelling variants —
   generate 2–5 synonyms per product, including at least one plausible misspelling,
   because the fuzzy tier needs something to match against.
   The loader must be idempotent: re-running makes no changes.

2. `price_history.py`: create the `price_history` table
   (id, catalogue_product_id, unit_price, currency, observed_at, supplier_id nullable)
   with a migration. Seed at least 30 observations per product from a lognormal
   distribution with a per-product mean, so mean and standard deviation are
   meaningful. Provide `price_band(product_id, sigma) -> tuple[Decimal, Decimal]`
   computing the acceptance band, and index (catalogue_product_id, observed_at).

3. `suppliers.py`: seed 12 suppliers with varied countries, of which 2 are not
   approved and 1 has a lapsed `approved_until`. Assign each a persona from the
   spec §5.2 taxonomy and a fixed `persona_seed`.

4. A `seed` Makefile target and a `python -m sqa.domain.seed` entrypoint running
   all three in order.

Tests: seeding is idempotent; every product has ≥30 price observations; the price
band for a known product matches a hand-computed value; exactly 3 suppliers fail
approval checks.
```

---

## Prompt 10 — Repositories and guarded status transitions

*Rationale: spec §3.4 says status never changes without an event. Enforcing that in the repository rather than by convention makes it true rather than aspirational.*

```text
Implement the repository layer in `src/sqa/domain/repositories.py`.

Repositories: `QuoteRepository`, `SupplierRepository`, `CatalogueRepository`.

`QuoteRepository` must include:
- `create(quote_data) -> Quote`
- `get(quote_id)`, `get_with_lines(quote_id)`
- `list_by_status(status, limit)`
- `add_lines(quote_id, lines: list[ExtractedLine])`
- `update_line(line_id, **fields)`
- `transition(quote_id, to: QuoteStatus, *, reason: str, payload: dict) -> Quote`

Critical requirement: `transition` is the ONLY way status changes. It must
(a) validate the transition against `ALLOWED_TRANSITIONS` and raise
`InvalidTransition` naming both states if illegal, and (b) write a placeholder
`quote_event` row in the same transaction. Add a minimal `quote_event` table now
(id, quote_id, event_type, payload jsonb, created_at_real, created_at_virtual) —
Chunk J will extend it, but the transition guard needs it to exist.

Direct assignment to `quote.status` outside the repository must be impossible in
practice: make the ORM attribute private (`_status`) with a read-only `status`
property.

All repository methods take an explicit session. No repository opens its own.

Tests in `tests/domain/test_repositories.py`:
- a legal transition succeeds and writes exactly one event
- an illegal transition raises InvalidTransition with both state names
- the event and the status change share a transaction: force a failure after the
  status write and assert neither persists
```

---

## Prompt 11 — Synthetic quote generator with ground truth

*Rationale: the corpus is the substrate for every measurement in the project. Ground truth captured at generation time is what makes accuracy measurable at all; the holdout must be fixed now and never regenerated.*

```text
Implement the synthetic quote generator in `src/sqa/simulation/generator.py`.

Generate 120 supplier quotations per spec §5.4, each paired with the structured
ground-truth record it was generated FROM. Ground truth is written first; the
document is rendered from it.

Variation requirements:
- ~60% rendered as native-text PDF (reportlab), ~40% as plain-text email bodies
- Three layout families: tabular, prose paragraphs, mixed
- Product naming varied per line: INN, brand name from synonyms, abbreviation,
  or a deliberate misspelling
- 1–6 line items per quote
- Planted anomalies, distributed across the corpus and recorded in the manifest:
  at least 8 quotes missing one or more required fields, 4 with unit prices
  outside the price band, 2 from unapproved suppliers, 2 naming products absent
  from the catalogue, 3 with shelf life below the minimum, 3 with excessive
  lead times
- Deterministic: a fixed master seed reproduces the entire corpus byte-for-byte

Split 90 train / 30 holdout. Write `fixtures/quotes/manifest.json` recording, for
every quote: its id, file path, source type, ground-truth record, planted
anomalies, and split assignment.

The holdout split is frozen from this point. Add a test asserting the manifest's
holdout id list matches a checksum committed alongside it, so accidental
regeneration fails the build.

Commit the generated corpus to `fixtures/quotes/`.

Tests: regeneration from the master seed reproduces identical output; the manifest
contains every planted anomaly category; the split is 90/30 with no overlap.
```

---

## Prompt 12 — Document ingestion

*Rationale: the deliberate OCR boundary from spec §1.4 is enforced here as an explicit typed error rather than a silent empty result.*

```text
Implement ingestion in `src/sqa/enrichment/ingestion/`.

1. `types.py`: `RawDocument` dataclass (source_type, source_uri, text,
   page_count, extracted_at) and `NoTextLayerError`.

2. `pdf.py`: extract native text with pdfplumber, preserving reading order and
   inserting page markers. If the extracted text is below a configurable
   character threshold (default 50), raise `NoTextLayerError` naming the file —
   OCR is deliberately out of scope (spec §1.4, §12) and must fail loudly rather
   than returning an empty document that looks like a bad quote.

3. `email.py`: parse a plain-text email — headers (from, subject, date), body,
   and quoted-reply stripping so a chase thread does not re-ingest earlier text.
   Reply-quote detection must handle the common `>` prefix and
   "On <date>, X wrote:" forms.

4. `service.py`: `ingest(path) -> RawDocument` dispatching on file extension,
   and `ingest_reply(text, thread_history) -> RawDocument` for supplier replies.

Tests in `tests/enrichment/test_ingestion.py`:
- every PDF in the fixture corpus yields non-empty text
- a synthetically generated image-only PDF raises NoTextLayerError
- quoted replies are stripped: a two-round thread yields only the new content
- email header parsing handles missing and malformed Date headers
```

---

## Prompt 13 — Extraction with validated structured output

*Rationale: this mirrors the LLM-at-the-boundary pattern the author shipped at LSEG — the model produces structure, code decides whether the structure is usable.*

```text
Implement extraction in `src/sqa/enrichment/extraction/`.

1. `prompts.py`: system and user prompt templates. The system prompt must instruct
   the model to extract only what is literally present, to return null for absent
   fields rather than inferring plausible values, and to report for each field
   whether the value was found verbatim, normalised from the source, or inferred.
   Absence is meaningful and must never be filled with a guess.

2. `schema.py`: `RawExtraction` — the model's output shape, mirroring
   `QuoteDocument` but with a per-field `provenance` literal
   ("verbatim" | "normalised" | "inferred") and an optional character span.

3. `service.py`: `ExtractionService.extract(raw: RawDocument) -> ExtractionOutcome`
   - calls `llm.structured(..., purpose="extraction")`
   - maps `RawExtraction` to `QuoteDocument`, applying the normalisation functions
     from prompt 08 to every field
   - `ExtractionOutcome` carries the document, per-field provenance, and the ModelCall

4. Wire into a pipeline entrypoint `src/sqa/enrichment/pipeline.py` with
   `ingest_and_extract(path, session) -> Quote`, which persists the quote and its
   lines through `QuoteRepository` and transitions RECEIVED -> EXTRACTED.

Record fixtures for the whole training corpus by running in record mode, and
commit them so the test suite runs offline.

Tests: extraction over five representative fixtures produces the expected line
count and field population; provenance is populated for every non-null field;
the pipeline persists lines and transitions status exactly once.
```

---

## Prompt 14 — Validation, repair, and hard failure

*Rationale: spec §4.3 rule 2 depends on a reliable `extraction_failed_after_repair` signal. Exactly one repair attempt, then stop — bounded so a malformed document cannot consume unbounded cost.*

```text
Add validation and repair to the extraction service.

1. `validation.py`: `validate_extraction(doc: QuoteDocument) -> list[ValidationIssue]`
   checking structural coherence rather than completeness (completeness is the
   agent's concern, not extraction's):
   - at least one line item
   - no line entirely empty
   - unit_price present implies currency present
   - strength_value present implies strength_unit present
   - no duplicate line_no
   - numeric fields parse to their declared types

2. Repair: on validation failure, make exactly ONE further model call
   (purpose="extraction_repair") passing the original text, the invalid output,
   and the specific issues, asking for a corrected extraction. If the repair also
   fails validation, mark the quote `extraction_failed_after_repair = true`
   (add this boolean column with a migration) and transition to IN_REVIEW with
   reason code `EXTRACTION_FAILED`.

3. Never attempt more than one repair. Log both attempts to the trace.

Tests:
- valid extraction performs no repair call
- an induced invalid extraction triggers exactly one repair and succeeds
- an extraction invalid twice sets the flag, transitions to IN_REVIEW, and makes
  no third call
- the repair call is traced with purpose "extraction_repair"
```

---

## Prompt 15 — Extraction accuracy scorer and first baseline

*Rationale: principle P5 — the layer is not done until it is measured. This baseline is what every later change is judged against.*

```text
Implement extraction scoring in `eval/scoring/extraction.py`.

`score_extraction(predicted: QuoteDocument, truth: GroundTruthQuote) -> ExtractionScore`

Line alignment is the hard part: match predicted lines to truth lines by best
normalised-product-name similarity with a greedy one-to-one assignment. Report
unmatched predicted lines as spurious and unmatched truth lines as missed.

Per-field metrics across aligned lines: exact-match rate, null-when-truth-present
(missed), value-when-truth-null (hallucinated). Numeric fields compare with a
tolerance of 0.001; strings compare after normalisation.

Provide a CLI `python -m eval.score_extraction --split train|holdout` printing a
per-field table plus overall precision, recall, and hallucination rate, and
writing the result to `eval/baselines/extraction.json` when passed `--commit`.

Run it against the TRAINING split, commit the resulting baseline, and print the
table in the output so the numbers are visible.

Important: do NOT run against the holdout yet. The holdout is used once, in
Chunk L, after tuning is complete. Add a guard that refuses `--commit` on the
holdout split.

Tests: a perfect prediction scores 1.0 across the board; a known-degraded
prediction produces the hand-computed expected scores; alignment handles reordered
lines and differing line counts.
```

---

## Prompt 16 — Matching tiers 1 and 2

*Rationale: seam I4. The two cheap deterministic tiers should resolve the majority of line items — establishing that before any model-based tier exists makes the cascade's value visible.*

```text
Implement the first two tiers of the matching cascade in
`src/sqa/enrichment/matching/`.

1. `types.py`: `MatchTier` enum (EXACT, FUZZY, EMBEDDING, LLM, NONE),
   `MatchCandidate` (product_id, similarity, tier), `MatchResult`
   (product_id | None, tier, similarity, candidates_considered). Seam I4.

2. `exact.py`: match on the normalised tuple
   (inn_normalised, strength_value, strength_unit, dosage_form). Also try each
   entry in `synonyms`. Returns a MatchResult at tier EXACT with similarity 1.0,
   or None.

3. `fuzzy.py`: RapidFuzz `token_set_ratio` over `inn_normalised` and synonyms,
   restricted to candidates sharing dosage form where the line specifies one.
   Threshold from `settings.confidence.fuzzy_threshold`. Return the best candidate
   above threshold at tier FUZZY with its normalised similarity.
   Use the pg_trgm index to shortlist before scoring in Python — do not load the
   whole catalogue per line.

4. `cascade.py`: `MatchingCascade.match(line) -> MatchResult` running exact then
   fuzzy, returning the first hit. Tiers 3 and 4 land in the next prompt; leave a
   clearly marked extension point rather than a stub that silently returns NONE.

Tests: exact matching finds products by INN and by synonym; fuzzy resolves the
planted misspellings from the seeded synonym lists; a nonsense product name
returns NONE; the shortlist query is used (assert the whole catalogue is not
loaded).
```

---

## Prompt 17 — Matching tiers 3 and 4

*Rationale: the expensive tiers exist only for what the cheap ones cannot resolve. The ambiguity rule is what routes work to tier 4 rather than accepting a marginal embedding hit.*

```text
Complete the matching cascade with the embedding and adjudication tiers.

1. `embeddings.py`: a `catalogue_embedding` table (product_id, vector, model_id,
   created_at) with a migration. A warm-up command embedding every catalogue
   product's canonical name plus synonyms in batches, run once and cached — never
   re-embedded per query. Cosine similarity search returning the top 5.
   If pgvector is unavailable, store vectors as float arrays and compute
   similarity in Python; the catalogue is small enough that this is acceptable,
   and note this trade-off in a comment.

2. `embedding_tier.py`: search, apply `settings.confidence.embedding_threshold`.
   Ambiguity rule: if the top two candidates are within
   `settings.confidence.ambiguity_delta`, do not return a match — escalate to
   tier 4 with the top 5 as the shortlist.

3. `adjudication.py`: `llm.structured(..., purpose="adjudication")` given the raw
   product text and the 5-candidate shortlist. The response schema permits an
   explicit null choice. The prompt must instruct the model to abstain rather than
   guess when no candidate genuinely matches. Returns tier LLM at fixed
   similarity 0.60, or NONE on abstention.

4. Wire both into `cascade.py` in order. Emit a trace event per line recording
   which tiers were attempted and which resolved.

Tests: an ambiguous pair within the delta reaches adjudication; adjudication
abstention yields NONE; the embedding cache is warmed once and not re-queried;
the cascade short-circuits — a tier-1 hit makes no model call at all.
```

---

## Prompt 18 — Provenance confidence and selective consensus

*Rationale: spec §7's central claim — confidence derives from how a value was obtained, never from the model's opinion of itself. Consensus is spent only where an error is expensive.*

```text
Implement confidence scoring in `src/sqa/decision/confidence.py`. This module is
pure: no I/O, no model calls, no clock.

1. `match_confidence(result: MatchResult) -> Decimal` implementing spec §7.1
   exactly:
     EXACT     -> 1.00
     FUZZY     -> 0.70 + 0.25 * normalised_similarity
     EMBEDDING -> 0.55 + 0.25 * normalised_similarity
     LLM       -> 0.60 fixed
     NONE      -> 0.00

2. `field_confidence(provenance) -> Decimal` per spec §7.3:
     verbatim -> 0.95, normalised -> 0.90, inferred -> 0.60

3. `line_confidence(match_conf, field_confs, consensus_results) -> LineConfidence`
   carrying an overall score and the per-field map persisted to
   `quote_line.field_confidence`. Overall is the minimum across the match
   confidence and the confidences of the required fields — a line is only as
   trustworthy as its weakest necessary part.

4. In `src/sqa/enrichment/extraction/consensus.py` (impure, calls the model):
   for `settings.confidence.consensus_fields` only, run a second independent
   extraction restricted to those fields, at a different temperature with a
   minimal prompt, purpose="consensus". Agreement multiplies confidence by 1.0;
   disagreement clamps the field to 0.40, which is below auto_accept_min and
   therefore forces review.

5. Wire consensus into the extraction pipeline after matching.

Tests (table-driven, exhaustive over the pure functions): every tier and
provenance combination scores as specified; overall confidence takes the minimum;
induced disagreement on unit_price clamps to 0.40; consensus is called for exactly
the three configured fields and no others.
```

---

## Prompt 19 — Tier distribution and cost baseline

*Rationale: the tier distribution IS the cost/latency argument. Measured and committed, it becomes a README result rather than an assertion.*

```text
Implement matching metrics in `eval/scoring/matching.py`.

Compute over the training corpus:
- tier distribution: count and percentage resolving at EXACT / FUZZY / EMBEDDING /
  LLM / NONE
- match accuracy against ground truth product ids, per tier — this matters,
  because a tier that resolves often but wrongly is worse than one that abstains
- model calls per quote, split by purpose
- cost per quote in USD, split by purpose
- p50 and p95 matching latency per line

CLI: `python -m eval.score_matching --split train [--commit]`, writing to
`eval/baselines/matching.json`.

Run it, commit the baseline, and print the distribution table.

Add a `tests/test_cascade_economics.py` asserting the property the cascade exists
to guarantee: over the training corpus, strictly more than half of all line items
resolve without any model call (tiers EXACT or FUZZY). If this fails, the cascade
is misconfigured or the corpus is unrealistic — the test message should say so.
```

---

## Prompt 20 — Risk engine

*Rationale: spec §8. Wholly deterministic, because a blocked quote must be explainable to an operations person by rule and by value.*

```text
Implement the risk engine in `src/sqa/decision/risk/`. Every rule is a pure
predicate. No model call appears anywhere in this package.

1. `types.py`: `Severity` (BLOCKING, ADVISORY), `RiskFinding` (rule_code, severity,
   line_id | None, observed_value, expected_bound, message), `RiskReport` with
   `has_blocking()`, `has_advisory()`, `blocking()`, `advisory()`.

2. `rules.py`: all eight rules from spec §8.1 as pure functions over an explicit
   `RiskContext` (line, quote, supplier, price band, historical quantities,
   supplier currency history, previous values for contradiction detection):
     SUPPLIER_NOT_APPROVED     blocking
     PRODUCT_NOT_IN_CATALOGUE  blocking
     PRICE_OUTSIDE_BAND        blocking   (±sigma from settings)
     SHELF_LIFE_BELOW_MIN      blocking
     PRICE_REVISED_MID_THREAD  blocking
     QUANTITY_IMPLAUSIBLE      advisory
     CURRENCY_UNEXPECTED       advisory
     LEAD_TIME_EXCESSIVE       advisory
   Every finding must populate observed_value and expected_bound. A finding that
   cannot explain itself is a bug.

3. `engine.py`: `evaluate(context) -> RiskReport` running all rules, plus
   `persist(report, session)` writing `risk_finding` rows (new table + migration).

4. `context.py`: builds RiskContext from persisted state. This is the only impure
   part of the package.

Tests in `tests/decision/test_risk.py`: each rule tested at, just inside, and just
outside its boundary; a complete quote from an unapproved supplier produces a
blocking finding; findings render with observed and expected values populated;
`evaluate` is order-independent.

Then run across the corpus and commit `eval/baselines/risk.json` with per-rule
trigger rates. Every rule must fire at least once; if one does not, adjust the
generator's planted anomalies rather than weakening the rule.
```

---

## Prompt 21 — AgentState and the Action union

*Rationale: seam I5/I6, and the most consequential interface in the project. If state is trivially constructible in a test, the policy is provable — so it takes primitives, not ORM objects.*

```text
Implement the agent's core types in `src/sqa/decision/agent_types.py`. Pure module:
no imports from infra, domain.models, or anything that touches a session.

1. `AgentState` — a frozen dataclass constructible entirely from primitives:
     quote_id: UUID
     round_no: int
     rounds_budget: int
     deadline_virtual: datetime
     outstanding_fields: Mapping[int, frozenset[str]]   # line_no -> field names
     risk_findings: RiskReport
     extraction_failed_after_repair: bool
     consecutive_no_progress: int
     all_lines_confident: bool                          # every line >= auto_accept_min

2. `Action` sealed union:
     Accept()
     Chase(fields: Mapping[int, frozenset[str]])
     Escalate(reason: EscalationReason, detail: dict)
     Abandon(reason: str)
   with `EscalationReason` as an enum containing exactly:
     RISK_BLOCKING, RISK_ADVISORY, EXTRACTION_FAILED, ROUND_BUDGET_EXHAUSTED,
     TIME_BUDGET_EXHAUSTED, SUPPLIER_UNRESPONSIVE, CONTRADICTORY_VALUE,
     LOW_CONFIDENCE

3. A test helper `tests/factories.py` with `make_state(**overrides)` returning a
   valid default AgentState with keyword overrides, so policy tests read as a
   single line each.

Constraint to verify explicitly: `AgentState` must be constructible with no
database, no session, no mocks, and no fixtures. Add a test that builds one in a
file importing nothing but the module under test and stdlib.

Tests: the factory produces a valid state; Action members are distinguishable by
pattern matching; the union is exhaustive under `match`.
```

---

## Prompt 22 — The policy function

*Rationale: the centre of the project. Written test-first, in strict rule order, because precedence between rules is where a subtle mistake would be invisible and expensive.*

```text
Implement `select_action` in `src/sqa/decision/policy.py` exactly per spec §4.3.
Write the tests FIRST, then the implementation.

Signature: `select_action(state: AgentState, now: datetime) -> Action`

Pure: no I/O, no clock access (time arrives as the `now` argument), no logging,
no side effects.

Rules in strict precedence order:
1. Blocking risk findings -> Escalate(RISK_BLOCKING). Wins over everything,
   including a complete quote.
2. extraction_failed_after_repair -> Escalate(EXTRACTION_FAILED)
3. No outstanding fields:
     advisory findings present -> Escalate(RISK_ADVISORY)
     not all_lines_confident   -> Escalate(LOW_CONFIDENCE)
     otherwise                 -> Accept()
4. round_no >= rounds_budget -> Escalate(ROUND_BUDGET_EXHAUSTED)
5. now >= deadline_virtual   -> Escalate(TIME_BUDGET_EXHAUSTED)
6. consecutive_no_progress >= no_progress_limit -> Escalate(SUPPLIER_UNRESPONSIVE)
7. Otherwise -> Chase(outstanding_fields)

Rules 4 and 5 are INDEPENDENT stopping conditions: each must be able to fire while
the other is nowhere near its limit. Test both directions separately.

Tests in `tests/decision/test_policy.py`:
- one test per rule, each asserting the exact Action and its reason
- precedence tests: blocking risk beats completeness; extraction failure beats
  budget expiry; round budget and time budget each fire alone
- a parametrised matrix over the plausible combinations of (has_blocking,
  has_advisory, extraction_failed, outstanding_empty, all_confident,
  round_at_budget, past_deadline, no_progress_at_limit), asserting that exactly
  one action is returned and that it is the specified one
- a property test: `select_action` is deterministic and never raises for any
  well-formed state

Keep the implementation under 40 lines. If it grows past that, the rules are
being expressed indirectly — simplify.
```

---

## Prompt 23 — AgentState builder and run persistence

*Rationale: the single impure boundary around the pure policy. Isolating it here keeps prompt 22's guarantees intact.*

```text
Implement `agent_run` persistence and the state builder.

1. `src/sqa/domain/models.py`: add the `agent_run` model per spec §4.1, with a
   migration. Unique constraint on quote_id.

2. `src/sqa/orchestration/state_builder.py`:
   `build_state(session, quote_id, settings) -> AgentState`
   - loads quote, lines, risk findings, agent_run
   - computes `outstanding_fields` by checking the configured required-field set
     (spec §3.5) against each line, treating null as outstanding
   - computes `all_lines_confident` against `settings.confidence.auto_accept_min`
   - returns the frozen AgentState

3. `AgentRunRepository`: `start_run(quote_id, clock, settings)` creating a run with
   `deadline_virtual = clock.now() + time_budget`; `increment_round`;
   `set_state`; `set_next_wake`; `record_no_progress`; `reset_no_progress`.

This is the ONLY module that converts persisted state into an AgentState. The
policy still knows nothing about the database.

Tests: the builder produces the expected outstanding-field map for a partially
complete quote; optional fields (lead_time_days) are never outstanding; a fully
complete quote yields an empty map; deadline computation uses the virtual clock;
confidence threshold is read from settings, not hardcoded.
```

---

## Prompt 24 — Supplier personas and simulator

*Rationale: personas are data, each targeting one agent behaviour. The information boundary matters — a simulator that can see the agent's internals proves nothing.*

```text
Implement supplier simulation in `src/sqa/simulation/`.

1. `personas.py`: `Persona` as a frozen dataclass — name, prompt fragment,
   behaviour parameters (reply_probability, fields_per_round, silence_rounds,
   contradicts: bool, answers_wrong_field: bool, verbosity). A `PERSONAS` registry
   containing exactly the seven from spec §5.2:
     cooperative, partial, silent, evasive_on_price, misunderstands,
     contradictory, verbose
   Each entry documents, in a comment, the agent behaviour it exists to test.

2. `simulator.py`: `SupplierSimulator.reply(...) -> SupplierReply | Silence`
   (seam I7) per spec §5.1.

   Information boundary — enforce it in the signature, not by convention: the
   simulator receives only the original quote document, the chase message text,
   the round number, and prior thread messages. It must NOT receive the agent's
   outstanding-field list, confidence scores, risk findings, or budgets. A real
   supplier cannot see those.

   Persona behaviour is applied by seeded RNG for structural decisions (whether to
   reply, which subset of fields to supply, how long to wait), and by prompt
   fragment for tone and phrasing. Structure is deterministic; only wording comes
   from the model.

3. `Silence` carries the virtual duration of the silence so the scheduler can
   model it.

Tests in `tests/simulation/test_personas.py`:
- each persona produces its documented behaviour
- the same seed produces the identical reply twice
- an information-boundary test asserting the simulator's call signature cannot
  accept agent-internal state (assert on the signature, and on a run where
  `evasive_on_price` still withholds price when price is the only field asked for)
- `misunderstands` supplies a field that was NOT requested
- `contradictory` revises a previously supplied price
```

---

## Prompt 25 — Conversation recording and replay

*Rationale: makes multi-round scenarios free, instant and deterministic in CI, which is what allows the loop to be regression-tested at all.*

```text
Implement conversation recording in `src/sqa/simulation/recording.py`.

1. `ConversationRecorder`: wraps a SupplierSimulator and writes each full
   multi-round exchange to `fixtures/conversations/{persona}_{seed}.json`,
   capturing every chase message, every reply or silence with its virtual
   duration, and the virtual timestamps.

2. `ConversationReplayer`: implements the same interface, serving recorded replies
   in order. On an unexpected chase (one not present in the recording), it raises
   `ConversationDivergence` reporting the expected and actual chase text — because
   divergence means the agent's behaviour changed, which is exactly the signal a
   regression test should surface rather than silently absorb.

3. Factory selecting recorder / replayer / live by settings, matching the LLM
   client's mode.

4. Record one full conversation per persona at a fixed seed and commit them.

Tests: recording then replaying yields identical agent behaviour; a divergent
chase raises ConversationDivergence with both texts in the message; replay makes
zero model calls.
```

---

## Prompt 26 — Executor skeleton and the ACCEPT path

*Rationale: spec §4.4 requires the decision to be persisted before it is executed, so a crash mid-execution still leaves an auditable record of what was decided and why.*

```text
Implement the agent executor in `src/sqa/orchestration/executor.py`.

`AgentExecutor.run_round(session, quote_id) -> RoundOutcome` implementing spec §4.4:

1. Build AgentState via the state builder
2. `action = select_action(state, clock.now())`
3. Persist a DECISION event containing the action, its reason, and a snapshot of
   the state fields that drove it — BEFORE executing. Commit this. If execution
   then crashes, the trace still records the decision.
4. Dispatch on the action
5. Persist an ACTION event with the outcome

In this prompt implement only the `Accept` branch:
- create an `offer` table (id, quote_id, line_id, product_id, unit_price, currency,
  quantity, incoterm, lead_time_days, shelf_life_months, created_at) + migration
- write one offer row per line
- transition the quote to ACCEPTED
- set the run state to RESOLVED

Every other branch raises `NotImplementedError` naming the action. Do not stub
them with silent no-ops — an unimplemented path must be loud.

Tests:
- a complete, risk-clear, confident quote accepts and writes offers matching its lines
- the DECISION event is persisted before the ACTION event (assert ordering by id
  and by created_at)
- a crash injected after the decision leaves the DECISION event committed and no
  offer rows
- an unimplemented action raises NotImplementedError naming it
```

---

## Prompt 27 — Chase drafting with the price-invention guard

*Rationale: spec §4.5 — the autonomy boundary. The guard exists because a model inventing commercial terms in outbound correspondence is the expensive failure, not a crash.*

```text
Implement chase drafting in `src/sqa/orchestration/drafting.py`.

1. `ChaseDrafter.draft(quote, supplier, outstanding_fields, round_no, history)
   -> ChaseDraft` calling `llm.text(..., purpose="drafting")`.

   Prompt requirements: ask only for the listed outstanding fields; reference the
   original quote; never restate, propose or negotiate a price; be brief and
   professional; escalate politeness on later rounds without adding pressure.

2. The guard: after generation, scan the draft for numeric tokens that look like
   prices or quantities and are not present in the original quote. If any are
   found, regenerate ONCE with an explicit correction instruction. If the second
   attempt also fails, do not send — escalate the quote with reason
   `DRAFT_GUARD_FAILED` (add to the EscalationReason enum).

   Implement the scan conservatively: extract numeric tokens with currency symbols,
   decimal separators, or price-adjacent words, then compare against the numeric
   tokens present in the source quote. False positives here cost a regeneration;
   false negatives cost a supplier relationship, so bias toward flagging.

3. `ChaseDraft` carries subject, body, the outstanding fields it asks about, and
   the ModelCall.

Tests:
- a well-formed draft passes the guard unchanged
- a draft containing a price absent from the quote triggers exactly one
  regeneration
- failing twice escalates with DRAFT_GUARD_FAILED and produces no approval task
- the draft asks only about outstanding fields — assert no non-outstanding field
  name appears in the body
```

---

## Prompt 28 — Merge semantics

*Rationale: spec §4.6. The no-overwrite rule is what makes `misunderstands` and `contradictory` detectable rather than silently corrupting state.*

```text
Implement merge in `src/sqa/decision/merge.py`. Pure function; persistence happens
in the caller.

`merge_reply(existing: QuoteDocument, incoming: QuoteDocument,
             outstanding: Mapping[int, frozenset[str]]) -> MergeResult`

Rules per spec §4.6:
1. A field currently null is filled from the reply
2. A field already populated is NEVER silently overwritten
3. If the reply contradicts a populated field, record BOTH values and mark the
   line for escalation with CONTRADICTORY_VALUE
4. Recompute outstanding fields after merging
5. If the outstanding set did not shrink, the result carries `made_progress=False`

`MergeResult`: merged document, per-line filled fields, contradictions
(field, existing value, incoming value), made_progress flag, new outstanding map.

Critical case: a reply supplying a field that was NOT requested (the
`misunderstands` persona) fills that field if it was null, but does NOT count as
progress against the outstanding set unless an outstanding field was actually
filled. Progress is measured against what was asked for, not against activity.

Tests in `tests/decision/test_merge.py`:
- null fields fill correctly
- populated fields are not overwritten by an identical value (no spurious event)
- a contradicting value produces a contradiction record and no overwrite
- an unrequested field fills without counting as progress
- an empty reply yields made_progress=False and an unchanged outstanding map
- merging is idempotent: merging the same reply twice changes nothing the second time
```

---

## Prompt 29 — Remaining executor branches

*Rationale: closes the action space. Every reason code becomes reachable, which is a precondition for the eval suite exercising the whole policy surface.*

```text
Complete `AgentExecutor` with the CHASE, ESCALATE and ABANDON branches.

CHASE:
- draft via ChaseDrafter
- create an `approval_task` row (PENDING) — add the table now with a migration,
  per spec §9.1
- transition the quote to AWAITING_SUPPLIER
- increment round_no
- set `next_wake_virtual = clock.now() + chase_interval`
- do NOT send anything: sending happens only after human approval

ESCALATE:
- create a `review_task` row (add the table + migration per spec §9.1) with the
  reason code and a payload containing the flagged fields, risk findings and
  relevant source snippets
- transition to IN_REVIEW
- set run state ESCALATED

ABANDON:
- transition to ABANDONED, run state ABANDONED
- write an ABANDONMENT event with the outstanding fields at the point of giving up

Also add reply handling: `AgentExecutor.ingest_reply(session, quote_id, reply)`
which ingests, extracts, merges (prompt 28), persists contradictions as risk
findings, updates the no-progress counter, and re-enters `run_round`.

Tests:
- CHASE creates exactly one approval task and sends nothing
- CHASE sets next_wake_virtual to now + interval on the virtual clock
- ESCALATE creates a review task whose payload contains the flagged fields
- every EscalationReason is reachable — one test per reason code
- ingest_reply with no new information increments consecutive_no_progress
- ingest_reply that fills an outstanding field resets it to zero
```

---

## Prompt 30 — Scheduler and the silence path

*Rationale: without a wake mechanism, supplier silence is invisible and the time budget can never expire — the `silent` persona would be untestable.*

```text
Implement scheduling in `src/sqa/orchestration/scheduler.py`.

1. A Celery app configured from settings, with a beat schedule.

2. `tick()`: selects `agent_run` rows where `state = ACTIVE` and
   `next_wake_virtual <= clock.now()`, and enqueues `run_round` for each.
   Use `SELECT ... FOR UPDATE SKIP LOCKED` so concurrent workers cannot process
   the same run twice.

3. `DemoDriver` in `src/sqa/orchestration/demo_driver.py`: for demos and tests,
   advances the VirtualClock and invokes `tick()` synchronously in a loop until
   all runs reach a terminal state or a maximum iteration count is hit. This is
   what makes a five-day scenario run in seconds with no real waiting.

4. Wire the simulator in: when a run wakes and the quote is AWAITING_SUPPLIER,
   ask the simulator for a reply. `Silence` means no reply arrives and the wake
   simply re-enters `run_round`, which is where the time budget eventually fires.

Tests:
- the `silent` persona reaches TIME_BUDGET_EXHAUSTED with zero wall-clock waiting
- the `cooperative` persona resolves in one chase
- the `partial` persona resolves across multiple rounds within budget
- the `evasive_on_price` persona triggers SUPPLIER_UNRESPONSIVE via the
  no-progress rule rather than exhausting the round budget
- SKIP LOCKED prevents double processing under two concurrent workers
```

---

## Prompt 31 — End-to-end autonomous run

*Rationale: the first moment the whole system runs as one thing. Chunk H's exit condition, and the point where the outcome distribution becomes a reportable result.*

```text
Wire the full autonomous pipeline and run it over the corpus.

1. `src/sqa/orchestration/pipeline.py`:
   `process_quote(session, path) -> Quote` — ingest, extract, validate/repair,
   match, score confidence, evaluate risk, start the agent run, execute the first
   round.

2. `scripts/run_corpus.py`: processes every quote in the training split, drives
   the DemoDriver until all runs terminate, and prints a summary: outcome
   distribution (ACCEPTED / IN_REVIEW / ABANDONED), mean rounds to resolution,
   escalation reasons by frequency, total and per-quote cost, wall-clock duration.

3. Run it against replayed LLM fixtures and recorded conversations so it is free
   and deterministic.

4. Fix whatever this surfaces. Integration reliably exposes contract mismatches
   that unit tests do not — expect to find some.

Tests in `tests/test_end_to_end.py`:
- every quote in a 20-quote sample reaches a terminal state
- no quote is left ACTIVE after the driver completes
- at least one quote reaches each of ACCEPTED, IN_REVIEW and ABANDONED
- the run is reproducible: two executions produce identical outcome distributions

Commit the summary output to `eval/baselines/end_to_end.json`.
```

---

## Prompt 32 — Review UI: list and detail

*Rationale: spec §9.2 — deliberately ugly, one day maximum. The three-pane layout exists so a reviewer can see the source, the extraction and the reasoning together.*

```text
Implement the reviewer interface in `src/sqa/presentation/`.

Constraints, to be honoured strictly: server-rendered Jinja2, no JavaScript build
step, no CSS framework, one small stylesheet. This UI is judged on whether
corrections flow back into the system, not on appearance. Do not spend time on
visual design.

1. `GET /review` — open review tasks, newest first: quote ref, supplier, reason
   code, virtual age, flagged field count. Filterable by reason code.

2. `GET /review/{task_id}` — three panes per spec §9.2:
   - Left: source document text with a highlighted span for each field where a
     span was captured
   - Middle: line items in an editable table. Each field shows value, confidence
     and provenance tier. Anything below auto_accept_min is visually marked (a
     border or background is sufficient — no design work)
   - Right: risk findings rendered verbatim (rule code, observed value, expected
     bound) and the full agent trace for the quote: every round, action, reason,
     and model call with tokens and cost

3. Templates in `presentation/templates/`, one stylesheet in
   `presentation/static/`.

Tests: the list renders with real escalated quotes; the detail view renders every
pane; spans highlight at the right offsets; low-confidence fields carry the
marker class; the trace shows all rounds in order.
```

---

## Prompt 33 — Correction write-back and loop re-entry

*Rationale: the loop that turns "I built an agent" into "I improved an agent from production data". The most important behaviour in Chunk I.*

```text
Implement correction handling.

1. `correction` table per spec §9.1 (migration), capturing agent_value,
   corrected_value, agent_confidence and match_tier at the time of correction —
   these are what make later calibration analysis possible.

2. `POST /review/{task_id}/correct`:
   - write a `correction` row per changed field
   - update the quote line
   - recompute completeness and confidence
   - if the quote is now complete and risk-clear, resolve the review task and
     RE-ENTER the agent loop, which may then ACCEPT
   - if still incomplete, keep the task open and record what changed

3. `POST /review/{task_id}/override` — override an advisory finding. A free-text
   reason is MANDATORY; reject the request without one. Record the override and
   its reason as an event. An override is never silent.

4. `POST /review/{task_id}/escalate` (force-escalate) and
   `POST /review/{task_id}/dismiss`.

5. Emit a CORRECTION event for every correction, carrying the field, both values,
   and the agent's confidence — this is what Alert 2 consumes in prompt 37.

Tests:
- correcting the last outstanding field re-enters the loop and the quote reaches
  ACCEPTED
- correcting a non-final field leaves the task open
- an override without a reason is rejected with a clear error
- a correction row captures the agent's original value, confidence and match tier
- a CORRECTION event is emitted with the confidence attached
```

---

## Prompt 34 — Approval queue

*Rationale: makes the autonomy boundary from spec §4.5 real. No outbound message exists without a human having approved it.*

```text
Implement the approval interface.

1. `GET /approvals` — pending chase drafts: quote ref, supplier, round number,
   the fields being asked about, virtual age.

2. `GET /approvals/{id}` — the draft with subject and body in an editable
   textarea, alongside the original quote and the outstanding fields, so the
   reviewer can judge whether the ask is right.

3. Three actions:
   - `POST /approvals/{id}/approve` — mark APPROVED, dispatch to the simulator as
     the outbound chase, keep the quote AWAITING_SUPPLIER
   - `POST /approvals/{id}/approve` with an edited body — store `edited_body`,
     send the edited version, and record the edit as an event (a reviewer editing
     drafts repeatedly is signal about drafting quality)
   - `POST /approvals/{id}/reject` — mark REJECTED and escalate the quote with
     reason `DRAFT_REJECTED`

4. Enforce the invariant in code, not just by convention: no outbound message may
   be dispatched for an approval task that is not APPROVED. Add an assertion at
   the dispatch site and a test that attempts to bypass it.

Tests: each of the three paths; an edited approval sends the edited body and
records the edit; rejection escalates; dispatching an unapproved draft raises.
```

---

## Prompt 35 — Complete trace coverage

*Rationale: principle P4 and spec §10.1. The audit test is what makes "no untraced state change" verifiable rather than claimed.*

```text
Complete the telemetry layer in `src/sqa/telemetry/`.

1. Extend `quote_event` to the full spec §10.1 schema: agent_run_id, round_no,
   event_type, payload, cost_usd, latency_ms, model_id, purpose,
   created_at_real AND created_at_virtual.

2. `events.py`: a typed emitter with one function per event type — DECISION,
   ACTION, MODEL_CALL, STATE_CHANGE, RISK_EVAL, MERGE, ESCALATION, CORRECTION.
   Each takes a typed payload; no free-form dicts at call sites.

3. Emit at every site. Audit the codebase and add any that are missing —
   in particular every model call across extraction, repair, adjudication,
   consensus, drafting and simulation must produce a MODEL_CALL event with its
   purpose tag and cost.

4. `TraceReader`: fetches the ordered event stream for a quote, used by the review
   UI's trace pane and by the metrics module.

5. An audit test that runs a complete multi-round quote and asserts:
   - every status transition has a corresponding STATE_CHANGE event
   - every model call has a MODEL_CALL event with non-null cost and purpose
   - every round has exactly one DECISION and one ACTION event
   - the event stream ordered by created_at_real reconstructs the full history
   - both timestamps are populated on every event

Tests: the audit test above; TraceReader ordering is stable; the payload of each
event type validates against its schema.
```

---

## Prompt 36 — Metrics and dashboard

*Rationale: spec §10.2. Computed from events and corrections only, so the metrics are reconstructible from the trace rather than maintained separately.*

```text
Implement metrics in `src/sqa/telemetry/metrics.py`, computed purely from
`quote_event` and `correction` rows.

All ten metrics from spec §10.2:
- field extraction accuracy (against ground truth where available)
- match tier distribution
- escalation rate
- confidently-wrong rate: fields with confidence >= auto_accept_min that a
  reviewer later corrected
- mean rounds to resolution
- cost per quote, split by purpose
- p50 / p95 end-to-end latency per quote, excluding supplier wait time
- risk rule trigger rate by rule code
- abandonment rate
- approval edit rate: approvals sent with an edited body

Each metric is a pure function over an event stream, so each is unit-testable
against a synthetic stream with a hand-computed expected value.

`GET /metrics` renders these as plain server-side HTML tables with a time window
selector (last 24h virtual / last 7d virtual / all). No charting library.

Tests: one per metric against a synthetic event stream with a known answer;
the confidently-wrong calculation correctly joins corrections to the confidence
recorded at extraction time, not at correction time.
```

---

## Prompt 37 — The two alerts

*Rationale: spec §10.3. Alert 2 is the differentiating idea in the project — instrumenting for silent wrongness rather than for uptime.*

```text
Implement alerting in `src/sqa/telemetry/alerts.py`, with an `alert` table
(id, alert_type, severity, payload, created_at_real, created_at_virtual,
acknowledged_at) and a migration.

Alert 1 — escalation rate drift:
- computed over a trailing 20-quote window
- establish a running mean and standard deviation once at least 20 quotes exist
- fire when the current window departs the established band by more than 2σ
- fire in BOTH directions and label them differently: a rising rate means
  degradation; a falling rate may mean the agent has become inappropriately
  confident, which is the more dangerous case
- payload carries the window rate, the established mean, sigma, and direction

Alert 2 — confidently wrong:
- fires per occurrence, immediately, when a CORRECTION event arrives for a field
  whose recorded confidence was >= auto_accept_min
- payload carries quote id, line, field, agent value, corrected value, the
  confidence, and the match tier

Both write to the `alert` table and to structlog. Provide a webhook sink behind
config, unconfigured by default.

`GET /alerts` lists recent alerts with an acknowledge action.

Tests:
- Alert 1 fires on injected upward drift and on injected downward drift, with
  correct direction labelling
- Alert 1 does not fire before 20 quotes exist
- Alert 2 fires on an induced high-confidence correction and does NOT fire on a
  low-confidence one
- the alert payload contains every field needed to investigate without querying
  anything else
```

---

## Prompt 38 — Evaluation harness

*Rationale: spec §10.4. Deterministic, offline and free, so it can run on every commit.*

```text
Implement the evaluation harness in `eval/`.

1. Golden set layout per spec §10.4:
     eval/golden/extraction/   source document + ground truth
     eval/golden/matching/     product text + correct catalogue id
     eval/golden/policy/       serialised AgentState + expected Action
     eval/golden/conversations/ frozen multi-round traces
   Seed each from existing fixtures. The policy set is the most valuable: export
   every state from the prompt-22 matrix test as a golden case.

2. `eval/run_eval.py`:
   - forces LLM replay mode and conversation replay
   - runs the full pipeline over the holdout split and every golden set
   - computes all metrics from prompt 36
   - compares against `eval/baselines/*.json`
   - prints a table: metric | current | baseline | delta | status
   - exits non-zero on regression beyond a configured tolerance

3. `--commit` updates baselines, with a confirmation prompt so it cannot happen by
   accident.

4. Runs offline and free: assert zero live model calls occur during a run and fail
   loudly if any are attempted.

Tests: the runner completes on the golden sets; an injected extraction regression
produces a non-zero exit and names the regressed metric; the run makes no network
calls.
```

---

## Prompt 39 — CI gate and the correction-to-golden loop

*Rationale: closes the iteration loop. Reviewer corrections become permanent regression cases, which is the mechanical version of "iterate on real production data".*

```text
Complete the evaluation loop.

1. `eval/append_golden.py`: converts a `correction` row into a golden extraction
   case — the source document, the corrected field value, and provenance metadata
   about where the agent went wrong. Deduplicate against existing cases by content
   hash so the same correction cannot be added twice.

2. Wire it in: after a correction is written (prompt 33), enqueue a task appending
   it to the golden set. Guard against appending a case whose "correction" is
   itself later corrected, by only appending once the review task is RESOLVED.

3. Extend `.github/workflows/ci.yml` with an `eval` job running after tests:
   `python -m eval.run_eval --check`, failing the build on regression in
   extraction accuracy or the confidently-wrong rate.

4. `docs/EVAL.md`: how to run, how to interpret the delta table, when updating a
   baseline is legitimate (a deliberate, documented improvement) and when it is
   not (making a regression go away).

Tests:
- a correction becomes a golden case exactly once
- a duplicate correction does not create a second case
- CI fails on an injected regression and names the metric
- a case is not appended while its review task is still open
```

---

## Prompt 40 — Demo driver and deployment

*Rationale: the artefact a reviewer actually experiences. It has to run identically every time, in seconds.*

```text
Build the demo and deploy.

1. `scripts/demo.py` — a single command running one seeded scenario end to end:
   - a quote arrives from a `partial` supplier, missing shelf life and incoterm
   - extraction, matching, risk evaluation
   - the agent decides CHASE and drafts a follow-up
   - the draft appears in the approval queue; the script approves it
   - the supplier replies with one of the two fields
   - merge records partial progress; the agent chases again
   - the second reply contradicts an earlier price
   - the agent escalates with CONTRADICTORY_VALUE
   - a reviewer correction resolves it and the loop re-enters to ACCEPT
   - the virtual clock advances through 48-hour intervals in milliseconds
   Print a narrated timeline as it runs, showing virtual timestamps.

2. Deployment: a production `docker-compose.prod.yml` or a platform config for
   Fly.io / Render, with migrations and seeding on first boot, and a documented
   set of required environment variables. Deploy with the seeded dataset and the
   demo scenario pre-run so the review queue and metrics dashboard have real
   content on arrival.

3. `docs/DEMO.md`: how to run locally, what to watch for at each step, which URL
   shows which part.

Tests: the demo script is deterministic — two runs produce identical output; it
completes in under 60 seconds of wall clock; every stage of the narrated timeline
is reached.
```

---

## Prompt 41 — README as engineering post-mortem

*Rationale: the README is the artefact most reviewers will judge. It is written, not generated, and it leads with results including the ones that were wrong first.*

```text
Write the README. This is the last prompt and the most consequential — most
reviewers will read only this.

Structure it as an engineering post-mortem, not a tutorial:

1. **What this is and why** — two paragraphs. The problem (supplier quotes arrive
   unstructured and incomplete; resolving them is slow manual work) and the
   design thesis: the model parses and composes, the model never decides anything
   auditable.

2. **Results** — lead with the numbers from the holdout run: extraction accuracy
   per field, tier distribution, escalation rate, confidently-wrong rate, cost per
   quote, p95 latency, rounds to resolution.

3. **The cascade** — the tier distribution table with the proportion of line items
   resolving without any model call, and what that means for cost at volume.

4. **What I got wrong** — the most important section. At least one threshold that
   was wrong initially, the data that revealed it, and what it moved to. Also any
   extraction failure mode that was not anticipated, and any case where the
   deterministic matcher beat the model.

5. **Why alert on confident wrongness** — crashes are loud and someone fixes them.
   A system that is confidently wrong is never reviewed, and in a marketplace that
   is what costs money. Explain the instrumentation position directly.

6. **Where autonomy stops** — the chase-drafting boundary and why it sits there:
   the agent reads freely, but anything that speaks to a supplier in the buyer's
   name requires a person.

7. **Scoped out deliberately** — spec §12, framed as judgment rather than omission.

8. **Running it** — quickstart, demo command, eval command.

Constraints on the writing: no marketing language, no bullet lists of adjectives,
no claims the metrics do not support. Where a number is unflattering, print it
anyway — a README that reports only good numbers is not credible. Keep it under
1,500 words.

Also produce `docs/ARCHITECTURE.md` with the component diagram, the eight
integration seams and their contracts, and a short rationale for the no-framework
decision.
```

---

# Part 5 — Execution notes

## Ordering dependencies

Strict: 01→06 (foundations), 07→10 (domain), 11→15 (ingestion), 16→19 (matching),
21→23 (agent core), 26→31 (loop), 35→39 (telemetry and eval).

Flexible: prompt 20 (risk) needs only 07–10. Prompts 24–25 (simulation) need only
11–13. Either can move earlier if you want variety, or run in parallel with a
second person.

Hard blocker: **prompt 31 needs everything before it.** Expect it to surface
contract mismatches that unit tests missed — that is what it is for. Budget an
evening for the fallout rather than treating it as a quick wiring task.

## Checkpoints

Stop and assess at four points:

**After 15** — extraction baseline exists. If accuracy is poor, decide now whether
to improve prompts or accept it and note the limitation. Do not drift into
open-ended tuning; it will eat the schedule.

**After 22** — the policy is done and exhaustively tested. This is the project's
core claim. If the tests are thin here, everything downstream is less convincing.
Do not proceed until the matrix test is genuinely exhaustive.

**After 31** — the system runs autonomously end to end. Everything after this is
observability and human interface. If time is short, this is a defensible place to
stop and write up.

**After 34** — spec §9.2's one-day UI cap. If the interface has consumed more than
that, freeze it and move to telemetry.

## Cut order under time pressure

Per spec §11, cut in this order:

1. `verbose` and `misunderstands` personas (prompt 24 — keep five)
2. The embedding tier (prompt 17 — fall through fuzzy directly to adjudication)
3. Advisory risk rules (prompt 20 — keep the five blocking)
4. The metrics dashboard UI (prompt 36 — keep computation, drop the page)
5. Approval editing (prompt 34 — keep approve and reject)

**Never cut:** the policy tests (22), correction write-back (33), the
confidently-wrong alert (37), or the README (41). These are the project.

## Recording discipline

Set `LLM_MODE=record` while developing any prompt that calls a model, and commit
the fixtures it produces in the same commit as the code. Fixtures recorded later
are fixtures that were never validated against the code as written. The habit
costs nothing and makes CI free.
