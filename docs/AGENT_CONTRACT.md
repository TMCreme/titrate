# titrate — Build Agent Contract

**Read this before writing a single line. Every parallel build agent reads this file and only this file for cross-cutting decisions.**

Companion documents: [`spec.md`](spec.md) is the *what*, [`plan.md`](plan.md) is the *how and in what order*. This file resolves everything those two leave ambiguous or, in three cases noted below, get wrong against the current Anthropic API.

---

## 0. Project identity

| Thing | Value |
|---|---|
| Project name | **titrate** |
| Distribution name | `titrate` |
| Import root | `src/titrate/` — **not** `src/sqa/` (plan.md Prompt 01 says `sqa`; it is superseded by this file) |
| Console entrypoint | `titrate` |
| Tagline | An autonomous agent for pharmaceutical supplier quote intake and follow-up |
| Python | 3.11+ (dev machine runs 3.12; containers pin 3.12-slim) |
| Dep manager | `uv` locally, plain `pip install -e .[dev]` inside Docker |

Every reference to `sqa` in `plan.md` means `titrate`. Every reference to `supplier-quote-agent` as the repo name means `titrate`.

---

## 1. Layer layout — dependencies point downward only

```
src/titrate/
  infra/          L1  config.py  clock.py  db.py  llm/  embeddings/
  domain/         L2  models.py  schemas.py  normalise.py  repositories.py  seed/
  enrichment/     L3  ingestion/  extraction/  matching/  pipeline.py
  decision/       L4  policy.py  risk/  merge.py  confidence.py  agent_types.py
  orchestration/  L5  executor.py  scheduler.py  state_builder.py  drafting.py  demo_driver.py
  simulation/     L5  personas.py  simulator.py  generator.py  recording.py
  presentation/   L6  routes/  templates/  static/
  telemetry/      L6  events.py  metrics.py  alerts.py  trace.py
```

A lower layer **never** imports from a higher one. `decision/` imports only from `domain/schemas.py`, `domain/normalise.py`, and stdlib — never from `infra/`, never from `domain/models.py`, never from anything holding a DB session. A CI import-lint rule enforces this; do not weaken it.

---

## 2. The eight integration seams — exact signatures

These are frozen. If your task needs one changed, **stop and report it** rather than changing it locally; another agent is coding against the version below right now.

### I1 — `Clock` (`infra/clock.py`)

```python
class Clock(Protocol):
    def now(self) -> datetime: ...          # always tz-aware UTC

class SystemClock(Clock): ...
class VirtualClock(Clock):
    def __init__(self, start: datetime) -> None: ...
    def advance(self, delta: timedelta) -> None: ...
    def advance_to(self, when: datetime) -> None: ...   # ValueError if backwards
```

`infra/clock.py` is the **only** file in `src/` permitted to call `datetime.now`, `datetime.utcnow`, `time.time`, or `date.today`. `scripts/check_time_usage.py` fails CI otherwise. Clocks are passed as arguments or constructor params — never a module-level mutable global.

### I2 — `LLMClient` (`infra/llm/base.py`)

```python
Purpose = Literal["extraction", "extraction_repair", "adjudication",
                  "consensus", "drafting", "simulation", "generation"]

@dataclass(frozen=True)
class ModelCall:
    prompt_tokens: int
    completion_tokens: int
    cache_read_tokens: int
    cache_creation_tokens: int
    cost_usd: Decimal
    latency_ms: int
    model_id: str
    purpose: Purpose

@dataclass(frozen=True)
class StructuredResult(Generic[T]):
    value: T
    call: ModelCall

@dataclass(frozen=True)
class TextResult:
    value: str
    call: ModelCall

class LLMClient(Protocol):
    async def structured(self, *, system: str, user: str, schema: type[BaseModel],
                         effort: Effort = "low", purpose: Purpose) -> StructuredResult: ...
    async def text(self, *, system: str, user: str,
                   effort: Effort = "low", purpose: Purpose) -> TextResult: ...
```

**Deviation from spec §2.3 — read this carefully.** The spec's protocol takes `temperature: float = 0.0`. **Sending `temperature`, `top_p`, or `top_k` to `claude-opus-5` or `claude-sonnet-5` returns HTTP 400.** Those parameters were removed from the API. The determinism the spec wanted from `temperature=0` is instead provided by:

- `effort: Literal["low","medium","high","xhigh","max"]` passed as `output_config={"effort": ...}`, and
- the record/replay layer, which is what actually makes evaluation deterministic.

Every place `spec.md` or `plan.md` says "temperature", read "effort". See §5 below for what this means for selective consensus, which the spec defines *in terms of* a temperature change.

### I3 — `QuoteDocument` (`domain/schemas.py`)

Pydantic v2. `ExtractedLine` carries every extracted field from spec §3.3, all `| None`, plus `source_spans: dict[str, tuple[int, int]]`. Pure module: no imports from `infra/` or `domain/models.py`.

### I4 — `MatchResult` (`enrichment/matching/types.py`)

```python
class MatchTier(StrEnum):
    EXACT = "exact"; FUZZY = "fuzzy"; EMBEDDING = "embedding"; LLM = "llm"; NONE = "none"

@dataclass(frozen=True)
class MatchResult:
    product_id: UUID | None
    tier: MatchTier
    similarity: float          # 0.0-1.0, normalised
    candidates_considered: int
```

### I5 — `AgentState` (`decision/agent_types.py`)

Frozen dataclass, constructible from primitives alone. **Test requirement: a file importing nothing but `decision.agent_types` and stdlib must be able to build a valid state.** No ORM objects, no session, no mocks, no fixtures. Fields exactly as `plan.md` Prompt 21.

### I6 — `Action` (`decision/agent_types.py`)

Sealed union `Accept | Chase | Escalate | Abandon`, exhaustive under `match`. `EscalationReason` enum members: `RISK_BLOCKING`, `RISK_ADVISORY`, `EXTRACTION_FAILED`, `ROUND_BUDGET_EXHAUSTED`, `TIME_BUDGET_EXHAUSTED`, `SUPPLIER_UNRESPONSIVE`, `CONTRADICTORY_VALUE`, `LOW_CONFIDENCE`, `DRAFT_GUARD_FAILED`, `DRAFT_REJECTED`.

### I7 — `SupplierReply | Silence` (`simulation/simulator.py`)

The simulator's `reply()` signature must make the information boundary structurally impossible to cross: it accepts only `persona`, `seed`, `original_quote`, `chase_message`, `round_no`, `history`. It never accepts outstanding fields, confidence scores, risk findings, or budgets. A test asserts on `inspect.signature`.

### I8 — `quote_event` (`telemetry/events.py`)

Append-only. Both `created_at_real` and `created_at_virtual` populated on every row, always. Emission goes through a typed emitter with one function per event type — no free-form dicts at call sites.

---

## 3. Model configuration

Provider is Anthropic; SDK is `anthropic` (Python). No provider SDK import outside `infra/llm/anthropic_adapter.py`.

| Purpose | Default model | Effort | Rationale |
|---|---|---|---|
| `extraction` | `claude-opus-5` | `low` | The measured quality claim of the whole project. Never downgrade this one to save money. |
| `extraction_repair` | `claude-opus-5` | `medium` | It already failed once at low |
| `adjudication` | `claude-opus-5` | `low` | Pick-one-of-five from a shortlist; fires on a minority of lines |
| `consensus` | `claude-opus-5` | `medium` | Independent second look on the three expensive fields — see §5 |
| `drafting` | `claude-sonnet-5` | `low` | Outbound prose. The autonomy boundary sits here (spec §4.5), but it is held by a deterministic price-invention guard and a human approval step, not by model judgement — so this is where budget is recovered |
| `simulation` | `claude-haiku-4-5` | `low` | Persona *structure* is seeded RNG (§I7); only wording comes from the model |
| `generation` | `claude-haiku-4-5` | `medium` | Synthetic corpus. The bar is "messy and varied", not "correct" — ground truth is written first, so the model cannot get the data wrong |

All seven are **config keys**, not constants — `config/default.yaml` under `llm.models.<purpose>` and `llm.effort.<purpose>`. Swapping any purpose is a one-line YAML edit with no code change.

The two Haiku defaults are a **budget decision, not a quality judgement**, and the README must say so. See §3.1.

### 3.1 Recording budget — a hard ceiling of USD 10.00

Development recording runs against a real key. The ceiling for total lifetime spend is **USD 10.00**, enforced in code, not by hope.

**Position as of the end of Wave 3 — measured, not estimated:**

| Purpose | Calls | Actual | Original estimate |
|---|---:|---:|---:|
| `generation` (120 quotes, 2-attempt ladder) | 133 | **$0.40** | $0.78 |
| `extraction` (90 train + probes) | 95 | **$5.88** | $2.39 |
| `extraction_repair` | 1 | **$0.05** | — |
| **Spent** | **229** | **$6.33** | |
| **Remaining of $10.00** | | **$3.67** | |

**The extraction estimate was wrong by 2.4×, and the cause is output tokens, which scale with LINES — not with quotes.** Wave 3 attributed the miss to `claude-opus-5`'s adaptive thinking; **that was probed on three quotes and disproved** (`thinking_tokens == 0` on every adaptive call; disabling it saved 0.8% and made quality worse). Measured cost is **$0.0174/line on train and $0.0162/line on the holdout** — nearly constant — against $0.062/quote on train and $0.072/quote on the holdout, which is not.

**Budget any future per-quote model work at $0.0165 PER LINE, not $0.063 per quote.** Wave 8 is the worked example: §3.1 reserved 30 × $0.063 = $1.89 for the holdout, the holdout carries 4.00 lines per quote against train's 3.57, extraction projected $2.001170 against $1.974955 remaining, and the run measured 26 of 30 quotes rather than 30. The denominator cost four quotations.

**FINAL POSITION, end of Wave 8 — the budget is closed. Read `scripts/show_cost.py`, which is the ledger and not this table.**

| Purpose | Calls | Actual |
|---|---:|---:|
| `extraction` (90 train + 26 holdout + probes) | 124 | **$7.977205** |
| `adjudication` (tier-4, train only) | 116 | **$0.745005** |
| `consensus` (20 train quotes) | 20 | **$0.417120** |
| `generation` (120-quote corpus) | 133 | **$0.401055** |
| `drafting` (Sonnet) | 64 | **$0.300099** |
| `extraction_repair` | 2 | **$0.127845** |
| `simulation` | 17 | **$0.016226** |
| **Spent** | **476** | **$9.984555** |
| **Remaining of $10.00** | | **$0.015445** |

**NOTHING FURTHER CAN BE RECORDED.** One extraction call is $0.062 and $0.015445 remains. The holdout ran once, for $1.959510 against the $1.89 reserved here, and reached 26 of 30 quotes; tier-4 adjudication on the holdout (~$0.273) was never funded and its 40 unresolved lines are reported as unresolved-at-tier-4, never as tier `none`. `drafting` moved to Sonnet to buy the margin that made the holdout affordable at all, and it was still $0.026 short.

Treat fixtures as expensive artefacts: commit them in the same commit as the code that produced them (`plan.md` §Recording discipline) so they are never silently invalidated.

**Enforcement — `infra/llm/budget.py`, landing in Wave 1:**

- A persistent ledger at `fixtures/llm/.ledger.json`, accumulating `cost_usd` across **all** runs and processes, keyed by purpose and model. It is committed, so the budget survives a clean checkout.
- `BudgetExceeded` is raised **before** a call is dispatched when `spent + estimated_cost > ceiling`. Estimate from a conservative per-purpose constant. A ceiling breach must never be discovered after the money is gone.
- Ledger writes are atomic and file-locked; concurrent recording agents must not lose entries to a read-modify-write race.
- `replay` mode never touches the ledger — replay is free and must stay free.
- `make cost` prints the burn-down by purpose. `budget.ceiling_usd` is config, defaulting to `10.00`.

Any agent whose task involves `LLM_MODE=record` must check the remaining balance first and report projected spend in its `DEVIATIONS:` block **before** recording.

**Pricing table** (`infra/llm/pricing.py`), USD per million tokens, input/output:

| model_id | input | output |
|---|---|---|
| `claude-opus-5` | 5.00 | 25.00 |
| `claude-sonnet-5` | 3.00 | 15.00 |
| `claude-haiku-4-5` | 1.00 | 5.00 |

Cache reads bill at ~0.1x input, cache writes at ~1.25x input — model both in `compute_cost`. Use `Decimal`, never `float`, for money.

**API call shape** for structured extraction (this is the current API; do not write a hand-rolled JSON prompt):

```python
resp = await client.messages.parse(
    model=model_id,
    max_tokens=16000,
    output_format=PydanticSchema,        # SDK validates and returns .parsed_output
    output_config={"effort": effort},
    system=system,
    messages=[{"role": "user", "content": user}],
)
value = resp.parsed_output
```

Read `resp.usage.input_tokens`, `.output_tokens`, `.cache_read_input_tokens`, `.cache_creation_input_tokens` for `ModelCall`. Check `resp.stop_reason == "refusal"` before reading content and raise a typed `LLMRefusal` — a pharmaceutical corpus can trip a classifier and a silent `content[0]` index error would be a mystifying bug.

**Do not** send `temperature`, `top_p`, `top_k`, `budget_tokens`, or a trailing assistant-turn prefill. All four are 400s on `claude-opus-5`.

---

## 4. Embeddings — spec gap, resolved here

**Anthropic has no embeddings API.** Spec §7.2 tier 3 needs one and `plan.md` Prompt 17 assumes "a provider embedding API". Resolution: a separate seam, provider-agnostic, defaulting to something that costs nothing and needs no extra key.

```python
class EmbeddingClient(Protocol):
    async def embed(self, *, texts: list[str], purpose: str) -> tuple[list[list[float]], ModelCall]: ...
```

Three adapters in `infra/embeddings/`:

1. `HashingEmbeddingClient` — **the default.** Deterministic character-n-gram TF-IDF vectoriser (scikit-learn) fitted once over the catalogue at warm-up time. Free, offline, reproducible, no extra dependency weight. The README must be honest that this is a lexical vectoriser, not a semantic one, and that it is a deliberate cost/complexity trade for a 200-product catalogue.
2. `VoyageEmbeddingClient` — used automatically when `VOYAGE_API_KEY` is present. Voyage is Anthropic's recommended embeddings partner.
3. `LocalEmbeddingClient` — `sentence-transformers` MiniLM, behind an optional `[semantic]` extra so the default Docker image stays small.

All three go through the same record/replay decorators as `LLMClient`, so CI never calls any of them. The `catalogue_embedding` table stores `model_id` alongside the vector, so switching adapters invalidates cleanly rather than silently mixing vector spaces.

---

## 5. Selective consensus — spec gap, resolved here

Spec §7.3 defines consensus as re-extracting the three high-cost fields "in an independent call (different temperature, minimal prompt)". Temperature no longer exists. The *intent* — an independently-arrived-at second opinion, not a rerun of the same computation — is preserved as follows, and this is what the implementation must do:

The consensus call differs from the primary extraction along **three** axes:
1. **Prompt** — minimal and field-scoped, asking only for `unit_price`, `quantity`, `strength_value`, with no surrounding schema context.
2. **Effort** — `medium` vs the primary's `low`.
3. **Framing** — the consensus prompt asks the model to locate and quote the source substring for each value before emitting it, which the primary extraction does not.

Different prompt → different request hash → a genuinely separate recorded fixture, so replay does not collapse the two calls into one. Agreement multiplies confidence by 1.0; disagreement clamps that field to `0.40`. The README should state that the consensus mechanism is prompt-and-effort divergence rather than sampling divergence, and why.

---

## 6. File ownership — how we avoid stepping on each other

Every agent task names the files it **owns**. Ownership is exclusive for the duration of a wave.

- **Create or edit only files you own.** If your work needs a change in a file you do not own, write the required change into your final report as a `HANDOFF:` line. The wave integrator applies it.
- **Shared files are owned by the wave integrator only:** `pyproject.toml`, `Makefile`, `docker-compose.yml`, `Dockerfile`, `.github/workflows/ci.yml`, `tests/conftest.py`, `config/default.yaml`, `alembic/versions/*`, and any `__init__.py` that re-exports.
- **Alembic migrations are serialised.** Never author a migration file directly. Report the model changes you made; the integrator generates one migration per wave with `alembic revision --autogenerate` and fixes the `down_revision` chain. Two agents autogenerating in parallel produces two heads and a broken upgrade path.
- **Never run `git commit`, `git add`, or any branch operation.** The orchestrator commits once per wave.

---

## 7. Testing conventions

- `pytest`, `asyncio_mode = auto`. Tests live in `tests/` mirroring the source tree.
- **Test-first is mandatory** for `decision/policy.py`, `decision/risk/rules.py`, `decision/merge.py`, and `decision/confidence.py`. Write the assertions, watch them fail, then implement.
- Pure-layer tests use no fixtures, no DB, no mocks — hand-built objects only.
- I/O-layer tests use the `db_session` rollback fixture. A test that leaks a row into the next test is a bug.
- LLM mode defaults to `replay` in `conftest.py`. **A test that makes a live API call fails the suite.** Assert this with a guard, don't just document it.
- Every test you write must pass before you report done. Run `pytest` on your own subtree; do not report green on an unrun suite.

## 8. Style

- `ruff` (E, F, I, N, UP, B, SIM), line length 100. `mypy` with `disallow_untyped_defs = true`, `warn_return_any = true`.
- Type every function signature including tests.
- Comments explain constraints the code cannot show. Never narrate what the next line does.
- Match the surrounding code's idiom and comment density.
- Money is `Decimal`. Time is `datetime` (tz-aware). IDs are `uuid.UUID`. Never `float` for currency, never naive datetimes.

## 9. Reporting

Your final message is a machine-read report, not prose for a human. Return:

```
FILES:      <paths you created or modified>
TESTS:      <command run> -> <pass/fail counts>
HANDOFF:    <changes needed in files you don't own, or NONE>
DEVIATIONS: <anywhere you diverged from spec/plan/this contract, and why, or NONE>
BLOCKED:    <what you could not complete and why, or NONE>
```

If you could not finish, say so plainly in `BLOCKED:`. A report claiming green on a suite you did not run is worse than a report admitting a gap.
