# Supplier Quote Agent — Technical Specification

**Version** 1.0
**Author** Tonny-Bright Sogli
**Status** Ready for implementation

---

## 1. Purpose and scope

### 1.1 What this is

A production-shaped autonomous agent that ingests pharmaceutical supplier quotations, extracts them into a validated schema, matches line items against a product catalogue, applies deterministic risk rules, and runs a multi-round follow-up loop with suppliers to resolve incomplete quotes — escalating to a human reviewer wherever autonomy carries unacceptable risk.

### 1.2 Why it exists

This is a portfolio artefact built to evidence one specific capability: designing, shipping, instrumenting and iterating on an agent that makes decisions in a loop, in a domain where being wrong is expensive.

It is deliberately **not** a demonstration of prompt engineering, model fine-tuning, or chat interfaces.

### 1.3 The design thesis

The system is built on one principle, applied consistently:

> The model parses and the model composes. The model does not decide anything that must be auditable.

Extraction and drafting are model work. Risk assessment, completeness gating, and stopping conditions are deterministic code. When a decision must be explainable to a procurement officer, a rule engine produces it, not an LLM.

### 1.4 Explicitly out of scope

| Excluded | Reason |
|---|---|
| OCR / scanned document handling | High implementation cost, proves a skill not central to the thesis. Listed as future work (§12). |
| Spreadsheet ingestion (.xlsx) | Same. Future work. |
| Real email sending or receiving | Simulated. See §5. |
| Authentication / multi-tenancy | Not relevant to the thesis. |
| Model fine-tuning | Off-the-shelf models only. |
| Production-grade UI polish | Reviewer UI is deliberately minimal. See §8.1. |

---

## 2. System overview

### 2.1 Component map

```
┌─────────────────────────────────────────────────────────────┐
│                        Ingestion                            │
│  PDF (native text) / plain-text email  →  raw document      │
└───────────────────────────┬─────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                    Extraction service                       │
│  LLM structured output → QuoteDocument (Pydantic validated) │
│  Repair pass on validation failure (max 1 retry)            │
└───────────────────────────┬─────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                  Catalogue matching cascade                 │
│  exact → fuzzy → embedding → LLM adjudication               │
│  emits match + provenance-derived confidence                │
└───────────────────────────┬─────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                   Completeness gate (hard)                  │
│  all required fields present & valid?                       │
└───────────────────────────┬─────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                  Risk engine (deterministic)                │
│  approved supplier / market registration / price band /     │
│  shelf life / quantity sanity                               │
└───────────────────────────┬─────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                       Agent loop                            │
│  assess state → select action → execute → persist → repeat  │
│  actions: ACCEPT | CHASE | ESCALATE | ABANDON               │
│  budgets: rounds (N) and virtual time (T), independent      │
└───────────────────────────┬─────────────────────────────────┘
                            ▼
┌──────────────────────────┴──────────────────────────────────┐
│  Offer table            │            Review queue + UI      │
└─────────────────────────┴───────────────────────────────────┘

        Cross-cutting: virtual clock · trace store · metrics · eval harness
```

### 2.2 Technology choices

| Concern | Choice | Rationale |
|---|---|---|
| Language | Python 3.11+ | Matches the target role and the author's primary language. |
| API / web | FastAPI | Already in the author's stack; async, Pydantic-native. |
| Templates | Jinja2, server-rendered | No build step. UI is functional, not decorative. |
| Persistence | PostgreSQL 15+ | Relational fit; JSONB for traces. |
| ORM / migrations | SQLAlchemy 2.x + Alembic | Standard. |
| Background work | Celery + Redis | Already in the author's stack. |
| Schema validation | Pydantic v2 | Structured-output validation. |
| PDF text | pdfplumber | Native text only, no OCR. |
| Fuzzy matching | RapidFuzz | Fast Levenshtein / token-set ratio. |
| Embeddings | Provider embedding API, cached | Only invoked on cascade tier 3. |
| LLM | Provider-agnostic behind an interface | See §2.3. |
| Containerisation | Docker + docker-compose | Single-command local bring-up. |
| Deployment | Single container host (Fly.io / Render / Railway) | Needs a real public URL; anything cheap will do. |

### 2.3 Model provider abstraction

All model calls go through a single interface. No provider SDK is imported anywhere outside its adapter.

```python
class LLMClient(Protocol):
    async def structured(
        self,
        *,
        system: str,
        user: str,
        schema: type[BaseModel],
        temperature: float = 0.0,
        purpose: str,          # tagged onto the trace for cost attribution
    ) -> StructuredResult: ...

    async def text(
        self, *, system: str, user: str, temperature: float, purpose: str
    ) -> TextResult: ...
```

`StructuredResult` and `TextResult` both carry `value`, `prompt_tokens`, `completion_tokens`, `cost_usd`, `latency_ms`, `model_id`. Every call is written to the trace store (§9.1) before returning.

A `RecordingLLMClient` decorator persists request/response pairs to disk; a `ReplayLLMClient` serves them back by hash. Evaluation and CI run against replay, so they are deterministic, free and fast.

### 2.4 Agent framework

Deliberately none. The loop is ~200 lines of explicit Python: a state machine with a persisted state row and a policy function.

Rationale, to be stated in the README: the control flow here is small and must be auditable and unit-testable. A framework would add indirection over a loop simple enough to read in one screen, and would obscure the decision policy that is the entire point of the project. Tool-calling is used directly via the provider's function-calling API.

---

## 3. Domain model

### 3.1 Product catalogue

Seeded from the **WHO Model List of Essential Medicines**, a public dataset and the reference list LMIC procurement genuinely works from.

```
catalogue_product
  id                  uuid pk
  inn                 text not null     -- international nonproprietary name
  inn_normalised      text not null     -- lowercased, punctuation stripped, indexed
  strength_value      numeric
  strength_unit       text              -- mg, g, IU, %, mg/ml
  dosage_form         text              -- tablet, capsule, injection, oral_solution...
  route               text
  atc_code            text
  synonyms            text[]            -- brand names and common variants
  created_at          timestamptz
```

Matching key is the tuple `(inn_normalised, strength_value, strength_unit, dosage_form)`.

A GIN index on `synonyms` and a trigram index on `inn_normalised` support the fuzzy tier.

### 3.2 Supplier

```
supplier
  id                  uuid pk
  name                text not null
  email               text not null
  country             text
  is_approved         boolean not null default false
  approved_until      date
  persona             text not null     -- simulation only, see §5.2
  persona_seed        integer not null  -- deterministic replay
  created_at          timestamptz
```

### 3.3 Quote and line items

```
quote
  id                  uuid pk
  supplier_id         uuid fk -> supplier
  source_type         text not null     -- 'pdf' | 'email'
  source_uri          text not null
  raw_text            text not null
  received_at         timestamptz       -- VIRTUAL clock (§6)
  status              text not null     -- see §3.4
  created_at          timestamptz
```

```
quote_line
  id                  uuid pk
  quote_id            uuid fk -> quote
  line_no             integer not null

  -- extracted values, all nullable: absence is meaningful
  product_text        text              -- as written by the supplier
  inn                 text
  strength_value      numeric
  strength_unit       text
  dosage_form         text
  pack_size           integer
  quantity            integer
  unit_price          numeric(14,4)
  currency            char(3)
  incoterm            text              -- EXW, FOB, CIF, DDP...
  lead_time_days      integer
  shelf_life_months   integer

  -- resolution
  matched_product_id  uuid fk -> catalogue_product null
  match_tier          text              -- exact | fuzzy | embedding | llm | none
  confidence          numeric(4,3)      -- §7
  field_confidence    jsonb             -- per-field, §7.3

  unique (quote_id, line_no)
```

### 3.4 Quote status

```
RECEIVED → EXTRACTED → ASSESSED → { ACTIONABLE | AWAITING_SUPPLIER | IN_REVIEW }
                                        ↓              ↓              ↓
                                     ACCEPTED      (loop, §4)    { ACCEPTED | REJECTED }
                                                       ↓
                                                  ABANDONED
```

Every transition writes a `quote_event` row (§9.1). Status is never mutated without an event.

### 3.5 Required fields

Configurable; default required set for a line to be actionable:

`inn`, `strength_value`, `strength_unit`, `dosage_form`, `pack_size`, `quantity`, `unit_price`, `currency`, `incoterm`, `shelf_life_months`

`lead_time_days` is optional — present in the schema, never chased for.

---

## 4. The agent loop

This is the core of the project. Everything else is scaffolding for it.

### 4.1 Persisted state

```
agent_run
  id                    uuid pk
  quote_id              uuid fk -> quote, unique
  round_no              integer not null default 0
  rounds_budget         integer not null default 3
  started_at_virtual    timestamptz not null
  deadline_virtual      timestamptz not null   -- started + time budget
  next_wake_virtual     timestamptz null       -- when the scheduler should re-enter
  state                 text not null          -- ACTIVE | RESOLVED | ABANDONED | ESCALATED
  outstanding_fields    jsonb not null         -- {line_no: [field, ...]}
  last_action           text null
  created_at            timestamptz
  updated_at            timestamptz
```

### 4.2 Action space

| Action | Meaning | Terminal |
|---|---|---|
| `ACCEPT` | All lines complete and risk-clear. Write offer. | Yes |
| `CHASE` | Draft a follow-up for the outstanding fields, queue for approval. | No |
| `ESCALATE` | Route to human review with a reason code. | Yes |
| `ABANDON` | Budget exhausted with nothing actionable. Notify buyer-side. | Yes |

### 4.3 Policy function

Deterministic and pure. Given a state snapshot, returns exactly one action. This function is the most heavily unit-tested code in the project.

```python
def select_action(s: AgentState, now: datetime) -> Action:
    # 1. Hard risk stops always win, even on a complete quote.
    if s.risk_findings.has_blocking():
        return Escalate(reason=RISK_BLOCKING, findings=s.risk_findings.blocking())

    # 2. Extraction incoherence: the model produced something unusable.
    if s.extraction_failed_after_repair:
        return Escalate(reason=EXTRACTION_FAILED)

    # 3. Complete + risk-clear → accept.
    if not s.outstanding_fields:
        if s.risk_findings.has_advisory():
            return Escalate(reason=RISK_ADVISORY, findings=s.risk_findings.advisory())
        return Accept()

    # 4. Incomplete. Budgets are independent; either exhausting ends the loop.
    if s.round_no >= s.rounds_budget:
        return Escalate(reason=ROUND_BUDGET_EXHAUSTED,
                        outstanding=s.outstanding_fields)
    if now >= s.deadline_virtual:
        return Escalate(reason=TIME_BUDGET_EXHAUSTED,
                        outstanding=s.outstanding_fields)

    # 5. No progress across two consecutive chases → stop wasting rounds.
    if s.consecutive_no_progress >= 2:
        return Escalate(reason=SUPPLIER_UNRESPONSIVE,
                        outstanding=s.outstanding_fields)

    # 6. Otherwise chase.
    return Chase(fields=s.outstanding_fields)
```

**Design notes for the implementer:**

- Rule 1 precedes everything. A complete quote from an unapproved supplier must never auto-accept.
- Rule 5 exists because a supplier that replies without supplying anything new is a distinct failure mode from silence, and burning three rounds on it is waste. The `evasive` persona (§5.2) is what tests this.
- The two budgets answer different questions: rounds cap cost exposure, time caps how long a buyer waits. Whichever trips first wins. Do not collapse them.
- `select_action` takes no I/O and performs no side effects. It is called in tests thousands of times with hand-built states.

### 4.4 Round execution

```
1. Load AgentState (quote, lines, outstanding fields, risk findings, budgets).
2. action = select_action(state, clock.now())
3. Persist decision to quote_event BEFORE executing. If execution crashes,
   the trace still records what was decided and why.
4. Execute:
     ACCEPT   → write offer rows, status ACCEPTED, run state RESOLVED
     CHASE    → draft email (§4.5), create approval_task, status AWAITING_SUPPLIER,
                round_no += 1, next_wake_virtual = now + chase_interval
     ESCALATE → create review_task with reason code, status IN_REVIEW,
                run state ESCALATED
     ABANDON  → status ABANDONED, run state ABANDONED, notify
5. Persist outcome event.
```

The loop re-enters when either (a) a supplier reply is ingested against an `AWAITING_SUPPLIER` quote, or (b) the scheduler observes `next_wake_virtual <= clock.now()` — which is how supplier silence is detected.

### 4.5 Chase drafting — the autonomy boundary

The follow-up email body is drafted by the model. **It is never sent autonomously.**

```
draft → approval_task (status PENDING) → human approves → send
                                       → human edits then approves → send
                                       → human rejects → agent escalates
```

**This boundary is a deliberate design decision and must be defensible.** The rule: the agent may read from the outside world without asking, but any action that speaks to a supplier in the buyer's name requires a person. A wrong internal state costs a re-run; a wrong outbound email costs a supplier relationship.

The drafter receives: supplier name, original quote reference, the specific outstanding fields, the round number, and prior correspondence. It is instructed to ask only for the outstanding fields and never to restate or renegotiate a price.

Drafts are validated post-generation: if the body contains a numeric price not present in the original quote, the draft is rejected and regenerated once, then escalated. This is a cheap guard against the model inventing commercial terms.

### 4.6 Merge semantics

When a reply arrives, the agent re-extracts and merges into the existing quote:

- A field currently `NULL` is filled from the reply.
- A field already populated is **not** silently overwritten. If the reply contradicts it, both values are recorded and the line is escalated with reason `CONTRADICTORY_VALUE`. A supplier changing a price mid-thread is exactly the case a human must see.
- Merging recomputes `outstanding_fields`. If the set did not shrink, `consecutive_no_progress += 1`; otherwise it resets to 0.

---

## 5. Supplier simulation

### 5.1 Architecture

A second LLM plays the supplier. It is a first-class, designed component, not a test fixture — the README should present it as an adversarial simulator built to exercise the agent's failure paths.

```python
class SupplierSimulator:
    async def reply(
        self,
        *,
        persona: Persona,
        seed: int,
        original_quote: QuoteDocument,
        chase_message: str,
        round_no: int,
        history: list[Message],
    ) -> SupplierReply | Silence: ...
```

The simulator sees only what a real supplier would: the original quote it "sent", the chase text, and the thread history. It never sees the agent's internal state, outstanding-field list, confidence scores or budgets.

### 5.2 Persona taxonomy

Each persona targets one specific agent behaviour. This mapping is the point of designing them rather than prompting for variety.

| Persona | Behaviour | Agent behaviour under test |
|---|---|---|
| `cooperative` | Replies promptly with everything asked for. | Happy path: single chase resolves, then ACCEPT. |
| `partial` | Supplies a strict subset of requested fields each round. | Merge correctness; multi-round progress; resolution within budget. |
| `silent` | Never replies, or replies after the time budget. | Time-budget expiry; scheduler wake path; `TIME_BUDGET_EXHAUSTED`. |
| `evasive_on_price` | Answers everything except unit price; deflects politely. | Rule 5, `consecutive_no_progress`; round-budget expiry. |
| `misunderstands` | Answers a plausible but different question (e.g. asked for shelf life, gives lead time). | Merge must not credit the wrong field; no false progress. |
| `contradictory` | Supplies a requested field but also revises a previously agreed price. | `CONTRADICTORY_VALUE` escalation; no silent overwrite. |
| `verbose` | Correct information buried in three paragraphs of pleasantries and unrelated catalogue offers. | Extraction robustness against noise. |

`seed` fixes persona-internal randomness (which subset `partial` returns, how long `silent` waits) so any scenario is exactly reproducible.

### 5.3 Recording and replay

Development runs live against the real simulator. A curated set of full conversation traces is then frozen to `fixtures/conversations/` and replayed in CI and evaluation. Result: deterministic tests, zero API cost in CI, and a demo that can be re-run identically.

### 5.4 Initial quote generation

Same mechanism, generating the *first* document rather than a reply. Requirements:

- 120 synthetic quotes total; **30 held out** as a test set that is never inspected during tuning.
- Mixed format: ~60% native-text PDF, ~40% plain-text email.
- Deliberate variation: differing layouts (table, prose, mixed), inconsistent product naming (brand names, misspellings, abbreviations, INN vs trade name), missing fields, 3–4 price outliers, 2 unapproved suppliers, 2 products absent from the catalogue.
- Every generated quote is stored **with ground truth** — the structured record it was generated *from*. This is what makes §10 possible.

---

## 6. Virtual clock

### 6.1 Rule

Nothing in the application calls `datetime.now()`. Time is obtained from an injected clock.

```python
class Clock(Protocol):
    def now(self) -> datetime: ...

class SystemClock(Clock): ...          # production: wall time

class VirtualClock(Clock):             # demo, tests, eval
    def now(self) -> datetime: ...
    def advance(self, delta: timedelta) -> None: ...
    def advance_to(self, when: datetime) -> None: ...
```

A lint rule (`ruff` custom or a grep in CI) fails the build on any direct `datetime.now()` / `datetime.utcnow()` / `time.time()` outside `clock.py`.

### 6.2 Why

Config carries honest production values — chase after 48 hours, abandon after 120 — while a demo run fast-forwards through them in under a minute and the eval suite runs instantly. Without this, the config would carry fake 30-second intervals and the `silent` persona would be untestable.

### 6.3 Config

```yaml
agent:
  rounds_budget: 3
  time_budget_hours: 120        # 5 days
  chase_interval_hours: 48
  no_progress_limit: 2
```

### 6.4 Scheduler

A Celery beat task runs every N seconds, selects `agent_run` rows where `state = ACTIVE AND next_wake_virtual <= clock.now()`, and re-enters the loop for each. In virtual mode the demo driver advances the clock and triggers the tick directly, so no real waiting occurs.

---

## 7. Confidence

Confidence is **derived from provenance**, never self-reported by the model. A model asked how sure it is will say 0.95 about a hallucinated pack size; how a value was obtained is a fact.

### 7.1 Match-tier scores

| Tier | How obtained | Score |
|---|---|---|
| `exact` | Normalised tuple match against catalogue | 1.00 |
| `fuzzy` | RapidFuzz above threshold | 0.70 + 0.25 × normalised_similarity |
| `embedding` | Cosine similarity above threshold | 0.55 + 0.25 × normalised_similarity |
| `llm` | Model adjudication between shortlisted candidates | 0.60 fixed |
| `none` | No candidate above floor | 0.00 |

### 7.2 Cascade

Each tier runs only if the previous produced no result above its threshold.

```
exact match on (inn_normalised, strength, unit, form)
  ↓ miss
fuzzy: trigram/token-set over inn + synonyms, threshold 0.88
  ↓ miss
embedding: cosine over cached catalogue embeddings, top-5, threshold 0.82
  ↓ ambiguous (top-2 within 0.03)
LLM adjudication: shortlist of 5, structured output, must pick or return null
```

**Instrument the tier distribution.** The expected shape is that most line items resolve at `exact` or `fuzzy` and never touch a model. That distribution, reported in the README, *is* the cost/latency trade-off — demonstrated rather than asserted.

### 7.3 Field-level confidence and selective consensus

Per-field confidence is provenance-based:

- Value found **verbatim** in source text (locatable by span) → 0.95
- Value **normalised** from source (e.g. "500mg" → 500 + "mg") → 0.90
- Value **inferred** by the model, not literally present → 0.60
- Value absent → not scored; the field is outstanding

**Selective consensus** applies to high-cost fields only: `unit_price`, `quantity`, `strength_value`.

These three are extracted a second time in an independent call (different temperature, minimal prompt). Agreement multiplies confidence by 1.0; disagreement clamps it to 0.40, which forces escalation.

Rationale to state in the README: consensus doubles extraction cost, so it is spent only where an error is expensive. A wrong lead time is an annoyance; a wrong unit price is a financial loss. Same instinct as the matching cascade — the expensive path is earned, not default.

### 7.4 Routing thresholds

```yaml
confidence:
  auto_accept_min: 0.85       # line may be written without review
  review_below: 0.85          # line routed to human with field flagged
  fuzzy_threshold: 0.88
  embedding_threshold: 0.82
  consensus_fields: [unit_price, quantity, strength_value]
```

A quote auto-accepts only if **every** line clears `auto_accept_min` and no risk finding is blocking.

Thresholds live in config precisely so the README can document the initial value, why it was wrong, and what the data moved it to.

---

## 8. Risk engine

Wholly deterministic. No model call anywhere in this layer.

**Rationale, to be stated explicitly:** if a quote is blocked, an operations person must be told exactly which rule fired and on what value. "The model thought it looked unusual" is not something a procurement team can act on, appeal, or audit.

### 8.1 Rules

| Code | Severity | Condition |
|---|---|---|
| `SUPPLIER_NOT_APPROVED` | blocking | `supplier.is_approved` false, or `approved_until` past |
| `PRODUCT_NOT_IN_CATALOGUE` | blocking | No match at any cascade tier |
| `PRICE_OUTSIDE_BAND` | blocking | Unit price outside ±2.5σ of trailing mean for that catalogue product |
| `SHELF_LIFE_BELOW_MIN` | blocking | `shelf_life_months` < configured minimum (default 24) |
| `QUANTITY_IMPLAUSIBLE` | advisory | Quantity > 100× median historical order for that product |
| `CURRENCY_UNEXPECTED` | advisory | Currency not in the supplier's historical set |
| `LEAD_TIME_EXCESSIVE` | advisory | `lead_time_days` > 180 |
| `PRICE_REVISED_MID_THREAD` | blocking | Reply changes a previously supplied unit price |

**Blocking** → immediate `ESCALATE`, regardless of completeness or confidence.
**Advisory** → does not block a chase, but prevents `ACCEPT`; a complete quote with advisories escalates rather than auto-accepting.

Price bands are seeded from a `price_history` table populated during catalogue seeding, so the rule has something to fire against on day one.

Every evaluation writes a `risk_finding` row with rule code, severity, the observed value, the expected bound, and the line it applies to. The review UI renders this verbatim.

---

## 9. Human review

### 9.1 Tables

```
review_task
  id                uuid pk
  quote_id          uuid fk -> quote
  line_id           uuid fk -> quote_line null    -- null = quote-level
  reason_code       text not null
  payload           jsonb not null                -- flagged fields, findings, snippets
  status            text not null                 -- PENDING | RESOLVED | DISMISSED
  created_at_virtual timestamptz
  resolved_at_virtual timestamptz null
  resolved_by       text null
```

```
approval_task
  id                uuid pk
  quote_id          uuid fk -> quote
  agent_run_id      uuid fk -> agent_run
  draft_subject     text not null
  draft_body        text not null
  edited_body       text null
  status            text not null                 -- PENDING | APPROVED | REJECTED
  created_at_virtual timestamptz
```

```
correction
  id                uuid pk
  review_task_id    uuid fk -> review_task
  quote_line_id     uuid fk -> quote_line
  field_name        text not null
  agent_value       jsonb null
  corrected_value   jsonb not null
  agent_confidence  numeric(4,3) null
  match_tier        text null
  created_at        timestamptz
```

The `correction` table is the most important table in the system. It is what turns the project from "I built an agent" into "I built an agent and improved it from production data."

### 9.2 Reviewer UI

FastAPI + Jinja2, server-rendered, no JavaScript build step, no CSS framework beyond a single stylesheet.

**Explicit instruction to the implementer: this UI must stay ugly.** The reviewer is judged on whether corrections flow back into the eval set, not on visual design. If the UI consumes more than one working day, freeze it and move on.

Views:

**`GET /review`** — open tasks, newest first. Columns: quote ref, supplier, reason code, age (virtual), flagged field count.

**`GET /review/{id}`** — the working view. Three panes:
- *Left*: the source document text, with the span backing each extracted field highlighted where a span was captured.
- *Middle*: extracted line items in an editable table. Each field shows its value, its confidence, and its provenance tier. Anything below `auto_accept_min` is visually marked.
- *Right*: risk findings (rule code, observed value, expected bound) and the full agent trace for this quote — every round, every action, every model call with tokens and cost.

**Actions:** correct a field (writes `correction`, recomputes completeness, may re-enter the loop) · override an advisory finding with a mandatory free-text reason · force-escalate · dismiss.

**`GET /approvals` / `GET /approvals/{id}`** — pending chase drafts. Approve as-is, edit then approve, or reject. Rejection escalates the quote.

**`GET /metrics`** — the dashboard in §10.2.

### 9.3 Correction feedback loop

```
reviewer corrects a field
  → correction row written
  → quote_line updated, completeness recomputed
  → if the quote is now complete and risk-clear, the agent loop re-enters
  → the correction is appended to the golden eval set as a new case
  → next CI run scores against it
```

This loop closing is the single most important thing to demonstrate in the screen recording.

---

## 10. Instrumentation and evaluation

### 10.1 Trace store

```
quote_event
  id                uuid pk
  quote_id          uuid fk -> quote
  agent_run_id      uuid fk -> agent_run null
  round_no          integer null
  event_type        text not null      -- DECISION | ACTION | MODEL_CALL | STATE_CHANGE |
                                       -- RISK_EVAL | MERGE | ESCALATION | CORRECTION
  payload           jsonb not null
  cost_usd          numeric(10,6) null
  latency_ms        integer null
  model_id          text null
  purpose           text null          -- extraction | adjudication | drafting | consensus
  created_at_real   timestamptz        -- wall clock
  created_at_virtual timestamptz       -- simulated clock
```

Both timestamps are recorded. Real time debugs the system; virtual time reconstructs the business timeline.

Every model call is traced with its purpose tag, which is what makes per-stage cost attribution possible.

### 10.2 Metrics

| Metric | Definition | Why it matters |
|---|---|---|
| Field extraction accuracy | Per field: agreement with ground truth on the held-out set | Core quality signal |
| Match tier distribution | % resolving at exact / fuzzy / embedding / llm | Evidences the cost cascade |
| Escalation rate | Quotes escalated ÷ quotes received | Autonomy level |
| **Confidently-wrong rate** | Fields with confidence ≥ 0.85 that a reviewer corrected | See §10.3 |
| Rounds to resolution | Mean chases before ACCEPT or ESCALATE | Loop efficiency |
| Cost per quote | Sum of `cost_usd` ÷ quotes, split by purpose | Economic viability |
| p50 / p95 latency per quote | End-to-end, excluding supplier wait | Responsiveness |
| Risk rule trigger rate | Fires per rule code | Rule calibration |
| Abandonment rate | ABANDONED ÷ received | Waste |

Rendered at `/metrics` as plain server-side HTML tables. No charting library.

### 10.3 Alerting

Two alerts. Both fire to stdout and a `alert` table; wire to email or webhook if trivial.

**Alert 1 — escalation rate drift.** Escalation rate over a trailing 20-quote window departs its established band by more than 2σ. Catches both silent degradation (rate climbing) and the more dangerous case of the agent becoming inappropriately confident (rate falling).

**Alert 2 — confidently wrong.** Any field scored ≥ 0.85 that a reviewer subsequently corrected. Fires immediately, per occurrence.

**This second alert is the differentiating idea in the project and the README should say why.** Crashes are easy: loud, obvious, and someone fixes them. The failure that costs money in a marketplace is a system that is confidently wrong and therefore never reviewed. Instrumenting for silent wrongness — rather than for uptime — is the design position the whole instrumentation layer exists to express.

### 10.4 Evaluation harness

```
eval/
  golden/
    extraction/        # source doc + ground-truth structured record
    matching/          # product text + correct catalogue id
    policy/            # hand-built AgentState + expected action
    conversations/     # frozen full multi-round traces
  run_eval.py
```

`run_eval.py` executes the full pipeline against the held-out 30 quotes and the frozen conversations using `ReplayLLMClient`, then reports every metric in §10.2 with a delta against the previous committed run.

**CI gate:** any regression in field extraction accuracy or the confidently-wrong rate fails the build. Reviewer corrections are appended to `eval/golden/extraction/` as new cases, so the suite grows from production data — which is precisely the "iterate on real production data" claim, made mechanical.

---

## 11. Delivery plan

Roughly two weeks of evenings plus weekends. Sequenced so a working end-to-end path exists early and each stage adds a layer rather than a component.

**Stage 1 — Foundations (~2 evenings)**
Repo, Docker Compose (Postgres, Redis, app), Alembic migrations for all tables, `Clock` protocol with the CI lint rule, `LLMClient` interface with one adapter plus recording/replay decorators, catalogue seed from the WHO EML.
*Exit:* `docker compose up` runs; catalogue populated; a smoke test proves record and replay round-trip.

**Stage 2 — Ingestion and extraction (~2 evenings)**
Synthetic quote generator with ground truth (120 quotes, 30 held out). PDF text extraction and email parsing. Structured extraction with Pydantic validation and single repair retry.
*Exit:* held-out quotes extract with a measured, recorded baseline accuracy.

**Stage 3 — Matching and risk (~2 evenings)**
Full four-tier cascade with provenance confidence. Selective consensus on the three high-cost fields. Deterministic risk engine, all eight rules, with `price_history` seeded.
*Exit:* tier distribution and risk trigger rates reported; both committed as baselines.

**Stage 4 — The agent loop (~3 evenings) ← the core**
`select_action` as a pure function with exhaustive unit tests. Round execution, state persistence, budgets, merge semantics with contradiction detection. Supplier simulator with all seven personas. Chase drafting with the price-invention guard. Scheduler wake path for silence.
*Exit:* every persona produces its intended agent behaviour, reproducibly, from a seed.

**Stage 5 — Human loop (~2 evenings)**
Review and approval tables, the four UI views, correction write-back, loop re-entry after correction.
*Exit:* a reviewer correction visibly resolves a stuck quote end to end.

**Stage 6 — Instrumentation (~2 evenings)**
Trace store complete across all event types, metrics dashboard, both alerts, eval harness with CI gating and delta reporting.
*Exit:* `run_eval.py` produces the full table; CI fails on an injected regression.

**Stage 7 — Iterate and write up (~2 evenings)**
Run the held-out set. Tune thresholds against observed data. Record what changed and why. Write the README. Record the three-minute walkthrough. Deploy.
*Exit:* public URL, public repo, video.

**If time runs short, cut in this order:** verbose and misunderstands personas → embedding tier (fall through fuzzy to LLM) → advisory risk rules → metrics dashboard styling. **Never cut:** the policy function tests, the correction write-back, or the confidently-wrong alert.

---

## 12. Future work

State these in the README as scoped-out-deliberately, not forgotten. Scoping judgment is itself a signal.

- **OCR fallback** for scanned PDFs (Tesseract or a hosted vision model), gated on native text extraction returning below a character threshold.
- **Spreadsheet ingestion** (.xlsx / .csv) with header inference.
- **Real mailbox integration** (IMAP/SMTP or a provider webhook) replacing the simulator in production.
- **Learned confidence calibration** — using accumulated `correction` data to fit a calibration curve per provenance tier, replacing the hand-set constants in §7.1.
- **Multi-supplier comparison agent** — a second agent ranking completed offers across suppliers for the same buyer requirement.
- **Negotiation loop** — currently forbidden by design (§4.5). Any future version must keep price-affecting actions behind human approval.

---

## 13. Repository layout

```
supplier-quote-agent/
  README.md                      # written as an engineering post-mortem, not a tutorial
  spec.md                        # this document
  docker-compose.yml
  pyproject.toml
  alembic/
  src/
    clock.py                     # ONLY place time is read
    llm/                         # interface, adapters, recording, replay
    ingestion/                   # pdf, email, generator
    extraction/                  # schemas, prompts, repair
    matching/                    # cascade, confidence
    risk/                        # deterministic rules
    agent/
      state.py
      policy.py                  # select_action — pure, exhaustively tested
      executor.py
      merge.py
      drafting.py
    simulation/                  # personas, simulator
    review/                      # routes, templates
    telemetry/                   # events, metrics, alerts
  eval/
    golden/
    run_eval.py
  tests/
  fixtures/
    conversations/
    quotes/
```

---

## 14. Definition of done

- [ ] `docker compose up` brings the system up from a clean checkout with no manual steps
- [ ] A quote entering the system reaches a terminal state without intervention
- [ ] All seven supplier personas produce their intended agent behaviour, reproducibly from a seed
- [ ] A reviewer correction resolves a stuck quote and appears in the eval set
- [ ] `run_eval.py` reports every metric in §10.2 with a delta against the prior run
- [ ] CI fails on an injected extraction regression
- [ ] Both alerts demonstrably fire under induced conditions
- [ ] No `datetime.now()` outside `clock.py` (enforced in CI)
- [ ] README documents at least one threshold that was wrong initially, with the data that moved it
- [ ] Three-minute recording: quote in → chase drafted → approved → partial reply → merge → escalation → correction → resolution
- [ ] Deployed at a public URL with the seeded dataset
