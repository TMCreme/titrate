# Architecture

Companion to the [README](../README.md). This document is the component map, the
eight integration seams the build was parallelised across, and the reasoning
behind not using an agent framework. The frozen wording of each seam lives in
[`AGENT_CONTRACT.md`](AGENT_CONTRACT.md) §2; this file explains what each one is
holding apart and why.

## 1. Layers

Six layers under `src/titrate/`. Dependencies point downward only, and
`scripts/check_layering.py` fails CI when they do not.

```
L6  presentation/   routes, Jinja templates      telemetry/  events, metrics, alerts, trace
L5  orchestration/  executor, scheduler, state_builder, drafting, dispatch, demo_driver
    simulation/     personas, simulator, generator, recording
L4  decision/       policy, risk rules, merge, confidence, agent_types
L3  enrichment/     ingestion, extraction, matching, pipeline
L2  domain/         models, schemas, normalise, repositories, seed
L1  infra/          config, clock, db, llm/, embeddings/
```

`decision/` is the strictest: it imports only `domain/schemas.py`,
`domain/normalise.py` and the standard library. No session, no config, no clock,
no ORM object ever reaches it. That restriction is what makes the policy testable
as a pure function, and it is the reason the 256-case policy matrix can be
written without a single fixture.

## 2. Flow of one quotation

```
   inbound document (.pdf / .eml)
            │
            ▼
   ┌─────────────────────┐   pdfplumber native text, or RFC-822 parse.
   │ ingestion           │   No text layer → NoTextLayerError, never an
   └─────────┬───────────┘   empty document.
             ▼
   ┌─────────────────────┐   structured output → QuoteDocument (I3).
   │ extraction          │   Validation failure → exactly one repair pass
   └─────────┬───────────┘   at higher effort, then EXTRACTION_FAILED.
             ▼
   ┌─────────────────────┐   exact → fuzzy → embedding → llm adjudication.
   │ matching cascade    │   Emits MatchResult (I4); tier fixes the
   └─────────┬───────────┘   provenance score, never the model's opinion.
             ▼
   ┌─────────────────────┐   provenance-derived per field; selective
   │ confidence          │   consensus on unit_price, quantity,
   └─────────┬───────────┘   strength_value. Line score = min over fields.
             ▼
   ┌─────────────────────┐   eight rules, pure functions over primitives.
   │ risk engine         │   Blocking rules outrank everything, including
   └─────────┬───────────┘   a complete quote.
             ▼
   ┌─────────────────────┐   state_builder → AgentState (I5)
   │ agent loop          │   select_action(state, now) → Action (I6)
   │                     │   executor persists the DECISION before it acts
   └───┬────────┬────────┘
       │        │
   ACCEPT    CHASE ──→ drafting ──→ price-invention guard ──→ approval_task
       │        │                                                  │
       ▼        │                                       human approves/rejects
    offer rows  │                                                  │
                │                                        dispatch.py (the only
   ESCALATE ──→ review_task ──→ reviewer correction ──┐    outbound path)
                                                      │            │
                                          re-enters the loop   simulator (I7)
                                                                   │
                                                            merge (§4.6) ──┘

   cross-cutting: Clock (I1) · LLMClient (I2) · quote_event (I8) · metrics · alerts
```

Everything on that diagram runs on a virtual clock, so five simulated days of
supplier correspondence replay in seconds. Both a real and a virtual timestamp
are written on every event: real time debugs the system, virtual time
reconstructs the business timeline.

## 3. The eight seams

They exist because six agents built this in parallel. A seam is a contract narrow
enough that two people can code against it without talking, and each one also
buys a testing property that would otherwise be unavailable.

**I1 — `Clock` (`infra/clock.py`).** `now() -> datetime`, always tz-aware UTC.
`SystemClock` and `VirtualClock(start)` with `advance` / `advance_to`, which
raises on a backwards move. `clock.py` is the only file in `src/` allowed to call
`datetime.now`, `time.time` or `date.today`; `scripts/check_time_usage.py`
enforces it. Clocks are passed as arguments, never module globals. *Buys:*
deterministic time-budget tests and a five-day scenario in one second.

**I2 — `LLMClient` (`infra/llm/base.py`).** `structured(system, user, schema,
effort, purpose)` and `text(...)`, each returning the value plus a frozen
`ModelCall` carrying tokens, `cost_usd` (`Decimal`), latency, model id and
purpose. Seven purposes; each maps to a model and an effort level in
`config/default.yaml`, so swapping a model is a YAML edit. The spec's
`temperature=0.0` is gone — `temperature`, `top_p` and `top_k` are HTTP 400s on
`claude-opus-5`, and determinism comes from record/replay instead. The factory
composes decorators: `record` mode is replay-then-record over a recorder wrapping
the budget guard wrapping the provider adapter, so a request already on disk is
never dispatched and a refused call leaves no fixture behind. `TracingLLMClient`
(L6) wraps whichever client a run is given and refuses to record a call it cannot
attribute. No provider SDK is imported outside
`infra/llm/anthropic_adapter.py`. *Buys:* a free, offline,
byte-identical test suite and a lifetime spend ceiling enforced before dispatch.

**I3 — `QuoteDocument` (`domain/schemas.py`).** Pydantic v2. `ExtractedLine`
carries all twelve fields, every one `| None`, plus
`source_spans: dict[str, tuple[int, int]]` — the character offsets that make
confidence provenance-based rather than self-reported, and that the reviewer UI
highlights. A pure module: no `infra/`, no ORM. *Buys:* extraction can be scored
and replayed with no database at all.

**I4 — `MatchResult` (`enrichment/matching/types.py`).** `product_id | None`,
`tier` (`exact | fuzzy | embedding | llm | none`), normalised `similarity`, and
`candidates_considered`. The tier is the audit record of *how* the answer was
obtained, and it — not a model's stated certainty — sets the match score. *Buys:*
the tier distribution in the README §3, which is the cost argument of the design.

**I5 — `AgentState` (`decision/agent_types.py`).** A frozen, slotted dataclass of
primitives: quote id, round number and budget, virtual deadline, outstanding
fields as `{line_no: frozenset[str]}`, a `RiskReport`, two booleans and a
counter. Constructible from stdlib alone — a test importing nothing else must be
able to build one, and `tests/decision/test_state_isolation.py` holds that down.
Naive datetimes and empty outstanding-field sets are rejected in `__post_init__`,
because both silently disable a stopping rule. *Buys:* an exhaustive policy matrix
with no fixtures.

**I6 — `Action` (`decision/agent_types.py`).** Sealed union
`Accept | Chase | Escalate | Abandon`, exhaustive under `match`, with ten
`EscalationReason` members. `select_action(state, now)` returns exactly one.
Adding a branch to the executor without handling it fails type-checking. *Buys:*
the guarantee that every path out of the loop is enumerated — which is how the
README can state that `ABANDON` is unreachable autonomously rather than guess it.

**I7 — `SupplierReply | Silence` (`simulation/simulator.py`).** `reply()` accepts
only `persona`, `seed`, `original_quote`, `chase_message`, `round_no`, `history`,
keyword-only, with no `**kwargs`. Outstanding fields, confidence scores, risk
findings and budgets are each a `TypeError`, asserted via `inspect.signature`.
The simulated supplier therefore has to parse the chase prose to learn what was
asked, exactly as a real one would. Persona *structure* is seeded RNG keyed on
`(persona, seed, round_no)`; only wording comes from a model. *Buys:* a follow-up
loop whose measurements are not contaminated by the agent's own state.

**I8 — `quote_event` (`telemetry/events.py`).** Append-only, one typed payload
class per event type (`extra="forbid"`), no free-form dicts at call sites. Every
row carries both `created_at_real` and `created_at_virtual`, and every model call
is attributed to a purpose — which is what makes per-stage cost attribution and
the confidently-wrong join possible. *Buys:* metrics computed from the trace rather
than from instrumented counters, and a reviewer-visible audit of every decision.

## 4. Why no agent framework

The loop is a state machine with a persisted state row and a pure policy
function. `select_action` is thirty-odd lines and fits on one screen; the
executor is a `match` over four cases.

A framework would put indirection between the reader and the exact code that
decides whether a quotation is accepted, chased or handed to a person — and that
decision *is* the project. Three concrete properties would have been harder or
impossible to keep:

1. **The policy is a pure function of primitives.** No framework state object, no
   context manager, no callback registry sits between a test and a decision, so
   the 256-case matrix is 256 direct calls.
2. **Every model call is attributable.** Cost, latency and purpose are recorded at
   the seam. A framework that wraps calls in its own retry/tool loop would either
   hide those numbers or require reverse-engineering to recover them, and the
   $10.00 ceiling is enforced before dispatch on exactly that data.
3. **The autonomy boundary is structural.** A `CHASE` writes an `approval_task`
   and stops, and one module is permitted to send anything. Frameworks that offer
   tool-calling loops make "the agent takes an action" the default, which is
   precisely the default this system must not have.

The cost of the decision is that retries, backoff and scheduling are hand-written
— roughly a few hundred lines across the executor, scheduler and LLM decorators.
That is the trade: a small amount of plumbing in exchange for a control flow that
can be read, unit-tested and audited without knowing a framework's semantics.

Tool use, where needed, goes through the provider's structured-output API
directly via the I2 seam.
