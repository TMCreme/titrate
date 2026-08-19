# titrate

An autonomous agent for pharmaceutical supplier quote intake and follow-up.

See `docs/spec.md` for the specification, `docs/plan.md` for the build plan, and
`docs/AGENT_CONTRACT.md` for the frozen cross-cutting decisions. The full
engineering write-up is deliberately deferred to the end of the build (plan
Chunk L) so it can report measured results rather than intentions.

**Status: Wave 7 — the human half, and the instruments.** Five server-rendered
pages now stand on top of the autonomous loop: `GET /review` and its three-pane
detail (the source document with each field's span highlighted, an editable
field table, and the risk findings and full agent trace verbatim), `GET
/approvals` and the draft view where a person approves or rejects a chase,
`GET /metrics` for all ten of spec §10.2's measures, and `GET /alerts`.
**A reviewer's correction now closes the loop**: correcting the last outstanding
field on a real escalated quotation re-enters the agent, which accepts it and
writes the offer. Behind them: `quote_event` completed to spec §10.1's full
schema with a typed emitter and a tracing LLM client, the `correction` and
`alert` tables, and both of spec §10.3's alerts. The UI is deliberately plain —
one 89-line stylesheet, no JavaScript, no framework, no chart. See
`docs/WAVE_7_REPORT.md`, whose §2 is the honest checkpoint verdict on how much
of the wave went to the UI.

On top of Wave 0's
foundations (configuration, the injected clock, the LLM and embedding seams with
record/replay, the database and migration layer), Wave 1's domain (the four core
tables, the pure `QuoteDocument` schemas and normalisers, the `AgentState` and
`Action` seams, the recording budget guard), Wave 2's data (the seeded WHO EML
catalogue with its price history, the repository layer and the guarded status
transition, the 120-quote synthetic corpus with its frozen holdout, and
`select_action`), Wave 3's reading (PDF and email ingestion, structured
extraction with exactly one repair, and the committed extraction accuracy
baseline) and Wave 4's judgement (the four-tier matching cascade, the eight
deterministic risk rules, provenance-based confidence scoring and selective
consensus) and Wave 5's agent core (the `agent_run` row, the state builder that
turns database rows into an `AgentState`, the executor whose decision is durable
before its execution runs, the `offer` table an `ACCEPT` writes, and the
seven-persona supplier simulator with its recorded conversations) and Wave 6's
closed loop (chase drafting behind a price-invention guard, spec §4.6 merge
semantics, the CHASE / ESCALATE / ABANDON branches, the two human-in-the-loop
tables, the Celery scheduler with a demo driver that runs five virtual days in
nine seconds, and the first end-to-end autonomous run over the whole training
split), **this wave gives the loop a face and a set of instruments**.
`docs/WAVE_0_REPORT.md` through `docs/WAVE_7_REPORT.md` record exactly what
landed in each.

**The agent now runs unattended over all 90 training quotes and settles every
one of them:**

| outcome | quotes | share |
|---|---:|---:|
| ACCEPTED | 17 | 18.9% |
| IN_REVIEW | 73 | 81.1% |
| ABANDONED | 0 | see below |

Mean 1.744 rounds to resolution, 0.678 chases per quote, **0 runs left ACTIVE**.
Escalations by frequency: `risk_blocking` 36, `low_confidence` 23,
`round_budget_exhausted` 7, `contradictory_value` 6, `risk_advisory` 3,
`supplier_unresponsive` 3, `extraction_failed` 1. The whole run reproduces
**byte-identically in 8.7 seconds for $0.00** — `make end-to-end`.

**`ABANDONED` is 0 because the agent cannot give up on its own, and that is a
finding rather than a gap.** Spec §4.3's stopping rules return only
`Accept`, `Chase` and `Escalate`; every one of them hands the quotation to a
person. The only path to `ABANDONED` is an operator calling
`AgentExecutor.abandon()`. A test fails the day a §4.3 rule returns `Abandon`.

**The one thing the money bought that a free run could not: 0 of 61 real
`claude-sonnet-5` drafts tripped spec §4.5's price-invention guard.** The free
stand-in drafter never invents a value, so it cannot produce that number — but it
is otherwise proven outcome-identical to Sonnet quotation by quotation across all
90, which means every future wave can measure this corpus for nothing.

**Five measurements are committed, and each was produced by a command rather
than written.** `eval/baselines/extraction.json` (90 training quotes: nine of
twelve fields at 100.00% exact match), `eval/baselines/matching.json`,
`eval/baselines/risk.json`, `eval/baselines/end_to_end.json` (the whole train
split, and its first key says so), and `eval/baselines/consensus.json` — which
**covers 20 of the 90 training quotes, not all 90**, and also says so in its
first key. The consensus headline is a null result: **0 of 229 field comparisons
disagreed.** See below.

The matching one is the cost argument of the whole design, so it belongs here:

| tier | lines | share | accuracy |
|---|---:|---:|---:|
| exact | 214 | 66.67% | 100.00% |
| fuzzy | 8 | 2.49% | 100.00% |
| embedding | 1 | 0.31% | 100.00% |
| llm | 79 | 24.61% | 98.73% |
| none | 19 | 5.92% | — abstentions, see below |

**222 of 321 line items — 69.16% — resolve with no model call at all**, which is
the property `tests/test_cascade_economics.py` asserts and the reason the cascade
is a cascade. The 19 `none` rows are mostly brand names the catalogue carries no
synonym for (Glivec, Herceptin, Norvasc); the model was shown a shortlist that
did not contain the right answer and correctly declined to invent one.

**The embedding tier is effectively switched off by its own configured
threshold, and that is written down rather than quietly tuned away.**
`confidence.embedding_threshold` is 0.82 — a number calibrated for a semantic
embedder — and the default lexical vectoriser's top-1 cosine clears it exactly
once in 321 lines, which is why 24.61% of lines reach a paid model instead of a
free one. The measurement and the three ways out are in
`docs/WAVE_4_REPORT.md` §5. It was left alone because a baseline tuned before it
was first recorded is not a baseline.

Lifetime spend is **$8.03** of the $10.00 ceiling; **$1.97 remains, of which
$1.89 is reserved and non-negotiable** for the Wave 8 holdout run — the one
honest end-to-end measurement the project gets. That leaves **$0.08**
discretionary, which is not enough to record anything: one extraction call is
$0.063. See `docs/WAVE_6_REPORT.md` §6, which also explains where $0.21 of Wave
6's spend went and why nothing came back.

## Running it

```sh
docker compose up -d      # app on :8000, postgres on :5433, redis on :6379
make migrate              # alembic upgrade head
make seed                 # WHO EML catalogue, price history, 12 suppliers (idempotent)
make corpus               # regenerate fixtures/quotes/ from the master seed
make extract              # extract the train split from fixtures only (free, offline)
make score                # score eval/predictions/train.json against ground truth
make match                # run cascade tiers 1-3 over the train split (free)
make score-matching       # score the full cascade from committed fixtures (free)
make score-risk           # per-rule risk trigger rates over the train split (free)
make score-consensus      # reproduce the consensus baseline from fixtures (free)
make conversations        # verify the seven recorded persona conversations (free)
make end-to-end           # the whole autonomous run over all 90 train quotes (free)
make end-to-end-standin   # the same run on the free stand-in drafter (free)
make ui-corpus            # the same run, keeping the rows, so the UI has something to show
make serve                # the API and the spec §9 review/approvals/metrics/alerts pages
make test                 # pytest
make lint                 # ruff + the two architectural lint rules
make typecheck            # mypy
make cost                 # recording budget burn-down
```

`docker-compose.prod.yml` is the production profile: no source mount, no
`--reload`, multiple workers, and a one-shot job that migrates and seeds before
the app is allowed to start. Its header lists the environment it requires. There
is deliberately no Fly/Render/Railway configuration in the repository — the
deploy platform is not chosen yet.

Postgres is published on **5433**, not 5432, because a natively installed
PostgreSQL commonly already holds 5432 and a published container port loses that
race silently. Override with `POSTGRES_PORT`.

Once the app is up, the human half of spec §9 is at:

| route | what it is for |
|---|---|
| `GET /review` | open escalations, newest first on the virtual clock, filterable by reason code |
| `GET /review/{task_id}` | the three panes: source document with spans, editable fields, risk findings and the full trace |
| `POST /review/{task_id}/correct` `/override` `/escalate` `/dismiss` | the reviewer's four acts; a correction can re-enter the loop |
| `GET /approvals`, `GET /approvals/{id}` | chases waiting for a person, and the draft they approve or reject |
| `GET /metrics` | all ten of spec §10.2's measures, over a virtual-time window |
| `GET /alerts` | spec §10.3's alerts, unacknowledged first |

**`make test` can be run twice at once.** Each pytest process derives its own
database — `titrate_pytest_<pid>_test` — creates it on demand and drops it at
teardown, so two suites share no schema and take no lock from each other. Two
full concurrent runs finish in 74s where the same pair against one shared
database corrupt each other's schema and both fail. Set
`TITRATE_TEST_DATABASE_URL` to pin a database you want to inspect afterwards; it
is then used verbatim and never dropped.

## Eight decisions worth stating up front

Each is a place where this build knowingly diverges from what the specification
assumed, and each is the kind of thing that is dishonest to leave implicit.

### The default embedder is lexical, not semantic

Tier 3 of the matching cascade (spec §7.2) needs embeddings. Anthropic has no
embeddings API, so the seam is provider-agnostic with three adapters, and **the
default — `HashingEmbeddingClient` — is a deterministic character-n-gram TF-IDF
vectoriser, not a semantic model.** It is fitted once over the catalogue at
warm-up and captures surface form: spelling variants, abbreviations, word order.
It does not capture meaning, and it will not connect two names for the same drug
that share no characters.

That is a deliberate trade, not an oversight. The catalogue is roughly 200
products drawn from the WHO Model List of Essential Medicines, and the tiers
above this one — exact tuple match, then RapidFuzz over INN and synonyms — are
expected to resolve the large majority of line items before tier 3 is reached at
all. For the residual, a lexical vectoriser that is free, offline, reproducible
and adds no dependency weight is worth more than a semantic one that adds a key,
a cost per query and a network dependency to CI. `VoyageEmbeddingClient` (used
automatically when `VOYAGE_API_KEY` is present) and `LocalEmbeddingClient`
(MiniLM, behind the optional `[semantic]` extra) exist for when the measured tier
distribution says the trade stopped paying. `catalogue_embedding` stores
`model_id` alongside every vector, so switching adapters invalidates the cache
rather than silently mixing two vector spaces.

**Wave 4 measured the trade, and the first half of it paid while the second half
did not.** The tiers above tier 3 resolve 69.16% of line items for free, which is
what the paragraph above predicted. But tier 3 itself resolves **1 line in 321**,
because `confidence.embedding_threshold` is 0.82 and this vectoriser's top-1
cosine over the escalating lines runs p50 0.475 / p90 0.726. 0.82 is a number for
a semantic embedder; on a lexical one it is a wall. The consequence is that the
residual tier 3 exists for goes to a paid model instead: 94 adjudication calls,
$0.0067 each. Three ways out — pay it, move `llm.models.adjudication` to Haiku
(≈5× cheaper, unmeasured accuracy), or switch `embedding.provider` to
`voyage`/`local` where 0.82 means something — are costed in
`docs/WAVE_4_REPORT.md` §5. All three need the adjudication fixtures re-recorded,
which is why none was taken inside this wave's remaining budget.

### The ground truth is synthetic and written first; a model wrote only the prose

**117 of the 120 supplier quotations in `fixtures/quotes/` are model-written
prose. The other 3 — quotes 12, 51 and 117 — are the deterministic
`TemplateRenderer` output**, and those three are the designed floor rather than a
gap: each was rendered by the model, failed the post-render audit, was re-asked
with a corrective notice, and failed again, so each kept the rendering that
cannot invent. `MAX_PROSE_ATTEMPTS` is 2. A partly-template corpus that is honest
beats a fully model-written one that has been quietly repaired.

The audit is why that matters. A model asked to write a supplier quotation is
helpful by disposition, and the three helpful things it does are exactly the
three that destroy the eval: it fills in a field the record deliberately withheld,
it rounds an outlier price back to something sensible, and it corrects a
misspelled product name — deleting a planted `missing_required_field`, a planted
`price_outside_band`, and the case the matcher's misspelling tier is scored on.
None of the three leaves a trace, so `audit_document` checks every rendered
document against its ground truth before it is accepted, and the ladder above is
what happens when it does not pass.

**The ground truth is still written first and the document rendered from it**, so
prose is the only thing the model contributed. The claim that the manifest, the
planted anomalies and the 90/30 split survive a re-prose unchanged used to be a
promise; the pass has now been run and it is a **demonstrated fact** — the frozen
holdout digest is byte-identical either side of it, still
`5d8a9773…1b6f186`, and the manifest's quote ids, paths, splits, anomalies and
ground-truth records are unchanged.

The pass cost **$0.40**, not $0.00: 133 `generation` calls at the configured
`claude-haiku-4-5` (120 first attempts plus 13 second ones), and **all 133
fixtures are committed** under `fixtures/llm/generation/`. Lifetime spend across
the whole project is $0.47 — the extra $0.07 is two extraction schema probes.
That is what makes the
corpus auditable after the fact — `make test` replays every one of them and
re-derives all 120 documents' hashes without opening a socket, so "these bytes
came from those calls" is a checked statement rather than a claim. `make cost`
prints the running total against the $10.00 ceiling.

The **price history is synthetic too**: 36 lognormal observations per product
around a per-product mean, standing in for the procurement records this project
does not have. It matters because every `PRICE_OUTSIDE_BAND` finding — and every
number the eval reports for that rule — is computed from that series. The rule
and the band are real; the observations they run against are invented.

### A scanned PDF fails loudly; OCR is out of scope

Ingestion reads native PDF text with pdfplumber. A PDF that yields fewer than 50
recoverable non-whitespace characters raises `NoTextLayerError` naming the file,
its character count and the threshold — it does **not** return an empty document.
The distinction matters downstream: an empty document looks exactly like a
supplier who quoted nothing, and would be chased, scored and escalated as one.
OCR is a deliberate scope boundary (spec §1.4, §12), so the boundary is enforced
in code rather than described in prose. Page markers this module inserts are
excluded from the count, or a twelve-page scan would clear a fifty-character
threshold on markers ingestion generated itself.

### Selective consensus diverges by prompt and effort, not by sampling

Spec §7.3 specifies a second, independent extraction of the three expensive
fields — `unit_price`, `quantity`, `strength_value` — obtained "at a different
temperature". **`temperature`, `top_p` and `top_k` return HTTP 400 on
`claude-opus-5`**; the parameters no longer exist. Sampling divergence is not
available.

The intent behind the spec's mechanism was an independently-arrived-at second
opinion rather than a rerun of the same computation, and that is preserved along
three axes instead: the consensus call uses a **minimal field-scoped prompt**
with no surrounding schema context, runs at **`medium` effort against the primary
extraction's `low`**, and is **framed differently** — it asks the model to locate
and quote the source substring before emitting each value, which the primary
extraction does not.

This is arguably a stronger form of independence than a temperature change, which
perturbs sampling while leaving the computation identical. It also survives
record/replay intact: a different prompt and a different effort produce a
different request hash, so the consensus call gets its own recorded fixture
rather than collapsing into the primary extraction's. Agreement multiplies
confidence by 1.0; disagreement clamps the field to 0.40, which is below
`auto_accept_min` and therefore forces review.

The implementation adds a third outcome the spec does not name: `UNAVAILABLE`,
for a consensus call that was skipped, refused or returned null for a field. It
is treated exactly like not checking. A call that did not happen corroborates
nothing and contradicts nothing, and routing clean lines to a human because a
provider had an outage is a failure mode worth naming in the type.

**Wave 5 recorded it over 20 of the 90 training quotes — not the corpus — and
the reason is cost.** The measured price is **$0.020856 per quote**, so a full
train-split pass is **$1.877**, against $2.49 remaining with $1.89 of that
reserved for Wave 8. `eval/baselines/consensus.json` names the subset in its
first key (`quotes_checked: 20`, `quotes_in_split: 90`) and
`make score-consensus` reproduces it from the committed fixtures for nothing.
Do not read its numbers as corpus-wide.

**The result is a null result, and it is worth reporting as one: 0 of 229
decided field comparisons disagreed**, across 77 lines of 20 quotes, and 0 lines
were clamped to 0.40. The second Opus reading agreed on every `unit_price`,
`quantity` and `strength_value` it was shown, including values printed with
thousands separators and strengths embedded in text. On this corpus, selective
consensus doubles the cost of three fields and changes nothing. The mechanism is
correct, wired and demonstrably free to replay; whether it earns its price on
real supplier PDFs is a question a synthetic corpus whose other nine fields
already score 100% cannot answer — which is the reason to keep the mechanism and
not the reason to pay for it 90 times.

### The simulated supplier cannot see the agent's state, structurally

The seven supplier personas (spec §5.2) are the only thing the follow-up loop is
measured against, so a simulator that could read the agent's outstanding-field
list would make every chase look well-targeted and the measurement worthless.
The boundary is therefore in the signature rather than in a convention:
`SupplierSimulator.reply` accepts exactly `persona`, `seed`, `original_quote`,
`chase_message`, `round_no`, `history`, all keyword-only, **with no `**kwargs`** —
so `outstanding_fields`, `confidence`, `risk_findings`, `rounds_budget` and
`deadline_virtual` are each a `TypeError`, and a test asserts on
`inspect.signature` including the absence of the var-keyword.

The consequence is the interesting part: **which fields were asked for has to be
parsed out of the chase prose**, exactly as a real supplier would. The agent's
wording is therefore load-bearing for the simulation, which is the honest version
of the problem rather than an inconvenience.

Persona *structure* — reply or stay silent, how long, which subset of fields,
which wrong field, how far a price moves — is drawn from a `random.Random` seeded
by blake2b over `(persona, seed, round_no)` before any call is made; only wording
comes from the model, which is why `simulation` runs on Haiku. Keying on the
round rather than carrying state means round 3 reproduces without replaying
rounds 1 and 2. `SupplierSimulator(llm=None)` composes the body deterministically
and costs nothing, which is how 293 simulation tests run for $0.00.

Seven conversations — one per persona, three rounds each, at seed 20260817 — are
recorded under `fixtures/conversations/` for **$0.016226** total, and
`make conversations` re-runs all seven from the committed fixtures and diffs
them. A replayed conversation dispatches **zero** model calls; a chase that
differs from the recorded one by anything more than whitespace raises
`ConversationDivergence` carrying both texts, so the Wave 6 drafter cannot change
underneath a passing test.

### The agent drafts and never sends, and that is structural too

Spec §4.5 is the project's autonomy boundary: the agent may read the world
freely, but nothing goes to a supplier in the buyer's name without a person
approving it. A `CHASE` therefore drafts, writes an `approval_task` row, and
stops. **There is no outbound transport anywhere in this codebase** — the three
modules that import anything transport-shaped are an inbound email parser, a
corpus writer that formats `.eml` files onto disk, and the optional Voyage
embeddings adapter, none of them reachable from the chase path.

The boundary is held in three independent places, because a promise in a
docstring is not one:

1. **The drafter is never shown a price.** Its prompt carries the quote
   reference, line numbers, product descriptions and the fields to ask about, and
   no commercial value at all; history reaches it as a digest of who spoke in
   which round, never as the supplier's prose. A model cannot restate a number it
   was not given.
2. **A deterministic guard scans what comes back.** Five checks — a closed set of
   every numeral the quote contains, then unit-scoped checks for durations, money,
   counts and percentages. The scoped checks are what catch the case numeral
   counting cannot see: a lead time of "30 days" when the quote states a pack size
   of 30 and no lead time at all. A rejected draft is regenerated exactly once,
   and a second failure escalates `DRAFT_GUARD_FAILED` and writes **no approval
   task** — asking a human to approve a draft the guard rejected is asking them to
   launder it. Over the whole training split, **0 of 61 real drafts were
   rejected**.
3. **Tests assert the absence of a send path against the module AST**, not by
   grep: no definition, attribute or class name in `executor.py` or `drafting.py`
   contains a send word, and neither imports `smtplib`, `httpx`, `requests`,
   `socket` or `boto3`. The `ACTION` event payload also records `"sent": false`
   explicitly, so a trace reader concludes it from a value rather than from an
   absence.

**Wave 7 gave the project a transport, and there is exactly one.** The approvals
UI is where sending first becomes necessary, so `orchestration/dispatch.py` is
the single point of exit and the AST walk changed shape rather than being
retired: it now asserts that `dispatch.py` is the *only* module of
`orchestration/` or `presentation/` that defines a send or imports a transport.
The invariant is stated three ways in descending order of how hard each is to
defeat. `OutboundMessage.__post_init__` raises unless the message says
`APPROVED`, so a caller who skips the dispatch function and calls a transport
directly still cannot construct the argument. `dispatch_chase` has **no `body`
parameter at all** — the text is derived from the row, so "approve this task but
send that text" is not expressible. And `ApprovedChaseSource` gates the inbound
half: a supplier is only ever answered for a round whose draft was approved. The
default transport delivers nothing and says so; the shipped one hands the chase
to the simulator.

### The alert worth building is not the one that fires when something crashes

Spec §10.3 asks for two alerts, and the reasoning behind the second is the reason
the whole telemetry layer exists. A crash is loud and somebody fixes it. The
failure that costs money in a marketplace is a system that is **confidently
wrong**: a value the agent scored above `confidence.auto_accept_min`, therefore
never routed to a person, and wrong. Nothing about it looks like a failure from
the inside. So `CONFIDENTLY_WRONG` fires **per occurrence and immediately**,
inside the transaction that writes the correction, and it fires only above the
threshold — a reviewer fixing a value the agent had already flagged is the system
working, and an alert there would fire on every correction and be muted within a
week.

Its join is the detail that matters: the confidence it filters on is the one
recorded **at extraction time**, carried on the `CORRECTION` event, never the one
the line holds now. The correction handler necessarily rescores the field it just
wrote, so the current score is always the *reviewer's* certainty — a metric
joined to it would report a healthy zero for ever while the failure went on
happening. `telemetry/metrics.py` computes spec §10.2's confidently-wrong rate
the same way, and a test builds a stream in which the two scores are swapped and
asserts *which field* is named, so getting it backwards fails rather than passing
with a different number.

The drift alert is the aggregate form of the same worry, which is why it fires in
**both** directions and labels them differently. A rising escalation rate is
ordinary degradation and is `WARNING`. A *falling* one is `CRITICAL`: the agent
may simply have become confident, and nobody is looking at the quotations it
stopped escalating. Severity here ranks by how likely the failure is to go
unnoticed, not by how loud it is.

### The reviewer UI is deliberately plain, and that was a scheduling decision

Spec §9.2 asks for a working reviewer UI and gives it a hard cap of one working
day; plan.md makes "after 34" an explicit go/no-go. So there is no CSS framework,
no JavaScript, no chart, no image and no build step — five server-rendered Jinja2
pages and one 89-line stylesheet, and the twenty colours in it are all semantic
(severity, confidence, provenance tier) rather than decorative. Every rate on the
metrics page renders `—` when its denominator is empty rather than `0.0%`,
because an unmeasured rate and a rate of zero are different facts and the second
is what a failing system looks like. The effort went into the panes being
*correct*: every highlighted span is labelled captured-versus-located with its
character offsets, and every field that got no highlight is named with the reason
it could not be highlighted.

## Determinism and cost

Every model call goes through `LLMClient` (`infra/llm/base.py`), and every
embedding call through `EmbeddingClient` (`infra/embeddings/base.py`). Both have
record and replay decorators, and **`llm.mode` defaults to `replay` everywhere** —
in `config/default.yaml`, in CI, and forced unconditionally in the test suite.
The suite cannot make a paid call: `build_llm_client` returns the replay client
before it looks at a provider or a key.

### The two Haiku defaults are a budget decision, not a quality judgement

Five of the seven purposes run on `claude-opus-5`. Two — `simulation` and
`generation` — run on `claude-haiku-4-5`, and that is a **cost trade, not a
statement that those tasks are easy**. In both, the model supplies wording and
never judgement: persona *structure* is seeded RNG (the simulator cannot see
outstanding fields, confidence or budgets at all), and for the synthetic corpus
the ground truth is written first, so the model has no opportunity to get the
data wrong.

The arithmetic is why. Lifetime recording spend is capped at **USD 10.00**. One
clean full-corpus pass costs about **$9.59 all-Opus** — a single pass with $0.40
left, so one prompt change that forced a re-record would breach the ceiling.
Moving those two purposes to Haiku brings the pass to about **$5.45** and leaves
roughly a full re-record of headroom. If a Haiku-generated corpus turns out too
bland to exercise the extractor, it is one line in `config/default.yaml` to put
it back. `extraction` is never downgraded: it is the measured quality claim of
the whole project.

The ceiling is enforced, not documented. `infra/llm/budget.py` keeps a committed,
file-locked ledger at `fixtures/llm/.ledger.json` and raises `BudgetExceeded`
**before** a call is dispatched whenever `spent + estimated > ceiling`, so a
breach can never be discovered after the money is gone. Replay never touches the
ledger. `make cost` prints the burn-down by purpose and model.

**Position after Wave 6:** 449 calls, **$8.025045 spent, $1.974955 remaining**,
of which **$1.89 is the Wave 8 holdout reserve** and **$0.084955 is
discretionary**. Wave 6 spent $0.512579 — and only $0.300099 of that bought
anything.

**The other $0.212480 was a bug, and it is worth reading about because it is the
kind that hides.** `record` mode was assembled as `RecordingLLMClient(live)` with
no cache check before dispatch, while the recorder refuses to overwrite an
existing fixture. A call whose answer was already on disk therefore dispatched,
billed, and threw the response away: three `extraction` calls appear in the
ledger against 90 fixture files, none of which changed. The near-miss is larger
than the loss — a naive `LLM__MODE=record` pass over the training split would
have re-bought all 90 extractions for roughly **$5.67**, taking the holdout
reserve with it. `record` now replays before it records, and a test asserts that
two identical calls dispatch once. See `docs/WAVE_6_REPORT.md` §6.2.

Wave 6's two allowances were both respected — drafting $0.100677 of $0.15, the
end-to-end run $0.199422 of $0.25 — and the wave still ended $0.212480 poorer
than it should have. That ordering is deliberate: allowance compliance is not
what protects a budget.

The $10.00 estimate that produced it was wrong in one place by 2.4× —
`extraction` cost $5.88 against a budgeted $2.39, because a required-everywhere
structured-output schema is itself a 2–3k-token prompt on every call. The
consequence is that **there is no headroom for a re-record of anything**, and
$1.89 of what is left is reserved for the Wave 8 holdout run and may not be spent
on anything else. Probe on three items and read the real number off the ledger
before committing to a pass; that discipline is the only reason Waves 3 and 4
both landed inside the ceiling.
