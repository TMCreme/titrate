# titrate

An autonomous agent for pharmaceutical supplier quote intake and follow-up.

See `docs/spec.md` for the specification, `docs/plan.md` for the build plan, and
`docs/AGENT_CONTRACT.md` for the frozen cross-cutting decisions. The full
engineering write-up is deliberately deferred to the end of the build (plan
Chunk L) so it can report measured results rather than intentions.

**Status: Wave 4 — catalogue matching, risk, and confidence.** On top of Wave 0's
foundations (configuration, the injected clock, the LLM and embedding seams with
record/replay, the database and migration layer), Wave 1's domain (the four core
tables, the pure `QuoteDocument` schemas and normalisers, the `AgentState` and
`Action` seams, the recording budget guard), Wave 2's data (the seeded WHO EML
catalogue with its price history, the repository layer and the guarded status
transition, the 120-quote synthetic corpus with its frozen holdout, and
`select_action`) and Wave 3's reading (PDF and email ingestion, structured
extraction with exactly one repair, and the committed extraction accuracy
baseline), this wave adds the four-tier matching cascade, the eight deterministic
risk rules, provenance-based confidence scoring, and selective consensus.
`docs/WAVE_0_REPORT.md` through `docs/WAVE_4_REPORT.md` record exactly what
landed in each.

**Three measurements are committed, and each was produced by a command rather
than written.** `eval/baselines/extraction.json` (90 training quotes: nine of
twelve fields at 100.00% exact match), `eval/baselines/matching.json`, and
`eval/baselines/risk.json`.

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

Lifetime spend is **$7.08** of the $10.00 ceiling; **$2.92 remains, of which
$1.89 is reserved and non-negotiable** for the Wave 8 holdout run — the one
honest end-to-end measurement the project gets. See `docs/WAVE_4_REPORT.md`
§Money.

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

## Four decisions worth stating up front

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

**`enrichment/extraction/consensus.py` is implemented and tested but has never
been recorded, and it is not wired into the pipeline.** A 90-quote consensus pass
is $1.80–$3.60 against $2.92 remaining, of which $1.89 is reserved for the Wave 8
holdout run. It was stopped rather than started; `fixtures/llm/consensus/` is
empty, and every test drives a scripted client. See `docs/WAVE_4_REPORT.md` §7.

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

**Position after Wave 4:** 345 calls, **$7.079120 spent, $2.920880 remaining**.
The $10.00 estimate that produced it was wrong in one place by 2.4× —
`extraction` cost $5.88 against a budgeted $2.39, because a required-everywhere
structured-output schema is itself a 2–3k-token prompt on every call. The
consequence is that **there is no headroom for a re-record of anything**, and
$1.89 of what is left is reserved for the Wave 8 holdout run and may not be spent
on anything else. Probe on three items and read the real number off the ledger
before committing to a pass; that discipline is the only reason Waves 3 and 4
both landed inside the ceiling.
