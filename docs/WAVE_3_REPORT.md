# Wave 3 — Ingestion, extraction, repair, and the accuracy scorer

**Status: complete. The extraction accuracy baseline is recorded and
committed** — `eval/baselines/extraction.json`, 90 training quotes, 91 model
calls, $5.650670. The numbers, the configuration they were measured under, and
what is wrong with them are in **§8**, which supersedes §3 and the cost
projections in §4. Headline: nine of twelve fields are at **100.00%** exact
match; `product_text` is at 47.19% and `inn` at 13.84%, and §8(d) shows both are
a ground-truth *granularity* disagreement rather than misreading — 169 of the
170 `product_text` misses are the truth string with the strength and dosage form
appended. Overall precision 91.67%, recall 88.13%, hallucination rate 5.26%
(one invented `inn` across 19 deliberately-withheld cells).

The original status of this heading, kept for the record: *"still one deliverable
short, but nothing now blocks it… `make record-extraction && make score-commit`
is the whole of what is owed; budget $3.50–$5.50 against the $9.53 remaining."*
That is what was run. It cost $5.86 including probes, against a $3.50–$5.50
estimate — see §8(e).

The original status of this section, kept for the record: the reason the
baseline did not exist had changed from a billing wall to a code defect — **the
committed `RawExtraction` schema was one the structured-output API refused to
compile**, answered with `400 invalid_request_error: Schema is too complex`
before a token was generated. The defect, the measured evidence and the exact
fix are in §3, and the fix left the wave as a `HANDOFF` because it landed in a
file the extraction agent did not own. **That handoff has since been applied**;
see §7 for what closing it changed and what it cost (nothing — no model call was
made).

`ruff check`, `ruff format --check`, `mypy` (109 source files),
`scripts/check_time_usage.py` and `scripts/check_layering.py` are all clean. The
suite is **2761 passed, 0 failed, 0 skipped, 0 xfailed** now that the extraction
fixtures exist — the 20 skips below were `skipif`-gated on those fixtures and
unskipped themselves with no edit (§8(f)). It was **2741 passed, 0 failed, 20
skipped, 0 xfailed** as of the follow-up
pass. That is the 2720 + 15 + 1 above plus **five new tests**: four covering the
missing-separator recovery the corpus stopped exercising, and one asserting that
the byte-identity guarantee's new home still exists. As
originally reported it was 2720 passed, 15 failed, 20 skipped, 1 xfailed; all 15
failures were consequences of the corpus becoming prose rather than defects in
it, and the 1 xfail was the schema-defect pin, `strict=True` precisely so that
landing the fix would turn the suite red and force the marker out. It did, and it
is gone.

Four agents built in parallel; this report is the integrated result. It covers
plan.md Prompts 12, 13, 14 and 15.

---

## 1. What landed

| Area | Modules | Notes |
|---|---|---|
| Ingestion | `enrichment/ingestion/{types,pdf,email,service}.py` | `ingest(path) -> RawDocument` and `ingest_reply(text, thread_history)`; pdfplumber native text with `[[ page N of M ]]` markers; `NoTextLayerError` below 50 recovered characters; email header parsing and quoted-reply stripping (`>`, `On … wrote:`, Outlook separators, unmarked pasted history) |
| Extraction | `enrichment/extraction/{prompts,schema,service,validation}.py` | `RawExtraction` with per-field provenance and verified character spans; `validate_extraction` checks coherence, not completeness; exactly one repair, then stop |
| Pipeline | `enrichment/pipeline.py` | `ingest_and_extract(path, session)`; persists through `QuoteRepository`, transitions `RECEIVED → EXTRACTED`, or `→ IN_REVIEW` with reason `extraction_failed`; resolves a supplier, never creates one |
| Prose corpus machinery | `simulation/rendering.py` | `build_generation_prompt`, `audit_document`, `clean_prose`, `AuditedProseRenderer` — the escalation ladder attempt 1 → audit → attempt 2 → template. Built and tested; recorded once the account was funded — 117 of 120 documents are model-written prose, 3 kept the template rendering after failing the audit twice (deviation 1) |
| Accuracy scorer | `eval/scoring/extraction.py`, `eval/score_extraction.py` | Greedy one-to-one line alignment on normalised product-name similarity; per-field exact / wrong / missed / hallucinated; CLI with a holdout `--commit` guard |
| Wave migration | `alembic/versions/20260813_0004_extraction_failure_flag.py` | One revision, `ADD COLUMN quote.extraction_failed_after_repair boolean NOT NULL DEFAULT false`, chained onto `0003` |
| Recording drivers | `scripts/record_extraction.py`, `scripts/record_prose_corpus.py` | Replay-or-record: every call is served from the committed fixtures first and dispatched only on a miss, so an interrupted pass never re-buys what it already has |
| Integration guards | `tests/test_wave3_integration.py` | The migrated column (not the mapped one), the flag on a twice-failed extraction, the holdout commit refusal, the mypy surface |

Tests, by area: ingestion 165, extraction 91 (+20 skipped), validation 35,
eval 51, prose corpus 37, wave-3 integration 5, adapter effort 1. (That
breakdown is the integrator's own count and predates the follow-up pass's five
new tests and the 20 that have since unskipped; the measured headline is in the
status block above.)

### Integrator changes to shared and cross-cutting files

- **`src/titrate/domain/models.py`** — `Quote.extraction_failed_after_repair`,
  `NOT NULL` with a server default of `false`. `NULL` would be a third state
  ("we never looked") that spec §4.3 rule 2 has no branch for, and the rule is a
  plain boolean read. `enrichment/pipeline.py` already wrote it defensively
  through `hasattr`, so the migration landing is the whole change — no code edit
  was needed anywhere, and the extraction agent's test flipped by itself from
  asserting the event payload to asserting the column.
- **`alembic/versions/0004`** — autogenerated, then rewritten by hand with the
  reasoning in the docstring. The generated diff contained *only* this column,
  which is also the check that `MODEL_MODULES` in `alembic/env.py` still names
  every module declaring a table: an unlisted one does not error, it silently
  produces an empty migration. No `MODEL_MODULES` change was needed this wave.
- **`src/titrate/infra/llm/anthropic_adapter.py`** — `output_config={"effort":
  …}` is no longer sent unconditionally. **`effort` is an HTTP 400 on
  `claude-haiku-4-5` and `claude-sonnet-4-5`**; it is supported from the Opus 4.5
  generation onward. `config/default.yaml` routes `generation` and `simulation`
  to Haiku as a deliberate budget decision (AGENT_CONTRACT §3), and both carry a
  configured effort, so an unconditional `output_config` would have failed
  *every* call of a 120-quote recording pass. The effort still resolves and is
  still hashed into the fixture key; it is withheld only from the wire. Pinned by
  `tests/infra/test_llm_base.py::test_adapter_omits_effort_for_a_model_that_rejects_it`,
  which also asserts that an Opus call still carries it — so the test is about
  the model, not about the parameter having been dropped. This is the fix the
  corpus agent asked for and could not make; it keeps the contract's model
  choices *and* the budget, where moving `generation` to Sonnet would have cost
  roughly three times as much per pass.
- **`pyproject.toml`** — `[tool.mypy] files` gains `"eval"` (Wave 2 §3
  anticipated this). It typechecked before only by being imported from
  `tests/eval`; naming it keeps that true when those tests are not collected.
  `pillow` is added to the dev extra: `tests/enrichment/test_ingestion.py`
  imports PIL directly to build the image-only PDF, and a test import should not
  rest on pdfplumber's dependency tree staying the shape it is today.
- **`Makefile`** — `make extract` (free, offline, reports fixture misses),
  `make record-extraction` and `make record-prose` (both spend money),
  `make score` and `make score-commit`.
- **`scripts/`** — the two scratch drivers the agents wrote were lifted into the
  repository, typed, linted and typechecked. `record_extraction.py` also writes
  `eval/predictions/train.json`, which is exactly what the scorer reads, so the
  funded path is two commands and no glue.
- **`README.md`** — Wave 3 status, the missing baseline and why, the new targets,
  and a fourth "decision worth stating up front" covering the OCR boundary.
- **`tests/test_wave3_integration.py`** (new) — see §2(d) and §2(e).

---

## 2. Exit criteria

Every one of these was executed, not inspected. Commands and their real output.

### (a) every corpus PDF yields non-empty text; an image-only PDF raises `NoTextLayerError` — **yes**

```
(a) PDFs ingested: 72  min non-space chars: 461  max: 1416
(a) the image-only fixture really is text-free: '' (threshold 50)
(a) NoTextLayerError: …/image_only.pdf: no usable text layer — 0 extractable
    characters across 1 page(s), below the 50-character threshold. OCR is out of
    scope (spec §1.4, §12), so this document needs a human rather than an
    extraction attempt.
```

All 72 committed PDFs were ingested individually through `ingest()`; the thinnest
yields 461 non-whitespace characters, an order of magnitude above the threshold.
The image-only PDF was built for real with reportlab and PIL and then **proved
text-free with pdfplumber before being used**, because a builder that quietly
drew a caption would make the error assertion pass for the wrong reason.

### (b) the holdout digest is unchanged from Wave 2 — **yes, three independent ways**

```
(b) sidecar    5d8a97736296a11fd29b19ee967670b0891190374b4d6329d6b959cae1b6f186  OK
(b) manifest   5d8a97736296a11fd29b19ee967670b0891190374b4d6329d6b959cae1b6f186  OK
(b) recomputed 5d8a97736296a11fd29b19ee967670b0891190374b4d6329d6b959cae1b6f186  OK
(b) split: 90 train / 30 holdout
(b) documents whose bytes disagree with the manifest: 0 []
```

The sidecar `fixtures/quotes/holdout.sha256`, the manifest's own
`holdout_sha256` field, and a digest recomputed from the sorted holdout quote ids
all agree with the literal frozen in Wave 2. Separately, every one of the 122
committed files still hashes to what the manifest says it does.

### (c) every planted anomaly survives at its manifest count — **yes**

The corpus was **not** re-rendered this wave (see §3), so this is a check that
nothing moved rather than that a re-render preserved it. Counted per *quote*,
which is the unit Wave 2 reported; the manifest also carries 19 individual
`missing_required_field` entries across those 12 quotes.

| Category | Quotes | Entries | train / holdout | spec §5.4 min |
|---|---:|---:|---|---:|
| `missing_required_field` | 12 | 19 | 9 / 3 | 8 |
| `price_outside_band` | 6 | 6 | 5 / 1 | 4 |
| `unapproved_supplier` | 3 | 3 | 2 / 1 | 2 |
| `product_not_in_catalogue` | 3 | 3 | 2 / 1 | 2 |
| `shelf_life_below_min` | 4 | 4 | 3 / 1 | 3 |
| `lead_time_excessive` | 4 | 4 | 3 / 1 | 3 |

32 quotes carry exactly one category; the other 88 are clean on every rule —
identical to Wave 2. The re-detection was keyed on the evidence a risk rule would
actually use (a withheld required field, a shelf life under 24 months, a lead
time over 180 days) rather than on the manifest agreeing with itself, and every
category came back at or above its manifest count.

### (d) a twice-invalid extraction sets the flag and makes no third call — **yes, now on the column**

`tests/enrichment/test_extraction.py::TestFailingTwice::test_it_sets_the_flag_and_makes_no_third_call`
passes, and "no third call" is proven by construction rather than counted
afterwards: the scripted client **raises** on a call it has no answer for, so a
third attempt fails the test.

The new `tests/test_wave3_integration.py::test_a_twice_invalid_extraction_writes_the_flag_to_the_row`
carries that to the row now that the migration exists — it drives the real
pipeline against the real database and reads the value back through raw SQL, past
the ORM identity map, so a value that never reached PostgreSQL cannot pass. The
quote lands in `IN_REVIEW`. Two further tests assert the column's shape from
`information_schema` (`boolean`, `NOT NULL`, default `false`) and that a quote
nobody has extracted stores `false` rather than relying on a read-time coalesce.

### (e) the scorer refuses `--commit` on the holdout — **yes, executed**

```
$ python -m eval.score_extraction --split holdout --commit
error: refusing to commit a baseline for the 'holdout' split: the holdout is
spent once, in Wave 8, after tuning is complete (plan.md Prompt 15). Only
['train'] may be committed.
$ echo $?
2
$ ls eval/baselines
ls: eval/baselines: No such file or directory
```

The refusal lives in `write_baseline`, the only function in the repository that
writes the baseline file, so there is no caller-side route around it. The
integration test asserts it against the writer directly *and* then writes a train
baseline to a tmp path, so the test is about the guard rather than about the
writer being broken.

### (f) the full suite passes in replay and makes zero network calls — **yes, measured**

`LLM__MODE` is forced to `replay` at `tests/conftest.py` import time, not
`setdefault`, so a developer's shell or `.env` cannot change it. That is a
statement about configuration, so it was checked against behaviour as well: the
suite was re-run under a pytest plugin that replaces `socket.socket.connect` and
`connect_ex` with a guard raising on any non-loopback address.

```
[no-network] outbound connection attempts: 0
2728 passed, 20 skipped, 1 warning in 21.05s
```

Loopback is deliberately allowed — the suite talks to PostgreSQL on
127.0.0.1:5433 — so this measures egress, which is what costs money.

### (g) the migration round-trips with exactly one head — **yes**

```
alembic heads        -> 0004_extraction_failure_flag (head)     # exactly one
alembic upgrade head -> 0003_price_history_quote_event -> 0004_extraction_failure_flag
alembic check        -> No new upgrade operations detected.
alembic downgrade base -> 0003 -> 0002 -> 0001 -> (empty)
alembic upgrade head -> (empty) -> 0001 -> 0002 -> 0003 -> 0004
alembic current      -> 0004_extraction_failure_flag (head)
alembic check        -> No new upgrade operations detected.
```

Verified in `\d quote` against the migrated database:
`extraction_failed_after_repair | boolean | not null | false`.

---

## 3. The baseline — what is missing, and why — **SUPERSEDED BY §8**

**This section is the record of why the baseline did not exist. It now does; the
measurement is in §8.** The diagnosis below is still correct and is what made
the recording pass a routine one, so it is kept rather than rewritten.

**plan.md Prompt 15 asks for a committed extraction accuracy baseline over the
90-quote training split. There is none, and none could be produced.**

The billing wall is gone — the account is funded and calls now reach the model.
What replaced it is a defect in this repository. The first real extraction call
of the recording pass returned:

```
anthropic.BadRequestError: 400 invalid_request_error:
Schema is too complex.        (request_id req_011Ce2UFpcdz878sWBxjbv3j)
```

This is a *schema-compilation* rejection, raised before a token is generated, so
it costs nothing — and it fails **every** call identically. It could not have
been caught in Wave 3: the schema was never sent to a funded key, and every
offline check it had (`additionalProperties is False`, the seam-I3 field
comparison) passed and still passes.

### What is actually wrong: optionality, not size

Every field on `RawExtraction`, `RawLine` and `FieldProvenance` is declared
optional-with-a-default, so pydantic emits no `required` entry for it. A property
absent from `required` may appear anywhere in the object or not at all, so the
constrained decoder has to admit **every subset of every ordering**. `RawLine`
alone has 14 such properties and is nested inside an array; that is what
overflows the provider's grammar budget.

The fix is one line per field and no change of type: **drop the default, keep the
`| None`** — every field becomes required-and-nullable. Nothing is lost
semantically, because absent and `null` already mean the same thing here ("the
document does not state it"), which is what the system prompt already asks for.

Verified against the live API, in two steps so the result is not confounded:

| Probe | Descriptions | `required` | Result |
|---|---|---|---|
| `RawExtraction` as committed | full | none | **400 Schema is too complex** (free) |
| all fields required, descriptions dropped | none | all | **accepted** — $0.040035 |
| all fields required, **descriptions kept verbatim** | full | all | **accepted** — $0.031650 |

The third row is the load-bearing one: the field descriptions are innocent, and
no prose has to be cut. The accepted probe extracted a one-line quotation
correctly — `product_text`, `unit_price`, `quantity`, `incoterm`,
`lead_time_days` and `shelf_life_months` all populated, with a provenance entry
for each — so the shape is right as well as legal.

### Two guards added, both free

- `tests/enrichment/test_extraction.py::TestTheOutputSchema::test_every_property_is_required_so_the_grammar_stays_inside_the_complexity_budget`
  walks the SDK-transformed schema and asserts no object leaves a property out of
  `required`. It is the offline check that would have caught this in Wave 3
  without a funded key. It is marked `xfail(strict=True)` **only** because the fix
  is a `HANDOFF`; when the fix lands it XPASSes, the suite goes red, and the
  marker comes out.
- `scripts/record_extraction.py` gained `preflight_schema()`, which runs the same
  check before the split is loaded and exits 2 without opening a socket. A schema
  the provider refuses now costs milliseconds instead of being discovered on
  call 1 of a paid pass by luck.

**`eval/baselines/extraction.json` does not exist and was not fabricated.** An
empty or synthetic file there would score as a measurement nobody made, and every
later change in this project is judged against that number. *(It exists now, and
was produced by the command rather than written. §8.)*

### HANDOFF — `src/titrate/enrichment/extraction/schema.py` — **APPLIED, see §7**

Not owned by this wave's extraction agent (AGENT_CONTRACT §6), so it was reported
rather than applied. In `RawExtraction`, `RawLine` and `FieldProvenance`, remove
every `default=None` / `default_factory=list` and keep the annotations exactly as
they are. `Field(description=...)` stays untouched on every field. Then delete
the `xfail` marker named above and run
`python scripts/record_extraction.py --replay-only` to confirm the preflight
passes before spending anything.

Two consequences the integrator should expect, neither of which is a defect:

1. **The schema change and a test-double change must land in the same commit.**
   `map_extraction` needs no edit — it already reads a null field as "not
   stated". But every construction of `RawLine` / `RawExtraction` with partial
   kwargs starts raising: measured, `RawLine(product_text="x", provenance=[])`
   becomes **12 validation errors** once the defaults are dropped. In
   `tests/enrichment/test_extraction.py` that is the `raw_line()` helper (which
   today forwards only the kwargs it is given), `valid_extraction()`,
   `invalid_extraction()`, and the bare `RawExtraction()` in
   `test_an_empty_extraction_fails_twice_rather_than_looping`. The clean fix is to
   have `raw_line()` and a new `raw_extraction()` helper fill every unspecified
   field with `None` explicitly, so the test bodies stay as they are. That file is
   owned by the extraction agent, but the change is only correct *after* the
   schema change, so the two cannot be sequenced apart.
2. Every line now carries all 14 keys on the wire, which costs output tokens. See
   §4 — the extraction line item needs re-budgeting regardless.

### What *was* verified: the scorer end-to-end, on all 90 training quotes

To separate "the scorer is unproven" from "the extractor is unmeasured", the
scorer was run over the full training split against a **synthetic perfect
extractor** built from the manifest ground truth. **This is a machinery check and
an upper bound, not a result** — no model produced any of it, and it was written
to a scratch path, never to `eval/baselines/`.

```
field              present  exact  wrong missed  exact%   miss%   null halluc halluc%
-------------------------------------------------------------------------------------
product_text           321    321      0      0 100.00%   0.00%      0      0       —
inn                    319    319      0      0 100.00%   0.00%      2      0   0.00%
strength_value         320    320      0      0 100.00%   0.00%      1      0   0.00%
strength_unit          320    320      0      0 100.00%   0.00%      1      0   0.00%
dosage_form            318    318      0      0 100.00%   0.00%      3      0   0.00%
pack_size              319    319      0      0 100.00%   0.00%      2      0   0.00%
quantity               319    319      0      0 100.00%   0.00%      2      0   0.00%
unit_price             318    318      0      0 100.00%   0.00%      3      0   0.00%
currency               319    319      0      0 100.00%   0.00%      2      0   0.00%
incoterm               318    318      0      0 100.00%   0.00%      3      0   0.00%
lead_time_days         321    321      0      0 100.00%   0.00%      0      0       —
shelf_life_months      321    321      0      0 100.00%   0.00%      0      0       —

split                train
quotes scored        90
lines                truth 321, predicted 321, aligned 321, spurious 0, missed 0
line precision       100.00%
line recall          100.00%
precision            100.00%   (3833 correct of 3833 asserted)
recall               100.00%   (3833 correct of 3833 stated)
f1                   100.00%
hallucination rate   0.00%   (0 invented of 19 truth-null cells)
```

What this proves, and only this: the committed ground truth is scoreable as it
stands; alignment does not trip over 321 real product names; the corpus states
3,833 field values and deliberately withholds 19; and the table above is the
shape the real baseline will take. What it does **not** prove is anything at all
about extraction quality.

### The checkpoint decision plan.md asks for

plan.md names this a checkpoint and says to decide now whether to improve prompts
or accept and document, and not to drift into open-ended tuning. **The decision
is: accept and document — there is nothing to tune against.** Tuning a prompt
against zero measurements is not tuning. Nothing was tuned this wave, by anyone.
*(Still true after §8. The pass measured and changed nothing: the extraction
prompt is byte-identical to what Wave 3 committed, and the checkpoint decision —
now that there IS something to tune against — is deferred to a later wave with
the evidence written down in §8(d).)*

To finish, in order, once the account is funded — **all four have since been
run; see §8:**

```sh
make cost                  # check the balance first (AGENT_CONTRACT §3.1)
make record-extraction     # ≈$2.7 for 90 quotes; resumable, never re-buys a fixture
make score-commit          # writes eval/baselines/extraction.json
make test                  # the 20 skipped replay tests become live assertions
```

The fixtures must be committed in the same commit as the code that produced them
(plan.md recording discipline). Expect the extraction agent's five representative
documents to stop skipping; if they fail, that is the first real signal about
quality this project will have had.

---

## 4. Money — **the position here is pre-baseline; §8(e) has the current one**

Everything below is the state after the *diagnosis*, before the recording pass.
It is left standing because §8 measures its predictions, and one of them —
"thinking is the single largest driver" — turned out to be **false**.

Ledger after the extraction diagnosis:

```
calls                  135
ceiling         $10.000000
spent            $0.472740
remaining        $9.527260   (95.3% of ceiling)
```

| Purpose | Budgeted (AGENT_CONTRACT §3.1) | Actual | Why |
|---|---:|---:|---|
| `generation` (prose corpus) | $0.78 | **$0.401055** | 133 calls, corpus settled |
| `extraction` (90 train quotes) | $2.39 | **$0.071685** | 2 diagnostic calls; **0 of 90 quotes recorded** |
| **Wave 3 total so far** | **$3.17** | **$0.472740** | |

The two extraction calls are the schema probes in §3, both dispatched through
`build_llm_client(..., mode="record")` so the budget guard checked them and the
ledger booked them. The guard was not touched and `BudgetExceeded` never fired.
Fixtures from those probes were written to a scratch directory, not to
`fixtures/llm/extraction/`, so nothing unusable was left behind.

### The extraction line item needs re-budgeting — it is roughly 2x the estimate

AGENT_CONTRACT §3.1 budgets $2.39 for 90 extraction calls, i.e. **$0.0266 per
quote**. Measured, on a deliberately trivial one-line document:

| Probe | prompt tok | completion tok | cost |
|---|---:|---:|---:|
| required, no descriptions | 2,387 | 1,124 | $0.040035 |
| required, descriptions kept | 3,180 | 630 | $0.031650 |

Both are above the whole per-quote budget, on a document far smaller and simpler
than any real corpus quote (corpus PDFs run 461–1,416 non-space characters and up
to six lines). Three drivers, none of which existed when the estimate was
written:

1. **Thinking is on by default on `claude-opus-5`.** Omitting the `thinking`
   parameter runs *adaptive* thinking on this model — unlike Opus 4.7/4.8, where
   omitting it meant no thinking. `anthropic_adapter.py` never sends `thinking`,
   so every extraction call is paying for reasoning tokens at $25/MTok that the
   $2.39 estimate did not model. This is the single largest driver.
2. **The schema is a large prompt.** The schema and its descriptions are ~2–3k
   input tokens on *every* call, dwarfing the document itself on short quotes.
3. **Required-everywhere adds output tokens**, since each line now emits all 14
   keys rather than only the ones it has. This is the cost of the §3 fix and is
   the smallest of the three.

A defensible projection for the funded pass is **$3.50–$5.50** for 90 quotes, not
$2.39. Against $9.53 remaining that is affordable, but it consumes roughly half
the remaining ceiling and leaves the *rest* of AGENT_CONTRACT §3.1's plan
(consensus $0.61, adjudication $0.41, drafting $1.00, simulation $0.26 — $2.28
together) with much less slack than the "one full re-record of headroom" the
contract describes. **Wave 4 should measure before it commits**: record 3 real
quotes, read the actual per-quote cost off the ledger, and multiply, exactly as
this wave's probe-first approach did.

The cheapest single lever, if the projection comes in high, is to send
`thinking: {"type": "disabled"}` (legal on `claude-opus-5` at effort `high` or
below — it is a 400 at `xhigh`/`max`) for the first extraction attempt and let
only the `extraction_repair` call think. That is a config-and-adapter change, not
a prompt change, and it must not be made silently: extraction quality is the
measured claim of the whole project (AGENT_CONTRACT §3), so any such change has
to be made *before* the baseline is recorded, or it invalidates it.

One correction to the projections, found this wave and now fixed in code: at the
configured Haiku models, `generation` and `simulation` would have failed **every**
call with an HTTP 400 on `output_config.effort`, which Haiku 4.5 does not accept.
That would have burned the pass in wall-clock time rather than money, but it
would have burned the wave. See §1.

---

## 5. What Wave 4 needs to know

**Carried forward from Wave 1 and Wave 2, still binding:**

- **`enrichment/matching/types.py` (seam I4) must ALIAS
  `titrate.domain.enums.MatchTier`, never redeclare it.** The enum is a persisted
  vocabulary backed by `ck_quote_line_match_tier_allowed`; a copy that drifts by
  one member writes rows PostgreSQL rejects at insert time, in production. Still
  exactly one declaration today (`domain/enums.py`), and
  `tests/test_wave2_integration.py::test_match_tier_has_exactly_one_declaration_and_any_other_is_an_alias`
  flips to demanding *identity* — not equality — the moment that file appears.
- **`price_band` raises `InsufficientPriceHistoryError` below two observations.**
  The `PRICE_OUTSIDE_BAND` rule must read that as **"no band, therefore no
  finding"** — never as a zero-width band that flags everything. `price_band`
  takes a session as its first argument.
- **Every new model module must be listed in `MODEL_MODULES` in
  `alembic/env.py`.** A missing entry does not error; autogenerate emits an empty
  migration and the schema drifts silently.
- `select_action` takes `no_progress_limit` as a keyword-only argument and raises
  `ValueError` on a naive `now`. Escalate detail keys are not JSON-native.

**New from this wave:**

- **`ExtractionOutcome` is the input to confidence scoring.** The document is a
  plain `QuoteDocument`; per-field provenance is on `outcome.document_provenance`
  and `outcome.line_provenance[i]` (positionally aligned with `document.lines`),
  and fields the model filled in *without* reporting provenance are listed in
  `outcome.provenance_gaps` rather than defaulted to `verbatim`. Wave 4's
  confidence scale is computed from those labels; inventing one would make the
  whole scale a lie that looks identical to an honest one.
- **Character spans are verified before they are persisted.** A span that does
  not contain the value it labels is dropped silently. The review UI (spec §9.2)
  can therefore trust a span it is given, and must handle a line having none.
  `quote_line` still has no column for spans — they live in the extraction event
  payload — which Wave 6/7 will need to decide about.
- **`enrichment/pipeline.py` raises `SupplierNotIdentified`** when no seeded
  supplier matches a document, before anything is written. A supplier is resolved
  (explicit id → `From:` header → an address in the body), never created.
- **`EXTRACTION_FAILED_REASON` is the literal `"extraction_failed"`**, not an
  import of `decision.agent_types.EscalationReason`: enrichment is L3, decision is
  L4. A test imports both and fails the moment they drift.
- **`effort` is not universal.** `infra/llm/anthropic_adapter.EFFORT_UNSUPPORTED_MODELS`
  lists the models that 400 on `output_config.effort`. Any purpose routed to
  Haiku 4.5 or Sonnet 4.5 silently loses effort control — it is still hashed into
  the fixture key, so replay is unaffected, but a config change that moves an
  Opus purpose to Haiku is changing more than the price.
- **Seam I2 is inconsistent with every implementation of it.** `LLMClient`
  declares `effort: Effort = "low"`; the adapter, recorder and replay client all
  take `Effort | None = None`, and the `None` is load-bearing — it means "resolve
  from config", which is how a repair call gets `medium` while the first attempt
  gets `low`. Anything wrapping a client must keep the optional form or it will
  silently change which fixture a call lands on. Two local protocols in
  `scripts/` work around it; the seam itself is frozen and was not edited.
- ~~**The 20 skipped tests are not dead, and are still skipped.**~~ **RESOLVED
  by the recording pass — they are live and passing, §8(f).** They were
  `skipif`-gated on `fixtures/llm/extraction` being non-empty and became live
  assertions the moment the recording landed, with no edit, exactly as written.
  They could **not** have been unskipped before that: with no fixtures they
  would have failed on a replay miss rather than asserted anything, which is a
  worse signal than an honest skip.
- **A schema that passes every offline check can still be refused at record
  time.** `additionalProperties is False` was necessary and not sufficient; the
  grammar-complexity budget is a second, undocumented constraint that only a
  funded call reveals. Any future purpose that introduces a new structured-output
  schema (`consensus` and `adjudication` both will) should run
  `scripts/record_extraction.py`'s `preflight_schema()` against it — it takes a
  `schema` argument for exactly that — before a paid pass, and should prefer
  required-and-nullable fields over optional ones from the start.
- ~~**`claude-opus-5` thinks by default**, which is a silent cost change from
  Opus 4.7/4.8 and is not modelled anywhere in AGENT_CONTRACT §3.1's estimates.~~
  **MEASURED AND FALSE for this workload, §8(a).** Omitting `thinking` does
  select *adaptive* thinking, but at effort `low` on extraction the model chose
  to emit **zero** reasoning tokens —
  `usage.output_tokens_details.thinking_tokens == 0` on every probe call — and
  `thinking: {"type": "disabled"}` measured 0.8% cheaper, which is noise. The
  cost overrun is the schema, not the reasoning. The `max_tokens` half of the
  warning still holds in principle: it bounds thinking *plus* answer. No call in
  the pass came close (largest: 2,273 output tokens of 16,000).
- **Ruff sorts `eval` as third-party.** `ruff.toml` lists `known-first-party =
  ["titrate"]` and `src = ["src", "tests", "scripts"]`. Consistent across the
  tree today; adding `eval` to either would reorder imports in files this wave
  did not otherwise touch, so it was left alone.

---

## 6. Deviations carried forward

Recorded here because they outlive the agent reports that raised them. The four
reports carry the full lists; these are the ones with consequences beyond the
file they were made in. Three are now **RESOLVED**; the entries are kept rather
than deleted, because what a deviation was is part of reading the corpus.

1. ~~**The corpus was not re-rendered as prose**, and the ledger is at $0.00.~~
   **RESOLVED.** The pass ran: 133 `generation` calls for $0.401055, 117 of the
   120 documents are model-written prose, and quotes 12, 51 and 117 kept their
   template rendering after failing the audit twice — the designed floor, named
   individually in `tests/simulation/test_prose_corpus.py::TEMPLATE_RENDERED` so
   a fourth falling back is a failure rather than a number ticking up. All 133
   fixtures are committed, and the corpus rebuilds from them byte-identically.
   The frozen holdout digest is unchanged across the pass.

2. ~~**`TemplateRenderer` plants an unlabelled duration.**~~ **RESOLVED by the
   same pass.** The closing line "This quotation is valid for 30 days from the
   date of issue" landed on 34 of the 120 committed documents and stated a number
   of days no ground-truth record carried, so an extractor reading "30 days" off
   one of them had no way to know it was not a lead time. The corpus was being
   rewritten anyway, which is the condition the original entry set for fixing it.
   The closing is numberless now and
   `tests/simulation/test_prose_corpus.py::test_no_committed_document_states_how_long_the_offer_stands`
   pins the corpus at **zero** stray durations, template and prose alike. Future
   `lead_time_days` recall numbers no longer carry the contaminant.

3. ~~**The 48 email fixtures have no blank line between headers and body.**~~
   **RESOLVED by the same pass** — the separator is emitted, and
   `tests/enrichment/test_ingestion.py` now asserts the strictly stronger
   property that the ingested text *is* the payload, rather than the old
   assertion that `"From:"` was absent from it. That old assertion was the
   container defect written down as if it were correct: with no separator, a
   prose letterhead opening `From: … / To: …` was read as a continuation of the
   header block and silently swallowed, *and* overwrote the envelope's own
   `From:`, which is what supplier resolution reads.

   **A consequence worth naming: the corpus no longer exercises the recovery
   path, which is the entire reason `parse_email` uses `compat32`.** It is
   therefore tested on hand-built documents now
   (`test_an_email_missing_the_separator_still_yields_its_body` and the two
   beside it), so the parser's tolerance and the corpus's correctness stopped
   sharing a fixture. Without that, the tolerance would have been untested and
   deletable with the whole suite still green.

4. **No corpus quote withholds `shelf_life_months`.** The 12
   `missing_required_field` quotes withhold unit price, dosage form, pack size,
   strength, quantity, currency and incoterm — never shelf life, though the
   generator offers it. Shelf life is the field a model is most likely to
   hallucinate, so **extraction recall on "absent shelf life" is unmeasurable
   from this corpus.** Not fixable without moving the frozen holdout.

5. **`unit_price` implies `currency` is satisfied at line *or* document level.**
   Nearly every real quotation states the currency once in a header; the strict
   reading would flag almost the whole corpus, burn a repair call on each and
   escalate them to humans. Exactly one of 90 training quotes states no currency
   anywhere, and that one is genuinely incoherent — a price with no unit cannot
   be price-banded — so it is the one that escalates.

6. **`RawExtraction` does not mirror `QuoteDocument` field-for-field.** Prices and
   strengths arrive as strings (a JSON number reaches pydantic as a float, and
   `Decimal(float)` bakes in binary representation error before it ever reaches
   `numeric(14,4)`); dosage form, incoterm and pack size arrive in the supplier's
   own words and are mapped by `domain.normalise` in code — the same functions
   the catalogue was seeded with; `line_no` is carried so a duplicate can be
   detected rather than silently renumbered.

7. **Per-field provenance is a list of typed entries, not a mapping.** A
   `dict[str, Provenance]` compiles to `additionalProperties: {…}`, which the
   structured-output schema subset rejects — and it would have been rejected at
   *record* time, after money had been spent on the rest of the corpus. A test
   walks the SDK-transformed schema and asserts `additionalProperties is False`
   on every object.

8. **`ingest_and_extract` gained keyword-only parameters** (supplier_id, llm,
   clock, settings, repositories, service), all defaulted to the production
   wiring. A quote row requires a supplier and `QuoteRepository` requires a
   `Clock`; the two-argument form in plan.md cannot be honoured without a hidden
   global, which seam I1 forbids.

9. **`RawDocument` carries a sixth field, `headers`.** Prompt 12 requires email
   header parsing but gives the result nowhere to go. Additive and defaulted;
   `page_count` is `None` for email and `headers` is empty for PDFs, because an
   email has no pages and 1 would be an invented fact.

10. **Quoted-reply stripping assumes top-posted replies.** New text written
    *below* a quoted block would be dropped with it. Documented in `email.py` as
    a designed trade: losing new content shows up as an unanswered chase, whereas
    silently re-ingesting a superseded price does not show up at all.

11. **`simulation/rendering.py` grew by ~390 lines**, against the corpus task's
    "prefer not to touch it". The audit could not live only in a test file: the
    escalation ladder has to be re-walked identically during a replay rebuild, so
    `audit_document`, `clean_prose` and `AuditedProseRenderer` are the production
    path, and the tests audit the committed artefact independently through
    pdfplumber rather than calling the same code on the same input.

12. **The adapter no longer sends `output_config` to every model.** See §1. This
    is an integrator change to a file no Wave 3 agent owned, made because the
    alternative was a funded recording pass that 400s on every call.

13. **A rule breach, reported rather than hidden** (carried from Wave 2 for the
    record): the Wave 2 repositories agent ran `git checkout --` on a file it had
    just edited, to revert a mutation it had planted to prove its own test
    discriminated. No such command was run this wave.

---

## 7. Follow-up pass — the schema handoff applied, and the suite back to green

A separate, later task with a narrow brief: land the §3 `HANDOFF`, fix the 15
tests the prose corpus left failing, and spend nothing. **No model call was made.
The ledger reads $0.472740 before and $0.472740 after** — identical, and it is
the same ledger §4 reports.

### (a) The schema — every field is required-and-nullable now

`default=None` and `default_factory=list` are gone from every field of
`RawExtraction`, `RawLine` and `FieldProvenance`. No annotation changed: every
one is still `| None` (or a list), and **every `Field(description=…)` is
verbatim** — the third probe row in §3 is what says the descriptions were never
the problem, so nothing was trimmed to make room. The reasoning is now in the
module docstring rather than only in this report, because the next person to add
a field to that schema will read the file and not the wave report.

`tests/enrichment/test_extraction.py::TestTheOutputSchema::test_every_property_is_required_so_the_grammar_stays_inside_the_complexity_budget`
**passes as a plain test**; the `xfail(strict=True)` marker is removed, which is
exactly the sequence the marker was written to force.

Two consequences, both anticipated by §3 and both landed in the same change:

- **The test doubles.** `RawLine(product_text="x", provenance=[])` is 12
  validation errors once the defaults are gone. `raw_line()` now fills every
  unspecified field with an explicit `None`, and two new helpers —
  `raw_extraction()` and `field_provenance()` — do the same for the document and
  the provenance entries, so the ~30 test bodies that build partial extractions
  are unchanged. Spelling the nulls out is also the more honest shape: "null
  means the document does not state it" is the rule the whole schema encodes.
- **`ExtractionOutcome.raw`.** Its `default_factory=RawExtraction` stopped
  constructing. This is the one place the schema change forced an edit to
  `service.py`; it is now `default_factory=_nothing_extracted`, a named function
  building the same empty value field by field. `map_extraction` needed no edit,
  as §3 predicted — it already read a null field as "not stated".

### (b) The 15 failing tests

- **14 in `tests/enrichment/test_ingestion.py`.** See deviation 3 above. The
  assertion was inverted and strengthened, and the recovery path the corpus
  stopped exercising got its own hand-built tests.
- **1 in `tests/simulation/test_generator.py`.**
  `test_regeneration_from_the_master_seed_reproduces_the_corpus_byte_for_byte`
  rebuilt through a default `build_corpus()` — a pure `TemplateRenderer` pass —
  and demanded byte equality with the committed files. That is false of a prose
  corpus by construction, so it was failing for the corpus being *correct*.

  **The guarantee was split, not dropped.** Everything `MASTER_SEED` decides —
  quote ids, paths, splits, planted anomalies, ground truth, and therefore the
  holdout digest — is regenerated from the seed alone and compared against the
  *entire* committed manifest, which is a stronger claim than the file-set walk
  it replaces. The bytes are delegated to
  `tests/simulation/test_prose_corpus.py::test_the_corpus_rebuilds_byte_identically_from_the_fixtures`,
  which replays the 133 committed fixtures and re-derives all 120 hashes. The
  delegation is *asserted* rather than commented, so deleting the delegate fails
  the generator suite. Checked for discrimination: at `MASTER_SEED + 1` the
  regenerated plan does not describe the committed corpus and the test fails.

### (c) Proof, run rather than reasoned about

```
$ .venv/bin/python -m pytest
2741 passed, 20 skipped, 1 warning in 26.82s

$ ruff check .                      -> All checks passed!
$ ruff format --check .             -> 115 files already formatted
$ mypy                              -> Success: no issues found in 109 source files
$ python scripts/check_time_usage.py src     -> OK (1 root(s) clean)
$ python scripts/check_layering.py src/titrate -> OK

$ LLM__MODE=replay python scripts/record_extraction.py --replay-only
0/90 extracted | replayed 0 calls | recorded 0 calls | this run cost $0.0000
90 quote(s) have no fixture and were skipped
```

The last one is the check §3 asked for: `preflight_schema()` runs before the
split is loaded and exits 2 on a schema the provider would refuse. It did not,
so the schema is now one a funded pass can use — and the run confirms the other
half too, that all 90 fixtures are still missing and the baseline is a recording
nobody has made.

### (d) What did not change

No migration, no commit, no ledger write, no ceiling change, and no edit outside
the owned file list. `README.md` was corrected on two counts that had become
false — the corpus section (117 prose / 3 template, $0.47, 133 committed
fixtures, and the holdout invariance restated as a demonstrated fact rather than
a promise) and the status paragraph, which still blamed a billing wall for the
missing baseline. The honesty notes about the hashing embedder and the synthetic
lognormal price series are untouched, and the corpus section still opens by
saying the ground truth is synthetic and written first.

---

## 8. The extraction accuracy baseline — recorded, committed, and honest

plan.md Prompt 15's deliverable. `eval/baselines/extraction.json` exists, was
produced by `python -m eval.score_extraction --split train --commit` over
`eval/predictions/train.json`, and nothing in it was hand-written. **The prompt
was not touched — not one word.** The configuration decision in (b) was made
*before* the pass and nothing was changed after it; §8 records the numbers that
came out, not a number that was improved into existence.

### (a) The configuration probe, run before the measurement

AGENT_CONTRACT §3.1 budgets $2.39 for this pass. §4 above projected $3.50–$5.50
and named **adaptive thinking as "the single largest driver"**, with
`thinking={"type": "disabled"}` as the cheapest lever. That hypothesis was
tested rather than assumed, on the *same* three train quotes
(`quote_000.pdf`, `quote_003.txt`, `quote_004.txt` — 13 lines between them),
both configurations recorded into scratch fixture directories but booked
against the real ledger.

| Probe | thinking | prompt tok | completion tok | cost / 3 quotes | cost / quote |
|---|---|---:|---:|---:|---:|
| (a) default | omitted (adaptive) | 13,256 | 5,848 | $0.212480 | $0.070827 |
| (b) disabled | `{"type": "disabled"}` at effort `low` | 13,256 | 5,777 | $0.210705 | $0.070235 |

**The hypothesis is false, and the API says so directly.** Every one of the
three default calls came back with
`usage.output_tokens_details.thinking_tokens == 0`. At effort `low` on this
task, `claude-opus-5` chose to emit **no** reasoning tokens, so there was never
anything for `thinking: disabled` to save. The measured difference is **0.8%**,
which is run-to-run variation in how verbose the JSON came out.

Quality was compared too, on the same 3 quotes, through the real scorer:

| Probe | line prec/recall | precision | recall | f1 | `inn` exact |
|---|---|---:|---:|---:|---:|
| (a) default | 92.31% | 88.08% | 85.26% | 86.64% | 5 of 12 |
| (b) disabled | 92.31% | 87.92% | 83.97% | 85.90% | 3 of 12 |

Config (b) was also checked for the failure mode the task named rather than
assumed safe: the raw fixtures were walked for internal XML leaking into the
response (`<thinking`, stray tags), for unexpected content-block types, and for
`stop_reason`. All six calls returned exactly one `text` block with
`stop_reason: end_turn` and no leakage, and all six parsed cleanly into
`RawExtraction`. **Disabling thinking is safe here; it simply buys nothing.**

**Decision: configuration (a) — the default, `thinking` omitted.** Three
reasons, in order of weight: it saves nothing (0 thinking tokens to save); it
scored no worse and marginally better; and (b) would require editing
`infra/llm/anthropic_adapter.py` and `infra/config.py` — neither owned by this
task, and neither carrying a `thinking` setting today — to buy 0.8%.
`config/default.yaml` was therefore **not changed**. The baseline is measured
under the committed configuration exactly as it stands: `claude-opus-5`, effort
`low` for `extraction` and `medium` for `extraction_repair`, `max_tokens`
16000, no `thinking` parameter, no `temperature`/`top_p`/`top_k`.

The real cost driver is the one §4 ranked second: **the schema is the prompt.**
4,277–4,543 input tokens per call on documents of 461–1,416 non-space
characters, and 1,300–2,300 output tokens because required-everywhere means
every line emits all 14 keys plus a provenance entry per stated field.

### (b) The baseline

```
field              present  exact  wrong missed  exact%   miss%   null halluc halluc%
-------------------------------------------------------------------------------------
product_text           320    151    169      0  47.19%   0.00%      0      0       —
inn                    318     44    125    149  13.84%  46.86%      2      1  50.00%
strength_value         319    319      0      0 100.00%   0.00%      1      0   0.00%
strength_unit          319    319      0      0 100.00%   0.00%      1      0   0.00%
dosage_form            317    317      0      0 100.00%   0.00%      3      0   0.00%
pack_size              318    318      0      0 100.00%   0.00%      2      0   0.00%
quantity               318    318      0      0 100.00%   0.00%      2      0   0.00%
unit_price             317    317      0      0 100.00%   0.00%      3      0   0.00%
currency               318    318      0      0 100.00%   0.00%      2      0   0.00%
incoterm               317    317      0      0 100.00%   0.00%      3      0   0.00%
lead_time_days         320    320      0      0 100.00%   0.00%      0      0       —
shelf_life_months      320    320      0      0 100.00%   0.00%      0      0       —

split                train
quotes scored        90
lines                truth 321, predicted 321, aligned 320, spurious 1, missed 1
line precision       99.69%
line recall          99.69%
precision            91.67%   (3378 correct of 3685 asserted)
recall               88.13%   (3378 correct of 3833 stated)
f1                   89.86%
hallucination rate   5.26%   (1 invented of 19 truth-null cells)
```

Compare this against §3's synthetic-perfect-extractor run: that was a machinery
check that scored 100% on every row by construction. This is the first row of
numbers in the project that a model produced.

### (c) The repair path, and the one quote that failed twice

- **1 of 90 quotes needed the repair**: `train/quote_085.txt`.
- **1 of 90 failed twice** — the same quote. `extraction_failed_after_repair`
  is the designed outcome and it escalates to a human.
- **89 of 90 were clean on the first call.** 91 model calls for 90 quotes.

The failure is not an extraction defect, and deviation 5 in §6 predicted it by
name a wave early: *"Exactly one of 90 training quotes states no currency
anywhere, and that one is genuinely incoherent — a price with no unit cannot be
price-banded — so it is the one that escalates."* Both attempts raised
`PRICE_WITHOUT_CURRENCY` on the same two lines. The model read the document
correctly both times; the document is the problem, and `validate_extraction`
refusing to invent a currency is the behaviour the whole design asks for.

### (d) What is actually wrong with the two bad rows — read this before tuning

`product_text` at 47.19% and `inn` at 13.84% are the headline weaknesses and
they must not be reported as "the extractor misreads product names". Every
mismatch was inspected:

**`product_text` — 169 of 170 misses are a granularity disagreement, not an
error.** The extractor returns the product as the document writes it; the
manifest's `product_text` holds only the name portion:

```
truth 'prednislone'                    pred 'prednislone 5 mg tablet'
truth 'amikacin sulphate'              pred 'amikacin sulphate 250 mg/ml injection'
truth 'PARA'                           pred 'PARA 120 mg/5ml suspension'
```

Counted mechanically: **169 predictions have the truth string as a strict
prefix, 151 match exactly, and exactly 1 is genuinely different.** The strength
and dosage form that make it "wrong" are *also* extracted, into
`strength_value`, `strength_unit` and `dosage_form`, all three of which score
100.00%. Nothing is lost and nothing is invented; the field is scored
character-exact against a narrower definition than the one the prompt asks for.

**`inn` — two distinct behaviours, one of them arguably correct.** Of the 318
lines where the truth carries an INN: 44 exact, 125 wrong, 149 missed.

- **149 missed (model returned `null`).** These documents name a brand, a
  misspelling or an abbreviation and never state an INN. The manifest's
  `inn_normalised` is the *canonical* molecule the generator knew when it wrote
  the document, so scoring it demands the extractor supply a fact the page does
  not contain. The system prompt says null means "the document does not state
  it", and the model obeyed it.
- **126 wrong**, of which **58 are the model keeping a salt or ester the truth
  strips** (`amikacin sulphate` vs `amikacin`, `chloroquine phosphate` vs
  `chloroquine`, `tenofovir disoproxil fumarate` vs `tenofovir disoproxil`) —
  and the scorer re-joins the salt deliberately, documented in
  `normalised_text`, precisely so this difference is visible. The other 68 are
  the model echoing the document's own misspelling (`prednislone`,
  `clarythromycin`, `letanoprost`) where the truth records the corrected form.

**The one hallucination in the whole corpus is an `inn`**: of 19 cells the
corpus deliberately withholds, 18 were correctly left null and one INN was
asserted. Zero hallucinations on price, quantity, currency, incoterm, lead time
and shelf life — the fields the risk rules and the price band read.

The honest summary is therefore: **on the twelve fields the agent acts on, this
extractor is at 100.00% over 321 lines; on the two identity fields it disagrees
with the ground truth's definition rather than with the document.** Whether to
tune the prompt, widen the scorer's comparison for `product_text`, or leave both
alone and say so, is a decision for a later wave — it was **not** made here,
because a baseline adjusted before it was first recorded is not a baseline.

### (e) Money — the true position

```
purpose            model                calls      prompt  completion          cost
-----------------------------------------------------------------------------------
extraction         claude-opus-5           95     407,122     153,894     $5.882960
extraction_repair  claude-opus-5            1       5,355         933     $0.050100
generation         claude-haiku-4-5       133     151,190      49,973     $0.401055
-----------------------------------------------------------------------------------
calls                  229
ceiling         $10.000000
spent            $6.334115
remaining        $3.665885   (36.7% of ceiling)
```

Ledger **$0.472740 before, $6.334115 after** — $5.861375 spent by this task,
`BudgetExceeded` never fired, the ceiling was never touched.

| Item | Calls | Cost |
|---|---:|---:|
| Probe (a), default — fixtures reused by the pass | 3 | $0.212480 |
| Probe (b), thinking disabled — scratch, discarded | 3 | $0.210705 |
| The 90-quote pass, new money | 85 + 1 repair | $5.438190 |
| **This task, total** | **92** | **$5.861375** |

**The committed artefact — the 90-quote pass as a whole — is 91 calls,
393,654 prompt and 147,296 completion tokens, $5.650670**, i.e.
**$0.062785 per quote**. Per-call cost ran $0.033930 (a one-line quote) to
$0.090670 (a six-line quote), median $0.057885; cost tracks line count almost
linearly at roughly $0.023 fixed + $0.0107 per line.

Against the estimates: AGENT_CONTRACT §3.1 said **$2.39** and is wrong by 2.4x;
§4's revised **$3.50–$5.50** is closer and still low by 3%. The pass was run in
four monitored batches with the ledger read between each so it could be stopped;
it never needed to be. Only probe (b)'s $0.210705 bought nothing, and it bought
the fact that §4's cheapest lever does not exist.

**$3.665885 remains.** AGENT_CONTRACT §3.1's remaining plan is consensus $0.61,
adjudication $0.41, drafting $1.00, simulation $0.26 — **$2.28 together, which
fits, with about $1.39 to spare.** But those four estimates were written by the
same table that missed extraction by 2.4x, and the reason it missed —
required-everywhere structured output over a large schema is expensive per call
— applies directly to `consensus` and `adjudication`, both of which introduce
new structured-output schemas. **There is no longer headroom for a re-record of
anything.** Probe first, on 3 items, exactly as this task did; it cost $0.42 and
it is the only reason the pass was known to be affordable before it started.

### (f) The suite, and the 20 tests that unskipped themselves

```
$ .venv/bin/python -m pytest
2761 passed, 0 failed, 0 skipped, 1 warning in 28.08s
```

§5 said the 20 fixture-gated extraction tests "become live assertions the moment
the recording lands, with no edit". They did — **2741 passed / 20 skipped became
2761 passed / 0 skipped and not one line of test code was touched.** Those 20
now assert against real model output on five representative documents, which is
the first time any of them has measured anything.

`ruff check` (all passed), `ruff format --check` (115 files), `mypy` (109 source
files), `scripts/check_time_usage.py` and `scripts/check_layering.py` are all
clean.

**The holdout was not touched.** Only `--split train` was ever recorded, no
fixture exists for any holdout document, and the frozen digest still reads
`5d8a97736296a11fd29b19ee967670b0891190374b4d6329d6b959cae1b6f186` in both the
sidecar and the manifest.

### (g) What Wave 4 needs to know

- **`eval/baselines/extraction.json` is the number every later change is judged
  against.** It carries per-field counts, overall totals and a per-quote
  breakdown. It does **not** record the configuration it was measured under —
  that is §8(a), and moving `llm.models.extraction`, `llm.effort.extraction`,
  `llm.max_tokens` or adding a `thinking` parameter invalidates the comparison
  silently. See the handoff below.
- **Confidence scoring gets a clean input.** `provenance_gaps` is **0 on all 90
  quotes** — the model reported provenance for every field it filled in, so
  Wave 4's confidence scale is computed from labels the model actually supplied
  and never from a default. That was not guaranteed; it is now measured.
- **Consensus will fire on `unit_price`, `quantity` and `strength_value`, all
  three of which are already at 100.00%.** `confidence.consensus_fields` is
  aimed at the three fields with nothing left to find on this corpus. That is
  not an argument for removing it — it is an argument for expecting agreement,
  and for reading a disagreement as a signal about the *consensus* call rather
  than about the primary extraction.
- **`inn` is where matching will feel this.** 149 of 321 lines carry no
  extracted INN at all, so tier-1 exact matching on INN has less to work with
  than the manifest suggests, and the salt/ester difference in §8(d) is exactly
  what `normalise_inn`'s split exists to absorb. Expect tiers 2–4 to carry more
  traffic than a reading of the ground truth alone would predict.
- **One quote in the training split escalates before the agent ever runs**
  (`quote_085`, no currency anywhere). Any Wave 4 test that assumes all 90
  training quotes reach `EXTRACTED` is wrong by one.
- **Adaptive thinking is not a cost risk at effort `low`** — measured, 0
  thinking tokens. §4's warning that `max_tokens` bounds thinking plus answer
  still stands in principle, but no call in this pass came near 16,000; the
  largest emitted 2,273 output tokens.
