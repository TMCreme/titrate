# titrate

An autonomous agent for pharmaceutical supplier quote intake and follow-up.

## 1. What this is, and why

Supplier quotations arrive as PDFs and emails written in a hurry: unstructured and
frequently incomplete. Resolving one means matching every line to a catalogue
product, checking shelf life and price, and emailing back for what is missing,
repeatedly, over days. `titrate` runs that loop unattended: ingest, extract into a
validated schema, match through a four-tier cascade, apply eight risk rules, then
chase, accept or escalate.

One sentence, applied everywhere: **the model parses and the model composes; the
model never decides anything that has to be auditable.** Extraction and chase
prose are the model's; completeness, risk, confidence and the stopping conditions
are ordinary Python — `select_action` is a pure function of a frozen state, tested
over a 256-case matrix, and it alone chooses what happens next. Confidence comes
from provenance, never self-report: a model asked how sure it is will say 0.95
about a hallucinated pack size.

## 2. Results

The 120-quote corpus was split 90 train / 30 holdout before any extraction ran;
the holdout was extracted **once**, after tuning ended. It did not fit the money:
**26 of 30 quotes, 116 of 120 lines, $1.959510**, ending at $9.984555 of the
$10.00 ceiling.

Per-field exact match, holdout (116 lines) against train (321):

| field | holdout | train |
|---|---:|---:|
| strength_value, strength_unit, dosage_form, pack_size, quantity, unit_price, currency, incoterm, shelf_life_months | 100.00% | 100.00% |
| lead_time_days | 99.14% | 100.00% |
| product_text | 51.72% | 47.19% |
| inn | 19.13% (40.87% null) | 13.84% (46.86% null) |

Holdout precision **92.29%**, recall **89.15%**, f1 **90.70%**, hallucination
**0.00%** (0 invented of 9 withheld cells), line precision and recall **100.00%**;
train 91.67 / 88.13 / 89.86, 1 hallucination of 19. The holdout beat train on
every headline and I doubt that is real: the split was random over quotes, not
stratified over naming style, and naming style drives `inn` — the holdout carries
14.2% brand-named lines to train's 24.0%.

**The rest is train-only**: tier-4 adjudication did not fit the budget, so 40
holdout lines never reached a model. Over 90 train quotes:

- escalation rate **81.11%** (73 of 90; 17 ACCEPTED, 0 ABANDONED)
- matching accuracy **94.06%** (301 of 320 aligned lines)
- **1.744** rounds to resolution, **0.678** chases per quote
- **$0.062785** a quote for extraction, **$0.072652** with drafting
- p95 latency **66 ms** per quote — that is replay; the 94 recorded tier-4 calls
  ran p95 4874 ms against the provider
- confidently-wrong rate **0.0000** over **zero reviewer corrections** — an
  unattended run has no human in it, so the number is not yet evidence of anything
- 46 risk findings: 11 quotes blocked, 13 advisory, 66 clean

## 3. The cascade

| tier | train lines | share | accuracy | model call |
|---|---:|---:|---:|---|
| exact | 214 | 66.67% | 100.00% | no |
| fuzzy | 8 | 2.49% | 100.00% | no |
| embedding | 1 | 0.31% | 100.00% | no |
| llm adjudication | 79 | 24.61% | 98.73% | yes |
| none | 19 | 5.92% | 5.26% | yes (declined) |

**222 of 321 lines — 69.16% — resolve with no model call at all** (holdout, tiers
1–3 only: 64.66%). The 94 calls that were made cost $0.603910; adjudicating every
line would have cost about $2.06.

The unflattering half: matching is **9.2%** of this corpus's model bill ($0.603910
of $6.538692); extraction is **86.4%** and the cascade does not touch it. At 10,000
quotes a month the cascade saves about $160 while extraction costs about $630.
"Most lines never reach a model" is a latency and availability claim before it is a
cost one.

## 4. What I got wrong

**The embedding threshold is calibrated for an embedder this system does not
use.** `embedding_threshold` is 0.82, sensible for a semantic embedder; the
default adapter is a character-n-gram TF-IDF vectoriser (free, offline; Anthropic
has no embeddings API). Its top-1 cosine on the lines reaching tier 3 runs p50
0.475, p90 0.726, so tier 3 resolved **1 line in 321** and tier 4 paid for 94.
Left **unfixed**: a baseline tuned before it was first recorded is not a baseline,
and every fix needs the adjudication fixtures re-recorded.

**The cost model used the wrong denominator.** Extraction was budgeted at $2.39
and cost $5.88 — wrong by 2.4×. The suspected cause, `claude-opus-5`'s adaptive
thinking, was probed and **disproved**: `thinking_tokens == 0` on every call, and
disabling it saved 0.8%. The driver is output tokens, which scale with *lines*:
cost per line is nearly constant ($0.017447 train, $0.016222 holdout), cost per
quote is not. Hence the short holdout: the reserve was 30 × cost-per-quote, and
the holdout runs 4.00 lines a quote to train's 3.57.

**Record mode dispatched calls it already had on disk.** The recorder refuses to
overwrite a fixture but nothing checked before dispatch, so three extraction calls
billed $0.212480 for answers it discarded. A full re-record would have re-bought
all 90 extractions for **$5.67**, taking the holdout with it. Record now replays
first.

**Selective consensus changed nothing.** An independent second reading of
`unit_price`, `quantity` and `strength_value` at $0.020856 a quote: **0 of 229
field comparisons disagreed**. It doubles the cost of three fields and moves no
score; kept, and not bought for the other 70 quotes.

**`inn` at 13.84% is mostly a ground-truth defect.** Of 318 train lines, 149
misses are `null` returned on a document naming only a brand or an abbreviation,
while the manifest holds the molecule the generator knew — penalising the
extractor for obeying its own rule that null means "not stated". 58 more are salts
the truth strips.

**`ABANDONED` is unreachable from an autonomous run.** Every stopping condition
escalates to a human; the only path to it is an operator call. That 0.0000 is
structural.

**Where the deterministic matcher beat the model:** tier 1 is 213 of 213 correct
against adjudication's 98.73%, and the holdout's one tier-3 line resolved *wrong*.
**111 of 117 misspelled product lines across both splits resolve at tier 1
exact** — not because fuzzy matching caught them, but because the extractor
normalised the name first: the cheapest tier's coverage rests on a model's
normalising behaviour, which nobody designed or monitors.

## 5. Why alert on confident wrongness

A crash is loud and someone fixes it. The failure that costs money in a
marketplace is a value scored above `auto_accept_min`, therefore shown to nobody,
and wrong; from the inside it looks like throughput. `CONFIDENTLY_WRONG` fires per
occurrence, inside the transaction that writes a reviewer's correction, and only
above the threshold: alerting on a value the agent had already flagged teaches
people to mute it.

It filters on the confidence recorded **at extraction time**, never the score the
line holds now: the handler rescores what it wrote, so joining to the current
score reports a healthy zero forever. The drift alert is the same worry in
aggregate — a *falling* escalation rate is `CRITICAL`, a rising one `WARNING`.

## 6. Where autonomy stops

The agent may read the world without asking. Anything that speaks to a supplier in
the buyer's name requires a person: a wrong internal state costs a re-run, a wrong
outbound email costs a supplier relationship. A `CHASE` drafts, writes an
`approval_task` and stops.

Three independent holds. The drafter is never shown a price, so it cannot restate
a number it was not given. A guard scans the returned text against a closed set of
the quote's own numerals; a second
failure escalates `DRAFT_GUARD_FAILED` and writes **no** approval task. And
`dispatch.py` is the only module permitted to send, asserted against the AST. 0 of
61 real drafts tripped it.

## 7. Scoped out deliberately

OCR for scanned PDFs; a PDF with no text layer raises `NoTextLayerError` rather
than returning an empty document, indistinguishable from a supplier who quoted
nothing. Spreadsheet ingestion. Real mailbox integration — the personas are seeded
and structurally cannot see the agent's state. Learned confidence calibration,
which needs corrections nobody has made yet.
Multi-supplier comparison. And negotiation, a design exclusion rather than a
scoping one: price-affecting actions stay behind human approval.

## 8. Running it

```sh
docker compose up -d db                # postgres on 5433
export DATABASE__URL='postgresql+psycopg://titrate:titrate@127.0.0.1:5433/titrate'
.venv/bin/alembic upgrade head

make demo                              # three threads, ~2s, $0.00
make eval-check                        # golden sets + §10.2; the CI gate
make golden-append                     # corrections waiting to become cases
make end-to-end                        # all 90 train quotes
make test && make cost                 # suite; burn-down
```

All of it replays committed fixtures: `llm.mode` defaults to `replay` in config,
in CI and unconditionally in the test suite, and `make cost` reports $0.015445 of
the ceiling left — so it had better. `make serve` brings up the review, approvals,
metrics and alerts pages; a correction made there becomes a permanent regression
case (`eval.append_golden --write`) once its review task resolves.
Also [`ARCHITECTURE.md`](docs/ARCHITECTURE.md) (components, the eight seams),
[`EVAL.md`](docs/EVAL.md), [`HOLDOUT.md`](docs/HOLDOUT.md),
[`DEMO.md`](docs/DEMO.md), [`spec.md`](docs/spec.md), the wave reports.
