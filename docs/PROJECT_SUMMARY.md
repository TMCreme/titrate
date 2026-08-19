# titrate — project summary

Nine waves, 0 through 8. This is the close-out: what was built, what it measures,
what it cost, and what is not finished. The README is the argument; this is the
ledger.

---

## 1. What was built

An autonomous agent that takes a pharmaceutical supplier quotation from a file on
disk to a settled outcome without a human in the loop, and stops for one at
exactly two places: an escalation, and any message that would go out in the
buyer's name.

| Layer | What it does |
|---|---|
| `infra/` | Clock (one file may read the wall clock; CI enforces it), config, DB, the LLM seam with record / replay / budget / tracing decorators, three embedding adapters |
| `domain/` | Models, Pydantic schemas, normalisation, repositories, the 346-product catalogue seed and 12,456 price observations |
| `enrichment/` | Ingestion (PDF and text), extraction with one repair attempt, the four-tier matching cascade, selective consensus |
| `decision/` | `select_action` — a pure function of a frozen state, exhaustive over a 256-case matrix — eight deterministic risk rules, merge, provenance confidence |
| `orchestration/` | The executor and every branch, the scheduler, chase drafting with a price-invention guard, the approval-gated transport |
| `simulation/` | Seven supplier personas whose structure is seeded RNG, and whose `reply()` signature cannot see the agent's state |
| `presentation/` | Review, approvals, metrics and alerts pages; correction write-back that re-enters the loop |
| `telemetry/` | A complete append-only trace, ten metrics, two alerts |
| `eval/` | Four golden sets, the harness, the delta gate, the correction-to-golden drain |

**4,240 tests, 1 skipped, 0 failed.** `ruff`, `ruff format` (208 files), `mypy`
(198 source files), a layering rule and a clock rule, all clean and all in CI.

Two things are worth naming as design rather than implementation. **The model
parses and composes; it never decides anything auditable** — every stopping
condition, every risk rule and every confidence score is ordinary Python.
**Confidence comes from provenance, never self-report** — a model asked how sure
it is will say 0.95 about a hallucinated pack size.

---

## 2. The final numbers

### Extraction — holdout, measured once, after tuning ended

26 of 30 quotes, 116 of 120 lines (the budget ran out; §4).

| | precision | recall | f1 | hallucination | line P / R |
|---|---:|---:|---:|---:|---:|
| **holdout** (116 lines) | **92.29%** | **89.15%** | **90.70%** | 0.00% (0 of 9) | 100.00% / 100.00% |
| train (321 lines) | 91.67% | 88.13% | 89.86% | 5.26% (1 of 19) | 99.69% / 99.69% |

Nine of twelve fields are exactly 100% on both splits. `lead_time_days` is 99.14%
on the holdout (one wrong scalar in 1,336 asserted cells). `product_text` and
`inn` are the two that are not, on both splits, and the holdout's advantage is
composition rather than quality: the split was random over quotes, not stratified
over product-naming style, and the holdout carries 14.2% brand-named lines to
train's 24.0%. **It generalises; it does not generalise better.**

### The cascade — train

| tier | lines | share | accuracy | model call |
|---|---:|---:|---:|---|
| exact | 214 | 66.67% | 100.00% | no |
| fuzzy | 8 | 2.49% | 100.00% | no |
| embedding | 1 | 0.31% | 100.00% | no |
| llm adjudication | 79 | 24.61% | 98.73% | yes |
| none | 19 | 5.92% | 5.26% | yes (declined) |

**69.16% of lines resolve with no model call** (holdout, tiers 1–3 only: 64.66%).
Overall accuracy 94.06%. Matching is 9.2% of the corpus's model bill, so this is a
latency and availability claim before it is a cost one.

### The loop — 90 train quotations, end to end

| metric | value |
|---|---|
| outcomes | 17 ACCEPTED, 73 IN_REVIEW, 0 ABANDONED, 0 still active |
| escalation rate | 81.11% |
| mean rounds / chases | 1.744 / 0.678 |
| cost per quote | $0.062785 extraction; $0.072652 with drafting |
| p95 latency | 66 ms (replay); 4,874 ms for the 94 recorded tier-4 calls |
| confidently-wrong rate | 0.0000 — over **zero** reviewer corrections |
| price-invention guard | 0 of 61 drafts rejected |
| risk | 46 findings; 11 quotes blocked, 13 advisory, 66 clean |
| trace | 845 events over the run |

---

## 3. Definition of done — spec §14

| # | Item | Verdict |
|---|---|---|
| a | `docker compose up` from a clean checkout, no manual steps | **MET** — verified from an empty volume; migrate+seed run as a gated one-shot |
| b | A quote reaches a terminal state without intervention | **MET** — 90/90, 0 runs left active |
| c | Seven personas, reproducible from a seed | **MET** — 7 of 7 verified against frozen conversations |
| d | A reviewer correction resolves a stuck quote **and appears in the eval set** | **PARTIAL** — both halves executed live; no case is committed, because no human has corrected anything here |
| e | `run_eval.py` reports every §10.2 metric with a delta | **MET** — all ten, two honestly `—` |
| f | CI fails on an injected extraction regression | **MET** — exit 1, names the three metrics |
| g | Both alerts fire under induced conditions | **MET** — in tests, and `CONFIDENTLY_WRONG` fired live in the demo |
| h | No `datetime.now()` outside `clock.py`, enforced in CI | **MET** |
| i | README documents a threshold that was wrong, with the data that moved it | **PARTIAL** — the threshold and the data are there; it was never moved, and the README says so |
| j | Three-minute recording of the full arc | **NOT MET** — a human artefact; `scripts/demo.py` narrates the arc in 2s |
| k | Deployed at a public URL with the seeded dataset | **NOT MET** — `docker-compose.prod.yml` is ready; no platform was chosen |

Eight MET, two PARTIAL, one NOT MET that was never in scope for a build agent and
one that was a deliberate non-decision.

---

## 4. What it cost

```
ceiling         $10.000000
spent            $9.984555      476 calls
remaining        $0.015445
```

| purpose | calls | cost | share |
|---|---:|---:|---:|
| `extraction` | 124 | $7.977205 | 79.9% |
| `adjudication` | 116 | $0.745005 | 7.5% |
| `consensus` | 20 | $0.417120 | 4.2% |
| `generation` | 133 | $0.401055 | 4.0% |
| `drafting` | 64 | $0.300099 | 3.0% |
| `extraction_repair` | 2 | $0.127845 | 1.3% |
| `simulation` | 17 | $0.016226 | 0.2% |

**The holdout cost $1.959510 against a $1.89 reserve and still fell short.** The
reserve was 30 quotes × $0.063 per quote; extraction is priced per *line*, and the
holdout carries 4.00 lines a quote to train's 3.57. The shortfall was known before
anything was dispatched — a cost model fitted to the committed train fixtures
predicted $2.001170 against $1.974955 available — so the run was ordered
most-expensive-first, extraction was funded to the ceiling, tier-4 adjudication
was never asked, and the guard stopped the run four times rather than crossing
$10.00. 96.7% of the holdout's lines were measured.

Everything else is free and stays free: every fixture replays, the whole train
split runs end to end in 13.6 seconds for $0.00, and the evaluation harness proves
it was offline four independent ways on every run — forced replay mode, the
provider SDK never imported, a socket guard under every library in the process,
and a lifetime ledger that must not move.

---

## 5. What is unfinished

1. **No public deployment and no recording.** Definition-of-done (j) and (k).
2. **The growing half of the eval set is empty.** The correction-to-golden drain
   works end to end and nobody has used it in anger, so
   `eval/golden/extraction/corrections.json` does not exist.
3. **One open seam in the loop.** An evaluation that clears the *last* risk
   finding writes no rows and is therefore indistinguishable from no evaluation,
   so a correction that clears it lands completely and still does not hand the
   quotation back. Two tests hold the honest behaviour and say they must be
   inverted when it is fixed.
4. **`embedding_threshold` is calibrated for an embedder this system does not
   use** — 0.82 against a lexical vectoriser whose top-1 cosine is p50 0.475. Tier
   3 resolves 1 line in 321. Not moved, because moving it invalidates every
   adjudication fixture.
5. **The holdout is 26 of 30 quotes and tier 4 never ran on it.** The §10.2
   dashboard over the holdout is not measurable and was not measured.
6. **Cost per quote is reconstructed, not traced.** The `TracingLLMClient` wrap at
   the composition root did not land, and `/metrics` says so on the page.
7. **The budget is spent.** $0.015445 remains and one extraction call is $0.062.
   Nothing further can be recorded on this ceiling — not the four missing holdout
   quotes, not holdout tier 4, not a re-recording of anything.

---

## 6. Where to read more

| Document | What it holds |
|---|---|
| [`../README.md`](../README.md) | The engineering post-mortem: results, the cascade, what I got wrong |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | Layer stack, the flow of one quotation, the eight seams |
| [`HOLDOUT.md`](HOLDOUT.md) | The holdout run in full: the dry count, the results, the ordering bias, what was not measured |
| [`EVAL.md`](EVAL.md) | Running the harness, reading the delta table, and what must be true before a baseline moves |
| [`DEMO.md`](DEMO.md) | The three threads and the arc beats each one covers |
| [`spec.md`](spec.md) / [`plan.md`](plan.md) / [`AGENT_CONTRACT.md`](AGENT_CONTRACT.md) | The what, the how, and the cross-cutting decisions |
| `WAVE_0_REPORT.md` … `WAVE_8_REPORT.md` | What each wave built, measured and got wrong |
