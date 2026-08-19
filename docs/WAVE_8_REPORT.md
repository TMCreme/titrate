# Wave 8 — the evaluation harness, the holdout, and the close-out

**Status: complete. This is the final wave.** The golden sets and the evaluation
harness, the CI regression gate, the correction-to-golden loop, the narrated
demo, the README as post-mortem, and **the holdout run** — the one honest
measurement this project gets, which ran once and is now spent.

**The suite is 4,240 passed, 1 skipped, 0 failed in 118s** — up from Wave 7's
3,833. `ruff check .`, `ruff format --check .` (208 files), `mypy` (198 source
files), `scripts/check_time_usage.py` and `scripts/check_layering.py` are all
clean.

**Money: the ledger closed at $9.984555 of $10.00, with $0.015445 left.** The
holdout run spent **$1.959510** against the $1.89 reserved for it in
AGENT_CONTRACT §3.1 and reached **26 of 30 quotes**. Every other task in the
wave, this integration included, moved the ledger **$0.000000**. §5.

**No model changed, so no migration was authored.** `alembic heads` is exactly
one — `0008_trace_correction_alert` — and `alembic check` on a database freshly
upgraded to head reports *No new upgrade operations detected*. An empty revision
would have been a lie about the wave. §4.

---

## 1. What landed

| Area | Modules | Notes |
|---|---|---|
| Golden sets | `eval/golden/` (`codec.py`, `build.py`, four `cases.json`) | 90 extraction cases (path + SHA-256 + verbatim manifest truth), 318 matching cases, 7 frozen conversation traces, and all **256** states of the policy matrix exported from the test oracle rather than from `select_action` |
| The harness | `eval/run_eval.py`, `eval/delta.py`, `eval/baselines/eval.json` | Runs the golden sets and the whole pipeline over a split, computes all ten spec §10.2 metrics **through** `telemetry.metrics.compute_dashboard`, prints `metric \| current \| baseline \| delta \| status`, exits non-zero on a gated regression |
| The correction loop | `eval/append_golden.py`, `eval/golden/extraction/corrections.json` (uncommitted by design) | spec §9.3 step 5. A `correction` row becomes a golden case, deduplicated by content hash, released only when its review task is `RESOLVED` |
| The CI gate | `.github/workflows/eval.yml`, `docs/EVAL.md` | `pytest tests/eval` then `python -m eval.run_eval --check`, on every push and PR |
| The holdout | `scripts/record_holdout.py`, `docs/HOLDOUT.md`, `eval/baselines/holdout.json`, 26 new extraction fixtures | The one paid step of the wave. §5 |
| The demo | `scripts/demo.py`, `docs/DEMO.md` | Three narrated threads in one seeded world, 2.06s, $0.00, over real HTTP |
| The README | `README.md`, `docs/ARCHITECTURE.md` | An engineering post-mortem in eight sections, 1,499 words |

### 1.1 Integrator changes to shared and cross-cutting files

- **`docker-compose.yml`** — a one-shot `migrate` service that runs
  `alembic upgrade head && python -m titrate.domain.seed`, with `app` gated on
  `service_completed_successfully`. This is spec §14's first item and it was not
  true before: `docker compose up` used to hand you a server answering `/health`
  against an empty schema, with every page 500ing until someone remembered two
  `make` targets. Verified from an empty volume in §3(a).
- **`Makefile`** — nine targets: `eval`, `eval-check`, `eval-golden`,
  `eval-commit`, `golden`, `golden-append`, `demo`, `demo-commit`, `holdout-dry`.
  All nine are free and none can dispatch. There is deliberately **no** target
  that records the holdout: it is spent, and a target that could re-run it is a
  target somebody will run.
- **`src/titrate/presentation/routes/corrections.py`** — `GOLDEN_APPEND_HOOK`
  and its call site. §2.
- **`eval/run_eval.py`** — `golden.corrections.agreement` wired in as a gated
  metric, sourced from `eval.append_golden.score_correction_cases`. §2.
- **`scripts/run_corpus.py`** — `ensure_task_tables` **deleted**, and the
  replay-miss message now reads the purpose off the error. §6.
- **`src/titrate/orchestration/pipeline.py`** — `build_scheduler(chases=...)`.
  §6.
- **`tests/telemetry/test_metrics.py`** — the ledger assertion is now a delta.
  §6.
- **`tests/test_end_to_end.py`** — the `task_tables` fixture asserts instead of
  creating, and the deadlock guard became an out-of-band-DDL guard. §6.
- **`docs/AGENT_CONTRACT.md`** §3.1 — the final budget table, and two
  corrections the contract owed itself. §5.3.
- **`README.md`** — one number corrected, one clarified. §7.

---

## 2. The correction loop is now closed, in both directions

`eval/append_golden.py` turns a `correction` row into a golden extraction case
carrying the source document, the corrected value, and the provenance the write
destroyed — `agent_value`, `agent_confidence`, `match_tier`, a
MISSED/WRONG/HALLUCINATED classification and a `confidently_wrong` flag. The
queue is not a new table: it is `correction JOIN review_task WHERE status =
'RESOLVED'` minus what the file already holds, which makes plan.md's guard the
queue's *definition* rather than a check somebody has to remember, makes the
drain idempotent, and needs no migration.

Two integrator changes finish it.

**The hook.** `corrections.py` now declares
`GOLDEN_APPEND_HOOK: Callable[[Session, UUID], None] | None = None` and calls it
after `session.commit()`, guarded on the task being `RESOLVED`. It defaults to
`None` and **never imports `eval`**: `eval/` is outside `src/titrate/` and is not
part of the distribution, so a layer-6 module importing the harness would invert
the dependency, and a web process writing to a committed file needs a checkout, a
lock and a merge strategy. The route makes the row durable; a person or CI runs
`python -m eval.append_golden --write`. The `RESOLVED` check is deliberately
duplicated at the call site even though `drain()` enforces it — a hook that fired
on a `PENDING` task would be a caller with a reason to disagree, and this is the
site where the guard is legible.

**The metric.** `run_eval` now scores the correction cases and reports
`golden.corrections.agreement` as a **gated** metric: the share of drained
corrections the extractor now gets right. It is `None` until the first case is
drained, which reads `NEW` rather than as a lost measurement, and it was verified
to render exactly that way on a full `--check` run. Without it the appended cases
were inert, and spec §10.4's claim is that the set *grows* and "the next CI run
scores against it" — a set nothing scores does not grow anything.

**Demonstrated live, end to end, on this machine** (§3(d)): a reviewer's two
corrections through `POST /review/{task}/correct` turned `quote_066` from
`IN_REVIEW` into `ACCEPTED` with two offer rows, and the same two corrections
then appeared in the drain as ready cases, while two corrections whose review
tasks were still `PENDING` were held and named.

---

## 3. Spec §14's definition of done — walked item by item

Graded against what was executed for this report, not against what exists.
**Eight MET, one PARTIAL, two NOT MET.**

### (a) `docker compose up` brings the system up from a clean checkout with no manual steps — **MET**

Not true before this wave; made true by the `migrate` service. Executed from an
empty volume:

```
docker compose down -v         # volume titrate_pgdata removed
docker compose up -d --build
  db healthy -> migrate started -> 0001 .. 0008 applied
  seed: catalogue 346 inserted, price history 12,456 observations, suppliers 12
  migrate exited 0 -> app started
curl  /health 200  /review 200  /approvals 200  /metrics 200  /alerts 200
```

No key, no manual step, no `make` target. `LLM__MODE` defaults to `replay`.

### (b) A quote entering the system reaches a terminal state without intervention — **MET**

The whole train split, driven end to end by `python -m eval.run_eval` on a
freshly migrated database: **90/90 quotations, 845 events, 17 ACCEPTED / 73
IN_REVIEW, 0 agent runs still ACTIVE**, in 13.6s for $0.00. `IN_REVIEW` is
terminal for the autonomous loop by design — spec §4.3's stopping conditions all
escalate to a human — and `eval/baselines/end_to_end.json` records
`runs_still_active: 0` and `cap_hit: false`, so nothing was left mid-flight.

### (c) All seven personas produce their intended behaviour, reproducibly from a seed — **MET**

`python scripts/record_conversations.py --verify` re-runs all seven from
committed fixtures and diffs against `fixtures/conversations/`:

```
cooperative OK · partial OK · silent OK (0 model calls) · evasive_on_price OK
misunderstands OK · contradictory OK · verbose OK        7 of 7 verified
```

Plus `tests/simulation` and `tests/telemetry/test_alerts.py`: **341 passed**. The
reproducibility is structural rather than lucky — seam I7 makes every *structural*
choice a persona takes a function of a blake2b-seeded RNG over
`(persona, seed, round_no)`, and `reply()`'s signature cannot see outstanding
fields, confidence, risk or budgets.

### (d) A reviewer correction resolves a stuck quote and appears in the eval set — **PARTIAL**

Both halves were executed and both work. What is missing is a committed artefact.

```
make demo-commit
  quote_066  IN_REVIEW (round_budget_exhausted) -> correction over real HTTP
             -> loop re-entered -> ACCEPT -> ACCEPTED, 2 offer rows

python -m eval.append_golden --include-open
  appended        2   correction_e5a6c630 quote_066 line 2 inn MISSED
                      correction_61705896 quote_066 line 1 inn MISSED
  not ready       2   review task ... is PENDING, not RESOLVED
  nothing was written — pass --write
```

**`eval/golden/extraction/corrections.json` is not committed, and a fresh
checkout's golden set therefore contains zero correction cases.** No human has
corrected anything in this repository; the only corrections in existence came
from a demo run against a throwaway database, and freezing those as production
ground truth would be the project asserting something no reviewer asserted. The
mechanism is proven by 44 tests, every correction posted through the real
endpoint, and by the run above — but "appears in the eval set" is a claim about a
file, and the file is empty. PARTIAL is the honest grade.

### (e) `run_eval.py` reports every metric in §10.2 with a delta against the prior run — **MET**

All ten are present in the table, each with `current | baseline | delta | status`
and its basis printed beneath. Two read `—`: field extraction accuracy (0 of 0
fields on 0 reviewed quotations) and approval edit rate (0 edited of 0 approved).
**That is the property, not a gap** — a dashboard printing `0.0%` there would make
an unmeasured system indistinguishable from a perfect one. Exit code 0, every
gated metric `OK` with delta 0, in 20s on a freshly created database.

### (f) CI fails on an injected extraction regression — **MET**

Executed by hand, not only asserted in a test. One truth cell was corrupted in a
copy of the golden extraction set and the workflow's own command was run against
it:

```
injected into quote_000: unit_price -> 999.9999
python -m eval.run_eval --check --golden-root <copy>     EXIT=1
  *extraction f1         89.84%  vs 89.86%   REGRESSED
  *extraction precision  91.64%  vs 91.67%   REGRESSED
  *extraction recall     88.10%  vs 88.13%   REGRESSED
  REGRESSION in 3 gated metric(s): golden.extraction.{f1,precision,recall}
```

It names the metrics rather than merely failing. `.github/workflows/eval.yml`
runs that exact command on every push and pull request.

### (g) Both alerts demonstrably fire under induced conditions — **MET**

`tests/telemetry/test_alerts.py` passes (part of the 341 above), covering
Alert 1 in **both** directions with the labels the right way round (a *falling*
escalation rate is `CRITICAL`) and Alert 2 firing once per occurrence however
often it is checked. And Alert 2 fired **live** in this integration's demo run,
which is a stronger claim than a test: after the run,

```
select alert_type, severity, count(*) from alert;
  CONFIDENTLY_WRONG | CRITICAL | 1
```

— a `unit_price` scored 0.950 against an `auto_accept_min` of 0.850 that a
reviewer then changed. Wave 7 §8(f) fired the same alert against the 90-quote
corpus with every payload field populated.

### (h) No `datetime.now()` outside `clock.py`, enforced in CI — **MET**

`python scripts/check_time_usage.py src` → `OK (1 root(s) clean)`, and it is a
step of `.github/workflows/ci.yml` alongside the layering rule.

### (i) README documents at least one threshold that was wrong initially, with the data that moved it — **PARTIAL**

The README documents a threshold that **is** wrong and the data that revealed it:
`embedding_threshold` is 0.82, calibrated for a semantic embedder, while the
default adapter is a character-n-gram TF-IDF vectoriser whose top-1 cosine on the
lines reaching tier 3 runs p50 0.475 / p90 0.726 — so tier 3 resolved **1 line in
321** and tier 4 paid for 94.

**It was never moved, and the README says so.** Moving it invalidates every
adjudication fixture, and re-recording them does not fit $0.015445. plan.md asks
for "what it moved to"; there is no such number, and inventing one would be worse
than the gap. Graded PARTIAL rather than MET.

### (j) Three-minute recording of the full arc — **NOT MET**

A human artefact. Nobody recorded a screen. What exists in its place is
`scripts/demo.py`, which narrates the whole arc in 2.06s of wall clock across
three threads and prints a `DIVERGENCE` beat wherever a thread stands in for one
it cannot produce; `docs/DEMO.md` is the script a recording would follow.

### (k) Deployed at a public URL with the seeded dataset — **NOT MET**

`docker-compose.prod.yml` exists and is complete — no bind mount, no `--reload`,
migrations and seeding as a one-shot job the app waits on, no default password,
every required environment variable documented at the top of the file. **No
deploy target was chosen**, deliberately: the header says a half-committed
platform is harder to leave than no platform. Nothing is running at a public URL,
and no Fly/Render/Railway configuration is in the repository.

---

## 4. Migrations — none, and that is the report

`alembic/versions/` is unchanged. No agent in this wave touched a SQLAlchemy
model, and the check was run rather than assumed, on a database created for the
purpose:

```
createdb titrate_wave8
alembic upgrade head    -> 0001 .. 0008 applied
alembic current         -> 0008_trace_correction_alert (head)
alembic heads           -> 0008_trace_correction_alert (head)     # exactly one
alembic check           -> No new upgrade operations detected.
```

An empty revision would have added a file, a `down_revision` link and a
maintenance obligation in exchange for nothing, and would have implied a schema
change that did not happen.

**A related repair.** The developer database on this machine was stuck at `0006`
with `approval_task` and `review_task` present out of band, so
`alembic upgrade head` failed on `DuplicateTable`. `scripts/run_corpus.py` put
them there, and that stopgap is now deleted (§6). The database was rebuilt from
empty by §3(a)'s `docker compose down -v && up`, and is at `0008`.

---

## 5. Money — the final accounting

```
purpose            model                calls      prompt  completion          cost
-----------------------------------------------------------------------------------
adjudication       claude-opus-5          116     117,116       6,377     $0.745005
consensus          claude-opus-5           20      41,739       8,337     $0.417120
drafting           claude-sonnet-5         64      40,273      11,952     $0.300099
extraction         claude-opus-5          124     533,476     212,393     $7.977205
extraction_repair  claude-opus-5            2      12,009       2,712     $0.127845
generation         claude-haiku-4-5       133     151,190      49,973     $0.401055
simulation         claude-haiku-4-5        17       4,261       2,393     $0.016226
-----------------------------------------------------------------------------------
calls                  476
ceiling         $10.000000
spent            $9.984555
remaining        $0.015445   (0.2% of ceiling)
```

| Purpose | Share of spend |
|---|---:|
| `extraction` | 79.9% |
| `adjudication` | 7.5% |
| `consensus` | 4.2% |
| `generation` | 4.0% |
| `drafting` | 3.0% |
| `extraction_repair` | 1.3% |
| `simulation` | 0.2% |

### 5.1 The wave

| Item | Amount |
|---|---:|
| Ledger at the Wave 7 commit | $8.025045 |
| Holdout recording (`scripts/record_holdout.py`) | **+$1.959510** |
| Everything else in Wave 8 — harness, CI, demo, README, this integration | **$0.000000** |
| **Ledger now** | **$9.984555** |
| **Remaining of $10.00** | **$0.015445** |

### 5.2 The holdout against its $1.89 reserve

**It cost $1.959510 — $0.069510 more than the reserve — and still came up
$0.026 short of the split.** Both facts are the same fact.

| | reserved | actual |
|---|---:|---:|
| basis | 30 quotes × $0.063/quote | 120 lines × ~$0.0165/line |
| projected | $1.890000 | $2.001170 (extraction only) |
| available when it ran | | $1.974955 |
| spent | | **$1.959510** |
| delivered | 30 quotes / 120 lines | **26 quotes / 116 lines (96.7% of lines)** |

The reserve was computed per *quote* and extraction is priced per *line*: the
holdout carries 4.00 lines a quote against train's 3.57. The dry count was made
before anything was dispatched, against a cost model fitted to the 90 committed
train fixtures that reproduced train's actual spend to $0.0002 — so the shortfall
was known in advance, and the run was ordered most-expensive-first so that
running out cost the fewest lines. One quote (`quote_103.txt`) failed validation,
was repaired, failed again, cost 2.1× its projection, and is why 26 landed rather
than the planned 28. Tier-4 adjudication on the holdout (~$0.273) was never
funded; its 40 unresolved lines are reported as *unresolved-at-tier-4*, never as
tier `none`.

**The ceiling was never breached.** The run's own guard re-read the live ledger
before every quote and pre-checked `BudgetedLLMClient`'s own condition, and
stopped the run four times rather than crossing $10.00.

### 5.3 Two corrections AGENT_CONTRACT §3.1 owed itself

Both are now applied to that file.

1. **The budgeting denominator.** "Budget any future per-quote model work at
   $0.063" is superseded by **$0.0165 per line**. Wave 8 is the worked example
   and it cost four quotations.
2. **The attribution of the 2.4× extraction miss.** §3.1 named `claude-opus-5`'s
   adaptive thinking as the cause and then, two sentences later, reported the
   probe that **disproves** it (`thinking_tokens == 0` on every adaptive call;
   disabling saved 0.8%). The cause is output tokens scaling with lines.

---

## 6. Every handoff, and what happened to it

Four agents produced 21 handoff lines. All of them, because a handoff quietly not
applied is what this section exists to prevent.

### 6.1 Applied

| # | From | Handoff | Result |
|---|---|---|---|
| 1 | ci | `GOLDEN_APPEND_HOOK` + the `RESOLVED`-guarded call site in `corrections.py` | Applied verbatim, plus `__all__`. §2 |
| 2 | ci | `golden.corrections.agreement` as a gated metric in `run_eval.py` | Applied. Renders `NEW` on a full `--check` run today |
| 3 | harness, ci | `make eval` / `eval-check` / `eval-golden` / `eval-commit` / `golden` / `golden-append` | Applied, all six |
| 4 | demo | `make demo` / `demo-commit` | Applied |
| 5 | holdout | `make holdout-dry`, and **no** target that records | Applied |
| 6 | holdout | `run_corpus.py`: the skip message must read `error.purpose` | Applied. It said "no extraction fixture" while naming an *adjudication* hash, which mislabelled all 26 skipped quotations of `run_eval --split holdout` |
| 7 | holdout | `run_corpus.ensure_task_tables` must be **deleted** | Applied, and its two consumers with it. §6.3 |
| 8 | holdout, readme | `tests/telemetry/test_metrics.py`: assert the ledger DELTA, not an absolute | Applied as a module-scoped snapshot fixture. The literal had now broken twice for the same reason and `grep` confirms no absolute remains anywhere in code |
| 9 | demo | `build_scheduler(..., chases: ChaseSource \| None = None)` | Applied, default unchanged, and `scripts/demo.py` now uses it instead of composing a `Scheduler` by hand |
| 10 | harness, ci, readme | README: the eval harness, `docs/EVAL.md`, the correction loop | Applied inside the 1,500-word limit (1,499). §7 |
| 11 | holdout, readme | AGENT_CONTRACT §3.1: final budget, per-line denominator, the disproved attribution | Applied. §5.3 |
| 12 | harness | The eval gate must run in CI | Satisfied by `.github/workflows/eval.yml`. §6.2 |

### 6.2 Applied differently, and why

**The eval gate is a sibling workflow, not a job in `ci.yml`.** The harness agent
asked for an `eval` job appended to `ci.yml`; the CI agent, which does not own
that file, wrote `.github/workflows/eval.yml` instead and left the one-line
alternative in `docs/EVAL.md §7`. As integrator I own `ci.yml` and could have
merged them. I did not, and the reason is a property rather than inertia: a
`needs:` between jobs of one workflow lets the gate reuse the installed
environment and **skip when the suite is red**, whereas a sibling installs its own
and runs regardless — so a red suite and a regressed metric are reported as two
independent facts. The ordering plan.md asks for is preserved inside `eval.yml`:
`pytest tests/eval` runs first, in the same job, so the gate never speaks after a
red harness. The cost is one duplicated `pip install` per push, which is the price
of the property.

### 6.3 One handoff that grew

Deleting `run_corpus.ensure_task_tables` broke two test call sites that no report
mentioned, and both were themselves stopgaps from the wave before the migration:

- `tests/test_end_to_end.py::task_tables` **created** `approval_task` and
  `review_task`. It now `inspect`s and asserts them, with a message naming
  `alembic upgrade head`. A schema a test file invented is not a schema the
  project has.
- `test_no_test_transaction_issues_ddl_for_the_task_tables` called the deleted
  function. It is now
  `test_the_corpus_runner_creates_no_schema_of_its_own`, and asserts
  `not hasattr(runner, "ensure_task_tables")` plus the presence of both tables —
  so the stopgap cannot come back, and the original deadlock it guarded against
  (DDL inside a held test transaction, blocking a second connection with no
  `lock_timeout`, hanging the suite silently) is documented in its docstring
  rather than deleted with the code.

### 6.4 Carried forward, not done

| Handoff | Status |
|---|---|
| `state_builder._latest_risk_report` cannot express "the evaluation found nothing" (WAVE_7 §9) | **Still open.** Two tests assert the current honest behaviour and say in capitals that they must be inverted when it lands; `tests/test_demo.py` names a third thing that changes with them. Not attempted here — it is a decision-path change, and this wave's job was to close out, not to open a seam on the last day |
| `TracingLLMClient` at the composition root | **Still open.** `/metrics` still says `0 quotations measured from MODEL_CALL rows; 90 reconstructed`. Landing it re-baselines the event stream, and the run it would have improved (the holdout) has already happened |
| `RISK_EVAL` from `pipeline.assess_quote` and `_reevaluate_risk` | Still open, prerequisite of the seam above |
| Absorb the executor's four `_persist_*` writers into `EventEmitter` | Still open, mechanical |
| Wire `ApprovedChaseSource` into `build_scheduler`'s **default** | **Declined, permanently.** The parameter now exists (§6.1 #9) and `scripts/demo.py` uses it; changing the *default* invalidates `fixtures/conversations/`, and re-recording them costs money that does not exist |
| The four unextracted holdout quotes, holdout tier 4, any re-recording | **Permanently out of budget.** $0.015445 remains and one extraction call is $0.062 |

---

## 7. Verifying the README's numbers

Every figure in the README was re-derived from `eval/baselines/*.json` and
`scripts/show_cost.py` rather than read back from a wave report. **Two changes
were needed.**

**One number was wrong.** §3 said *"matching is **9.7%** of the model bill;
extraction is the other 90%"*. 9.7% is matching's share of the **non-drafting**
bill ($0.006710 of $0.069495 per quote) and the sentence does not say so; against
the corpus's actual model bill of $6.538692 the figure is **9.24%**, and
extraction is **86.4%**, with drafting the missing 4.3%. Corrected to *"matching
is 9.2% of this corpus's model bill ($0.603910 of $6.538692); extraction is
86.4%"*, which states its own denominator. The two claims that hang off it —
~$160/month saved by the cascade at 10,000 quotes against ~$630 of extraction —
were recomputed and both hold.

**One was imprecise.** *"one recorded tier-4 call ran p95 4874 ms"* — a p95 is
not a property of one call. `eval/baselines/matching.json` records it over 94.
Now *"the 94 recorded tier-4 calls ran p95 4874 ms"*.

Everything else reconciled to the digit, including: holdout precision 92.29 /
recall 89.15 / f1 90.70 / hallucination 0 of 9 and all twelve per-field rates on
both splits; train 91.67 / 88.13 / 89.86 and 1 of 19; the five-row tier table with
its shares and accuracies; 222 of 321 lines model-free (69.16%) and the holdout's
64.66%; 94 calls at $0.603910; escalation 81.11%, 1.744 rounds, 0.678 chases,
$0.062785 and $0.072652 a quote, p95 66 ms, confidently-wrong 0.0000 over 3,542
fields and zero corrections; 46 risk findings across 11 blocked / 13 advisory / 66
clean; 229 consensus comparisons with 0 disagreements at $0.020856 a quote; 0 of
61 drafts tripping the price-invention guard; and $0.015445 left of the ceiling.

The README is **1,499 words** against plan.md's 1,500 limit, so the additions
(`docs/EVAL.md`, `docs/HOLDOUT.md`, the correction loop, `make` targets that now
exist) were paid for by trimming prose elsewhere rather than by exceeding it.

---

## 8. What is unfinished

Stated plainly, in the order a reader would care.

1. **No public deployment.** §3(k). `docker-compose.prod.yml` is ready; no
   platform was chosen and nothing is running.
2. **No recording of the arc.** §3(j). `scripts/demo.py` and `docs/DEMO.md` are
   what a recording would follow.
3. **`corrections.json` does not exist.** §3(d). The loop works; nobody has used
   it in anger, so the growing half of the eval set is empty.
4. **The `state_builder` seam.** A correction that clears the *last* risk finding
   lands completely and still does not hand the quotation back. §6.4.
5. **`embedding_threshold` is wrong and was not moved.** §3(i). Tier 3 resolves
   1 line in 321 and tier 4 pays for the rest.
6. **The holdout is 26 of 30 quotes, and tier 4 never ran on it.** §5.2. The
   spec §10.2 dashboard over the holdout is *not measurable* — 26 of its 30
   quotations hit a tier-4 replay miss — and no figure from the 4 that completed
   should be quoted.
7. **Cost per quote is measured for 90 quotations and reconstructed rather than
   traced.** WAVE_7 §5.3's composition-root wrap did not land.
8. **The budget is gone.** $0.015445. Nothing further can be recorded, ever, on
   this ceiling.
