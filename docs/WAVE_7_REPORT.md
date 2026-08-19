# Wave 7 — the human half, and the instruments

**Status: complete.** The reviewer UI, the approvals UI with the project's first
and only outbound transport, correction write-back that closes the loop, the
typed event emitter completing `quote_event` to spec §10.1, all ten of spec
§10.2's metrics, and both of spec §10.3's alerts. Six agents built in parallel;
this report is the integrated result. It covers plan.md Prompts 32, 33, 34, 35,
36 and 37, and the spec §9.2 checkpoint plan.md names as a go/no-go.

**The suite is 3833 passed, 0 failed, 0 skipped in 78s** — up from Wave 6's 3575.
`ruff check .`, `ruff format --check .` (196 files), `mypy` (186 source files),
`scripts/check_layering.py` and `scripts/check_time_usage.py` are all clean.

**Money: nothing was spent, by anyone.** `scripts/show_cost.py` reads **449 calls
and $8.025045** before and after — byte-identical to Wave 6's closing figure.
Every one of the six agents reported the same two numbers and every one of them
was telling the truth. **$1.974955 remains and Wave 8's holdout run needs $1.89,
so it is safe with $0.084955 over.** No agent set `LLM__MODE=record`; every
verification in this report replayed committed fixtures. §7.

**One migration, `0008_trace_correction_alert`, chained onto `0007`.** Six
columns and a partial index on `quote_event`, plus the `correction` and `alert`
tables. §3.

**The parallel-test hazard is gone, and it was worse than "slow".** §4.

---

## 1. What landed

| Area | Modules | Notes |
|---|---|---|
| Review UI | `presentation/routes/review.py`, three templates, one stylesheet | spec §9.2. `GET /review` (open tasks newest first on the *virtual* clock, filterable by reason code) and `GET /review/{task_id}`: source document with each field's span highlighted, an editable field table, and the risk findings and full agent trace verbatim |
| Correction write-back | `presentation/routes/corrections.py`, `domain/correction_model.py` | spec §9.3. `POST .../correct`, `/override`, `/escalate`, `/dismiss`. A correction writes a `correction` row per changed field, updates the line, recomputes confidence, re-evaluates risk, resolves the task and **re-enters the loop** |
| Approvals UI and the transport | `presentation/routes/approvals.py`, `orchestration/dispatch.py` | spec §9.2/§4.5. `GET /approvals`, `GET /approvals/{id}`, `POST .../approve` and `.../reject`. **The first and only transport in this project**, and the autonomy boundary is now enforced by code rather than by the absence of code |
| Typed event emitter | `telemetry/events.py`, `telemetry/trace.py`, `domain/events_model.py` | seam I8. Eight payload classes with `extra="forbid"`, a `TracingLLMClient` that raises on a call it cannot attribute, a `TraceReader`, and the audit test |
| Metrics | `telemetry/metrics.py`, `presentation/routes/metrics_view.py` | spec §10.2. Ten pure functions over a `TracedEvent` stream, plus `GET /metrics` with a virtual-time window |
| Alerts | `telemetry/alerts.py`, `domain/alert_model.py`, `presentation/routes/alerts_view.py` | spec §10.3. Escalation-rate drift in both directions and the confidently-wrong detector, plus `GET /alerts` |
| Wave migration | `alembic/versions/20260818_0008_trace_correction_and_alert.py` | One revision, two tables, six columns, five indexes, one FK |

### 1.1 Integrator changes to shared and cross-cutting files

- **`alembic/env.py`** — `MODEL_MODULES` gains `titrate.domain.correction_model`
  and `titrate.domain.alert_model`. The autogenerate diff was then exactly the
  two tables, the six `quote_event` columns, the three indexes and the one
  foreign key, and nothing else, which is also how we know the tuple is complete.
- **`src/titrate/main.py`** — five `include_router` lines and one import. **No
  `StaticFiles` mount**, deliberately: `review.router` serves the single
  stylesheet as a route, and a mount at `/static` would shadow it while buying
  nothing. There is one static file and it is meant to stay one.
- **`src/titrate/infra/config.py` + `config/default.yaml`** — a new
  `AlertSettings` section (`webhook_url`, `webhook_timeout_seconds`), unset by
  default. Declared in `config.py` and not imported from `telemetry/alerts.py`,
  which is layer 6; the detector reads it back by `getattr`, so it keeps working
  against a checkout that predates the section.
- **`tests/fixtures_db.py`** — the per-process test database. §4.
- **`tests/infra/test_db.py`** — six new tests holding that fix closed, including
  the two that make the stale-database sweep safe to let near a `DROP DATABASE`.
- **`src/titrate/presentation/templates/review_detail.html`** — the one-line
  `{% include "_review_actions.html" %}` the corrections agent asked for. Without
  it the override / force-escalate / dismiss endpoints had no control in the UI.
- **`src/titrate/presentation/routes/corrections.py`** — Alert 2's call site. §5.
- **`src/titrate/orchestration/dispatch.py` + `routes/approvals.py`** — the
  approval-decision contract, reconciled. §6.
- **`Makefile`** — `make ui-corpus` (populate a database with the whole train
  split, free, `--commit`) and `make serve`.
- **`README.md`** — Wave 7 status, the five routes, the concurrency note, and two
  new sections: spec §10.3 requires the README to carry the reasoning behind
  Alert 2, and the plain-UI decision is worth stating before someone "improves"
  it.

**Six stand-in DDL fixtures were deleted, not left as no-ops.** Every agent
carried its own `ALTER TABLE quote_event ADD COLUMN IF NOT EXISTS ...` or
`CREATE TABLE alert` while the migration was owed, and every one of them said in
its own docstring to delete it when the revision landed. They are gone:
`tests/telemetry/ensure_full_quote_event_columns` and its four call sites, and
the `quote_event_columns` / `schema_gaps` fixtures in the three presentation
modules. A no-op left in place is a lie about the schema that the next reader has
to disprove.

---

## 2. THE SPEC §9.2 CHECKPOINT — the verdict

plan.md makes "after 34" an explicit go/no-go, gives the reviewer UI a hard cap
of one working day, and says: if it has run over, freeze it and move on.

**Verdict: the UI is at the cap and it stops here. Nothing was polished for this
report and nothing should be polished in Wave 8.** It works, it is correct, and
it is ugly on purpose. Wave 8 must not spend an hour on it.

### 2.1 How the wave actually divided

Counted rather than estimated. Lines of source, excluding tests:

| | lines | tests |
|---|---:|---:|
| Telemetry — `telemetry/` + the two new model modules | **3,804** | 131 |
| UI chrome — routes for review/approvals/metrics/alerts, templates, stylesheet | **2,318** | — |
| Loop logic living in `presentation/` — `corrections.py` | **1,388** | — |
| The transport — `orchestration/dispatch.py` | **641** | — |
| tests/presentation total | | 116 |

**Telemetry is the larger half, and the UI's share is smaller than the raw
`presentation/` figure suggests.** `corrections.py` is 1,388 lines and almost
none of it is a web page: it is correction write-back, confidence rescoring, risk
re-evaluation and loop re-entry — spec §9.3's five steps — which happen to be
reached through an HTTP handler. Counting it as "UI" would overstate the chrome
by 60%. The genuine page-rendering surface is 2,318 lines across five pages, four
of which are tables.

### 2.2 Did any agent spend effort on visual design? No — measured

The spec forbids it, and the artefacts agree:

```
JavaScript files under presentation/     0
<script> tags in any template            0
<svg>, <canvas> or <img> in any template 0
CSS frameworks / build steps             0
@media queries                           0
stylesheet                               89 lines, 75 non-blank
```

The stylesheet holds 20 distinct colours, which is the only number that looks
like decoration and is not: every one of them is semantic — severity, confidence
band, provenance tier, captured-versus-located span — and the panes are unusable
without the distinction. There is no theme, no logo, no spacing scale and no
typography choice beyond a monospace class for identifiers.

Where the effort visibly went instead is the source pane: every highlight is
labelled captured-versus-located with its character offsets, and every field that
got *no* highlight is named with one of three reasons — not in the document, only
occurrence lies inside another field's span, or too short to locate
unambiguously. That middle reason is the tell. Conflating "not in the document"
with "already underlined" would send a reviewer hunting an extraction error that
is not there, and someone chose to spend the time on that rather than on making
the page look better.

### 2.3 What is deliberately missing, and should stay missing

No pagination (79 rows fit), no sorting, no search, no bulk actions, no keyboard
shortcuts, no optimistic updates, no toasts, no chart on `/metrics`. The
approval page renders the subject **read-only** and says why: `approval_task` has
`edited_body` and no `edited_subject`, so an editable subject would be a control
whose value is silently discarded. That is the right instinct and the right
tradeoff, and it is the sentence this section exists to endorse.

---

## 3. The migration

```
alembic heads          -> 0008_trace_correction_alert (head)   # exactly one
alembic upgrade head   -> 0007 -> 0008 applied
alembic check          -> No new upgrade operations detected.
alembic downgrade base -> 8 revisions reversed
alembic upgrade head   -> 8 revisions applied
alembic current        -> 0008_trace_correction_alert (head)
alembic check          -> No new upgrade operations detected.
```

The revision id is 26 characters against the 32 `alembic_version.version_num`
holds. The body is unchanged from `alembic revision --autogenerate` run once
against a database at `0007`; only the id, the file name, the docstring and one
string wrapped for line length were edited by hand.

**Three partial indexes, and autogenerate has form for losing the predicate** —
Wave 6 flagged `uq_review_task_open_quote_reason` as the one thing it could
plausibly get almost-right. All three were re-read from `pg_indexes` *after* the
round trip rather than trusted from the metadata that generated them:

```sql
ix_quote_event_purpose_created_at_virtual ... WHERE (purpose IS NOT NULL)
ix_alert_unacknowledged                   ... WHERE (acknowledged_at IS NULL)
uq_review_task_open_quote_reason          ... WHERE (status = 'PENDING'::text)
```

**`quote_event`'s extension is `ADD COLUMN` only, exactly as Wave 2 promised it
would be.** All six new columns are nullable, no existing column changed type or
lost a constraint, and nothing was backfilled: a Wave 2 `STATE_CHANGE` row simply
has no round number, which is the truth about it rather than a gap. The
`titrate_test` database still holding Wave 6 rows upgraded through `0008` without
touching one of them.

---

## 4. The parallel-test hazard — fixed, and it was not what it looked like

Wave 6's report diagnosed this as contention: agents sharing one `titrate_test`
serialise at `DROP SCHEMA` and hang, one run killed after 2h20m. **Measured on
this machine, the shared-database failure mode is worse than a hang — it is a
false result.** Two concurrent suites on one database do not queue politely; the
second one's `DROP SCHEMA public CASCADE` destroys the first one's schema
mid-run, and both fail on errors that name a missing relation and say nothing
about the cause.

Measured, both directions, two processes launched at the same instant:

| | `tests/presentation` | `tests/orchestration` | the whole suite |
|---|---|---|---|
| **one shared database** | one process **fails** at 3.3s, other passes at 9.3s | one **fails**, other passes, 6.6s | **both fail**, 36.0s and 84.0s |
| **per-process database** | both pass, 10.9s | both pass, 7.7s | **both pass, 73.8s** |

Two full concurrent suites now finish green in 73.8s — *faster* than one suite
alone (78s), because they overlap instead of contending.

### 4.1 The fix

The test database name carries a process token: `titrate` resolves to
`titrate_pytest_<pid>_test`, or `titrate_pytest_gw3_<pid>_test` under
`pytest-xdist`. It is created on demand and dropped at session teardown.
Concurrent suites now share nothing at all — not a schema, not a lock, not a
catalogue row — which is a stronger guarantee than making the contention faster
and needs no discipline from whoever starts the second run.

Two properties were preserved exactly because both are load-bearing:

- **The name still ends in `_test`.** The token is *infixed*, never appended, so
  `test_test_database_url_is_never_the_application_database` still holds and no
  configuration on any machine can point the suite at real data.
- **`TITRATE_TEST_DATABASE_URL` still overrides, and is then honoured verbatim
  and never dropped.** Someone who names a database has said which one they mean,
  usually to inspect it after a failure, and a per-process suffix bolted onto
  their choice would defeat exactly that.

A suite killed mid-run leaves its database behind, so `db_engine` sweeps stale
ones on the way in — but only a name matching the derived pattern, whose pid is
provably not running, **and** which has no backend connected.

**The marker in that pattern is the load-bearing detail and it is worth one
paragraph, because this code issues `DROP DATABASE`.** The obvious token is
`p<pid>`; the databases the six Wave 7 agents were working in were called
`titrate_p32_test` and `titrate_p37alerts_test`. A bare `p<digits>` pattern
claims the first of those as its own to destroy, and would have done so the
moment pid 32 was not running. Hence the literal `pytest` in every derived name,
and hence `test_the_sweep_never_claims_a_database_a_person_named`, which is
parametrised over five real names from this machine. `_pid_is_running` errs
towards *yes* for the same reason: an unknowable pid — another user's, or a
database server on another host where a local pid means nothing — leaks a
throwaway database, and the alternative failure is deleting a running peer's
schema.

---

## 5. Every handoff, and what happened to it

Six agents produced 41 handoff lines. What follows is all of them, because a
handoff quietly not applied is the failure mode this section exists to prevent.

### 5.1 Applied

| # | Handoff | Result |
|---|---|---|
| 1 | Migration 0008: six `quote_event` columns, `correction`, `alert`, three indexes, one FK | §3 |
| 2 | `MODEL_MODULES` gains `correction_model` and `alert_model` | Applied. `test_every_module_declaring_a_table_is_imported_by_alembic_env` passes |
| 3 | Five `include_router` lines in `main.py`, no `StaticFiles` mount | Applied. All five pages verified over real HTTP against uvicorn, not only TestClient |
| 4 | `review_detail.html` gains `{% include "_review_actions.html" %}` | Applied. The three action forms now render on all 79 open tasks (the override form on the 3 with an advisory finding, which is correct) |
| 5 | An `alerts` section in `config.py` and `config/default.yaml`, declared at layer 1 | Applied, unset by default |
| 6 | Alert 2's call site in `corrections.py` | Applied. §5.2 |
| 7 | Delete the six stand-in DDL fixtures | Applied, all six |
| 8 | Fix the parallel-test hazard | §4 |
| 9 | The README must carry Alert 2's reasoning (spec §10.3) | Applied, plus the plain-UI decision and the "one transport" update to the never-sends section |
| 10 | `make` targets for the UI | `make ui-corpus`, `make serve` |

### 5.2 Alert 2 now has a caller, and where it sits matters

`AlertService.check_correction` is called inside the correction loop in
`corrections.py`, in the same transaction, immediately after `emitter.correction`
and **before** `quotes.update_line`. The ordering is not incidental: the detector
prefers the confidence carried on the event, but its fallback reads
`quote_line.field_confidence` — and the rescore three lines further down replaces
that with the *reviewer's* certainty. Checked after the write, the fallback would
read 1.000 for every correction and the alert would fire on everything.

Verified live against the committed 90-quote corpus, not only in tests. §8(f).

### 5.3 Deferred to Wave 8, with reasons

None of these is forgotten and none is cheap-but-skipped; each has a reason.

| Handoff | Why not now |
|---|---|
| **Absorb `executor._persist_decision/_action/_escalation/_merge` into `EventEmitter`** | Mechanical, and the audit test already validates every row the executor writes against the emitter's schemas — so the duplication is *checked* duplication rather than drift. Doing it in the same pass as a migration is how a wave breaks |
| **`QuoteRepository.transition` through `EventEmitter.state_change`** | Same, and the write ordering inside the flush is asserted by `tests/domain/test_repositories.py` and must not move |
| **A `RISK_EVAL` writer in `pipeline.assess_quote` and `AgentExecutor._reevaluate_risk`** | `corrections.py` writes `RISK_EVAL` today and nothing else does. The audit test asserts its absence from the autonomous path, so the day it lands the test fails loudly — which is the correct guard, and it is a Wave 8 line item rather than an oversight |
| **Wrap the composition root in `TracingLLMClient`** | This is the one with a visible cost: `/metrics` currently reports `0 quotations measured from MODEL_CALL rows; 90 reconstructed`, and says so on the page. The wrap is three lines in `run_corpus.py` and `main.py`, but it changes what the end-to-end baseline's event stream contains, and re-baselining belongs with Wave 8's holdout run rather than beside it |
| **`ingest_and_extract(on_quote_created=...)`** | Removes the buffering window in `TraceScope`. Pointless until the wrap above lands |
| **`state_builder._latest_risk_report` cannot express "the evaluation found nothing"** | **The one genuine open seam, and it predates this wave.** §9 |
| **Wire `ApprovedChaseSource` into the scheduler** | It invalidates the seven committed conversations in `fixtures/conversations/`, which is a re-recording decision with a price on it. Wave 6 declined it for the same reason and $0.084955 has not made it cheaper |
| **An event for `agent_run.state` changes** | A reviewer's resolve-and-resume is currently visible only inside a round's `ACTION` payload. Spec §3.4's guarantee is about quote *status*, which is fully covered, so this is a gap in P4 rather than in the spec |
| **Trace `EmbeddingClient.embed`** | A separate protocol from seam I2, and the catalogue warm-up has no `quote_id` to write against a `NOT NULL` column. Left out deliberately rather than half-solved |
| **`python-multipart` in `pyproject.toml`** | **Declined.** Both UI agents parse urlencoded bodies with `parse_qsl` and the correction form's field names are dynamic (`line.<id>.<field>`), so `Form()` could not declare them anyway. A dependency added so a decorator can be used, on a path that already works, is a dependency added for style |
| **An `edited_subject` column on `approval_task`** | **Declined.** The page renders the subject read-only and says why. Adding a column to enable a control nobody has asked for is scope |
| **An `ABANDONMENT` event type** | Still not added, still for Wave 6's reason: the snapshot rides on the `ACTION` and `STATE_CHANGE` payloads and a reader looks in one place either way |

---

## 6. Integration mismatches — what six parallel agents got wrong about each other

### 6.1 The approval-decision contract, agreed on two keys out of three

The metrics agent published `APPROVAL_DECISION_SHAPE = {approval_task_id,
decision, edited}` and wrote, correctly, that finding decisions *by shape* was
the only option available to it: telemetry is layer 6, `QuoteEventType` has no
`APPROVAL` member, and adding one is a CHECK-constraint migration. The approvals
agent, in parallel, published its two `ACTION` names and their payloads —
carrying `approval_task_id` and `edited` and **not** `decision`.

The consequence was silent in exactly the way spec §10.3 exists to warn about:
`approval_edit_rate` would have reported *unmeasured* for ever while approvals
were being dispatched, and no test on either side would have failed. Neither
agent was wrong; they were two-thirds right about each other.

Closed by the integrator: `dispatch._persist_sent` now carries
`"decision": "APPROVED"`, and a new `dispatch.record_rejection` writes the
rejection's decision record — an additive `ACTION`/`DRAFT_REJECTED` row that
changes no status and takes no branch, written *after* `executor.reject_draft`
rather than smuggled into the escalation the executor owns. `edited` is carried
on the rejection too, because an edit a reviewer made before rejecting is the
strongest signal about drafting quality this system produces.

Two tests pin it: `dispatch.APPROVAL_DECISION_KEYS ==
metrics.APPROVAL_DECISION_SHAPE`, and a stream in the shape both writers actually
emit that must count one approval, one edit and one rejection.

### 6.2 Two escalation rates that answer different questions

`telemetry/metrics.py` and `telemetry/alerts.py` both compute an escalation rate
and neither imports the other. This is deliberate on the alerts side and is
recorded rather than reconciled: the drift detector counts **settled quotations
only** and reads "escalated" from `review_task` or the `ESCALATION` event rather
than from status, because a quotation a reviewer agreed with sits at `ACCEPTED`
although a human was asked, and because counting in-flight quotations as "not
escalated" would fire `FALLING` — the dangerous label — on a burst of new
business. The dashboard's rate is the simpler headline. **A shared helper would
hide that they are different questions.** Left as two, said out loud here.

### 6.3 Rounds are numbered from zero, and there are two numberings

Surfaced by the trace audit as an expected-4-got-3 failure and it is a real
finding, not a test bug. `agent_run.round_no` counts *chases*, so the first look
at a quotation is round 0; `eval/baselines/end_to_end.json`'s `rounds` is the
`DECISION` count, which is chases + 1. `TraceReader.rounds()` follows
`agent_run`. Both numberings are now written down in the modules that hold them.

### 6.4 Latency on the virtual clock is structurally zero

The metrics agent wrote the latency percentiles on the virtual clock first —
supplier wait is a virtual-time phenomenon — measured them against a real run,
and got p50 0 / p95 0. The reason is structural: `DemoDriver` advances the
virtual clock *to* the next scheduled wake, so every event of a round shares one
virtual instant and the only virtual time that passes is the supplier's. The
default is now the real clock, the page states which clock it used, and a test
pins both readings so the finding cannot be lost.

### 6.5 A parallel agent's failures reported as if they were the wave's

The approvals agent reported "108 passed, 4 failed" and correctly attributed all
four to `test_corrections.py`, a peer's file mid-flight. It was right, and the
peer's file was green by the time it landed. Worth recording that the honest
report of someone else's red is what let this be a five-second check rather than
an investigation.

---

## 7. Money

```
purpose            model                calls      prompt  completion          cost
-----------------------------------------------------------------------------------
adjudication       claude-opus-5          116     117,116       6,377     $0.745005
consensus          claude-opus-5           20      41,739       8,337     $0.417120
drafting           claude-sonnet-5         64      40,273      11,952     $0.300099
extraction         claude-opus-5           98     420,378     159,742     $6.095440
extraction_repair  claude-opus-5            1       5,355         933     $0.050100
generation         claude-haiku-4-5       133     151,190      49,973     $0.401055
simulation         claude-haiku-4-5        17       4,261       2,393     $0.016226
-----------------------------------------------------------------------------------
calls                  449
ceiling         $10.000000
spent            $8.025045
remaining        $1.974955   (19.7% of ceiling)
```

**Identical before and after the wave, to the digit.** Wave 7 was a UI,
persistence and computation wave over data that already existed, it was told it
had no discretionary budget, and it spent nothing at all.

| Item | Amount |
|---|---:|
| Ledger at the Wave 6 commit | $8.025045 |
| Wave 7 spend | **$0.000000** |
| Ledger now | **$8.025045** |
| Reserved — Wave 8 holdout, 30 quotes × $0.063 | **$1.890000** |
| **Discretionary remaining** | **$0.084955** |

**The holdout run is safe.** The whole 90-quote train split was re-run three
times for this report — twice for verification and once to populate the UI
database — and the ledger did not move, because a replayed fixture reports the
price it was recorded at and never touches the ledger.

---

## 8. Exit criteria — every one executed, with what was observed

### (a) The review list and the three-pane detail render from the 73 real IN_REVIEW quotes — **yes, all 79 tasks**

The whole train split was run into a database with `--commit` (free, replay-only,
stand-in drafter) and reproduced Wave 6 exactly: **17 ACCEPTED, 73 IN_REVIEW,
mean 1.744 rounds, 61 drafts, 0 runs ACTIVE, 7.9s wall clock, $0.00.** The views
were then driven over it:

```
quote status distribution      {'ACCEPTED': 17, 'IN_REVIEW': 73}
GET /review                 -> 200, 29,024 bytes, 79 rows
open review tasks              79   (73 quotations; several carry two reason codes)
detail pages rendered 200      79 of 79
  pane-source                  79      pane-lines               79
  pane-risk                    79      pane-actions             79
  editable field form          79      low-confidence marker    79
  override form                 3      (advisory findings exist on exactly 3)
located source spans        2,407 across all pages
GET /review?reason_code=risk_blocking -> 200, 36 rows   (matches the corpus histogram)
GET /static/titrate.css     -> 200, 3,403 bytes
<script> in any detail page    none
```

The 36-row filter matching `risk_blocking`'s corpus count of 36 is the check that
the queue is reading the real escalations rather than rendering a fixture.

All five pages were then served by **uvicorn over HTTP**, not only by
`TestClient`: `/health`, `/review`, `/approvals`, `/metrics`, `/alerts` and
`/static/titrate.css` all 200.

### (b) A correction visibly unsticks a quote — **yes, and here is what it looked like**

Not a test — the real endpoint, on a real quotation from the committed corpus,
through the same session a browser would use.

`train/quote_066.pdf`, from Blue Nile Pharmaceutical Industries, sat `IN_REVIEW`
with reason `round_budget_exhausted`: the agent had chased its round budget away
and still had no `inn` for either line. Line 1 was the brand name **"Actilyse"**
and line 2 was **"hyoscine butylbromida"** — a misspelling. Both lines were
otherwise complete, confidence 0.900 and 0.950, and the quotation carried no
blocking risk finding. The agent could not resolve either product text to a
catalogue INN and had given up.

The reviewer typed two values and pressed one button:

```
POST /review/333e3c94-.../correct   line 1 inn = alteplase
                                    line 2 inn = hyoscine butylbromide
                                 -> 200

status              IN_REVIEW  ->  ACCEPTED
review task         PENDING    ->  RESOLVED, resolved_by=integrator
correction rows     2
   inn: agent=None -> reviewer='alteplase'              agent_confidence=None  match_tier=exact
   inn: agent=None -> reviewer='hyoscine butylbromide'  agent_confidence=None  match_tier=exact
offer rows          2, unit_prices [0.6241, 0.8396]
result page         "The loop re-entered" ... ACCEPT ... ACCEPTED
```

**The offer rows are what make this a commercial fact rather than a status
change.** The quotation walked `IN_REVIEW → ASSESSED` along spec §3.4's own edge,
the executor re-ran, `select_action` returned `Accept`, and two offers were
written at the prices the supplier had quoted all along. The only thing that had
ever been missing was two drug names, and a person supplied them in one form
post. `agent_confidence=None` on both rows is the honest record: the agent never
scored a field it never produced.

### (c) Dispatching an unapproved draft raises, proven by a real bypass attempt — **yes**

`tests/presentation/test_approvals.py`, 31 passed. The bypass tests take a real
`PENDING` row written by a real `CHASE` and call the dispatch site directly, then
do it again with a `REJECTED` one, and each asserts both that it raised **and**
that the spy transport was never entered:

```
TestTheInvariant::test_dispatching_a_pending_draft_raises_and_sends_nothing         PASSED
TestTheInvariant::test_dispatching_a_rejected_draft_raises_too                      PASSED
TestTheInvariant::test_the_message_a_transport_takes_cannot_be_built_for_an_unapproved_task PASSED
TestTheInvariant::test_the_dispatch_site_takes_no_body_parameter                    PASSED
TestTheInvariant::test_a_draft_that_was_never_approved_leaves_no_outbound_record_anywhere PASSED
TestTheModuleItself::test_dispatch_is_the_only_module_of_the_loop_or_the_ui_that_can_send PASSED
```

The last one is Wave 6's AST walk turned inside out: it used to prove an absence,
and now it proves a **single point of exit** — `dispatch.py` is the only module
of `orchestration/` or `presentation/` that defines a send or imports a
transport. The "no outbound record anywhere" test checks four places: the
transport, the whole `quote_event` table unfiltered, the row's own decision
columns, and the chase source.

### (d) The trace audit passes — **yes, 22 tests, no untraced state change, both timestamps on every event**

`tests/telemetry/test_trace_audit.py`, 22 passed. Two complete multi-round
quotations driven through `orchestration/pipeline.py`'s own composition. What
makes it an audit rather than a self-consistency check is where each assertion
gets its ground truth: model calls are counted by a `CountingLLMClient` wrapped
*inside* the tracer and matched one for one on count, purpose, model and cost;
status transitions must form a connected `STATE_CHANGE` chain **ending at the
status the quote row actually holds**, which a skipped event cannot fake; rounds
are checked against `agent_run.round_no`, which the executor maintains and the
trace does not.

```
test_every_status_transition_has_a_state_change_event            [both quotes] PASSED
test_every_model_call_has_an_event_with_a_non_null_cost_and_purpose           PASSED
test_every_round_has_exactly_one_decision_and_one_action                      PASSED
test_both_timestamps_are_populated_on_every_event                             PASSED
test_every_payload_validates_against_its_schema                               PASSED
test_the_audit_run_spent_nothing                                              PASSED
```

### (e) The confidently-wrong metric joins to confidence AT EXTRACTION TIME — **yes, and the test would fail if it were reversed**

`test_the_join_is_to_the_confidence_at_extraction_not_the_one_on_the_line_now`
PASSED. It builds a stream in which the two scores are **swapped** between
extraction time and correction time, and asserts *which field* is named rather
than merely how many — so an implementation that joined the other way fails
rather than passing with a different number.

This is the metric the whole telemetry layer exists to express, and the reason
the join matters is structural rather than fussy: the correction handler
recomputes confidence on the value it just wrote, so the line's current score is
always the reviewer's certainty, always high. A metric joined to it would report
a healthy zero for ever while the failure went on happening.

### (f) Alert 1 fires in both directions with correct labels; Alert 2 fires per occurrence — **yes, and Alert 2 was fired live**

```
TestTheDriftMaths::test_an_upward_drift_is_labelled_rising                     PASSED
TestTheDriftMaths::test_a_downward_drift_is_labelled_falling                   PASSED
TestTheDriftMaths::test_the_two_directions_are_never_the_same_label            PASSED
TestEscalationRateDriftAgainstTheDatabase::test_an_upward_drift_fires_a_rising_alert           PASSED
TestEscalationRateDriftAgainstTheDatabase::test_a_downward_drift_fires_a_falling_alert_and_it_is_the_louder_one PASSED
TestConfidentlyWrong (9 tests, including one_correction_raises_one_alert_however_often_it_is_checked) PASSED
```

Alert 2 was then fired **against the real corpus** through the wired call site,
by correcting a field the agent had been confident about:

```
train/quote_004.txt line 1 — agent said unit_price = 0.0745 at confidence 0.950
(auto_accept_min 0.85); reviewer corrects it. POST -> 200.

alert rows: 0 -> 1
  CRITICAL CONFIDENTLY_WRONG at 2026-01-10 09:00:00+00:00
     agent_value 0.0745        corrected_value 0.5745
     confidence 0.950          confidence_source 'event'
     field unit_price          match_tier exact
     line_no 1                 product_text 'prednislone 5 mg tablet'
     quote_ref quote_004.txt   supplier 'Zhenhai Sunrise Pharmaceutical Company'
     reviewer integrator       review_task_id / line_id / quote_id / correction_event_id
     interpretation 'the agent was confident and wrong: this field scored at or
       above auto_accept_min and a reviewer still had to correct it...'
```

**Every field in that payload is populated.** An alert that needs a follow-up
query is an alert nobody acts on, and the test asserts not merely that the
required keys are present but that none of them is null — a key present and empty
is a follow-up query wearing a key's clothes.

---

## 9. The one open seam

**An evaluation that clears the *last* risk finding cannot be expressed, and it
predates this wave.** `risk_finding` has no evaluation identity — an evaluation
*is* its rows — and `state_builder._latest_risk_report` reconstructs the current
report as the rows carrying the newest `created_at_virtual`. An evaluation that
finds nothing writes nothing, and is therefore indistinguishable from no
evaluation having happened, so the superseded set stays in force.

Consequence, stated precisely: a correction or an override that clears the **only
remaining** finding lands completely — the line is updated, the `correction` row
and the `CORRECTION` event are written, a `RISK_EVAL` event records the clean
evaluation, and the reviewer is told so on the result page — but the quotation
stays with the reviewer instead of re-entering the loop. Everything else works,
including the headline demonstration in §8(b) and an override that leaves at
least one finding standing.

Two tests assert the current honest behaviour and say in their own docstrings
that they must be **inverted** when it is fixed, so closing the seam fails loudly
rather than passing unnoticed:

```
TestTheLoopCloses::test_a_correction_that_clears_the_last_finding_cannot_yet_tell_the_loop
TestOverride::test_overriding_the_last_finding_cannot_yet_clear_the_quotation
```

The fix is in `orchestration/state_builder.py` and is small: when the newest
`RISK_EVAL` event for a quotation carries an `evaluated_at_virtual` later than
`max(risk_finding.created_at_virtual)`, that event's `findings` list **is** the
current report, possibly empty. `corrections.py` already emits such an event on
every re-evaluation; `AgentExecutor._reevaluate_risk` does not and should, or the
same hole stays open on the merge path.

---

## 10. The §10.2 dashboard over the real run

`GET /metrics?window=all`, computed from the 845 `quote_event` rows the 90-quote
run wrote (412 `STATE_CHANGE`, 157 `DECISION`, 157 `ACTION`, 79 `ESCALATION`,
40 `MERGE`):

| metric | value | basis |
|---|---|---|
| field extraction accuracy | **—** | 0 of 0 fields on 0 reviewed quotations |
| escalation rate | **81.11%** | 73 of 90 quotations |
| confidently-wrong rate | **0.00%** | 0 of 3,542 fields scored ≥ 0.850 were corrected |
| mean rounds to resolution | **1.744** | 157 decisions over 90 settled quotations |
| mean chases to resolution | **0.678** | 61 chases |
| cost per quote | **$0.062785** | $5.650670 over 90 quotations, 91 model calls |
| p50 latency (excl. supplier wait) | **27 ms** | real clock, 90 quotations |
| p95 latency (excl. supplier wait) | **52 ms** | real clock |
| abandonment rate | **0.00%** | 0 of 90 |
| approval edit rate | **—** | 0 edited of 0 approved, 0 rejected |

Cost by purpose: `extraction` 90 calls $5.600570 ($0.062229/quote),
`extraction_repair` 1 call $0.050100. Risk rules, per quotation:
`PRODUCT_NOT_IN_CATALOGUE` 21.11%, `PRICE_OUTSIDE_BAND` 7.78%,
`PRICE_REVISED_MID_THREAD` 6.67%, `LEAD_TIME_EXCESSIVE` 3.33%,
`SHELF_LIFE_BELOW_MIN` 3.33%, `SUPPLIER_NOT_APPROVED` 2.22%. Match tiers over 319
lines: exact 66.46%, fuzzy 2.51%, embedding 0.31%, llm 24.76%, none 5.96%.

**Three of those readings are `—` rather than a number, and that is the single
most important property on the page.** Nobody reviewed a quotation in that run,
so field extraction accuracy has no ground truth; nobody approved a draft, so the
edit rate has no denominator. A dashboard that printed `0.0%` there would make an
unmeasured system indistinguishable from a perfect one — which is precisely the
failure spec §10.3 exists to instrument. Every rate prints its basis beside it
for the same reason: "0 of 3,542 fields scored ≥ 0.850 were corrected" is a
claim; "0.00%" on its own is not.

**Two readings are honest about being reconstructions.** The page says `0
quotation(s) measured from MODEL_CALL rows; 90 reconstructed from model calls
nested in other payloads`, because the `TracingLLMClient` wrap at the composition
root is a Wave 8 line item (§5.3). The cost is correct either way — it is read
from the same `ModelCall` records `enrichment/pipeline` already serialises — but a
figure that is part measurement and part reconstruction should say which parts.

---

## 11. What Wave 8 needs

Wave 8 is the last: golden sets, the eval runner, the CI gate, the
correction-to-golden loop, the demo, the README, and **the holdout run** — the one
honest measurement the project gets, at $1.89 of the $1.974955 remaining.

### 11.1 Ready and waiting

| # | Seam | State |
|---|---|---|
| 1 | **`correction`** | Migrated. Carries `agent_value`, `agent_confidence` and `match_tier` *as they stood before the correction overwrote them* — which is exactly what plan.md Prompt 39's correction-to-golden loop needs, and none of it is recoverable later |
| 2 | **`compute_dashboard`** | `eval/run_eval.py` should report spec §10.2 **through** `telemetry.metrics.compute_dashboard` over the holdout run's events rather than recomputing them, so the CI gate and the dashboard cannot disagree about what the confidently-wrong rate is. `Dashboard` is a frozen dataclass tree of `Decimal`s and ints and serialises to a baseline JSON with no translation layer |
| 3 | **The confidently-wrong CI gate (spec §10.4)** | Computable two ways that must agree: `SELECT ... WHERE alert_type = 'CONFIDENTLY_WRONG'`, or `AlertService.scan_corrections`, which is idempotent and therefore safe over a replayed stream |
| 4 | **The trace** | `quote_event` is the full §10.1 schema and the audit test is the thing that keeps it honest. A holdout run traced through the composition-root wrap gives §10.2 measured rather than reconstructed cost |
| 5 | **The demo** | `make ui-corpus` populates a database with all 90 quotations in 8 seconds for $0.00, and `make serve` puts the five pages in front of it. The §8(b) demonstration — two drug names typed into a form, and a quotation that had exhausted its round budget becomes an accepted offer — is the demo |

### 11.2 Do these first, and in this order

1. **The `state_builder` fix in §9.** It is small, two tests invert when it lands,
   and until it does a whole class of reviewer action fails to close the loop.
2. **The `TracingLLMClient` wrap at the composition root.** Three lines. It turns
   `cost_per_quote` from a reconstruction into a measurement, and the holdout run
   is the one run where that distinction is worth having.
3. **`RISK_EVAL` from `pipeline.assess_quote` and `_reevaluate_risk`.** The
   metric already prefers it and falls back; the fallback branches become dead
   and can be deleted. One test line must be removed when it lands, and it names
   itself.
4. **Absorb the executor's four `_persist_*` writers into `EventEmitter`.** Now
   safe to do in a wave with no migration in it.

### 11.3 Carried forward and still binding

- **Every new model module must be listed in `MODEL_MODULES`.** Two more this
  wave. A missing entry does not error; it emits an empty migration.
- **A revision id must be ≤ 32 characters.** `0008_trace_correction_alert` is 26.
- **`decision/__init__.py` and `orchestration/__init__.py` re-export nothing**,
  and neither started this wave either.
- **`SUPPLIER_NOT_APPROVED` starts firing on Levant Medical Trading Company once
  virtual time passes 2026-07-02.** The corpus run spans 5 virtual days from
  2026-01-05 and does not reach it; a demo that fast-forwards further will.
- **Never set `LLM__MODE=record` casually.** $0.084955 is what stands between here
  and the holdout run, and one extraction call is $0.063.
- **Two suites can now run at once** (§4). The 2h20m hang cannot recur, and
  neither can the silent cross-suite schema destruction that was actually
  happening.
