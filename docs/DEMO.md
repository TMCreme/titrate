# The demo

`scripts/demo.py` is the artefact a reviewer actually experiences: one command,
one seeded world, one narrated timeline on virtual time, **$0.00**, about two
seconds of wall clock for five days of simulated supplier correspondence.

It is spec §14's recording — *quote in → chase drafted → approved → partial reply
→ merge → escalation → correction → resolution* — and plan.md Prompt 40 item 1's
arc. Read [§4](#4-the-three-threads-and-what-each-one-stands-for) before you
record anything: plan.md's arc asks one supplier for three behaviours that no
supplier in this project can have at once, so the demo runs it as three real
threads and says at every point which beat it is standing in for. Nothing is
staged.

---

## 1. Running it locally

```bash
# 1. PostgreSQL. Published on 5433, not 5432 — see docker-compose.yml.
docker compose up -d db

# 2. Point at it and bring the schema to head (0008).
export DATABASE__URL='postgresql+psycopg://titrate:titrate@127.0.0.1:5433/titrate'
.venv/bin/alembic upgrade head

# 3. The demo.
.venv/bin/python scripts/demo.py
```

That is the whole of it. There is no seeding step — the demo seeds the
catalogue, the price history and the twelve suppliers itself, inside the same
transaction — and there is no `LLM__MODE` to set: the demo builds a replay-only
client whatever the environment says.

Useful flags:

| flag | what it does |
|---|---|
| *(none)* | all three threads, the whole arc. **This is what to record.** |
| `--scenario partial` | thread 1 alone — the closest *single* arc to plan.md's |
| `--scenario contradiction` | thread 2 alone — `CONTRADICTORY_VALUE` |
| `--scenario resolution` | thread 3 alone — the correction that reaches `ACCEPT` |
| `--commit` | keep the rows, so `make serve` can show them. Off by default. |

**By default the run leaves nothing behind.** The whole demo lives inside one
transaction that is rolled back on the way out — the executor's own commits
become `SAVEPOINT` releases inside it — which is what makes it repeatable
against a real database. `--commit` opts out.

### Two streams, and why

* **stdout is the timeline and is byte-identical between runs.** It carries
  virtual timestamps only.
* **stderr is everything that cannot be reproduced**: row ids, the URLs built
  from them, the wall-clock reading, and structlog's alert and warning lines.

So `python scripts/demo.py > timeline.txt` gives you a diffable transcript, and
`2> ids.txt` gives you the links. `tests/test_demo.py` diffs two runs' stdout and
separately asserts that no row id ever leaks into it.

---

## 2. What to watch for, beat by beat

The left column is virtual time. The middle column is a beat name from a closed
vocabulary (`Beat` in `scripts/demo.py`) — the tests assert on those names, not
on the sentences.

| beat | what is actually happening | what to notice |
|---|---|---|
| `QUOTE ARRIVED` | a file on disk becomes a `quote` row | the persona is on the supplier, seeded from the corpus manifest — the agent never sees it |
| `EXTRACTED` | Opus reads the document into `ExtractedLine`s | the dollar figure is what a **live** run would bill; this one replayed a committed fixture |
| `MATCHED` | the four-tier cascade resolves each line to a catalogue product | thread 1 uses three different tiers on one quotation: `fuzzy`, `exact` and `llm`. Tier is what caps a line's confidence for ever |
| `RISK` | the eight deterministic rules run | zero findings at intake on all three threads: the interesting ones arrive with the *reply* |
| `DECISION CHASE` | `select_action` — a pure function | no model is asked what to do. The outstanding set is the null fields, nothing else |
| `DRAFT QUEUED` | Sonnet writes the chase; it lands in `approval_task` as `PENDING` | **nothing has been sent.** The subject and body are real recorded prose |
| `APPROVED` | a person approves it, and only then can it leave | `OutboundMessage` refuses to construct for a task that is not `APPROVED` |
| `CHASE SENT` | the one transport in the project | `delivered=False`: there is no supplier channel, so the message is logged. The simulated supplier is asked at the next wake — and only about an **approved** draft |
| `CLOCK ADVANCED` | `advance_to` the next scheduled wake | 48 hours in well under a millisecond. The last step of a thread is `+24h`, capped at the run's deadline |
| `SUPPLIER REPLIED` | the persona answers | it read what was asked out of the chase **prose**. Seam I7 forbids handing it the outstanding-field list |
| `MERGE PROGRESS` | spec §4.6 | progress is measured against what was *asked for*. On thread 1's first reply the supplier restates a value it had already given and that is **not** counted |
| `CONTRADICTION` | a populated field disagrees | neither value is overwritten. Both are kept and the line is escalated |
| `CHASED AGAIN` | round 2 | thread 1 only. This is the beat the `partial` persona exists to produce |
| `ESCALATED` | the quotation becomes a human's | thread 2 escalates **twice in one wake** for two different reasons, and the first is `contradictory_value` |
| `CORRECTION` | a real `POST /review/<task>/correct` | through the same endpoint a browser posts to: routing, form parsing, write-back, rescoring, re-evaluation and loop re-entry included |
| `ALERT` | spec §10.3 alert 2 | fires live on thread 2: the agent scored `unit_price` at 0.950 and a reviewer changed it |
| `LOOP RE-ENTERED` / `LOOP HELD` | spec §9.3's fifth step | thread 3 re-enters and the agent chooses `ACCEPT`; threads 1 and 2 are held, each for a stated reason |
| `OFFERS WRITTEN` | two `offer` rows | the commercial fact. A status change alone would not be one |
| `DIVERGENCE` | this thread cannot produce a beat plan.md names | the reason, in place. Read these |

### The three moments worth pausing on in a recording

1. **Thread 1, second reply.** The supplier finally names a price — CHF 31.36 —
   and the deterministic risk engine stops the quotation, because the price is
   above the trailing band for that catalogue product *and* in a currency the
   quotation never mentioned. No model was involved in that decision.
2. **Thread 2, the merge.** `we hold 0.1919, the reply says 0.2034`. The agent
   does not choose. Both numbers go in front of a person, and the
   `CONFIDENTLY_WRONG` alert fires the moment that person picks one.
3. **Thread 3, the end.** Two drug names typed into a form turn a quotation that
   had exhausted its round budget into two accepted offers at the prices the
   supplier had quoted all along.

---

## 3. Which URL shows which part

The demo prints the exact links on **stderr**, under each thread. To browse
them, run with `--commit` and start the server:

```bash
.venv/bin/python scripts/demo.py --commit 2> demo-ids.txt
make serve            # http://127.0.0.1:8000
```

| URL | what it shows | which beat |
|---|---|---|
| `/review` | the queue: open review tasks, newest first on the **virtual** clock, filterable by `?reason_code=` | every `ESCALATED` |
| `/review/{task_id}` | the three-pane working view — source document with each field's span highlighted, the editable field table, the risk findings and the whole agent trace | what the reviewer read before `CORRECTION` |
| `/approvals` | drafted chases awaiting a human | `DRAFT QUEUED` |
| `/approvals/{task_id}` | one draft, with the body a reviewer may edit before approving | `APPROVED` |
| `/metrics?window=all` | spec §10.2's ten metrics over the events this run wrote | the cost, round and escalation figures |
| `/alerts` | spec §10.3's alert rows | `ALERT` on thread 2 |
| `/health` | liveness | — |

One filter worth typing during a recording:

* `/review?reason_code=contradictory_value` — thread 2's task on its own.

Thread 3's task is deliberately **not** in the queue any more: the queue lists
open (`PENDING`) tasks, and the correction resolved it. That absence is the
demonstration. Its quotation is `ACCEPTED` with two `offer` rows.

For a fuller queue than three quotations, `make ui-corpus` puts the **whole
90-quote train split** into the database in about eight seconds for $0.00, and
`make serve` puts the five pages in front of it. Both write to the same
database, so a demo run after `ui-corpus` adds its three quotations to those
ninety rather than replacing them — which is fine, but the queue is then 79 rows
deep and the demo's threads are easiest to find by the ids it printed.

---

## 4. The three threads, and what each one stands for

plan.md Prompt 40 asks for one supplier that

1. answers only part of what it was asked, so the agent chases again;
2. then revises a price it had already quoted, so the agent escalates
   `CONTRADICTORY_VALUE`; and
3. is finally unstuck by a reviewer correction that re-enters the loop and
   reaches `ACCEPT`.

**No supplier in this project can do all three.** The reasons are structural, not
accidental, and the full argument is in the header of `scripts/demo.py`. In
short:

* **(1) and (2) are different rows of the persona table.** `simulation/personas.py`
  gives `partial` `fields_per_round=1` and `contradicts=False`; `contradictory`
  gets `contradicts=True` and `fields_per_round=None`, so it answers everything
  at once and leaves no second chase to make. `supplier.persona` is one
  CHECK-constrained column and revising a price is the only thing `contradicts`
  does.
* **(2) and (3) exclude each other in the risk layer.** A revised price becomes a
  blocking `PRICE_REVISED_MID_THREAD` finding. A correction clears it — and an
  evaluation that finds *nothing* writes no rows, so
  `state_builder._latest_risk_report` still reads the superseded finding and the
  loop is not handed back. That is the open seam WAVE_7_REPORT §9 documents, with
  its fix named. So a correction can only reach `ACCEPT` on a quotation that has
  **never** had a risk finding.
* **(3) additionally needs every line matched at tier `exact`**, because a line's
  confidence is the minimum of its match score and its required fields' scores,
  and a tier-`llm` match is worth 0.60 for ever. Across the 90-quote train split
  **exactly one** escalation satisfies all of that, and its supplier is `silent`.

Hence three threads:

| thread | quotation | supplier | persona | plan.md beats | ends |
|---|---|---|---|---|---|
| 1 `partial` | `train/quote_051.txt` | Nordwind Arzneimittel GmbH | `partial` | 1–6, 10 | `IN_REVIEW`, `PRICE_OUTSIDE_BAND` |
| 2 `contradiction` | `train/quote_111.pdf` | Amazonia Farmaceutica Ltda | `contradictory` | 7–8 | `IN_REVIEW`, `CONTRADICTORY_VALUE` then `RISK_BLOCKING` |
| 3 `resolution` | `train/quote_066.pdf` | Blue Nile Pharmaceutical Industries | `silent` | 9 | **`ACCEPTED`**, 2 offer rows |

All three are train-split quotations. **The holdout is never read**, and
`tests/test_demo.py` asserts it three ways.

### The divergences, stated

Each thread prints its own `DIVERGENCE` lines at the end of its timeline. They
are the honest half of this document and they are worth reading on the recording
rather than skipping:

* Thread 1 cannot produce beats 7–8 (its persona cannot revise a price), and its
  beat 9 is a **correct refusal** rather than a seam — the reviewer filled the
  missing field, and the price the supplier finally named is still outside the
  band, so the quotation is still a human's.
* Thread 2 cannot produce beats 5–6 (its persona answers everything at once),
  and its beat 9 **is** the open seam: the correction clears the last finding,
  the fresh evaluation is empty, an empty evaluation writes no rows, and the
  state builder therefore still reads the superseded one. The demo says so on
  the page.
* Thread 3 cannot produce beats 5–7 — its supplier never answers at all, which
  is why the round budget runs out.

---

## 5. What the demo costs, and how you can tell

```
lifetime ledger before $8.025045   after $8.025045   this run $0.000000
```

That line is printed at the end of every run and it is read off
`fixtures/llm/.ledger.json`, the persistent budget ledger, before and after.
Replay never touches the ledger, so a non-zero delta would mean something was
billed.

The demo cannot dispatch, and the guarantee is structural rather than a promise:

* the only client it builds is `ReplayLLMClient` — `llm.mode=replay` imports no
  provider SDK and opens no socket;
* the LLM client is passed explicitly into `ingest_and_extract`, so the pipeline
  cannot construct a recording one of its own (that mistake cost $0.2125 in Wave
  6 and is commented at the call site);
* the supplier is `SupplierSimulator(llm=None)`, whose every structural decision
  is a blake2b-seeded RNG over `(persona, seed, round_no)` — only wording would
  come from a model, and nothing that consumes a reply reads the wording;
* `tests/test_demo.py` replaces the constructors of `AnthropicLLMClient` and
  `RecordingLLMClient` with ones that raise, for the whole module.

The per-quotation dollar figures in the timeline are what a **live** run would
bill. A replayed fixture reports the price it was recorded at, which is the
honest thing for it to report and the reason the figures are worth showing.

---

## 6. Recording the three minutes (spec §14)

1. `docker compose up -d db && .venv/bin/alembic upgrade head`
2. Widen the terminal to at least 120 columns — the timeline's third column is
   prose and wraps badly below that.
3. `.venv/bin/python scripts/demo.py 2>/dev/null` for a clean screen, or leave
   stderr in if you want the alert visible as structlog emits it.
4. Pause on the three moments in §2. The whole run finishes in about two
   seconds, so the recording is you reading it, not you waiting for it.
5. Then `--commit`, `make serve`, and walk `/review` → a detail page →
   `/approvals` → `/alerts`, using the ids the run printed on stderr.

---

## 7. If it does not run

| symptom | cause | fix |
|---|---|---|
| `the demo database is missing correction, alert` | schema behind migration 0008 | `.venv/bin/alembic upgrade head` |
| `connection refused ... 5433` | the container is not up, or something else holds the port | `docker compose up -d db`; the port is `POSTGRES_PORT`, default 5433 |
| `ReplayMissError` | the corpus or a prompt changed under a committed fixture | do **not** set `LLM__MODE=record` to make it go away — that spends real money against the $10.00 ceiling. Find out what moved |
| `relation "approval_task" already exists` during `alembic upgrade` | a database where `run_corpus.py --commit` created the task tables outside Alembic before 0007 landed | run the demo against a fresh database, or drop and re-migrate that one |
| the timeline differs between two runs | a row id or a wall-clock reading reached stdout | `tests/test_demo.py::TestDeterminism` names which |
