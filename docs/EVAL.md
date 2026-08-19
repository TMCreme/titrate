# Evaluation — running it, reading it, and when a baseline may move

Spec §10.4, plan.md Prompts 38 and 39. This is the document a future maintainer
reads before changing a number.

Everything here is **free and offline**. The harness replays committed fixtures,
proves it did four separate ways, and prints all four whether it passes or fails.
No command in this file can spend money and none of them needs a provider key.

---

## 1. The one command

```bash
docker compose up -d db
export DATABASE__URL='postgresql+psycopg://titrate:titrate@127.0.0.1:5433/titrate'
alembic upgrade head          # the pipeline half replays the whole train split
python -m eval.run_eval --check
```

`--check` exits **1** on a regression in a gated metric, **2** if the run could
not prove it was offline, and **0** otherwise. It is what CI runs and it is what
you should run before opening a pull request that touches extraction, matching,
confidence, risk, policy or the executor.

Useful variants:

| Command | What it does |
|---|---|
| `python -m eval.run_eval --no-database` | golden sets only — policy, extraction, conversations. No PostgreSQL, ~40s |
| `python -m eval.run_eval --golden-only` | as above plus matching, which needs the catalogue |
| `python -m eval.run_eval --limit 6` | first six cases of each set. **Fails against a full baseline, on purpose** — see §3 |
| `python -m eval.run_eval --split holdout` | the holdout. Read §6 before you type this |
| `python -m eval.run_eval --commit` | rewrite `eval/baselines/eval.json`, after asking. Read §4 first |
| `python -m eval.golden.build --check` | are the golden sets still what the fixtures produce? |
| `python -m eval.append_golden` | what the correction-to-golden queue holds. Writes nothing |

---

## 2. What the run is made of

Four golden sets and one pipeline replay.

```
eval/golden/
  extraction/cases.json        90 train documents + the manifest's ground truth
  extraction/corrections.json  reviewer corrections — §5, and the only set that grows
  matching/cases.json          318 distinct extracted lines + the catalogue key each means
  policy/cases.json            all 256 combinations of the eight decisive flags
  conversations/               the seven frozen multi-round traces
```

The pipeline half runs `scripts/run_corpus.py` — the same composition the project
ships, imported rather than reimplemented — over the train split, then computes
all ten of spec §10.2's metrics **through `telemetry.metrics.compute_dashboard`**.
That indirection is deliberate: if the CI gate and `GET /metrics` each computed
the confidently-wrong rate their own way they could disagree, and the one that
disagreed would be believed.

Two numbers in the table answer the same question from opposite ends, and the
distinction is easy to lose:

- **`extraction f1 (golden)`** is measured against ground truth. It is the
  quality claim.
- **`field extraction accuracy (trace)`** is measured against *reviewer
  corrections* in the run's own event stream. On an autonomous run nobody
  reviewed anything, so it prints `—`. That is correct and must stay correct: a
  dashboard that printed `0.00%` there would make an unmeasured system
  indistinguishable from a perfect one.

---

## 3. Reading the delta table

```
metric                                         current      baseline         delta     status
---------------------------------------------------------------------------------------------
*extraction f1 (golden)                         89.86%        89.86%             0         OK
   90 of 90 golden documents re-extracted
*extraction hallucination rate                   5.26%         5.26%             0         OK
   1 invented of 19 truth-null cells
 escalation rate                                81.11%        81.11%             0       INFO
   73 of 90 quotations
*confidently-wrong rate                          0.00%         0.00%             0         OK
   0 of 3542 fields scored at or above auto_accept_min
---------------------------------------------------------------------------------------------
* gates the build. A regression or a lost measurement on one of these exits 1.
```

**The leading `*` is the whole gate.** A metric without one can move as far as it
likes and never fail a build. A metric with one fails on two things.

**The italic line under each row is the basis** — the denominator, in words.
`0.00%` on its own is not a claim; `0 of 3,542 fields scored at or above
auto_accept_min` is. Read the basis before you read the number, every time. A
rate whose denominator has quietly gone to single digits looks perfect.

### The six statuses

| Status | Meaning | Fails the build? |
|---|---|---|
| `OK` | moved by no more than the tolerance (default: not at all) | no |
| `IMPROVED` | moved in the metric's good direction | no |
| `REGRESSED` | moved in the metric's bad direction | **yes, if gated** |
| `NEW` | the baseline has never carried this key | no |
| `UNMEASURED` | the baseline has a number here and this run produced none | **yes, if gated** |
| `INFO` | the metric declares no direction — latency, tier shares, rule rates | no |

`UNMEASURED` is the one people are surprised by, and it is the most valuable row
in the table. A gate cannot watch a number that has stopped existing. If a
refactor makes the confidently-wrong rate uncomputable, the honest verdict is a
failed build, not a green one with a blank cell.

The same reasoning applies to the message at the end of a full run: *"N metric(s)
the baseline carries were NOT produced by this run"*. On a deliberately partial
run (`--limit`, `--no-database`, `--golden-only`) that is expected and reported.
On a full run it fails.

### Direction, not sign

Every metric declares which way is better. A hallucination rate going *up* and an
f1 going *up* are both a positive delta and only one of them is bad. Do not read
the sign; read the status.

### Tolerance is zero by default, and that is not fussiness

The harness replays fixtures. A replayed run that produces a different number has
had something change underneath it, and "it only moved by 0.1%" is a statement
about the size of the change, not about whether one happened. The two wall-clock
latency metrics carry their own allowance and are ungated, because latency on a
laptop with a cold page cache is not a property of the agent.

`--limit N` scores the first N cases of each set against a baseline measured over
all of them, so it *will* report deltas. Those deltas are a difference in sample
rather than a regression, the run says so in as many words — and it still exits
1, because a flag that can silence a gate is a flag someone will reach for on the
day it matters.

---

## 4. When updating a baseline is legitimate, and when it is not

This is the section the gate exists for. Everything else is plumbing.

A baseline is not a record of what the code does. It is **the number every later
change is judged against**, and the only thing standing between this project and
a slow, invisible decline in quality where each individual step was defensible.
`--commit` asks before it writes, and the question it asks is the one worth
answering out loud:

> A baseline should move only for a deliberate, documented improvement — never to
> make a regression go away.

### It is legitimate when you can say all four of these

1. **You changed something on purpose, and you can name it.** A new extraction
   prompt, a re-recorded fixture, a fourth tier threshold, a corrected ground
   truth. "The number moved and I do not know why" is never a reason to commit a
   baseline; it is a reason to find out why.
2. **You know which direction each gated metric moved, and you expected it.**
   `IMPROVED` on the metric you were working on and `OK` everywhere else is the
   shape of a deliberate improvement. `IMPROVED` on one gated metric and
   `REGRESSED` on another is a **trade**, and a trade needs a sentence in the
   commit message saying what was bought and what was sold. It is still allowed —
   this project has made that trade before — but it is not allowed silently.
3. **The commit message says it.** Not the PR description, not a Slack message:
   the commit, beside the new numbers, because that is what someone bisecting in
   a year will read. Name the old value, the new value and the cause.
4. **The fixtures move in the same commit as the code that produced them.**
   `plan.md`'s recording discipline, and it is what stops a baseline describing a
   corpus that no longer exists.

### It is not legitimate when any of these is true

- **The build went red and you want it green.** This is the whole failure mode.
  A regression made to disappear by rewriting the number it regressed against has
  not been fixed; it has been ratified, and the next person inherits it as the
  expected behaviour.
- **You do not know what changed.** An unexplained move in a *replayed* run is
  the most alarming thing this harness can produce, because a replay is supposed
  to be deterministic. Something changed underneath it. Find out what.
- **The move is in the wrong direction and the story is "the old number was too
  optimistic".** Sometimes that is even true. It is still a different commit from
  the one that lowers the bar: fix the measurement first, with the old bar in
  place, and let the number move for a reason you can point at.
- **A gated metric became `UNMEASURED`.** Committing that writes a `null` into
  the baseline and permanently disables the gate for that metric. Nothing will
  ever fail on it again and nothing will tell you.
- **You are committing a `--limit` or `--no-database` run.** It writes a baseline
  with holes in it, and the holes then read as "expected".
- **The split is `holdout`.** The harness refuses; see §6.

### The mechanical guards

`--commit` refuses outright, before asking, when the run has regressions in it,
when the offline proof did not hold, or when the split is the holdout. Those
three are not warnings. Everything else in this section is a judgement call, and
judgement is what the section is for.

---

## 5. The correction-to-golden loop

Spec §9.3's fifth step: *the correction is appended to the golden eval set as a
new case, and the next CI run scores against it.* This is what "iterate on real
production data" means once it is mechanical rather than aspirational.

```
reviewer corrects a field in /review/{task}
  → correction row written, with what the agent had believed
  → the loop re-enters; the review task becomes RESOLVED
  → python -m eval.append_golden --write
  → eval/golden/extraction/corrections.json gains one case
  → every later run scores against it
```

### Running the drain

```bash
python -m eval.append_golden                 # report the queue; write nothing
python -m eval.append_golden --include-open  # and say what is being held back, and why
python -m eval.append_golden --write         # append, then READ THE DIFF
```

The queue is not a table. It is:

```
correction JOIN review_task ON review_task.status = 'RESOLVED'
  minus whatever corrections.json already holds, by content hash
```

which makes the drain idempotent and makes plan.md's guard structural rather than
remembered: **a correction under a task that is still `PENDING` is invisible to
it.** That guard is the point. A reviewer who corrects a price, then discovers the
quotation is still incomplete, then corrects the price *again* has produced two
values and only one of them is true — and freezing the first as ground truth
would poison every future run, quietly, for ever. `DISMISSED` tasks stay
invisible permanently: a dismissal is a reviewer declining to stand behind the
task.

Two corrections to the same cell that arrive in the same drain are collapsed to
the later one, and the case records the hash of the one it replaced in
`supersedes`, so the file says what happened rather than holding both.

### Why `corrections.json` and not `cases.json`

`eval/golden/extraction/cases.json` is **generated**: `python -m eval.golden.build`
rebuilds it from `fixtures/quotes/manifest.json`, and a test asserts the committed
file is byte-identical to what the builder produces. A correction appended into it
would be deleted by the next regeneration — silently, with the regeneration
looking correct. Corrections live beside it in a file the builder never touches.

### What a case carries

The document, the cell, the corrected value — and then the part that makes the
set worth having, which is **where the agent went wrong**:

| Field | Why it is there |
|---|---|
| `agent_value` | what the extractor produced. `null` means it produced nothing, which is a different failure from producing the wrong thing |
| `agent_confidence` | the score the field carried *at extraction*, captured before the correction overwrote it. Not recoverable afterwards |
| `match_tier` | which tier of the cascade resolved the line. Grouping corrections by tier is the only evidence that tier 4's money buys anything |
| `failure` | `MISSED` / `WRONG` / `HALLUCINATED`, derived from the pair of values |
| `confidently_wrong` | the field was at or above `auto_accept_min` and a human still had to fix it. Spec §10.3's alert 2, as a property of the case |

Read the diff before committing it. A correction case is a claim that a human was
right, and the drain has no way to check that.

---

## 6. The holdout

Thirty quotations, extracted once, in Wave 8, after tuning was complete. The
results are in [`HOLDOUT.md`](HOLDOUT.md) and `eval/baselines/holdout.json`.

**That file is a record, not a gate.** Nothing may be tuned against it and no
baseline may be committed from it — `eval/score_extraction.ensure_committable`
refuses, and `run_eval --commit --split holdout` stops before it asks. There is
no second copy and no budget for a retry: the recording ledger closed at
$9.984555 of a $10.00 ceiling.

`python -m eval.run_eval --split holdout` is free and may be run as often as you
like — it replays what was recorded. It reports the spec §10.2 metrics as **NEW**
rather than comparing them against the train baseline, because a different corpus
is not a regression. The golden sets stay comparable, since they are train-seeded
whatever the split is.

---

## 7. Running it in CI

`.github/workflows/eval.yml` runs the harness's own tests and then the gate, on
every pull request and every push to `main`. It brings up PostgreSQL, runs
`alembic upgrade head`, and executes:

```
pytest tests/eval -q -rs        # the gate's own tests, first
python -m eval.run_eval --check # the gate
python -m eval.append_golden --include-open   # report the queue; never --write
```

It is a sibling workflow to `ci.yml` rather than a job inside it, because
`ci.yml` is owned by the wave integrator. If you would rather have one workflow,
the change is to append this to `ci.yml`'s `jobs:` and delete `eval.yml`:

```yaml
  eval:
    needs: check                 # after the suite, per plan.md Prompt 39 item 3
    runs-on: ubuntu-latest
    services: { postgres: *the-same-service-block }
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.12", cache: pip }
      - run: pip install -e ".[dev]"
      - run: alembic upgrade head
      - run: python -m eval.run_eval --check
```

The gate never runs with `--write` and never runs with `LLM__MODE=record`. CI has
no provider secret configured, deliberately rather than by omission, and the run
prints its own proof of that: the resolved mode, whether the provider SDK was
imported at all, how many socket connections were blocked, and whether the
lifetime ledger moved by a cent.

---

## 8. When the gate fires

In order, and stop at the first one that answers the question.

1. **Read the basis, not the number.** A denominator that changed means the run
   measured a different thing, not that the agent got worse.
2. **Check the offline proof.** Exit code 2, or a non-zero "connections blocked",
   or a ledger that moved: the numbers are not trustworthy and nothing else in
   the output matters yet.
3. **Check whether the fixtures moved.** `python -m eval.golden.build --check`
   reports any golden set that no longer matches the fixtures it was seeded from.
   `git log --oneline -- fixtures/` is the other half of that question.
4. **Reproduce it small.** `--no-database --limit 6` runs in seconds and tells you
   whether the regression is in extraction or downstream of it.
5. **Only then consider the baseline**, against §4, in writing.
