# The holdout run

**plan.md Chunk L1. Run once, on 2026-08-19, before any tuning. Nothing in this
document may be tuned against and nothing was.**

Thirty quotations were held back at generation time in Wave 0 and never
extracted, never inspected, never scored. This is what happened when they were
finally put through the extractor, and it is the only measurement in this
project that is not, in some sense, a measurement of its own training data.

**Headline: the holdout scored slightly *better* than the train split, not
worse — and the most likely reason is a composition difference between the two
splits rather than anything the system does well.** §4 argues against the good
news at some length, because a held-out set that beats the training set is the
result that most deserves suspicion.

**Two things were not measured at all and are named here rather than
reported as zeroes:** four of the thirty quotations were never extracted, and
tier-4 adjudication was never asked a single question. Both are budget, not
findings. §2 and §5.

---

## 1. What was run, what it cost, and what stopped it

| | |
|---|---:|
| Ledger before | **$8.025045** |
| Ledger after | **$9.984555** |
| This run | **$1.959510** |
| Ceiling | $10.000000 |
| Headroom left | **$0.015445** |

```
purpose            model              calls   this run
--------------------------------------------------------
extraction         claude-opus-5         26  $1.881765
extraction_repair  claude-opus-5          1  $0.077745
adjudication       —                      0  $0.000000
--------------------------------------------------------
                                        27  $1.959510
```

Command, run exactly once:

```
LLM__MODE not required — the recorder is constructed explicitly
python scripts/record_holdout.py --split holdout
```

Everything after it was free and replays: `python -m eval.score_extraction
--split holdout --allow-partial`, `python -m eval.score_matching --split
holdout --stop-after embedding`, and `python -m eval.run_eval --split holdout`,
which reports `lifetime ledger $9.984555 -> $9.984555 (moved $0.000000)`.

### 1.1 The dry count, done before anything was dispatched

AGENT_CONTRACT §3.1 reserved **$1.89** for this run: 30 quotes × the measured
train mean of $0.063. That reserve was wrong, and the reason is worth writing
down because it is the same mistake in a smaller denomination that §3.1 already
records once.

**Extraction cost is dominated by output tokens, and output tokens scale with
line count — not with quote count.** The holdout carries **120 lines over 30
quotes (4.00 per quote)**; the train split carries **321 over 90 (3.57)**. A
per-*quote* reserve computed on the train split therefore under-funds the
holdout by 12%.

A cost model was fitted to the 90 committed train fixtures before the run:

```
prompt_tokens     = 2760.8 + 0.47521 x prompt characters
completion_tokens =  156.9 + 412.0   x lines
```

It reproduced the train split's actual extraction spend to four decimal places
($5.600700 predicted, $5.600570 actual, total residual −$0.000470), and on all
90 train quotes the model emitted exactly the ground-truth line count. Applied
to the holdout it gave:

| Projection, made before spending | |
|---|---:|
| (a) extraction only, 30 quotes / 120 lines | **$2.001170** |
| (b) tier-4 adjudication, ~42 calls at the measured $0.006425 | **~$0.273** |
| (a) + (b), the full pipeline | **~$2.274** |
| Actually available | **$1.974955** |

**Extraction alone missed by $0.026 — about half of one quote. The full
pipeline missed by $0.30.** Neither fitted, and no amount of ordering was going
to change that.

The tier-4 figure is a measurement, not a guess: the free three-tier cascade was
run over the holdout's ground-truth product text and left 38 of 120 lines (31.7%)
unresolved, against 84 of 321 (26.2%) on train, and train's committed baseline
records 94 adjudication calls costing $0.603910.

### 1.2 The decision, and the priority order it followed

The task's priority order was: extraction accuracy first and never sacrificed;
the free matching tiers second; tier-4 adjudication last, and honestly absent if
it does not fit.

1. **Extraction was funded to the ceiling.** It is the number spec §10.2 leads
   with and the only one this corpus was built to produce.
2. **Tiers 1–3 were run** — they cost nothing and carry most of the cascade
   story (§5).
3. **Tier 4 was never asked.** The 40 lines the cheap tiers could not resolve
   are reported as *unresolved-at-tier-4*, never as tier `NONE`. `NONE` is a
   verdict a model reached; these lines had no model consulted about them, and
   printing `NONE` there would be the exact failure spec §10.3 exists to
   instrument.

**Nothing was tuned.** No threshold, no prompt, no config value, no model, no
effort setting was changed at any point before or during this run. `git status`
over `config/`, `src/` and `eval/` is clean apart from the artefacts this run
produced.

### 1.3 The order quotes were dispatched in, and the bias that introduces

`scripts/record_holdout.py` dispatches **most expensive first**, checking the
live ledger before each quote and skipping any whose predicted cost plus a
$0.011 margin would pass $10.00. The rule exists so that a shortfall is paid for
in the fewest possible lines: the per-field accuracy that leads spec §10.2 is
line-weighted, so dropping four one-line quotes costs 4 of 120 lines where
dropping four six-line quotes would have cost 24.

**That is a cost-driven choice and it is not unbiased, so here is the direction
and the size of it.** On the train split, one-line quotes score *below* the
rest — aggregate precision 0.885 against 0.918 — so dropping the cheapest quotes
flatters the result rather than depressing it. The size: removing two one-line
quotes from the train split moves its aggregate precision by **+0.0003** and its
recall by **+0.0004**, i.e. under one twentieth of a percentage point. At four
quotes and 116 of 120 lines the holdout effect is the same order. It does not
account for the holdout's +0.62pp precision advantage, but it is real and it
points the same way, so it is stated rather than netted out.

### 1.4 The guard, and the fact that it stopped the run rather than the reverse

The ceiling was never raised and `BudgetExceeded` was never worked around. Two
independent conditions had to hold before each quote was dispatched:

1. `spent + predicted_cost + $0.011 <= $10.00`, using the fitted model and the
   ledger re-read from disk before every quote — so prediction errors do not
   compound across the run;
2. `spent + estimate_cost("extraction") <= $10.00`, the exact condition
   `BudgetedLLMClient` applies a moment later, pre-checked so the run skips
   cleanly instead of unwinding out of an exception.

The margin is $0.011 because that is the **largest single-quote residual the
fitted model showed anywhere on the train split** ($0.010070). The run ended by
hitting condition 1 four times in a row:

```
27. holdout/quote_096.txt   SKIPPED — $9.984555 + $0.036125 + $0.011 = $10.031680 > $10.00
28. holdout/quote_034.pdf   SKIPPED — $9.984555 + $0.035000 + $0.011 = $10.030555 > $10.00
29. holdout/quote_013.txt   SKIPPED — $9.984555 + $0.034985 + $0.011 = $10.030540 > $10.00
30. holdout/quote_043.pdf   SKIPPED — $9.984555 + $0.034730 + $0.011 = $10.030285 > $10.00
```

**Note that the plan was 28 quotes and the run delivered 26.** One quote,
`quote_103.txt`, cost $0.142710 against a predicted $0.066720 because its
extraction failed validation, was repaired, and failed again (§4.4). That single
$0.076 overrun is what the last two quotes were spent on. The guard absorbed it
without a breach, which is the whole reason it reads the ledger rather than a
running total.

---

## 2. What was not measured

| Not measured | Why | Consequence |
|---|---|---|
| `quote_096.txt`, `quote_034.pdf`, `quote_013.txt`, `quote_043.pdf` | budget exhausted at $9.984555 of $10.00 | **26 of 30 quotes, 116 of 120 lines.** All four are one-line quotes, so 96.7% of lines were measured |
| Tier-4 adjudication, on every holdout line | ~$0.273 and $0.015445 was left | **40 of 116 lines are unresolved-at-tier-4.** Their true tier is unknown |
| The end-to-end §10.2 dashboard | needs tier-4 fixtures the holdout does not have | `run_eval --split holdout` completes **4 of 30** quotations; the other 26 stop at a tier-4 replay miss. Those four quotations' metrics are in §6 and should not be read as a corpus result |
| Consensus, drafting, simulation on the holdout | no fixtures, no budget | not attempted, not estimated |

None of these is reported as a zero anywhere in `eval/baselines/holdout.json`.

---

## 3. Extraction — the headline table

`python -m eval.score_extraction --split holdout --allow-partial`, over 26
quotes and 116 lines.

```
field              present  exact  wrong missed  exact%   miss%   null halluc halluc%
-------------------------------------------------------------------------------------
product_text           116     60     56      0  51.72%   0.00%      0      0       —
inn                    115     22     46     47  19.13%  40.87%      1      0   0.00%
strength_value         115    115      0      0 100.00%   0.00%      1      0   0.00%
strength_unit          115    115      0      0 100.00%   0.00%      1      0   0.00%
dosage_form            114    114      0      0 100.00%   0.00%      2      0   0.00%
pack_size              116    116      0      0 100.00%   0.00%      0      0       —
quantity               116    116      0      0 100.00%   0.00%      0      0       —
unit_price             116    116      0      0 100.00%   0.00%      0      0       —
currency               112    112      0      0 100.00%   0.00%      4      0   0.00%
incoterm               116    116      0      0 100.00%   0.00%      0      0       —
lead_time_days         116    115      1      0  99.14%   0.00%      0      0       —
shelf_life_months      116    116      0      0 100.00%   0.00%      0      0       —

split                holdout
quotes scored        26
lines                truth 116, predicted 116, aligned 116, spurious 0, missed 0
line precision       100.00%
line recall          100.00%
precision            92.29%   (1233 correct of 1336 asserted)
recall               89.15%   (1233 correct of 1383 stated)
f1                   90.70%
hallucination rate   0.00%   (0 invented of 9 truth-null cells)
```

---

## 4. Train versus holdout — the number that says whether anything generalised

### 4.1 Overall

| metric | train (90q / 321 lines) | holdout (26q / 116 lines) | delta |
|---|---:|---:|---:|
| precision | 91.67% | **92.29%** | **+0.62pp** |
| recall | 88.13% | **89.15%** | **+1.02pp** |
| f1 | 89.86% | **90.70%** | **+0.83pp** |
| hallucination rate | 5.26% (1 of 19) | **0.00%** (0 of 9) | −5.26pp |
| line precision | 99.69% | **100.00%** | +0.31pp |
| line recall | 99.69% | **100.00%** | +0.31pp |

### 4.2 Per field

| field | train exact% | holdout exact% | delta | train miss% | holdout miss% |
|---|---:|---:|---:|---:|---:|
| product_text | 47.19% | 51.72% | +4.54pp | 0.00% | 0.00% |
| **inn** | **13.84%** | **19.13%** | **+5.29pp** | **46.86%** | **40.87%** |
| strength_value | 100.00% | 100.00% | 0 | 0.00% | 0.00% |
| strength_unit | 100.00% | 100.00% | 0 | 0.00% | 0.00% |
| dosage_form | 100.00% | 100.00% | 0 | 0.00% | 0.00% |
| pack_size | 100.00% | 100.00% | 0 | 0.00% | 0.00% |
| quantity | 100.00% | 100.00% | 0 | 0.00% | 0.00% |
| unit_price | 100.00% | 100.00% | 0 | 0.00% | 0.00% |
| currency | 100.00% | 100.00% | 0 | 0.00% | 0.00% |
| incoterm | 100.00% | 100.00% | 0 | 0.00% | 0.00% |
| **lead_time_days** | **100.00%** | **99.14%** | **−0.86pp** | 0.00% | 0.00% |
| shelf_life_months | 100.00% | 100.00% | 0 | 0.00% | 0.00% |

**Ten of the twelve fields are 100% exact on both splits and the entire
train/holdout gap lives in two of them: `product_text` and `inn`.** That is not
a surprise and it is not really an accuracy result: `product_text` is scored
against the string *as written on the page* while the extractor returns a
tidied form, and `inn` is a field the extractor is being asked to *infer* rather
than to read. Both are working as designed and scoring as designed; the numbers
below say what they actually measure.

### 4.3 Why the holdout beat the train split — the argument against the good news

**The splits are not composed the same way, and the difference is in exactly the
variable that drives `inn`.** The generator varies how each line names its
product, and the 90/30 split was random over quotes rather than stratified over
naming styles:

| naming style | train lines | holdout lines |
|---|---:|---:|
| abbreviation | 83 (25.9%) | 40 (33.3%) |
| brand | 77 (24.0%) | **17 (14.2%)** |
| inn | 74 (23.1%) | 31 (25.8%) |
| misspelling | 87 (27.1%) | 32 (26.7%) |

`inn` recovery by naming style, measured on both splits over aligned lines:

| naming style | train missed | holdout missed |
|---|---:|---:|
| abbreviation | 75 of 83 (90.4%) | 31 of 39 (79.5%) |
| **brand** | **42 of 76 (55.3%)** | **3 of 17 (17.6%)** |
| inn | 8 of 74 (10.8%) | 5 of 30 (16.7%) |
| misspelling | 24 of 87 (27.6%) | 8 of 30 (26.7%) |

**Brand names are the extractor's worst case for `inn` after abbreviations, and
the holdout has 14.2% of them against the train split's 24.0%.** That single
composition difference is enough to move the `inn` miss rate by roughly the
observed amount, and `inn` accounts for 93 of the holdout's 150 incorrect cells (47 missed, 46 wrong).

Three further reasons to discount the improvement:

- **The hallucination rate is 0 of 9, not 0 of 900.** Nine truth-null cells is
  not a sample. Train's 5.26% is one invented value out of nineteen. Neither
  number supports a claim in either direction, and the honest reading is that
  the extractor invented one value in 28 truth-null cells across both splits
  combined.
- **The four unmeasured quotes are the four cheapest**, and cheap means
  one-line, and one-line quotes score below average on train (§1.3). Worth about
  +0.03pp, so it does not explain the gap, but it points the same way.
- **The sample is a third of the size.** 116 lines against 321.

**The defensible conclusion is not "it generalises better" but "it generalises,
and the difference from the training split is within what the splits'
composition explains."** Ten of twelve fields are exactly 100% on both. The two
that are not are the two the system already knows it is weak on, and the
holdout confirms the weakness at the same order of magnitude rather than
revealing a new one.

### 4.4 The two things that went wrong, and only showed up here

**`quote_103.txt` — extraction failed validation, was repaired, and failed
again.** Train had one repair in 90 quotes and it succeeded. The holdout's one
repair in 26 did not. The quote cost **$0.142710** against a predicted $0.066720
— 2.1× a normal quote — and it is the direct reason two further quotes went
unextracted.

The failure is narrow and the extracted commerce is entirely correct: all four
lines came back with the right product text, price, quantity, lead time, shelf
life and incoterm, and the quote scores normally. What is missing is
`line_no` — `None` on all four lines, before and after the repair. A structural
field the schema requires, on a document whose values were read perfectly.

**`quote_038.pdf` line `NALO/HYD` — `lead_time_days` read as 14 where the truth
is 90.** This is the only wrong scalar value in 1,336 asserted cells across the
entire holdout, and the only field outside `product_text`/`inn` that is not
100% on both splits. It is one cell and it should not be over-read, but it is
the first lead-time error the project has recorded and it is on an abbreviated
product line in a multi-line PDF.

**Neither is fixed here.** Both are written down for L2 to work on **against the
train split**, which is where tuning belongs.

---

## 5. The cascade — tiers 1 to 3, with an honest hole where tier 4 should be

`python -m eval.score_matching --split holdout --stop-after embedding`. Free:
truncation is by *omitting* the tier, so no model call was possible.

```
tier           lines    share  scored  correct  accuracy
--------------------------------------------------------
exact             74   63.79%      74       74   100.00%
fuzzy              1    0.86%       1        1   100.00%
embedding          1    0.86%       1        0     0.00%
llm                0    0.00%       0        0         —      <- NEVER ASKED
none              40   34.48%      40        1     2.50%      <- unresolved-at-tier-4
--------------------------------------------------------
total            116  100.00%     116       76    65.52%

model-free lines   75 of 116 (64.66%)   [tiers EXACT + FUZZY]
model calls        none — the cascade resolved this split for free
```

Like for like, the train split with the same truncation:

| tier | train (321 lines) | holdout (116 lines) |
|---|---:|---:|
| exact | 214 (66.67%) | 74 (63.79%) |
| fuzzy | 8 (2.49%) | 1 (0.86%) |
| embedding | 1 (0.31%) | 1 (0.86%) |
| **unresolved-at-tier-4** | **98 (30.53%)** | **40 (34.48%)** |
| model-free share | 69.16% | **64.66%** |
| accuracy over resolved+unresolved | 70.00% | 65.52% |

**The 4-point difference in the tier-4 share is explained by the same
composition difference as §4.3, and this time the explanation is nearly
complete.** The full grid — tier reached against how the line named its
product — is the most useful table this run produced:

```
train (321 lines)                        holdout (116 lines)
style           exact fuzzy embed none   style           exact fuzzy embed none
abbreviation        0     2     0   81   abbreviation        1     0     1   37
brand              59     1     1   15   brand              15     0     0    2
inn                72     0     0    2   inn                29     0     0    1
misspelling        82     5     0    0   misspelling        29     1     0    0
```

**Abbreviations are the cascade's entire tier-4 workload and essentially nothing
else is** — 97.6% of them on train, 94.9% on the holdout. The holdout has 33.3%
abbreviated lines against the train split's 25.9%, and its unresolved share is
correspondingly higher. Per naming style the two splits behave the same, which
is the real generalisation result for the cascade.

**The second row is the one worth arguing about: misspellings never reach tier 4
on either split, and it is not the fuzzy matcher that saves them.** 111 of the
117 misspelled lines across both splits resolve at **tier 1, exact**. The
extractor silently normalises `furosemyde` to something tier 1 can match, so a
deliberately corrupted product name costs the same as a clean one — zero. The
fuzzy tier picks up six. Tier 4 is asked about none of them.

That is the deterministic matcher beating a model call 117 times, but the credit
belongs to the extraction step rather than to the matcher, and the distinction
matters: it means the cheapest tier's coverage depends on a model's normalising
behaviour, and would fall over if that behaviour changed.

### 5.1 What the missing tier 4 costs this measurement

On train, tier 4 resolved 79 of the 98 lines that reached it, at 98.7%
accuracy, leaving 19 truly unmatched. If the holdout's 40 behaved the same way,
roughly 32 would have resolved and the split's matching accuracy would land near
**93%** rather than the 65.52% printed above. **That number is a projection from
train and is deliberately not written into `eval/baselines/holdout.json`.** The
measured holdout figure is 65.52% with 40 lines unasked, and that is what the
baseline records.

The single embedding-tier line on the holdout resolved **wrongly** (0 of 1),
where train's single embedding line resolved correctly (1 of 1). Two lines
across two splits is not evidence about the embedding tier; it is recorded so
that a later run has the prior.

---

## 6. `run_eval --split holdout` — golden sets pass, the pipeline does not run

```
golden sets
  policy          256/256 cases agree with the exported matrix
  extraction      90/90 documents re-extracted
  matching        300/318 distinct extracted lines resolved correctly
  conversations   7/7 frozen traces reproduced

pipeline
  4/30 holdout quotations, 36 events, 1.40s
  outcomes {'ACCEPTED': 3, 'IN_REVIEW': 1}
  skipped 26: no extraction fixture: replay miss: no fixture for hash 852a95b0...
              with purpose 'adjudication'

offline proof
  llm.mode                    replay
  provider SDK imported       no
  connections blocked         0
  lifetime ledger             $9.984555 -> $9.984555 (moved $0.000000)
```

All seven gated golden-set metrics are unchanged and `OK` — they are train-seeded
and a holdout run does not touch them. **The pipeline completed 4 of 30
quotations**: the other 26 have at least one line that reaches tier 4, and in
replay mode there is no adjudication fixture to serve, so `run_corpus` skips the
quote. (The message says "no extraction fixture" and names an *adjudication*
hash — the label is wrong and is a HANDOFF, not a finding.)

The §10.2 dashboard over those four quotations reads escalation rate 25.00%,
mean rounds 1.5000, cost per quote $0.056214, p50/p95 latency 40ms/71ms,
abandonment 0.00%, confidently-wrong 0.00% over 135 scored fields.
**Four quotations is not a corpus and none of those numbers should be quoted as
a holdout result.** They are in `run_eval`'s output because it printed them; they
are not in `eval/baselines/holdout.json`.

---

## 7. Cost per quote, measured on data the system had never seen

| | train (90q / 321 lines) | holdout (26q / 116 lines) | holdout vs train |
|---|---:|---:|---:|
| lines per quote | 3.57 | 4.00 | +12% |
| extraction, **per quote** | $0.062229 | **$0.072376** | **+16%** |
| extraction + repair, per quote | $0.062785 | $0.075366 | +20% |
| extraction, **per line** | $0.017447 | **$0.016222** | **−7%** |
| extraction + repair, per line | $0.017603 | $0.016892 | −4% |

**Per quote the two splits differ by 16%; per line they differ by 7%, in the
opposite direction.** Cost per *quote* is not a property of this system; cost
per *line* very nearly is. Any capacity planning that uses $0.063/quote —
including AGENT_CONTRACT §3.1's own reserve, which is exactly what came up short
in §1.1 — is using the wrong denominator.

The per-line figure being *lower* on the holdout is the fixed per-call
overhead — roughly 2,760 prompt tokens of system prompt and schema — amortised
over 4.00 lines instead of 3.57.

---

## 8. For L2, and only for L2 — things worth changing, changed against train

Written down rather than acted on, because plan.md L1 says tuning comes after
and against the training split. **None of these was applied.**

1. `line_no` is required by the extraction schema and the model omitted it on
   all four lines of one quote, twice, while getting every commercial value
   right. Either the prompt should say what `line_no` is, or the validator
   should synthesise it from ordinal position rather than spending a repair call
   on it. The repair cost $0.077745 and did not fix it.
2. `inn` misses 40.87% of the time and 79.5% of that is abbreviated product
   names. The extractor is being asked to expand `TRAS` to `trastuzumab` with no
   catalogue in the prompt. The catalogue is right there in tier 1.
3. `product_text` is scored against the verbatim page string and the extractor
   returns a normalised one, so its 51.72% is mostly a scoring definition rather
   than an error. Either score it normalised or stop reporting it as accuracy.
4. Budget per **line**, not per quote (§7).
5. The `--split holdout` skip message in `scripts/run_corpus.py` says "no
   extraction fixture" when the missing fixture is an adjudication one.

---

## 9. The artefacts

| Path | What |
|---|---|
| `fixtures/llm/extraction/` | 26 new holdout fixtures; the directory now holds 116 files (90 train + 26 holdout) |
| `fixtures/llm/extraction_repair/` | 1 new fixture, `quote_103.txt`'s failed repair |
| `eval/predictions/holdout.json` | the 26 extracted `QuoteDocument`s |
| `eval/baselines/holdout.json` | every number in this document, machine-readable |
| `scripts/record_holdout.py` | the run, its guard, and its `--dry-run` projection |

**`eval/baselines/holdout.json` is a record, not a gate.** No CI check reads it;
`eval/run_eval.py` gates against `eval/baselines/eval.json`, which is measured
over the train split. `eval.score_extraction.ensure_committable` still refuses
`--commit` on the holdout and this file was not written through it. Its first
key is a `note` saying so, because the failure mode this whole split exists to
prevent is somebody optimising against these numbers.
