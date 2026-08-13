# titrate — Parallel Build Plan

`plan.md` sequences 41 codegen prompts for one developer working alone. This file re-cuts the same work into **nine waves of parallel agents**, preserving every dependency edge in `plan.md` §Part 5 while running independent work concurrently.

One `Workflow` call per wave. Each wave ends with an **integrator** agent that owns the shared files (`pyproject.toml`, `Makefile`, `conftest.py`, CI, migrations), reconciles `HANDOFF:` lines from the wave's agents, and runs the full suite. The orchestrator commits after each green wave, so every wave is a revertable checkpoint.

Read [`AGENT_CONTRACT.md`](AGENT_CONTRACT.md) for the frozen seam signatures, file-ownership protocol, and the three places this build deviates from `spec.md` (package name, `temperature` → `effort`, embeddings provider).

## Wave table

| Wave | Agents | Covers (plan.md prompts) | Parallelism rationale |
|---|---|---|---|
| **0 · Foundations** | 4 | 01–06 | Skeleton is serial; LLM stack and DB layer are disjoint once config + clock exist |
| **1 · Domain** | 4 | 07, 08, 21 | Models, pure schemas, and pure agent/risk types share nothing |
| **2 · Seed & core purity** | 5 | 09, 10, 11, 22 | Seeding, repositories, corpus generator, and the policy function are independent given Wave 1 |
| **3 · Ingest & extract** | 4 | 12, 13, 14, 15 | Ingestion, extraction, repair, and the accuracy scorer pipeline cleanly |
| **4 · Match & risk** | 5 | 16, 17, 18, 19, 20 | Cascade tiers, confidence, and the risk engine touch disjoint packages |
| **5 · Agent core & simulation** | 4 | 23, 24, 25, 26 | State builder, personas, conversation replay, executor ACCEPT path |
| **6 · The loop** | 5 | 27, 28, 29, 30, 31 | Drafting, merge, remaining branches, scheduler — then the serialising end-to-end run |
| **7 · Human loop & telemetry** | 6 | 32–37 | Review UI and telemetry are fully disjoint packages |
| **8 · Eval & ship** | 5 | 38–41 | Golden sets, eval runner, CI gate, demo, README, deploy |

Total ≈ 42 agents across nine sequential workflows.

## Hard serialisation points

Three places where parallelism is *not* safe, per `plan.md` §Part 5:

1. **Alembic migrations.** One migration per wave, authored by that wave's integrator only. Parallel `--autogenerate` produces two heads.
2. **Prompt 31 (end-to-end run).** Depends on everything before it and exists specifically to surface contract mismatches. It runs alone at the end of Wave 6, and the wave budgets time for the fallout rather than treating it as wiring.
3. **The holdout split.** Fixed in Wave 2 by the corpus generator and never regenerated. A checksum test fails the build on accidental regeneration.

## Checkpoints

`plan.md` names four stop-and-assess points. They map to wave boundaries:

- **After Wave 3** — extraction baseline exists. Decide whether to improve prompts or accept and document. Do not drift into open-ended tuning.
- **After Wave 2** — `select_action` is done and exhaustively tested. This is the project's core claim; do not proceed on thin tests.
- **After Wave 6** — the system runs autonomously end to end. A defensible place to stop and write up if time runs short.
- **After Wave 7** — the one-day UI cap. If the interface has eaten more than that, freeze it.

## Cut order under pressure

Per `spec.md` §11, unchanged: `verbose` and `misunderstands` personas → embedding tier → advisory risk rules → metrics dashboard styling → approval editing.

**Never cut:** the policy tests, the correction write-back, the confidently-wrong alert, or the README.
