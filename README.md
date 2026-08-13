# titrate

An autonomous agent for pharmaceutical supplier quote intake and follow-up.

See `docs/spec.md` for the specification, `docs/plan.md` for the build plan, and
`docs/AGENT_CONTRACT.md` for the frozen cross-cutting decisions. The full
engineering write-up is deliberately deferred to the end of the build (plan
Chunk L) so it can report measured results rather than intentions.

**Status: Wave 0 — foundations.** Configuration, the injected clock, the LLM and
embedding seams with record/replay, and the database and migration layer.
No domain model exists yet. `docs/WAVE_0_REPORT.md` records exactly what landed.

## Running it

```sh
docker compose up -d      # app on :8000, postgres on :5433, redis on :6379
make migrate              # alembic upgrade head
make test                 # pytest
make lint                 # ruff + the two architectural lint rules
make typecheck            # mypy
```

Postgres is published on **5433**, not 5432, because a natively installed
PostgreSQL commonly already holds 5432 and a published container port loses that
race silently. Override with `POSTGRES_PORT`.

## Two decisions worth stating up front

Both are places where this build knowingly diverges from what the specification
assumed, and both are the kind of thing that is dishonest to leave implicit.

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

## Determinism and cost

Every model call goes through `LLMClient` (`infra/llm/base.py`), and every
embedding call through `EmbeddingClient` (`infra/embeddings/base.py`). Both have
record and replay decorators, and **`llm.mode` defaults to `replay` everywhere** —
in `config/default.yaml`, in CI, and forced unconditionally in the test suite.
The suite cannot make a paid call: `build_llm_client` returns the replay client
before it looks at a provider or a key.
