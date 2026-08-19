"""Layer 6 — the trace layer. Seam I8, spec §10.

The trace itself is two modules, and the split between them is the split
between writing and reading (``metrics.py`` and ``alerts.py`` — plan.md Prompts
36 and 37 — read what these two write):

* :mod:`titrate.telemetry.events` — the typed emitter. One function per
  ``quote_event`` type, each taking a validated payload, so no call site
  anywhere in ``src/`` ever assembles a free-form event dict.
* :mod:`titrate.telemetry.trace` — :class:`~titrate.telemetry.trace.TraceReader`,
  the ordered event stream for one quotation, plus the scope and the
  :class:`~titrate.infra.llm.base.LLMClient` decorator that make principle P4 —
  *every model call is traced before it returns* — a structural property rather
  than a convention.

**This package re-exports nothing.** ``decision/__init__.py`` and
``orchestration/__init__.py`` do not either, for reasons WAVE_6_REPORT §1.1
records; the reason here is narrower and just as binding — importing
``titrate.telemetry`` would otherwise drag SQLAlchemy and the ORM into the
import closure of anything that only wanted a payload class. Callers import the
module they want by its full path.
"""
