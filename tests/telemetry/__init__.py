"""Tests for the trace layer (spec §10.1-§10.3).

This package carried an ``ensure_full_quote_event_columns`` helper while the six
``quote_event`` columns spec §10.1 adds had no migration — AGENT_CONTRACT §6
forbids a build agent from authoring one, so the tests applied the ``ADD COLUMN``
themselves. Migration ``0008_trace_correction_alert`` landed those columns, the
``correction`` and ``alert`` tables and the partial index, so the helper became a
no-op and was deleted rather than left to rot into a lie about the schema.
"""

from __future__ import annotations
