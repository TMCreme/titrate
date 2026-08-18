"""Merge semantics (spec §4.6, plan.md Prompt 28) — written before the implementation.

AGENT_CONTRACT §7 marks this module test-first, and the reason is the whole point
of spec §4.6: **the no-overwrite rule is what makes the `misunderstands` and
`contradictory` personas detectable rather than silently corrupting state.** A
merge that quietly took the reply's word for everything would still pass a
"fields end up populated" test while destroying the evidence a human needs.

Two assertions carry more weight than the rest and are worth naming up front:

*   **Progress is measured against what was asked for, not against activity.** A
    reply that supplies three fields nobody requested has made no progress. Get
    this wrong and spec §4.3 rule 5 never fires: the `evasive_on_price` persona
    burns the full round budget while the loop looks busy.
*   **An identical value is not an event.** Re-sending the price we already hold
    must produce no fill, no contradiction, and no change — which is also what
    makes the merge idempotent, and idempotence is what makes a re-ingested reply
    (a retry, a redelivered email) safe.

Hand-built objects only: no fixtures, no database, no mocks (AGENT_CONTRACT §7).
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
import pathlib
from decimal import Decimal
from typing import Any

import pytest

from titrate.decision.agent_types import Escalate, EscalationReason
from titrate.decision.merge import Contradiction, MergeResult, merge_reply
from titrate.domain.schemas import DosageForm, ExtractedLine, Incoterm, QuoteDocument

# ------------------------------------------------------------------------- builders


def line(line_no: int | None = 1, **fields: Any) -> ExtractedLine:
    return ExtractedLine(line_no=line_no, **fields)


def doc(*lines: ExtractedLine, **document_fields: Any) -> QuoteDocument:
    return QuoteDocument(lines=list(lines), **document_fields)


#: The line as it stands after extraction: identified, priced, but silent about
#: shelf life and lead time — the shape the chase loop actually runs against.
def partial_line(line_no: int = 1) -> ExtractedLine:
    return line(
        line_no,
        product_text="Amoxicillin 500mg Capsules",
        inn="amoxicillin",
        strength_value=Decimal("500"),
        strength_unit="mg",
        dosage_form=DosageForm.CAPSULE,
        pack_size=100,
        quantity=5000,
        unit_price=Decimal("2.5000"),
        currency="USD",
        incoterm=Incoterm.CIF,
    )


# --------------------------------------------------------------- rule 1: nulls fill


def test_a_null_field_is_filled_from_the_reply() -> None:
    existing = doc(partial_line())
    incoming = doc(line(1, shelf_life_months=36))

    result = merge_reply(existing, incoming, {1: frozenset({"shelf_life_months"})})

    assert result.merged.lines[0].shelf_life_months == 36
    assert result.filled == {1: frozenset({"shelf_life_months"})}
    assert result.contradictions == ()


def test_several_nulls_fill_across_several_lines() -> None:
    existing = doc(partial_line(1), partial_line(2))
    incoming = doc(line(1, shelf_life_months=36), line(2, shelf_life_months=24, lead_time_days=45))

    result = merge_reply(
        existing,
        incoming,
        {1: frozenset({"shelf_life_months"}), 2: frozenset({"shelf_life_months"})},
    )

    assert result.merged.lines[0].shelf_life_months == 36
    assert result.merged.lines[1].shelf_life_months == 24
    assert result.merged.lines[1].lead_time_days == 45
    assert result.filled == {
        1: frozenset({"shelf_life_months"}),
        2: frozenset({"shelf_life_months", "lead_time_days"}),
    }
    assert result.made_progress is True
    assert dict(result.outstanding) == {}


def test_a_filled_field_leaves_the_rest_of_the_line_untouched() -> None:
    existing = doc(partial_line())
    incoming = doc(line(1, shelf_life_months=36))

    merged_line = merge_reply(
        existing, incoming, {1: frozenset({"shelf_life_months"})}
    ).merged.lines[0]

    assert merged_line.unit_price == Decimal("2.5000")
    assert merged_line.currency == "USD"
    assert merged_line.incoterm is Incoterm.CIF
    assert merged_line.inn == "amoxicillin"


def test_a_reply_that_states_nothing_for_a_field_does_not_null_it() -> None:
    """``None`` in the reply means "did not say", never "clear this"."""
    existing = doc(partial_line())
    incoming = doc(line(1, shelf_life_months=36, unit_price=None, currency=None))

    merged_line = merge_reply(
        existing, incoming, {1: frozenset({"shelf_life_months"})}
    ).merged.lines[0]

    assert merged_line.unit_price == Decimal("2.5000")
    assert merged_line.currency == "USD"


# --------------------------------------------- rule 2: no silent overwrite, no event


def test_an_identical_value_is_not_a_fill_and_not_a_contradiction() -> None:
    """The "no spurious event" case: repeating what we already hold changes nothing."""
    existing = doc(partial_line())
    incoming = doc(line(1, unit_price=Decimal("2.5000"), currency="USD"))

    result = merge_reply(existing, incoming, {1: frozenset({"shelf_life_months"})})

    assert result.filled == {}
    assert result.contradictions == ()
    assert result.merged == existing
    assert result.made_progress is False
    assert dict(result.outstanding) == {1: frozenset({"shelf_life_months"})}


def test_numeric_equality_is_not_a_contradiction() -> None:
    """``2.50`` and ``2.5000`` are the same price written two ways."""
    existing = doc(line(1, unit_price=Decimal("2.50"), quantity=5000))
    incoming = doc(line(1, unit_price=Decimal("2.5"), quantity=5000))

    result = merge_reply(existing, incoming, {})

    assert result.contradictions == ()
    assert result.filled == {}


def test_case_differences_in_text_are_not_a_contradiction() -> None:
    existing = doc(line(1, inn="Amoxicillin", strength_unit="MG"))
    incoming = doc(line(1, inn="amoxicillin", strength_unit="mg"))

    result = merge_reply(existing, incoming, {})

    assert result.contradictions == ()
    assert result.merged.lines[0].inn == "Amoxicillin"


# ------------------------------------------------------ rule 3: contradictions surface


def test_a_contradicting_value_records_both_and_does_not_overwrite() -> None:
    """The `contradictory` persona: a price revised mid-thread."""
    existing = doc(partial_line())
    incoming = doc(line(1, unit_price=Decimal("2.3500"), shelf_life_months=36))

    result = merge_reply(existing, incoming, {1: frozenset({"shelf_life_months"})})

    assert result.merged.lines[0].unit_price == Decimal("2.5000")
    assert result.contradictions == (
        Contradiction(
            line_no=1,
            field="unit_price",
            existing=Decimal("2.5000"),
            incoming=Decimal("2.3500"),
        ),
    )
    # The rest of the reply still merges: a contradiction is a flag, not a veto.
    assert result.merged.lines[0].shelf_life_months == 36
    assert result.filled == {1: frozenset({"shelf_life_months"})}


def test_a_contradiction_marks_the_line_for_escalation() -> None:
    existing = doc(partial_line(1), partial_line(2))
    incoming = doc(line(2, unit_price=Decimal("9.9900")))

    result = merge_reply(existing, incoming, {})

    assert result.has_contradictions is True
    assert result.lines_to_escalate == frozenset({2})

    escalation = result.escalation()
    assert isinstance(escalation, Escalate)
    assert escalation.reason is EscalationReason.CONTRADICTORY_VALUE
    assert escalation.detail["contradictions"] == (
        {"line_no": 2, "field": "unit_price", "existing": "2.5000", "incoming": "9.9900"},
    )


def test_no_contradictions_means_no_escalation() -> None:
    existing = doc(partial_line())
    incoming = doc(line(1, shelf_life_months=36))

    result = merge_reply(existing, incoming, {1: frozenset({"shelf_life_months"})})

    assert result.has_contradictions is False
    assert result.lines_to_escalate == frozenset()
    assert result.escalation() is None


def test_a_contradiction_never_lands_on_an_outstanding_field() -> None:
    """An outstanding field is ``None`` by definition, so it has nothing to contradict."""
    existing = doc(partial_line())
    incoming = doc(line(1, unit_price=Decimal("2.3500"), shelf_life_months=36))
    outstanding = {1: frozenset({"shelf_life_months"})}

    result = merge_reply(existing, incoming, outstanding)

    contradicted = {(c.line_no, c.field) for c in result.contradictions}
    assert not contradicted & {(1, field) for field in outstanding[1]}


def test_an_unknown_dosage_form_is_populated_and_so_contradicts() -> None:
    """``UNKNOWN`` is a value we read, not an absence — spec §3.3 keeps them distinct.

    ``state_builder._outstanding_fields`` tests ``is None`` too, so treating
    ``UNKNOWN`` as filled here keeps merge and chase agreeing about what is missing.
    """
    existing = doc(line(1, dosage_form=DosageForm.UNKNOWN))
    incoming = doc(line(1, dosage_form=DosageForm.TABLET))

    result = merge_reply(existing, incoming, {})

    assert result.merged.lines[0].dosage_form is DosageForm.UNKNOWN
    assert [c.field for c in result.contradictions] == ["dosage_form"]


def test_contradictions_are_emitted_in_a_deterministic_order() -> None:
    existing = doc(partial_line(1), partial_line(2))
    incoming = doc(
        line(2, unit_price=Decimal("1.0000"), quantity=10),
        line(1, currency="EUR", unit_price=Decimal("3.0000")),
    )

    result = merge_reply(existing, incoming, {})

    assert [(c.line_no, c.field) for c in result.contradictions] == [
        (1, "currency"),
        (1, "unit_price"),
        (2, "quantity"),
        (2, "unit_price"),
    ]


# ------------------------------------- rules 4 and 5: progress is measured, not assumed


def test_an_unrequested_field_fills_without_counting_as_progress() -> None:
    """The `misunderstands` persona: asked for shelf life, answered with a lead time."""
    existing = doc(partial_line())
    incoming = doc(line(1, lead_time_days=21))
    outstanding = {1: frozenset({"shelf_life_months"})}

    result = merge_reply(existing, incoming, outstanding)

    assert result.merged.lines[0].lead_time_days == 21  # the value is kept
    assert result.filled == {1: frozenset({"lead_time_days"})}  # and recorded
    assert result.made_progress is False  # and is not progress
    assert dict(result.outstanding) == {1: frozenset({"shelf_life_months"})}


def test_a_reply_on_a_line_nobody_asked_about_is_not_progress() -> None:
    existing = doc(partial_line(1), line(2, product_text="Ibuprofen 200mg"))
    incoming = doc(line(2, shelf_life_months=24))
    outstanding = {1: frozenset({"shelf_life_months"})}

    result = merge_reply(existing, incoming, outstanding)

    assert result.merged.lines[1].shelf_life_months == 24
    assert result.made_progress is False
    assert dict(result.outstanding) == {1: frozenset({"shelf_life_months"})}


def test_filling_one_of_two_outstanding_fields_counts_as_progress() -> None:
    """The `partial` persona: a strict subset is still forward motion."""
    existing = doc(partial_line())
    incoming = doc(line(1, shelf_life_months=36))
    outstanding = {1: frozenset({"shelf_life_months", "lead_time_days"})}

    result = merge_reply(existing, incoming, outstanding)

    assert result.made_progress is True
    assert dict(result.outstanding) == {1: frozenset({"lead_time_days"})}


def test_everything_outstanding_filled_empties_the_map() -> None:
    existing = doc(partial_line())
    incoming = doc(line(1, shelf_life_months=36, lead_time_days=14))

    result = merge_reply(
        existing, incoming, {1: frozenset({"shelf_life_months", "lead_time_days"})}
    )

    assert result.made_progress is True
    assert dict(result.outstanding) == {}


def test_a_contradiction_alone_is_not_progress() -> None:
    """The `evasive_on_price` failure mode: plenty of words, nothing asked for."""
    existing = doc(partial_line())
    incoming = doc(line(1, unit_price=Decimal("2.7500")))

    result = merge_reply(existing, incoming, {1: frozenset({"shelf_life_months"})})

    assert result.made_progress is False
    assert dict(result.outstanding) == {1: frozenset({"shelf_life_months"})}
    assert result.has_contradictions is True


def test_the_outstanding_map_never_grows() -> None:
    existing = doc(partial_line())
    incoming = doc(line(1, lead_time_days=21, unit_price=Decimal("9.0000")))
    outstanding = {1: frozenset({"shelf_life_months"})}

    result = merge_reply(existing, incoming, outstanding)

    for line_no, fields in result.outstanding.items():
        assert fields <= outstanding[line_no]


def test_a_line_absent_from_the_outstanding_map_is_never_added_to_it() -> None:
    existing = doc(partial_line(1), line(2))
    incoming = doc(line(1, shelf_life_months=36))

    result = merge_reply(existing, incoming, {1: frozenset({"shelf_life_months"})})

    assert 2 not in result.outstanding


# ----------------------------------------------------------------- the empty reply


def test_an_empty_reply_is_no_progress_and_leaves_outstanding_unchanged() -> None:
    existing = doc(partial_line())
    outstanding = {1: frozenset({"shelf_life_months", "lead_time_days"})}

    result = merge_reply(existing, doc(), outstanding)

    assert result.made_progress is False
    assert result.filled == {}
    assert result.contradictions == ()
    assert result.merged == existing
    assert dict(result.outstanding) == dict(outstanding)


def test_a_reply_line_stating_nothing_at_all_is_no_progress() -> None:
    existing = doc(partial_line())
    outstanding = {1: frozenset({"shelf_life_months"})}

    result = merge_reply(existing, doc(line(1)), outstanding)

    assert result.made_progress is False
    assert result.filled == {}
    assert dict(result.outstanding) == dict(outstanding)


def test_an_empty_existing_document_merges_to_itself() -> None:
    result = merge_reply(doc(), doc(line(1, unit_price=Decimal("1.0000"))), {})

    assert result.merged.lines == []
    assert result.made_progress is False
    assert result.unmatched_lines == (1,)


# -------------------------------------------------------------------- idempotence


def test_merging_the_same_reply_twice_changes_nothing_the_second_time() -> None:
    existing = doc(partial_line())
    incoming = doc(line(1, shelf_life_months=36, lead_time_days=21))
    outstanding = {1: frozenset({"shelf_life_months"})}

    once = merge_reply(existing, incoming, outstanding)
    twice = merge_reply(once.merged, incoming, once.outstanding)

    assert twice.merged == once.merged
    assert twice.filled == {}
    assert twice.contradictions == ()
    assert twice.made_progress is False
    assert dict(twice.outstanding) == dict(once.outstanding)


def test_a_contradicting_reply_is_idempotent_too() -> None:
    """Re-ingesting a revised price re-raises the same flag and still overwrites nothing."""
    existing = doc(partial_line())
    incoming = doc(line(1, unit_price=Decimal("2.3500")))

    once = merge_reply(existing, incoming, {})
    twice = merge_reply(once.merged, incoming, once.outstanding)

    assert twice.merged == once.merged
    assert twice.contradictions == once.contradictions


# --------------------------------------------------------------- document-level fields


def test_a_null_document_currency_is_filled_from_the_reply() -> None:
    result = merge_reply(doc(partial_line()), doc(currency="USD"), {})

    assert result.merged.currency == "USD"
    assert result.document_filled == frozenset({"currency"})
    assert result.made_progress is False  # document fields are never outstanding


def test_a_contradicting_document_currency_is_recorded_and_not_overwritten() -> None:
    existing = doc(partial_line(), currency="USD", quote_ref="Q-1")
    result = merge_reply(existing, doc(currency="EUR"), {})

    assert result.merged.currency == "USD"
    assert result.contradictions == (
        Contradiction(line_no=None, field="currency", existing="USD", incoming="EUR"),
    )
    assert result.lines_to_escalate == frozenset()  # nothing line-scoped to escalate
    assert result.has_contradictions is True


def test_document_contradictions_come_before_line_contradictions() -> None:
    existing = doc(partial_line(), currency="USD")
    incoming = doc(line(1, unit_price=Decimal("4.0000")), currency="EUR")

    result = merge_reply(existing, incoming, {})

    assert [(c.line_no, c.field) for c in result.contradictions] == [
        (None, "currency"),
        (1, "unit_price"),
    ]


# ------------------------------------------------------------- lines that do not match


def test_a_reply_line_with_no_counterpart_is_reported_not_invented() -> None:
    """A supplier cannot add a commercial line by replying to a chase.

    An unquoted line has been through no extraction scoring, no catalogue match and
    no risk evaluation, so appending it here would smuggle a line past every check
    the pipeline exists to run. It is reported instead.
    """
    existing = doc(partial_line(1))
    incoming = doc(line(7, product_text="Paracetamol 500mg", unit_price=Decimal("0.1000")))

    result = merge_reply(existing, incoming, {1: frozenset({"shelf_life_months"})})

    assert [line_.line_no for line_ in result.merged.lines] == [1]
    assert result.unmatched_lines == (7,)
    assert result.made_progress is False


def test_a_reply_line_without_a_line_number_is_unmatched() -> None:
    existing = doc(partial_line(1))
    result = merge_reply(existing, doc(line(None, shelf_life_months=36)), {})

    assert result.unmatched_lines == (None,)
    assert result.merged.lines[0].shelf_life_months is None


def test_unmatched_lines_are_reported_in_reply_order() -> None:
    existing = doc(partial_line(1))
    incoming = doc(line(9), line(None), line(4))

    assert merge_reply(existing, incoming, {}).unmatched_lines == (9, None, 4)


# --------------------------------------------------------------------- argument checks


def test_a_duplicate_line_number_in_the_existing_document_raises() -> None:
    with pytest.raises(ValueError, match="line_no 1"):
        merge_reply(doc(line(1), line(1)), doc(), {})


def test_a_duplicate_line_number_in_the_reply_raises() -> None:
    with pytest.raises(ValueError, match="line_no 1"):
        merge_reply(doc(line(1)), doc(line(1), line(1)), {})


def test_an_unknown_outstanding_field_name_raises() -> None:
    with pytest.raises(ValueError, match="colour"):
        merge_reply(doc(line(1)), doc(), {1: frozenset({"colour"})})


def test_an_outstanding_line_that_does_not_exist_raises() -> None:
    with pytest.raises(ValueError, match="line 4"):
        merge_reply(doc(line(1)), doc(), {4: frozenset({"unit_price"})})


def test_an_outstanding_entry_with_no_fields_is_dropped_not_rejected() -> None:
    result = merge_reply(doc(partial_line()), doc(), {1: frozenset()})

    assert dict(result.outstanding) == {}


def test_a_bare_string_of_field_names_is_rejected() -> None:
    with pytest.raises(TypeError):
        merge_reply(doc(line(1)), doc(), {1: "unit_price"})  # type: ignore[dict-item]


# ------------------------------------------------------------- purity and immutability


def test_neither_input_document_is_mutated() -> None:
    existing = doc(partial_line(), currency=None)
    before = existing.model_dump()
    incoming = doc(line(1, shelf_life_months=36, unit_price=Decimal("9.0000")), currency="EUR")

    merge_reply(existing, incoming, {1: frozenset({"shelf_life_months"})})

    assert existing.model_dump() == before


def test_the_merged_document_shares_no_line_object_with_its_inputs() -> None:
    """``ExtractedLine`` is mutable, so a shared object would let one caller edit two docs."""
    existing = doc(partial_line())
    incoming = doc(line(1, shelf_life_months=36))

    merged = merge_reply(existing, incoming, {1: frozenset({"shelf_life_months"})}).merged

    assert merged.lines[0] is not existing.lines[0]
    assert merged.lines[0] is not incoming.lines[0]


def test_the_reply_source_spans_do_not_travel_into_the_merged_line() -> None:
    """A span is an offset into one document; a merged line has no single source text."""
    existing = doc(line(1, unit_price=Decimal("2.5000"), source_spans={"unit_price": (10, 16)}))
    incoming = doc(line(1, shelf_life_months=36, source_spans={"shelf_life_months": (4, 6)}))

    merged = merge_reply(existing, incoming, {1: frozenset({"shelf_life_months"})}).merged

    assert merged.lines[0].source_spans == {"unit_price": (10, 16)}


def test_the_result_is_frozen_and_its_mappings_are_read_only() -> None:
    result = merge_reply(doc(partial_line()), doc(line(1, shelf_life_months=36)), {})

    assert dataclasses.is_dataclass(MergeResult)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.made_progress = True  # type: ignore[misc]
    with pytest.raises(TypeError):
        result.outstanding[1] = frozenset()  # type: ignore[index]
    with pytest.raises(TypeError):
        result.filled[1] = frozenset()  # type: ignore[index]


def test_the_module_imports_nothing_impure() -> None:
    """AGENT_CONTRACT §1: ``decision/`` sees ``domain.schemas``, ``domain.normalise``, stdlib.

    ``scripts/check_layering.py`` enforces this across the package; asserting it
    here as well means the failure names *this* module when it happens.
    """
    source = pathlib.Path(inspect.getfile(merge_reply)).read_text(encoding="utf-8")
    imported = {
        node.module or ""
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.ImportFrom)
    } | {
        alias.name
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    titrate_imports = {name for name in imported if name.startswith("titrate")}
    assert titrate_imports <= {
        "titrate.decision.agent_types",
        "titrate.domain.schemas",
        "titrate.domain.normalise",
    }


def test_merge_reply_takes_no_clock_session_or_settings() -> None:
    parameters = set(inspect.signature(merge_reply).parameters)
    assert parameters == {"existing", "incoming", "outstanding"}
