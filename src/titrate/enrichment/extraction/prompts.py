"""The two prompts, and the pure functions that build them.

**Everything here is a pure function of the document.** No clock, no session, no
randomness, no timestamps. That is what lets a recorded fixture be replayed: the
request hash is taken over ``(system, user, schema name, effort, model)``
(:mod:`titrate.infra.llm.hashing`), so a prompt that varied by so much as a
rendering date would miss its own fixture on the next run and either fail the
suite or spend money again.

The system prompt has one job beyond describing the task: **make absence
reportable.** A model asked to fill in a form will fill in the form — and a
plausible shelf life invented for a line that never stated one is invisible
downstream, because it looks exactly like a real one. Everything the agent does
with a quote hangs off which fields are missing (spec §3.5, §4.6), and every
confidence number in Wave 4 (spec §7.3) is computed from the provenance the model
reports here. If the model guesses and says ``verbatim``, both are lies, and no
amount of code below can detect it. So the instruction is stated plainly, with
the reason, in the one place the model is deciding what to write.

The prompts deliberately do **not** ask the model to double-check its own work or
to narrate its reasoning. Both cost output tokens at ``claude-opus-5`` rates and
the current model already self-verifies; the check that matters here is
:mod:`titrate.enrichment.extraction.validation`, which is code and is free.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:  # pragma: no cover - typing only
    from titrate.enrichment.extraction.schema import RawExtraction
    from titrate.enrichment.extraction.validation import ValidationIssue

__all__ = [
    "REPAIR_SYSTEM_PROMPT",
    "SYSTEM_PROMPT",
    "build_extraction_prompt",
    "build_repair_prompt",
    "render_invalid_output",
]


SYSTEM_PROMPT: Final = """\
You read supplier quotations for pharmaceutical products and return their \
contents as structured data.

Extract only what the document literally says. You are transcribing, not \
interpreting: if the page does not state a value, the field is null. Do not \
supply a value because it is typical, because another line has it, because the \
supplier's other products carry it, or because the field looks incomplete \
without it. An absent field is a fact this system acts on — it is what the buyer \
asks the supplier for next — and a plausible value put in its place is \
indistinguishable from a real one, so it is never discovered.

For every field you fill in, add a provenance entry saying how you got it:

- verbatim - the value is on the page exactly as you report it.
- normalised - the page states this value, written differently: '35,000' \
reported as 35000, 'Tabs' reported as 'Tabs' is verbatim but '12 weeks' \
reported as 84 days is normalised.
- inferred - you worked it out from something other than a direct statement of \
this field.

Report provenance honestly, including when it is 'inferred'. These labels are \
scored: they decide how much a downstream reader trusts each number, and a value \
labelled 'verbatim' is treated as certain.

Copy the supplier's own wording. Misspelled and abbreviated product names are \
resolved later against a catalogue, so 'Paracetomol' stays 'Paracetomol' and \
'AMOX/CLAV' stays 'AMOX/CLAV'. Do not translate a brand name into its active \
ingredient. Leave dosage form, incoterm and pack size in the words the document \
uses; code maps them afterwards.

Numbers are copied digit for digit, with no rounding and no arithmetic. Prices \
and strengths are strings so that '0.6388' survives exactly. A price that looks \
too high or too low for the product is still the price the supplier quoted.

Return one entry in 'lines' per quoted line item, in the order they appear. Rows \
that are not line items - totals, subtotals, headers, notes - are not lines."""


REPAIR_SYSTEM_PROMPT: Final = """\
You are correcting a structured extraction of a supplier quotation that failed \
validation.

You are given the source document, the extraction that was produced from it, and \
the specific problems found in that extraction. Return a corrected extraction of \
the whole document.

Fix only what the problems name, plus anything you can see is wrong by reading \
the document. Every rule from a first-pass extraction still holds, and the \
strongest one holds hardest here: a field the document does not state stays \
null. Do not resolve a problem by inventing the missing value — if a line has a \
price and the document names no currency anywhere, the currency is null and the \
line stays as it is. It is better to return the same value again with an honest \
provenance than to satisfy a check with a value that was never on the page.

Provenance rules are unchanged: verbatim for values on the page as reported, \
normalised for values the page states in different words, inferred for anything \
you worked out."""


# Headers a supplier email carries that identify who sent it and when. Rendered
# in this fixed order — a dict's insertion order would make the prompt, and
# therefore the fixture hash, depend on how the parser happened to walk them.
_HEADER_ORDER: Final[tuple[str, ...]] = ("from", "to", "subject", "date")


def build_extraction_prompt(
    document_text: str,
    *,
    source_type: str | None = None,
    page_count: int | None = None,
    headers: Mapping[str, str] | None = None,
) -> str:
    """The user turn for a first-pass extraction.

    ``headers`` are rendered above the body because an email's ``From:`` is often
    the only place the supplier is named — the body of a reply may be two lines
    long. Only the four headers in :data:`_HEADER_ORDER` are included, and always
    in that order: the prompt is hashed, so an unstable rendering would strand
    its own fixture.
    """
    parts: list[str] = []
    provenance: list[str] = []
    if source_type:
        provenance.append(f"source: {source_type}")
    if page_count is not None:
        provenance.append(f"pages: {page_count}")
    if provenance:
        parts.append(f"[{', '.join(provenance)}]")

    rendered_headers = _render_headers(headers)
    if rendered_headers:
        parts.append(rendered_headers)

    parts.append("--- BEGIN DOCUMENT ---")
    parts.append(document_text)
    parts.append("--- END DOCUMENT ---")
    parts.append("Extract this quotation.")
    return "\n".join(parts)


def _render_headers(headers: Mapping[str, str] | None) -> str:
    if not headers:
        return ""
    lines = [f"{name.capitalize()}: {headers[name]}" for name in _HEADER_ORDER if headers.get(name)]
    return "\n".join(lines)


def render_invalid_output(extraction: RawExtraction) -> str:
    """The rejected extraction, serialised stably enough to hash.

    ``sort_keys`` and a fixed indent are not cosmetic: this string goes into the
    repair prompt, the repair prompt is hashed, and the hash addresses the
    recorded fixture. Two runs that serialise the same object differently would
    record two fixtures for one logical call.
    """
    return json.dumps(
        extraction.model_dump(mode="json"), indent=2, sort_keys=True, ensure_ascii=False
    )


def build_repair_prompt(
    document_text: str,
    extraction: RawExtraction,
    issues: Sequence[ValidationIssue],
    *,
    source_type: str | None = None,
    page_count: int | None = None,
    headers: Mapping[str, str] | None = None,
) -> str:
    """The user turn for the one repair attempt.

    Carries the original document (the repair must be able to check the page, not
    just patch the JSON), the rejected extraction, and the issues themselves —
    each one already carrying the line and field it concerns, so the model does
    not have to re-derive what went wrong.
    """
    return "\n".join(
        [
            build_extraction_prompt(
                document_text,
                source_type=source_type,
                page_count=page_count,
                headers=headers,
            ),
            "",
            "--- BEGIN REJECTED EXTRACTION ---",
            render_invalid_output(extraction),
            "--- END REJECTED EXTRACTION ---",
            "",
            "Problems found in that extraction:",
            *(f"- {issue.describe()}" for issue in issues),
            "",
            "Return a corrected extraction of the whole document.",
        ]
    )
