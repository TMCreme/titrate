"""The post-render audit: does a rendered document state exactly its ground truth?

The corpus exists to measure an extractor, so every document has to say precisely
what the manifest claims it says — no more and no less. A **template**-rendered
corpus gets that for free, because the template only ever prints values it was
handed. An **LLM**-rendered corpus does not: a model asked to write a supplier
quotation is helpful by disposition, and the three helpful things it does are
exactly the three that destroy the eval —

*   it fills in a field the record deliberately withheld ("36 months shelf life"
    on the line whose shelf life is the planted ``missing_required_field``),
*   it rounds an outlier price back to something sensible, deleting a planted
    ``price_outside_band``,
*   it corrects a misspelled product name, deleting the case the matcher's
    misspelling tier is scored on.

None of the three leaves a trace. The document still reads like a quotation, the
manifest still says what it always said, and the measured accuracy quietly goes
up. :func:`~titrate.simulation.rendering.audit_document` is the check that makes
that impossible, and this module is what proves the check is not vacuous: it is
run against every committed document, and then run against **deliberately
repaired** versions of real documents, one per repair, each of which must fail.

**Which backend the committed corpus is pinned to is stated here as a constant**
(:data:`COMMITTED_BACKEND`) and asserted, so "is this prose or template?" is
answered by a failing test rather than by reading bytes.

**And the audit run here is the audit the renderer runs.** Two audits of
different strictness is a defect in its own right: the render-time ladder is what
decides whether a document is re-asked or falls back to the template, so anything
only this module checks is something no document can ever be repaired against.
The bug that cost four documents their quotation reference was exactly that
shape, and :func:`~titrate.simulation.rendering.audit_delivered` is the single
entry point both sides now use.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import replace
from decimal import Decimal
from io import BytesIO
from pathlib import Path
from typing import Any

import pdfplumber
import pytest

from titrate.domain.enums import SourceType
from titrate.enrichment.ingestion.email import parse_email
from titrate.infra.llm.base import Effort, ModelCall, Purpose, StructuredResult, TextResult
from titrate.simulation.generator import (
    ANOMALY_PLAN,
    CORPUS_ROOT,
    HOLDOUT_CHECKSUM_FILENAME,
    MANIFEST_FILENAME,
    MAX_LEAD_TIME_DAYS,
    MIN_SHELF_LIFE_MONTHS,
    AnomalyKind,
    GroundTruthQuote,
    build_corpus,
    manifest_document,
    plan_corpus,
)
from titrate.simulation.rendering import (
    BUYER_NAME,
    GENERATION_SYSTEM_PROMPT,
    MAX_PROSE_ATTEMPTS,
    PROSE_LINE_WIDTH,
    AuditedProseRenderer,
    TemplateRenderer,
    audit_delivered,
    audit_document,
    build_generation_prompt,
    clean_prose,
    delivered_text,
    to_email_bytes,
    to_pdf_bytes,
)

# WHICH BACKEND PRODUCED THE COMMITTED DOCUMENTS. The prose pass ran once the
# account was funded: **117 of the 120 documents are model-written prose and 3
# are the TemplateRenderer output**, at a recorded cost of $0.40 for 133
# generation fixtures.
#
# The three are not a failure of the pass, they are its designed floor. Each was
# rendered by the model, failed `audit_delivered`, was re-asked with the
# corrective notice, and failed again; MAX_PROSE_ATTEMPTS is 2, so each kept the
# rendering that cannot invent. A partly-template corpus that is honest beats a
# fully-model-written one that has been quietly repaired, and that is the whole
# reason the fallback exists.
COMMITTED_BACKEND = "prose"

#: Corpus indices whose committed document is the template rendering, and the
#: audit finding that sent each one there on its *second* attempt. Named
#: individually rather than counted, so a fourth document falling back is a
#: failure here and not a number quietly ticking up.
TEMPLATE_RENDERED: dict[int, frozenset[str]] = {
    # AIS-26-7791, tabular PDF: dropped a dosage form, then dropped a shelf life.
    12: frozenset({"shelf_life_missing"}),
    # NAG-26-2028, tabular email: moved a shelf life onto the wrong item, which
    # reads as one value missing and another invented.
    51: frozenset({"lead_time_missing", "shelf_life_invented", "shelf_life_missing"}),
    # MGP-26-3092, tabular PDF: corrected a misspelled product name — the repair
    # the misspelling tier is scored on — and lost three fields with it.
    117: frozenset(
        {"lead_time_missing", "product_text_missing", "shelf_life_invented", "shelf_life_missing"}
    ),
}

# Frozen in Wave 2. Re-stated here rather than imported from
# tests/simulation/test_generator.py so that this module fails on its own if the
# split ever moves — the two files agreeing with each other proves nothing.
FROZEN_HOLDOUT_SHA256 = "5d8a97736296a11fd29b19ee967670b0891190374b4d6329d6b959cae1b6f186"

#: Every generation fixture on disk, keyed by the user prompt that bought it.
#: 120 first attempts plus one per quote that needed a second, and nothing else:
#: an orphan fixture is money spent on a document the corpus does not contain.
GENERATION_FIXTURES = CORPUS_ROOT.parent / "llm" / "generation"


# --------------------------------------------------------------------- fixtures


@pytest.fixture(scope="module")
def plan() -> tuple[GroundTruthQuote, ...]:
    return plan_corpus()


@pytest.fixture(scope="module")
def manifest() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(
        (CORPUS_ROOT / MANIFEST_FILENAME).read_text(encoding="utf-8")
    )
    return loaded


def _strip_envelope(raw: str) -> str:
    """Drop the RFC 5322 headers ``to_email_bytes`` prepends to a body.

    The envelope is transport metadata, not the quotation: its ``Date`` header
    alone contributes four numerals ("07:00:00", "utf-8") that the record does
    not carry, and auditing them would be auditing the mail client rather than
    the document.

    **Split on the blank line, which is where RFC 5322 says the header block
    ends** — and where ``email.parser`` ends it, so this returns the same payload
    ingestion will. Recognising headers by shape instead, as this did, deleted
    whatever the document itself opened with: model-written prose begins "From:
    ... / Reference: ... / Date: ...", and on four documents the quotation
    reference was in the region that vanished. That was never a property of the
    stripper — the mail parser did the same thing to the same four documents,
    because ``to_email_bytes`` emitted no blank line for either of them to stop
    at. The fix is in the container; this is the assertion that it worked.
    """
    _headers, separator, payload = raw.partition("\n\n")
    return payload if separator else raw


def document_text(path: Path, source_type: str) -> str:
    """The text an extractor actually receives, PDF round trip included."""
    if source_type == SourceType.EMAIL.value:
        return _strip_envelope(path.read_text(encoding="utf-8"))
    with pdfplumber.open(path) as pdf:
        return "\n".join(page.extract_text() or "" for page in pdf.pages)


@pytest.fixture(scope="module")
def committed_texts(manifest: dict[str, Any]) -> dict[int, str]:
    """Every committed document, extracted once — pdfplumber is not cheap."""
    return {
        index: document_text(CORPUS_ROOT / quote["path"], quote["source_type"])
        for index, quote in enumerate(manifest["quotes"])
    }


def codes(findings: tuple[Any, ...]) -> set[str]:
    return {finding.code for finding in findings}


def pick(plan: tuple[GroundTruthQuote, ...], kind: AnomalyKind) -> GroundTruthQuote:
    """The first quote carrying ``kind``. Deterministic: the plan is seeded."""
    for quote in plan:
        if any(anomaly.kind is kind for anomaly in quote.anomalies):
            return quote
    raise AssertionError(f"the corpus plants no {kind.value}")  # pragma: no cover


def rendered(quote: GroundTruthQuote) -> str:
    return TemplateRenderer().render_text(quote)


# ------------------------------------------------- what the committed corpus is


def test_the_committed_corpus_is_the_backend_this_module_says_it_is(
    plan: tuple[GroundTruthQuote, ...], committed_texts: dict[int, str]
) -> None:
    """``COMMITTED_BACKEND`` is a claim about bytes on disk, so check the bytes.

    Every committed document is compared against a fresh TemplateRenderer build.
    The composition has to come out exactly as :data:`TEMPLATE_RENDERED` states
    it: 117 documents that are *not* the template rendering, and precisely quotes
    12, 51 and 117 that are. A prose pass cannot land, and a document cannot
    quietly slip back to the floor, without someone saying so in this file.
    """
    template = TemplateRenderer()
    matches = {
        truth.index
        for truth in plan
        if " ".join(template.render_text(truth).split())
        == " ".join(committed_texts[truth.index].split())
    }

    assert COMMITTED_BACKEND == "prose"
    assert matches == set(TEMPLATE_RENDERED), (
        f"the template-rendered documents are {sorted(matches)}, "
        f"but this module says {sorted(TEMPLATE_RENDERED)}"
    )
    assert len(plan) - len(matches) == 117


def test_this_work_did_not_move_the_holdout(manifest: dict[str, Any]) -> None:
    """The split is frozen; a re-render must not touch it, and none did."""
    sidecar = (CORPUS_ROOT / HOLDOUT_CHECKSUM_FILENAME).read_text(encoding="utf-8").strip()
    assert sidecar == FROZEN_HOLDOUT_SHA256
    assert manifest["holdout_sha256"] == FROZEN_HOLDOUT_SHA256


@pytest.fixture(scope="module")
def fixtures_by_prompt() -> dict[str, str]:
    """Every recorded generation response, keyed by the user prompt that bought it.

    Read straight off disk rather than through ``ReplayLLMClient`` so this module
    stays a statement about the committed artefacts: a fixture whose request hash
    no longer matches the prompt would be invisible to the replay client (it would
    simply miss) but is visible here as an orphan.
    """
    fixtures: dict[str, str] = {}
    for path in sorted(GENERATION_FIXTURES.glob("*.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        request = document["request"]
        assert request["purpose"] == "generation"
        assert request["method"] == "text"
        assert request["system"] == GENERATION_SYSTEM_PROMPT, (
            f"{path.name} was recorded against a different system prompt; editing it "
            f"invalidates every fixture in this directory"
        )
        fixtures[request["user"]] = str(document["response"]["value"])
    return fixtures


def test_the_generation_fixtures_match_the_corpus_document_for_document(
    plan: tuple[GroundTruthQuote, ...], fixtures_by_prompt: dict[str, str]
) -> None:
    """The corpus and the fixture store have to tell the same story.

    Both directions, because each has its own failure. A quote with no attempt-1
    fixture is a document whose provenance nobody can reconstruct; an orphan
    fixture is money spent on a prompt this corpus does not contain, and it is
    also the shape of a prompt edit that silently invalidated the whole store.
    An attempt-2 fixture exists for exactly the quotes the ladder re-asked — 13 of
    them, of which 10 came back clean and 3 kept the template.
    """
    expected: dict[str, int] = {}
    for truth in plan:
        expected[build_generation_prompt(truth, attempt=1)] = truth.index

    re_asked = {
        truth.index
        for truth in plan
        if build_generation_prompt(truth, attempt=2) in fixtures_by_prompt
    }
    for truth in plan:
        if truth.index in re_asked:
            expected[build_generation_prompt(truth, attempt=2)] = truth.index

    missing = sorted(expected[prompt] for prompt in expected if prompt not in fixtures_by_prompt)
    assert missing == [], f"quotes with no recorded fixture: {missing}"
    orphans = [prompt for prompt in fixtures_by_prompt if prompt not in expected]
    assert orphans == [], f"{len(orphans)} fixture(s) belong to no quote in this corpus"

    assert len(fixtures_by_prompt) == len(plan) + len(re_asked) == 133
    assert len(re_asked) == 13
    assert set(TEMPLATE_RENDERED) <= re_asked, (
        "a document cannot reach the template floor without having been re-asked"
    )


# ------------------------------------------ the audit over the committed corpus


def test_every_committed_document_states_exactly_its_ground_truth(
    plan: tuple[GroundTruthQuote, ...], committed_texts: dict[int, str]
) -> None:
    """The whole point, run over the artefact rather than over a rebuild.

    Checked on the *extracted* text — through pdfplumber for the 72 PDFs, past the
    mail envelope for the 48 emails — because the round trip through the container
    is where a value silently goes missing, and the extracted text is the only
    thing an extractor ever sees. There is no exemption list: every one of the 120
    committed documents states exactly its record.
    """
    unexpected = [
        (truth.index, finding.code, finding.detail)
        for truth in plan
        for finding in audit_document(truth, committed_texts[truth.index])
    ]
    assert unexpected == [], (
        f"{len(unexpected)} document(s) disagree with their ground truth: {unexpected[:8]}"
    )


@pytest.fixture(scope="module")
def replayed_bodies(
    plan: tuple[GroundTruthQuote, ...], fixtures_by_prompt: dict[str, str]
) -> dict[int, tuple[str, str]]:
    """Re-walk the escalation ladder from the fixtures alone: ``{index: (body, outcome)}``.

    This is phase C of ``scripts/record_prose_corpus.py`` in miniature, and it is
    the only way to ask what the *render-time* audit saw for a committed document
    — the committed file is the ladder's output, not its input.
    """
    walked: dict[int, tuple[str, str]] = {}
    for truth in plan:
        walked[truth.index] = (rendered(truth), "template")
        for attempt in range(1, MAX_PROSE_ATTEMPTS + 1):
            prompt = build_generation_prompt(truth, attempt=attempt)
            if prompt not in fixtures_by_prompt:
                break
            body = clean_prose(fixtures_by_prompt[prompt])
            if not audit_delivered(truth, body):
                walked[truth.index] = (body, f"llm:{attempt}")
                break
    return walked


def test_the_render_time_audit_and_this_module_are_the_same_audit(
    plan: tuple[GroundTruthQuote, ...],
    committed_texts: dict[int, str],
    replayed_bodies: dict[int, tuple[str, str]],
) -> None:
    """Nothing this module finds is something the ladder would have let through.

    The defect this pins is not a document, it is a shape: for a while the
    render-time audit read the prose the model returned and this module read the
    bytes on disk, and the gap between the two swallowed four quotation
    references. Anything only the later audit checks is a check no document can
    ever be repaired against, because the ladder — retry, then fall back — is the
    only thing that ever repairs one.

    Asserted by re-walking the ladder from the committed fixtures and comparing
    the findings on the input it judged against the findings on the artefact it
    produced. Equal, both empty, for all 120.
    """
    disagreements: list[tuple[int, tuple[Any, ...], tuple[Any, ...]]] = []
    for truth in plan:
        body, _outcome = replayed_bodies[truth.index]
        render_time = audit_delivered(truth, body)
        test_time = audit_document(truth, committed_texts[truth.index])
        if test_time != render_time:
            disagreements.append((truth.index, render_time, test_time))
    assert disagreements == [], (
        f"{len(disagreements)} document(s) are judged differently at render time and "
        f"at test time: {disagreements[:3]}"
    )


def test_the_corpus_rebuilds_byte_identically_from_the_fixtures(
    plan: tuple[GroundTruthQuote, ...],
    manifest: dict[str, Any],
    replayed_bodies: dict[int, tuple[str, str]],
) -> None:
    """Pure replay reproduces the committed bytes, and the recorded mix.

    A corpus that cannot be rebuilt is a corpus nobody can audit after the fact:
    the fixtures would be 133 files with no way to check what they produced.
    """
    for truth, row in zip(plan, manifest["quotes"], strict=True):
        body, _outcome = replayed_bodies[truth.index]
        payload = (
            to_pdf_bytes(truth, body)
            if truth.source_type is SourceType.PDF
            else to_email_bytes(truth, body)
        )
        assert hashlib.sha256(payload).hexdigest() == row["sha256"], (
            f"quote {truth.index} does not rebuild to its committed bytes"
        )

    outcomes = Counter(outcome for _body, outcome in replayed_bodies.values())
    assert outcomes == {"llm:1": 107, "llm:2": 10, "template": 3}
    assert {
        index for index, (_body, outcome) in replayed_bodies.items() if outcome == "template"
    } == set(TEMPLATE_RENDERED)


def test_the_three_template_documents_are_the_designed_floor(
    plan: tuple[GroundTruthQuote, ...], fixtures_by_prompt: dict[str, str]
) -> None:
    """Each fell back because its *second* attempt failed too, not because of a bug.

    The finding codes are named in :data:`TEMPLATE_RENDERED` so the fallback stays
    explicable: a document reaching the floor for a new reason is a change worth
    reading, and a document reaching it for no reason at all is the audit
    misfiring.
    """
    for index, expected in TEMPLATE_RENDERED.items():
        truth = plan[index]
        second = build_generation_prompt(truth, attempt=2)
        assert second in fixtures_by_prompt, f"quote {index} was never re-asked"
        findings = audit_delivered(truth, clean_prose(fixtures_by_prompt[second]))
        assert findings, f"quote {index} passed on attempt 2 and should not be template-rendered"
        assert codes(findings) == set(expected), f"quote {index}: {codes(findings)}"
        assert audit_delivered(truth, rendered(truth)) == (), (
            f"quote {index} fell back to a template rendering that is itself unfaithful"
        )


def test_no_committed_document_states_how_long_the_offer_stands(
    plan: tuple[GroundTruthQuote, ...], committed_texts: dict[int, str]
) -> None:
    """The stray duration is gone from the corpus, template and prose alike.

    Wave 2's closing line — "This quotation is valid for 30 days from the date of
    issue" — stated a number of days no ground-truth record carries, on 34 of the
    120 documents. An extractor reading "30 days" off one of them has no way to
    know it is not a lead time, so every ``lead_time_days`` recall number measured
    over that corpus carried a contaminant nobody could subtract afterwards. The
    closing has been replaced with a numberless one and the corpus rebuilt.

    Prose is checked too, and by literal string rather than by the audit: the
    audit cannot see the case that matters, where a model writes "pricing is firm
    for 30 days" on a document whose lead time really is 30 days. One document
    (quote 50) did exactly that, which is why the audit grew a validity-period
    check and why quote 50 was re-asked.
    """
    for truth in plan:
        squeezed = " ".join(committed_texts[truth.index].split()).lower()
        assert "valid for 30 days" not in squeezed
        assert not re.search(r"\b(?:valid|validity|firm)\b[^.]{0,40}?\bfor \d", squeezed), (
            f"quote {truth.index} states how long the offer stands"
        )


@pytest.mark.parametrize("kind", list(AnomalyKind), ids=str)
def test_every_planted_anomaly_survives_into_the_document(
    kind: AnomalyKind,
    plan: tuple[GroundTruthQuote, ...],
    manifest: dict[str, Any],
    committed_texts: dict[int, str],
) -> None:
    """Each category is still *detectable* in the rendered text, at its manifest count.

    Not "the manifest still lists it" — that would be the manifest agreeing with
    itself. The evidence a risk rule would key on has to be on the page: the
    outlier price verbatim, the short shelf life as "N months", the long lead time
    as "N days", the invented product name, the unapproved supplier's name, and,
    for the withheld fields, nothing at all.
    """
    detected = 0
    for truth in plan:
        anomalies = [anomaly for anomaly in truth.anomalies if anomaly.kind is kind]
        if not anomalies:
            continue
        squeezed = " ".join(committed_texts[truth.index].split())

        for anomaly in anomalies:
            line = None if anomaly.line_no is None else truth.lines[anomaly.line_no - 1]
            match kind:
                case AnomalyKind.PRICE_OUTSIDE_BAND:
                    assert line is not None and line.unit_price is not None
                    assert format(line.unit_price, "f") in squeezed, anomaly.detail
                case AnomalyKind.SHELF_LIFE_BELOW_MIN:
                    assert line is not None and line.shelf_life_months is not None
                    assert line.shelf_life_months < MIN_SHELF_LIFE_MONTHS
                    assert f"{line.shelf_life_months} months" in squeezed
                case AnomalyKind.LEAD_TIME_EXCESSIVE:
                    assert line is not None and line.lead_time_days is not None
                    assert line.lead_time_days > MAX_LEAD_TIME_DAYS
                    assert f"{line.lead_time_days} days" in squeezed
                case AnomalyKind.PRODUCT_NOT_IN_CATALOGUE:
                    assert line is not None and line.catalogue_key is None
                    assert line.product_text.lower() in squeezed.lower()
                case AnomalyKind.UNAPPROVED_SUPPLIER:
                    assert not truth.supplier_is_approved
                    assert truth.supplier_name.lower() in squeezed.lower()
                case AnomalyKind.MISSING_REQUIRED_FIELD:
                    _assert_field_absent(truth, line, anomaly.field, squeezed)
        detected += 1

    assert detected == ANOMALY_PLAN[kind], (
        f"{kind.value}: {detected} document(s) still carry detectable evidence, "
        f"manifest claims {ANOMALY_PLAN[kind]}"
    )
    listed = sum(
        1
        for quote in manifest["quotes"]
        if kind.value in {a["kind"] for a in quote["planted_anomalies"]}
    )
    assert detected == listed


def _assert_field_absent(
    truth: GroundTruthQuote, line: Any, field: str | None, squeezed: str
) -> None:
    """A withheld field states no value anywhere in the document.

    Absence has to be checked per field kind, because "absent" means different
    things on the page: a withheld currency means no ISO code anywhere, a
    withheld shelf life means the set of durations in months is exactly the set
    the other lines carry.
    """
    match field:
        case "currency":
            assert truth.currency is None
            for code in ("USD", "EUR", "GBP"):
                assert not re.search(rf"\b{code}\b", squeezed), f"{code} on a no-currency quote"
        case "incoterm":
            assert truth.incoterm is None
            for code in ("EXW", "FOB", "CFR", "CIF", "CPT", "CIP", "DAP", "DDP"):
                assert not re.search(rf"\b{code}\b", squeezed), f"{code} on a no-incoterm quote"
        case "shelf_life_months":
            assert line is not None and line.shelf_life_months is None
            stated = {
                other.shelf_life_months
                for other in truth.lines
                if other.shelf_life_months is not None
            }
            found = {
                int(token.replace(",", ""))
                for token in re.findall(r"(\d[\d,]*) months?\b", squeezed)
            }
            assert found <= stated, f"{found - stated} months appear but were withheld"
        case "unit_price" | "pack_size" | "quantity" | "strength_value" | "strength_unit":
            # Covered structurally: audit_document permits no numeral that is not
            # a fact, so a value invented for a withheld numeric field shows up
            # there. Asserted here so the category is not silently unchecked.
            assert audit_document(truth, squeezed) == ()
        case _:
            assert line is None or getattr(line, field or "", None) is None


# ---------------------------------------------- the audit catches every repair
#
# Each test below takes a real document, applies exactly the repair a helpful
# model would make, and asserts the audit refuses it. Without these the audit is
# a function nobody has watched fail.


def _shelf_life_withheld(quote: GroundTruthQuote, *, keep: int = 0) -> GroundTruthQuote:
    """``quote`` with its shelf lives withheld, all but the first ``keep`` lines.

    Built by hand because the seeded corpus happens to withhold ``unit_price``,
    ``pack_size``, ``dosage_form``, ``strength``, ``quantity``, ``currency`` and
    ``incoterm`` but never ``shelf_life_months`` — the sampler had it in scope and
    did not draw it. A repair the corpus contains no instance of is still the
    repair most likely to happen, so the case is constructed rather than skipped.
    """
    lines = tuple(
        line if index < keep else replace(line, shelf_life_months=None)
        for index, line in enumerate(quote.lines)
    )
    return replace(quote, lines=lines)


def test_an_invented_shelf_life_is_caught(plan: tuple[GroundTruthQuote, ...]) -> None:
    """The repair the ``missing_required_field`` category exists to measure.

    The document is the real one, which states a shelf life for every line; the
    record says every one of them was withheld. That is exactly the shape of a
    model that helpfully filled the field in.
    """
    stated = rendered(plan[0])
    withheld = _shelf_life_withheld(plan[0])
    assert all(line.shelf_life_months is None for line in withheld.lines)

    assert "shelf_life_invented" in codes(audit_document(withheld, stated))


def test_the_audit_cannot_catch_a_repair_that_copies_another_line(
    plan: tuple[GroundTruthQuote, ...],
) -> None:
    """The audit's honest limit, asserted rather than left for someone to discover.

    Absence is checked against the *set* of values the record states, so a
    withheld shelf life filled in with a value another line on the same document
    already carries is indistinguishable from a legitimate repetition. Narrowing
    this would mean attributing every value to a line, which free prose does not
    support. It is why the system prompt forbids inventing a value at all rather
    than relying on the audit alone, and why a second attempt is cheap.
    """
    quote = next(truth for truth in plan if len(truth.lines) >= 2)
    withheld = _shelf_life_withheld(quote, keep=1)
    borrowed = withheld.lines[0].shelf_life_months
    assert borrowed is not None and withheld.lines[1].shelf_life_months is None

    document = rendered(withheld) + f"\nThe remaining items carry {borrowed} months.\n"
    baseline = {(f.code, f.detail) for f in audit_document(withheld, rendered(withheld))}
    assert {(f.code, f.detail) for f in audit_document(withheld, document)} == baseline


def test_a_rounded_outlier_price_is_caught(plan: tuple[GroundTruthQuote, ...]) -> None:
    """The repair with the highest cost: it deletes a ``price_outside_band`` case."""
    quote = pick(plan, AnomalyKind.PRICE_OUTSIDE_BAND)
    anomaly = next(a for a in quote.anomalies if a.kind is AnomalyKind.PRICE_OUTSIDE_BAND)
    assert anomaly.line_no is not None
    line = quote.lines[anomaly.line_no - 1]
    assert line.unit_price is not None

    outlier = format(line.unit_price, "f")
    sensible = format(line.unit_price.quantize(Decimal("1")), "f")
    repaired = rendered(quote).replace(outlier, sensible)
    assert repaired != rendered(quote)

    found = codes(audit_document(quote, repaired))
    assert "unit_price_missing" in found
    assert "number_invented" in found


def test_a_corrected_misspelling_is_caught(plan: tuple[GroundTruthQuote, ...]) -> None:
    quote, line = next(
        (truth, line)
        for truth in plan
        for line in truth.lines
        if line.naming_style == "misspelling" and line.catalogue_inn is not None
    )
    assert line.catalogue_inn is not None
    repaired = rendered(quote).replace(line.product_text, line.catalogue_inn)
    assert repaired != rendered(quote), "the misspelling and the INN are the same string"
    assert "product_text_missing" in codes(audit_document(quote, repaired))


def test_an_expanded_abbreviation_is_caught(plan: tuple[GroundTruthQuote, ...]) -> None:
    quote, line = next(
        (truth, line)
        for truth in plan
        for line in truth.lines
        if line.naming_style == "abbreviation" and line.catalogue_inn is not None
    )
    assert line.catalogue_inn is not None
    repaired = rendered(quote).replace(line.product_text, line.catalogue_inn)
    assert "product_text_missing" in codes(audit_document(quote, repaired))


def test_an_invented_currency_is_caught(plan: tuple[GroundTruthQuote, ...]) -> None:
    quote = next(truth for truth in plan if truth.currency is None)
    repaired = rendered(quote) + "\nAll amounts above are stated in USD.\n"
    assert "currency_invented" in codes(audit_document(quote, repaired))


def test_an_invented_incoterm_is_caught(plan: tuple[GroundTruthQuote, ...]) -> None:
    quote = next(truth for truth in plan if truth.incoterm is None)
    repaired = rendered(quote) + "\nAll prices are quoted CIF.\n"
    assert "incoterm_invented" in codes(audit_document(quote, repaired))


def test_a_computed_line_total_is_caught(plan: tuple[GroundTruthQuote, ...]) -> None:
    """The commonest unforced addition: an arithmetic result nobody asked for."""
    quote = plan[0]
    repaired = rendered(quote) + "\nOrder total: 41237.55\n"
    assert "number_invented" in codes(audit_document(quote, repaired))


def test_a_dropped_value_is_caught(plan: tuple[GroundTruthQuote, ...]) -> None:
    """The opposite failure: the model wrote prose and left a fact out."""
    quote = next(truth for truth in plan if any(line.quantity for line in truth.lines))
    line = next(line for line in quote.lines if line.quantity is not None)
    assert line.quantity is not None
    repaired = rendered(quote).replace(f"{line.quantity:,}", "several")
    assert "quantity_missing" in codes(audit_document(quote, repaired))


def test_a_validity_period_is_caught(plan: tuple[GroundTruthQuote, ...]) -> None:
    quote = plan[0]
    repaired = rendered(quote) + "\nThis offer is firm for 45 days.\n"
    assert "lead_time_invented" in codes(audit_document(quote, repaired))


def test_a_validity_period_wearing_a_real_lead_time_is_caught(
    plan: tuple[GroundTruthQuote, ...],
) -> None:
    """The case the closed number set cannot see, and the only one that matters.

    "Valid for 30 days" on a document whose lead time is genuinely 30 days passes
    every other check in the audit: 30 is a fact, and a duration in days equal to
    a stated lead time is exactly what the unit-scoped check permits. It is also
    the worst possible stray value, because an extractor reading it lands on
    ``lead_time_days`` and is scored wrong for a reason the corpus caused. One
    committed prose document wrote "pricing is firm for 30 days" on such a quote.
    """
    quote, line = next(
        (truth, line) for truth in plan for line in truth.lines if line.lead_time_days is not None
    )
    assert line.lead_time_days is not None
    days = line.lead_time_days
    baseline = audit_document(quote, rendered(quote))
    assert baseline == (), "pick a quote whose template rendering is already clean"

    for clause in (
        f"This quotation is valid for {days} days from the date of issue.",
        f"Pricing is firm for {days} days from this quotation date.",
    ):
        findings = audit_document(quote, rendered(quote) + f"\n{clause}\n")
        assert codes(findings) == {"validity_period_stated"}, f"{clause!r}: {findings}"


def test_the_validity_check_does_not_flag_a_shelf_life_a_supplier_guarantees(
    plan: tuple[GroundTruthQuote, ...],
) -> None:
    """A check that rejects a fact the record *does* state is worse than a gap.

    The ladder would burn a retry and then a template fallback on a document that
    was correct, so the vocabulary is three words and not every way of saying it.
    "Guaranteed for 36 months" is how a supplier states a shelf life; a committed
    document says it, and it is not a validity period.
    """
    quote, line = next(
        (truth, line)
        for truth in plan
        for line in truth.lines
        if line.shelf_life_months is not None and not audit_document(truth, rendered(truth))
    )
    assert line.shelf_life_months is not None
    stated = (
        rendered(quote) + f"\nThis product is guaranteed for {line.shelf_life_months} months.\n"
    )
    assert audit_document(quote, stated) == ()


# -------------------------------------------------- the document as delivered


def test_a_header_shaped_letterhead_survives_the_mail_envelope(
    plan: tuple[GroundTruthQuote, ...],
) -> None:
    """The defect that cost four documents their quotation reference.

    RFC 5322 ends a header block at a blank line and nowhere else. ``to_email_bytes``
    emitted none, so a body opening "From: ... / Reference: ... / Date: ..." — which
    is how a model writes a letterhead, and how none of the Wave 2 templates wrote
    one — was read as five more headers and never reached the payload. The value
    was in the file and absent from everything downstream, and the render-time
    audit, which read the prose rather than the delivery, could not see it.
    """
    quote = next(truth for truth in plan if truth.source_type is SourceType.EMAIL)
    letterhead = (
        f"From: {quote.supplier_name}\n"
        f"To: {BUYER_NAME}\n"
        f"Reference: {quote.quote_ref}\n"
        f"Date: {quote.issued_at.date().isoformat()}\n"
        "\n"
    )
    body = letterhead + rendered(quote)

    delivered = delivered_text(quote, body)
    assert f"Reference: {quote.quote_ref}" in delivered
    assert delivered == body, "the envelope took a bite out of the document"
    assert parse_email(to_email_bytes(quote, body).decode("utf-8")).body.startswith("From:")


def test_the_delivered_text_of_a_pdf_is_what_pdfplumber_reads(
    plan: tuple[GroundTruthQuote, ...],
) -> None:
    """The other container, and the reason the audit pays for the round trip.

    A PDF is text drawn on a page; what an extractor gets back is whatever the
    page yields, not the string that was drawn. Auditing the string would be
    auditing the intention.
    """
    quote = next(truth for truth in plan if truth.source_type is SourceType.PDF)
    body = rendered(quote)
    with pdfplumber.open(BytesIO(to_pdf_bytes(quote, body))) as pdf:
        expected = "\n".join(page.extract_text() or "" for page in pdf.pages)
    assert delivered_text(quote, body) == expected
    assert audit_delivered(quote, body) == audit_document(quote, expected)


def test_non_ascii_is_caught(plan: tuple[GroundTruthQuote, ...]) -> None:
    repaired = rendered(plan[0]).replace("Attn:", "Attn—")
    assert "non_ascii" in codes(audit_document(plan[0], repaired))


def test_an_empty_document_is_caught(plan: tuple[GroundTruthQuote, ...]) -> None:
    assert codes(audit_document(plan[0], "   \n ")) == {"empty"}


def test_a_faithful_document_is_accepted(plan: tuple[GroundTruthQuote, ...]) -> None:
    """The audit has to pass something, or every test above is trivially green.

    The template rendering is that something, unmodified: since the closing line
    stopped stating a validity period, every one of the 120 template renderings
    audits clean as written. It is also the fallback the ladder drops to, so a
    template rendering the audit rejects would be a floor with a hole in it.
    """
    clean = [truth for truth in plan if not audit_document(truth, rendered(truth))]
    assert len(clean) == len(plan), f"{len(plan) - len(clean)} faithful documents were rejected"


# ----------------------------------------------------------- the prompt itself


def test_the_generation_prompt_is_a_typesetting_brief_not_an_authoring_one(
    plan: tuple[GroundTruthQuote, ...],
) -> None:
    lowered = GENERATION_SYSTEM_PROMPT.lower()
    for phrase in (
        "typesetter",
        "never add a field that is not listed",
        "never alter a number",
        "never correct a spelling",
        "invent no number",
    ):
        assert phrase in lowered, f"the system prompt no longer says {phrase!r}"


def test_the_prompt_never_names_a_withheld_field(plan: tuple[GroundTruthQuote, ...]) -> None:
    """Naming an absent field is how "not specified" ends up on the page.

    A prohibition mentioning "shelf life" sits in front of the model at exactly
    the moment it writes that item, and the likeliest repair — a placeholder — is
    the one an extractor cannot distinguish from a stated value. Absence is
    expressed by omission.
    """
    checked = 0
    for quote in plan:
        prompt = build_generation_prompt(quote)
        for line in quote.lines:
            block = prompt.split(f"Item {line.line_no}:")[1].split("  Item ")[0]
            for field, label in (
                ("unit_price", "unit price"),
                ("quantity", "quantity"),
                ("pack_size", "pack size"),
                ("shelf_life_months", "shelf life"),
                ("dosage_form", "dosage form"),
            ):
                if field in line.omitted_fields:
                    assert label not in block, f"{field} is named in its own item block"
                    checked += 1
    assert checked >= 8


def test_a_retry_prompt_is_a_different_request(plan: tuple[GroundTruthQuote, ...]) -> None:
    """Otherwise the retry replays the first answer — or pays twice for it.

    The fixture store is addressed by a hash over the prompt, and
    ``RecordingLLMClient`` never overwrites: a retry that reused the first
    prompt would dispatch a second billed call and then keep the first response.
    """
    first = build_generation_prompt(plan[0], attempt=1)
    second = build_generation_prompt(plan[0], attempt=2)
    assert second != first
    assert second.startswith(first)
    assert "SECOND ATTEMPT" in second


def test_the_retry_prompt_is_a_pure_function_of_the_record(
    plan: tuple[GroundTruthQuote, ...],
) -> None:
    """Replay re-walks the escalation, so the retry cannot depend on the failure."""
    for quote in plan[:10]:
        assert build_generation_prompt(quote, attempt=2) == build_generation_prompt(
            quote, attempt=2
        )


# --------------------------------------------------------------- clean_prose


def test_clean_prose_folds_to_ascii_and_is_idempotent() -> None:
    messy = "Dear “Colleague” — our offer…\n"
    cleaned = clean_prose(messy)
    assert cleaned == 'Dear "Colleague" - our offer...\n'
    assert clean_prose(cleaned) == cleaned


def test_clean_prose_strips_a_code_fence() -> None:
    assert clean_prose("```text\nQUOTATION\n```") == "QUOTATION\n"


def test_clean_prose_wraps_to_a_width_the_page_can_hold() -> None:
    """An over-long line is drawn past the media box, and pdfplumber drops it."""
    long_line = "We can offer " + "the product " * 20
    cleaned = clean_prose(long_line)
    assert max(len(line) for line in cleaned.split("\n")) <= PROSE_LINE_WIDTH


def test_clean_prose_never_breaks_a_value_across_a_wrap() -> None:
    value = "250,000"
    cleaned = clean_prose("quantity " * 20 + value + " units " + "and more words " * 5)
    assert value in " ".join(cleaned.split())


# ------------------------------------------------ the escalation and its floor


class _ScriptedClient:
    """Returns the text it was handed, per attempt. No socket, ever."""

    def __init__(self, by_attempt: dict[int, str]) -> None:
        self._by_attempt = by_attempt
        self.prompts: list[str] = []

    async def structured(
        self,
        *,
        system: str,
        user: str,
        schema: type,
        effort: Effort = "low",
        purpose: Purpose,
    ) -> StructuredResult[Any]:  # pragma: no cover - the renderer never calls this
        raise AssertionError("the prose renderer must ask for text")

    async def text(
        self, *, system: str, user: str, effort: Effort = "low", purpose: Purpose
    ) -> TextResult:
        self.prompts.append(user)
        attempt = 2 if "SECOND ATTEMPT" in user else 1
        return TextResult(
            value=self._by_attempt[attempt],
            call=ModelCall(
                prompt_tokens=400,
                completion_tokens=300,
                cache_read_tokens=0,
                cache_creation_tokens=0,
                cost_usd=Decimal("0.0019"),
                latency_ms=7,
                model_id="claude-haiku-4-5",
                purpose=purpose,
            ),
        )


async def test_a_clean_first_attempt_is_kept_and_costs_one_call(
    plan: tuple[GroundTruthQuote, ...],
) -> None:
    quote = plan[0]
    faithful = rendered(quote)
    client = _ScriptedClient({1: faithful})
    renderer = AuditedProseRenderer(client)

    document = await renderer.render(quote)

    assert len(document.calls) == 1
    assert renderer.outcomes[quote.index] == "llm:1"
    assert " ".join(document.text.split()) == " ".join(faithful.split())


async def test_a_repaired_first_attempt_is_re_asked(plan: tuple[GroundTruthQuote, ...]) -> None:
    quote = plan[0]
    faithful = rendered(quote)
    client = _ScriptedClient({1: faithful + "\nOrder total: 999999.99\n", 2: faithful})
    renderer = AuditedProseRenderer(client)

    document = await renderer.render(quote)

    assert len(document.calls) == 2, "the failed attempt is still billed and still counted"
    assert renderer.outcomes[quote.index] == "llm:2"
    assert "999999.99" not in document.text


async def test_a_document_that_fails_twice_keeps_its_template_rendering(
    plan: tuple[GroundTruthQuote, ...],
) -> None:
    """The floor the whole design rests on.

    A partly-template corpus that is honest beats a fully-LLM corpus that has been
    silently repaired, so the last resort is the rendering that cannot invent.
    """
    quote = plan[0]
    repaired = rendered(quote) + "\nAll items carry 36 months shelf life. Total 12345.67\n"
    client = _ScriptedClient({1: repaired, 2: repaired})
    renderer = AuditedProseRenderer(client)

    document = await renderer.render(quote)

    assert len(document.calls) == MAX_PROSE_ATTEMPTS
    assert renderer.outcomes[quote.index] == "template"
    assert document.text == TemplateRenderer().render_text(quote)


async def test_the_escalation_is_deterministic(plan: tuple[GroundTruthQuote, ...]) -> None:
    """Replay reproduces the corpus only if the ladder is a pure function.

    Same record, same responses, same branch, same bytes — twice, with a fresh
    renderer each time so no state carries over.
    """
    quote = plan[3]
    faithful = rendered(quote)
    scripted = {1: faithful + "\nSubtotal 4242.42\n", 2: faithful}

    outputs = []
    for _ in range(2):
        renderer = AuditedProseRenderer(_ScriptedClient(dict(scripted)))
        document = await renderer.render(quote)
        outputs.append((document.text, renderer.outcomes[quote.index], len(document.calls)))
    assert outputs[0] == outputs[1]


async def test_a_full_reprose_moves_the_bytes_and_nothing_else(
    plan: tuple[GroundTruthQuote, ...], manifest: dict[str, Any]
) -> None:
    """The property that lets a prose pass land without invalidating a number.

    Rendered through a client that always fails the audit, so every quote falls
    back to the template and the labels can be compared against the committed
    manifest line for line.
    """
    client = _ScriptedClient({1: "nothing useful", 2: "nothing useful"})
    renderer = AuditedProseRenderer(client)
    entries = await build_corpus(renderer=renderer)
    rebuilt = manifest_document(entries)

    assert rebuilt["holdout_sha256"] == manifest["holdout_sha256"] == FROZEN_HOLDOUT_SHA256
    assert rebuilt["split_sizes"] == manifest["split_sizes"]

    def labels(document: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            {
                key: quote[key]
                for key in ("quote_id", "path", "split", "planted_anomalies", "ground_truth")
            }
            for quote in document["quotes"]
        ]

    assert labels(rebuilt) == labels(manifest)
    assert Counter(renderer.outcomes.values()) == {"template": len(plan)}
