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
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from typing import Any

import pdfplumber
import pytest

from titrate.domain.enums import SourceType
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
    MAX_PROSE_ATTEMPTS,
    PROSE_LINE_WIDTH,
    AuditedProseRenderer,
    TemplateRenderer,
    audit_document,
    build_generation_prompt,
    clean_prose,
)

# WHICH BACKEND PRODUCED THE COMMITTED DOCUMENTS. Wave 3's prose pass could not
# run — the ANTHROPIC_API_KEY authenticates but its organisation has no credit
# balance, so every inference call returns 400 "credit balance is too low" and
# not one fixture was recorded (the ledger stands at $0.00). The corpus is
# therefore still exactly the Wave 2 TemplateRenderer output, byte for byte.
#
# Flipping this to "prose" is a deliberate act: the assertions below change with
# it, so a recording pass cannot land without someone saying, in this file, that
# the corpus is now model-written.
COMMITTED_BACKEND = "template"

# Frozen in Wave 2. Re-stated here rather than imported from
# tests/simulation/test_generator.py so that this module fails on its own if the
# split ever moves — the two files agreeing with each other proves nothing.
FROZEN_HOLDOUT_SHA256 = "5d8a97736296a11fd29b19ee967670b0891190374b4d6329d6b959cae1b6f186"

# The one thing the audit flags in the committed corpus, and it is a real defect
# rather than an audit bug: TemplateRenderer's closing line "This quotation is
# valid for 30 days from the date of issue" states a duration in days that no
# ground-truth record carries. An extractor reading "30 days" off such a document
# has no way to know it is not a lead time. Pinned as an exact expectation so the
# number of affected documents cannot grow unnoticed — and so that when the
# closing is fixed, this test fails and gets deleted rather than lingering.
TEMPLATE_VALIDITY_CLAUSE = "This quotation is valid for 30 days from the date of issue."
TEMPLATE_VALIDITY_FINDINGS = {("lead_time_invented", "30"), ("number_invented", "30")}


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
    """
    lines = raw.split("\n")
    end = 0
    while end < len(lines) and re.match(r"^[A-Za-z][A-Za-z-]*: ", lines[end]):
        end += 1
    return "\n".join(lines[end:])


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
    plan: tuple[GroundTruthQuote, ...], manifest: dict[str, Any]
) -> None:
    """``COMMITTED_BACKEND`` is a claim about bytes on disk, so check the bytes.

    Every committed document is compared against a fresh TemplateRenderer build.
    Under ``COMMITTED_BACKEND == "template"`` they must all match; the moment a
    prose pass lands, they must all differ *and* the constant must have been
    changed to say so. Either way the corpus cannot quietly become something
    other than what this module claims.
    """
    template = TemplateRenderer()
    matches = 0
    for truth, row in zip(plan, manifest["quotes"], strict=True):
        text = document_text(CORPUS_ROOT / row["path"], row["source_type"])
        body = " ".join(template.render_text(truth).split())
        if body == " ".join(text.split()):
            matches += 1

    if COMMITTED_BACKEND == "template":
        assert matches == len(plan), (
            f"{len(plan) - matches} committed document(s) are not the template rendering, "
            f"but COMMITTED_BACKEND says the corpus is template-rendered"
        )
    else:
        assert matches == 0, (
            f"COMMITTED_BACKEND is {COMMITTED_BACKEND!r} but {matches} document(s) are still "
            f"the template rendering"
        )


def test_this_work_did_not_move_the_holdout(manifest: dict[str, Any]) -> None:
    """The split is frozen; a re-render must not touch it, and none did."""
    sidecar = (CORPUS_ROOT / HOLDOUT_CHECKSUM_FILENAME).read_text(encoding="utf-8").strip()
    assert sidecar == FROZEN_HOLDOUT_SHA256
    assert manifest["holdout_sha256"] == FROZEN_HOLDOUT_SHA256


def test_no_generation_fixture_can_be_replayed_that_was_never_recorded() -> None:
    """The corpus and the fixture store have to tell the same story.

    A ``fixtures/llm/generation`` directory with recordings in it while
    ``COMMITTED_BACKEND`` still says "template" means a pass was recorded and the
    corpus never rebuilt from it — money spent for nothing, and a corpus whose
    provenance is now ambiguous.
    """
    generation = CORPUS_ROOT.parent / "llm" / "generation"
    recorded = sorted(generation.glob("*.json")) if generation.is_dir() else []
    if COMMITTED_BACKEND == "template":
        assert recorded == [], (
            f"{len(recorded)} generation fixture(s) exist but the corpus is still "
            f"template-rendered; rebuild the corpus or delete the fixtures"
        )
    else:
        assert recorded, "the corpus claims to be model-written but no fixture backs it"


# ------------------------------------------ the audit over the committed corpus


def test_every_committed_document_states_exactly_its_ground_truth(
    plan: tuple[GroundTruthQuote, ...], committed_texts: dict[int, str]
) -> None:
    """The whole point, run over the artefact rather than over a rebuild.

    Checked on the *extracted* text — through pdfplumber for the 72 PDFs — because
    the round trip through the page is where a value would silently be lost, and
    the extracted text is the only thing an extractor ever sees.
    """
    unexpected: list[tuple[int, str, str]] = []
    for truth in plan:
        for finding in audit_document(truth, committed_texts[truth.index]):
            if (finding.code, finding.detail) in TEMPLATE_VALIDITY_FINDINGS:
                continue
            unexpected.append((truth.index, finding.code, finding.detail))
    assert unexpected == [], (
        f"{len(unexpected)} document(s) disagree with their ground truth: {unexpected[:8]}"
    )


def test_the_template_validity_clause_is_the_corpus_only_stray_duration(
    plan: tuple[GroundTruthQuote, ...], committed_texts: dict[int, str]
) -> None:
    """A real defect in the Wave 2 templates, pinned so it cannot spread.

    Removing the closing line clears every finding, which is what proves the
    clause is the cause rather than a coincidence of the number 30.
    """
    affected = {
        truth.index for truth in plan if audit_document(truth, committed_texts[truth.index])
    }
    assert affected, "the clause is gone — delete this test and the constants above it"
    assert len(affected) == 34, f"the stray-duration clause now affects {len(affected)} documents"

    for index in sorted(affected)[:5]:
        truth = plan[index]
        without = committed_texts[index].replace(TEMPLATE_VALIDITY_CLAUSE, "")
        assert audit_document(truth, without) == (), (
            f"quote {index} has a stray value the validity clause does not explain"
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
            assert audit_document(truth, squeezed) == () or all(
                (finding.code, finding.detail) in TEMPLATE_VALIDITY_FINDINGS
                for finding in audit_document(truth, squeezed)
            )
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


def test_non_ascii_is_caught(plan: tuple[GroundTruthQuote, ...]) -> None:
    repaired = rendered(plan[0]).replace("Attn:", "Attn—")
    assert "non_ascii" in codes(audit_document(plan[0], repaired))


def test_an_empty_document_is_caught(plan: tuple[GroundTruthQuote, ...]) -> None:
    assert codes(audit_document(plan[0], "   \n ")) == {"empty"}


def test_a_faithful_document_is_accepted(plan: tuple[GroundTruthQuote, ...]) -> None:
    """The audit has to pass something, or every test above is trivially green."""
    clean = [
        truth
        for truth in plan
        if not audit_document(truth, rendered(truth).replace(TEMPLATE_VALIDITY_CLAUSE, ""))
    ]
    assert len(clean) == len(plan), f"{len(plan) - len(clean)} faithful documents were rejected"


# ----------------------------------------------------------- the prompt itself


def test_the_generation_prompt_is_a_typesetting_brief_not_an_authoring_one(
    plan: tuple[GroundTruthQuote, ...],
) -> None:
    from titrate.simulation.rendering import GENERATION_SYSTEM_PROMPT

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
    faithful = rendered(quote).replace(TEMPLATE_VALIDITY_CLAUSE, "")
    client = _ScriptedClient({1: faithful})
    renderer = AuditedProseRenderer(client)

    document = await renderer.render(quote)

    assert len(document.calls) == 1
    assert renderer.outcomes[quote.index] == "llm:1"
    assert " ".join(document.text.split()) == " ".join(faithful.split())


async def test_a_repaired_first_attempt_is_re_asked(plan: tuple[GroundTruthQuote, ...]) -> None:
    quote = plan[0]
    faithful = rendered(quote).replace(TEMPLATE_VALIDITY_CLAUSE, "")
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
    faithful = rendered(quote).replace(TEMPLATE_VALIDITY_CLAUSE, "")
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
