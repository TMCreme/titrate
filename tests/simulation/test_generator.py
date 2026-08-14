"""The corpus is the substrate for every measurement, so these tests check the
corpus that is *committed*, not one built on the fly.

Three properties are load-bearing and each has a test that fails loudly:

1.  **Reproducible regeneration.** A corpus that cannot be rebuilt is a corpus
    nobody can audit, and the frozen holdout depends on the rebuild landing in
    the same place. The rebuild has two halves, because the corpus does: the
    *plan* comes from ``MASTER_SEED`` and is checked here against the whole
    committed manifest; the *bytes* come from 133 recorded generation fixtures —
    117 of the 120 documents are model-written prose — and are checked in
    ``test_prose_corpus.py``, which replays them and re-derives every sha256.
2.  **The holdout is frozen.** Its digest is pinned as a literal below *and*
    committed to ``fixtures/quotes/holdout.sha256``. An accidental regeneration
    that reshuffles the split fails the build instead of quietly moving the
    goalposts a later accuracy number is compared against.
3.  **Anomalies are planted, not incidental.** Every quote the manifest does not
    flag is clean on every rule, which is what makes per-rule recall a number
    about the rule rather than about the sampler.
"""

from __future__ import annotations

import hashlib
import json
import statistics
import subprocess
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any

import pdfplumber
import pytest

from titrate.domain.enums import SourceType
from titrate.domain.normalise import normalise_inn
from titrate.domain.seed.catalogue import load_rows
from titrate.domain.seed.price_history import (
    DEFAULT_OBSERVATIONS,
    DEFAULT_SEED,
    generate_observations,
)
from titrate.infra.llm.base import Effort, ModelCall, Purpose, StructuredResult, TextResult
from titrate.simulation.generator import (
    ANOMALY_PLAN,
    CORPUS_ANCHOR,
    CORPUS_ROOT,
    CORPUS_SIZE,
    HOLDOUT_CHECKSUM_FILENAME,
    HOLDOUT_SIZE,
    MANIFEST_FILENAME,
    MASTER_SEED,
    MAX_LEAD_TIME_DAYS,
    MIN_SHELF_LIFE_MONTHS,
    OFF_CATALOGUE_PRODUCTS,
    PDF_COUNT,
    PRICE_BAND_SIGMA,
    REQUIRED_LINE_FIELDS,
    TRAIN_SIZE,
    AnomalyKind,
    CorpusEntry,
    GroundTruthQuote,
    build_corpus,
    catalogue_identity,
    holdout_checksum,
    manifest_document,
    plan_corpus,
    write_corpus,
)
from titrate.simulation.rendering import (
    Layout,
    LLMRenderer,
    TemplateRenderer,
    build_generation_prompt,
)

# THE HOLDOUT IS FROZEN FROM WAVE 2 ONWARD. This literal is the digest of the
# sorted holdout quote-id list produced by MASTER_SEED. It is pinned here as well
# as committed to fixtures/quotes/holdout.sha256 on purpose: a regeneration
# rewrites the sidecar file, so a test that only compared the manifest against the
# sidecar would agree with itself after the split had already moved. Changing this
# literal is a deliberate act that shows up in review as exactly that.
FROZEN_HOLDOUT_SHA256 = "5d8a97736296a11fd29b19ee967670b0891190374b4d6329d6b959cae1b6f186"

# spec §5.4, verbatim. ANOMALY_PLAN sits above every one of these; the test asserts
# against the spec's floor rather than against the generator's own plan, so
# lowering the plan cannot silently satisfy it.
SPEC_MINIMUM_QUOTES: dict[AnomalyKind, int] = {
    AnomalyKind.MISSING_REQUIRED_FIELD: 8,
    AnomalyKind.PRICE_OUTSIDE_BAND: 4,
    AnomalyKind.UNAPPROVED_SUPPLIER: 2,
    AnomalyKind.PRODUCT_NOT_IN_CATALOGUE: 2,
    AnomalyKind.SHELF_LIFE_BELOW_MIN: 3,
    AnomalyKind.LEAD_TIME_EXCESSIVE: 3,
}


# --------------------------------------------------------------------- fixtures


@pytest.fixture(scope="module")
def manifest() -> dict[str, Any]:
    """The committed manifest. Every test reads the artefact, not a rebuild."""
    loaded: dict[str, Any] = json.loads(
        (CORPUS_ROOT / MANIFEST_FILENAME).read_text(encoding="utf-8")
    )
    return loaded


@pytest.fixture(scope="module")
def quotes(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    return list(manifest["quotes"])


@pytest.fixture(scope="module")
def plan() -> tuple[GroundTruthQuote, ...]:
    return plan_corpus()


@pytest.fixture(scope="module")
def catalogue_keys() -> frozenset[str]:
    return frozenset(row.inn_normalised for row in load_rows())


@pytest.fixture(scope="module")
def price_bands() -> dict[str, tuple[float, float, float]]:
    """``catalogue_key -> (mean, low, high)``, recomputed the long way round.

    The generator does its band arithmetic in ``Decimal`` from the same seeded
    series; this uses the stdlib ``statistics`` module on floats, so agreement is
    not the generator agreeing with itself. Keyed by the full product identity,
    because two EML rows can share an INN and differ in strength or form — and
    they then have entirely different price series.
    """
    bands: dict[str, tuple[float, float, float]] = {}
    for row in load_rows():
        prices = [
            float(observation.unit_price)
            for observation in generate_observations(
                catalogue_identity(row),
                dosage_form=row.dosage_form,
                anchor=CORPUS_ANCHOR,
                seed=DEFAULT_SEED,
                count=DEFAULT_OBSERVATIONS,
            )
        ]
        mean = statistics.fmean(prices)
        spread = float(PRICE_BAND_SIGMA) * statistics.stdev(prices)
        bands[catalogue_identity(row)] = (mean, max(0.0, mean - spread), mean + spread)
    return bands


def kinds_of(quote: dict[str, Any]) -> set[str]:
    return {anomaly["kind"] for anomaly in quote["planted_anomalies"]}


def extract_text(path: Path, source_type: str) -> str:
    if source_type == SourceType.EMAIL.value:
        return path.read_text(encoding="utf-8")
    with pdfplumber.open(path) as pdf:
        return "\n".join(page.extract_text() or "" for page in pdf.pages)


# ------------------------------------------------------------- reproducibility


def test_regeneration_from_the_master_seed_reproduces_the_whole_manifest(
    tmp_path: Path,
) -> None:
    """The plan regenerates exactly; the *bytes* are pinned elsewhere. Both hold.

    This test used to rebuild through a default ``build_corpus()`` — a pure
    ``TemplateRenderer`` pass — and demand the result equal the committed files
    byte for byte. That claim was true of a template corpus and is false of this
    one: 117 of the 120 committed documents are model-written prose, so a
    template regeneration necessarily differs and the test was failing for the
    corpus being *correct*.

    The guarantee is not dropped, it is split along the seam that actually
    exists. Everything the seed decides — which quotes, in which order, at which
    paths, in which split, carrying which anomalies and which ground truth, and
    therefore the frozen holdout digest — is regenerated here from
    ``MASTER_SEED`` alone and compared against the committed manifest in full.
    The one thing the seed does *not* decide is the prose, and the bytes it
    produces are pinned by
    ``tests/simulation/test_prose_corpus.py::test_the_corpus_rebuilds_byte_identically_from_the_fixtures``,
    which replays the 133 committed generation fixtures and re-derives every
    document's sha256. That delegation is asserted below rather than left as a
    comment, so deleting the delegate fails here.

    Note what the comparison is against: the *committed* payloads are paired with
    a *regenerated* plan. A seed change that reshuffled the corpus would pair
    quote 7's plan with quote 7's old bytes and the hashes, paths and holdout
    digest would all disagree.
    """
    replanned = plan_corpus()
    entries = tuple(
        CorpusEntry(truth=truth, payload=(CORPUS_ROOT / truth.relative_path).read_bytes())
        for truth in replanned
    )
    regenerated = manifest_document(entries)
    committed = json.loads((CORPUS_ROOT / MANIFEST_FILENAME).read_text(encoding="utf-8"))

    assert regenerated == committed, (
        f"a fresh plan at seed {MASTER_SEED} no longer describes the committed corpus"
    )

    # The manifest is only as good as the file set it describes: a stray document
    # nothing references, or a missing one, is invisible to the comparison above.
    write_corpus(entries, tmp_path)
    on_disk = sorted(
        path.relative_to(CORPUS_ROOT).as_posix()
        for path in CORPUS_ROOT.rglob("*")
        if path.is_file()
    )
    planned = sorted(
        path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*") if path.is_file()
    )
    assert on_disk == planned
    assert [
        name
        for name in on_disk
        if (CORPUS_ROOT / name).read_bytes() != (tmp_path / name).read_bytes()
    ] == [], "write_corpus did not round-trip the committed payloads it was handed"


def test_the_committed_bytes_are_pinned_by_the_fixture_replay() -> None:
    """The other half of the guarantee above, and proof it still exists.

    ``test_the_corpus_rebuilds_byte_identically_from_the_fixtures`` rebuilds all
    120 documents from the committed generation fixtures and checks each one's
    sha256 against the manifest. If it is ever deleted or renamed, the corpus
    silently stops being reproducible from anything, and the split above becomes
    a way of losing the guarantee rather than of stating it precisely.
    """
    from tests.simulation import test_prose_corpus

    delegate = "test_the_corpus_rebuilds_byte_identically_from_the_fixtures"
    assert callable(getattr(test_prose_corpus, delegate, None)), (
        f"tests/simulation/test_prose_corpus.py::{delegate} is gone. It is the only "
        "test that checks the committed documents against their recorded generation "
        "fixtures; without it nothing pins the corpus bytes to anything."
    )


def test_the_manifest_records_the_hash_of_every_committed_document(
    quotes: list[dict[str, Any]],
) -> None:
    for quote in quotes:
        payload = (CORPUS_ROOT / quote["path"]).read_bytes()
        assert hashlib.sha256(payload).hexdigest() == quote["sha256"], quote["path"]


def test_no_part_of_the_committed_corpus_is_git_ignored(quotes: list[dict[str, Any]]) -> None:
    """An ignored corpus passes every test here and is absent on a clean checkout.

    plan.md's recording discipline says fixtures are committed alongside the code
    that produced them; a ``.gitignore`` rule over ``fixtures/quotes/`` would make
    that quietly false — the files exist on the machine that generated them and
    nowhere else, and CI fails on a manifest whose documents are missing.
    """
    paths = [str(CORPUS_ROOT / quote["path"]) for quote in quotes]
    paths += [str(CORPUS_ROOT / MANIFEST_FILENAME), str(CORPUS_ROOT / HOLDOUT_CHECKSUM_FILENAME)]

    completed = subprocess.run(
        ["git", "check-ignore", "--stdin"],
        input="\n".join(paths),
        capture_output=True,
        text=True,
        cwd=CORPUS_ROOT.parent.parent,
        check=False,
    )
    if completed.returncode not in (0, 1):
        pytest.skip(f"git check-ignore unavailable: {completed.stderr.strip()}")

    ignored = [line for line in completed.stdout.splitlines() if line.strip()]
    assert ignored == [], (
        f"{len(ignored)} corpus file(s) are git-ignored and would not be committed, "
        f"starting with {ignored[0]}"
    )


def test_the_plan_is_stable_across_calls(plan: tuple[GroundTruthQuote, ...]) -> None:
    assert plan_corpus() == plan


def test_no_timestamp_in_the_corpus_comes_from_a_wall_clock(
    plan: tuple[GroundTruthQuote, ...],
) -> None:
    """Every issue date is derived from the frozen anchor, never from ``now()``."""
    assert all(quote.issued_at <= CORPUS_ANCHOR for quote in plan)
    assert all(quote.issued_at.tzinfo is not None for quote in plan)


# ------------------------------------------------------------------ the split


def test_the_split_is_90_train_and_30_holdout_with_no_overlap(
    manifest: dict[str, Any], quotes: list[dict[str, Any]]
) -> None:
    assert manifest["corpus_size"] == CORPUS_SIZE == len(quotes)

    train = {quote["quote_id"] for quote in quotes if quote["split"] == "train"}
    holdout = {quote["quote_id"] for quote in quotes if quote["split"] == "holdout"}

    assert len(train) == TRAIN_SIZE == 90
    assert len(holdout) == HOLDOUT_SIZE == 30
    assert train & holdout == set()
    assert len(train | holdout) == CORPUS_SIZE, "quote ids are not unique across the corpus"
    assert manifest["split_sizes"] == {"train": TRAIN_SIZE, "holdout": HOLDOUT_SIZE}


def test_the_holdout_checksum_matches_the_frozen_literal(
    manifest: dict[str, Any], quotes: list[dict[str, Any]], plan: tuple[GroundTruthQuote, ...]
) -> None:
    """Four independent statements of the same digest have to agree.

    The literal above, the committed sidecar, the manifest's own field, and a
    digest recomputed from the manifest rows. Any regeneration that moves the
    holdout breaks the first comparison even though it rewrote the other three.
    """
    ids = sorted(quote["quote_id"] for quote in quotes if quote["split"] == "holdout")
    recomputed = hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest()
    sidecar = (CORPUS_ROOT / HOLDOUT_CHECKSUM_FILENAME).read_text(encoding="utf-8").strip()

    assert recomputed == FROZEN_HOLDOUT_SHA256, (
        "the holdout split has changed. It is frozen from Wave 2 onward: every "
        "accuracy number in the project is measured against these 30 quotes. If "
        "this is deliberate, say so explicitly and update the literal."
    )
    assert sidecar == FROZEN_HOLDOUT_SHA256
    assert manifest["holdout_sha256"] == FROZEN_HOLDOUT_SHA256
    assert holdout_checksum(plan) == FROZEN_HOLDOUT_SHA256


def test_the_holdout_documents_live_in_their_own_directory(
    quotes: list[dict[str, Any]],
) -> None:
    """Physical separation is the cheap half of "never inspected during tuning"."""
    for quote in quotes:
        assert quote["path"].startswith(f"{quote['split']}/")
        assert (CORPUS_ROOT / quote["path"]).is_file()


# ------------------------------------------------------------------ variation


def test_the_source_mix_is_sixty_forty_pdf_to_email(quotes: list[dict[str, Any]]) -> None:
    counts = Counter(quote["source_type"] for quote in quotes)
    assert counts == {
        SourceType.PDF.value: PDF_COUNT,
        SourceType.EMAIL.value: CORPUS_SIZE - PDF_COUNT,
    }
    assert counts[SourceType.PDF.value] / CORPUS_SIZE == pytest.approx(0.60)


def test_all_three_layout_families_are_present(quotes: list[dict[str, Any]]) -> None:
    counts = Counter(quote["layout"] for quote in quotes)
    assert set(counts) == {layout.value for layout in Layout}
    assert min(counts.values()) >= 20


def test_every_quote_carries_between_one_and_six_lines(quotes: list[dict[str, Any]]) -> None:
    lengths = {len(quote["ground_truth"]["lines"]) for quote in quotes}
    assert lengths <= set(range(1, 7))
    assert lengths == set(range(1, 7)), f"line counts do not span 1-6: {sorted(lengths)}"


def test_product_naming_uses_all_four_styles(quotes: list[dict[str, Any]]) -> None:
    styles = Counter(
        line["naming_style"] for quote in quotes for line in quote["ground_truth"]["lines"]
    )
    assert set(styles) == {"inn", "brand", "abbreviation", "misspelling"}
    # No style may collapse to a handful of lines, or the matcher's per-tier
    # numbers would be computed from too small a sample to mean anything.
    assert min(styles.values()) >= 40, styles


def test_several_suppliers_and_several_currencies_appear(quotes: list[dict[str, Any]]) -> None:
    suppliers = {quote["ground_truth"]["supplier_name"] for quote in quotes}
    currencies = {quote["ground_truth"]["currency"] for quote in quotes} - {None}
    assert len(suppliers) >= 9
    assert len(currencies) >= 2


# ------------------------------------------------------------------ anomalies


@pytest.mark.parametrize(("kind", "minimum"), sorted(SPEC_MINIMUM_QUOTES.items()))
def test_the_manifest_meets_the_spec_minimum_for_each_anomaly_category(
    quotes: list[dict[str, Any]], kind: AnomalyKind, minimum: int
) -> None:
    affected = [quote for quote in quotes if kind.value in kinds_of(quote)]
    assert len(affected) >= minimum, (
        f"{kind.value}: {len(affected)} quote(s), spec §5.4 requires at least {minimum}"
    )
    assert len(affected) == ANOMALY_PLAN[kind]


def test_every_anomaly_category_appears_in_both_splits(quotes: list[dict[str, Any]]) -> None:
    """A category the holdout does not contain is a rule the holdout cannot measure."""
    for kind in AnomalyKind:
        splits = {quote["split"] for quote in quotes if kind.value in kinds_of(quote)}
        assert splits == {"train", "holdout"}, f"{kind.value} is confined to {splits}"


def test_anomaly_categories_do_not_overlap_within_a_quote(quotes: list[dict[str, Any]]) -> None:
    """One document is an unambiguous positive for exactly one rule, or none."""
    for quote in quotes:
        assert len(kinds_of(quote)) <= 1, quote["path"]


def test_every_planted_anomaly_names_a_line_or_the_quote(quotes: list[dict[str, Any]]) -> None:
    line_numbers = {
        quote["quote_id"]: {line["line_no"] for line in quote["ground_truth"]["lines"]}
        for quote in quotes
    }
    for quote in quotes:
        for anomaly in quote["planted_anomalies"]:
            assert anomaly["detail"], "an anomaly that cannot explain itself is useless"
            if anomaly["line_no"] is not None:
                assert anomaly["line_no"] in line_numbers[quote["quote_id"]]


def test_missing_field_anomalies_are_absent_from_the_ground_truth(
    quotes: list[dict[str, Any]],
) -> None:
    """The label and the paper agree: a withheld field is ``None``, not a guess."""
    affected = [
        quote for quote in quotes if AnomalyKind.MISSING_REQUIRED_FIELD.value in kinds_of(quote)
    ]
    assert len(affected) >= 8

    for quote in affected:
        truth = quote["ground_truth"]
        for anomaly in quote["planted_anomalies"]:
            field = anomaly["field"]
            assert field in REQUIRED_LINE_FIELDS, field
            if anomaly["line_no"] is None:
                assert truth[field] is None
                assert field in truth["omitted_fields"]
            else:
                line = truth["lines"][anomaly["line_no"] - 1]
                assert line[field] is None
                assert field in line["omitted_fields"]


def required_field_value(truth: dict[str, Any], line: dict[str, Any], field: str) -> Any:
    """spec §3.5's required field, read off a manifest row.

    ``inn`` is the one that needs translating: the ground truth records what the
    document actually printed (``product_text``, which may be a brand name or a
    misspelling) rather than the INN it was drawn from, because that is what an
    extractor can be scored on.
    """
    if field == "inn":
        return line["product_text"] or None
    if field in ("currency", "incoterm"):
        return line[field] if line[field] is not None else truth[field]
    return line[field]


def test_unflagged_quotes_state_every_required_field(quotes: list[dict[str, Any]]) -> None:
    """The converse, and the one that actually matters for measuring completeness."""
    for quote in quotes:
        if AnomalyKind.MISSING_REQUIRED_FIELD.value in kinds_of(quote):
            continue
        truth = quote["ground_truth"]
        for line in truth["lines"]:
            missing = [
                field
                for field in REQUIRED_LINE_FIELDS
                if required_field_value(truth, line, field) is None
            ]
            assert missing == [], f"{quote['path']} line {line['line_no']} is missing {missing}"


def test_shelf_life_and_lead_time_anomalies_breach_their_thresholds(
    quotes: list[dict[str, Any]],
) -> None:
    for quote in quotes:
        flagged = kinds_of(quote)
        for line in quote["ground_truth"]["lines"]:
            shelf, lead = line["shelf_life_months"], line["lead_time_days"]
            if AnomalyKind.SHELF_LIFE_BELOW_MIN.value not in flagged and shelf is not None:
                assert shelf >= MIN_SHELF_LIFE_MONTHS, quote["path"]
            if AnomalyKind.LEAD_TIME_EXCESSIVE.value not in flagged and lead is not None:
                assert lead <= MAX_LEAD_TIME_DAYS, quote["path"]

    for kind, field, breach in (
        (AnomalyKind.SHELF_LIFE_BELOW_MIN, "shelf_life_months", MIN_SHELF_LIFE_MONTHS),
        (AnomalyKind.LEAD_TIME_EXCESSIVE, "lead_time_days", MAX_LEAD_TIME_DAYS),
    ):
        for quote in quotes:
            for anomaly in quote["planted_anomalies"]:
                if anomaly["kind"] != kind.value:
                    continue
                value = quote["ground_truth"]["lines"][anomaly["line_no"] - 1][field]
                assert (value < breach) if field == "shelf_life_months" else (value > breach)


def test_only_the_flagged_quotes_come_from_an_unapproved_supplier(
    quotes: list[dict[str, Any]],
) -> None:
    unapproved = [quote for quote in quotes if not quote["ground_truth"]["supplier_is_approved"]]
    assert len(unapproved) >= 2
    for quote in unapproved:
        assert AnomalyKind.UNAPPROVED_SUPPLIER.value in kinds_of(quote), quote["path"]

    # spec §8.1's approval check is an `or` of two conditions. The seed carries
    # suppliers that fail each limb; the corpus must use more than one of them or
    # a rule that ignored `approved_until` would still score perfectly.
    named = {quote["ground_truth"]["supplier_name"] for quote in unapproved}
    assert len(named) >= 2, named


def test_only_the_flagged_quotes_name_a_product_absent_from_the_catalogue(
    quotes: list[dict[str, Any]], catalogue_keys: frozenset[str]
) -> None:
    for quote in quotes:
        flagged = AnomalyKind.PRODUCT_NOT_IN_CATALOGUE.value in kinds_of(quote)
        off = [line for line in quote["ground_truth"]["lines"] if line["inn_normalised"] is None]
        assert bool(off) == flagged, quote["path"]
        for line in quote["ground_truth"]["lines"]:
            if line["inn_normalised"] is not None:
                assert line["inn_normalised"] in catalogue_keys


def test_the_invented_products_really_are_absent_from_the_catalogue(
    catalogue_keys: frozenset[str],
) -> None:
    """Otherwise PRODUCT_NOT_IN_CATALOGUE would be planted on a product we stock."""
    for name, _strength, _unit, _form in OFF_CATALOGUE_PRODUCTS:
        base, _salt = normalise_inn(name)
        assert base not in catalogue_keys, name


def test_planted_price_outliers_fall_outside_the_band_and_every_other_price_inside(
    plan: tuple[GroundTruthQuote, ...], price_bands: dict[str, tuple[float, float, float]]
) -> None:
    checked_outliers = 0

    for quote in plan:
        flagged = {anomaly.kind for anomaly in quote.anomalies}
        outlier_lines = {
            anomaly.line_no
            for anomaly in quote.anomalies
            if anomaly.kind is AnomalyKind.PRICE_OUTSIDE_BAND
        }
        for line in quote.lines:
            if line.catalogue_key is None or line.unit_price is None:
                continue
            _mean, low, high = price_bands[line.catalogue_key]
            observed = float(line.unit_price)

            if line.line_no in outlier_lines:
                assert not low <= observed <= high, (
                    f"{quote.quote_ref} line {line.line_no}: {observed} is inside [{low}, {high}]"
                )
                checked_outliers += 1
            elif AnomalyKind.PRICE_OUTSIDE_BAND not in flagged:
                assert low <= observed <= high, (
                    f"{quote.quote_ref} line {line.line_no}: {observed} is outside "
                    f"[{low}, {high}] but nothing was planted there"
                )

    assert checked_outliers >= SPEC_MINIMUM_QUOTES[AnomalyKind.PRICE_OUTSIDE_BAND]


def test_price_outliers_breach_both_bounds(
    plan: tuple[GroundTruthQuote, ...], price_bands: dict[str, tuple[float, float, float]]
) -> None:
    """A corpus that only ever quotes too high lets a rule with one bound pass."""
    sides = set()
    for quote in plan:
        for anomaly in quote.anomalies:
            if anomaly.kind is not AnomalyKind.PRICE_OUTSIDE_BAND:
                continue
            assert anomaly.line_no is not None
            line = quote.lines[anomaly.line_no - 1]
            assert line.catalogue_key is not None and line.unit_price is not None
            mean, _low, _high = price_bands[line.catalogue_key]
            sides.add("high" if float(line.unit_price) > mean else "low")
    assert sides == {"high", "low"}, sides


# ------------------------------------------------------------------ documents


def test_every_generated_pdf_yields_non_empty_text(quotes: list[dict[str, Any]]) -> None:
    """Spec §1.4 puts OCR out of scope, so a PDF the extractor cannot read is useless."""
    pdfs = [quote for quote in quotes if quote["source_type"] == SourceType.PDF.value]
    assert len(pdfs) == PDF_COUNT

    for quote in pdfs:
        text = extract_text(CORPUS_ROOT / quote["path"], quote["source_type"])
        assert text.strip(), f"{quote['path']} extracts to nothing"
        assert quote["ground_truth"]["quote_ref"] in text.replace("  ", " ")


def test_every_document_literally_contains_its_ground_truth_values(
    quotes: list[dict[str, Any]],
) -> None:
    """A label the document does not state is a label nothing can be scored against.

    Checked on the *extracted* text rather than the rendered string, because the
    round trip through the PDF is where a value would silently be lost.
    """
    for quote in quotes:
        text = extract_text(CORPUS_ROOT / quote["path"], quote["source_type"])
        squeezed = " ".join(text.split())
        for line in quote["ground_truth"]["lines"]:
            if line["unit_price"] is not None:
                assert line["unit_price"] in squeezed, (
                    f"{quote['path']} line {line['line_no']}: unit price "
                    f"{line['unit_price']} is not on the page"
                )
            if line["quantity"] is not None:
                assert f"{line['quantity']:,}" in squeezed
            if line["shelf_life_months"] is not None:
                assert f"{line['shelf_life_months']} months" in squeezed
            if line["lead_time_days"] is not None:
                assert f"{line['lead_time_days']} days" in squeezed


def test_email_bodies_carry_the_headers_an_inbound_adapter_reads(
    quotes: list[dict[str, Any]],
) -> None:
    emails = [quote for quote in quotes if quote["source_type"] == SourceType.EMAIL.value]
    assert len(emails) == CORPUS_SIZE - PDF_COUNT

    for quote in emails:
        body = (CORPUS_ROOT / quote["path"]).read_text(encoding="utf-8")
        assert body.startswith("From: ")
        assert quote["ground_truth"]["supplier_email"] in body
        assert f"Subject: Quotation {quote['ground_truth']['quote_ref']}" in body
        assert "Date: " in body


def test_a_document_never_states_a_field_the_ground_truth_withheld(
    quotes: list[dict[str, Any]],
) -> None:
    """Currency is the checkable case: when it is withheld it is withheld everywhere."""
    for quote in quotes:
        truth = quote["ground_truth"]
        if truth["currency"] is not None or "currency" not in truth["omitted_fields"]:
            continue
        text = extract_text(CORPUS_ROOT / quote["path"], quote["source_type"])
        for code in ("USD", "EUR", "GBP"):
            assert code not in text, f"{quote['path']} still names {code}"


# ---------------------------------------------------------------- the renderers


class FakeLLMClient:
    """Counts calls and returns fixed prose. Never opens a socket.

    AGENT_CONTRACT §7: a test that makes a live API call fails the suite. The
    LLM rendering path is exercised here and nowhere else in Wave 2 — the ledger
    stands at $0.00 and Wave 3 owns the first recording pass.
    """

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def structured(
        self,
        *,
        system: str,
        user: str,
        schema: type,
        effort: Effort = "low",
        purpose: Purpose,
    ) -> StructuredResult[Any]:  # pragma: no cover - the renderer never calls this
        raise AssertionError("LLMRenderer must ask for text, not a structured result")

    async def text(
        self, *, system: str, user: str, effort: Effort = "low", purpose: Purpose
    ) -> TextResult:
        self.calls.append({"system": system, "user": user, "effort": effort, "purpose": purpose})
        return TextResult(
            value=f"Dear Colleague,\n\nOffer {len(self.calls)} follows.\n",
            call=ModelCall(
                prompt_tokens=400,
                completion_tokens=300,
                cache_read_tokens=0,
                cache_creation_tokens=0,
                cost_usd=Decimal("0.0019"),
                latency_ms=11,
                model_id="claude-haiku-4-5",
                purpose=purpose,
            ),
        )


async def test_the_llm_renderer_produces_a_document_and_calls_once_per_quote(
    plan: tuple[GroundTruthQuote, ...],
) -> None:
    client = FakeLLMClient()
    renderer = LLMRenderer(client)

    sample = plan[:5]
    documents = [await renderer.render(truth) for truth in sample]

    assert len(client.calls) == len(sample), "exactly one model call per quote"
    assert all(document.text.strip() for document in documents)
    assert all(len(document.calls) == 1 for document in documents)
    assert {call["purpose"] for call in client.calls} == {"generation"}


async def test_the_llm_prompt_states_the_facts_and_withholds_the_withheld_ones(
    plan: tuple[GroundTruthQuote, ...],
) -> None:
    """The model is asked to word facts, never to invent them (see the system prompt).

    A withheld field that leaked into the prompt would come back in the prose and
    the ground truth would then be wrong about its own document.
    """
    checked = 0
    for quote in plan:
        prompt = build_generation_prompt(quote)
        for line in quote.lines:
            assert line.product_text in prompt
            if line.unit_price is not None:
                assert format(line.unit_price, "f") in prompt
            if line.quantity is not None:
                assert f"quantity: {line.quantity:,}" in prompt
            for field, label in (
                ("unit_price", "unit price:"),
                ("quantity", "quantity:"),
                ("pack_size", "pack size:"),
                ("shelf_life_months", "shelf life:"),
                ("dosage_form", "dosage form:"),
            ):
                if field not in line.omitted_fields:
                    continue
                block = prompt.split(f"Item {line.line_no}:")[1].split("  Item ")[0]
                assert label not in block, f"{field} leaked back into the prompt"
                checked += 1
    assert checked >= 8, "no withheld field was actually exercised"


async def test_the_template_renderer_makes_no_model_call(
    plan: tuple[GroundTruthQuote, ...],
) -> None:
    document = await TemplateRenderer().render(plan[0])
    assert document.calls == ()
    assert document.text.endswith("\n")


async def test_reprose_does_not_move_the_manifest_labels(
    plan: tuple[GroundTruthQuote, ...],
) -> None:
    """The property the whole two-backend split exists for.

    Re-rendering the corpus with a different backend changes the bytes and
    nothing else: same quote ids, same anomalies, same split, same holdout
    checksum. Wave 3 can therefore record naturalistic prose without
    invalidating a single number measured before it.
    """
    entries = await build_corpus(renderer=LLMRenderer(FakeLLMClient()))
    reprosed = manifest_document(entries)
    committed = json.loads((CORPUS_ROOT / MANIFEST_FILENAME).read_text(encoding="utf-8"))

    assert reprosed["holdout_sha256"] == committed["holdout_sha256"] == FROZEN_HOLDOUT_SHA256
    assert reprosed["split_sizes"] == committed["split_sizes"]

    def labels(document: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            {
                key: quote[key]
                for key in ("quote_id", "path", "split", "planted_anomalies", "ground_truth")
            }
            for quote in document["quotes"]
        ]

    assert labels(reprosed) == labels(committed)
    assert [quote["sha256"] for quote in reprosed["quotes"]] != [
        quote["sha256"] for quote in committed["quotes"]
    ], "the re-render should have changed the bytes, or this test proves nothing"
