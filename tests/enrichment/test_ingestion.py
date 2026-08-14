"""Ingestion tests, run against the committed corpus rather than toy documents.

Four properties are load-bearing here:

1.  **Every committed PDF yields text.** The corpus is the substrate of every
    accuracy number in the project; a document ingestion silently returns empty
    for would score as an extraction failure and blame the model.
2.  **A PDF without a text layer fails loudly.** OCR is out of scope (spec §1.4,
    §12), so this is the designed boundary of the system. The test builds a real
    image-only PDF with reportlab rather than asserting on a mock, because what
    is being checked is what pdfplumber does with one.
3.  **Quoted history never re-enters the pipeline.** A chase thread that
    re-ingests round 1 hands the extractor two answers to the same question.
4.  **An email missing the RFC 5322 header/body separator still yields its
    body.** This is why the parser uses compat32, and it is tested on hand-built
    documents rather than corpus ones: the corpus emits the separator now, so
    coupling the two would leave the tolerance untested and deletable.
"""

from __future__ import annotations

import inspect
import zlib
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pdfplumber
import pytest
from PIL import Image, ImageDraw
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from titrate.domain.enums import SourceType
from titrate.enrichment.ingestion import service
from titrate.enrichment.ingestion.email import (
    MIN_REPEATED_BLOCK_LINES,
    ParsedEmail,
    parse_email,
    strip_quoted_reply,
    strip_repeated_history,
)
from titrate.enrichment.ingestion.pdf import (
    DEFAULT_MIN_TEXT_CHARS,
    PAGE_MARKER_RE,
    extract_pdf,
    substantive_char_count,
)
from titrate.enrichment.ingestion.service import ingest, ingest_reply
from titrate.enrichment.ingestion.types import (
    NoTextLayerError,
    RawDocument,
    UnsupportedDocumentError,
)
from titrate.infra.clock import VirtualClock

REPO_ROOT = Path(__file__).resolve().parents[2]
CORPUS_ROOT = REPO_ROOT / "fixtures" / "quotes"

CORPUS_PDFS = sorted(CORPUS_ROOT.rglob("*.pdf"))
CORPUS_EMAILS = sorted(CORPUS_ROOT.rglob("*.txt"))

# A fixed instant, far from any wall clock, so a test asserting on it cannot pass
# by accident against a real one.
FROZEN_NOW = datetime(2026, 3, 2, 9, 0, tzinfo=UTC)

# Comfortably above DEFAULT_MIN_TEXT_CHARS, so a test about something else does
# not trip the no-text-layer threshold.
SAMPLE_LINES = [
    "QUOTATION Ref: ACME-26-0001",
    "1 paracetamol 500 mg tablet 5,000 units USD 0.0123 24 months",
]


@pytest.fixture
def clock() -> VirtualClock:
    return VirtualClock(FROZEN_NOW)


# --------------------------------------------------------------- PDF builders


def _text_pdf(path: Path, *, lines: list[str], pages: int = 1) -> Path:
    """A native-text PDF: the text is drawn as text objects."""
    pdf = canvas.Canvas(str(path), pagesize=A4, invariant=1)
    for _ in range(pages):
        pdf.setFont("Helvetica", 11)
        y = A4[1] - 60
        for line in lines:
            pdf.drawString(40, y, line)
            y -= 16
        pdf.showPage()
    pdf.save()
    return path


def _image_only_pdf(path: Path, *, pages: int = 1) -> Path:
    """A PDF whose every page is a raster image — a scan, in other words.

    Nothing on the page is a text object, which is precisely the document class
    spec §1.4 excludes. The bitmap is drawn rather than loaded so the test needs
    no committed binary fixture.
    """
    picture = Image.new("RGB", (900, 1200), "white")
    pen = ImageDraw.Draw(picture)
    for row in range(12):
        top = 80 + row * 60
        pen.rectangle((60, top, 60 + 40 * (row % 17 + 6), top + 22), fill="black")
    reader = ImageReader(picture)

    pdf = canvas.Canvas(str(path), pagesize=A4, invariant=1)
    for _ in range(pages):
        pdf.drawImage(reader, 30, 30, width=A4[0] - 60, height=A4[1] - 60)
        pdf.showPage()
    pdf.save()
    return path


def test_the_image_only_pdf_really_has_no_text_objects(tmp_path: Path) -> None:
    """The negative fixture is only worth anything if it is genuinely image-only.

    A builder that quietly drew a caption would make every assertion below pass
    for the wrong reason, so the bitmap is checked with pdfplumber directly
    before it is used to test the error path.
    """
    scan = _image_only_pdf(tmp_path / "scan.pdf")
    with pdfplumber.open(scan) as pdf:
        assert [page.extract_text() or "" for page in pdf.pages] == [""]
        assert pdf.pages[0].images, "the page should carry a raster image"
    assert zlib.crc32(scan.read_bytes()) != 0  # the file is non-empty


# ------------------------------------------------------------- the corpus PDFs


@pytest.mark.parametrize("path", CORPUS_PDFS, ids=lambda p: p.parent.name + "/" + p.name)
def test_every_corpus_pdf_yields_text(path: Path, clock: VirtualClock) -> None:
    document = ingest(path, clock=clock)

    assert document.source_type is SourceType.PDF
    assert document.source_uri == str(path)
    assert document.page_count is not None and document.page_count >= 1
    assert document.headers == {}

    body = PAGE_MARKER_RE.sub("", document.text)
    assert body.strip(), f"{path} extracted to nothing but page markers"
    assert len("".join(body.split())) >= DEFAULT_MIN_TEXT_CHARS
    assert any(char.isdigit() for char in body), "a quote with no digits is not a quote"


def test_corpus_pdfs_exist() -> None:
    """Guard the parametrisation: an empty corpus would make the sweep vacuous."""
    assert len(CORPUS_PDFS) == 72
    assert len(CORPUS_EMAILS) == 48


def test_page_markers_are_inserted_once_per_page(tmp_path: Path, clock: VirtualClock) -> None:
    path = _text_pdf(
        tmp_path / "three.pdf",
        lines=["QUOTATION Ref: ACME-26-0001", "1 paracetamol 500 mg tablet 10,000 USD 0.0123"],
        pages=3,
    )
    document = ingest(path, clock=clock)

    assert document.page_count == 3
    markers = PAGE_MARKER_RE.findall(document.text)
    assert len(markers) == 3
    assert markers[0] == "[[ page 1 of 3 ]]"
    assert markers[-1] == "[[ page 3 of 3 ]]"
    assert document.text.startswith("[[ page 1 of 3 ]]")
    # Reading order: page 2's marker precedes page 3's content.
    assert document.text.index("[[ page 2 of 3 ]]") < document.text.index("[[ page 3 of 3 ]]")


def test_reading_order_is_preserved(tmp_path: Path, clock: VirtualClock) -> None:
    lines = [f"{n} line item number {n} priced at USD 0.{n:02d}" for n in range(1, 9)]
    path = _text_pdf(tmp_path / "ordered.pdf", lines=lines)
    text = ingest(path, clock=clock).text
    positions = [text.index(f"line item number {n}") for n in range(1, 9)]
    assert positions == sorted(positions)


# --------------------------------------------------------- the OCR boundary


def test_image_only_pdf_raises_no_text_layer_error(tmp_path: Path, clock: VirtualClock) -> None:
    scan = _image_only_pdf(tmp_path / "scanned_quote.pdf")

    with pytest.raises(NoTextLayerError) as raised:
        ingest(scan, clock=clock)

    error = raised.value
    assert "scanned_quote.pdf" in str(error), "the error must name the file"
    assert error.source_uri == str(scan)
    assert error.extracted_chars == 0
    assert error.threshold == DEFAULT_MIN_TEXT_CHARS
    assert error.page_count == 1
    assert "OCR" in str(error), "the message should say why this is not a bug"


def test_page_markers_cannot_carry_a_scan_over_the_threshold(
    tmp_path: Path, clock: VirtualClock
) -> None:
    """Twelve pages of markers is >50 characters. It must not count as text.

    This is the failure mode the threshold exists to catch: a marker-only
    document that clears a character count the document itself never met.
    """
    scan = _image_only_pdf(tmp_path / "long_scan.pdf", pages=12)

    with pytest.raises(NoTextLayerError) as raised:
        extract_pdf(scan, clock=clock)

    assert raised.value.extracted_chars == 0
    assert raised.value.page_count == 12


def test_the_threshold_is_configurable(tmp_path: Path, clock: VirtualClock) -> None:
    sparse = _text_pdf(tmp_path / "sparse.pdf", lines=["USD 12.50"])

    with pytest.raises(NoTextLayerError) as raised:
        ingest(sparse, clock=clock)
    assert raised.value.threshold == DEFAULT_MIN_TEXT_CHARS
    assert 0 < raised.value.extracted_chars < DEFAULT_MIN_TEXT_CHARS

    relaxed = ingest(sparse, clock=clock, min_text_chars=4)
    assert "12.50" in relaxed.text


def test_a_document_exactly_at_the_threshold_is_accepted(
    tmp_path: Path, clock: VirtualClock
) -> None:
    """The boundary is pinned separately from the interior: `<` and not `<=`."""
    body = "A" * DEFAULT_MIN_TEXT_CHARS
    path = _text_pdf(tmp_path / "exact.pdf", lines=[body])
    document = extract_pdf(path, clock=clock)
    assert substantive_char_count([body]) == DEFAULT_MIN_TEXT_CHARS
    assert body in document.text

    with pytest.raises(NoTextLayerError):
        extract_pdf(path, clock=clock, min_text_chars=DEFAULT_MIN_TEXT_CHARS + 1)


def test_substantive_char_count_ignores_whitespace() -> None:
    assert substantive_char_count(["   \n\t  \n"]) == 0
    assert substantive_char_count(["ab c", " d\n"]) == 4


def test_negative_threshold_is_a_programming_error(tmp_path: Path, clock: VirtualClock) -> None:
    path = _text_pdf(tmp_path / "ok.pdf", lines=["quotation reference ACME-26-0001, USD 0.0123"])
    with pytest.raises(ValueError, match="min_text_chars"):
        extract_pdf(path, clock=clock, min_text_chars=-1)


# ------------------------------------------------------------ email fixtures


@pytest.mark.parametrize("path", CORPUS_EMAILS, ids=lambda p: p.parent.name + "/" + p.name)
def test_every_corpus_email_yields_headers_and_a_body(path: Path, clock: VirtualClock) -> None:
    document = ingest(path, clock=clock)

    assert document.source_type is SourceType.EMAIL
    assert document.page_count is None, "an email has no pages; 1 would be invented"
    assert document.text.strip()
    subject = document.header("subject")
    assert subject is not None and subject.startswith("Quotation")
    assert document.header("from") is not None
    assert document.header("DATE") is not None, "header lookup is case-insensitive"

    parsed = parse_email(path.read_text())
    assert parsed.from_address is not None and "@" in parsed.from_address
    assert parsed.date is not None and parsed.date.tzinfo is not None
    assert not parsed.date_is_malformed

    # Nothing of the body may be lost. This used to assert that "From:" was
    # *absent* from the text, which recorded a container defect as if it were
    # correct: the corpus emitted no blank line between headers and body, so a
    # prose letterhead opening "From: … / To: …" was read as a continuation of
    # the header block and vanished. The separator is emitted now, so the
    # letterhead is body and must survive — and the strictly stronger claim is
    # that the ingested text *is* the payload, whatever it happens to contain.
    envelope, separator, payload = path.read_text().partition("\n\n")
    assert separator, "the corpus must emit the RFC 5322 header/body separator"
    assert envelope, "an email with no header block would make the split vacuous"
    assert document.text.strip() == payload.strip()


def test_email_headers_are_read_only(clock: VirtualClock) -> None:
    document = ingest(CORPUS_EMAILS[0], clock=clock)
    with pytest.raises(TypeError):
        document.headers["from"] = "attacker@example"  # type: ignore[index]


# ------------------------------------------- the missing header/body separator
#
# `parse_email` uses the compat32 policy for exactly one reason: real mail omits
# the blank line RFC 5322 requires between the headers and the body, and the body
# has to be recovered rather than lost. The committed corpus used to be the thing
# that exercised this — it shipped 48 emails with no separator — and it no longer
# is, so the tolerance would have gone untested and could have been deleted by a
# refactor with the whole suite still green. These documents are therefore built
# by hand: the parser's tolerance and the corpus's correctness are two different
# claims and must not share a fixture.

MALFORMED = (
    "From: Sales Desk <sales@acme-pharma.example>\n"
    "To: Axmed Procurement <procurement@axmed.example>\n"
    "Subject: Quotation ACME-26-0001\n"
    "Date: Wed, 04 Feb 2026 09:12:00 +0000\n"
    # No blank line here. This is the defect.
    "ACME PHARMA LIMITED, Nairobi\n"
    "1 paracetamol 500 mg tablet 5,000 units at USD 0.0123, 24 months shelf life\n"
)


def test_an_email_missing_the_separator_still_yields_its_body() -> None:
    parsed = parse_email(MALFORMED)

    assert parsed.from_address == "sales@acme-pharma.example"
    assert parsed.subject == "Quotation ACME-26-0001"
    assert parsed.date is not None
    assert parsed.body == (
        "ACME PHARMA LIMITED, Nairobi\n"
        "1 paracetamol 500 mg tablet 5,000 units at USD 0.0123, 24 months shelf life"
    )


def test_the_missing_separator_is_recorded_as_a_defect_not_guessed_around() -> None:
    """The recovery is the stdlib parser noticing, not this code pattern-matching.

    Asserted through the parser directly, because "compat32 records the defect and
    carries on" is the premise the whole email path rests on: if a future policy
    change made the parser raise or restructure instead, the assertion above could
    still pass for a different reason.
    """
    from email.errors import MissingHeaderBodySeparatorDefect
    from email.parser import Parser

    message = Parser().parsestr(MALFORMED)
    assert any(
        isinstance(defect, MissingHeaderBodySeparatorDefect) for defect in message.defects
    ), message.defects


def test_ingesting_a_separatorless_email_from_disk_recovers_the_body(
    tmp_path: Path, clock: VirtualClock
) -> None:
    path = tmp_path / "no_separator.txt"
    path.write_text(MALFORMED, encoding="utf-8")

    document = ingest(path, clock=clock)

    assert document.source_type is SourceType.EMAIL
    assert document.header("subject") == "Quotation ACME-26-0001"
    assert "ACME PHARMA LIMITED, Nairobi" in document.text
    assert "0.0123" in document.text


def test_without_the_separator_a_header_shaped_first_body_line_is_swallowed(
    tmp_path: Path, clock: VirtualClock
) -> None:
    """Why the corpus must emit the separator, stated as a test rather than a note.

    The tolerance above has a limit that no parser can work around: with no blank
    line, a body opening ``From: …`` is indistinguishable from a continued header
    block, so a prose letterhead disappears *and* overwrites the envelope's own
    ``From:``. The corpus emits the separator now, and this pins what that buys —
    the same document with the blank line keeps its letterhead and its sender.
    """
    letterhead = "From: ACME PHARMA LIMITED, Nairobi\nTo: Whom It May Concern\n"
    body = "1 paracetamol 500 mg tablet 5,000 units at USD 0.0123\n"
    envelope = "From: Sales Desk <sales@acme-pharma.example>\nSubject: Quotation ACME-26-0001\n"

    swallowed = parse_email(envelope + letterhead + "\n" + body)
    assert "ACME PHARMA LIMITED" not in swallowed.body
    # The letterhead's "From:" won, so supplier resolution would look up a
    # sender the message never had.
    assert swallowed.from_address != "sales@acme-pharma.example"

    path = tmp_path / "with_separator.txt"
    path.write_text(envelope + "\n" + letterhead + body, encoding="utf-8")
    document = ingest(path, clock=clock)
    assert "ACME PHARMA LIMITED, Nairobi" in document.text
    assert document.header("from") == "Sales Desk <sales@acme-pharma.example>"


# ------------------------------------------------------- header edge cases


HEADED = """From: Sales Desk <sales@acme-pharma.example>
To: Axmed Procurement <procurement@axmed.example>
Subject: RE: Quotation ACME-26-0001
Date: {date}

Shelf life on line 2 is 36 months from despatch.
"""


def test_missing_date_header_is_absence_not_failure() -> None:
    raw = (
        "From: Sales Desk <sales@acme-pharma.example>\n"
        "Subject: RE: Quotation ACME-26-0001\n"
        "\n"
        "Unit price is USD 0.4589.\n"
    )
    parsed = parse_email(raw)

    assert parsed.date is None
    assert parsed.date_raw is None
    assert not parsed.date_is_malformed
    assert parsed.subject == "RE: Quotation ACME-26-0001"
    assert parsed.from_address == "sales@acme-pharma.example"
    assert parsed.body == "Unit price is USD 0.4589."


@pytest.mark.parametrize(
    "raw_date",
    [
        "not a date at all",
        "32 Feb 2026 99:99:99 +0000",
        "Wed, 04 Feb 20",
        "",
        "   ",
        "yesterday afternoon",
    ],
)
def test_malformed_date_header_never_raises(raw_date: str) -> None:
    parsed = parse_email(HEADED.format(date=raw_date))

    assert parsed.date is None
    assert parsed.body == "Shelf life on line 2 is 36 months from despatch."
    # A sent-but-unreadable date is a different fact from no date at all, and the
    # difference survives parsing. An empty header is absence: there is nothing
    # there to have got wrong.
    assert (parsed.date_raw or "").strip() == raw_date.strip()
    assert parsed.date_is_malformed is bool(raw_date.strip())


@pytest.mark.parametrize(
    ("raw_date", "expected"),
    [
        ("Wed, 04 Feb 2026 01:00:00 +0000", datetime(2026, 2, 4, 1, 0, tzinfo=UTC)),
        ("Wed, 04 Feb 2026 03:00:00 +0200", datetime(2026, 2, 4, 1, 0, tzinfo=UTC)),
        # -0000 is RFC 5322 for "time zone unknown" and parses naive. A naive
        # datetime must never escape this layer (AGENT_CONTRACT §8).
        ("Wed, 04 Feb 2026 01:00:00 -0000", datetime(2026, 2, 4, 1, 0, tzinfo=UTC)),
    ],
)
def test_well_formed_dates_normalise_to_aware_utc(raw_date: str, expected: datetime) -> None:
    parsed = parse_email(HEADED.format(date=raw_date))
    assert parsed.date == expected
    assert parsed.date is not None and parsed.date.tzinfo is not None


def test_missing_from_header_leaves_the_address_absent() -> None:
    parsed = parse_email("Subject: Quotation\n\nUnit price USD 1.00 for 500 units.\n")
    assert parsed.from_address is None
    assert parsed.from_name is None
    assert parsed.subject == "Quotation"


def test_body_without_headers_is_not_mistaken_for_one() -> None:
    """A first line of ``Word: value`` is body text, not a header.

    The stdlib parser would read ``Regarding:`` as a header and delete the line
    from the body — losing the supplier's own quote reference.
    """
    raw = "Regarding: your enquiry of 3 February\n\nWe confirm USD 0.4589 per unit.\n"
    parsed = parse_email(raw)

    assert not parsed.has_headers
    assert parsed.body.startswith("Regarding: your enquiry")
    assert "0.4589" in parsed.body


# ------------------------------------------------ quoted-reply stripping


ROUND_ONE = """Dear Colleague,

We are pleased to quote paracetamol 500 mg tablet at USD 0.0123 per unit,
quantity 250,000, shelf life 24 months, delivery 45 days.

Kind regards,
Export Sales Desk
"""

CHASE = """Dear Export Sales Desk,

Please confirm the incoterms and the pack size for the line quoted.

Kind regards,
Axmed Procurement
"""

ROUND_TWO = """From: Export Sales Desk <sales@acme-pharma.example>
To: Axmed Procurement <procurement@axmed.example>
Subject: RE: Quotation ACME-26-0001
Date: Fri, 06 Feb 2026 08:15:00 +0000

Incoterms are CIF and the pack size is 1,000 tablets per carton.

On Thu, 5 Feb 2026 at 09:00, Axmed Procurement <procurement@axmed.example>
wrote:
> Dear Export Sales Desk,
>
> Please confirm the incoterms and the pack size for the line quoted.
>
> > We are pleased to quote paracetamol 500 mg tablet at USD 0.0123 per unit,
> > quantity 250,000, shelf life 24 months, delivery 45 days.
"""


def test_two_round_thread_yields_only_the_new_content(clock: VirtualClock) -> None:
    document = ingest_reply(ROUND_TWO, [ROUND_ONE, CHASE], clock=clock)

    assert document.text == "Incoterms are CIF and the pack size is 1,000 tablets per carton."
    for stale in ("0.0123", "250,000", "24 months", "Please confirm the incoterms"):
        assert stale not in document.text, f"round-one content {stale!r} was re-ingested"
    assert document.source_type is SourceType.EMAIL
    assert document.header("subject") == "RE: Quotation ACME-26-0001"


@pytest.mark.parametrize(
    "quoted_marker",
    [
        "> Please confirm the incoterms and the pack size.",
        "On Thu, 5 Feb 2026 at 09:00, Axmed Procurement <procurement@axmed.example> wrote:",
        "-----Original Message-----",
        "----- Forwarded message -----",
    ],
)
def test_each_quotation_marker_starts_the_history(quoted_marker: str) -> None:
    body = f"Incoterms are CIF.\n\n{quoted_marker}\nPlease confirm the incoterms.\n"
    new, quoted = strip_quoted_reply(body)

    assert new == "Incoterms are CIF."
    assert quoted.startswith(quoted_marker.strip())


def test_a_folded_attribution_line_is_still_recognised() -> None:
    body = (
        "Confirmed: 36 months.\n\n"
        "On Thu, 5 Feb 2026 at 09:00, Axmed Procurement\n"
        "<procurement@axmed.example>\n"
        "wrote:\n"
        "Original text nobody should re-read.\n"
    )
    new, quoted = strip_quoted_reply(body)

    assert new == "Confirmed: 36 months."
    assert "nobody should re-read" in quoted


def test_a_sentence_about_writing_is_not_an_attribution_line() -> None:
    """``On ...`` only cuts when the line really ends in ``wrote:``.

    Over-eager detection silently truncates a quote, which is the same class of
    damage as not stripping at all but harder to notice.
    """
    body = (
        "On 12 January our factory wrote to the ministry about this batch.\n"
        "Unit price remains USD 0.4589 and shelf life is 36 months.\n"
    )
    new, quoted = strip_quoted_reply(body)

    assert quoted == ""
    assert "0.4589" in new
    assert new.startswith("On 12 January")


def test_an_unquoted_reply_is_returned_whole() -> None:
    new, quoted = strip_quoted_reply("Confirmed, 36 months and CIF.")
    assert new == "Confirmed, 36 months and CIF."
    assert quoted == ""


def test_quoted_history_is_kept_as_evidence() -> None:
    parsed = parse_email(ROUND_TWO)
    assert isinstance(parsed, ParsedEmail)
    assert "Please confirm the incoterms" in parsed.quoted_history
    assert "Please confirm the incoterms" not in parsed.body


# --------------------------------------- unmarked history pasted as plain text


def test_a_pasted_block_with_no_markers_is_still_dropped(clock: VirtualClock) -> None:
    """Some clients paste the previous message with no ``>`` and no attribution."""
    reply = "Incoterms are CIF.\n\n" + ROUND_ONE
    document = ingest_reply(reply, [ROUND_ONE], clock=clock)

    assert document.text == "Incoterms are CIF."
    assert "0.0123" not in document.text


def test_a_repeated_sign_off_survives() -> None:
    """One repeated line is a habit, not a quotation.

    Dropping every line seen before would delete "Kind regards" from every reply
    in the thread, and then the line above it, and so on.
    """
    reply = "Unit price revised to USD 0.0119.\n\nKind regards,\nExport Sales Desk\n"
    kept = strip_repeated_history(reply, [ROUND_ONE])

    assert "Kind regards," in kept
    assert "Export Sales Desk" in kept
    assert "0.0119" in kept


def test_the_repeated_block_threshold_is_the_documented_one() -> None:
    history = ["alpha line\nbeta line\ngamma line\ndelta line\n"]
    two_lines = "New: USD 1.00\n\nalpha line\nbeta line\n"
    three_lines = "New: USD 1.00\n\nalpha line\nbeta line\ngamma line\n"

    assert MIN_REPEATED_BLOCK_LINES == 3
    assert "alpha line" in strip_repeated_history(two_lines, history)
    assert strip_repeated_history(three_lines, history) == "New: USD 1.00"


def test_no_history_leaves_the_reply_untouched() -> None:
    assert strip_repeated_history("Only this.", []) == "Only this."
    assert strip_repeated_history("Only this.", "") == "Only this."


def test_ingest_reply_accepts_a_bare_body(clock: VirtualClock) -> None:
    document = ingest_reply("Shelf life is 36 months.", clock=clock)
    assert document.text == "Shelf life is 36 months."
    assert document.headers == {}
    assert document.source_uri == service.DEFAULT_REPLY_URI


def test_ingest_reply_takes_a_caller_supplied_uri(clock: VirtualClock) -> None:
    document = ingest_reply("Confirmed.", (), source_uri="quote:abc/round:2", clock=clock)
    assert document.source_uri == "quote:abc/round:2"


# ------------------------------------------------------------------ the clock


def test_extracted_at_comes_from_the_injected_clock_for_pdfs(
    tmp_path: Path, clock: VirtualClock
) -> None:
    path = _text_pdf(tmp_path / "clocked.pdf", lines=SAMPLE_LINES)

    first = ingest(path, clock=clock)
    assert first.extracted_at == FROZEN_NOW

    clock.advance(timedelta(days=3, hours=4))
    second = ingest(path, clock=clock)
    assert second.extracted_at == FROZEN_NOW + timedelta(days=3, hours=4)
    assert second.extracted_at == clock.now()


def test_extracted_at_comes_from_the_injected_clock_for_email_and_replies(
    clock: VirtualClock,
) -> None:
    assert ingest(CORPUS_EMAILS[0], clock=clock).extracted_at == FROZEN_NOW
    assert ingest_reply(ROUND_TWO, [ROUND_ONE], clock=clock).extracted_at == FROZEN_NOW

    clock.advance(timedelta(hours=48))
    assert ingest_reply("Confirmed.", clock=clock).extracted_at == clock.now()


def test_a_naive_extracted_at_is_refused() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        RawDocument(
            source_type=SourceType.EMAIL,
            source_uri="x",
            text="y",
            page_count=None,
            extracted_at=datetime(2026, 3, 2, 9, 0),  # noqa: DTZ001 - the point of the test
        )


# ----------------------------------------------------------------- dispatch


def test_unknown_extensions_are_refused_rather_than_guessed(
    tmp_path: Path, clock: VirtualClock
) -> None:
    book = tmp_path / "quote.xlsx"
    book.write_bytes(b"PK\x03\x04not really a spreadsheet")

    with pytest.raises(UnsupportedDocumentError) as raised:
        ingest(book, clock=clock)

    assert raised.value.suffix == ".xlsx"
    assert ".pdf" in str(raised.value)


def test_extensions_are_matched_case_insensitively(tmp_path: Path, clock: VirtualClock) -> None:
    path = _text_pdf(tmp_path / "SHOUTY.PDF", lines=SAMPLE_LINES)
    assert ingest(path, clock=clock).source_type is SourceType.PDF


def test_eml_is_ingested_as_email(tmp_path: Path, clock: VirtualClock) -> None:
    path = tmp_path / "reply.eml"
    path.write_text(HEADED.format(date="Fri, 06 Feb 2026 08:15:00 +0000"))
    document = ingest(path, clock=clock)

    assert document.source_type is SourceType.EMAIL
    assert document.header("subject") == "RE: Quotation ACME-26-0001"


def test_ingest_keeps_the_signature_extraction_depends_on(
    tmp_path: Path, clock: VirtualClock
) -> None:
    """``ingest(path)`` is a cross-agent seam: one positional argument, no more.

    Extraction calls it with a bare path. Every other parameter must stay
    keyword-only and defaulted, so this asserts the shape rather than trusting it.
    """
    parameters = list(inspect.signature(ingest).parameters.values())
    assert parameters[0].name == "path"
    assert parameters[0].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert parameters[0].default is inspect.Parameter.empty
    for parameter in parameters[1:]:
        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
        assert parameter.default is not inspect.Parameter.empty

    path = _text_pdf(tmp_path / "bare.pdf", lines=SAMPLE_LINES)
    document = ingest(path)  # no clock: the default is wall time, not a failure
    assert document.text
    assert document.extracted_at.tzinfo is not None

    reply = list(inspect.signature(ingest_reply).parameters.values())
    assert [p.name for p in reply[:2]] == ["text", "thread_history"]
    assert reply[1].default == ()
