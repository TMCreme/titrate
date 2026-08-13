"""Native-text PDF extraction. No OCR, on purpose.

pdfplumber reads the text objects a PDF already contains. A PDF that is a
photograph of a quote contains none, and this module raises
:class:`~titrate.enrichment.ingestion.types.NoTextLayerError` rather than
returning the empty string — see that class for why the distinction is
load-bearing rather than pedantic.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Final

import pdfplumber

from titrate.domain.enums import SourceType
from titrate.enrichment.ingestion.types import NoTextLayerError, RawDocument
from titrate.infra.clock import Clock

__all__ = [
    "DEFAULT_MIN_TEXT_CHARS",
    "PAGE_MARKER_RE",
    "PAGE_MARKER_TEMPLATE",
    "extract_pdf",
    "page_texts",
    "substantive_char_count",
]

# plan.md Prompt 12. Overridable per call; see service.ingest.
DEFAULT_MIN_TEXT_CHARS: Final = 50

# Page boundaries survive into the extracted text because a quote line's page is
# part of where it was found — a reviewer chasing a span needs to know which page
# to open. The marker is bracketed and lowercase so it cannot be confused with a
# supplier's own "Page 1 of 2" footer, which the document may also contain.
PAGE_MARKER_TEMPLATE: Final = "[[ page {number} of {total} ]]"
PAGE_MARKER_RE: Final = re.compile(r"^\[\[ page \d+ of \d+ \]\]$", re.MULTILINE)


def page_texts(path: Path) -> list[str]:
    """Text of each page, in reading order, one entry per page.

    ``extract_text()`` orders characters top-to-bottom then left-to-right, which
    is the reading order for every layout the corpus produces. ``layout=True`` is
    deliberately not used: it reproduces the visual grid by padding each line out
    with spaces, which triples the character count the extraction model is billed
    for and shifts every source span away from the compact text a reviewer sees.
    """
    with pdfplumber.open(path) as pdf:
        return [page.extract_text() or "" for page in pdf.pages]


def substantive_char_count(pages: list[str]) -> int:
    """Non-whitespace characters actually recovered from the document.

    Whitespace does not count, and the page markers this module inserts are not
    part of ``pages`` at all. Both matter: a ten-page scan would otherwise clear
    a fifty-character threshold on markers this module generated itself, and
    report a text layer that does not exist.
    """
    return sum(len("".join(text.split())) for text in pages)


def extract_pdf(
    path: str | Path,
    *,
    clock: Clock,
    min_text_chars: int = DEFAULT_MIN_TEXT_CHARS,
) -> RawDocument:
    """Read ``path`` as a native-text PDF.

    Raises :class:`NoTextLayerError`, naming the file, when the recovered text is
    below ``min_text_chars``.
    """
    if min_text_chars < 0:
        raise ValueError(f"min_text_chars cannot be negative; got {min_text_chars}")

    source = Path(path)
    source_uri = str(source)
    pages = page_texts(source)

    recovered = substantive_char_count(pages)
    if recovered < min_text_chars:
        raise NoTextLayerError(
            source_uri,
            extracted_chars=recovered,
            threshold=min_text_chars,
            page_count=len(pages),
        )

    total = len(pages)
    blocks = [
        f"{PAGE_MARKER_TEMPLATE.format(number=number, total=total)}\n{text.strip()}"
        for number, text in enumerate(pages, start=1)
    ]
    return RawDocument(
        source_type=SourceType.PDF,
        source_uri=source_uri,
        text="\n\n".join(blocks).strip(),
        page_count=total,
        extracted_at=clock.now(),
    )
