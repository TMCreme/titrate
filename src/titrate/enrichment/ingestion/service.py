"""The ingestion entrypoint: a path or a reply in, a ``RawDocument`` out.

Everything above this module works in text. Dispatch happens once, here, on the
file extension, and the two supported formats (spec §1.4 excludes the rest) are
the only branch in the system that knows what a PDF is.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Final

from titrate.domain.enums import SourceType
from titrate.enrichment.ingestion.email import parse_email, strip_repeated_history
from titrate.enrichment.ingestion.pdf import DEFAULT_MIN_TEXT_CHARS, extract_pdf
from titrate.enrichment.ingestion.types import RawDocument, UnsupportedDocumentError
from titrate.infra.clock import Clock, SystemClock

__all__ = ["EMAIL_SUFFIXES", "PDF_SUFFIXES", "SUPPORTED_SUFFIXES", "ingest", "ingest_reply"]

PDF_SUFFIXES: Final = (".pdf",)
# The corpus writes email bodies as .txt; real inbound mail arrives as .eml.
EMAIL_SUFFIXES: Final = (".txt", ".eml", ".email")
SUPPORTED_SUFFIXES: Final = PDF_SUFFIXES + EMAIL_SUFFIXES

DEFAULT_REPLY_URI: Final = "reply:inbound"


def _resolve(clock: Clock | None) -> Clock:
    """The caller's clock, or wall time.

    A fresh :class:`SystemClock` rather than a module-level default instance:
    seam I1 forbids a mutable clock global, and a default argument evaluated at
    import time is exactly that shape even when the object happens to be
    stateless.
    """
    return SystemClock() if clock is None else clock


def ingest(
    path: str | Path,
    *,
    clock: Clock | None = None,
    min_text_chars: int = DEFAULT_MIN_TEXT_CHARS,
    encoding: str = "utf-8",
) -> RawDocument:
    """Read a quote document from disk.

    Dispatches on extension: ``.pdf`` through pdfplumber, ``.txt``/``.eml``/
    ``.email`` through the email parser. Anything else raises
    :class:`UnsupportedDocumentError` rather than being guessed at, because a
    spreadsheet read as text yields plausible-looking garbage.

    The positional signature is fixed by extraction, which calls ``ingest(path)``:
    every other parameter is keyword-only with a working default.
    """
    source = Path(path)
    suffix = source.suffix.lower()

    if suffix in PDF_SUFFIXES:
        return extract_pdf(source, clock=_resolve(clock), min_text_chars=min_text_chars)

    if suffix in EMAIL_SUFFIXES:
        raw = source.read_text(encoding=encoding)
        parsed = parse_email(raw)
        return RawDocument(
            source_type=SourceType.EMAIL,
            source_uri=str(source),
            text=parsed.body,
            # Not 1: an email has no pages, and a fabricated count would read as
            # a fact about the document downstream.
            page_count=None,
            extracted_at=_resolve(clock).now(),
            headers=parsed.headers,
        )

    raise UnsupportedDocumentError(str(source), suffix=suffix, supported=SUPPORTED_SUFFIXES)


def ingest_reply(
    text: str,
    thread_history: Sequence[str] = (),
    *,
    source_uri: str = DEFAULT_REPLY_URI,
    clock: Clock | None = None,
) -> RawDocument:
    """Turn a supplier's reply into a document holding only what is new.

    Two passes, in order. :func:`parse_email` removes the marked quotation — the
    ``>`` prefix, the ``On ... wrote:`` attribution, the Outlook separator — and
    :func:`strip_repeated_history` then removes any run of lines pasted verbatim
    from ``thread_history`` by a client that marked nothing at all.

    ``thread_history`` holds the earlier messages of this thread, oldest first,
    as text: our own chases as well as the supplier's previous replies, since a
    client may quote either.
    """
    parsed = parse_email(text)
    body = strip_repeated_history(parsed.body, thread_history)
    return RawDocument(
        source_type=SourceType.EMAIL,
        source_uri=source_uri,
        text=body,
        page_count=None,
        extracted_at=_resolve(clock).now(),
        headers=parsed.headers,
    )
