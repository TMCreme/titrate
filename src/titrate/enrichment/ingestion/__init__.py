"""PDF and email ingestion into RawDocument.

``ingest(path)`` is the seam every later stage uses; the modules below it are
implementation. OCR is out of scope (spec §1.4, §12) and a PDF without a text
layer raises :class:`NoTextLayerError` rather than returning empty text.
"""

from __future__ import annotations

from titrate.enrichment.ingestion.email import ParsedEmail, parse_email, strip_quoted_reply
from titrate.enrichment.ingestion.pdf import DEFAULT_MIN_TEXT_CHARS, extract_pdf
from titrate.enrichment.ingestion.service import ingest, ingest_reply
from titrate.enrichment.ingestion.types import (
    IngestionError,
    NoTextLayerError,
    RawDocument,
    UnsupportedDocumentError,
)

__all__ = [
    "DEFAULT_MIN_TEXT_CHARS",
    "IngestionError",
    "NoTextLayerError",
    "ParsedEmail",
    "RawDocument",
    "UnsupportedDocumentError",
    "extract_pdf",
    "ingest",
    "ingest_reply",
    "parse_email",
    "strip_quoted_reply",
]
