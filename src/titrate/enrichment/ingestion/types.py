"""What ingestion produces, and the errors it is allowed to raise.

``RawDocument`` is the only thing extraction ever sees: by the time a document
reaches the model it is text, and nothing downstream knows whether that text came
out of a PDF or off an email body. The two fields that are *not* text —
``page_count`` and ``headers`` — exist because they are evidence a later stage
cannot recover from the string (a three-page quote whose page 2 is blank, a
``From:`` address that identifies the supplier).

``extracted_at`` comes from an injected :class:`~titrate.infra.clock.Clock`.
Ingestion is replayed in the demo against virtual time, so a wall-clock read here
would stamp documents with instants that sit outside the simulated timeline.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from types import MappingProxyType

from titrate.domain.enums import SourceType

__all__ = [
    "IngestionError",
    "NoTextLayerError",
    "RawDocument",
    "UnsupportedDocumentError",
]


class IngestionError(RuntimeError):
    """Base class for every failure ingestion raises deliberately."""


class NoTextLayerError(IngestionError):
    """A PDF carried no usable text layer.

    Spec §1.4 and §12 put OCR out of scope. That makes this the *designed*
    boundary of the system rather than a bug to paper over, and it is a typed
    error rather than an empty ``RawDocument`` for one reason: an empty document
    is indistinguishable downstream from a quote whose supplier sent nothing
    useful. The first is "we cannot read this, a human must"; the second is
    "chase the supplier". Confusing them would have the agent politely chasing a
    supplier who already sent a complete, perfectly legible scan.
    """

    def __init__(
        self,
        source_uri: str,
        *,
        extracted_chars: int,
        threshold: int,
        page_count: int,
    ) -> None:
        self.source_uri = source_uri
        self.extracted_chars = extracted_chars
        self.threshold = threshold
        self.page_count = page_count
        super().__init__(
            f"{source_uri}: no usable text layer — {extracted_chars} extractable "
            f"characters across {page_count} page(s), below the {threshold}-character "
            f"threshold. OCR is out of scope (spec §1.4, §12), so this document needs "
            f"a human rather than an extraction attempt."
        )


class UnsupportedDocumentError(IngestionError):
    """A file whose extension ingestion does not handle.

    Spreadsheets are out of scope alongside OCR (spec §1.4); anything else is
    simply unknown. Named separately from :class:`NoTextLayerError` because the
    remedy differs: this one is a routing mistake, not a document defect.
    """

    def __init__(self, source_uri: str, *, suffix: str, supported: tuple[str, ...]) -> None:
        self.source_uri = source_uri
        self.suffix = suffix
        self.supported = supported
        shown = f"{suffix!r}" if suffix else "no extension"
        super().__init__(
            f"{source_uri}: cannot ingest {shown}; supported extensions are {', '.join(supported)}"
        )


@dataclass(frozen=True, slots=True)
class RawDocument:
    """A document reduced to text, with the provenance needed to audit it.

    ``page_count`` is ``None`` for email — an email has no pages, and 1 would be
    a fabricated fact. ``headers`` is empty for PDFs for the same reason.
    """

    source_type: SourceType
    source_uri: str
    text: str
    page_count: int | None
    extracted_at: datetime
    headers: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        when = self.extracted_at
        if when.tzinfo is None or when.tzinfo.utcoffset(when) is None:
            raise ValueError(f"RawDocument.extracted_at must be timezone-aware; got naive {when!r}")
        if self.page_count is not None and self.page_count < 0:
            raise ValueError(f"RawDocument.page_count cannot be negative; got {self.page_count}")
        # Read-only view: a document is evidence, and a caller that mutates the
        # headers of a shared instance changes what a later audit sees.
        object.__setattr__(self, "headers", MappingProxyType(dict(self.headers)))

    def header(self, name: str) -> str | None:
        """The named header, case-insensitively, or ``None`` if it was not sent."""
        return self.headers.get(name.lower())
