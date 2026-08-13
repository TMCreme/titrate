"""Structured extraction: the model's reading of a quotation, validated.

``ExtractionService.extract`` is the seam; everything else here is
implementation. The three pieces worth knowing about from outside:

* :class:`~titrate.enrichment.extraction.schema.RawExtraction` — what the model
  is constrained to emit, carrying per-field provenance;
* :func:`~titrate.enrichment.extraction.validation.validate_extraction` — the
  structural coherence checks that decide whether a repair is attempted;
* :class:`~titrate.enrichment.extraction.service.ExtractionOutcome` — the
  document, its provenance, and both model calls if a repair ran.
"""

from __future__ import annotations

from titrate.enrichment.extraction.prompts import (
    REPAIR_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    build_extraction_prompt,
    build_repair_prompt,
)
from titrate.enrichment.extraction.schema import (
    CharSpan,
    FieldProvenance,
    Provenance,
    RawExtraction,
    RawLine,
)
from titrate.enrichment.extraction.service import (
    ExtractionOutcome,
    ExtractionService,
    IngestedDocument,
    map_extraction,
)
from titrate.enrichment.extraction.validation import (
    IssueCode,
    ValidationIssue,
    validate_extraction,
)

__all__ = [
    "REPAIR_SYSTEM_PROMPT",
    "SYSTEM_PROMPT",
    "CharSpan",
    "ExtractionOutcome",
    "ExtractionService",
    "FieldProvenance",
    "IngestedDocument",
    "IssueCode",
    "Provenance",
    "RawExtraction",
    "RawLine",
    "ValidationIssue",
    "build_extraction_prompt",
    "build_repair_prompt",
    "map_extraction",
    "validate_extraction",
]
