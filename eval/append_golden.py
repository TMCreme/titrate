#!/usr/bin/env python3
"""Reviewer corrections become permanent regression cases — spec §9.3 step 5,
spec §10.4, plan.md Prompt 39 items 1 and 2.

    python -m eval.append_golden                 # what the queue holds; writes nothing
    python -m eval.append_golden --write         # append it to the golden set
    python -m eval.append_golden --include-open  # show what is NOT ready, and why

Spec §9.3 draws five steps and ``presentation/routes/corrections.py`` implements
the first four. This module is the fifth: *the correction is appended to the
golden eval set as a new case, and the next CI run scores against it.* That
sentence is the mechanical version of "iterate on real production data", and
everything below exists to make it safe to run unattended.

------------------------------------------------------------------------------
The queue is the ``correction`` table. There is no second one.
------------------------------------------------------------------------------

plan.md item 2 says "enqueue a task appending it to the golden set". The queue
is::

    correction JOIN review_task ON review_task.status = 'RESOLVED'
      minus whatever eval/golden/extraction/corrections.json already holds,
      by content hash

which is a real queue — durable, ordered, exactly-once — and needs no table, no
migration and no broker. Three properties follow from choosing it rather than
inventing one:

* **The ready flag is the review task's own status**, so plan.md's guard ("only
  append once the review task is RESOLVED") is the queue's *definition* rather
  than a check somebody has to remember to write. A correction under a task that
  is still ``PENDING`` is invisible here, and a correction under a ``DISMISSED``
  task stays invisible for ever — a reviewer who dismissed a task did not stand
  behind what was typed under it.
* **Draining is idempotent.** The content hash is over the correction's
  *meaning*, so a re-drain, a replayed corpus, or two people running the command
  at once produce the same file.
* **Nothing writes to the repository from an HTTP handler.** The web process
  makes a row durable; a person, or CI, runs the drain and reads the diff. A
  route that appended to a committed file would be a route that needs a git
  checkout, a lock and a merge strategy.

------------------------------------------------------------------------------
Why a file of its own, beside ``cases.json`` rather than inside it
------------------------------------------------------------------------------

``eval/golden/extraction/cases.json`` is *generated*: ``eval.golden.build``
rebuilds it from ``fixtures/quotes/manifest.json`` and
``tests/eval/test_golden.py`` asserts the committed file is byte-identical to
what the builder produces. A correction appended into it would be deleted by the
next regeneration — silently, and with the regeneration looking correct.

So corrections live in ``corrections.json`` in the same directory. Same set, two
provenances, and they must not be merged: one is seeded from a corpus that can
be rebuilt, the other is evidence from production that cannot.

------------------------------------------------------------------------------
Two hashes, and the second one is the interesting half
------------------------------------------------------------------------------

``content_hash`` answers *"is this the same correction?"* — the document, the
line, the field and the corrected value. Not the reviewer, not the timestamp,
not the confidence the agent carried: those are provenance, and hashing them
would let the same correction in twice under two reviewers' names.

``field_key`` answers *"is this the same **cell**?"* — the document, the line and
the field, without the value. It is what makes a *later* correction able to
replace an earlier one instead of sitting beside it. plan.md's stated worry is a
case built from a correction that is itself later corrected; the ``RESOLVED``
gate handles the ordinary shape of that, and ``field_key`` handles the one it
cannot see — two corrections to the same cell *under the same task*, which is
exactly what happens when a reviewer fixes a price, discovers the quotation is
still incomplete, and fixes the price again before the task closes. Both arrive
in one drain, both are RESOLVED, and only the later one is true.

What survives is not simply the later case. It carries the later *answer* and the
earlier *account of what went wrong* — see :func:`inherit_provenance`, and read
it before changing anything here: the second row's ``agent_value`` is the
reviewer's own first attempt and its ``agent_confidence`` is ``1.000``, so a case
built naively from it would report the agent as confidently wrong about a value
the agent never produced. The replaced hash is recorded in ``supersedes``, so the
file says what happened rather than quietly holding one of two contradictory
truths.

------------------------------------------------------------------------------
The holdout
------------------------------------------------------------------------------

:func:`refuse_holdout` is imported from ``eval.golden.build`` and called on every
case whose source document resolves inside ``fixtures/quotes/``. A correction
made against a holdout quotation would put holdout material into a committed
file, which is a holdout that has been read, and there is no way to un-read it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Final, TextIO
from urllib.parse import unquote, urlparse

REPO_ROOT: Final = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:  # run straight from a checkout
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from sqlalchemy import select  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from eval.golden import CORPUS_ROOT, set_dir  # noqa: E402
from eval.golden.build import refuse_holdout  # noqa: E402
from titrate.domain.correction_model import Correction  # noqa: E402
from titrate.domain.models import Quote, QuoteLine  # noqa: E402
from titrate.domain.task_models import ReviewStatus, ReviewTask  # noqa: E402

__all__ = [
    "CORRECTIONS_FILENAME",
    "CORRECTIONS_VERSION",
    "DEFAULT_AUTO_ACCEPT_MIN",
    "FAILURE_KINDS",
    "HALLUCINATED",
    "MISSED",
    "WRONG",
    "AppendReport",
    "Collapsed",
    "CorrectionCase",
    "CorrectionGolden",
    "QueuedCorrection",
    "SourceRef",
    "append",
    "build_parser",
    "case_from_correction",
    "classify",
    "collapse",
    "content_hash",
    "corrections_path",
    "drain",
    "field_key",
    "inherit_provenance",
    "load_correction_cases",
    "main",
    "order_chain",
    "pending_corrections",
    "score_correction_cases",
    "source_ref",
    "write_document",
]

#: Beside ``cases.json``, never inside it. See the module docstring.
CORRECTIONS_FILENAME: Final = "corrections.json"

#: Bumped when the on-disk shape changes, for :mod:`eval.golden`'s reason: a
#: loader that read an older shape and found half the keys missing would report
#: a golden set that passes because it is empty.
CORRECTIONS_VERSION: Final = 1

#: ``config/default.yaml``'s ``confidence.auto_accept_min``. Duplicated as a
#: default rather than imported, because this module must be usable without a
#: settings object; every caller that has one passes it.
DEFAULT_AUTO_ACCEPT_MIN: Final = Decimal("0.85")

#: What went wrong, from the pair of values alone. The names are deliberately
#: about the *extractor's* failure and not about the reviewer's edit — that is
#: what makes the set worth grouping by later.
MISSED: Final = "MISSED"  # the agent had nothing; the reviewer supplied it
WRONG: Final = "WRONG"  # the agent had a value and it was the wrong one
HALLUCINATED: Final = "HALLUCINATED"  # the agent invented a value; the reviewer cleared it

FAILURE_KINDS: Final[tuple[str, ...]] = (MISSED, WRONG, HALLUCINATED)


def corrections_path(*, root: Path | None = None) -> Path:
    return set_dir("extraction", root=root) / CORRECTIONS_FILENAME


# ============================================================ the source document


def _corpus_relative(source_uri: str) -> str | None:
    """``train/quote_004.txt`` for a document committed under ``fixtures/quotes/``.

    ``Quote.source_uri`` is whatever ingested the document: an absolute path on
    the machine that ran the corpus, or a ``file://`` URI. Neither is portable,
    and a golden case pinned to ``/Users/somebody/...`` is a case that only one
    laptop can run — so the path is stored relative to the corpus root when it
    is inside it, and not stored at all when it is not.
    """
    raw = source_uri
    if "://" in raw:
        parsed = urlparse(raw)
        if parsed.scheme not in {"file", ""}:
            return None
        raw = unquote(parsed.path)
    try:
        candidate = Path(raw).resolve()
    except (OSError, ValueError):  # pragma: no cover - a path the OS refuses to parse
        return None
    try:
        return candidate.relative_to(CORPUS_ROOT).as_posix()
    except ValueError:
        return None


@dataclass(frozen=True, slots=True)
class SourceRef:
    """How a case names the document it was corrected against.

    Two shapes, and which one is used is recorded rather than inferred:

    ``digest_of == "file"``
        The document is committed under ``fixtures/quotes/``. The case stores the
        corpus-relative path and the SHA-256 of the bytes, exactly as
        :class:`eval.golden.ExtractionCase` does, and for the same reason: a
        second copy of ninety documents is a second thing that can drift.

    ``digest_of == "raw_text"``
        The document came from somewhere this repository does not hold — which is
        what "production data" means. The ingested text is embedded, because a
        case that cannot find its document is a case that silently stops being
        scored.
    """

    path: str | None
    sha256: str
    digest_of: str
    text: str | None

    @property
    def absolute(self) -> Path | None:
        return None if self.path is None else CORPUS_ROOT / self.path


def source_ref(quote: Quote) -> SourceRef:
    relative = _corpus_relative(quote.source_uri)
    if relative is not None and "/" in relative:
        # The split lives in the first path segment. Checked here rather than
        # anywhere else because this is the only place a golden case learns
        # which corpus a document belongs to.
        refuse_holdout(relative.split("/", 1)[0])
        absolute = CORPUS_ROOT / relative
        if absolute.is_file():
            return SourceRef(
                path=relative,
                sha256=hashlib.sha256(absolute.read_bytes()).hexdigest(),
                digest_of="file",
                text=None,
            )
    text = quote.raw_text or ""
    return SourceRef(
        path=None,
        sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        digest_of="raw_text",
        text=text,
    )


# ==================================================================== the hashes


def _canonical(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def content_hash(
    *,
    source_sha256: str,
    line_no: int,
    field: str,
    corrected_value: Any,  # noqa: ANN401 - a column value is genuinely open
) -> str:
    """*Is this the same correction?* — document, line, field, corrected value.

    Deliberately not the reviewer, the timestamp, the confidence or the tier.
    Those describe who was there and what the agent had believed; two reviewers
    typing the same fix into the same cell of the same document have made one
    correction, and a hash that disagreed would let it into the set twice.
    """
    return hashlib.sha256(
        _canonical(
            {
                "source_sha256": source_sha256,
                "line_no": int(line_no),
                "field": str(field),
                "corrected_value": corrected_value,
            }
        ).encode("utf-8")
    ).hexdigest()


def field_key(*, source_sha256: str, line_no: int, field: str) -> str:
    """*Is this the same cell?* — the same tuple with the value removed.

    The supersession key. See the module docstring: this is what lets a later
    correction replace an earlier one rather than contradict it in place.
    """
    return hashlib.sha256(
        _canonical(
            {"source_sha256": source_sha256, "line_no": int(line_no), "field": str(field)}
        ).encode("utf-8")
    ).hexdigest()


# ===================================================================== the case


@dataclass(frozen=True, slots=True)
class CorrectionCase:
    """One reviewer correction, as a regression case.

    Three groups of fields, and the middle group is the one plan.md asks for by
    name — *provenance metadata about where the agent went wrong*:

    * **the question** — ``source_path``/``source_sha256``/``source_text``,
      ``line_no``, ``field``, and ``corrected_value``, which is the truth;
    * **the failure** — ``agent_value``, ``agent_confidence``, ``match_tier``,
      ``failure`` and ``confidently_wrong``. Every one of these is read from the
      ``correction`` row, which captured them *before* the write overwrote them
      (see ``domain/correction_model.py``); none is recoverable afterwards;
    * **the audit trail** — who, when, under which task, and which earlier case
      this one replaced.
    """

    content_hash: str
    case_id: str
    field_key: str

    source_path: str | None
    source_sha256: str
    source_digest_of: str
    source_text: str | None
    source_type: str
    quote_ref: str
    supplier: str | None

    line_no: int
    field: str
    corrected_value: Any

    agent_value: Any
    agent_confidence: str | None
    match_tier: str | None
    failure: str
    confidently_wrong: bool

    reviewer: str | None
    review_task_id: str
    review_task_reason: str
    correction_id: str
    corrected_at: str
    supersedes: tuple[str, ...] = ()

    @property
    def absolute_source(self) -> Path | None:
        return None if self.source_path is None else CORPUS_ROOT / self.source_path

    def document_text(self) -> str | None:
        """The source document's text, from wherever this case keeps it."""
        if self.source_text is not None:
            return self.source_text
        absolute = self.absolute_source
        if absolute is None or not absolute.is_file():
            return None
        if absolute.suffix.lower() == ".pdf":
            return None  # a PDF is ingested, not read; see score_correction_cases
        return absolute.read_text(encoding="utf-8")

    def to_dict(self) -> dict[str, Any]:
        return {
            "content_hash": self.content_hash,
            "case_id": self.case_id,
            "field_key": self.field_key,
            "source_path": self.source_path,
            "source_sha256": self.source_sha256,
            "source_digest_of": self.source_digest_of,
            "source_text": self.source_text,
            "source_type": self.source_type,
            "quote_ref": self.quote_ref,
            "supplier": self.supplier,
            "line_no": self.line_no,
            "field": self.field,
            "corrected_value": self.corrected_value,
            "agent_value": self.agent_value,
            "agent_confidence": self.agent_confidence,
            "match_tier": self.match_tier,
            "failure": self.failure,
            "confidently_wrong": self.confidently_wrong,
            "reviewer": self.reviewer,
            "review_task_id": self.review_task_id,
            "review_task_reason": self.review_task_reason,
            "correction_id": self.correction_id,
            "corrected_at": self.corrected_at,
            "supersedes": list(self.supersedes),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> CorrectionCase:
        return cls(
            content_hash=str(payload["content_hash"]),
            case_id=str(payload["case_id"]),
            field_key=str(payload["field_key"]),
            source_path=_opt_str(payload.get("source_path")),
            source_sha256=str(payload["source_sha256"]),
            source_digest_of=str(payload["source_digest_of"]),
            source_text=_opt_str(payload.get("source_text")),
            source_type=str(payload.get("source_type", "")),
            quote_ref=str(payload.get("quote_ref", "")),
            supplier=_opt_str(payload.get("supplier")),
            line_no=int(payload["line_no"]),
            field=str(payload["field"]),
            corrected_value=payload.get("corrected_value"),
            agent_value=payload.get("agent_value"),
            agent_confidence=_opt_str(payload.get("agent_confidence")),
            match_tier=_opt_str(payload.get("match_tier")),
            failure=str(payload["failure"]),
            confidently_wrong=bool(payload.get("confidently_wrong", False)),
            reviewer=_opt_str(payload.get("reviewer")),
            review_task_id=str(payload.get("review_task_id", "")),
            review_task_reason=str(payload.get("review_task_reason", "")),
            correction_id=str(payload.get("correction_id", "")),
            corrected_at=str(payload.get("corrected_at", "")),
            supersedes=tuple(str(item) for item in payload.get("supersedes", ())),
        )


def _opt_str(value: Any) -> str | None:  # noqa: ANN401 - JSON scalar
    return None if value is None else str(value)


def classify(
    agent_value: Any,  # noqa: ANN401 - column values are genuinely open
    corrected_value: Any,  # noqa: ANN401
) -> str:
    """Which of the extractor's three failures this correction records.

    ``corrections.py`` never writes a row where both sides are absent — a change
    from nothing to nothing is not a change — so the fourth combination cannot
    occur and is not given a name it would never wear.
    """
    if agent_value is None:
        return MISSED
    if corrected_value is None:
        return HALLUCINATED
    return WRONG


# ============================================================== reading the queue


@dataclass(frozen=True, slots=True)
class QueuedCorrection:
    """One ``correction`` row with the three rows it needs to be understood."""

    correction: Correction
    task: ReviewTask
    line: QuoteLine
    quote: Quote

    @property
    def ready(self) -> bool:
        """spec §9.3 / plan.md item 2: RESOLVED, and nothing else.

        ``DISMISSED`` is excluded on purpose and it is not an oversight. A
        dismissal is a reviewer declining to stand behind the task; freezing
        what was typed under it as ground truth would be the project asserting
        something no human ever asserted.
        """
        return self.task.status == ReviewStatus.RESOLVED.value


def pending_corrections(
    session: Session, *, include_open: bool = False, since: datetime | None = None
) -> list[QueuedCorrection]:
    """The queue, oldest first.

    Ordered by ``created_at`` then ``id`` because order is load-bearing: when two
    corrections touch the same cell, the later one wins, and "later" has to mean
    something stable across processes.
    """
    statement = (
        select(Correction, ReviewTask, QuoteLine, Quote)
        .join(ReviewTask, ReviewTask.id == Correction.review_task_id)
        .join(QuoteLine, QuoteLine.id == Correction.quote_line_id)
        .join(Quote, Quote.id == QuoteLine.quote_id)
        .order_by(Correction.created_at, Correction.id)
    )
    if not include_open:
        statement = statement.where(ReviewTask.status == ReviewStatus.RESOLVED.value)
    if since is not None:
        statement = statement.where(Correction.created_at >= since)
    return [
        QueuedCorrection(correction=correction, task=task, line=line, quote=quote)
        for correction, task, line, quote in session.execute(statement).all()
    ]


def case_from_correction(
    queued: QueuedCorrection, *, auto_accept_min: Decimal = DEFAULT_AUTO_ACCEPT_MIN
) -> CorrectionCase:
    """One row of the queue as a case. Pure apart from reading the source file."""
    reference = source_ref(queued.quote)
    correction = queued.correction
    line_no = queued.line.line_no
    digest = content_hash(
        source_sha256=reference.sha256,
        line_no=line_no,
        field=correction.field_name,
        corrected_value=correction.corrected_value,
    )
    confidence = correction.agent_confidence
    return CorrectionCase(
        content_hash=digest,
        # Short and readable in a diff, long enough that a collision inside one
        # repository is not a thing anybody needs to think about.
        case_id=f"correction_{digest[:12]}",
        field_key=field_key(
            source_sha256=reference.sha256, line_no=line_no, field=correction.field_name
        ),
        source_path=reference.path,
        source_sha256=reference.sha256,
        source_digest_of=reference.digest_of,
        source_text=reference.text,
        source_type=queued.quote.source_type,
        quote_ref=_quote_ref(queued.quote),
        supplier=queued.quote.supplier.name if queued.quote.supplier is not None else None,
        line_no=line_no,
        field=correction.field_name,
        corrected_value=correction.corrected_value,
        agent_value=correction.agent_value,
        agent_confidence=None if confidence is None else str(confidence),
        match_tier=correction.match_tier,
        failure=classify(correction.agent_value, correction.corrected_value),
        # Spec §10.3's alert 2, restated as a property of the case: the agent was
        # at or above the auto-accept threshold and still had to be corrected.
        # Carried here so the growing set can be grouped by it without a join to
        # a database the harness does not have.
        confidently_wrong=confidence is not None and Decimal(confidence) >= auto_accept_min,
        reviewer=queued.task.resolved_by,
        review_task_id=str(queued.task.id),
        review_task_reason=queued.task.reason_code,
        correction_id=str(correction.id),
        corrected_at=correction.created_at.isoformat() if correction.created_at else "",
    )


def _quote_ref(quote: Quote) -> str:
    """A name a human recognises in a diff: the document's filename."""
    return quote.source_uri.rstrip("/").rsplit("/", 1)[-1]


# ================================================================ the append itself


@dataclass(frozen=True, slots=True)
class AppendReport:
    """What one drain did, in four disjoint groups.

    ``added + duplicates + superseded`` accounts for every ready correction, and
    ``not_ready`` for everything the queue refused to hand over. A drain that
    printed only "3 added" would hide the two it dropped.
    """

    added: tuple[CorrectionCase, ...] = ()
    duplicates: tuple[CorrectionCase, ...] = ()
    superseded: tuple[tuple[CorrectionCase, CorrectionCase], ...] = ()
    not_ready: tuple[tuple[str, str], ...] = ()
    total_cases: int = 0
    path: Path | None = None
    written: bool = False

    @property
    def changed(self) -> bool:
        return bool(self.added or self.superseded)

    def render(self) -> list[str]:
        lines = [
            f"golden corrections   {self.total_cases} case(s) in "
            f"{self.path if self.path else '(unwritten)'}",
            f"  appended           {len(self.added)}",
            f"  already present    {len(self.duplicates)}  (same content hash)",
            f"  superseded         {len(self.superseded)}  (same cell, newer value)",
            f"  not ready          {len(self.not_ready)}  (review task not RESOLVED)",
        ]
        for case in self.added:
            lines.append(
                f"    + {case.case_id}  {case.quote_ref} line {case.line_no} "
                f"{case.field}  {case.failure}"
                + ("  CONFIDENTLY WRONG" if case.confidently_wrong else "")
            )
        for old, new in self.superseded:
            lines.append(
                f"    ~ {old.case_id} -> {new.case_id}  {new.quote_ref} line {new.line_no} "
                f"{new.field}: the same cell was corrected again"
            )
        for task_id, status in self.not_ready[:10]:
            lines.append(f"    . held: review task {task_id} is {status}, not RESOLVED")
        if not self.written and self.changed:
            lines.append(
                "  nothing was written — pass --write, and read the diff before committing it."
            )
        return lines


@dataclass(frozen=True, slots=True)
class Collapsed:
    """One batch, split into the three things a batch can contain."""

    kept: tuple[CorrectionCase, ...]
    replaced: tuple[tuple[CorrectionCase, CorrectionCase], ...]
    duplicates: tuple[CorrectionCase, ...]


def inherit_provenance(older: CorrectionCase, newer: CorrectionCase) -> CorrectionCase:
    """The newer case's answer, the older case's account of what went wrong.

    This is not a nicety. When a reviewer corrects **their own earlier
    correction**, ``corrections.py`` writes a second row whose ``agent_value`` is
    the reviewer's previous entry and whose ``agent_confidence`` is ``1.000`` —
    ``REVIEWER_CONFIDENCE``, deliberately set above every provenance score spec
    §7.3 can produce. Read at face value, a case built from that row says the
    agent was wrong about a value the agent never produced, and counts as
    *confidently wrong* because a human typed something twice. It would inflate
    the one metric this project exists to instrument, with noise generated by the
    person reading it.

    The chain always begins at the agent, so the earliest link is the one that
    describes the extractor. What is true is the latest; what failed is the
    first. ``failure`` is re-derived from the pair that actually spans the chain.
    """
    return replace(
        newer,
        agent_value=older.agent_value,
        agent_confidence=older.agent_confidence,
        match_tier=older.match_tier,
        failure=classify(older.agent_value, newer.corrected_value),
        confidently_wrong=older.confidently_wrong,
    )


def _value_key(value: Any) -> str:  # noqa: ANN401 - a JSON scalar
    return _canonical({"v": value})


def order_chain(cases: Sequence[CorrectionCase]) -> list[CorrectionCase]:
    """Put one cell's corrections into the order they were actually made.

    **Timestamps cannot do this and it is worth knowing why.**
    ``correction.created_at`` defaults to ``func.now()``, which in PostgreSQL is
    the *transaction* timestamp — so two corrections written inside one
    transaction share it to the microsecond and the tie breaks on a random UUID.
    That is the ordinary case in a test and a possible one in production.

    The values order themselves. Each correction after the first records the
    previous one's corrected value as the value it replaced, so the chain is a
    path: the head is the correction nothing else produced the input to, and each
    link is found by matching ``agent_value`` to the previous ``corrected_value``.

    Ambiguity — no unique head, or a link that goes nowhere — returns the input
    order untouched rather than guessing. A wrong guess here would pick which of
    two contradictory values becomes ground truth.
    """
    if len(cases) < 2:
        return list(cases)
    produced = {_value_key(case.corrected_value) for case in cases}
    heads = [case for case in cases if _value_key(case.agent_value) not in produced]
    if len(heads) != 1:
        return list(cases)
    ordered = [heads[0]]
    pool = [case for case in cases if case is not heads[0]]
    while pool:
        wanted = _value_key(ordered[-1].corrected_value)
        following = next((case for case in pool if _value_key(case.agent_value) == wanted), None)
        if following is None:
            break
        ordered.append(following)
        pool.remove(following)
    return [*ordered, *pool]


def collapse(cases: Sequence[CorrectionCase]) -> Collapsed:
    """Keep the last case per cell, and say what happened to the rest.

    Two corrections to the same cell inside one batch are the reviewer changing
    their mind before the task closed, and only the last of them is what they
    meant — see :func:`order_chain` for what "last" means when the timestamps
    agree. Two *identical* corrections to the same cell are a duplicate, which is
    a different fact, and there the **first** is kept: the two agree about the
    answer and the first is the one nearer the agent's own attempt.
    """
    groups: dict[str, list[CorrectionCase]] = {}
    for case in cases:
        groups.setdefault(case.field_key, []).append(case)

    kept: dict[str, CorrectionCase] = {}
    replaced: list[tuple[CorrectionCase, CorrectionCase]] = []
    duplicates: list[CorrectionCase] = []
    for key, group in groups.items():
        for case in order_chain(group):
            previous = kept.get(key)
            if previous is None:
                kept[key] = case
                continue
            if previous.content_hash == case.content_hash:
                duplicates.append(case)
                continue
            surviving = inherit_provenance(previous, case)
            replaced.append((previous, surviving))
            kept[key] = surviving
    return Collapsed(tuple(kept.values()), tuple(replaced), tuple(duplicates))


def append(
    cases: Sequence[CorrectionCase],
    *,
    path: Path,
    write: bool = False,
) -> AppendReport:
    """Merge ``cases`` into the committed file. Deduplicating, and idempotent.

    Three outcomes per case, decided in this order:

    1. its ``content_hash`` is already there — a duplicate, dropped;
    2. its ``field_key`` is there under a different hash — the same cell,
       corrected again; the newer case replaces the older and records it in
       ``supersedes``;
    3. neither — appended.

    The order matters. Checking the cell first would make a re-drain look like a
    supersession of a case by itself.
    """
    document = _read(path)
    existing = [CorrectionCase.from_dict(case) for case in document.get("cases", ())]
    by_hash = {case.content_hash: case for case in existing}
    by_cell = {case.field_key: case for case in existing}

    batch = collapse(cases)
    added: list[CorrectionCase] = []
    duplicates: list[CorrectionCase] = list(batch.duplicates)
    superseded: list[tuple[CorrectionCase, CorrectionCase]] = list(batch.replaced)

    for case in batch.kept:
        if case.content_hash in by_hash:
            duplicates.append(case)
            continue
        older = by_cell.get(case.field_key)
        appended = case
        if older is not None:
            appended = replace(
                inherit_provenance(older, case),
                supersedes=(*older.supersedes, *case.supersedes, older.content_hash),
            )
            superseded.append((older, appended))
            existing = [item for item in existing if item.content_hash != older.content_hash]
            by_hash.pop(older.content_hash, None)
        existing.append(appended)
        by_hash[appended.content_hash] = appended
        by_cell[appended.field_key] = appended
        added.append(appended)

    # A cell superseded inside the batch and then again against the file is ONE
    # supersession described twice. Reported once, keyed on the pair of hashes.
    seen: set[tuple[str, str]] = set()
    unique_superseded: list[tuple[CorrectionCase, CorrectionCase]] = []
    for old, new in superseded:
        key = (old.content_hash, new.content_hash)
        if key in seen:
            continue
        seen.add(key)
        unique_superseded.append((old, new))
    superseded = unique_superseded

    ordered = sorted(existing, key=lambda case: (case.corrected_at, case.content_hash))
    if write and (added or superseded):
        write_document(ordered, path=path)

    return AppendReport(
        added=tuple(added),
        duplicates=tuple(duplicates),
        superseded=tuple(superseded),
        total_cases=len(ordered),
        path=path,
        written=bool(write and (added or superseded)),
    )


def _read(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"cases": []}
    document: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    version = int(document.get("version", 0))
    if version != CORRECTIONS_VERSION:
        raise ValueError(
            f"{path} is version {version}; this build writes version {CORRECTIONS_VERSION}. "
            "Migrate it deliberately rather than letting a drain rewrite it."
        )
    return document


def write_document(cases: Sequence[CorrectionCase], *, path: Path) -> Path:
    """Write the whole set. No timestamp in the file, for ``run_eval``'s reason:
    it must change when the cases change and never when the clock does."""
    document = {
        "set": "extraction",
        "kind": "corrections",
        "version": CORRECTIONS_VERSION,
        "seeded_from": (
            "the correction table — reviewer corrections under RESOLVED review tasks, "
            "appended by `python -m eval.append_golden --write` (spec §9.3 step 5)"
        ),
        "note": (
            "Production evidence, not a generated set. `python -m eval.golden.build` does NOT "
            "rebuild this file and must never be allowed to: these cases cannot be regenerated "
            "from fixtures/, because the thing they record is a human disagreeing with the agent."
        ),
        "count": len(cases),
        "cases": [case.to_dict() for case in cases],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return path


def load_correction_cases(*, root: Path | None = None) -> tuple[CorrectionCase, ...]:
    """Every committed correction case. An absent file is an empty set, not an error.

    Unlike the four generated sets, this one legitimately does not exist until a
    reviewer has corrected something — and a fresh checkout raising on that
    would make the harness unrunnable on day one.
    """
    path = corrections_path(root=root)
    if not path.is_file():
        return ()
    return tuple(CorrectionCase.from_dict(case) for case in _read(path).get("cases", ()))


# ==================================================================== the drain


def drain(
    session: Session,
    *,
    path: Path | None = None,
    write: bool = False,
    auto_accept_min: Decimal = DEFAULT_AUTO_ACCEPT_MIN,
    since: datetime | None = None,
) -> AppendReport:
    """Read the queue, build cases, merge them into the file.

    This is the whole of plan.md item 2. It is safe to run at any time, from any
    number of processes, against any database: what it appends is a function of
    the corrections that exist and the cases already committed.
    """
    target = path if path is not None else corrections_path()
    ready = pending_corrections(session, include_open=False, since=since)
    everything = pending_corrections(session, include_open=True, since=since)
    ready_ids = {queued.correction.id for queued in ready}
    not_ready = tuple(
        dict.fromkeys(
            (str(queued.task.id), queued.task.status)
            for queued in everything
            if queued.correction.id not in ready_ids
        )
    )
    cases = [case_from_correction(queued, auto_accept_min=auto_accept_min) for queued in ready]
    report = append(cases, path=target, write=write)
    return replace(report, not_ready=not_ready)


# ==================================================================== scoring them


@dataclass(frozen=True, slots=True)
class CorrectionGolden:
    """Every correction case re-run against the extractor that got it wrong.

    ``agreed`` is the number of cases where the extractor now produces the value
    the reviewer typed. It starts at zero by construction — every case in here is
    a field the agent got wrong — and rising is the only evidence this project
    can produce that a change to extraction improved anything on *real* data
    rather than on the corpus it was tuned against.
    """

    cases: int
    scored: int
    agreed: int
    skipped: tuple[tuple[str, str], ...]
    still_wrong: tuple[str, ...]

    @property
    def agreement(self) -> Decimal | None:
        if not self.scored:
            return None
        return (Decimal(self.agreed) / Decimal(self.scored)).quantize(Decimal("0.0001"))


async def score_correction_cases(
    cases: Sequence[CorrectionCase], *, llm: Any, limit: int | None = None
) -> CorrectionGolden:  # noqa: ANN401 - the LLM client is a Protocol
    """Re-extract each case's document and ask whether the corrected cell is right now.

    Every model call is a replayed fixture, so a case whose document was never
    extracted is *skipped and named* rather than dispatched. That is the same
    contract ``eval.run_eval.run_extraction_golden`` holds, and it is what keeps
    a growing production-fed set from acquiring a price.
    """
    from titrate.enrichment.extraction.service import ExtractionService
    from titrate.enrichment.ingestion.service import ingest
    from titrate.infra.clock import VirtualClock
    from titrate.infra.llm.errors import ReplayMissError
    from titrate.simulation.recording import SCRIPTED_START

    selected = list(cases if limit is None else cases[:limit])
    service = ExtractionService(llm)
    clock = VirtualClock(SCRIPTED_START)
    scored = 0
    agreed = 0
    skipped: list[tuple[str, str]] = []
    still_wrong: list[str] = []

    for case in selected:
        absolute = case.absolute_source
        if absolute is None or not absolute.is_file():
            skipped.append((case.case_id, "the source document is not in this checkout"))
            continue
        try:
            outcome = await service.extract(ingest(absolute, clock=clock))
        except ReplayMissError as error:
            skipped.append((case.case_id, f"no extraction fixture ({error.request_hash})"))
            continue
        line = next((item for item in outcome.document.lines if item.line_no == case.line_no), None)
        if line is None:
            skipped.append((case.case_id, f"the extractor produced no line {case.line_no}"))
            continue
        scored += 1
        produced = getattr(line, case.field, None)
        if _same_value(produced, case.corrected_value):
            agreed += 1
        else:
            still_wrong.append(
                f"{case.case_id} {case.quote_ref} line {case.line_no} {case.field}: "
                f"{produced!r}, reviewer said {case.corrected_value!r}"
            )
    return CorrectionGolden(
        cases=len(selected),
        scored=scored,
        agreed=agreed,
        skipped=tuple(skipped),
        still_wrong=tuple(still_wrong),
    )


def _same_value(produced: Any, expected: Any) -> bool:  # noqa: ANN401 - open values
    """Compare an extracted value with a stored JSON scalar.

    ``correction.corrected_value`` stores money as a string (see
    ``domain/correction_model.py``), so ``Decimal("1.2345")`` must compare equal
    to ``"1.2345"`` — numerically, not textually, or ``1.23450`` from a round
    trip through an input box would read as a disagreement.
    """
    if produced is None or expected is None:
        return produced is None and expected is None
    if isinstance(produced, Decimal):
        try:
            return produced == Decimal(str(expected))
        except (ArithmeticError, ValueError):
            return False
    if isinstance(produced, int) and not isinstance(produced, bool):
        try:
            return produced == int(str(expected))
        except (TypeError, ValueError):
            return False
    return str(produced) == str(expected)


# ========================================================================== CLI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.append_golden",
        description=__doc__,
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="append to the golden set (default: report what would be appended)",
    )
    parser.add_argument(
        "--include-open",
        action="store_true",
        help="also list corrections held back because their review task is still open",
    )
    parser.add_argument("--path", type=Path, default=None, help="corrections file to merge into")
    return parser


def main(argv: Sequence[str] | None = None, *, stdout: TextIO | None = None) -> int:
    from sqlalchemy import create_engine  # noqa: PLC0415 - only the CLI needs an engine

    from titrate.infra.config import load_settings  # noqa: PLC0415

    args = build_parser().parse_args(argv)
    out = stdout if stdout is not None else sys.stdout
    settings = load_settings()

    engine = create_engine(settings.database.url, pool_pre_ping=True, future=True)
    try:
        with Session(engine) as session:
            report = drain(
                session,
                path=args.path,
                write=args.write,
                auto_accept_min=settings.confidence.auto_accept_min,
            )
            if args.include_open:
                held = [q for q in pending_corrections(session, include_open=True) if not q.ready]
                for queued in held:
                    print(
                        f"    held: correction {queued.correction.id} on "
                        f"{queued.correction.field_name} — task {queued.task.id} is "
                        f"{queued.task.status}",
                        file=out,
                    )
    finally:
        engine.dispose()

    for line in report.render():
        print(line, file=out)
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through main()
    raise SystemExit(main())
