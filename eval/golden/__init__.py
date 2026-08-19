"""The golden sets — spec §10.4, plan.md Prompt 38.

Four directories, each holding a ``cases.json`` and, where a case needs a
document of its own, the document beside it::

    eval/golden/extraction/     source document + ground truth
    eval/golden/matching/       product text + correct catalogue id
    eval/golden/policy/         serialised AgentState + expected Action
    eval/golden/conversations/  frozen multi-round traces

**These are committed artefacts, not derived ones.** ``eval/golden/build.py``
regenerates them from ``fixtures/`` and prints a diff summary, but the files in
the tree are what the harness reads and what a reviewer diffs. Regenerating and
committing without reading the diff is how a golden set stops holding anything
down.

Three things are deliberately *not* embedded, each for a stated reason:

* **The source documents of the extraction set.** They are PDFs and emails
  already committed under ``fixtures/quotes/``; a second copy would be 90 files
  that can drift from the first. Each case names the path and pins the SHA-256
  the truth was written against, so a corpus regeneration that changed a document
  fails the case loudly instead of scoring against a document nobody checked.
* **Catalogue product ids in the matching set.** ``catalogue_product.id`` is
  assigned at seed time and is not stable across databases, so a case carries the
  ``catalogue_key`` the generator wrote and the harness resolves it to ids
  against the database it is actually running on — exactly as
  ``eval/score_matching.py`` does.
* **The holdout.** Every case here is seeded from the *train* split.
  :func:`~eval.golden.build.build_all` refuses any other split, and
  ``tests/eval/test_golden.py`` asserts no committed case names a holdout path.
  A golden set containing holdout material would be a holdout that had been
  looked at, and there is no way to un-look at it.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Final

from eval.golden.codec import action_from_dict, state_from_dict
from titrate.decision.agent_types import Action, AgentState

__all__ = [
    "CASES_FILENAME",
    "GOLDEN_ROOT",
    "SET_NAMES",
    "ConversationCase",
    "ExtractionCase",
    "GoldenSetMissingError",
    "MatchingCase",
    "PolicyCase",
    "load_conversation_cases",
    "load_extraction_cases",
    "load_matching_cases",
    "load_policy_cases",
    "set_dir",
]

GOLDEN_ROOT: Final = Path(__file__).resolve().parent
REPO_ROOT: Final = GOLDEN_ROOT.parent.parent
CORPUS_ROOT: Final = REPO_ROOT / "fixtures" / "quotes"

CASES_FILENAME: Final = "cases.json"
SET_NAMES: Final[tuple[str, ...]] = ("extraction", "matching", "policy", "conversations")

#: Bumped when the on-disk shape changes. A loader that read an older shape and
#: found half the keys missing would report a golden set that passes because it
#: is empty, which is the failure mode this whole tree exists to prevent.
FIXTURE_VERSION: Final = 1


class GoldenSetMissingError(FileNotFoundError):
    """A golden set directory has no ``cases.json``."""


def set_dir(name: str, *, root: Path | None = None) -> Path:
    if name not in SET_NAMES:
        raise ValueError(f"unknown golden set {name!r}; expected one of {SET_NAMES}")
    return (root or GOLDEN_ROOT) / name


def _load_cases(name: str, *, root: Path | None = None) -> tuple[Mapping[str, Any], ...]:
    path = set_dir(name, root=root) / CASES_FILENAME
    if not path.is_file():
        raise GoldenSetMissingError(
            f"no golden {name} set at {path}. Regenerate it with "
            "`python -m eval.golden.build` (free, offline, train split only)."
        )
    document = json.loads(path.read_text(encoding="utf-8"))
    version = int(document.get("version", 0))
    if version != FIXTURE_VERSION:
        raise ValueError(
            f"{path} is version {version}; this build reads version {FIXTURE_VERSION}. "
            "Regenerate with `python -m eval.golden.build` rather than hand-editing."
        )
    cases: Sequence[Mapping[str, Any]] = document["cases"]
    return tuple(cases)


# --------------------------------------------------------------------- extraction


@dataclass(frozen=True, slots=True)
class ExtractionCase:
    """One source document and the structured record it should produce.

    ``truth`` is the manifest's ``ground_truth`` subtree verbatim, so
    :class:`eval.score_extraction.ManifestTruthQuote` reads it without a
    translation layer and the golden set is scored by exactly the same scorer
    the corpus baseline was measured with.
    """

    case_id: str
    quote_id: str
    source_path: str
    source_sha256: str
    source_type: str
    layout: str
    truth: Mapping[str, Any]

    @property
    def absolute_source(self) -> Path:
        return CORPUS_ROOT / self.source_path

    def truth_record(self) -> dict[str, Any]:
        """The shape ``ManifestTruthQuote.from_dict`` expects."""
        return {
            "quote_id": self.quote_id,
            "path": self.source_path,
            "split": "train",
            "source_type": self.source_type,
            "layout": self.layout,
            "ground_truth": dict(self.truth),
        }


def load_extraction_cases(*, root: Path | None = None) -> tuple[ExtractionCase, ...]:
    return tuple(
        ExtractionCase(
            case_id=str(case["case_id"]),
            quote_id=str(case["quote_id"]),
            source_path=str(case["source_path"]),
            source_sha256=str(case["source_sha256"]),
            source_type=str(case["source_type"]),
            layout=str(case["layout"]),
            truth=case["truth"],
        )
        for case in _load_cases("extraction", root=root)
    )


# ----------------------------------------------------------------------- matching


@dataclass(frozen=True, slots=True)
class MatchingCase:
    """A line as the extractor produced it, and the catalogue entry it means.

    ``line`` is a whole serialised :class:`~titrate.domain.schemas.ExtractedLine`
    rather than a bare string, and it is the extractor's output rather than the
    generator's ground truth. Both choices are the same choice: matching in
    production sees what extraction produced — the misspelling, the missing
    strength, the ``inn`` the model guessed — and a case built from the truth
    would measure a cascade nobody runs. It is also what makes tier 4 replayable:
    the adjudication fixtures were recorded against these exact prompts.

    ``naming_style`` comes from the *aligned truth* line and is carried because
    it is the only thing that explains a failure: an ``abbreviation`` case that
    misses is a different problem from a ``brand`` case that misses.
    """

    case_id: str
    product_text: str
    naming_style: str
    line: Mapping[str, Any]
    catalogue_key: str
    occurrences: int
    first_seen_in: str


def load_matching_cases(*, root: Path | None = None) -> tuple[MatchingCase, ...]:
    return tuple(
        MatchingCase(
            case_id=str(case["case_id"]),
            product_text=str(case["product_text"]),
            naming_style=str(case["naming_style"]),
            line=case["line"],
            catalogue_key=str(case["catalogue_key"]),
            occurrences=int(case.get("occurrences", 1)),
            first_seen_in=str(case.get("first_seen_in", "")),
        )
        for case in _load_cases("matching", root=root)
    )


# ------------------------------------------------------------------------- policy


@dataclass(frozen=True, slots=True)
class PolicyCase:
    """A situation and the action spec §4.3 requires for it.

    ``label`` is the matrix's own id — ``has_blocking+past_deadline`` — so a
    failure here names the same case pytest would.
    """

    case_id: str
    label: str
    flags: Mapping[str, bool]
    now: str
    state_payload: Mapping[str, Any]
    expected_payload: Mapping[str, Any]

    @property
    def state(self) -> AgentState:
        return state_from_dict(self.state_payload)

    @property
    def expected(self) -> Action:
        return action_from_dict(self.expected_payload)


def load_policy_cases(*, root: Path | None = None) -> tuple[PolicyCase, ...]:
    return tuple(
        PolicyCase(
            case_id=str(case["case_id"]),
            label=str(case["label"]),
            flags={str(key): bool(value) for key, value in case["flags"].items()},
            now=str(case["now"]),
            state_payload=case["state"],
            expected_payload=case["expected_action"],
        )
        for case in _load_cases("policy", root=root)
    )


# ------------------------------------------------------------------ conversations


@dataclass(frozen=True, slots=True)
class ConversationCase:
    """A frozen multi-round trace, copied into the golden tree on purpose.

    The copy is the point. ``fixtures/conversations/`` is what the *system*
    replays and a re-recording would rewrite it; the golden copy is what the
    *harness* compares against, so a re-recording that changed a persona's
    behaviour shows up as a diff instead of as two files agreeing with each
    other.
    """

    case_id: str
    persona: str
    seed: int
    filename: str
    rounds: int
    replies: int
    silences: int
    fields_supplied: int

    def path(self, *, root: Path | None = None) -> Path:
        return set_dir("conversations", root=root) / self.filename


def load_conversation_cases(*, root: Path | None = None) -> tuple[ConversationCase, ...]:
    return tuple(
        ConversationCase(
            case_id=str(case["case_id"]),
            persona=str(case["persona"]),
            seed=int(case["seed"]),
            filename=str(case["filename"]),
            rounds=int(case["rounds"]),
            replies=int(case["replies"]),
            silences=int(case["silences"]),
            fields_supplied=int(case["fields_supplied"]),
        )
        for case in _load_cases("conversations", root=root)
    )


# ------------------------------------------------------------------------ helpers


def _opt_str(value: Any) -> str | None:  # noqa: ANN401 - JSON scalar
    return None if value is None else str(value)


def _opt_decimal(value: Any) -> Decimal | None:  # noqa: ANN401 - JSON scalar
    return None if value is None else Decimal(str(value))
