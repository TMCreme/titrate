"""The recording budget guard — AGENT_CONTRACT §3.1.

Development recording runs against a real, paid key. The lifetime ceiling is
USD 10.00 and one clean corpus pass costs roughly USD 5.45, so the headroom is
about a single re-record. A breach has to be *impossible*, not unlikely, which
is what drives the three decisions in this module:

* the ledger is a **committed** file, so the balance survives a clean checkout
  onto a new machine rather than quietly resetting to zero;
* the check happens **before** dispatch, against a deliberately pessimistic
  estimate — a ceiling discovered after the fact is a ceiling that did nothing;
* every write takes an advisory lock and lands via ``os.replace``, because two
  recording agents doing read-modify-write on the same JSON file would otherwise
  drop each other's entries and understate the balance in the safe direction.

``replay`` mode never constructs any of this. Replay is free and must stay free,
so :func:`~titrate.infra.llm.factory.build_llm_client` composes
:class:`BudgetedLLMClient` only inside the ``record`` and ``live`` stacks.
"""

from __future__ import annotations

import fcntl
import json
import os
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
from pathlib import Path
from types import MappingProxyType
from typing import Any

from pydantic import BaseModel

from titrate.infra.config import LLMSettings, Settings
from titrate.infra.llm.base import (
    Effort,
    LLMClient,
    ModelCall,
    Purpose,
    RawCapturingLLMClient,
    StructuredResult,
    TextResult,
    resolve_model_and_effort,
)
from titrate.infra.llm.errors import LLMError
from titrate.infra.llm.pricing import PRICING, compute_cost

__all__ = [
    "DEFAULT_CEILING_USD",
    "DEFAULT_LEDGER_PATH",
    "ESTIMATED_COST_USD",
    "ESTIMATED_TOKENS",
    "BudgetExceeded",
    "BudgetLedger",
    "BudgetedLLMClient",
    "LedgerCorruptError",
    "LedgerEntry",
    "budgeted",
    "default_ledger_path",
    "estimate_cost",
    "resolve_budget",
]

#: AGENT_CONTRACT §3.1. Overridden by ``budget.ceiling_usd`` once ``BudgetSettings``
#: lands in ``infra/config.py``; this is the value that applies until then, and the
#: value tests and :mod:`scripts.show_cost` fall back to.
DEFAULT_CEILING_USD = Decimal("10.00")

#: Committed alongside the fixtures it accounts for, so the spend is a property of
#: the repository rather than of one developer's working copy.
DEFAULT_LEDGER_PATH = Path("fixtures/llm/.ledger.json")

LEDGER_FILENAME = ".ledger.json"

_LEDGER_VERSION = 1

# Conservative per-call token budgets. Every figure is roughly twice the measured
# per-call average implied by AGENT_CONTRACT §3.1's table, and that asymmetry is
# deliberate: an estimate that is too high refuses one call too early, while an
# estimate that is too low lets the last call of a pass walk through the ceiling.
# Only the second failure costs money.
ESTIMATED_TOKENS: Mapping[Purpose, tuple[int, int]] = MappingProxyType(
    {
        "extraction": (4_000, 1_000),
        "extraction_repair": (5_000, 1_200),
        "adjudication": (2_000, 400),
        "consensus": (1_500, 400),
        "drafting": (2_500, 500),
        "simulation": (2_000, 600),
        "generation": (2_000, 2_000),
    }
)

# Priced against the most expensive model in the table rather than a hardcoded
# id, so adding a pricier model raises the fallback estimate automatically
# instead of leaving it quietly optimistic.
_MOST_EXPENSIVE_MODEL = max(PRICING, key=lambda model_id: PRICING[model_id].output_per_mtok)

#: Per-purpose fallback used when the model for a call is not known, or is not in
#: the pricing table. Never zero: an unpriced model must not read as free.
ESTIMATED_COST_USD: Mapping[Purpose, Decimal] = MappingProxyType(
    {
        purpose: compute_cost(_MOST_EXPENSIVE_MODEL, prompt, completion)
        for purpose, (prompt, completion) in ESTIMATED_TOKENS.items()
    }
)


class BudgetExceeded(LLMError):  # noqa: N818 - it is an LLMError; the suffix is on the base
    """Raised *before* dispatch when a call would take lifetime spend past the ceiling.

    Carries every number the operator needs to decide what to do — what has been
    spent, what this call was projected to cost, and which ledger says so —
    because the alternative to acting on this message is spending real money.
    """

    def __init__(
        self,
        *,
        purpose: str,
        spent: Decimal,
        estimated: Decimal,
        ceiling: Decimal,
        ledger_path: Path | None = None,
    ) -> None:
        self.purpose = purpose
        self.spent = spent
        self.estimated = estimated
        self.ceiling = ceiling
        self.ledger_path = ledger_path
        where = f" (ledger {ledger_path})" if ledger_path is not None else ""
        super().__init__(
            f"recording budget exceeded{where}: a {purpose!r} call estimated at "
            f"${estimated} on top of ${spent} already spent would reach "
            f"${spent + estimated}, past the ${ceiling} ceiling. "
            f"Nothing was dispatched."
        )


class LedgerCorruptError(LLMError):
    """The ledger exists but cannot be read.

    Deliberately fatal rather than treated as an empty ledger: falling back to a
    zero balance would silently disarm the ceiling at exactly the moment the file
    guarding it went wrong.
    """


@dataclass(frozen=True)
class LedgerEntry:
    """Accumulated spend for one ``(purpose, model_id)`` pair."""

    purpose: str
    model_id: str
    calls: int
    prompt_tokens: int
    completion_tokens: int
    cache_read_tokens: int
    cache_creation_tokens: int
    cost_usd: Decimal

    @classmethod
    def empty(cls, purpose: str, model_id: str) -> LedgerEntry:
        return cls(
            purpose=purpose,
            model_id=model_id,
            calls=0,
            prompt_tokens=0,
            completion_tokens=0,
            cache_read_tokens=0,
            cache_creation_tokens=0,
            cost_usd=Decimal("0"),
        )

    def plus(self, call: ModelCall) -> LedgerEntry:
        return replace(
            self,
            calls=self.calls + 1,
            prompt_tokens=self.prompt_tokens + call.prompt_tokens,
            completion_tokens=self.completion_tokens + call.completion_tokens,
            cache_read_tokens=self.cache_read_tokens + call.cache_read_tokens,
            cache_creation_tokens=self.cache_creation_tokens + call.cache_creation_tokens,
            cost_usd=self.cost_usd + call.cost_usd,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_creation_tokens": self.cache_creation_tokens,
            # str(), never float(): JSON floats are binary and lose fractions of a
            # cent, and a ledger that drifts is a ceiling that drifts with it.
            "cost_usd": str(self.cost_usd),
        }

    @classmethod
    def from_dict(cls, purpose: str, model_id: str, payload: Mapping[str, Any]) -> LedgerEntry:
        raw_cost = payload["cost_usd"]
        if isinstance(raw_cost, float):
            raise LedgerCorruptError(
                f"ledger entry {purpose}/{model_id} stores cost_usd as a JSON number "
                f"({raw_cost!r}); it must be a string so the Decimal survives the round trip"
            )
        try:
            cost = Decimal(str(raw_cost))
        except InvalidOperation as exc:
            raise LedgerCorruptError(
                f"ledger entry {purpose}/{model_id} has an unparseable cost_usd: {raw_cost!r}"
            ) from exc
        return cls(
            purpose=purpose,
            model_id=model_id,
            calls=int(payload["calls"]),
            prompt_tokens=int(payload["prompt_tokens"]),
            completion_tokens=int(payload["completion_tokens"]),
            cache_read_tokens=int(payload["cache_read_tokens"]),
            cache_creation_tokens=int(payload["cache_creation_tokens"]),
            cost_usd=cost,
        )


def estimate_cost(purpose: Purpose, model_id: str | None = None) -> Decimal:
    """Conservative pre-dispatch cost for one call of ``purpose``.

    With a known ``model_id`` this prices :data:`ESTIMATED_TOKENS` through the
    real pricing table. Without one — or for a model with no published rate — it
    falls back to :data:`ESTIMATED_COST_USD`, which is priced at the most
    expensive model available, so the unknown case errs upward.
    """
    prompt, completion = ESTIMATED_TOKENS[purpose]
    if model_id is not None and model_id in PRICING:
        return compute_cost(model_id, prompt, completion)
    return ESTIMATED_COST_USD[purpose]


def default_ledger_path(settings: LLMSettings | None = None) -> Path:
    """Where the ledger lives: beside the fixtures whose cost it accounts for."""
    if settings is None:
        return DEFAULT_LEDGER_PATH
    return Path(settings.fixtures_dir) / LEDGER_FILENAME


def resolve_budget(settings: Settings) -> tuple[Path, Decimal]:
    """Return ``(ledger_path, ceiling_usd)`` for a settings object.

    ``BudgetSettings`` is a HANDOFF into ``infra/config.py``, which this module
    does not own. Until it lands there is no ``settings.budget``, and the
    ``getattr`` below resolves to the module defaults — so recording is guarded
    either way, and wiring the config section later changes no call site.
    """
    budget = getattr(settings, "budget", None)
    configured_path = getattr(budget, "ledger_path", None)
    ledger_path = Path(configured_path) if configured_path else default_ledger_path(settings.llm)
    configured_ceiling = getattr(budget, "ceiling_usd", None)
    ceiling = Decimal(str(configured_ceiling)) if configured_ceiling is not None else None
    return ledger_path, ceiling if ceiling is not None else DEFAULT_CEILING_USD


class BudgetLedger:
    """Lifetime spend, accumulated across every run and every process.

    Nothing is cached in memory. Each accessor re-reads the file, because the
    other writer this guard exists to survive is a *different process*, and a
    stale in-memory total is exactly how a ceiling gets crossed.
    """

    def __init__(
        self,
        path: Path | str | None = None,
        *,
        ceiling_usd: Decimal | None = None,
    ) -> None:
        self._path = Path(path) if path is not None else DEFAULT_LEDGER_PATH
        self._ceiling = ceiling_usd if ceiling_usd is not None else DEFAULT_CEILING_USD

    @property
    def path(self) -> Path:
        return self._path

    @property
    def ceiling_usd(self) -> Decimal:
        return self._ceiling

    # -- reading --------------------------------------------------------------

    def entries(self) -> tuple[LedgerEntry, ...]:
        """Every ``(purpose, model_id)`` row, ordered for stable display."""
        document = self._read()
        rows = [
            LedgerEntry.from_dict(purpose, model_id, payload)
            for purpose, by_model in sorted(document["entries"].items())
            for model_id, payload in sorted(by_model.items())
        ]
        return tuple(rows)

    def spent(self) -> Decimal:
        return sum((entry.cost_usd for entry in self.entries()), Decimal("0"))

    def spent_by_purpose(self) -> dict[str, Decimal]:
        totals: dict[str, Decimal] = {}
        for entry in self.entries():
            totals[entry.purpose] = totals.get(entry.purpose, Decimal("0")) + entry.cost_usd
        return totals

    def call_count(self) -> int:
        return sum(entry.calls for entry in self.entries())

    def remaining(self, ceiling: Decimal | None = None) -> Decimal:
        """Headroom left. Negative if the ceiling has somehow already been passed."""
        limit = ceiling if ceiling is not None else self._ceiling
        return limit - self.spent()

    # -- the guard ------------------------------------------------------------

    def check_before(
        self,
        purpose: Purpose,
        estimated_cost: Decimal | None = None,
        ceiling: Decimal | None = None,
        *,
        model_id: str | None = None,
    ) -> Decimal:
        """Authorise one call, or raise :class:`BudgetExceeded` without dispatching it.

        Returns the estimate that was used, so a caller can log what it was
        cleared for. Landing exactly *on* the ceiling is allowed; only crossing
        it is refused.
        """
        limit = ceiling if ceiling is not None else self._ceiling
        estimate = (
            estimated_cost if estimated_cost is not None else estimate_cost(purpose, model_id)
        )
        spent = self.spent()
        if spent + estimate > limit:
            raise BudgetExceeded(
                purpose=purpose,
                spent=spent,
                estimated=estimate,
                ceiling=limit,
                ledger_path=self._path,
            )
        return estimate

    # -- writing --------------------------------------------------------------

    def record(self, call: ModelCall) -> LedgerEntry:
        """Fold one completed call into the ledger and return the updated row.

        The read, the merge and the write all happen under one exclusive lock:
        two recorders that each read a total of $4 and each wrote back $4 + their
        own call would lose one of the two calls entirely.
        """
        with self._exclusive_lock():
            document = self._read()
            by_model: dict[str, Any] = document["entries"].setdefault(call.purpose, {})
            existing = by_model.get(call.model_id)
            base = (
                LedgerEntry.from_dict(call.purpose, call.model_id, existing)
                if existing is not None
                else LedgerEntry.empty(call.purpose, call.model_id)
            )
            entry = base.plus(call)
            by_model[call.model_id] = entry.to_dict()
            self._write_atomic(document)
        return entry

    # -- file plumbing --------------------------------------------------------

    def _read(self) -> dict[str, Any]:
        try:
            text = self._path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return {"version": _LEDGER_VERSION, "entries": {}}
        try:
            document = json.loads(text)
        except json.JSONDecodeError as exc:
            raise LedgerCorruptError(
                f"ledger at {self._path} is not valid JSON: {exc}. "
                f"Refusing to treat it as an empty balance."
            ) from exc
        if not isinstance(document, dict) or not isinstance(document.get("entries"), dict):
            raise LedgerCorruptError(
                f"ledger at {self._path} must be a JSON object with an 'entries' object"
            )
        version = document.get("version")
        if version != _LEDGER_VERSION:
            raise LedgerCorruptError(
                f"ledger at {self._path} has version {version!r}; this build writes "
                f"version {_LEDGER_VERSION}"
            )
        return document

    def _write_atomic(self, document: Mapping[str, Any]) -> None:
        """Write via a temp file plus ``os.replace`` — never in place.

        A reader either sees the whole previous ledger or the whole new one. A
        truncated ledger would be read as a corrupt file, which halts recording.
        """
        self._path.parent.mkdir(parents=True, exist_ok=True)
        # Suffix ".tmp": .gitignore already excludes fixtures/llm/**/*.tmp, so a
        # crash mid-write cannot leave a stray file staged for commit.
        handle_fd, tmp_name = tempfile.mkstemp(
            dir=self._path.parent, prefix=".ledger-", suffix=".tmp"
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(handle_fd, "w", encoding="utf-8") as handle:
                json.dump(document, handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, self._path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    @contextmanager
    def _exclusive_lock(self) -> Iterator[None]:
        """Advisory ``flock`` on a sidecar file, held across read-modify-write.

        The lock deliberately does not live on the ledger itself: ``os.replace``
        swaps the ledger's inode, so a lock held on the file that was replaced
        guards nothing at all for the next writer.
        """
        self._path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self._path.with_name(self._path.name + ".lock")
        with lock_path.open("a+", encoding="utf-8") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class BudgetedLLMClient:
    """Decorator that authorises a call against the ceiling, then books what it cost.

    Sits *inside* the recording stack, so the order for one recorded call is
    check -> dispatch -> book -> write fixture. A call the ledger refuses never
    reaches the provider and therefore never produces a fixture either.
    """

    def __init__(
        self,
        inner: LLMClient,
        *,
        settings: LLMSettings,
        ledger: BudgetLedger,
        ceiling_usd: Decimal | None = None,
    ) -> None:
        self._inner = inner
        self._settings = settings
        self._ledger = ledger
        self._ceiling = ceiling_usd if ceiling_usd is not None else ledger.ceiling_usd

    @property
    def ledger(self) -> BudgetLedger:
        return self._ledger

    @property
    def ceiling_usd(self) -> Decimal:
        return self._ceiling

    def _authorise(self, purpose: Purpose, effort: Effort | None) -> Effort:
        # Resolved through the same helper the recorder and replayer use, so the
        # model the estimate is priced against is the model that gets called.
        model_id, resolved = resolve_model_and_effort(self._settings, purpose, effort)
        self._ledger.check_before(purpose, ceiling=self._ceiling, model_id=model_id)
        return resolved

    async def structured(
        self,
        *,
        system: str,
        user: str,
        schema: type[BaseModel],
        effort: Effort | None = None,
        purpose: Purpose,
    ) -> StructuredResult[Any]:
        resolved = self._authorise(purpose, effort)
        result = await self._inner.structured(
            system=system, user=user, schema=schema, effort=resolved, purpose=purpose
        )
        self._ledger.record(result.call)
        return result

    async def text(
        self,
        *,
        system: str,
        user: str,
        effort: Effort | None = None,
        purpose: Purpose,
    ) -> TextResult:
        resolved = self._authorise(purpose, effort)
        result = await self._inner.text(system=system, user=user, effort=resolved, purpose=purpose)
        self._ledger.record(result.call)
        return result


class _RawCapturingBudgetedLLMClient(BudgetedLLMClient):
    """Variant that also forwards the raw-payload methods.

    Selected by :func:`budgeted` only when the delegate really implements them.
    Defining them unconditionally on :class:`BudgetedLLMClient` would make every
    budgeted client answer ``isinstance(..., RawCapturingLLMClient)`` truthfully
    by shape and falsely in fact, and the recorder would then store ``raw: null``
    for every fixture it wrote.
    """

    async def structured_with_raw(
        self,
        *,
        system: str,
        user: str,
        schema: type[BaseModel],
        effort: Effort | None = None,
        purpose: Purpose,
    ) -> tuple[StructuredResult[Any], dict[str, Any]]:
        resolved = self._authorise(purpose, effort)
        inner: Any = self._inner
        result, raw = await inner.structured_with_raw(
            system=system, user=user, schema=schema, effort=resolved, purpose=purpose
        )
        self._ledger.record(result.call)
        return result, raw

    async def text_with_raw(
        self,
        *,
        system: str,
        user: str,
        effort: Effort | None = None,
        purpose: Purpose,
    ) -> tuple[TextResult, dict[str, Any]]:
        resolved = self._authorise(purpose, effort)
        inner: Any = self._inner
        result, raw = await inner.text_with_raw(
            system=system, user=user, effort=resolved, purpose=purpose
        )
        self._ledger.record(result.call)
        return result, raw


def budgeted(
    inner: LLMClient,
    *,
    settings: Settings,
    ledger: BudgetLedger | None = None,
) -> LLMClient:
    """Wrap ``inner`` in the budget guard, preserving its raw-capture capability."""
    ledger_path, ceiling = resolve_budget(settings)
    resolved_ledger = ledger if ledger is not None else BudgetLedger(ledger_path)
    client_cls = (
        _RawCapturingBudgetedLLMClient
        if isinstance(inner, RawCapturingLLMClient)
        else BudgetedLLMClient
    )
    return client_cls(inner, settings=settings.llm, ledger=resolved_ledger, ceiling_usd=ceiling)
