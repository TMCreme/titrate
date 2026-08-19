"""The delta table and the regression gate — spec §10.4, plan.md Prompt 38 items 2 and 3.

Pure. No I/O, no clock, no database: a comparison takes the numbers a run
produced and the numbers a baseline holds, and returns a verdict per metric.
That purity is what lets ``tests/eval/test_run_eval.py`` assert the gate's
behaviour on hand-built values rather than by breaking the extractor.

Three decisions here are worth stating, because each one is a way the harness
could have lied:

**A metric that stops being measurable is a regression, not a pass.** If a
baseline holds a confidently-wrong rate of 0.0% over 3,542 scored fields and the
next run scores none at all, the honest verdict is ``UNMEASURED`` and — for a
gated metric — a failed build. The alternative is a green CI run in which
nothing was checked, which is exactly the failure spec §10.3 exists to
instrument.

**Direction is a property of the metric, not of the sign of the delta.** A
hallucination rate going up and an f1 going up are both "delta positive" and
only one of them is bad, so every metric declares which way is better and
``neutral`` metrics (latency on a laptop, event counts) can never fail a build
however far they move.

**Tolerance is absolute and per-metric, defaulting tight.** A relative tolerance
lets a small number regress by a lot; a loose default lets everything through.
The default is 0.0 — bit-exact — because the harness replays fixtures and a
replayed run that changes at all has had something change underneath it. Metrics
that genuinely wobble (wall-clock latency) declare their own tolerance and are
not gated.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Final, Literal

__all__ = [
    "DEFAULT_TOLERANCE",
    "Comparison",
    "Direction",
    "Kind",
    "MetricValue",
    "Status",
    "Tolerance",
    "baseline_values",
    "compare",
    "failures",
    "render_table",
]

Direction = Literal["higher_is_better", "lower_is_better", "neutral"]
Kind = Literal["percent", "ratio", "usd", "count", "ms"]
Status = Literal["OK", "IMPROVED", "REGRESSED", "NEW", "UNMEASURED", "INFO"]

#: Bit-exact by default. See the module docstring.
DEFAULT_TOLERANCE: Final = Decimal("0")


@dataclass(frozen=True, slots=True)
class MetricValue:
    """One number a run produced, and everything needed to judge it.

    ``basis`` is the denominator in words — "73 of 90 quotations". It is carried
    beside every rate for the reason ``telemetry/metrics.py`` gives: "0.00%" on
    its own is not a claim, and a table that prints one without saying what it
    was measured over invites the reader to trust an empty sample.
    """

    key: str
    label: str
    value: Decimal | None
    kind: Kind = "ratio"
    direction: Direction = "neutral"
    gate: bool = False
    basis: str = ""

    def render(self) -> str:
        return _render(self.value, self.kind)


@dataclass(frozen=True, slots=True)
class Tolerance:
    """How far a metric may move before it counts as having moved."""

    default: Decimal = DEFAULT_TOLERANCE
    by_key: Mapping[str, Decimal] = field(default_factory=dict)

    def for_key(self, key: str) -> Decimal:
        return self.by_key.get(key, self.default)


@dataclass(frozen=True, slots=True)
class Comparison:
    """A metric, its baseline, and the verdict."""

    metric: MetricValue
    baseline: Decimal | None
    status: Status
    tolerance: Decimal

    @property
    def key(self) -> str:
        return self.metric.key

    @property
    def delta(self) -> Decimal | None:
        if self.metric.value is None or self.baseline is None:
            return None
        return self.metric.value - self.baseline

    @property
    def failed(self) -> bool:
        """Whether this comparison should fail the build.

        Only gated metrics fail, and they fail on two things: a regression past
        tolerance, and the loss of a measurement the baseline had.
        """
        return self.metric.gate and self.status in ("REGRESSED", "UNMEASURED")


def compare(
    metrics: Sequence[MetricValue],
    baseline: Mapping[str, Decimal | None],
    *,
    tolerance: Tolerance | None = None,
) -> tuple[Comparison, ...]:
    """Judge every metric against the baseline, in the order given."""
    tol = tolerance or Tolerance()
    return tuple(_compare_one(metric, baseline, tol) for metric in metrics)


def _compare_one(
    metric: MetricValue, baseline: Mapping[str, Decimal | None], tolerance: Tolerance
) -> Comparison:
    allowance = tolerance.for_key(metric.key)
    has_baseline = metric.key in baseline
    previous = baseline.get(metric.key)

    if not has_baseline:
        # A metric the baseline has never seen. NEW, never OK: a first sighting
        # has nothing to be consistent with, and calling it OK would let a new
        # metric arrive already broken.
        return Comparison(metric, None, "NEW", allowance)
    if metric.value is None:
        status: Status = "UNMEASURED" if previous is not None else "INFO"
        return Comparison(metric, previous, status, allowance)
    if previous is None:
        return Comparison(metric, None, "NEW", allowance)

    change = metric.value - previous
    if metric.direction == "neutral":
        return Comparison(metric, previous, "INFO", allowance)
    if abs(change) <= allowance:
        return Comparison(metric, previous, "OK", allowance)

    better = change > 0 if metric.direction == "higher_is_better" else change < 0
    return Comparison(metric, previous, "IMPROVED" if better else "REGRESSED", allowance)


def failures(comparisons: Iterable[Comparison]) -> tuple[Comparison, ...]:
    return tuple(comparison for comparison in comparisons if comparison.failed)


# ------------------------------------------------------------------- the baseline


def baseline_values(document: Mapping[str, Any]) -> dict[str, Decimal | None]:
    """Read ``{"metrics": {"<key>": {"value": ...}}}`` back into Decimals.

    A missing key and a present-but-null value are different facts and stay
    different: the first is a metric the baseline has never carried, the second
    is one it carried as unmeasured.
    """
    raw = document.get("metrics", {})
    if not isinstance(raw, Mapping):
        raise ValueError("baseline document has no 'metrics' mapping")
    values: dict[str, Decimal | None] = {}
    for key, entry in raw.items():
        value = entry.get("value") if isinstance(entry, Mapping) else entry
        values[str(key)] = None if value is None else Decimal(str(value))
    return values


# --------------------------------------------------------------------- rendering


_COLUMNS: Final[tuple[tuple[str, int], ...]] = (
    ("metric", 40),
    ("current", 14),
    ("baseline", 14),
    ("delta", 14),
    ("status", 11),
)


def render_table(comparisons: Sequence[Comparison], *, basis: bool = True) -> str:
    """``metric | current | baseline | delta | status``, plus the basis beneath."""
    header = "".join(
        name.ljust(width) if index == 0 else name.rjust(width)
        for index, (name, width) in enumerate(_COLUMNS)
    )
    rule = "-" * len(header)
    rows = [header, rule]
    for comparison in comparisons:
        metric = comparison.metric
        gate_mark = "*" if metric.gate else " "
        rows.append(
            "".join(
                (
                    f"{gate_mark}{metric.label}"[: _COLUMNS[0][1]].ljust(_COLUMNS[0][1]),
                    metric.render().rjust(_COLUMNS[1][1]),
                    _render(comparison.baseline, metric.kind).rjust(_COLUMNS[2][1]),
                    _render_delta(comparison).rjust(_COLUMNS[3][1]),
                    comparison.status.rjust(_COLUMNS[4][1]),
                )
            )
        )
        if basis and metric.basis:
            rows.append(f"   {metric.basis}")
    rows.append(rule)
    rows.append("* gates the build. A regression or a lost measurement on one of these exits 1.")
    return "\n".join(rows)


def _render_delta(comparison: Comparison) -> str:
    delta = comparison.delta
    if delta is None:
        return "—"
    if delta == 0:
        return "0"
    rendered = _render(abs(delta), comparison.metric.kind)
    return f"{'+' if delta > 0 else '-'}{rendered}"


def _render(value: Decimal | None, kind: Kind) -> str:
    if value is None:
        return "—"
    if kind == "percent":
        return f"{value * 100:.2f}%"
    if kind == "usd":
        return f"${value:.6f}"
    if kind == "count":
        return f"{value:.0f}"
    if kind == "ms":
        return f"{value:.0f}ms"
    return f"{value:.4f}"
