"""The injected clock (seam I1) and the lint rule that keeps it the only time source."""

from __future__ import annotations

import subprocess
import sys
import threading
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from titrate.infra.clock import Clock, SystemClock, VirtualClock, build_clock, get_clock

REPO_ROOT = Path(__file__).resolve().parent.parent
CHECK_SCRIPT = REPO_ROOT / "scripts" / "check_time_usage.py"

START = datetime(2026, 1, 5, 9, 0, 0, tzinfo=UTC)


# --------------------------------------------------------------------- SystemClock


def test_system_clock_returns_tz_aware_utc() -> None:
    now = SystemClock().now()

    assert now.tzinfo is not None
    assert now.utcoffset() == timedelta(0)


def test_system_clock_moves_forward() -> None:
    clock = SystemClock()
    first = clock.now()
    second = clock.now()
    assert second >= first


# -------------------------------------------------------------------- VirtualClock


def test_virtual_clock_starts_where_it_was_placed() -> None:
    assert VirtualClock(START).now() == START


def test_virtual_clock_rejects_a_naive_start() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        VirtualClock(datetime(2026, 1, 5, 9, 0, 0))


def test_virtual_clock_normalises_a_non_utc_start_to_utc() -> None:
    kolkata = timezone(timedelta(hours=5, minutes=30))
    clock = VirtualClock(datetime(2026, 1, 5, 14, 30, 0, tzinfo=kolkata))

    assert clock.now() == START
    assert clock.now().utcoffset() == timedelta(0)


def test_virtual_clock_advances_by_a_delta() -> None:
    clock = VirtualClock(START)
    clock.advance(timedelta(hours=48))
    assert clock.now() == START + timedelta(hours=48)


def test_virtual_clock_advance_accumulates() -> None:
    clock = VirtualClock(START)
    clock.advance(timedelta(hours=1))
    clock.advance(timedelta(minutes=30))
    assert clock.now() == START + timedelta(hours=1, minutes=30)


def test_virtual_clock_rejects_a_negative_advance() -> None:
    clock = VirtualClock(START)
    with pytest.raises(ValueError, match="backwards"):
        clock.advance(timedelta(seconds=-1))
    assert clock.now() == START


def test_virtual_clock_advance_to_an_absolute_instant() -> None:
    clock = VirtualClock(START)
    target = START + timedelta(days=5)
    clock.advance_to(target)
    assert clock.now() == target


def test_virtual_clock_advance_to_the_current_instant_is_allowed() -> None:
    clock = VirtualClock(START)
    clock.advance_to(START)
    assert clock.now() == START


def test_virtual_clock_rejects_backwards_advance_to() -> None:
    clock = VirtualClock(START)
    clock.advance(timedelta(hours=2))

    with pytest.raises(ValueError, match="backwards"):
        clock.advance_to(START)

    assert clock.now() == START + timedelta(hours=2)


def test_virtual_clock_rejects_a_naive_advance_to_target() -> None:
    clock = VirtualClock(START)
    with pytest.raises(ValueError, match="timezone-aware"):
        clock.advance_to(datetime(2026, 1, 6, 9, 0, 0))


def test_virtual_clock_is_thread_safe() -> None:
    """The scheduler tick and the demo driver can both hold one instance."""
    clock = VirtualClock(START)
    barrier = threading.Barrier(8)

    def tick() -> None:
        barrier.wait()
        for _ in range(250):
            clock.advance(timedelta(seconds=1))

    threads = [threading.Thread(target=tick) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert clock.now() == START + timedelta(seconds=8 * 250)


# ------------------------------------------------------------------ construction


def test_build_clock_selects_the_implementation() -> None:
    assert isinstance(build_clock(), SystemClock)
    assert isinstance(build_clock(virtual_start=START), VirtualClock)


def test_both_clocks_satisfy_the_protocol() -> None:
    for clock in (SystemClock(), VirtualClock(START)):
        assert isinstance(clock, Clock)


def test_get_clock_holds_no_shared_mutable_state() -> None:
    """No module-level singleton: overriding is dependency injection, not patching."""
    assert get_clock() is not get_clock()


def test_a_virtual_clock_substitutes_anywhere_a_clock_is_expected() -> None:
    def business_logic(clock: Clock) -> datetime:
        return clock.now() + timedelta(hours=120)

    assert business_logic(VirtualClock(START)) == START + timedelta(hours=120)


# ------------------------------------------------------- the time-usage lint rule


def run_check(*paths: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(CHECK_SCRIPT), *(str(p) for p in paths)],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    "banned",
    [
        "value = datetime.now()",
        "value = datetime.utcnow()",
        "value = time.time()",
        "value = date.today()",
        "value = datetime.now(UTC)",
    ],
)
def test_lint_script_fails_on_a_banned_call(tmp_path: Path, banned: str) -> None:
    offender = tmp_path / "offender.py"
    offender.write_text(f"def f():\n    {banned}\n    return value\n")

    result = run_check(tmp_path)

    assert result.returncode == 1
    assert "offender.py:2" in result.stdout


def test_lint_script_passes_on_a_clean_file(tmp_path: Path) -> None:
    clean = tmp_path / "clean.py"
    clean.write_text("def f(clock):\n    return clock.now()\n")

    result = run_check(tmp_path)

    assert result.returncode == 0, result.stdout


def test_lint_script_exempts_the_clock_module_only(tmp_path: Path) -> None:
    exempt = tmp_path / "titrate" / "infra" / "clock.py"
    exempt.parent.mkdir(parents=True)
    exempt.write_text(
        "from datetime import UTC, datetime\n\n\ndef now():\n    return datetime.now(UTC)\n"
    )
    sibling = tmp_path / "titrate" / "infra" / "db.py"
    sibling.write_text(
        "from datetime import UTC, datetime\n\n\ndef now():\n    return datetime.now(UTC)\n"
    )

    assert run_check(exempt).returncode == 0
    assert run_check(sibling).returncode == 1


def test_lint_script_passes_over_the_real_source_tree() -> None:
    result = run_check(REPO_ROOT / "src")
    assert result.returncode == 0, result.stdout
