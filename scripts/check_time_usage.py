#!/usr/bin/env python3
"""Fail the build if any module outside the clock reads real time.

Spec §6.1 / AGENT_CONTRACT §2 I1: ``src/titrate/infra/clock.py`` is the only file
permitted to call ``datetime.now``, ``datetime.utcnow``, ``time.time`` or
``date.today``. Everything else takes an injected ``Clock``.

Usage::

    python scripts/check_time_usage.py [ROOT ...]

Exits 1 with a ``file:line`` report on the first offending call it finds.
"""

from __future__ import annotations

import argparse
import contextlib
import re
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ROOTS = (REPO_ROOT / "src",)

# The one exempt file, expressed as a path suffix so the check works from any cwd
# and against a temporary tree in tests.
EXEMPT_SUFFIXES = ("titrate/infra/clock.py",)

BANNED_CALLS: dict[str, re.Pattern[str]] = {
    "datetime.now(": re.compile(r"\bdatetime\.now\s*\("),
    "datetime.utcnow(": re.compile(r"\bdatetime\.utcnow\s*\("),
    "time.time(": re.compile(r"\btime\.time\s*\("),
    "date.today(": re.compile(r"\bdate\.today\s*\("),
}

_ALLOW_COMMENT = "titrate: allow-time-read"


@dataclass(frozen=True)
class Violation:
    path: Path
    line_no: int
    pattern: str
    source: str

    def render(self, *, relative_to: Path | None = None) -> str:
        shown = self.path
        if relative_to is not None:
            with contextlib.suppress(ValueError):
                shown = self.path.relative_to(relative_to)
        return f"{shown}:{self.line_no}: banned time read {self.pattern} -> {self.source.strip()}"


def is_exempt(path: Path) -> bool:
    posix = path.as_posix()
    return any(posix.endswith(suffix) for suffix in EXEMPT_SUFFIXES)


def scan_file(path: Path) -> list[Violation]:
    if is_exempt(path):
        return []
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return []
    violations: list[Violation] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        if _ALLOW_COMMENT in line:
            continue
        for name, pattern in BANNED_CALLS.items():
            if pattern.search(line):
                violations.append(Violation(path, line_no, name, line))
    return violations


def scan(roots: list[Path]) -> list[Violation]:
    violations: list[Violation] = []
    for root in roots:
        if root.is_file():
            violations.extend(scan_file(root))
            continue
        for path in sorted(root.rglob("*.py")):
            violations.extend(scan_file(path))
    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="*", type=Path, help="directories or files to scan")
    args = parser.parse_args(argv)

    roots = [Path(r) for r in args.roots] or list(DEFAULT_ROOTS)
    missing = [r for r in roots if not r.exists()]
    if missing:
        print(f"check_time_usage: no such path(s): {', '.join(str(m) for m in missing)}")
        return 2

    violations = scan(roots)
    if not violations:
        print(f"check_time_usage: OK ({len(roots)} root(s) clean)")
        return 0

    print("check_time_usage: direct time reads are only permitted in infra/clock.py")
    for violation in violations:
        print("  " + violation.render(relative_to=Path.cwd()))
    print(f"check_time_usage: {len(violations)} violation(s)")
    return 1


if __name__ == "__main__":
    sys.exit(main())
