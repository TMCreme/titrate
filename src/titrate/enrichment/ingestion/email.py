"""Plain-text email parsing, and the removal of quoted history.

Two jobs, and the second is the one that matters. A chase thread grows by
accumulation: round 2's reply contains round 1's reply contains the original
quote. Feeding that to the extractor re-ingests values the supplier has already
corrected, so a price fixed in round 2 arrives alongside the wrong price from
round 1 and the model gets to choose. Stripping the quoted tail is what makes
"what did the supplier say *this* time" a well-defined question.

The rule implemented here is: **everything from the first quoted marker onward is
history.** Markers are the ``>`` prefix, the ``On <date>, X wrote:`` attribution,
and the Outlook ``-----Original Message-----`` separator. This assumes top-posted
replies, which is what every client in this system produces (our own drafting
composes them, and the simulator answers in kind); bottom-posted new text written
*below* a quoted block would be dropped with it. That is a deliberate trade —
losing new content is visible as an unanswered chase, whereas silently keeping
stale content is not visible at all.

Note for readers: this module is named ``email`` inside its own package and still
imports the standard library's ``email`` below. Python 3 resolves that to the
stdlib because implicit relative imports no longer exist.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.parser import Parser
from email.utils import parseaddr, parsedate_to_datetime
from types import MappingProxyType
from typing import Final

__all__ = [
    "ATTRIBUTION_RE",
    "ORIGINAL_MESSAGE_RE",
    "ParsedEmail",
    "looks_like_email",
    "parse_email",
    "strip_quoted_reply",
    "strip_repeated_history",
]

# Header names that mark the start of an RFC 5322 header block. A reply body may
# legitimately open with "Regarding: your quote", which the stdlib parser would
# happily read as a header and swallow — so a header block is only recognised
# when its first line is one of these.
LEADING_HEADERS: Final = frozenset(
    {
        "from",
        "to",
        "cc",
        "bcc",
        "subject",
        "date",
        "sent",
        "reply-to",
        "return-path",
        "message-id",
        "in-reply-to",
        "references",
        "content-type",
        "mime-version",
    }
)

_HEADER_LINE_RE: Final = re.compile(r"^([A-Za-z][A-Za-z0-9-]*)\s*:")

# "On Wed, 4 Feb 2026 at 09:12, Sales <sales@x.example> wrote:" — often folded
# across two or three lines by the sending client, so the candidate is joined
# before matching. Anchored at both ends: a sentence that merely mentions what
# somebody wrote is not an attribution line.
ATTRIBUTION_RE: Final = re.compile(r"^on\b.{0,300}?\bwrote\s*:$", re.IGNORECASE | re.DOTALL)
MAX_ATTRIBUTION_LINES: Final = 3

ORIGINAL_MESSAGE_RE: Final = re.compile(
    r"^-{2,}\s*(original message|forwarded message)\s*-{2,}$", re.IGNORECASE
)

# A run of lines repeated verbatim from earlier in the thread is quoted history
# even when the client stripped the ``>`` markers. One repeated line is not: a
# supplier who signs off "Kind regards" every round has not quoted anything.
MIN_REPEATED_BLOCK_LINES: Final = 3


@dataclass(frozen=True, slots=True)
class ParsedEmail:
    """A plain-text email split into the parts later stages need separately.

    ``body`` is the new content only; ``quoted_history`` is what was removed, kept
    rather than discarded so a reviewer can see what the supplier was replying to.
    """

    body: str
    quoted_history: str = ""
    from_address: str | None = None
    from_name: str | None = None
    subject: str | None = None
    date: datetime | None = None
    date_raw: str | None = None
    headers: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "headers", MappingProxyType(dict(self.headers)))

    @property
    def has_headers(self) -> bool:
        return bool(self.headers)

    @property
    def date_is_malformed(self) -> bool:
        """A ``Date:`` header carried a value and that value could not be read.

        Distinct from a missing date. Absence is the supplier's client being
        terse; a malformed value is a fact about the message worth surfacing,
        because the quote's own date may then be the only date available. An
        empty header counts as absence, not as malformation — there is nothing
        there to have got wrong.
        """
        return self.date is None and bool((self.date_raw or "").strip())


def looks_like_email(text: str) -> bool:
    """True when ``text`` opens with something that is really an RFC 5322 header."""
    for line in text.splitlines():
        if not line.strip():
            return False  # a blank first line means the headers, if any, are gone
        match = _HEADER_LINE_RE.match(line)
        return match is not None and match.group(1).lower() in LEADING_HEADERS
    return False


def _parse_date(raw: str | None) -> datetime | None:
    """RFC 5322 date to an aware UTC datetime, or ``None`` if unreadable.

    A malformed date never propagates as an exception: the rest of the quote is
    still worth extracting, and the missing date shows up as an outstanding field
    the agent can chase. ``-0000`` means "time zone unknown" in RFC 5322 and
    yields a naive datetime from the stdlib; it is read as UTC here, because a
    naive datetime is not allowed to escape this layer (AGENT_CONTRACT §8).
    """
    if raw is None or not raw.strip():
        return None
    try:
        parsed = parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None or parsed.tzinfo.utcoffset(parsed) is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _find_quote_start(lines: list[str]) -> int | None:
    """Index of the first line that begins quoted history, or ``None``."""
    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith(">"):
            return index
        if ORIGINAL_MESSAGE_RE.match(stripped):
            return index
        if not stripped.lower().startswith("on "):
            continue
        joined = stripped
        step = 0
        while True:
            if ATTRIBUTION_RE.match(joined):
                return index
            step += 1
            following = index + step
            if step >= MAX_ATTRIBUTION_LINES or following >= len(lines):
                break
            nxt = lines[following].strip()
            if not nxt:
                break
            joined = f"{joined} {nxt}"
    return None


def strip_quoted_reply(body: str) -> tuple[str, str]:
    """Split ``body`` into (new content, quoted history)."""
    lines = body.splitlines()
    start = _find_quote_start(lines)
    if start is None:
        return body.strip(), ""
    return "\n".join(lines[:start]).strip(), "\n".join(lines[start:]).strip()


def _comparable(line: str) -> str:
    return " ".join(line.split()).casefold()


def strip_repeated_history(text: str, history: Sequence[str] | str = (), /) -> str:
    """Drop runs of lines repeated verbatim from earlier messages in the thread.

    The ``>`` markers are the reliable signal and :func:`strip_quoted_reply`
    handles them; this is the fallback for clients that paste the previous
    message as plain text. Only runs of at least
    :data:`MIN_REPEATED_BLOCK_LINES` non-blank repeated lines are removed, so a
    recurring salutation or sign-off survives while a pasted quotation table does
    not.
    """
    earlier = [history] if isinstance(history, str) else list(history)
    seen = {
        _comparable(line) for message in earlier for line in message.splitlines() if line.strip()
    }
    if not seen:
        return text.strip()

    lines = text.splitlines()
    keep: list[str] = []
    run: list[str] = []
    run_hits = 0

    def flush() -> None:
        nonlocal run, run_hits
        if run_hits < MIN_REPEATED_BLOCK_LINES:
            keep.extend(run)
        run = []
        run_hits = 0

    for line in lines:
        if not line.strip():
            # A blank line inside a repeated block should not break the run, but a
            # blank line outside one belongs to the text being kept.
            (run if run else keep).append(line)
            continue
        if _comparable(line) in seen:
            run.append(line)
            run_hits += 1
            continue
        flush()
        keep.append(line)
    flush()
    return "\n".join(keep).strip()


def parse_email(raw: str) -> ParsedEmail:
    """Parse a plain-text email into headers, new body content and quoted history.

    Text with no header block is treated as a bare body rather than being fed to
    the header parser, which would otherwise read a first line like
    ``Regarding: your enquiry`` as a header and delete it from the body.
    """
    if not looks_like_email(raw):
        body, quoted = strip_quoted_reply(raw)
        return ParsedEmail(body=body, quoted_history=quoted)

    # compat32, not policy=default: the corpus (and plenty of real mail) omits the
    # blank line between headers and body, and the strict policies raise or
    # restructure on defects where compat32 records the defect and carries on.
    # Dates are parsed here rather than by the policy's header machinery so a
    # malformed value returns None instead of raising during header access.
    message = Parser().parsestr(raw)
    headers = {name.lower(): str(value) for name, value in message.items()}

    payload = message.get_payload()
    body_text = payload if isinstance(payload, str) else raw
    body, quoted = strip_quoted_reply(body_text)

    from_raw = headers.get("from")
    name, address = parseaddr(from_raw) if from_raw else ("", "")
    date_raw = headers.get("date")

    return ParsedEmail(
        body=body,
        quoted_history=quoted,
        from_address=address or None,
        from_name=name or None,
        subject=headers.get("subject"),
        date=_parse_date(date_raw),
        date_raw=date_raw,
        headers=headers,
    )
