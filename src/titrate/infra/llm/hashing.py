"""Deterministic request hashing — the key the fixture store is addressed by.

The digest must be identical across processes, machines and Python runs, so it is
built from a canonical JSON encoding (sorted keys, no whitespace) of normalised
strings. Nothing that varies per run — timestamps, object ids, ``hash()`` — is
allowed anywhere near it.

Whitespace is collapsed because a prompt assembled from a template differs from
the same prompt assembled from a heredoc only in indentation, and treating those
as two different calls would double the fixture set for no benefit.
"""

from __future__ import annotations

import hashlib
import json

__all__ = ["normalise_text", "request_hash"]


def normalise_text(text: str) -> str:
    """Collapse every run of whitespace to a single space and strip the ends."""
    return " ".join(text.split())


def request_hash(
    method: str,
    system: str,
    user: str,
    schema_name: str | None,
    effort: str,
    model_id: str,
) -> str:
    """Stable hex digest identifying one logical request.

    ``schema_name`` is the pydantic model's name rather than its JSON schema:
    renaming a field's description should not invalidate a whole fixture set,
    while changing the schema class is a genuinely different call.
    """
    payload = {
        "method": method,
        "system": normalise_text(system),
        "user": normalise_text(user),
        "schema_name": schema_name or "",
        "effort": effort,
        "model_id": model_id,
    }
    canonical = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
