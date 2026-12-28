"""A turn's entries in the audit journal."""
from __future__ import annotations

from typing import Any

from api.repositories import audit
from api.turn.state import Turn


def record_entry(
    turn: Turn,
    what: str,
    *,
    outcome: str,
    args: dict | None = None,
    before: Any = None,
    after: Any = None,
    idempotency_key: str | None = None,
    detail: str | None = None,
) -> None:
    """Add an entry about the turn to the audit journal."""
    audit.append(
        turn.session.user.sub, what, outcome,
        trace_id=turn.trace_id, session_id=turn.session.session_id,
        args=args, before=before, after=after, idempotency_key=idempotency_key, detail=detail,
    )
