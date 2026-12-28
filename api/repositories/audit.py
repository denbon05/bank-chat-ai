"""The append-only audit journal: who did what and how it ended, refused attempts included."""
from __future__ import annotations

import json
from typing import Any

from core import db


def append(
    who: str,
    what: str,
    outcome: str,
    *,
    trace_id: str | None = None,
    session_id: str | None = None,
    args: dict | None = None,
    before: Any = None,
    after: Any = None,
    idempotency_key: str | None = None,
    detail: str | None = None,
) -> None:
    db.execute(
        "insert into audit_log(trace_id, session_id, who, what, outcome, args, before, after,"
        " idempotency_key, detail) values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
        (
            trace_id, session_id, who, what, outcome,
            _json(args), _json(before), _json(after),
            idempotency_key, detail,
        ),
    )


def trace(trace_id: str) -> list[dict]:
    """Return the rows of one turn in the order they were written."""
    return db.fetchall("select * from audit_log where trace_id = %s order by id", (trace_id,))


def _json(value) -> str | None:
    if value is None:
        return None
    return json.dumps(value, ensure_ascii=False, default=str)
