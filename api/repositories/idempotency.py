"""Runs an action under a key, so that a repeated "yes" gets the first result."""
from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from core import db


@dataclass
class StoredResult:
    duplicate: bool
    result: Any


async def execute(key: str, sub: str, action: str, fn: Callable[[], Awaitable[dict]]) -> StoredResult:
    """Run fn and store its result under the key; a repeat with the same key returns the stored one."""
    row = db.fetchone("select result from idempotency where key = %s", (key,))
    if row is not None and row["result"] is not None:
        return StoredResult(duplicate=True, result=row["result"])

    result = await fn()
    if result.get("outcome") in (None, "error", "bad_arguments") or result.get("error"):
        return StoredResult(duplicate=False, result=result)  # a failure leaves the key free for another try

    db.execute(
        "insert into idempotency(key, sub, action, result) values (%s, %s, %s, %s)"
        " on conflict (key) do nothing",
        (key, sub, action, json.dumps(result, ensure_ascii=False)),
    )
    return StoredResult(duplicate=False, result=result)
