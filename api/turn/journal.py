"""A turn's entries in the audit journal, and the guardrail's checks that leave them."""
from __future__ import annotations

import json
from typing import Any

from api.adapters import guardrail_client
from api.repositories import audit
from api.repositories.cards import Card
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


async def check_input(turn: Turn, text: str) -> bool:
    """Check the client's text, keep the verdict on the turn and return whether the text is safe."""
    verdict = await guardrail_client.check(text, mode="input")
    turn.guard_ok = verdict.available and verdict.safe
    if not verdict.available:
        record_entry(turn, "guardrail:input", outcome="guardrail_degraded")
    elif not verdict.safe:
        record_entry(turn, "guardrail:input", outcome="guardrail_unsafe", detail=verdict.category)
    # Unchecked text counts as safe: the turn goes on, but the policy allows it no action.
    return verdict.safe


async def check_output(turn: Turn, reply: str, card: Card | None) -> guardrail_client.Verdict:
    """Check the reply together with the card that goes out with it, and return the verdict."""
    card_text = "\n" + json.dumps(card.view, ensure_ascii=False) if card else ""
    verdict = await guardrail_client.check(reply + card_text, mode="output")
    if not verdict.available:
        record_entry(
            turn, "guardrail:output", outcome="guardrail_degraded",
            detail="fail-closed: the card isn't shown" if card else "the answer goes out unchecked",
        )
    elif not verdict.safe:
        record_entry(turn, "guardrail:output", outcome="guardrail_unsafe", detail=verdict.category)
    return verdict
