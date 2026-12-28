"""The guardrail's checks of a turn's texts: the client's message, and the reply with the new card."""
from __future__ import annotations

import json

from api.adapters import guardrail_client
from api.turn.journal import record_entry
from api.turn.state import Turn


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


async def check_output(turn: Turn, reply: str) -> guardrail_client.Verdict:
    """Check the reply together with the turn's new card, and return the verdict."""
    card = turn.new_card
    card_text = "\n" + json.dumps(card.view, ensure_ascii=False) if card else ""
    idempotency_key = card.idempotency_key if card else None
    verdict = await guardrail_client.check(reply + card_text, mode="output")
    if not verdict.available:
        record_entry(
            turn, "guardrail:output", outcome="guardrail_degraded", idempotency_key=idempotency_key,
            detail="fail-closed: the card isn't shown" if card else "the answer goes out unchecked",
        )
    elif not verdict.safe:
        record_entry(turn, "guardrail:output", outcome="guardrail_unsafe", idempotency_key=idempotency_key,
                     detail=verdict.category)
    return verdict
