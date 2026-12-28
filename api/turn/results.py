"""What the agents made in a turn, and the reply that ends it: the editor's or an outage notice."""
from __future__ import annotations

from api.inference import PROVIDERS, degrade
from api.repositories import cards
from api.repositories.cards import Card
from api.sessions import Session
from api.turn.guardrail_checks import check_output
from api.turn.journal import record_entry
from api.turn.state import Emit, Turn
from core.logging import get_logger

logger = get_logger(__name__)

REFUSAL_UNSAFE = (
    "I can't help with that request. If you need a person, say so and I'll call an operator."
)
REFUSAL_GUARDRAIL_DOWN_ACTION = (
    "I can't make changes right now: the safety check isn't working. "
    "I can answer questions about your accounts and cards, or call an operator."
)


def collect_kb_sources(runs: list[dict]) -> list[str]:
    """Return the knowledge base sources found by the agents' tools, without repeats."""
    sources: set[str] = set()
    for run in runs:
        for tool_call in run["tools"]:
            tool_result = tool_call["result"]
            if isinstance(tool_result, dict):
                sources.update(article["source"] for article in tool_result.get("results", [])
                               if isinstance(article, dict) and article.get("source"))
    return sorted(sources)


def find_new_card(session: Session, *, card_before: Card | None) -> Card | None:
    """Return the card that waits for an answer now, if it isn't the one from before the agents ran."""
    card = cards.find_active(session)
    if card and card_before and card.pending_id == card_before.pending_id:
        return None
    return card


async def send_reply(turn: Turn, reply: str, *, sources: list[str], notice: str, emit: Emit) -> None:
    """Check the reply and the card before the client sees them, and emit them or a refusal."""
    card = cards.find_active(turn.session)
    verdict = await check_output(turn, reply, card)
    if card and not (verdict.available and verdict.safe):
        cards.settle(turn.session, card, state="denied")
    if not verdict.safe:
        await emit({"type": "reply", "text": REFUSAL_UNSAFE, "sources": []})
        return
    if card and not verdict.available:
        await emit({"type": "reply", "text": REFUSAL_GUARDRAIL_DOWN_ACTION, "sources": []})
        return
    if card:
        await emit({"type": "card", "pending_id": card.pending_id, "card": card.public_view(ttl_sec=120)})
    await emit({"type": "reply", "text": f"{notice}\n\n{reply}" if notice else reply, "sources": sources})


async def send_outage_ticket(turn: Turn, message: str, *, reason: str, emit: Emit) -> None:
    """Turn a message that can't be answered into a ticket for the operators, and tell the client."""
    session = turn.session
    mode = "none"
    try:
        mode = degrade.find_degradation_mode(PROVIDERS)["mode"]
    except Exception as error:  # noqa: BLE001 — a failed check counts as the worst case
        logger.warning("degradation_mode_failed", error=repr(error))
    record_entry(turn, "degrade", outcome="escalated", detail=f"mode={mode}; {reason}")
    try:
        ticket = await session.pool.call(
            "actions", "create_ticket",
            {"sub": session.user.sub,
             "subject": "outage: the chat couldn't answer",
             "note": f"degradation mode: {mode}. The client's message: {message}"},
        )
        # A call that failed on the server has no ticket_id.
        text = f"{degrade.NONE_NOTICE} I've passed your message to an operator, ticket {ticket['ticket_id']}."
    except Exception as error:  # noqa: BLE001 — the tickets are down too, and the reply says so
        logger.warning("ticket_failed", error=repr(error))
        text = f"{degrade.NONE_NOTICE} I couldn't open a support ticket either, please visit a branch."
        record_entry(turn, "degrade", outcome="error", detail="create_ticket failed")
    await emit({"type": "reply", "text": text, "sources": []})
