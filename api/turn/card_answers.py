"""What the client's answer to a confirmation card does: typed in the chat, or a press of its button."""
from __future__ import annotations

import json

from structlog.contextvars import bind_contextvars

from api.repositories import cards, idempotency
from api.repositories.cards import Card
from api.turn.guardrail_checks import check_input
from api.turn.journal import record_entry
from api.turn.state import Emit, Turn
from core.logging import get_logger

logger = get_logger(__name__)

CANCELED_REPLY = "OK, canceled. Nothing has changed."
NO_CARD_REPLY = "I can't find that confirmation, or it has expired. Please ask me again."
CARD_WAITS_REPLY = (
    "I can't make changes right now. Your confirmation is still open: "
    "answer \"yes\" a little later, or ask for an operator."
)


async def decide_card(turn: Turn, pending_id: str, *, answer: str) -> dict[str, str]:
    """Carry out the card on a press of "yes", cancel it on "no"; return how it ended and the reply."""
    session = turn.session
    # A press never runs in the middle of another turn.
    async with session.turn_lock:
        bind_contextvars(trace_id=turn.trace_id)
        logger.info("card_button_pressed", pending_id=pending_id, answer=answer)
        # Checked like a typed answer: the word is safe, but while the guardrail is down no action
        # passes.
        await check_input(turn, answer)
        card = cards.find_active(session)
        if card is None or card.pending_id != pending_id:
            return {"outcome": "no_card", "text": NO_CARD_REPLY}
        if answer == "yes":
            return {"outcome": "confirmed", "text": await confirm_and_execute(turn, card)}
        cards.settle(session, card, state="rejected")
        return {"outcome": "rejected", "text": CANCELED_REPLY}


async def apply_card_answer(turn: Turn, card: Card, *, answer: str, emit: Emit) -> str:
    """Carry out a typed answer to the card, yes, no or operator, and return the reply."""
    logger.info("card_answered", pending_id=card.pending_id, answer=answer)
    if answer == "yes":
        await emit({"type": "plan", "agents": [f"carrying out what you confirmed: {card.action}"], "dropped": []})
        return await confirm_and_execute(turn, card)
    cards.settle(turn.session, card, state="rejected")
    if answer == "operator":
        return await escalate_card(turn, card)
    record_entry(turn, card.action, outcome="rejected_by_user", args=card.details)
    return CANCELED_REPLY


async def confirm_and_execute(turn: Turn, card: Card) -> str:
    """Carry out the card if the policy allows it, and return the reply to the client."""
    pep = turn.session.pep
    confirm_decision = await pep.confirm(card, guard_ok=turn.guard_ok)
    if not confirm_decision.allowed:
        return refuse_confirmation(turn, card, reason=confirm_decision.reason)
    execute_decision = await pep.execute(card, guard_ok=turn.guard_ok)
    if not execute_decision.allowed:
        return refuse_execution(turn, card, reason=execute_decision.reason)
    cards.settle(turn.session, card, state="confirmed")
    return await execute_confirmed_card(turn, card)


def refuse_confirmation(turn: Turn, card: Card, *, reason: str) -> str:
    """Record that the policy refused the "yes", close the card and return the reply to the client."""
    record_entry(turn, card.action, outcome="denied", args=card.details, detail=f"pdp ConfirmCard {reason}")
    # The guardrail gave no verdict, so nobody refused the card: it waits for the next "yes".
    if reason == "guard_not_ok":
        return CARD_WAITS_REPLY
    state = "expired" if reason in ("confirmation_expired", "card_not_prepared") else "denied"
    cards.settle(turn.session, card, state=state)
    if reason == "confirmation_expired":
        return "The confirmation has expired. Ask me again and I'll prepare a new one."
    if reason == "card_not_prepared":
        return "I can't find that confirmation. Please ask me again."
    if reason == "pdp_unavailable":
        return ("I can't make changes right now: the permission check isn't working. "
                "I can answer questions or call an operator.")
    return f"The confirmation wasn't accepted: {reason}."


def refuse_execution(turn: Turn, card: Card, *, reason: str) -> str:
    """Record that the policy refused the confirmed card, close it and return the reply to the client."""
    cards.settle(turn.session, card, state="denied")
    record_entry(turn, card.action, outcome="denied", args=card.details, detail=f"pdp Execute {reason}")
    if reason == "session_limit":
        return ("The limit is reached: no more than two changes per session. "
                "I can call an operator if you need one.")
    return f"The action didn't pass the permission check: {reason}."


async def execute_confirmed_card(turn: Turn, card: Card) -> str:
    """Have the action server carry out the card, once at most, and return the reply to the client."""
    idempotency_key = f"{card.action}:{card.pending_id}"
    stored = await idempotency.execute(
        idempotency_key, card.sub, card.action,
        lambda: turn.session.pool.call(
            "actions",
            "execute_action",
            {
                "sub": card.sub,
                "action": card.action,
                "details_json": json.dumps(card.details, ensure_ascii=False),
                "pending_id": card.pending_id,
                "idempotency_key": idempotency_key,
            },
        ),
    )
    execution = stored.result
    outcome = execution.get("outcome") or execution.get("error") or "error"

    audit_args = {**card.details, "pending_id": card.pending_id}
    if stored.duplicate:
        record_entry(turn, card.action, outcome="duplicate_suppressed", args=audit_args,
                     idempotency_key=idempotency_key)
        return "This has already been done, so I didn't repeat it."
    if outcome in ("executed", "toggled", "updated"):
        record_entry(turn, card.action, outcome="executed", args=audit_args,
                     before=execution.get("before"), after=execution.get("after"),
                     idempotency_key=idempotency_key)
        return describe_done(card)
    if outcome in ("card_already_blocked", "same_limit"):
        # The state changed between the card and the client's "yes".
        record_entry(turn, card.action, outcome="rejected_by_state", args=audit_args, detail=outcome)
        state_text = ("the card is already blocked." if outcome == "card_already_blocked"
                      else "the limit is already set to this amount.")
        return f"Something changed while I was waiting for your answer: {state_text}"
    if outcome == "unknown_sub":
        record_entry(turn, card.action, outcome="denied", args=audit_args, detail="unknown_sub")
        return "Nothing was changed: the client wasn't found."
    record_entry(turn, card.action, outcome="error" if outcome == "tool_failed" else "rejected_by_contract",
                 args=audit_args, detail=execution.get("detail") or outcome)
    return "The operation didn't go through. Please try again, or ask for an operator."


def describe_done(card: Card) -> str:
    """Return what the executed card has changed, in words for the client."""
    view = card.view
    if card.action == "block_card":
        return f"Done: {view['card']} is blocked."
    if card.action == "set_transfer_limit":
        return f"Done: the {view['period']} transfer limit on {view['card']} is now {view['to']}."
    return "Done: your contact details are updated."


async def escalate_card(turn: Turn, card: Card) -> str:
    """Create a ticket about the card for the operators, and return the reply to the client."""
    reason = "user_asked_operator"
    ticket = await turn.session.pool.call(
        "actions",
        "create_ticket",
        {"sub": turn.session.user.sub, "subject": f"escalation: {card.action}",
         "note": f"reason: {reason}; card: {json.dumps(card.view, ensure_ascii=False)}"},
    )
    ticket_id = ticket.get("ticket_id")
    record_entry(turn, "escalation", outcome="escalated" if ticket_id else "error",
                 args={"action": card.action, "reason": reason}, detail=ticket_id or ticket.get("detail", ""))
    if not ticket_id:
        return "I couldn't open a support ticket. Please visit a branch."
    return f"I'm handing you over to an operator, ticket {ticket_id}. They can see what you asked for."
