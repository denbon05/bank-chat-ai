"""What the client's answer to a confirmation card does: typed in the chat, or a press of its button."""
from __future__ import annotations

import json

from structlog.contextvars import bind_contextvars

from api.repositories import cards, idempotency
from api.repositories.cards import Card
from api.turn.guardrail_checks import check_input
from api.turn.journal import record_card_entry, record_entry
from api.turn.state import Emit, Turn
from core.logging import get_logger

logger = get_logger(__name__)

# Not "nothing has changed": an earlier "yes" that got no answer may have gone through.
CANCELED_REPLY = "OK, canceled. I won't make this change."
NO_CARD_REPLY = "I can't find that confirmation, or it has expired. Please ask me again."
CARD_WAITS_REPLY = (
    "I can't make changes right now. Your confirmation is still open: "
    "answer \"yes\" a little later, or ask for an operator."
)
ACTION_FAILED_REPLY = (
    "I can't tell whether the change went through. Answer \"yes\" and I'll try again: "
    "it won't be made twice. Or ask for an operator."
)
# A check gave no verdict, so nobody refused the card: it waits for the next "yes".
OUTAGE_REASONS = ("guard_not_ok", "pdp_unavailable")


async def decide_card(turn: Turn, pending_id: str, *, answer: str) -> dict[str, str]:
    """Carry out the card on a press of "yes", cancel it on "no"; return its state and the reply."""
    session = turn.session
    # A press never runs in the middle of another turn.
    async with session.turn_lock:
        bind_contextvars(trace_id=turn.trace_id)
        logger.info("card_button_pressed", pending_id=pending_id, answer=answer)
        # Checked like a typed answer: the word is safe, but while the guardrail is down no action
        # passes.
        await check_input(turn, answer)
        card = cards.find_live_card(session.session_id)
        if card is None or card.pending_id != pending_id:
            return {"outcome": "no_card", "text": NO_CARD_REPLY}
        text = await confirm_and_execute(turn, card) if answer == "yes" else cancel_card(turn, card)
        return {"outcome": card.state, "text": text}


async def apply_card_answer(turn: Turn, card: Card, *, answer: str, emit: Emit) -> str:
    """Carry out a typed answer to the card, yes, no or operator, and return the reply."""
    logger.info("card_answered", pending_id=card.pending_id, answer=answer)
    if answer == "yes":
        await emit({"type": "plan", "agents": [f"carrying out what you confirmed: {card.action}"], "dropped": []})
        return await confirm_and_execute(turn, card)
    if answer == "operator":
        return await escalate_card(turn, card)
    return cancel_card(turn, card)


def cancel_card(turn: Turn, card: Card) -> str:
    """Close the card the client said "no" to, record it and return the reply."""
    cards.settle_card(card, state="rejected")
    record_card_entry(turn, card, outcome="rejected_by_user")
    return CANCELED_REPLY


async def confirm_and_execute(turn: Turn, card: Card) -> str:
    """Carry out the card if the policy allows it, and return the reply to the client."""
    policy_client = turn.session.policy_client
    confirm_decision = await policy_client.confirm(card, guard_ok=turn.guard_ok)
    if not confirm_decision.allowed:
        return refuse_confirmation(turn, card, reason=confirm_decision.reason)
    execute_decision = await policy_client.execute(card, guard_ok=turn.guard_ok)
    if not execute_decision.allowed:
        return refuse_execution(turn, card, reason=execute_decision.reason)
    return await execute_confirmed_card(turn, card)


def refuse_confirmation(turn: Turn, card: Card, *, reason: str) -> str:
    """Record that the "yes" wasn't allowed, close a refused card and return the reply to the client."""
    record_card_entry(turn, card, outcome="denied", detail=f"pdp ConfirmCard {reason}")
    if reason in OUTAGE_REASONS:
        return CARD_WAITS_REPLY
    state = "expired" if reason in ("confirmation_expired", "card_not_prepared") else "denied"
    cards.settle_card(card, state=state)
    if reason == "confirmation_expired":
        return "The confirmation has expired. Ask me again and I'll prepare a new one."
    if reason == "card_not_prepared":
        return "I can't find that confirmation. Please ask me again."
    return f"The confirmation wasn't accepted: {reason}."


def refuse_execution(turn: Turn, card: Card, *, reason: str) -> str:
    """Record that the execution wasn't allowed, close a refused card and return the reply to the client."""
    record_card_entry(turn, card, outcome="denied", detail=f"pdp Execute {reason}")
    if reason in OUTAGE_REASONS:
        return CARD_WAITS_REPLY
    cards.settle_card(card, state="denied")
    if reason == "session_limit":
        return ("The limit is reached: no more than two changes per session. "
                "I can call an operator if you need one.")
    return f"The action didn't pass the permission check: {reason}."


async def request_execution(turn: Turn, card: Card) -> dict:
    """Return what the action server did with the card; raise when its answer doesn't say."""
    execution = await turn.session.mcp_pool.call(
        "actions",
        "execute_action",
        {
            "sub": card.sub,
            "action": card.action,
            "details_json": json.dumps(card.details, ensure_ascii=False),
            "pending_id": card.pending_id,
            "idempotency_key": card.idempotency_key,
        },
    )
    if "outcome" not in execution:
        raise RuntimeError(f"the action server gave no outcome: {execution}")
    return execution


async def execute_confirmed_card(turn: Turn, card: Card) -> str:
    """Have the action server carry out the card, close it and return the reply; after a failure it stays open."""
    try:
        stored = await idempotency.execute(
            card.idempotency_key, card.sub, card.action, lambda: request_execution(turn, card))
    except Exception as error:
        # Whatever failed, the bank may have made the change.
        logger.exception("action_failed", pending_id=card.pending_id, error=repr(error))
        record_card_entry(turn, card, outcome="error", detail=repr(error))
        return ACTION_FAILED_REPLY
    cards.settle_card(card, state="confirmed")
    execution = stored.result
    outcome = execution.get("outcome")
    logger.info("action_answered", pending_id=card.pending_id, outcome=outcome, is_repeat=stored.duplicate)

    if stored.duplicate:
        record_card_entry(turn, card, outcome="duplicate_suppressed")
        return "This has already been done, so I didn't repeat it."
    # The bank says "duplicate" when the first answer was lost and the pool has asked again.
    if outcome in ("executed", "updated", "duplicate"):
        record_card_entry(turn, card, outcome="executed",
                          before=execution.get("before"), after=execution.get("after"))
        return describe_done(card)
    if outcome in ("card_already_blocked", "same_limit"):
        # The state changed between the card and the client's "yes".
        record_card_entry(turn, card, outcome="rejected_by_state", detail=outcome)
        state_text = ("the card is already blocked." if outcome == "card_already_blocked"
                      else "the limit is already set to this amount.")
        return f"Something changed while I was waiting for your answer: {state_text}"
    record_card_entry(turn, card, outcome="rejected_by_contract", detail=outcome)
    return "The bank refused this change, so nothing was changed. I can call an operator if you need one."


def describe_done(card: Card) -> str:
    """Return what the executed card has changed, in words for the client."""
    view = card.view
    if card.action == "block_card":
        return f"Done: {view['card']} is blocked."
    if card.action == "set_transfer_limit":
        return f"Done: the {view['period']} transfer limit on {view['card']} is now {view['to']}."
    return "Done: your contact details are updated."


async def escalate_card(turn: Turn, card: Card) -> str:
    """Hand the card over to the operators with a ticket, and return the reply; without a ticket it stays open."""
    reason = "user_asked_operator"
    try:
        ticket = await turn.session.mcp_pool.call(
            "actions",
            "create_ticket",
            {"sub": turn.session.user.sub, "subject": f"escalation: {card.action}",
             "note": f"reason: {reason}; card: {json.dumps(card.view, ensure_ascii=False)}"},
        )
    except Exception as error:  # noqa: BLE001 — the reply and the journal say that there is no ticket
        logger.warning("ticket_failed", error=repr(error))
        ticket = {"detail": repr(error)}
    ticket_id = ticket.get("ticket_id")
    record_entry(turn, "escalation", outcome="escalated" if ticket_id else "error",
                 args={"action": card.action, "reason": reason}, idempotency_key=card.idempotency_key,
                 detail=ticket_id or ticket.get("detail", ""))
    if not ticket_id:
        return "I couldn't open a support ticket. Please visit a branch."
    cards.settle_card(card, state="rejected")
    return f"I'm handing you over to an operator, ticket {ticket_id}. They can see what you asked for."
