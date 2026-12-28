"""A turn of the chat: guardrail, card, plan, agents, editor, guardrail again."""
from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import Awaitable, Callable

from structlog.contextvars import bind_contextvars

from api.adapters import guardrail_client
from api.agents import planner
from api.agents.editor import build_editor, editor_task
from api.agents.llm import run_agent
from api.agents.workers import build_step_task, build_workers
from api.inference import PROVIDERS, degrade, route_turn_by_track
from api.repositories import audit, idempotency
from api.sessions import Session, pep_of
from api.turn import cards
from core.logging import get_logger

logger = get_logger(__name__)

Emit = Callable[[dict], Awaitable[None]]

REFUSAL_UNSAFE = (
    "I can't help with that request. If you need a person, say so and I'll call an operator."
)
REFUSAL_GUARDRAIL_DOWN_ACTION = (
    "I can't make changes right now: the safety check isn't working. "
    "I can answer questions about your accounts and cards, or call an operator."
)
CARD_WAITS_REPLY = (
    "I can't make changes right now. Your confirmation is still open: "
    "answer \"yes\" a little later, or ask for an operator."
)


def _sources_of(runs: list[dict]) -> list[str]:
    """Return the knowledge base sources found by the agents' tools, without repeats."""
    found: list[str] = []
    for run in runs:
        for call in run.get("tools", []):
            result = call.get("result")
            if isinstance(result, dict):
                for hit in result.get("results", []):
                    if isinstance(hit, dict) and hit.get("source"):
                        found.append(hit["source"])
    return sorted(set(found))


async def check_input(session: Session, text: str) -> bool:
    """Set the session's guard flag from a check of the text; return whether the text is safe."""
    verdict = await guardrail_client.check(text, mode="input")
    # Set on every turn: a failed check closes the actions of this turn, not of the whole chat.
    session.guard_state["ok"] = verdict.available and verdict.safe
    if not verdict.available:
        audit.append(session.user.sub, "guardrail:input", "guardrail_degraded",
                     trace_id=session.trace_id, session_id=session.session_id)
    elif not verdict.safe:
        audit.append(session.user.sub, "guardrail:input", "guardrail_unsafe",
                     trace_id=session.trace_id, session_id=session.session_id,
                     detail=verdict.category)
        return False
    # Unchecked text counts as safe: the turn goes on, but the policy allows it no action.
    return True


async def run_turn(session: Session, message: str, emit: Emit) -> None:
    """Handle one message of the client and emit the events of the turn."""
    session.trace_id = f"tr_{uuid.uuid4().hex[:12]}"
    bind_contextvars(trace_id=session.trace_id)
    logger.info("turn_started", login=session.login)
    logger.debug("client_message", text=message)

    card = cards.active(session)
    # Code reads the answer to a card, not a model: a "yes" changes the client's data.
    card_answer = cards.classify_answer(message, action=card.action) if card else "topic"
    # An unsafe message never reaches a model. An answer to a card doesn't either, so only its
    # meaning is checked: the guardrail's classifier takes "cancel it" for an attack.
    if not await check_input(session, message if card_answer == "topic" else card_answer):
        await emit({"type": "reply", "text": REFUSAL_UNSAFE, "sources": []})
        return
    if card and card_answer != "topic":
        reply = await _handle_card(session, card, card_answer, emit)
        await emit({"type": "reply", "text": reply, "sources": []})
        return

    # Probed only now: a "yes" to a card needs no model. The probe blocks, so it
    # runs in a thread while the other sessions' turns go on.
    degradation = await asyncio.to_thread(degrade.find_degradation_mode, PROVIDERS)
    if degradation["mode"] == degrade.Mode.NONE:
        await _degrade_turn(session, message, emit, "no model provider answers the probe")
        return

    # Routed only now: an unsafe message never reaches a model, and a "yes" to a
    # card needs no routing call. A broken router leaves the order of PROVIDERS.
    track = None
    try:
        track = await route_turn_by_track(
            session.trace_id, message, live_provider_names=degradation["live_provider_names"]
        )
    except Exception as error:
        logger.exception("routing_failed", error=repr(error))
    notice = degrade.build_client_notice(degradation["mode"], track or "")

    card_before = cards.active(session)
    try:
        # Whatever fails here, the client gets a reply and, if the tickets work, a ticket.
        plan = await plan_turn(session, message, emit)

        if plan.question and not plan.steps:
            await emit({"type": "reply", "text": plan.question, "sources": []})
            return

        runs = []
        if plan.steps:
            workers = build_workers(session, agent_ids=tuple(dict.fromkeys(s.agent for s in plan.steps)))
            for step in plan.steps:
                task = build_step_task(step, runs)
                run = await run_agent(workers[step.agent], task, trace_id=session.trace_id)
                runs.append({"agent": step.agent, "task": step.task, **run})
                fresh = cards.active(session)
                if fresh is not None and (card_before is None or fresh.pending_id != card_before.pending_id):
                    break  # a new card ends the plan: the client has to answer it first

        editor = build_editor(session)
        editor_run = await run_agent(editor, editor_task(message, runs), trace_id=session.trace_id)
        reply_text, sources = editor_run["report"], _sources_of(runs)
    except Exception as e:
        logger.exception("turn_degraded")
        # The turn's card is shown only after the editor: a later "yes" must not
        # carry out an action the client never saw.
        unseen_card = cards.active(session)
        if unseen_card is not None and (card_before is None or unseen_card.pending_id != card_before.pending_id):
            cards.settle(session, unseen_card, "denied")
            logger.info("unseen_card_denied", pending_id=unseen_card.pending_id)
        await _degrade_turn(session, message, emit, repr(e)[:160])
        return

    # The answer and the card are checked before the client sees them.
    fresh = cards.active(session)
    out_text = reply_text + ("\n" + json.dumps(fresh.view, ensure_ascii=False) if fresh else "")
    out_verdict = await guardrail_client.check(out_text, mode="output")
    if out_verdict.available and not out_verdict.safe:
        if fresh:
            cards.settle(session, fresh, "denied")
        audit.append(session.user.sub, "guardrail:output", "guardrail_unsafe",
                     trace_id=session.trace_id, session_id=session.session_id,
                     detail=out_verdict.category)
        await emit({"type": "reply", "text": REFUSAL_UNSAFE, "sources": []})
        return
    if not out_verdict.available:
        audit.append(session.user.sub, "guardrail:output", "guardrail_degraded",
                     trace_id=session.trace_id, session_id=session.session_id,
                     detail="fail-closed: the card isn't shown" if fresh else "the answer goes out unchecked")
        if fresh:
            cards.settle(session, fresh, "denied")
            await emit({"type": "reply", "text": REFUSAL_GUARDRAIL_DOWN_ACTION, "sources": []})
            return

    if fresh:
        await emit({"type": "card", "pending_id": fresh.pending_id, "card": fresh.public_view(ttl_sec=120)})
    await emit({
        "type": "reply",
        "text": f"{notice}\n\n{reply_text}" if notice else reply_text,
        "sources": sources,
    })


async def _degrade_turn(session: Session, message: str, emit: Emit, error: str) -> None:
    """Turn a message that can't be answered into a ticket for the operators, and tell the client."""
    mode_info = "none"
    try:
        mode_info = degrade.find_degradation_mode(PROVIDERS)["mode"]
    except Exception as check_error:  # noqa: BLE001 — a failed check counts as the worst case
        logger.warning("degradation_mode_failed", error=repr(check_error))
    audit.append(session.user.sub, "degrade", "escalated",
                 trace_id=session.trace_id, session_id=session.session_id,
                 detail=f"mode={mode_info}; {error}")
    try:
        result = await session.pool.call(
            "actions", "create_ticket",
            {"sub": session.user.sub,
             "subject": "outage: the chat couldn't answer",
             "note": f"degradation mode: {mode_info}. The client's message: {message}"},
        )
        # A call that failed on the server has no ticket_id.
        text = f"{degrade.NONE_NOTICE} I've passed your message to an operator, ticket {result['ticket_id']}."
    except Exception as ticket_error:  # noqa: BLE001 — the tickets are down too, and the reply says so
        logger.warning("ticket_failed", error=repr(ticket_error))
        text = f"{degrade.NONE_NOTICE} I couldn't open a support ticket either, please visit a branch."
        audit.append(session.user.sub, "degrade", "error",
                     trace_id=session.trace_id, session_id=session.session_id,
                     detail="create_ticket failed")
    await emit({"type": "reply", "text": text, "sources": []})


async def _handle_card(session: Session, card: cards.Card, answer: str, emit: Emit) -> str:
    """Carry out the client's answer to the card, yes, no or operator, and return the reply."""
    waiting_card = cards.active(session)
    # A press of the card's button may have closed it while the answer was checked.
    if waiting_card is None or waiting_card.pending_id != card.pending_id:
        return cards.NO_CARD_REPLY
    if answer == "yes":
        await emit({"type": "plan", "agents": [f"carrying out what you confirmed: {card.action}"], "dropped": []})
        return await execute_pending(session, card)
    cards.settle(session, card, "rejected")
    if answer == "operator":
        return await escalate(session, card, "user_asked_operator")
    audit.append(session.user.sub, card.action, "rejected_by_user",
                 trace_id=session.trace_id, session_id=session.session_id, args=card.details)
    return cards.CANCELED_REPLY


async def execute_pending(session: Session, card) -> str:
    """Carry out the card if the policy allows it, and return the reply to the client."""
    pep = pep_of(session)
    confirm_decision = await pep.confirm(card)
    if not confirm_decision.allowed:
        reason = confirm_decision.reason
        audit.append(session.user.sub, card.action, "denied",
                     trace_id=session.trace_id, session_id=session.session_id,
                     args=card.details, detail=f"pdp ConfirmCard {reason}")
        # The guardrail gave no verdict, so nobody refused the card: it waits for the next "yes".
        if reason == "guard_not_ok":
            return CARD_WAITS_REPLY
        state = "expired" if reason in ("confirmation_expired", "card_not_prepared") else "denied"
        cards.settle(session, card, state)
        if reason == "confirmation_expired":
            return "The confirmation has expired. Ask me again and I'll prepare a new one."
        if reason == "card_not_prepared":
            return "I can't find that confirmation. Please ask me again."
        if reason == "pdp_unavailable":
            return ("I can't make changes right now: the permission check isn't working. "
                    "I can answer questions or call an operator.")
        return f"The confirmation wasn't accepted: {reason}."

    execute_decision = await pep.execute(card)
    if not execute_decision.allowed:
        cards.settle(session, card, "denied")
        reason = execute_decision.reason
        audit.append(session.user.sub, card.action, "denied",
                     trace_id=session.trace_id, session_id=session.session_id,
                     args=card.details, detail=f"pdp Execute {reason}")
        if reason == "session_limit":
            return ("The limit is reached: no more than two changes per session. "
                    "I can call an operator if you need one.")
        return f"The action didn't pass the permission check: {reason}."

    cards.settle(session, card, "confirmed")
    key = f"{card.action}:{card.pending_id}"
    stored = await idempotency.execute(
        key, card.sub, card.action,
        lambda: session.pool.call(
            "actions",
            "execute_action",
            {
                "sub": card.sub,
                "action": card.action,
                "details_json": json.dumps(card.details, ensure_ascii=False),
                "pending_id": card.pending_id,
                "idempotency_key": key,
            },
        ),
    )
    result = stored.result
    outcome = result.get("outcome") or result.get("error") or "error"

    audit_args = {**card.details, "pending_id": card.pending_id}
    if stored.duplicate:
        audit.append(card.sub, card.action, "duplicate_suppressed",
                     trace_id=session.trace_id, session_id=session.session_id,
                     args=audit_args, idempotency_key=key)
        return "This has already been done, so I didn't repeat it."
    if outcome in ("executed", "toggled", "updated"):
        audit.append(card.sub, card.action, "executed",
                     trace_id=session.trace_id, session_id=session.session_id,
                     args=audit_args, before=result.get("before"), after=result.get("after"),
                     idempotency_key=key)
        return describe_done(card)
    if outcome in ("card_already_blocked", "same_limit"):
        # The state changed between the card and the client's "yes".
        audit.append(card.sub, card.action, "rejected_by_state",
                     trace_id=session.trace_id, session_id=session.session_id,
                     args=audit_args, detail=outcome)
        state_text = ("the card is already blocked." if outcome == "card_already_blocked"
                      else "the limit is already set to this amount.")
        return f"Something changed while I was waiting for your answer: {state_text}"
    if outcome == "unknown_sub":
        audit.append(card.sub, card.action, "denied",
                     trace_id=session.trace_id, session_id=session.session_id,
                     args=audit_args, detail="unknown_sub")
        return "Nothing was changed: the client wasn't found."
    audit.append(card.sub, card.action, "error" if outcome == "tool_failed" else "rejected_by_contract",
                 trace_id=session.trace_id, session_id=session.session_id,
                 args=audit_args, detail=result.get("detail") or outcome)
    return "The operation didn't go through. Please try again, or ask for an operator."


def describe_done(card: cards.Card) -> str:
    """Return what the executed card has changed, in words for the client."""
    view = card.view
    if card.action == "block_card":
        return f"Done: {view['card']} is blocked."
    if card.action == "set_transfer_limit":
        return f"Done: the {view['period']} transfer limit on {view['card']} is now {view['to']}."
    return "Done: your contact details are updated."


async def escalate(session: Session, card, reason: str) -> str:
    """Create a ticket about the card for the operators, and return the reply to the client."""
    result = await session.pool.call(
        "actions",
        "create_ticket",
        {"sub": session.user.sub, "subject": f"escalation: {card.action}", "note": f"reason: {reason}; card: {json.dumps(card.view, ensure_ascii=False)}"},
    )
    ticket_id = result.get("ticket_id")
    audit.append(session.user.sub, "escalation", "escalated" if ticket_id else "error",
                 trace_id=session.trace_id, session_id=session.session_id,
                 args={"action": card.action, "reason": reason}, detail=ticket_id or result.get("detail", ""))
    if not ticket_id:
        return "I couldn't open a support ticket. Please visit a branch."
    return f"I'm handing you over to an operator, ticket {ticket_id}. They can see what you asked for."


async def plan_turn(session: Session, message: str, emit: Emit):
    """Plan the turn, emit the plan together with what the gate dropped, and return it."""
    if session.planner is None:
        session.planner = planner.build_planner(can_change_data=bool(session.allowlist.write_ops))
    raw_plan, history = await planner.next_plan(
        session.planner, session.thread, message, trace_id=session.trace_id
    )
    # Unchecked text stays out of the history: once the guardrail is back, the planner
    # would make an action of it on a turn that passed the check.
    if session.guard_state["ok"]:
        session.thread = history
    plan, dropped = planner.gate(raw_plan)

    agents = [f"{s.agent}: {s.task}" for s in plan.steps]
    await emit({
        "type": "plan",
        "agents": agents or ["no agents"],
        "dropped": dropped,
        "question": plan.question,
    })
    return plan
