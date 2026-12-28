"""A turn of the chat: guardrail, card, plan, agents, editor, guardrail again."""
from __future__ import annotations

import asyncio

from structlog.contextvars import bind_contextvars

from api.agents import planner
from api.agents.editor import build_editor, editor_task
from api.agents.llm import run_agent
from api.agents.planner import Plan, Step
from api.agents.workers import build_step_task, build_workers
from api.inference import PROVIDERS, degrade, route_turn_by_track
from api.inference.router import Track
from api.repositories import cards
from api.repositories.cards import Card
from api.turn.answers import classify_answer
from api.turn.card_answers import apply_card_answer
from api.turn.guardrail_checks import check_input
from api.turn.results import (
    REFUSAL_UNSAFE,
    collect_kb_sources,
    find_new_card,
    send_outage_ticket,
    send_reply,
)
from api.turn.state import Emit, Turn
from core.logging import get_logger

logger = get_logger(__name__)


async def run_turn(turn: Turn, message: str, emit: Emit) -> None:
    """Handle one message of the client and emit the events of the turn."""
    # Read before the wait: a turn that runs now may open a card the client hasn't seen yet.
    card_on_arrival = cards.find_active(turn.session)
    # One turn at a time: a message sent meanwhile waits here for the running turn.
    async with turn.session.turn_lock:
        bind_contextvars(trace_id=turn.trace_id)
        logger.info("turn_started", login=turn.session.login)
        logger.debug("client_message", text=message)
        await answer_message(turn, message, card_on_arrival=card_on_arrival, emit=emit)
        logger.info("turn_finished")


async def answer_message(
    turn: Turn, message: str, *, card_on_arrival: Card | None, emit: Emit
) -> None:
    """Check the message, then take it for an answer to the waiting card or give it to the agents."""
    # A "yes" answers only the card that was open when it was sent, and only if it still is.
    card = card_on_arrival if cards.find_active(turn.session) == card_on_arrival else None
    # Code reads the answer to a card, not a model: a "yes" changes the client's data.
    card_answer = classify_answer(message, action=card.action) if card else "topic"
    # An unsafe message never reaches a model. An answer to a card doesn't either, so only its
    # meaning is checked: the guardrail's classifier takes "cancel it" for an attack.
    if not await check_input(turn, message if card_answer == "topic" else card_answer):
        await emit({"type": "reply", "text": REFUSAL_UNSAFE, "sources": []})
        return
    if card and card_answer != "topic":
        reply = await apply_card_answer(turn, card, answer=card_answer, emit=emit)
        await emit({"type": "reply", "text": reply, "sources": []})
        return
    await answer_with_agents(turn, message, emit)


async def answer_with_agents(turn: Turn, message: str, emit: Emit) -> None:
    """Answer the message with a plan, its agents and the editor, or with a ticket when they fail."""
    # Probed only now: a "yes" to a card needs no model. The probe blocks, so it
    # runs in a thread while the other sessions' turns go on.
    degradation = await asyncio.to_thread(degrade.find_degradation_mode, PROVIDERS)
    if degradation["mode"] == degrade.Mode.NONE:
        await send_outage_ticket(turn, message, reason="no model provider answers the probe", emit=emit)
        return
    track = await route_turn(
        turn, message, live_provider_names=degradation["live_provider_names"], emit=emit
    )

    card_before = cards.find_active(turn.session)
    try:
        # Whatever fails here, the client gets a reply and, if the tickets work, a ticket.
        plan = await plan_turn(turn, message, emit)
        if plan.question:
            await emit({"type": "reply", "text": plan.question, "sources": []})
            return
        runs = await run_steps(turn, plan.steps, card_before=card_before)
        editor_run = await run_agent(
            build_editor(turn.session), editor_task(message, runs), trace_id=turn.trace_id
        )
        sources = collect_kb_sources(runs)
    except Exception as error:
        logger.exception("turn_degraded", error=repr(error))
        # The turn's card is shown only after the editor: a later "yes" must not
        # carry out an action the client never saw.
        if unseen_card := find_new_card(turn.session, card_before=card_before):
            cards.settle(turn.session, unseen_card, state="denied")
            logger.info("unseen_card_denied", pending_id=unseen_card.pending_id)
        await send_outage_ticket(turn, message, reason=repr(error)[:160], emit=emit)
        return
    await send_reply(
        turn, editor_run["report"], sources=sources,
        notice=degrade.build_client_notice(degradation["mode"], track or ""), emit=emit,
    )


async def route_turn(
    turn: Turn, message: str, *, live_provider_names: list[str], emit: Emit
) -> Track | None:
    """Give the turn to its track's provider and emit the track; return None for an unrouted turn."""
    # Routed only after the check and the card: an unsafe message never reaches a model, and a "yes"
    # to a card needs no routing call. A broken router leaves the order of PROVIDERS.
    try:
        track = await route_turn_by_track(
            turn.trace_id, message, live_provider_names=live_provider_names
        )
    except Exception as error:
        logger.exception("routing_failed", error=repr(error))
        return None
    if track:
        await emit({"type": "track", "track": track})
    return track


async def plan_turn(turn: Turn, message: str, emit: Emit) -> Plan:
    """Plan the turn, emit the plan together with what the gate dropped, and return it."""
    session = turn.session
    if session.planner is None:
        session.planner = planner.build_planner(can_change_data=bool(session.allowlist.write_ops))
    raw_plan, history = await planner.next_plan(
        session.planner, session.thread, message, trace_id=turn.trace_id
    )
    # Unchecked text stays out of the history: once the guardrail is back, the planner
    # would make an action of it on a turn that passed the check.
    if turn.guard_ok:
        session.thread = history
    plan, dropped = planner.gate(raw_plan)
    # The plan's texts may hold the client's data, so only the agents' ids are logged.
    logger.info("turn_planned", agents=[step.agent for step in plan.steps],
                dropped_count=len(dropped), is_question=bool(plan.question))
    await emit({
        "type": "plan",
        "agents": [f"{step.agent}: {step.task}" for step in plan.steps] or ["no agents"],
        "dropped": dropped,
        "question": plan.question,
    })
    return plan


async def run_steps(turn: Turn, steps: list[Step], *, card_before: Card | None) -> list[dict]:
    """Run the steps' agents one after another and return their runs, reports included."""
    # An agent of several steps is built once.
    workers = build_workers(turn, agent_ids=dict.fromkeys(step.agent for step in steps))
    runs: list[dict] = []
    for step in steps:
        run = await run_agent(workers[step.agent], build_step_task(step, runs), trace_id=turn.trace_id)
        runs.append({"agent": step.agent, "task": step.task, **run})
        if find_new_card(turn.session, card_before=card_before):
            break  # a new card ends the plan: the client has to answer it first
    return runs
