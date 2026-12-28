"""The MCP servers' tools as tools of an agent, with permissions, a journal and confirmation cards."""
from __future__ import annotations

import json
import time

from agents import FunctionTool
from agents.run_context import RunContextWrapper
from mcp.shared.exceptions import MCPError

from api.repositories import cards, telemetry
from api.turn import permissions
from api.turn.journal import record_card_entry, record_entry
from api.turn.state import Turn
from core.logging import get_logger, shorten_for_log

logger = get_logger(__name__)

# The reasons to refuse a card that say nothing about the client's rights, and what the client hears.
OUTAGE_BY_DENIAL_REASON = {
    "guard_not_ok": "you can't make changes right now, because the safety check isn't working",
    "pdp_unavailable": "you can't make changes right now, because the permission check isn't working",
}


def build_agent_tool(turn: Turn, name: str) -> FunctionTool:
    """Return the MCP tool as a tool for this turn's agents."""
    session = turn.session

    async def invoke(ctx: RunContextWrapper, input_json: str) -> str:
        t0 = time.perf_counter()

        def log_call(args: dict, outcome: str) -> None:
            """Record the call in tool_calls."""
            telemetry.record_tool_call(
                trace_id=turn.trace_id, tool=name, args=args, outcome=outcome,
                latency_ms=int((time.perf_counter() - t0) * 1000),
            )
            logger.info("tool_called", tool=name, outcome=outcome)

        try:
            args = json.loads(input_json) if input_json and input_json.strip() else {}
        except (TypeError, ValueError):
            log_call({}, "bad_arguments")
            return json.dumps(
                {"error": "bad_arguments", "detail": "the arguments aren't JSON; call again by the schema"},
                ensure_ascii=False,
            )
        # Barrier 2: a refused call never reaches the server.
        decision = permissions.admit(session.allowlist, name, args)
        if not decision.allowed:
            log_call(args, f"denied:{decision.reason[:40]}")
            record_entry(turn, name, outcome="denied", args=args, detail=f"barrier=2 {decision.reason}")
            return json.dumps(
                {"error": "denied", "reason": decision.reason,
                 "detail": "this user can't do this operation; offer an operator if they need one"},
                ensure_ascii=False,
            )
        try:
            tool_result = await session.mcp_pool.call(session.mcp_pool.resource_of(name), name, args)
        except MCPError as error:
            # The model gets the code and the hints, and can correct its call.
            hints = error.data if isinstance(error.data, dict) else {}
            log_call(args, str(getattr(error, "message", "tool_error"))[:40])
            return json.dumps(
                {"error": getattr(error, "message", "tool_failed")[:60], **hints},
                ensure_ascii=False,
            )
        except Exception as error:  # noqa: BLE001 — the model gets the failure and can report it
            logger.warning("tool_call_failed", tool=name, error=repr(error))
            log_call(args, "tool_failed")
            return json.dumps(
                {"error": "tool_failed", "detail": str(error)[:160]},
                ensure_ascii=False,
            )

        log_call(args, "tool_failed" if tool_result.get("error") == "tool_failed" else "ok")
        logger.debug("tool_result", tool=name, args=args, result=shorten_for_log(tool_result))
        if name.startswith("prepare_") and tool_result.get("ok"):
            async with turn.card_lock:
                tool_result = await create_card(turn, tool_result)
        return json.dumps(tool_result, ensure_ascii=False)

    return FunctionTool(
        name=name,
        description=session.mcp_pool.tool_description(name),
        params_json_schema=session.mcp_pool.tool_schema(name),
        on_invoke_tool=invoke,
        # The strict mode makes every argument required, and a model then invents the filters it
        # doesn't need.
        strict_json_schema=False,
    )


async def create_card(turn: Turn, prepared_change: dict) -> dict:
    """Make a confirmation card of a prepared change, if the policy allows it; return what the agent is told."""
    session = turn.session
    if turn.new_card:
        # The page shows one card, so a "yes" would confirm only one of two.
        record_entry(turn, prepared_change["action"], outcome="denied", args=prepared_change["details"],
                     detail="a second card in one turn")
        return {
            "card_denied": True,
            "reason": "one_change_at_a_time",
            "next": "tell the user that changes are confirmed one at a time: they answer the first card, "
            "then ask for this change again",
        }
    # Built before the policy is asked: the PDP counts the same lifetime from its own decision, so a
    # card that is live here is live there too.
    card = cards.build_new_card(
        session_id=session.session_id, sub=session.user.sub, action=prepared_change["action"],
        details=prepared_change["details"], view=prepared_change["view"],
    )
    decision = await session.policy_client.prepare(card, guard_ok=turn.guard_ok)
    if not decision.allowed:
        record_card_entry(turn, card, outcome="denied", detail=f"pdp Prepare {decision.reason}")
        refusal = OUTAGE_BY_DENIAL_REASON.get(decision.reason, "they aren't allowed to do this operation")
        return {
            "card_denied": True,
            "reason": decision.reason,
            "next": f"tell the user plainly that {refusal}; offer an operator if they insist",
        }
    turn.new_card = card
    logger.info("card_created", pending_id=card.pending_id, action=card.action)
    return {
        "card_created": True,
        "card": card.public_view(),
        "next": "tell the user what the card says and ask them to confirm with \"yes\" or \"no\"; "
        "you can't carry it out yourself, that happens after their \"yes\"",
    }


def build_agent_tools(turn: Turn, names: list[str]) -> list[FunctionTool]:
    """Barrier 1: return those of the named tools that the session may use, ready for an agent."""
    session = turn.session
    visible = set(permissions.visible_tools(session.allowlist, session.mcp_pool.tool_names()))
    return [build_agent_tool(turn, name) for name in names if name in visible]
