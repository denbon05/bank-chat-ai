"""The MCP servers' tools as tools of an agent, with permissions, a journal and confirmation cards."""
from __future__ import annotations

import json
import time

from agents import FunctionTool
from agents.run_context import RunContextWrapper
from mcp.shared.exceptions import MCPError

from api.repositories import cards, telemetry
from api.turn import permissions
from api.turn.journal import record_entry
from api.turn.state import Turn
from core.logging import get_logger, shorten_for_log

logger = get_logger(__name__)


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
            tool_result = await session.pool.call(session.pool.resource_of(name), name, args)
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
            tool_result = await create_card(turn, tool_result)
        return json.dumps(tool_result, ensure_ascii=False)

    return FunctionTool(
        name=name,
        description=session.pool.tool_description(name),
        params_json_schema=session.pool.tool_schema(name),
        on_invoke_tool=invoke,
        # The strict mode makes every argument required, and a model then invents the filters it
        # doesn't need.
        strict_json_schema=False,
    )


async def create_card(turn: Turn, prepared_change: dict) -> dict:
    """Make a confirmation card of a prepared change, if the policy allows it; return what the agent is told."""
    session = turn.session
    card = cards.create(session, action=prepared_change["action"], details=prepared_change["details"],
                        view=prepared_change["view"])
    decision = await session.pep.prepare(card, guard_ok=turn.guard_ok)
    if not decision.allowed:
        cards.settle(session, card, state="denied")
        record_entry(turn, card.action, outcome="denied", args=card.details,
                     detail=f"pdp Prepare {decision.reason}")
        return {
            "card_denied": True,
            "reason": decision.reason,
            "next": "tell the user plainly that the operation didn't pass the permission check; "
            "offer an operator if they insist",
        }
    logger.info("card_created", pending_id=card.pending_id, action=card.action)
    return {
        "card_created": True,
        "card": card.public_view(ttl_sec=120),
        "next": "tell the user what the card says and ask them to confirm with \"yes\" or \"no\"; "
        "you can't carry it out yourself, that happens after their \"yes\"",
    }


def build_agent_tools(turn: Turn, names: list[str]) -> list[FunctionTool]:
    """Barrier 1: return those of the named tools that the session may use, ready for an agent."""
    session = turn.session
    visible = set(permissions.visible_tools(session.allowlist, session.pool.tool_names()))
    return [build_agent_tool(turn, name) for name in names if name in visible]
