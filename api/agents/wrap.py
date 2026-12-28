"""The MCP servers' tools as tools of an agent, with permissions, a journal and confirmation cards."""
from __future__ import annotations

import json

from agents import FunctionTool
from agents.run_context import RunContextWrapper
from mcp.shared.exceptions import MCPError

from api.repositories import audit
from api.sessions import Session, pep_of
from api.turn import cards, permissions
from core.logging import get_logger, shorten_for_log

logger = get_logger(__name__)


def wrap_mcp_tool(session: Session, name: str) -> FunctionTool:
    """Return the MCP tool as a tool for this session's agents."""

    async def invoke(ctx: RunContextWrapper, input_json: str) -> str:
        import time

        t0 = time.perf_counter()

        def log_call(args: dict, outcome: str) -> None:
            """Record the call in tool_calls."""
            from core import db

            db.execute(
                "insert into tool_calls(trace_id, tool, args, outcome, latency_ms)"
                " values (%s, %s, %s, %s, %s)",
                (
                    session.trace_id or None, name,
                    json.dumps(args, ensure_ascii=False)[:400], outcome,
                    int((time.perf_counter() - t0) * 1000),
                ),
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
            audit.append(
                session.user.sub, name, "denied",
                trace_id=session.trace_id, session_id=session.session_id,
                args=args, detail=f"barrier=2 {decision.reason}",
            )
            return json.dumps(
                {"error": "denied", "reason": decision.reason,
                 "detail": "this user can't do this operation; offer an operator if they need one"},
                ensure_ascii=False,
            )
        try:
            result = await session.pool.call(session.pool.resource_of(name), name, args)
        except MCPError as e:
            # The model gets the code and the hints, and can correct its call.
            data = e.data if isinstance(e.data, dict) else {}
            log_call(args, str(getattr(e, "message", "tool_error"))[:40])
            return json.dumps(
                {"error": getattr(e, "message", "tool_failed")[:60], **data},
                ensure_ascii=False,
            )
        except Exception as e:  # noqa: BLE001 — the model gets the failure and can report it
            log_call(args, "tool_failed")
            return json.dumps(
                {"error": "tool_failed", "detail": str(e)[:160]},
                ensure_ascii=False,
            )

        log_call(args, "tool_failed" if result.get("error") == "tool_failed" else "ok")
        logger.debug("tool_result", tool=name, args=args, result=shorten_for_log(result))
        result = await _maybe_create_card(session, name, result)
        return json.dumps(result, ensure_ascii=False)

    return FunctionTool(
        name=name,
        description=session.pool.tool_description(name),
        params_json_schema=session.pool.tool_schema(name),
        on_invoke_tool=invoke,
        # The strict mode makes every argument required, and a model then invents the filters it
        # doesn't need.
        strict_json_schema=False,
    )


async def _maybe_create_card(session: Session, name: str, result: dict) -> dict:
    """Turn a successful prepare_* result into a confirmation card, if the policy allows it."""
    if not name.startswith("prepare_") or not (isinstance(result, dict) and result.get("ok")):
        return result
    card = cards.create(session, result["action"], result["details"], result["view"])
    decision = await pep_of(session).prepare(card)
    if not decision.allowed:
        cards.settle(session, card, "denied")
        audit.append(
            session.user.sub, card.action, "denied",
            trace_id=session.trace_id, session_id=session.session_id,
            args=card.details, detail=f"pdp Prepare {decision.reason}",
        )
        return {
            "card_denied": True,
            "reason": decision.reason,
            "next": "tell the user plainly that the operation didn't pass the permission check; "
            "offer an operator if they insist",
        }
    return {
        "card_created": True,
        "card": card.public_view(ttl_sec=120),
        "next": "tell the user what the card says and ask them to confirm with \"yes\" or \"no\"; "
        "you can't carry it out yourself, that happens after their \"yes\"",
    }


def wrap_tools(session: Session, names: list[str]) -> list[FunctionTool]:
    """Barrier 1: return those of the named tools that the session may use, ready for an agent."""
    known = set(session.pool.tool_names())
    visible = set(permissions.visible_tools(session.allowlist, sorted(known)))
    return [wrap_mcp_tool(session, n) for n in names if n in visible]
