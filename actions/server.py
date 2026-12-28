"""The action server (MCP): prepares cards for the client to confirm and executes the confirmed ones."""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import NoReturn

import uvicorn
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.shared.exceptions import MCPError
from starlette.applications import Starlette
from starlette.routing import Mount

from actions import service as actions_service
from actions.contracts import ActionError
from core.config import ACTIONS_PORT, RESOURCES
from core.mcp_errors import REFUSED_CODE
from core.server_auth import make_mcp_server

ACTIONS = make_mcp_server(
    "actions",
    resource=RESOURCES["actions"],
    instructions=(
        "The client's actions. prepare_* changes nothing: it returns a card for "
        "the user to confirm. The change is made outside the agent, after a clear "
        "\"yes\". The client is known from the call's token."
    ),
)


def _subject() -> str:
    # The client comes from the checked token: no tool takes a client's id, so a
    # model can't act for someone else.
    at = get_access_token()
    assert at is not None and at.subject, "the tool was called without a verified token"
    return at.subject


def _tool_error(e: ActionError) -> NoReturn:
    """Raise the refusal as an MCP error that carries its code and hints."""
    raise MCPError(code=REFUSED_CODE, message=e.code, data=e.to_tool_result())


@ACTIONS.tool()
async def prepare_block_card(mask: str) -> dict:
    """Prepare the blocking of a card: check that it is possible and return a confirmation card.

    Changes NOTHING: the card is blocked only after the user's clear "yes".
    mask: the last 4 digits of the card, as the user gave them. If the user has
    several cards and didn't say which, list them and ask which one to block.
    """
    try:
        return {"ok": True, **await actions_service.prepare_block_card(_subject(), mask)}
    except ActionError as e:
        _tool_error(e)


@ACTIONS.tool()
async def prepare_set_transfer_limit(mask: str, period: str, amount_usd: float) -> dict:
    """Prepare a new transfer limit for a card and return a confirmation card.

    Changes NOTHING: the limit is changed only after the user's clear "yes".
    mask: the last 4 digits of the card; period: "daily" or "monthly";
    amount_usd: the new limit in dollars.
    """
    try:
        return {"ok": True, **await actions_service.prepare_set_transfer_limit(_subject(), mask, period, amount_usd)}
    except ActionError as e:
        _tool_error(e)


@ACTIONS.tool()
async def prepare_contacts_update(phone: str | None = None, email: str | None = None) -> dict:
    """Prepare new contact details (phone, email or both) and return a confirmation card.

    Changes NOTHING: the details are changed only after the user's clear
    "yes". Pass only what changes.
    """
    try:
        return {"ok": True, **await actions_service.prepare_contacts_update(_subject(), phone, email)}
    except ActionError as e:
        _tool_error(e)


# On the server's list like the other tools, but the app never shows it to a model.
@ACTIONS.tool()
async def execute_action(action: str, details_json: str, pending_id: str, idempotency_key: str) -> dict:
    """CARRY OUT a confirmed action.

    Not for an agent: the chat's own code calls it after the user's clear
    "yes" to the card pending_id. A repeat with the same key doesn't carry
    out the operation again.
    """
    try:
        return await actions_service.execute_action(_subject(), action, details_json, idempotency_key)
    except ActionError as e:
        _tool_error(e)


@ACTIONS.tool()
async def create_ticket(subject: str, note: str) -> dict:
    """Open a request to a live support operator.

    subject: the topic in a few words; note: what the client's request is
    about. Returns the ticket number.
    """
    return await actions_service.create_ticket(_subject(), subject, note)


@asynccontextmanager
async def lifespan(app):
    manager = ACTIONS.session_manager.run()
    await manager.__aenter__()
    try:
        yield
    finally:
        await manager.__aexit__(None, None, None)


app = Starlette(
    routes=[Mount("/actions", app=ACTIONS.streamable_http_app())],
    lifespan=lifespan,
)

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=ACTIONS_PORT, log_level="warning")
