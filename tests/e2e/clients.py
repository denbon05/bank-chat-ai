"""Clients of the running stack: HTTP for the services, the app's own pool for the MCP servers."""
import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx2

from app.cards import Card
from core import config, db
from core.mcpclient import McpPool
from core.tokens import Tokens

HTTP_TIMEOUT_SEC = 15
# trust_env=False: a system proxy must not intercept calls to 127.0.0.1.
HTTP_CLIENT = httpx2.Client(trust_env=False, timeout=HTTP_TIMEOUT_SEC)
ANNA = config.USERS["anna"]


def fetch_bank_data(path: str) -> dict:
    """Return what the bank's mock holds for Anna under the path."""
    response = HTTP_CLIENT.get(f"{config.STAND_URL}/mock/{path}", params={"sub": ANNA.sub})
    response.raise_for_status()
    return response.json()


def read_card_status(mask: str) -> str:
    """Return the status of Anna's bank card."""
    status_by_mask = {card["mask"]: card["status"] for card in fetch_bank_data("cards")["cards"]}
    return status_by_mask[mask]


def issue_token(*, login: str, resource_key: str) -> str:
    """Return the token the issuer gives the user for one MCP server."""
    response = HTTP_CLIENT.post(
        f"{config.ISSUER_URL}/token",
        json={"resource": config.RESOURCES[resource_key], "user": login},
    )
    response.raise_for_status()
    return response.json()["access_token"]


@asynccontextmanager
async def connect_mcp_pool(*, login: str, resource_key: str) -> AsyncIterator[McpPool]:
    """Yield the user's connection to one MCP server."""
    mcp_pool = McpPool(Tokens(login), resource_keys=(resource_key,))
    await mcp_pool.connect()
    try:
        yield mcp_pool
    finally:
        await mcp_pool.close()


def list_tool_schemas(*, login: str, resource_key: str) -> dict[str, dict]:
    """Return the arguments' schema of every tool the MCP server lists for the user, by tool name."""
    async def request_schemas() -> dict[str, dict]:
        async with connect_mcp_pool(login=login, resource_key=resource_key) as mcp_pool:
            return {name: mcp_pool.tool_schema(name) for name in mcp_pool.tool_names()}

    return asyncio.run(request_schemas())


def call_tool(*, login: str, resource_key: str, tool_name: str, arguments: dict) -> dict:
    """Return the result of a tool called for the user; a refused call raises MCPError."""
    async def request_call() -> dict:
        async with connect_mcp_pool(login=login, resource_key=resource_key) as mcp_pool:
            return await mcp_pool.call(resource_key, tool_name, arguments)

    return asyncio.run(request_call())


def open_chat_session(login: str) -> httpx2.Response:
    """Ask the api to open a chat session for the user."""
    return HTTP_CLIENT.post(f"{config.BACKEND_URL}/api/session", json={"user": login})


def send_chat_message(*, session_id: str, message: str) -> list[dict]:
    """Send a message to the chat and return the turn's events in order."""
    response = HTTP_CLIENT.post(
        f"{config.BACKEND_URL}/api/chat", json={"session_id": session_id, "message": message}
    )
    response.raise_for_status()
    # Server-sent events: a `data: <json>` line per event.
    return [json.loads(line.removeprefix("data: ")) for line in response.iter_lines()
            if line.startswith("data: ")]


def type_yes(card: Card) -> list[dict]:
    """Answer the card with a typed "yes" and return the turn's events."""
    # I18N: the api recognises a Russian "yes".
    return send_chat_message(session_id=card.session_id, message="да")


def press_yes(card: Card) -> dict:
    """Press the card's "yes" button and return the api's answer."""
    response = HTTP_CLIENT.post(f"{config.BACKEND_URL}/api/cards/{card.pending_id}/decision",
                                json={"session_id": card.session_id, "answer": "yes"})
    response.raise_for_status()
    return response.json()


def read_policy_events(session_id: str) -> list[dict]:
    """Return the PDP's journal of the session, the oldest decision first."""
    return db.fetchall(
        "select action, decision, reason from policy_events where session_id = %s order by id",
        (session_id,),
    )
