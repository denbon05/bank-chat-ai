"""Clients of the running stack: HTTP for the services, the MCP SDK for the MCP servers."""
import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx2
from mcp.client.client import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import MCPError
from mcp.types import CallToolResult, TextContent, Tool

from core import config, db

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
async def connect_mcp(*, login: str, resource_key: str) -> AsyncIterator[Client]:
    """Yield a client of the MCP server that sends the user's token for it."""
    headers = {"Authorization": f"Bearer {issue_token(login=login, resource_key=resource_key)}"}
    async with (
        httpx2.AsyncClient(
            headers=headers, trust_env=False, timeout=HTTP_TIMEOUT_SEC
        ) as http_client,
        Client(
            streamable_http_client(
                f"{config.RESOURCES[resource_key]}/mcp", http_client=http_client
            )
        ) as mcp_client,
    ):
        yield mcp_client


def list_tools(*, login: str, resource_key: str) -> list[Tool]:
    """Return the tools the MCP server lists for the user."""
    async def request_tools() -> list[Tool]:
        async with connect_mcp(login=login, resource_key=resource_key) as mcp_client:
            return (await mcp_client.list_tools()).tools

    return asyncio.run(request_tools())


def call_tool(*, login: str, resource_key: str, tool_name: str, arguments: dict) -> dict:
    """Return the result of a tool called for the user; a refused call raises MCPError."""
    async def request_call() -> CallToolResult | MCPError:
        async with connect_mcp(login=login, resource_key=resource_key) as mcp_client:
            # Returned and raised below: leaving the client would wrap a raised error in a group.
            try:
                return await mcp_client.call_tool(tool_name, arguments)
            except MCPError as error:
                return error

    result = asyncio.run(request_call())
    if isinstance(result, MCPError):
        raise result
    # The servers send a dict as JSON text in the first content block.
    first_block = result.content[0]
    assert isinstance(first_block, TextContent)
    return json.loads(first_block.text)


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


def read_policy_events(session_id: str) -> list[dict]:
    """Return the PDP's journal of the session, the oldest decision first."""
    return db.fetchall(
        "select action, decision, reason from policy_events where session_id = %s order by id",
        (session_id,),
    )
