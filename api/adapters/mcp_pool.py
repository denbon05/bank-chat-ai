"""A session's connections to the MCP servers."""
from __future__ import annotations

import json

import httpx2 as httpx
from agents.mcp import MCPServerStreamableHttp
from mcp.shared.exceptions import MCPError
from mcp.types import REQUEST_TIMEOUT, TextContent, Tool

from api.adapters.access_tokens import AccessTokens
from core import config
from core.logging import get_logger
from core.mcp_errors import FORBIDDEN_CODE, REFUSED_CODE

logger = get_logger(__name__)

# A refusal stays the same with a new token, and a call that timed out may have been carried out:
# asked again, create_ticket would open a second ticket.
FINAL_ERROR_CODES = (FORBIDDEN_CODE, REFUSED_CODE, REQUEST_TIMEOUT)


def build_http_client_without_proxy(headers=None, timeout=None, auth=None, **kwargs):
    """Return an HTTP client that ignores the system proxy."""
    return httpx.AsyncClient(headers=headers, timeout=timeout, auth=auth, trust_env=False)


class McpPool:
    """The MCP servers a session is connected to, by resource key."""

    def __init__(self, access_tokens: AccessTokens, resource_keys: tuple[str, ...]) -> None:
        self.access_tokens = access_tokens
        self.resource_keys = resource_keys
        self._servers: dict[str, MCPServerStreamableHttp] = {}
        self._tools: dict[str, tuple[str, Tool]] = {}  # tool name → (resource key, tool)

    async def connect(self) -> None:
        for key in self.resource_keys:
            await self._connect(key)
        for key, server in self._servers.items():
            for tool in await server.list_tools():
                self._tools[tool.name] = (key, tool)

    async def _connect(self, key: str) -> MCPServerStreamableHttp:
        token = await self.access_tokens.get(key)
        url = self._url(key)
        server = MCPServerStreamableHttp(
            params={
                "url": url,
                # Sent with every request of the connection, so a new token
                # needs a new connection.
                "headers": {"Authorization": f"Bearer {token}"},
                "httpx_client_factory": build_http_client_without_proxy,
            },
        )
        await server.__aenter__()
        self._servers[key] = server
        return server

    def _url(self, key: str) -> str:
        if key == "actions":
            return f"{config.ACTIONS_URL}/actions/mcp"
        return f"{config.MOCK_BANK_URL}/{key}/mcp"

    def tool_names(self) -> list[str]:
        return sorted(self._tools)

    def resource_of(self, name: str) -> str:
        """Return the resource key of the server that has the tool."""
        return self._tools[name][0]

    def tool_schema(self, name: str) -> dict:
        tool = self._tools[name][1]
        return dict(tool.input_schema)

    def tool_description(self, name: str) -> str:
        return self._tools[name][1].description or name

    async def call(self, resource_key: str, tool_name: str, args: dict | None = None) -> dict:
        """Call a tool; after an expired token or a lost connection, reconnect and try once more."""
        try:
            return await self._call_once(resource_key, tool_name, args)
        except Exception as error:
            if isinstance(error, MCPError) and error.code in FINAL_ERROR_CODES:
                raise
            logger.warning("mcp_call_repeated", tool=tool_name, error=repr(error))
            return await self._recover_and_retry(resource_key, tool_name, args)

    async def _recover_and_retry(self, resource_key: str, tool_name: str, args: dict | None) -> dict:
        await self.access_tokens.refresh(resource_key)
        old = self._servers.pop(resource_key, None)
        if old is not None:
            await self._close_server(old)
        await self._connect(resource_key)
        return await self._call_once(resource_key, tool_name, args)

    async def _call_once(self, resource_key: str, tool_name: str, args: dict | None) -> dict:
        result = await self._servers[resource_key].call_tool(tool_name, args or {})
        if not result.content:
            text = "{}"
        elif isinstance(first := result.content[0], TextContent):
            text = first.text
        else:
            raise TypeError(f"{tool_name} returned {type(first).__name__}, expected text")
        if result.is_error:
            # The text says which arguments don't fit. The reason for a crash is in the server's log.
            logger.warning("tool_failed", tool=tool_name, error=text)
            return {"error": "tool_failed", "detail": text}
        try:
            return json.loads(text)
        except (TypeError, ValueError):
            return {"raw": text}

    async def close(self) -> None:
        for server in self._servers.values():
            await self._close_server(server)
        self._servers.clear()

    async def _close_server(self, server: MCPServerStreamableHttp) -> None:
        try:
            await server.__aexit__(None, None, None)
        except Exception as error:  # noqa: BLE001 — a failed close must not break the session
            logger.warning("mcp_close_failed", error=repr(error))
