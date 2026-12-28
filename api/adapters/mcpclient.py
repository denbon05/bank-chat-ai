"""A session's connections to the MCP servers."""
from __future__ import annotations

import json

import httpx2 as httpx
from agents.mcp import MCPServerStreamableHttp
from mcp.shared.exceptions import MCPError
from mcp.types import TextContent, Tool

from core import config
from core.logging import get_logger

logger = get_logger(__name__)

FORBIDDEN_CODE = -32003


def _client_factory(headers=None, timeout=None, auth=None, **kwargs):
    """Return an HTTP client that ignores the system proxy."""
    return httpx.AsyncClient(headers=headers, timeout=timeout, auth=auth, trust_env=False)


class McpPool:
    """The MCP servers a session is connected to, by resource key."""

    def __init__(self, tokens, resource_keys: tuple[str, ...]) -> None:
        self.tokens = tokens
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
        token = await self.tokens.get(key)
        url = self._url(key)
        server = MCPServerStreamableHttp(
            params={
                "url": url,
                # Sent with every request of the connection, so a new token
                # needs a new connection.
                "headers": {"Authorization": f"Bearer {token}"},
                "httpx_client_factory": _client_factory,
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
        """Call a tool; after an error, reconnect with a new token and try once more."""
        try:
            return await self._call_once(resource_key, tool_name, args)
        except MCPError as e:
            if getattr(e, "code", None) == FORBIDDEN_CODE:
                raise  # the user's role is refused; a new token has the same role
            return await self._recover_and_retry(resource_key, tool_name, args)
        except Exception:  # noqa: BLE001 — whatever failed, one reconnect may help
            return await self._recover_and_retry(resource_key, tool_name, args)

    async def _recover_and_retry(self, resource_key: str, tool_name: str, args: dict | None) -> dict:
        await self.tokens.refresh(resource_key)
        old = self._servers.pop(resource_key, None)
        if old is not None:
            try:
                await old.__aexit__(None, None, None)
            except Exception:  # noqa: BLE001, S110 — a failed close must not break the session
                pass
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
            try:
                await server.__aexit__(None, None, None)
            except Exception:  # noqa: BLE001, S110 — a failed close must not break the session
                pass
        self._servers.clear()
