"""Which failed calls the api sends to an MCP server again."""
import asyncio

import pytest
from mcp.shared.exceptions import MCPError
from mcp.types import INTERNAL_ERROR, REQUEST_TIMEOUT

from api.adapters.access_tokens import AccessTokens
from api.adapters.mcp_pool import McpPool
from core.mcp_errors import REFUSED_CODE


class FailingPool(McpPool):
    """Servers that answer every first call with an error and the repeated one with a ticket."""

    def __init__(self, error_code: int) -> None:
        super().__init__(AccessTokens("anna-client"), resource_keys=())
        self.error = MCPError(code=error_code, message="failed")
        self.call_count = 0

    async def _call_once(self, resource_key: str, tool_name: str, args: dict | None) -> dict:
        self.call_count += 1
        raise self.error

    async def _recover_and_retry(self, resource_key: str, tool_name: str, args: dict | None) -> dict:
        self.call_count += 1
        return {"ticket_id": "t_1"}


@pytest.mark.parametrize(("error_code", "call_count"), [
    (REQUEST_TIMEOUT, 1),
    (REFUSED_CODE, 1),
    # The server's answer to an expired token.
    (INTERNAL_ERROR, 2),
])
def test_only_a_call_that_was_not_carried_out_is_repeated(error_code: int, call_count: int) -> None:
    """A ticket that timed out may be open already, and a second call would open another."""
    pool = FailingPool(error_code)

    async def create_ticket() -> None:
        try:
            await pool.call("actions", "create_ticket")
        except MCPError as error:
            assert error is pool.error

    asyncio.run(create_ticket())
    assert pool.call_count == call_count
