"""A bank tool as a model gets it, and its call with a real database: the outcome in the journal."""
import asyncio

import pytest
from agents.tool_context import ToolContext

from app.wrap import wrap_mcp_tool
from core import db
from tests.integration.stubs import FIND_TRANSACTIONS, StubMcpPool, build_session


def test_optional_arguments_stay_optional_for_the_model() -> None:
    """A model that must fill every filter invents the ones it doesn't need."""
    tool = wrap_mcp_tool(build_session(), "find_transactions")
    assert tool.params_json_schema == FIND_TRANSACTIONS.input_schema


@pytest.mark.parametrize(("answer", "outcome"), [
    ({"transactions": []}, "ok"),
    ({"error": "tool_failed", "detail": "period: input should be a valid string"}, "tool_failed"),
    # An answer about the data, not a broken call.
    ({"error": "not_found"}, "ok"),
])
def test_journal_tells_a_failed_call_from_an_answer(answer: dict, outcome: str) -> None:
    """The gate counts the failed calls in schema_validity."""
    session = build_session(mcp_pool=StubMcpPool(answer))
    session.trace_id = f"tr_{session.session_id}"
    session.allowlist.read_ops.append("find_transactions")
    tool = wrap_mcp_tool(session, "find_transactions")
    context = ToolContext(None, tool_name=tool.name, tool_call_id="call_1", tool_arguments="{}")

    async def call_tool() -> None:
        await tool.on_invoke_tool(context, "{}")

    asyncio.run(call_tool())
    rows = db.fetchall("select outcome from tool_calls where trace_id = %s", (session.trace_id,))
    assert [row["outcome"] for row in rows] == [outcome]
