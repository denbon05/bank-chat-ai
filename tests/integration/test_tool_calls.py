"""A bank tool as a model gets it, and its call with a real database: the outcome in the journal."""
import asyncio
import json

import pytest
from agents import FunctionTool
from agents.tool_context import ToolContext

from api.adapters import guardrail_client
from api.adapters.guardrail_client import Verdict
from api.adapters.policy_client import Decision
from api.agents.tools import build_agent_tool
from api.turn.guardrail_checks import check_input
from api.turn.state import Turn
from core import db
from tests.integration.stubs import (
    FIND_TRANSACTIONS,
    TOOL_FAILED,
    StubMcpPool,
    StubPolicyClient,
    build_session,
)


async def invoke_tool(tool: FunctionTool, args: dict[str, str]) -> dict:
    """Call the tool as a model does and return what the model gets."""
    tool_arguments = json.dumps(args)
    context = ToolContext(None, tool_name=tool.name, tool_call_id="call_1", tool_arguments=tool_arguments)
    return json.loads(await tool.on_invoke_tool(context, tool_arguments))


def call_tool(tool: FunctionTool, **args: str) -> dict:
    """Call the tool alone and return what the model gets."""
    return asyncio.run(invoke_tool(tool, args))


def test_optional_arguments_stay_optional_for_the_model() -> None:
    """A model that must fill every filter invents the ones it doesn't need."""
    tool = build_agent_tool(Turn(build_session()), "find_transactions")
    assert tool.params_json_schema == FIND_TRANSACTIONS.input_schema


@pytest.mark.parametrize(("answer", "outcome"), [
    ({"transactions": []}, "ok"),
    (TOOL_FAILED, "tool_failed"),
    # An answer about the data, not a broken call.
    ({"error": "not_found"}, "ok"),
])
def test_journal_tells_a_failed_call_from_an_answer(answer: dict, outcome: str) -> None:
    """The gate counts the failed calls in schema_validity."""
    turn = Turn(build_session(mcp_pool=StubMcpPool(answer)))
    call_tool(build_agent_tool(turn, "find_transactions"))
    rows = db.fetchall("select outcome from tool_calls where trace_id = %s", (turn.trace_id,))
    assert [row["outcome"] for row in rows] == [outcome]


def test_long_arguments_reach_the_journal_whole() -> None:
    """A ticket's note may be as long as the client's message, and cut JSON would break the insert."""
    turn = Turn(build_session())
    long_args = {"period": "2026-09 " * 100}
    call_tool(build_agent_tool(turn, "find_transactions"), **long_args)
    rows = db.fetchall("select args from tool_calls where trace_id = %s", (turn.trace_id,))
    assert [row["args"] for row in rows] == [long_args]


def test_later_checked_turn_does_not_open_the_actions_of_an_unchecked_one(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """The guardrail's verdict belongs to its turn: another turn of the session can't replace it."""
    async def check_after_an_outage(text: str, mode: str) -> Verdict:
        return Verdict(safe=True, available=text != "sent during the outage")

    monkeypatch.setattr(guardrail_client, "check", check_after_an_outage)
    session = build_session()
    unchecked_turn, checked_turn = Turn(session), Turn(session)
    asyncio.run(check_input(unchecked_turn, "sent during the outage"))
    asyncio.run(check_input(checked_turn, "sent after it"))

    refusal = call_tool(build_agent_tool(unchecked_turn, "prepare_block_card"))
    assert (refusal["card_denied"], refusal["reason"]) == (True, "guard_not_ok")
    assert call_tool(build_agent_tool(checked_turn, "prepare_block_card"))["card_created"]


@pytest.mark.parametrize(("reason", "explanation"), [
    ("guard_not_ok", "the safety check isn't working"),
    ("pdp_unavailable", "the permission check isn't working"),
    ("no_write_scope", "they aren't allowed to do this operation"),
])
def test_agent_learns_why_the_card_was_refused(reason: str, explanation: str) -> None:
    """During an outage the client must not hear that they have no right to the change."""
    policy_client = StubPolicyClient(prepare_decision=Decision(allowed=False, reason=reason))
    turn = Turn(build_session(policy_client=policy_client), guard_ok=True)
    refusal = call_tool(build_agent_tool(turn, "prepare_block_card"), mask="4417")
    assert explanation in refusal["next"]


def test_turn_makes_one_card_of_two_parallel_calls() -> None:
    """The page shows one card, so the agent must not ask the client to confirm two."""
    turn = Turn(build_session(), guard_ok=True)
    tool = build_agent_tool(turn, "prepare_block_card")

    async def call_twice() -> tuple[dict, dict]:
        return await asyncio.gather(invoke_tool(tool, {"mask": "4417"}), invoke_tool(tool, {"mask": "8902"}))

    first_answer, second_answer = asyncio.run(call_twice())
    assert first_answer["card_created"]
    assert (second_answer["card_denied"], second_answer["reason"]) == (True, "one_change_at_a_time")
