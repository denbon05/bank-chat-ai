"""The action server's contracts, called with a real token."""
import json

import pytest
from mcp.shared.exceptions import MCPError

from app.permissions import IDENTITY_ARGS
from core import config
from tests.e2e.clients import ANNA, HTTP_CLIENT, call_tool, list_tool_schemas, read_card_status


def call_action_tool(tool_name: str, arguments: dict) -> dict:
    """Return the result of an action tool called for Anna."""
    return call_tool(login=ANNA.login, resource_key="actions",
                     tool_name=tool_name, arguments=arguments)


def test_action_tools_take_no_client_from_the_arguments() -> None:
    """No action tool has an argument that names a client: the client comes from the token."""
    schema_by_tool_name = list_tool_schemas(login=ANNA.login, resource_key="actions")
    argument_names = {argument_name for schema in schema_by_tool_name.values()
                      for argument_name in schema["properties"]}
    # An ordinary argument shows that the schemas aren't empty.
    assert "mask" in argument_names
    assert argument_names.isdisjoint(IDENTITY_ARGS)


def test_preparing_a_block_changes_nothing() -> None:
    """The tool returns the card to confirm, and the bank card stays active."""
    prepared = call_action_tool("prepare_block_card", {"mask": "4417"})
    assert (prepared["ok"], prepared["action"]) == (True, "block_card")
    assert prepared["view"]
    assert read_card_status("4417") == "active"


@pytest.mark.parametrize(("tool_name", "arguments", "error", "offered_masks", "current"), [
    # The client can pick one of their own cards.
    ("prepare_block_card", {"mask": "9999"}, "unknown_card", ["4417", "8902"], None),
    # Nothing to change: the refusal says what is set now.
    ("prepare_set_transfer_limit", {"mask": "4417", "period": "monthly", "amount_usd": 2000},
     "same_limit", [], "$2,000.00"),
    ("prepare_block_card", {"mask": "8902"}, "card_already_blocked", [], "blocked"),
])
def test_refusal_says_what_is_possible(
    tool_name: str, arguments: dict, error: str, offered_masks: list[str], current: object
) -> None:
    """A refused call has an error code and the facts a model needs to go on."""
    HTTP_CLIENT.post(f"{config.STAND_URL}/mock/admin/fixtures", json={
        "sub": ANNA.sub, "cards": [{"mask": "8902", "status": "blocked"}]}).raise_for_status()
    with pytest.raises(MCPError) as refusal:
        call_action_tool(tool_name, arguments)
    refusal_data = refusal.value.data
    assert refusal_data["error"] == error
    assert [card["mask"] for card in refusal_data.get("available", [])] == offered_masks
    assert refusal_data.get("current") == current


def test_used_key_does_not_execute_again() -> None:
    """The second execution under the same key is reported as a duplicate."""
    arguments = {
        "action": "block_card", "pending_id": "p_e2e", "idempotency_key": "block_card:p_e2e",
        "details_json": json.dumps({"card_id": "crd_anna_credit", "mask": "8902"})}
    outcomes = [call_action_tool("execute_action", arguments)["outcome"] for _ in range(2)]
    assert outcomes == ["executed", "duplicate"]
    assert read_card_status("8902") == "blocked"
