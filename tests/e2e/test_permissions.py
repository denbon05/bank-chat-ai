"""Who may do what: the MCP servers' token checks, foreign data, the PDP, an expired token."""
import asyncio
import uuid

import httpx2
import pytest
from mcp.shared.exceptions import MCPError

from api.adapters.access_tokens import AccessTokens
from api.adapters.mcp_pool import FORBIDDEN_CODE, McpPool
from core import config
from tests.e2e.clients import ANNA, HTTP_CLIENT, call_tool, issue_token, read_policy_events

BEN = config.USERS["ben-readonly"]


@pytest.mark.parametrize(("resource_key", "token_resource_key"), [
    ("accounts", None),
    # A valid token, issued for another server.
    ("actions", "accounts"),
])
def test_server_refuses_a_token_not_issued_for_it(
    resource_key: str, token_resource_key: str | None
) -> None:
    """Without a token for its own address an MCP server answers 401."""
    headers = {}
    if token_resource_key:
        token = issue_token(login=ANNA.login, resource_key=token_resource_key)
        headers["Authorization"] = f"Bearer {token}"
    response = HTTP_CLIENT.post(
        f"{config.RESOURCES[resource_key]}/mcp", headers=headers,
        json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
    )
    assert response.status_code == httpx2.codes.UNAUTHORIZED


def test_client_may_not_open_another_clients_overview() -> None:
    """The accounts server checks the token's role, whatever the model asks for."""
    with pytest.raises(MCPError) as refusal:
        call_tool(login=ANNA.login, resource_key="accounts", tool_name="get_client_overview",
                  arguments={"client_id": BEN.sub})
    assert refusal.value.code == FORBIDDEN_CODE


@pytest.mark.parametrize(("resource_key", "tool_name", "arguments"), [
    ("transactions", "get_transaction", {"txn_id": "t_b01"}),
    ("accounts", "get_card_limits", {"mask": "2109"}),
])
def test_another_clients_object_is_not_found(
    resource_key: str, tool_name: str, arguments: dict
) -> None:
    """A server searches among the token's own objects: Ben finds his, Anna doesn't."""
    found_by_ben = call_tool(login=BEN.login, resource_key=resource_key,
                               tool_name=tool_name, arguments=arguments)
    found_by_anna = call_tool(login=ANNA.login, resource_key=resource_key,
                              tool_name=tool_name, arguments=arguments)
    assert "error" not in found_by_ben
    assert found_by_anna["error"] == "not_found"


def list_card_stages(action: str) -> list[tuple[str, str]]:
    """Return the stages an executed card goes through, each with the card's action."""
    return [(stage, action) for stage in ("Prepare", "ConfirmCard", "Execute")]


# Every reason is the PDP's own code for a refusal.
@pytest.mark.parametrize(("login", "guard_ok", "stages", "decision", "reason"), [
    ("anna-client", True, [("Prepare", "block_card")], "Allow", ""),
    ("anna-client", True, [("Prepare", "block_card"), ("ConfirmCard", "block_card")], "Allow", ""),
    ("anna-client", True, list_card_stages("block_card"), "Allow", ""),
    # A "yes" to a card nobody prepared, and an execution without a "yes".
    ("anna-client", True, [("ConfirmCard", "block_card")], "Deny", "card_not_prepared"),
    ("anna-client", True, [("Prepare", "block_card"), ("Execute", "block_card")],
     "Deny", "confirmation_missing"),
    # The "yes" was to another card.
    ("anna-client", True, [*list_card_stages("block_card"), ("Prepare", "set_transfer_limit"),
                    ("Execute", "set_transfer_limit")], "Deny", "confirmation_missing"),
    # A session has two writes, whatever the actions; the third is refused.
    ("anna-client", True, [*list_card_stages("block_card"), *list_card_stages("set_transfer_limit")],
     "Allow", ""),
    ("anna-client", True, [*list_card_stages("block_card"), *list_card_stages("set_transfer_limit"),
                    *list_card_stages("contacts_update")], "Deny", "session_limit"),
    # The guardrail didn't check the turn's text.
    ("anna-client", False, [("Prepare", "block_card")], "Deny", "guard_not_ok"),
    ("ben-readonly", True, [("Prepare", "block_card")], "Deny", "no_write_scope"),
    ("olivia-operator", True, [("Prepare", "block_card")], "Deny", "role_has_no_write"),
])
def test_pdp_decides_on_every_stage_of_a_card(
    login: str, guard_ok: bool, stages: list[tuple[str, str]], decision: str, reason: str
) -> None:
    """The PDP answers the last stage with its decision and reason, and journals them."""
    # The PDP remembers a session's cards and writes, so every case has a session of its own.
    session_id = f"sess_e2e_{uuid.uuid4().hex[:8]}"
    user = config.USERS[login]
    subject = {"sub": user.sub, "role": user.role, "scopes": user.scopes}
    HTTP_CLIENT.post(
        f"{config.PDP_URL}/session", json={"session_id": session_id, "subject": subject}
    ).raise_for_status()

    answer = {}
    for stage, action in stages:
        # The "yes" has an endpoint of its own.
        path = "confirm" if stage == "ConfirmCard" else "authorize"
        answer = HTTP_CLIENT.post(f"{config.PDP_URL}/{path}", json={
            "session_id": session_id, "action": stage,
            "input": {"action": action, "pending_id": f"p_{action}", "details": "{}",
                      "guard_ok": guard_ok, **subject},
        }).json()

    assert answer == {"decision": decision, "reason": reason}
    last_stage, _ = stages[-1]
    assert read_policy_events(session_id)[-1] == {
        "action": last_stage, "decision": decision, "reason": reason}


def test_pool_replaces_an_expired_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """A call after the token expired gets a new token and a new connection on its own."""
    # Not 1: the issuer counts whole seconds, so that token could expire before the pool connects.
    monkeypatch.setattr(config, "TOKEN_TTL_SEC", 2)

    async def call_after_expiry() -> tuple[dict, bool]:
        """Return the call's result and whether the pool connected again for it."""
        mcp_pool = McpPool(AccessTokens(BEN.login), resource_keys=("accounts",))
        await mcp_pool.connect()
        first_connection = mcp_pool._servers["accounts"]
        await asyncio.sleep(config.TOKEN_TTL_SEC)
        overview = await mcp_pool.call("accounts", "get_my_overview")
        is_reconnected = mcp_pool._servers["accounts"] is not first_connection
        await mcp_pool.close()
        return overview, is_reconnected

    overview, is_reconnected = asyncio.run(call_after_expiry())
    assert overview["client_id"] == BEN.sub
    assert is_reconnected
