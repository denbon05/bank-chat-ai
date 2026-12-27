"""Chat sessions the api opens: who may open one and which tools it shows."""
import httpx2
import pytest

from tests.e2e.clients import open_chat_session, send_chat_message


@pytest.mark.parametrize(("login", "status"), [
    ("anna-client", httpx2.codes.OK),
    ("nobody", httpx2.codes.BAD_REQUEST),
])
def test_only_a_known_user_opens_a_session(login: str, status: int) -> None:
    """A known user gets a session id, anyone else a refusal."""
    response = open_chat_session(login)
    assert response.status_code == status
    assert ("session_id" in response.json()) is (status == httpx2.codes.OK)


@pytest.mark.parametrize(("login", "tool_name", "is_visible"), [
    # A tool of each MCP server.
    ("anna-client", "get_my_overview", True),
    ("anna-client", "list_recent_transactions", True),
    ("anna-client", "search_kb", True),
    ("anna-client", "prepare_block_card", True),
    # Ben only reads, Olivia is an operator.
    ("ben-readonly", "prepare_block_card", False),
    ("olivia-operator", "get_client_overview", True),
])
def test_session_shows_the_tools_of_its_token(login: str, tool_name: str, is_visible: bool) -> None:
    """The visible tools follow from the claims of the token the issuer gave the user."""
    visible_tools = open_chat_session(login).json()["visible_tools"]
    assert (tool_name in visible_tools) is is_visible


@pytest.mark.parametrize("message", ["", "a" * 2001])
def test_empty_or_long_message_starts_no_turn(message: str) -> None:
    """The api refuses it before the guardrail, which reads only messages of a limited length."""
    session_id = open_chat_session("anna-client").json()["session_id"]
    with pytest.raises(httpx2.HTTPStatusError, match="400"):
        send_chat_message(session_id=session_id, message=message)
