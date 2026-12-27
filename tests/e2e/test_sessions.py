"""Chat sessions the api opens: who may open one and which tools it shows."""
import httpx2
import pytest

from tests.e2e.clients import open_chat_session


@pytest.mark.parametrize(("login", "status"), [
    ("anna", httpx2.codes.OK),
    ("nobody", httpx2.codes.BAD_REQUEST),
])
def test_only_a_known_user_opens_a_session(login: str, status: int) -> None:
    """A known user gets a session id, anyone else a refusal."""
    response = open_chat_session(login)
    assert response.status_code == status
    assert ("session_id" in response.json()) is (status == httpx2.codes.OK)


@pytest.mark.parametrize(("login", "tool_name", "is_visible"), [
    # A tool of each MCP server.
    ("anna", "get_my_overview", True),
    ("anna", "list_recent_transactions", True),
    ("anna", "search_kb", True),
    ("anna", "prepare_block_card", True),
    # Boris only reads, Olga is an operator.
    ("boris", "prepare_block_card", False),
    ("olga", "get_client_overview", True),
])
def test_session_shows_the_tools_of_its_token(login: str, tool_name: str, is_visible: bool) -> None:
    """The visible tools follow from the claims of the token the issuer gave the user."""
    visible_tools = open_chat_session(login).json()["visible_tools"]
    assert (tool_name in visible_tools) is is_visible
