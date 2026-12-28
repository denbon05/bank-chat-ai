"""What a session's token lets its models see and call."""
import pytest

from api.turn.permissions import Allowlist, Decision, admit, allowlist_from_claims, visible_tools
from core import config


def build_allowlist(login: str) -> Allowlist:
    """Return the allowlist from the claims the issuer puts in the user's token."""
    user = config.USERS[login]
    return allowlist_from_claims(
        {"sub": user.sub, "role": user.role, "scope": " ".join(user.scopes)}
    )


@pytest.mark.parametrize(("login", "tool_name", "is_visible"), [
    # Each action has a scope of its own, and Anna's token has all three.
    ("anna-client", "prepare_block_card", True),
    ("anna-client", "prepare_set_transfer_limit", True),
    ("anna-client", "prepare_contacts_update", True),
    # Ben's token only reads.
    ("ben-readonly", "get_my_overview", True),
    ("ben-readonly", "prepare_block_card", False),
    # An operator looks at any client's data and changes nothing.
    ("olivia-operator", "get_client_overview", True),
    ("olivia-operator", "prepare_block_card", False),
    # Code executes a confirmed card, never a model.
    ("anna-client", "execute_action", False),
    ("ben-readonly", "execute_action", False),
    ("olivia-operator", "execute_action", False),
])
def test_token_decides_the_visible_tools(login: str, tool_name: str, is_visible: bool) -> None:
    """A model sees a tool only when the token's role and scopes allow it."""
    assert (tool_name in visible_tools(build_allowlist(login), [tool_name])) is is_visible


@pytest.mark.parametrize(("login", "operation", "arguments", "decision"), [
    # The last digits pick one of the client's own cards: they are no identity.
    ("anna-client", "prepare_block_card", {"mask": "4417"}, Decision(True)),
    ("ben-readonly", "prepare_block_card", {"mask": "2109"},
     Decision(False, "operation_not_allowed:prepare_block_card")),
    # The client comes from the token, never from the arguments.
    ("anna-client", "prepare_block_card", {"sub": "u_9b1c", "mask": "4417"},
     Decision(False, "object_from_arguments:sub")),
    # An operator names the client to look at; the accounts server checks the role.
    ("olivia-operator", "get_client_overview", {"client_id": "u_4f2a"}, Decision(True)),
    ("anna-client", "execute_action", {}, Decision(False, "operation_not_allowed:execute_action")),
])
def test_admit_checks_the_operation_and_its_arguments(
    login: str, operation: str, arguments: dict, decision: Decision
) -> None:
    """A call the session may not make is refused with its reason, before it reaches a server."""
    assert admit(build_allowlist(login), operation, arguments) == decision
