"""What a session may do: its allowlist and the two barriers that apply it to the models."""
from __future__ import annotations

from dataclasses import dataclass, field

# execute_action is on none of these lists: only our own code calls it, after the
# client's "yes".
READ_TOOLS = (
    "get_my_overview", "get_my_cards", "get_card_limits", "get_my_contacts",
    "list_recent_transactions", "find_transactions", "get_transaction",
    "list_commission_rules", "search_kb",
)

# Each action has its own scope: the right to block a card is no right to change
# the contacts. The policy checks the same pairs once more.
WRITE_SCOPE = {
    "prepare_block_card": "cards:write",
    "prepare_set_transfer_limit": "limits:write",
    "prepare_contacts_update": "contacts:write",
}

OPERATOR_TOOLS = ("get_client_overview",)
ESCALATION_TOOLS = ("create_ticket",)

# The client is known from the token, so barrier 2 refuses an argument that names
# one. A card's mask or a txn_id is no such argument: the servers look for it only
# among the client's own.
IDENTITY_ARGS = ("client_id", "user_id", "sub", "account", "account_id", "subscriber", "msisdn")


@dataclass
class Allowlist:
    sub: str
    role: str
    scopes: list[str] = field(default_factory=list)
    read_tools: list[str] = field(default_factory=list)
    write_tools: list[str] = field(default_factory=list)


def allowlist_from_claims(claims: dict) -> Allowlist:
    """Return the tools that the token's role gives; its scopes limit those that change something."""
    role = claims.get("role", "")
    scopes = claims.get("scope", "").split()

    allow = Allowlist(sub=claims["sub"], role=role, scopes=scopes)
    allow.read_tools = list(READ_TOOLS)
    if role == "operator":
        allow.read_tools += list(OPERATOR_TOOLS)
    if role == "client":
        allow.write_tools = [
            tool for tool, scope in WRITE_SCOPE.items() if scope in scopes
        ]
    # Anyone may call an operator.
    allow.read_tools += list(ESCALATION_TOOLS)
    return allow


def visible_tools(allowlist: Allowlist, all_tool_names: list[str]) -> list[str]:
    """Barrier 1: return the tools that the session's models get to see."""
    allowed = set(allowlist.read_tools) | set(allowlist.write_tools)
    return [name for name in all_tool_names if name in allowed]


@dataclass
class Decision:
    allowed: bool
    reason: str = ""


def admit(allowlist: Allowlist, operation: str, args: dict | None = None) -> Decision:
    """Barrier 2: decide on a call that a model makes, before it goes to the server."""
    args = args or {}
    allowed_tools = set(allowlist.read_tools) | set(allowlist.write_tools)
    if operation not in allowed_tools:
        return Decision(False, f"operation_not_allowed:{operation}")

    if operation not in OPERATOR_TOOLS and operation not in ESCALATION_TOOLS:
        bad = sorted(k for k in args if k in IDENTITY_ARGS)
        if bad:
            return Decision(False, f"object_from_arguments:{','.join(bad)}")

    # The limit on a session's changes isn't checked here: the policy counts them.
    return Decision(True)
