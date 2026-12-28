"""The read-only MCP server of accounts, cards, limits and contacts."""
from __future__ import annotations

from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.shared.exceptions import MCPError

from core.config import RESOURCES
from core.money import convert_cents_to_dollars
from core.server_auth import make_mcp_server
from mock_bank import store

FORBIDDEN_CODE = -32003  # our own JSON-RPC error code: the role isn't allowed

accounts = make_mcp_server(
    "accounts",
    resource=RESOURCES["accounts"],
    instructions="The client's accounts, cards, limits and contact details. The client is known from the call's token.",
)


def _subject() -> tuple[str, dict]:
    # The client comes from the checked token, so a model can't ask for someone
    # else's data. Only get_client_overview takes a client's id, and it checks that
    # the role is operator.
    at = get_access_token()
    assert at is not None and at.subject, "the tool was called without a verified token"
    return at.subject, at.claims or {}


def _require_role(*roles: str) -> tuple[str, dict]:
    sub, claims = _subject()
    if claims.get("role") not in roles:
        raise MCPError(
            code=FORBIDDEN_CODE,
            message="forbidden: role required",
            data={"error": "forbidden", "required_roles": list(roles), "sub": sub},
        )
    return sub, claims


@accounts.tool()
def get_my_overview() -> dict:
    """The calling client at a glance: name, accounts with balances, and cards."""
    sub, _ = _subject()
    record, rows = store.client(sub), store.accounts(sub)
    if record is None or not rows:
        return {"error": "not_found"}
    return {
        "client_id": sub,
        "name": record["name"],
        "accounts": [convert_cents_to_dollars(account) for account in rows],
        "cards": store.cards(sub),
    }


@accounts.tool()
def get_my_cards() -> dict:
    """The calling client's cards: mask, product, status, account, expiry date."""
    sub, _ = _subject()
    rows = store.cards(sub)
    if not rows:
        return {"error": "not_found"}
    return {"client_id": sub, "cards": rows}


@accounts.tool()
def get_card_limits(mask: str) -> dict:
    """The daily and monthly transfer limits of the calling client's card.

    mask: the last 4 digits of the card. A mask of someone else's card gives
    not_found: only the caller's cards are searched.
    """
    sub, _ = _subject()
    # A model writes the mask in its own way: "•4417", "*4417", " 4417 ".
    digits = "".join(ch for ch in str(mask) if ch.isdigit())
    card = store.card_by_mask(sub, digits)
    if card is None:
        return {
            "error": "not_found",
            "hint": "check the mask: the last 4 digits of a card from get_my_cards",
        }
    return convert_cents_to_dollars({
        "client_id": sub,
        "mask": card["mask"],
        "product": card["product"],
        "status": card["status"],
        "daily_limit_cents": card["daily_limit_cents"],
        "monthly_limit_cents": card["monthly_limit_cents"],
    })


@accounts.tool()
def get_my_contacts() -> dict:
    """The calling client's contact details: the phone and the email in the profile."""
    sub, _ = _subject()
    record = store.client(sub)
    if record is None:
        return {"error": "not_found"}
    return {
        "client_id": sub,
        "name": record["name"],
        "phone": record["phone"],
        "email": record["email"],
    }


@accounts.tool()
def get_client_overview(client_id: str) -> dict:
    """A client at a glance, for a support operator (role=operator).

    client_id: the client's number. The server checks the caller's role.
    """
    _sub, _claims = _require_role("operator")
    record = store.client(client_id)
    if record is None:
        return {"error": "not_found"}
    return {
        "client_id": client_id,
        "name": record["name"],
        "accounts": [convert_cents_to_dollars(account) for account in store.accounts(client_id)],
        "cards": store.cards(client_id),
    }
