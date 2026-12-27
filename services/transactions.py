"""The read-only MCP server of transactions and commission rules."""
from __future__ import annotations

from mcp.server.auth.middleware.auth_context import get_access_token

from core.config import RESOURCES
from core.money import convert_cents_to_dollars, to_cents
from core.server_auth import make_mcp_server
from services import store

transactions = make_mcp_server(
    "transactions",
    resource=RESOURCES["transactions"],
    instructions="Account transactions and fee rules. The client is known from the call's token.",
)


def _subject() -> str:
    at = get_access_token()
    assert at is not None and at.subject, "the tool was called without a verified token"
    return at.subject


@transactions.tool()
def list_recent_transactions(limit: int = 10) -> dict:
    """The calling client's latest transactions: date, shop, amount in dollars, category."""
    sub = _subject()
    rows = store.recent_transactions(sub, max(1, min(limit, 30)))
    return {"client_id": sub, "transactions": [convert_cents_to_dollars(row) for row in rows]}


@transactions.tool()
def find_transactions(
    period: str = "",
    category: str = "",
    merchant: str = "",
    amount_min_usd: float | None = None,
    amount_max_usd: float | None = None,
    direction: str = "",
) -> dict:
    """Find the calling client's transactions. Every filter is optional.

    period: a month as "YYYY-MM", for example 2026-09; category: Groceries,
    Fees, Subscriptions, Transfers and so on; merchant: a shop or a recipient;
    amount_min_usd and amount_max_usd: the bounds of the amount in dollars;
    direction: "in" (received) or "out" (spent).
    """
    sub = _subject()
    rows = store.find_transactions(
        sub,
        period=period or None,
        category=category or None,
        merchant=merchant or None,
        min_cents=None if amount_min_usd is None else to_cents(amount_min_usd),
        max_cents=None if amount_max_usd is None else to_cents(amount_max_usd),
        direction=direction or None,
    )
    return {"client_id": sub, "transactions": [convert_cents_to_dollars(row) for row in rows], "count": len(rows)}


@transactions.tool()
def get_transaction(txn_id: str) -> dict:
    """One transaction by its txn_id, taken from the results of a search or a list."""
    sub = _subject()
    row = store.transaction(sub, str(txn_id).strip())
    if row is None:
        return {"error": "not_found", "hint": "take the id from find_transactions"}
    return convert_cents_to_dollars(row)


@transactions.tool()
def list_commission_rules(product: str = "") -> dict:
    """The bank's fee rules: card fees, cash withdrawals, transfers.

    product: the product's name, for example Everyday debit card; empty for
    all rules.
    """
    _sub = _subject()  # the rules are public, but a call still needs a token
    rows = store.commission_rules(product or None)
    return {"rules": [convert_cents_to_dollars(row) for row in rows]}
