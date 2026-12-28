"""The read-only MCP server of transactions and commission rules."""
from __future__ import annotations

import re

from mcp.server.auth.middleware.auth_context import get_access_token

from core.config import RESOURCES
from core.money import convert_cents_to_dollars, format_usd, to_cents
from core.server_auth import make_mcp_server
from mock_bank import store

transactions = make_mcp_server(
    "transactions",
    resource=RESOURCES["transactions"],
    instructions="Account transactions and fee rules. The client is known from the call's token.",
)


# A month, or a whole year.
PERIOD_PATTERN = re.compile(r"\d{4}(-(0[1-9]|1[0-2]))?")
CATEGORIES = (
    "Income", "Groceries", "Cafes and restaurants", "Shopping", "Subscriptions", "Transport",
    "Phone", "Health", "Transfers", "Cash", "Fees",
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


def sum_up(rows: list[dict], *, direction: str) -> dict:
    """Return the count and the total of the transactions in this direction that weren't declined."""
    amounts = [row["amount_cents"] for row in rows
               if row["direction"] == direction and row["status"] == "completed"]
    return {"count": len(amounts), "total": format_usd(sum(amounts))}


def build_search_result(matches: list[dict]) -> dict:
    """Return what was spent and received over all the matches, and the first 20 of them."""
    return {
        # A small model adds amounts up wrong.
        "spent": sum_up(matches, direction="out"),
        "received": sum_up(matches, direction="in"),
        "transactions": [convert_cents_to_dollars(row) for row in matches[:20]],
    }


def refuse_unknown_filter(*, period: str | None, category: str | None) -> dict | None:
    """Return the error for a period or a category that no transaction can have, or None."""
    # Such a search finds nothing, and a model reads its "$0.00" out as a fact.
    if period and not PERIOD_PATTERN.fullmatch(period):
        return {"error": "unknown_period", "hint": "a month as YYYY-MM, for example 2026-09"}
    if category and not any(category.lower() in known.lower() for known in CATEGORIES):
        return {"error": "unknown_category", "available": list(CATEGORIES)}
    return None


@transactions.tool()
def find_transactions(
    period: str | None = None,
    category: str | None = None,
    merchant: str | None = None,
    amount_min_usd: float | None = None,
    amount_max_usd: float | None = None,
    direction: str | None = None,
) -> dict:
    """Find the calling client's transactions and their totals. Every filter is optional.

    Returns the count and the total of what was spent and received over all
    the matches, and the latest 20 of them.
    period: a month as "YYYY-MM", for example 2026-09; category: Income, Groceries,
    Cafes and restaurants, Shopping, Subscriptions, Transport, Phone, Health,
    Transfers, Cash or Fees; merchant: a shop or a recipient;
    amount_min_usd and amount_max_usd: the bounds of the amount in dollars;
    direction: "in" for money the client received, "out" for money they spent or sent.
    """
    sub = _subject()
    if refusal := refuse_unknown_filter(period=period, category=category):
        return refusal
    matches = store.find_transactions(
        sub,
        period=period,
        category=category,
        merchant=merchant,
        min_cents=None if amount_min_usd is None else to_cents(amount_min_usd),
        max_cents=None if amount_max_usd is None else to_cents(amount_max_usd),
        direction=direction,
    )
    return {"client_id": sub, **build_search_result(matches)}


@transactions.tool()
def get_transaction(txn_id: str) -> dict:
    """One transaction by its txn_id, taken from the results of a search or a list."""
    sub = _subject()
    row = store.transaction(sub, str(txn_id).strip())
    if row is None:
        return {"error": "not_found", "hint": "take the id from find_transactions"}
    return convert_cents_to_dollars(row)


@transactions.tool()
def list_commission_rules(product: str | None = None) -> dict:
    """The bank's fee rules: card fees, cash withdrawals, transfers.

    product: the product's name, for example Everyday debit card; without it,
    all rules.
    """
    _sub = _subject()  # the rules are public, but a call still needs a token
    rows = store.commission_rules(product)
    return {"rules": [convert_cents_to_dollars(row) for row in rows]}
