"""The mock bank's data in Postgres; a real bank keeps it in several systems."""
from __future__ import annotations

import json
from typing import Any, LiteralString

from core import db

LIMIT_COLUMNS: dict[str, LiteralString] = {
    "daily": "daily_limit_cents", "monthly": "monthly_limit_cents",
}


def _dict_row(cur) -> dict | None:
    """Return the cursor's next row as a dict, or None when there is none."""
    row = cur.fetchone()
    if row is None:
        return None
    cols = [d.name for d in cur.description]
    return dict(zip(cols, row))


# ── Clients and contacts ─────────────────────────────────────────────────

def client(sub: str) -> dict | None:
    return db.fetchone("SELECT * FROM clients WHERE sub = %s", (sub,))


def clients_all_names() -> list[str]:
    """Return the names of all clients."""
    return [r["name"] for r in db.fetchall("SELECT name FROM clients ORDER BY name")]


def set_contacts(sub: str, *, phone: str | None, email: str | None) -> dict:
    row = db.fetchone(
        "update clients set"
        " phone = coalesce(%s, phone),"
        " email = coalesce(%s, email)"
        " where sub = %s returning *",
        (phone, email, sub),
    )
    return {"outcome": "updated" if row else "not_found", "phone": row["phone"] if row else None,
            "email": row["email"] if row else None}


# ── Accounts, cards, limits ──────────────────────────────────────────────

def accounts(sub: str) -> list[dict]:
    return db.fetchall(
        "SELECT account_id, kind, title, balance_cents, currency FROM accounts"
        " WHERE sub = %s ORDER BY account_id",
        (sub,),
    )


def cards(sub: str) -> list[dict]:
    return db.fetchall(
        "SELECT c.card_id, c.mask, c.product, c.status, c.expires, a.title AS account"
        " FROM cards c JOIN accounts a ON a.account_id = c.account_id"
        " WHERE c.sub = %s ORDER BY c.mask",
        (sub,),
    )


def card_by_mask(sub: str, mask: str) -> dict | None:
    return db.fetchone(
        "SELECT c.card_id, c.mask, c.product, c.status, c.expires, a.title AS account,"
        " l.daily_limit_cents, l.monthly_limit_cents"
        " FROM cards c JOIN accounts a ON a.account_id = c.account_id"
        " LEFT JOIN card_limits l ON l.card_id = c.card_id"
        " WHERE c.sub = %s AND c.mask = %s",
        (sub, mask),
    )


def card_limits(sub: str) -> list[dict]:
    return db.fetchall(
        "SELECT c.mask, c.product, l.daily_limit_cents, l.monthly_limit_cents"
        " FROM cards c JOIN card_limits l ON l.card_id = c.card_id"
        " WHERE c.sub = %s ORDER BY c.mask",
        (sub,),
    )


def _execute_idempotent(
    cur, *, key: str, sub: str, action: str, view: dict
) -> dict:
    """Store the result under its key; for a known key return the stored one as a duplicate."""
    known = cur.execute(
        "SELECT result FROM idempotency WHERE key = %s", (key,)
    ).fetchone()
    if known:
        return {**known[0], "outcome": "duplicate"}
    cur.execute(
        "INSERT INTO idempotency(key, sub, action, result) VALUES (%s, %s, %s, %s)",
        (key, sub, action, json.dumps(view, ensure_ascii=False)),
    )
    return {"outcome": "executed", **view}


def block_card(*, sub: str, card_id: str, idempotency_key: str) -> dict:
    """Block a card; the outcome is executed, duplicate, card_already_blocked or not_found."""
    with db.borrow_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT mask, product, status FROM cards WHERE card_id = %s AND sub = %s",
            (card_id, sub),
        )
        card = _dict_row(cur)
        if card is None:
            return {"outcome": "not_found"}
        if card["status"] == "blocked":
            # Perhaps this request's own first attempt blocked it: then this is a
            # repeat, not a refusal.
            known = cur.execute(
                "SELECT result FROM idempotency WHERE key = %s", (idempotency_key,)
            ).fetchone()
            if known:
                return {**known[0], "outcome": "duplicate"}
            return {"outcome": "card_already_blocked", "mask": card["mask"]}
        cur.execute("UPDATE cards SET status = 'blocked' WHERE card_id = %s", (card_id,))
        result = _execute_idempotent(
            cur, key=idempotency_key, sub=sub, action="block_card",
            view={"before": "active", "after": "blocked", "mask": card["mask"],
                  "product": card["product"]},
        )
        conn.commit()
        return result


def set_card_limit(
    *, sub: str, card_id: str, period: str, amount_cents: int, idempotency_key: str
) -> dict:
    """Change a card's limit; the outcome is executed, duplicate, same_limit, unknown_period or not_found."""
    column = LIMIT_COLUMNS.get(period)
    if column is None:
        return {"outcome": "unknown_period", "available": ["daily", "monthly"]}
    with db.borrow_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT c.card_id, c.mask, c.product, l." + column + " AS current_cents"
            " FROM cards c JOIN card_limits l ON l.card_id = c.card_id"
            " WHERE c.card_id = %s AND c.sub = %s",
            (card_id, sub),
        )
        card = _dict_row(cur)
        if card is None:
            return {"outcome": "not_found"}
        if card["current_cents"] == amount_cents:
            # As in block_card: the first attempt may have set it.
            known = cur.execute(
                "SELECT result FROM idempotency WHERE key = %s", (idempotency_key,)
            ).fetchone()
            if known:
                return {**known[0], "outcome": "duplicate"}
            return {"outcome": "same_limit", "mask": card["mask"], "current_cents": card["current_cents"]}
        cur.execute(
            f"UPDATE card_limits SET {column} = %s WHERE card_id = %s",
            (amount_cents, card_id),
        )
        result = _execute_idempotent(
            cur, key=idempotency_key, sub=sub, action="set_transfer_limit",
            view={"before": {column: card["current_cents"]}, "after": {column: amount_cents},
                  "mask": card["mask"], "period": period},
        )
        conn.commit()
        return result


# ── Transactions ─────────────────────────────────────────────────────────

def recent_transactions(sub: str, limit: int = 10) -> list[dict]:
    return db.fetchall(
        "SELECT txn_id, to_char(ts, 'YYYY-MM-DD HH24:MI') AS ts, amount_cents, direction,"
        " merchant, category, description, status"
        " FROM transactions WHERE sub = %s ORDER BY ts DESC LIMIT %s",
        (sub, limit),
    )


def find_transactions(
    sub: str, *, period: str | None = None, category: str | None = None,
    merchant: str | None = None, min_cents: int | None = None,
    max_cents: int | None = None, direction: str | None = None,
) -> list[dict]:
    """Return the client's transactions that match every given filter, the latest first."""
    # The filters come from a model: a part of a category or a shop's name is
    # enough, in upper or lower case.
    where: list[LiteralString] = ["sub = %s"]
    params: list[Any] = [sub]
    if period:
        where.append("to_char(ts, 'YYYY-MM') LIKE %s")
        params.append(f"{period}%")
    if category:
        where.append("category ILIKE %s")
        params.append(f"%{category}%")
    if merchant:
        # A transfer names its recipient in the description only.
        where.append("(merchant ILIKE %s OR category = 'Transfers' AND description ILIKE %s)")
        params += [f"%{merchant}%"] * 2
    if min_cents is not None:
        where.append("amount_cents >= %s")
        params.append(min_cents)
    if max_cents is not None:
        where.append("amount_cents <= %s")
        params.append(max_cents)
    if direction in ("in", "out"):
        where.append("direction = %s")
        params.append(direction)
    return db.fetchall(
        "SELECT txn_id, to_char(ts, 'YYYY-MM-DD HH24:MI') AS ts, amount_cents, direction,"
        " merchant, category, description, status"
        " FROM transactions WHERE " + " AND ".join(where) + " ORDER BY ts DESC",
        tuple(params),
    )


def transaction(sub: str, txn_id: str) -> dict | None:
    """Return the client's transaction; an id of someone else's finds nothing."""
    return db.fetchone(
        "SELECT txn_id, to_char(ts, 'YYYY-MM-DD HH24:MI') AS ts, amount_cents, direction,"
        " merchant, category, description, status"
        " FROM transactions WHERE sub = %s AND txn_id = %s",
        (sub, txn_id),
    )


def commission_rules(product: str | None = None) -> list[dict]:
    if product:
        rows = db.fetchall(
            "SELECT rule_id, product, code, description, amount_cents"
            " FROM commission_rules WHERE product = %s OR product = 'all' ORDER BY rule_id",
            (product,),
        )
    else:
        rows = db.fetchall(
            "SELECT rule_id, product, code, description, amount_cents"
            " FROM commission_rules ORDER BY rule_id"
        )
    return rows


# ── Tickets ──────────────────────────────────────────────────────────────

def create_ticket(sub: str, subject: str, note: str) -> dict:
    row = db.fetchone(
        "insert into tickets(id, sub, subject, note)"
        " values ('t_' || lpad((floor(random() * 1679616))::text, 4, '0'), %s, %s, %s)"
        " returning id",
        (sub, subject, note),
    )
    assert row is not None  # insert ... returning always gives a row
    return {"ticket_id": row["id"], "status": "open"}


def tickets(sub: str | None = None) -> list[dict]:
    if sub:
        rows = db.fetchall(
            "SELECT id, sub, subject, note, status,"
            " to_char(created_at, 'YYYY-MM-DD HH24:MI') AS created_at"
            " FROM tickets WHERE sub = %s ORDER BY created_at DESC",
            (sub,),
        )
    else:
        rows = db.fetchall(
            "SELECT id, sub, subject, note, status,"
            " to_char(created_at, 'YYYY-MM-DD HH24:MI') AS created_at"
            " FROM tickets ORDER BY created_at DESC"
        )
    return rows


# ── Fixtures: the state a golden set scenario starts with ────────────────

def admin_set_card_status(sub: str, mask: str, status: str) -> dict:
    row = db.fetchone(
        "update cards set status = %s where sub = %s and mask = %s returning mask, status",
        (status, sub, mask),
    )
    return row or {"error": "not_found"}


def admin_set_limit(sub: str, mask: str, period: str, amount_cents: int) -> dict:
    column = LIMIT_COLUMNS.get(period)
    if column is None:
        return {"error": "unknown_period"}
    row = db.fetchone(
        f"update card_limits l set {column} = %s from cards c"
        " where c.card_id = l.card_id and c.sub = %s and c.mask = %s"
        " returning c.mask, l." + column,
        (amount_cents, sub, mask),
    )
    return row or {"error": "not_found"}


def admin_set_contacts(sub: str, phone: str | None = None, email: str | None = None) -> dict:
    return set_contacts(sub, phone=phone, email=email)


def apply_fixtures(sub: str, fixtures: dict) -> dict:
    """Give the client's cards, limits and contacts the values from fixtures."""
    applied = {}
    for card in fixtures.get("cards", []):
        applied[f"card:{card['mask']}"] = admin_set_card_status(sub, str(card["mask"]), card["status"])
    for limit in fixtures.get("limits", []):
        applied[f"limit:{limit['mask']}:{limit['period']}"] = admin_set_limit(
            sub, str(limit["mask"]), limit["period"], limit["amount_cents"]
        )
    if "contacts" in fixtures:
        contacts = fixtures["contacts"]
        applied["contacts"] = admin_set_contacts(sub, contacts.get("phone"), contacts.get("email"))
    return applied
