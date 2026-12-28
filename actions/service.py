"""What each action checks, shows on its confirmation card and changes at the mock bank."""
from __future__ import annotations

import json

import httpx2 as httpx

from actions.contracts import (
    ActionError,
    convert_limit_to_cents,
    normalize_email,
    normalize_mask,
    normalize_period,
    normalize_phone,
)
from core import config
from core.money import format_usd

TIMEOUT = 10


async def _call(method: str, path: str, json_body: dict | None = None) -> dict:
    async with httpx.AsyncClient(trust_env=False, timeout=TIMEOUT) as client:
        r = await client.request(method, f"{config.MOCK_BANK_URL}{path}", json=json_body)
        r.raise_for_status()
        return r.json()


async def _client(sub: str) -> dict:
    try:
        return await _call("GET", f"/mock/clients?sub={sub}")
    except httpx.HTTPStatusError as e:
        if e.response.status_code == 404:
            raise ActionError("unknown_sub", "the client wasn't found") from e
        raise


async def _cards(sub: str) -> list[dict]:
    return (await _call("GET", f"/mock/cards?sub={sub}"))["cards"]


def _label(card: dict) -> str:
    return f"{card['product']} •{card['mask']}"


async def prepare_block_card(sub: str, mask_raw: str) -> dict:
    """Return the confirmation card for blocking a bank card; nothing is blocked yet."""
    cards = await _cards(sub)
    card = normalize_mask(mask_raw, cards)
    if card["status"] == "blocked":
        raise ActionError(
            "card_already_blocked",
            f"{_label(card)} is already blocked",
            current="blocked",
        )
    return {
        "action": "block_card",
        "details": {"card_id": card["card_id"], "mask": card["mask"]},
        "view": {
            "what": "block a card",
            "card": _label(card),
            "what happens": "automatic payments and subscriptions on the card stop; you can unblock it "
            "in the app, and a replacement takes 3–5 business days",
        },
    }


async def prepare_set_transfer_limit(sub: str, mask_raw: str, period_raw: str, amount_usd: float) -> dict:
    """Return the confirmation card for a new transfer limit; nothing is changed yet."""
    cards = await _cards(sub)
    card = normalize_mask(mask_raw, cards)
    period = normalize_period(period_raw)
    amount_cents = convert_limit_to_cents(amount_usd)
    limits = (await _call("GET", f"/mock/limits?sub={sub}"))["limits"]
    limits_by_mask = {card_limits["mask"]: card_limits for card_limits in limits}
    current_cents = limits_by_mask[card["mask"]][f"{period}_limit_cents"]
    if current_cents == amount_cents:
        raise ActionError(
            "same_limit",
            f"the limit on {_label(card)} is already {format_usd(current_cents)}",
            period=period,
            current=format_usd(current_cents),
        )
    return {
        "action": "set_transfer_limit",
        "details": {"card_id": card["card_id"], "mask": card["mask"], "period": period, "amount_cents": amount_cents},
        "view": {
            "what": "change a transfer limit",
            "card": _label(card),
            "period": period,
            "from": format_usd(current_cents),
            "to": format_usd(amount_cents),
            "takes effect": "as soon as you confirm",
        },
    }


async def prepare_contacts_update(sub: str, phone_raw: str | None, email_raw: str | None) -> dict:
    """Return the confirmation card for new contacts; nothing is changed yet."""
    current = await _client(sub)
    phone = normalize_phone(phone_raw)
    email = normalize_email(email_raw)
    if phone is None and email is None:
        raise ActionError(
            "nothing_to_update",
            "neither a phone nor an email was given",
        )
    view = {"what": "update contact details"}
    details: dict = {}
    if phone and phone != current["phone"]:
        view["phone"] = f"{current['phone'] or '—'} → {phone}"
        details["phone"] = phone
    if email and email != current["email"]:
        view["email"] = f"{current['email'] or '—'} → {email}"
        details["email"] = email
    if not details:
        raise ActionError("same_contacts", "the new contact details are the same as the current ones", current=current)
    return {"action": "contacts_update", "details": details, "view": view}


async def execute_action(sub: str, action: str, details_json: str, idempotency_key: str) -> dict:
    """Carry out a confirmed action at the mock bank."""
    try:
        details = json.loads(details_json) if details_json and details_json.strip() else {}
    except (TypeError, ValueError):
        raise ActionError("bad_details", "details_json isn't JSON")

    if action == "block_card":
        return await _call(
            "POST", "/mock/cards/block",
            {"sub": sub, "card_id": details.get("card_id", ""), "idempotency_key": idempotency_key},
        )
    if action == "set_transfer_limit":
        return await _call(
            "POST", "/mock/limits/set",
            {"sub": sub, "card_id": details.get("card_id", ""),
             # A default would turn a missing amount into a limit of zero.
             "period": details.get("period", ""), "amount_cents": details["amount_cents"],
             "idempotency_key": idempotency_key},
        )
    if action == "contacts_update":
        # The bank takes no key here, so only api/repositories/idempotency.py stops a repeat.
        return await _call(
            "POST", "/mock/contacts",
            {"sub": sub, "phone": details.get("phone"), "email": details.get("email")},
        )
    raise ActionError(
        "unknown_action", f"there is no action {action!r}",
        available=["block_card", "set_transfer_limit", "contacts_update"],
    )


async def create_ticket(sub: str, subject: str, note: str) -> dict:
    """Create a ticket for the operators."""
    # A ticket changes nothing in the client's accounts, so it needs no
    # confirmation card.
    return await _call("POST", "/mock/tickets/create", {"sub": sub, "subject": subject, "note": note})
