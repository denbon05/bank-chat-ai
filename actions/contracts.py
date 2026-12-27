"""Turns an action's arguments, however they are written, into exact values or an error with hints."""
from __future__ import annotations

import re

from core.money import to_cents


class ActionError(Exception):
    """A refused action: a code, a message and hints for the model."""

    # `available` and `matches` help the model correct its call. When the state is
    # the reason (card_already_blocked, same_limit), there is nothing to correct.
    def __init__(self, code: str, message: str = "", **hints) -> None:
        self.code = code
        self.message = message or code
        self.hints = hints
        super().__init__(self.message)

    def to_tool_result(self) -> dict:
        result = {"error": self.code, "detail": self.message}
        result.update(self.hints)
        return result


def normalize_mask(raw: str, cards: list[dict]) -> dict:
    """Return the client's card with this mask, however the mask is written."""
    # Both errors list the client's cards, so that the model asks the client to
    # choose and doesn't invent a mask.
    digits = re.sub(r"\D", "", str(raw or ""))
    if len(digits) != 4:
        raise ActionError(
            "unknown_card",
            f"mask {raw!r} isn't the last 4 digits of a card",
            matches="4 digits, such as 4417",
            available=[{"mask": c["mask"], "product": c["product"], "status": c["status"]} for c in cards],
        )
    for card in cards:
        if str(card["mask"]) == digits:
            return card
    raise ActionError(
        "unknown_card",
        f"the client has no card with the mask {digits}",
        available=[{"mask": c["mask"], "product": c["product"], "status": c["status"]} for c in cards],
    )


# Whole words: "monthly from Monday" has "day" in it.
PERIOD_PATTERNS = {"daily": re.compile(r"\b(?:daily|day)\b"), "monthly": re.compile(r"\bmonth(?:ly)?\b")}


def normalize_period(raw: str) -> str:
    """Return daily or monthly for a period in the client's words, such as "per day" or "a month"."""
    # A model may write "monthly_limit", and an underscore is a letter for \b.
    words = (raw or "").lower().replace("_", " ")
    for period, pattern in PERIOD_PATTERNS.items():
        if pattern.search(words):
            return period
    raise ActionError(
        "unknown_period",
        f"period {raw!r} is neither daily nor monthly",
        available=list(PERIOD_PATTERNS),
    )


def convert_limit_to_cents(amount_usd: float) -> int:
    """Return a limit given in dollars as whole cents; it must be positive."""
    amount_cents = to_cents(amount_usd)
    if amount_cents <= 0:
        raise ActionError("bad_amount", "the amount must be positive")
    return amount_cents


def normalize_phone(raw: str | None) -> str | None:
    """Return a Polish number as +48 400 111 222 and a foreign one as a plus and its digits."""
    if raw is None or raw == "":
        return None
    # In "+44 (0)20 7946 0958" the zero is dialled only inside the country.
    digits = re.sub(r"\D", "", raw.replace("(0)", ""))
    has_country_code = "+" in raw or digits.startswith("00")
    digits = digits.removeprefix("00")
    # The cloud model sees a placeholder instead of the number, so it can't add the code itself.
    if len(digits) == 9 and not has_country_code:
        digits = "48" + digits
    if len(digits) == 11 and digits.startswith("48"):
        return f"+48 {digits[2:5]} {digits[5:8]} {digits[8:]}"
    # E.164: a number with its country code has at most 15 digits.
    if has_country_code and not digits.startswith("48") and 8 <= len(digits) <= 15:
        return f"+{digits}"
    # No example number: a cloud model would get a placeholder for it and could pass it on.
    raise ActionError("bad_phone", "a Polish number has 9 digits, a foreign one needs its country code")


def normalize_email(raw: str | None) -> str | None:
    if raw is None or raw == "":
        return None
    value = raw.strip()
    if "@" not in value or "." not in value.split("@")[-1]:
        raise ActionError("bad_email", "the email has no @ or no domain")
    return value
