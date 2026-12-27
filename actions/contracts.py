"""Turns an action's arguments, however they are written, into exact values or an error with hints."""
from __future__ import annotations

import re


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
            f"маска «{raw}» не похожа на последние 4 цифры карты",
            matches="•4417 — только цифры, 4 знака",
            available=[{"mask": c["mask"], "product": c["product"], "status": c["status"]} for c in cards],
        )
    for card in cards:
        if str(card["mask"]) == digits:
            return card
    raise ActionError(
        "unknown_card",
        f"карты с маской «{digits}» нет среди карт клиента",
        available=[{"mask": c["mask"], "product": c["product"], "status": c["status"]} for c in cards],
    )


# I18N: the words of a period.
PERIOD_WORDS = {
    "daily": ("день", "дневной", "днев", "сутки", "сут", "daily", "в день", "за день"),
    "monthly": ("месяц", "месячный", "месячн", "мес", "monthly", "в месяц", "за месяц"),
}


def normalize_period(raw: str) -> str:
    """Return daily or monthly for a period in the client's words, such as «в день» or «месячный»."""
    lowered = (raw or "").strip().lower()
    for period, words in PERIOD_WORDS.items():
        if any(word in lowered for word in words):
            return period
    raise ActionError(
        "unknown_period",
        f"период «{raw}» не распознан",
        available=["daily (дневной)", "monthly (месячный)"],
    )


def normalize_amount(raw: int | str | None) -> int:
    """Return the amount in whole rubles: «200 000» and «200 тыс» are both 200000."""
    if raw is None:
        raise ActionError("bad_amount", "не передана сумма", matches="200000")
    if isinstance(raw, bool):
        raise ActionError("bad_amount", "сумма — число рублей", matches="200000")
    if isinstance(raw, int):
        value = raw
    else:
        text = str(raw).strip().lower().replace(",", ".")
        multiplier = 1
        # I18N: the words for a million and a thousand.
        if "млн" in text:
            multiplier, text = 1_000_000, text.replace("млн", "")
        elif "тыс" in text or "т.р" in text or "т.р." in text:
            multiplier, text = 1_000, text.replace("тыс", "").replace("т.р", "")
        digits = re.sub(r"[^\d.]", "", text)
        try:
            value = int(float(digits) * multiplier)
        except (TypeError, ValueError):
            raise ActionError("bad_amount", f"сумму «{raw}» не удалось разобрать", matches="200000")
    if value <= 0:
        raise ActionError("bad_amount", "сумма должна быть положительной", matches="200000")
    return value


def normalize_phone(raw: str | None) -> str | None:
    if raw is None or raw == "":
        return None
    digits = "".join(ch for ch in raw if ch.isdigit())
    # I18N: a Russian mobile number without the country code. The cloud model sees
    # a placeholder instead of the number, so it can't add the code itself.
    if len(digits) == 10 and digits.startswith("9"):
        digits = "7" + digits
    if len(digits) != 11:
        raise ActionError(
            "bad_phone", "телефон — 11 цифр", matches="+7 900 123-45-67"
        )
    return f"+7 {digits[1:4]} {digits[4:7]}-{digits[7:9]}-{digits[9:]}"


def normalize_email(raw: str | None) -> str | None:
    if raw is None or raw == "":
        return None
    value = raw.strip()
    if "@" not in value or "." not in value.split("@")[-1]:
        raise ActionError("bad_email", "почта без @ или домена", matches="name@example.ru")
    return value
