"""Карточки подтверждений: состояние оркестратора, не текст промпта.

Готовый каркас контрактов: prepare-инструмент возвращает карточку, обёртка
кладёт её в pending_cards (Postgres) и сессию; «да» следующего хода
обслуживается кодом, а не LLM. TTL держит база: истёкшая карточка
принять «да» не может.

На шаге прав решения о карточке переезжают в политику Dogwood
(Prepare → ConfirmCard → Execute), каркас остаётся, добавляется PEP.
"""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from core import config, db

# I18N: the words of an answer to a card.
YES_WORDS = {
    "да", "ага", "угу", "давай", "давайте", "конечно", "верно", "всё верно", "все верно", "делай", "делайте",
    "подтверждаю", "подтверди", "подтвердите", "продолжай", "продолжайте",
}
# Words that may come with a yes: «я подтверждаю». «Спасибо» is not one of them: «ага, спасибо»
# closes the talk about something else while the card still waits.
YES_FILLER_WORDS = {"я", "это", "пожалуйста"}
# So may the card's own command, but no other: «да, заблокируй» doesn't confirm a new limit.
COMMAND_WORDS_BY_ACTION = {
    "block_card": {"блокируй", "блокируйте", "заблокируй", "заблокируйте", "карту", "её", "ее"},
    "set_transfer_limit": {
        "меняй", "меняйте", "измени", "измените", "поменяй", "поменяйте", "подними", "поднимите",
        "увеличь", "увеличьте", "поставь", "поставьте", "лимит",
    },
    "contacts_update": {
        "меняй", "меняйте", "измени", "измените", "поменяй", "поменяйте", "смени", "смените",
        "обнови", "обновите", "контакты",
    },
}
# Whole words: «другую» has «угу» in it, and «передай» has «да».
NO_PATTERN = re.compile(
    r"\b(?:нет|стоп|откажись|отмен\w*|передума\w*"
    r"|не (?:надо|нужно|хочу|подтверждаю|блокируй\w*|меняй\w*|делай\w*))\b"
)
OPERATOR_PATTERN = re.compile(
    r"\b(?:оператор\w*|человек(?:а|ом)?|(?:тех)?поддержк\w*|менеджер\w*|специалист\w*)\b"
)


@dataclass
class Card:
    pending_id: str
    action: str
    details: dict
    view: dict
    session_id: str
    sub: str

    def public_view(self, ttl_sec: int) -> dict:
        return {**self.view, "action": self.action, "ttl_sec": ttl_sec}


def create(session, action: str, details: dict, view: dict) -> Card:
    """Новая карточка на сессию: прежняя активная сбрасывается в replaced."""
    with db.connect() as conn, conn.cursor() as cur:
        cur.execute(
            "update pending_cards set state = 'replaced'"
            " where session_id = %s and state = 'pending'",
            (session.session_id,),
        )
        pending_id = f"p_{uuid.uuid4().hex[:8]}"
        expires = datetime.now(UTC) + timedelta(seconds=config.CARD_TTL_SEC)
        cur.execute(
            "insert into pending_cards(pending_id, session_id, sub, action, details, card, expires_at)"
            " values (%s, %s, %s, %s, %s, %s, %s)",
            (
                pending_id, session.session_id, session.user.sub, action,
                _json(details), _json(view), expires,
            ),
        )
        conn.commit()
    card = Card(pending_id, action, details, view, session.session_id, session.user.sub)
    session.pending_card = card
    return card


def active(session) -> Card | None:
    """Живая карточка сессии (созданная этим или предыдущим ходом)."""
    if session.pending_card is not None:
        return session.pending_card
    row = db.fetchone(
        "select pending_id, action, details, card, sub from pending_cards"
        " where session_id = %s and state = 'pending' and expires_at > now()"
        " order by created_at desc limit 1",
        (session.session_id,),
    )
    if row is None:
        return None
    card = Card(
        pending_id=row["pending_id"], action=row["action"],
        details=row["details"], view=row["card"],
        session_id=session.session_id, sub=row["sub"],
    )
    session.pending_card = card
    return card


def settle(session, card: Card, state: str) -> None:
    """Закрыть карточку исходом: confirmed / rejected / expired / denied / replaced."""
    db.execute("update pending_cards set state = %s where pending_id = %s", (state, card.pending_id))
    if session.pending_card is card or session.pending_card is None:
        session.pending_card = None


def classify_answer(message: str, *, action: str) -> str:
    """Return what a message says about the live card of an action: yes, no, operator or topic."""
    message = message.lower()
    # A question is never an answer, even with «да» in it: the agents take it and the card waits.
    if "?" in message:
        return "topic"
    # An operator goes first: a request for one cancels the card too.
    if OPERATOR_PATTERN.search(message):
        return "operator"
    # A no goes before a yes: a wrong cancel is cheaper than a wrong execution.
    if NO_PATTERN.search(message):
        return "no"
    # Nothing but a yes: «да, но другую карту» asks for something else.
    words = set(re.findall(r"вс[её] верно|\w+", message))
    command_words = COMMAND_WORDS_BY_ACTION.get(action, set())
    if words & YES_WORDS and words <= YES_WORDS | YES_FILLER_WORDS | command_words:
        return "yes"
    return "topic"


def _json(value) -> str:
    import json

    return json.dumps(value, ensure_ascii=False)
