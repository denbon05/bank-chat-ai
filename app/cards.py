"""Confirmation cards and the client's answers to them."""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from core import config, db
from core.text import normalize_for_matching

YES_WORDS = {
    "yes", "yeah", "yep", "yup", "sure", "ok", "okay", "confirm", "confirmed", "correct", "right",
    "exactly", "absolutely", "definitely", "proceed", "of course", "go ahead", "do it",
}
# Words that may come with a yes: "yes, I confirm it, please". "Thanks" is not one of them:
# "ok, thanks" closes the talk about something else while the card still waits.
YES_FILLER_WORDS = {"i", "it", "this", "that's", "and", "now", "please"}
# So may the card's own command, but no other: "yes, block it" doesn't confirm a new limit.
COMMAND_WORDS_BY_ACTION = {
    "block_card": {"block", "my", "the", "card"},
    "set_transfer_limit": {"change", "raise", "increase", "lower", "reduce", "set", "my", "the", "limit"},
    "contacts_update": {
        "change", "update", "them", "my", "the", "contact", "contacts", "details", "phone", "number", "email",
    },
}
# Whole words: "know" has "no" in it.
NO_PATTERN = re.compile(
    r"\b(?:no|nope|nah|stop|cancel\w*|never ?mind|changed my mind"
    r"|(?:don't|do not) (?:want|need|confirm|do|block|change|raise|increase|lower|reduce|set|update))\b"
)
OPERATOR_PATTERN = re.compile(
    r"\b(?:operator|human|agent|(?:real|live) person|representative|manager|specialist|support)s?\b"
)

CANCELED_REPLY = "OK, canceled. Nothing has changed."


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
    """Save a new card for the session; the one that still waits becomes replaced."""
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
    """Return the card that waits for the client's answer, or None."""
    # It may be too old by now: the policy service checks that when the client
    # says "yes".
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
    """Close the card as confirmed, rejected, expired or denied."""
    db.execute("update pending_cards set state = %s where pending_id = %s", (state, card.pending_id))
    if session.pending_card is card or session.pending_card is None:
        session.pending_card = None


def classify_answer(message: str, *, action: str) -> str:
    """Return what a message says about the live card of an action: yes, no, operator or topic."""
    message = normalize_for_matching(message)
    # A question is never an answer, even with "yes" in it: the agents take it and the card waits.
    if "?" in message:
        return "topic"
    # An operator goes first: a request for one cancels the card too.
    if OPERATOR_PATTERN.search(message):
        return "operator"
    # A no goes before a yes: a wrong cancel is cheaper than a wrong execution.
    if NO_PATTERN.search(message):
        return "no"
    # Nothing but a yes: "yes, but the other card" asks for something else.
    words = set(re.findall(r"of course|go ahead|do it|[\w']+", message))
    command_words = COMMAND_WORDS_BY_ACTION.get(action, set())
    if words & YES_WORDS and words <= YES_WORDS | YES_FILLER_WORDS | command_words:
        return "yes"
    return "topic"


def _json(value) -> str:
    import json

    return json.dumps(value, ensure_ascii=False)
