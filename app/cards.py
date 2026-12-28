"""Confirmation cards and the client's answers to them."""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from core import config, db
from core.text import normalize_for_matching

# Phrases count as one word.
WORD_PATTERN = re.compile(r"that's (?:right|correct|it)|right now|of course|go ahead|do it|[\w']+")
YES_WORDS = {
    "yes", "yeah", "yep", "yup", "sure", "confirm", "confirmed", "exactly", "absolutely", "definitely", "proceed",
    "that's right", "that's correct", "of course", "go ahead", "do it",
}
# Words that may come with a yes: "ok, I confirm it, please". "Ok" alone is no yes: it may answer
# the chat's last reply while the card still waits.
YES_FILLER_WORDS = {"i", "i'm", "it", "this", "that's it", "and", "now", "right now", "ok", "okay", "please"}
# So may the card's own command, but no word for a direction or a field: "ok, lower the limit" may
# answer a card that raises it.
COMMAND_WORDS_BY_ACTION = {
    "block_card": {"block", "my", "the", "card"},
    "set_transfer_limit": {"change", "set", "update", "my", "the", "limit"},
    "contacts_update": {"change", "update", "them", "my", "the", "contact", "contacts", "details"},
}
# These agree only as the whole message: "correct the limit" and "block the right card" ask for
# another card.
WHOLE_YES_ANSWERS = {"correct", "right", "yes correct", "yes right"}
# These refuse wherever they stand. Whole words: "know" has "no" in it.
NO_PATTERN = re.compile(
    r"\b(?:no|nope|nah|stop|cancel\w*|never ?mind|changed my mind"
    r"|(?:don't|do not) (?:want|need|confirm|proceed|do|block|change|raise|increase|lower|reduce|set|update))\b"
)
# These refuse when the message has nothing else: "absolutely not", "wrong card", but not
# "I never made that payment, block it".
NO_WORDS = {"not", "don't", "never", "refuse", "wrong"}
NO_FILLER_WORDS = {
    "absolutely", "definitely", "certainly", "of course", "please", "i", "i'd", "rather", "do", "now", "yet",
    "that's", "the", "this", "that", "card", "one",
}
# "My phone doesn't support the app" and "the person who stole it" ask for nobody.
OPERATOR_PATTERN = re.compile(
    r"\b(?:operator|human|representative|manager|specialist|customer support|support (?:agent|team)"
    r"|(?:real|live) (?:person|agent|support)"
    r"|(?:(?:talk|speak|chat) (?:to|with)|need|want|call|contact|(?:get|give) me"
    r"|(?:connect|transfer|put) me (?:through )?(?:to|with))"
    r" (?:(?:an? |the |your )?(?:agent|support)|(?:an? )?person))s?\b"
)

CANCELED_REPLY = "OK, canceled. Nothing has changed."
NO_CARD_REPLY = "I can't find that confirmation, or it has expired. Please ask me again."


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
    words = WORD_PATTERN.findall(message)
    word_set = set(words)
    if word_set & NO_WORDS and word_set <= NO_WORDS | NO_FILLER_WORDS:
        return "no"
    if " ".join(words) in WHOLE_YES_ANSWERS:
        return "yes"
    # Nothing but a yes: "yes, but the other card" asks for something else.
    command_words = COMMAND_WORDS_BY_ACTION.get(action, set())
    if word_set & YES_WORDS and word_set <= YES_WORDS | YES_FILLER_WORDS | command_words:
        return "yes"
    return "topic"


def _json(value) -> str:
    import json

    return json.dumps(value, ensure_ascii=False)
