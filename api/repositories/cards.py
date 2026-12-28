"""Confirmation cards in the pending_cards table: created, found and settled."""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from core import config, db

# For type hints only: a session holds its card, so sessions imports this module.
if TYPE_CHECKING:
    from api.sessions import Session


@dataclass
class Card:
    """A change the client has to confirm: what is executed and what they read."""

    pending_id: str
    action: str
    details: dict
    view: dict
    session_id: str
    sub: str

    def public_view(self, ttl_sec: int) -> dict:
        return {**self.view, "action": self.action, "ttl_sec": ttl_sec}


def create(session: Session, *, action: str, details: dict, view: dict) -> Card:
    """Save a new card for the session; the one that still waits becomes replaced."""
    card = Card(pending_id=f"p_{uuid.uuid4().hex[:8]}", action=action, details=details, view=view,
                session_id=session.session_id, sub=session.user.sub)
    expires_at = datetime.now(UTC) + timedelta(seconds=config.CARD_TTL_SEC)
    with db.connect() as conn, conn.cursor() as cur:
        cur.execute(
            "update pending_cards set state = 'replaced'"
            " where session_id = %s and state = 'pending'",
            (session.session_id,),
        )
        cur.execute(
            "insert into pending_cards(pending_id, session_id, sub, action, details, card, expires_at)"
            " values (%s, %s, %s, %s, %s, %s, %s)",
            (
                card.pending_id, card.session_id, card.sub, action,
                json.dumps(details, ensure_ascii=False), json.dumps(view, ensure_ascii=False), expires_at,
            ),
        )
        conn.commit()
    session.pending_card = card
    return card


def find_active(session: Session) -> Card | None:
    """Return the card that waits for the client's answer, or None."""
    # It may be too old by now: the policy service checks that when the client
    # says "yes".
    if session.pending_card is not None:
        return session.pending_card
    card_row = db.fetchone(
        "select pending_id, action, details, card, sub from pending_cards"
        " where session_id = %s and state = 'pending' and expires_at > now()"
        " order by created_at desc limit 1",
        (session.session_id,),
    )
    if card_row is None:
        return None
    session.pending_card = Card(
        pending_id=card_row["pending_id"], action=card_row["action"],
        details=card_row["details"], view=card_row["card"],
        session_id=session.session_id, sub=card_row["sub"],
    )
    return session.pending_card


def settle(session: Session, card: Card, *, state: str) -> None:
    """Close the card as confirmed, rejected, expired or denied."""
    db.execute("update pending_cards set state = %s where pending_id = %s", (state, card.pending_id))
    if session.pending_card is card:
        session.pending_card = None
