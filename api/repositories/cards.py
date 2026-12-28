"""Confirmation cards in the pending_cards table: saved once shown, found and settled."""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from core import config, db


@dataclass
class Card:
    """A change the client has to confirm: what is executed and what they read."""

    pending_id: str
    action: str
    details: dict
    view: dict
    session_id: str
    sub: str
    expires_at: datetime
    state: str = "pending"

    @property
    def idempotency_key(self) -> str:
        """Return the key the card is executed under, which its audit entries carry too."""
        return f"{self.action}:{self.pending_id}"

    def public_view(self) -> dict:
        """Return the card as the client's page and the agent get it."""
        return {**self.view, "action": self.action, "ttl_sec": config.CARD_TTL_SEC}


def build_new_card(*, session_id: str, sub: str, action: str, details: dict, view: dict) -> Card:
    """Return a new card, not saved yet; its lifetime starts now."""
    return Card(pending_id=f"p_{uuid.uuid4().hex[:8]}", action=action, details=details, view=view,
                session_id=session_id, sub=sub,
                expires_at=datetime.now(UTC) + timedelta(seconds=config.CARD_TTL_SEC))


def save_shown_card(card: Card) -> None:
    """Save the card as the one that waits for an answer; the session's older one becomes replaced."""
    with db.borrow_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "update pending_cards set state = 'replaced'"
            " where session_id = %s and state = 'pending'",
            (card.session_id,),
        )
        cur.execute(
            "insert into pending_cards(pending_id, session_id, sub, action, details, card, expires_at)"
            " values (%s, %s, %s, %s, %s, %s, %s)",
            (
                card.pending_id, card.session_id, card.sub, card.action,
                json.dumps(card.details, ensure_ascii=False), json.dumps(card.view, ensure_ascii=False),
                card.expires_at,
            ),
        )
        conn.commit()


def find_live_card(session_id: str) -> Card | None:
    """Return the session's card that waits for an answer and hasn't expired, or None."""
    card_row = db.fetchone(
        "select pending_id, action, details, card, sub, expires_at from pending_cards"
        " where session_id = %s and state = 'pending' and expires_at > %s",
        # Not the database's now(): this process's clock set expires_at.
        (session_id, datetime.now(UTC)),
    )
    if card_row is None:
        return None
    return Card(
        pending_id=card_row["pending_id"], action=card_row["action"],
        details=card_row["details"], view=card_row["card"],
        session_id=session_id, sub=card_row["sub"], expires_at=card_row["expires_at"],
    )


def settle_card(card: Card, *, state: str) -> None:
    """Close the card as confirmed, rejected, expired or denied."""
    db.execute("update pending_cards set state = %s where pending_id = %s", (state, card.pending_id))
    card.state = state
