"""One turn's own state, so that it can't leak into another turn of the session."""
from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from api.repositories.cards import Card
from api.sessions import Session

# Sends one event of a turn to the client's page.
Emit = Callable[[dict], Awaitable[None]]


def make_trace_id() -> str:
    """Return a new id for a turn's rows in audit_log, llm_calls and tool_calls."""
    return f"tr_{uuid.uuid4().hex[:12]}"


@dataclass
class Turn:
    """The work on one message of the client or one press of a card's button."""

    session: Session
    trace_id: str = field(default_factory=make_trace_id)
    # Whether the guardrail found the client's text safe. Until it has, the policy allows no action.
    guard_ok: bool = False
    # The card an agent has made in this turn. Nothing can answer it until send_reply shows and saves it.
    new_card: Card | None = None
    # Held while a card is made: a model's calls run in parallel, and only the first may leave one.
    card_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    # Whether the client still gets the events of the turn.
    is_page_open: bool = True
