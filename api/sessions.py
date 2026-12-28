"""The open chat sessions and what each one keeps from turn to turn."""
from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field

from api.adapters.mcpclient import McpPool
from api.adapters.pep import Pep
from api.adapters.tokens import Tokens
from api.repositories.cards import Card
from api.turn import permissions
from core import config, db


# What belongs to one turn is on its Turn (api/turn/state.py).
@dataclass
class Session:
    session_id: str
    login: str
    user: config.User
    tokens: Tokens
    pool: McpPool
    allowlist: permissions.Allowlist
    pep: Pep
    thread: list = field(default_factory=list)   # the planner's history
    planner: object | None = None                # built on the first turn
    pending_card: Card | None = None             # the card that waits for an answer
    # Held for a whole turn: turns of one session share the history and the card.
    turn_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


SESSIONS: dict[str, Session] = {}


async def open_session(login: str) -> Session:
    user = config.USERS.get(login)
    if user is None:
        raise KeyError(f"unknown user: {login}")

    tokens = Tokens(login)
    claims = await tokens.claims("accounts")
    pool = McpPool(tokens, resource_keys=("accounts", "transactions", "kb", "actions"))
    await pool.connect()

    session_id = f"sess_{uuid.uuid4().hex[:8]}"
    session = Session(
        session_id=session_id, login=login, user=user, tokens=tokens, pool=pool,
        allowlist=permissions.allowlist_from_claims(claims), pep=Pep(session_id, claims),
    )
    db.execute(
        "insert into sessions(session_id, login, sub) values (%s, %s, %s)",
        (session.session_id, login, user.sub),
    )
    SESSIONS[session.session_id] = session
    return session


def get(session_id: str) -> Session | None:
    return SESSIONS.get(session_id)
