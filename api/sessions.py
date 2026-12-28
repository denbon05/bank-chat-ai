"""The open chat sessions and what each one keeps from turn to turn."""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from api.adapters.mcpclient import McpPool
from api.adapters.pep import Pep
from api.adapters.tokens import Tokens
from api.turn import permissions
from core import config, db


@dataclass
class Session:
    login: str
    user: config.User
    tokens: Tokens
    pool: McpPool
    allowlist: permissions.Allowlist
    claims: dict = field(default_factory=dict)   # of the session's token
    thread: list = field(default_factory=list)   # the planner's history
    trace_id: str = ""                           # the current turn's id in audit_log, llm_calls and tool_calls
    planner: object | None = None                # built on the first turn
    pending_card: object | None = None           # the card that waits for an answer
    pep: Pep | None = None                       # made when first needed
    guard_state: dict = field(default_factory=lambda: {"ok": True})  # the guardrail's verdict on the turn
    session_id: str = field(default_factory=lambda: f"sess_{uuid.uuid4().hex[:8]}")


SESSIONS: dict[str, Session] = {}


async def open_session(login: str) -> Session:
    user = config.USERS.get(login)
    if user is None:
        raise KeyError(f"unknown user: {login}")

    tokens = Tokens(login)
    claims = await tokens.claims("accounts")
    pool = McpPool(tokens, resource_keys=("accounts", "transactions", "kb", "actions"))
    await pool.connect()

    session = Session(
        login=login, user=user, tokens=tokens, pool=pool,
        claims=claims, allowlist=permissions.allowlist_from_claims(claims),
    )
    db.execute(
        "insert into sessions(session_id, login, sub) values (%s, %s, %s)",
        (session.session_id, login, user.sub),
    )
    SESSIONS[session.session_id] = session
    return session


def pep_of(session: Session) -> Pep:
    """Return the session's policy enforcement point (PEP), made on the first call."""
    if session.pep is None:
        session.pep = Pep(session.session_id, session.claims, session.guard_state)
    return session.pep


def get(session_id: str) -> Session | None:
    return SESSIONS.get(session_id)
