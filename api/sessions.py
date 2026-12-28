"""The open chat sessions and what each one keeps from turn to turn."""
from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field

from api.adapters.access_tokens import AccessTokens
from api.adapters.mcp_pool import McpPool
from api.adapters.policy_client import PolicyClient
from api.turn import permissions
from core import config, db


# What belongs to one turn is on its Turn (api/turn/state.py).
@dataclass
class Session:
    session_id: str
    login: str
    user: config.User
    access_tokens: AccessTokens
    mcp_pool: McpPool
    allowlist: permissions.Allowlist
    policy_client: PolicyClient
    thread: list = field(default_factory=list)   # the planner's history
    planner: object | None = None                # built on the first turn
    # Held for a whole turn: turns of one session share the history and the open card.
    turn_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


SESSIONS: dict[str, Session] = {}


async def open_session(login: str) -> Session:
    user = config.USERS.get(login)
    if user is None:
        raise KeyError(f"unknown user: {login}")

    access_tokens = AccessTokens(login)
    claims = await access_tokens.claims("accounts")
    mcp_pool = McpPool(access_tokens, resource_keys=("accounts", "transactions", "kb", "actions"))
    await mcp_pool.connect()

    session_id = f"sess_{uuid.uuid4().hex[:8]}"
    session = Session(
        session_id=session_id, login=login, user=user,
        access_tokens=access_tokens, mcp_pool=mcp_pool,
        allowlist=permissions.allowlist_from_claims(claims), policy_client=PolicyClient(session_id, claims),
    )
    db.execute(
        "insert into sessions(session_id, login, sub) values (%s, %s, %s)",
        (session.session_id, login, user.sub),
    )
    SESSIONS[session.session_id] = session
    return session


def get(session_id: str) -> Session | None:
    return SESSIONS.get(session_id)
