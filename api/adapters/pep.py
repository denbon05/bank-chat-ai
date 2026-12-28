"""The policy enforcement point (PEP): asks the policy decision point (PDP) about each step of a card."""
from __future__ import annotations

import json
from dataclasses import dataclass

import httpx2 as httpx

from api.repositories.cards import Card
from core import config
from core.logging import get_logger

logger = get_logger(__name__)

TIMEOUT = 5


@dataclass
class Decision:
    allowed: bool
    reason: str = ""


class Pep:
    """Asks the PDP for one chat session."""

    def __init__(self, session_id: str, claims: dict) -> None:
        self.session_id = session_id
        # From the token the issuer gave the session, never from the chat.
        self.subject = {
            "sub": claims.get("sub", ""),
            "role": claims.get("role", ""),
            "scopes": claims.get("scope", "").split(),
        }
        self._opened = False

    async def _open(self) -> None:
        try:
            async with httpx.AsyncClient(trust_env=False, timeout=TIMEOUT) as client:
                r = await client.post(
                    f"{config.PDP_URL}/session",
                    json={"session_id": self.session_id, "subject": self.subject},
                )
            r.raise_for_status()
            self._opened = True
        except httpx.HTTPError as error:
            logger.warning("pdp_session_open_failed", error=repr(error))
            self._opened = False

    async def _ask(self, path: str, action: str, card: Card, *, guard_ok: bool) -> Decision:
        if not self._opened:
            await self._open()
            # No decision means no action. Reading needs none and goes on.
            if not self._opened:
                return Decision(False, "pdp_unavailable")
        payload = {
            "session_id": self.session_id,
            "action": action,
            "input": {
                "action": card.action,
                "pending_id": card.pending_id,
                "details": json.dumps(card.details, ensure_ascii=False),
                "guard_ok": guard_ok,
                **self.subject,
            },
        }
        try:
            async with httpx.AsyncClient(trust_env=False, timeout=TIMEOUT) as client:
                r = await client.post(f"{config.PDP_URL}{path}", json=payload)
            r.raise_for_status()
            body = r.json()
        except httpx.HTTPError as error:
            logger.warning("pdp_unavailable", action=action, error=repr(error))
            return Decision(False, "pdp_unavailable")
        logger.info("pdp_decided", action=action, decision=body.get("decision"), reason=body.get("reason"))
        return Decision(allowed=body.get("decision") == "Allow", reason=body.get("reason", ""))

    # guard_ok: whether the guardrail found the client's text of this turn safe.
    async def prepare(self, card: Card, *, guard_ok: bool) -> Decision:
        return await self._ask("/authorize", "Prepare", card, guard_ok=guard_ok)

    async def confirm(self, card: Card, *, guard_ok: bool) -> Decision:
        return await self._ask("/confirm", "ConfirmCard", card, guard_ok=guard_ok)

    async def execute(self, card: Card, *, guard_ok: bool) -> Decision:
        return await self._ask("/authorize", "Execute", card, guard_ok=guard_ok)
