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

    def __init__(
        self, session_id: str, claims: dict, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self.session_id = session_id
        self.transport = transport
        # From the token the issuer gave the session, never from the chat.
        self.subject = {
            "sub": claims.get("sub", ""),
            "role": claims.get("role", ""),
            "scopes": claims.get("scope", "").split(),
        }

    async def _ask(self, path: str, action: str, card: Card, *, guard_ok: bool) -> Decision:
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
            async with httpx.AsyncClient(
                base_url=config.PDP_URL, transport=self.transport, trust_env=False, timeout=TIMEOUT
            ) as client:
                response = await client.post(path, json=payload)
                # The PDP doesn't know the session yet, or has forgotten it in a restart.
                if response.status_code == httpx.codes.NOT_FOUND:
                    session_response = await client.post(
                        "/session", json={"session_id": self.session_id, "subject": self.subject})
                    session_response.raise_for_status()
                    logger.info("pdp_session_opened")
                    response = await client.post(path, json=payload)
            response.raise_for_status()
            body = response.json()
        except httpx.HTTPError as error:
            # No decision means no action. Reading needs none and goes on.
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
