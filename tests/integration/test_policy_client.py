"""The api's policy client with a real PDP in this process and its journal in a real database."""
import asyncio

import httpx2
import pytest

from api.adapters.policy_client import Decision, PolicyClient
from api.repositories import cards
from pdp import service
from tests.integration.stubs import ALLOWED, ANNA


def test_restarted_pdp_gets_the_session_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """The card of before the restart is lost, and the session's next one is allowed at every step."""
    claims = {"sub": ANNA.sub, "role": ANNA.role, "scope": " ".join(ANNA.scopes)}
    policy_client = PolicyClient("sess_restart", claims, transport=httpx2.ASGITransport(app=service.build_app()))
    card = cards.build_new_card(session_id=policy_client.session_id, sub=ANNA.sub, action="block_card",
                                details={"mask": "4417"}, view={})

    async def ask_around_a_restart() -> list[Decision]:
        monkeypatch.setattr(service, "SERVICE", service.PolicyService())
        before_restart = await policy_client.prepare(card, guard_ok=True)
        monkeypatch.setattr(service, "SERVICE", service.PolicyService())
        return [before_restart, await policy_client.confirm(card, guard_ok=True),
                await policy_client.prepare(card, guard_ok=True), await policy_client.confirm(card, guard_ok=True)]

    assert asyncio.run(ask_around_a_restart()) == [
        ALLOWED, Decision(allowed=False, reason="card_not_prepared"), ALLOWED, ALLOWED]
