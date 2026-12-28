"""The running stack, its demo data and a prepared card for the tests of this folder."""
import asyncio
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import httpx2
import pytest

from api.adapters.pep import Decision, Pep
from api.adapters.tokens import Tokens
from api.repositories import cards
from core import config
from tests.e2e.clients import ANNA, HTTP_CLIENT, open_chat_session

HEALTH_URL_BY_SERVICE = {
    "mock-bank": f"{config.MOCK_BANK_URL}/health",
    "api": f"{config.API_URL}/api/health",
    # The action server has no health URL: its resource metadata serves as one.
    "actions": f"{config.ACTIONS_URL}/actions/.well-known/oauth-protected-resource/actions",
    "pdp": f"{config.PDP_URL}/health",
    "guardrail": f"{config.GUARDRAIL_URL}/health",
}


def describe_health_problem(health_url: str) -> str:
    """Return why the service isn't healthy, or an empty string when it is."""
    try:
        status = HTTP_CLIENT.get(health_url).status_code
    except httpx2.TransportError as error:
        return repr(error)
    return "" if status == httpx2.codes.OK else f"answered {status}"


def reset_mocks() -> None:
    """Restore the bank's demo data."""
    response = HTTP_CLIENT.post(f"{config.MOCK_BANK_URL}/mock/admin/reset")
    assert response.status_code == httpx2.codes.OK


@pytest.fixture(name="running_stack", scope="session", autouse=True)
def check_running_stack() -> Iterator[None]:
    """End the run unless every service is healthy; restore the demo data after the last test."""
    problems = [f"{service}: {problem}" for service, health_url in HEALTH_URL_BY_SERVICE.items()
                if (problem := describe_health_problem(health_url))]
    if problems:
        # One message for the whole run instead of an error in every test.
        pytest.exit(f"start the stack first (make up); {'; '.join(problems)}",
                    returncode=pytest.ExitCode.TESTS_FAILED)
    yield
    reset_mocks()


@pytest.fixture(name="demo_data", autouse=True)
def restore_demo_data() -> None:
    """Start every test from the demo data, whatever the last one changed."""
    reset_mocks()


@pytest.fixture(name="prepared_card")
def prepare_card() -> cards.Card:
    """Open a chat session for Anna and give it a card to block 4417, as an agent does."""
    session_id = open_chat_session(ANNA.login).json()["session_id"]
    # The real session lives in the api's memory; a card needs only these fields of it.
    session: Any = SimpleNamespace(session_id=session_id, user=ANNA, pending_card=None)
    card = cards.create(session, action="block_card",
                        details={"card_id": "crd_anna_debit", "mask": "4417"},
                        view={"card": "card •4417"})

    async def ask_pdp_to_prepare() -> Decision:
        """Record the card in the PDP's session, where the api finds it on the "yes"."""
        claims = await Tokens(ANNA.login).claims("accounts")
        return await Pep(session_id, claims).prepare(card, guard_ok=True)

    assert asyncio.run(ask_pdp_to_prepare()) == Decision(allowed=True)
    return card
