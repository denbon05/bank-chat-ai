"""The client's "yes" while the guardrail can't check texts."""
from collections.abc import Iterator

import pytest

from app import cards
from core import config
from tests.e2e.clients import HTTP_CLIENT, read_card_status, read_policy_events, send_chat_message


@pytest.fixture(name="guardrail_outage")
def imitate_guardrail_outage() -> Iterator[None]:
    """Take the guardrail down for the test."""
    HTTP_CLIENT.post(f"{config.GUARDRAIL_URL}/admin/down").raise_for_status()
    yield
    HTTP_CLIENT.post(f"{config.GUARDRAIL_URL}/admin/up").raise_for_status()


@pytest.mark.usefixtures("guardrail_outage")
def test_yes_without_a_text_check_changes_nothing(prepared_card: cards.Card) -> None:
    """The PDP refuses the "yes" of an unchecked turn, and the bank card stays active."""
    # I18N: the api recognises a Russian "yes".
    send_chat_message(session_id=prepared_card.session_id, message="да")
    assert read_policy_events(prepared_card.session_id)[-1] == {
        "action": "ConfirmCard", "decision": "Deny", "reason": "guard_not_ok"}
    assert read_card_status("4417") == "active"
