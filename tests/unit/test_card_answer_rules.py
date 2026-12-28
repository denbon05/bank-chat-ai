"""What a client's message says about a live confirmation card."""
import pytest

from api.turn.card_answer_rules import classify_answer


@pytest.mark.parametrize(("message", "answer"), [
    ("yes", "yes"),
    ("Yes, that’s right!", "yes"),
    ("I confirm", "yes"),
    ("ok, go ahead", "yes"),
    ("yes, correct", "yes"),
    ("yes, block it right now", "yes"),
    ("don't do it", "no"),
    ("Absolutely not!", "no"),
    ("please don't", "no"),
    ("wrong card", "no"),
    ("not now", "no"),
    ("cancel it, please", "no"),
    ("I changed my mind, don’t block it", "no"),
    # Only whole words count: "know" has "no" in it, "booked" has "ok".
    ("let me know when the new card arrives", "not_an_answer"),
    ("I booked a hotel with this card", "not_an_answer"),
    # Such words refuse only as the whole message.
    ("yes, block it, I never bought that", "not_an_answer"),
    ("I sent money to the wrong card yesterday", "not_an_answer"),
    ("the new card has not yet arrived", "not_an_answer"),
    # A no wins over a yes, and a request for an operator over both.
    ("no, the other card is right", "no"),
    ("I do not confirm", "no"),
    ("cancel it and get me an operator", "operator"),
    ("I need a person", "operator"),
    ("I want to talk to customer support", "operator"),
    ("put me through to an agent", "operator"),
    ("I want to talk to someone at the shop first", "not_an_answer"),
    ("my phone doesn't support the app", "not_an_answer"),
    # A yes with anything else is no yes: another request, or thanks for the last answer.
    ("yes, but the other card", "not_an_answer"),
    ("yes, block all of them", "not_an_answer"),
    ("block the right card", "not_an_answer"),
    ("please correct it", "not_an_answer"),
    # It may answer the chat's last reply instead of the card.
    ("ok", "not_an_answer"),
    # A question is never an answer, whatever words it has.
    ("yes, but how much does it cost?", "not_an_answer"),
])
def test_only_a_plain_answer_counts(message: str, answer: str) -> None:
    """A yes is nothing but a yes; what isn't clearly an answer is a message for the agents."""
    assert classify_answer(message, action="block_card") == answer


@pytest.mark.parametrize(("action", "message", "answer"), [
    ("block_card", "yes, block the card", "yes"),
    ("set_transfer_limit", "yes, change the limit", "yes"),
    ("contacts_update", "yes, change it", "yes"),
    ("set_transfer_limit", "yes, block the card", "not_an_answer"),
    # The card may raise the limit, or change the phone.
    ("set_transfer_limit", "ok, yes, lower the limit", "not_an_answer"),
    ("contacts_update", "yes, and change my email", "not_an_answer"),
])
def test_yes_may_name_only_the_cards_own_command(action: str, message: str, answer: str) -> None:
    """The answer "yes, block the card" confirms a block card, not a card of another action."""
    assert classify_answer(message, action=action) == answer
