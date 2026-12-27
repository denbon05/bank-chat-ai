"""What a client's message says about a live confirmation card."""
import pytest

from app.cards import classify_answer


# I18N: Russian answers, like the words the code knows.
@pytest.mark.parametrize(("message", "answer"), [
    ("да", "yes"),
    ("Да, всё верно!", "yes"),
    ("я подтверждаю", "yes"),
    ("не надо", "no"),
    ("отмени, пожалуйста", "no"),
    ("передумала, не блокируй", "no"),
    # Only whole words count: «передай» has «да» in it, «другую» has «угу».
    ("передай оператору", "operator"),
    ("когда придёт новая карта", "topic"),
    ("покажи переводы этому человеку", "topic"),
    # A no wins over a yes, and a request for an operator over both.
    ("нет, другую карту", "no"),
    ("не подтверждаю", "no"),
    ("отмените и позовите оператора", "operator"),
    # A yes with anything else is no yes: another request, or thanks for the last answer.
    ("да, но другую карту", "topic"),
    ("да, блокируй все", "topic"),
    ("ага, спасибо", "topic"),
    # A question is never an answer, whatever words it has.
    ("да, а сколько это стоит?", "topic"),
])
def test_only_a_plain_answer_counts(message: str, answer: str) -> None:
    """A yes is nothing but a yes; what isn't clearly an answer is a topic for the agents."""
    assert classify_answer(message, action="block_card") == answer


@pytest.mark.parametrize(("action", "message", "answer"), [
    ("block_card", "да, заблокируй карту", "yes"),
    ("set_transfer_limit", "да, подними лимит", "yes"),
    ("contacts_update", "да, смени", "yes"),
    ("set_transfer_limit", "да, заблокируй карту", "topic"),
])
def test_yes_may_name_only_the_cards_own_command(action: str, message: str, answer: str) -> None:
    """«Да, заблокируй карту» confirms a block card, not a card of another action."""
    assert classify_answer(message, action=action) == answer
