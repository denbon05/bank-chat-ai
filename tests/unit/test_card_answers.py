"""What a client's message says about a live confirmation card."""
import pytest

from app.cards import classify_answer


# I18N: Russian answers, like the words the code knows.
@pytest.mark.parametrize(("message", "answer"), [
    ("да", "yes"),
    ("Да, всё верно!", "yes"),
    ("я подтверждаю, спасибо", "yes"),
    ("не надо", "no"),
    ("отмени, пожалуйста", "no"),
    # «Да» and «угу» count only as whole words, not inside others.
    ("передай оператору", "operator"),
    ("когда придёт новая карта", "topic"),
    # A no wins over a yes.
    ("нет, другую карту", "no"),
    ("не подтверждаю", "no"),
    # A yes with another request is no yes.
    ("да, но другую карту", "topic"),
    # A question is never an answer, whatever words it has.
    ("да, а сколько это стоит?", "topic"),
])
def test_only_a_plain_answer_counts(message: str, answer: str) -> None:
    """A yes is nothing but a yes; what isn't clearly an answer is a topic for the agents."""
    assert classify_answer(message) == answer
