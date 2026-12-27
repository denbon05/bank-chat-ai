"""A transfer limit's period and amount in the client's words."""
import pytest

from actions.contracts import normalize_amount, normalize_period

# I18N: the periods and the amounts are Russian, like the words the contracts know.


@pytest.mark.parametrize(("spoken_period", "period"), [
    ("в день", "daily"),
    ("месячный", "monthly"),
])
def test_period_in_the_clients_words(spoken_period: str, period: str) -> None:
    """A model may pass the client's words on: they become the limit's period."""
    assert normalize_period(spoken_period) == period


@pytest.mark.parametrize(("spoken_amount", "amount_rub"), [
    ("200 000", 200_000),
    ("300 тыс", 300_000),
    ("1,5 млн", 1_500_000),
])
def test_amount_in_the_clients_words(spoken_amount: str, amount_rub: int) -> None:
    """Spaces, a decimal comma and a word for thousand or million give whole rubles."""
    assert normalize_amount(spoken_amount) == amount_rub
