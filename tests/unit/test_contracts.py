"""A transfer limit's period and a phone number, as clients and models write them."""
import pytest

from actions.contracts import ActionError, normalize_period, normalize_phone


@pytest.mark.parametrize(("spoken_period", "period"), [
    ("per day", "daily"),
    ("a month", "monthly"),
    ("monthly from Monday", "monthly"),
    ("monthly_limit", "monthly"),
])
def test_period_in_the_clients_words(spoken_period: str, period: str) -> None:
    """A model may pass the client's words on: they become the limit's period."""
    assert normalize_period(spoken_period) == period


@pytest.mark.parametrize(("written_phone", "stored_phone"), [
    ("400 111 222", "+48 400 111 222"),
    ("0048 400-111-222", "+48 400 111 222"),
    # Another country's number keeps its own code.
    ("+44 20 7946 0958", "+442079460958"),
    ("+44 (0)20 7946 0958", "+442079460958"),
])
def test_phone_is_stored_in_one_format(written_phone: str, stored_phone: str) -> None:
    """A number without a country code is Polish, and spaces or dashes don't matter."""
    assert normalize_phone(written_phone) == stored_phone


@pytest.mark.parametrize("written_phone", [
    "400 111 22",
    "+48 400 111 22",
    # A foreign number without its plus could be anything.
    "442079460958",
])
def test_incomplete_phone_is_refused(written_phone: str) -> None:
    """A number that can't be dialled never reaches the card."""
    with pytest.raises(ActionError, match="9 digits"):
        normalize_phone(written_phone)
