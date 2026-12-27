"""Amounts between the dollars that people and models use and the cents that the bank keeps."""
import pytest

from core.money import convert_cents_to_dollars, format_usd, to_cents


@pytest.mark.parametrize(("dollars", "cents", "shown"), [
    (3000, 300_000, "$3,000.00"),
    (5.9, 590, "$5.90"),
    (0.05, 5, "$0.05"),
    # An overdrawn account.
    (-12.5, -1250, "-$12.50"),
    # As floats 2.55 * 100 is less than 255 and 1.1 * 100 is more than 110.
    (2.55, 255, "$2.55"),
    (1.1, 110, "$1.10"),
])
def test_dollars_become_cents_and_back(dollars: float, cents: int, shown: str) -> None:
    """No cent is lost on the way in, and the client reads the amount in full."""
    assert to_cents(dollars) == cents
    assert format_usd(cents) == shown


def test_record_shows_dollars_instead_of_cents() -> None:
    """Only the *_cents fields change; a rule without a fixed amount keeps None."""
    assert convert_cents_to_dollars({"mask": "4417", "daily_limit_cents": 50_000, "amount_cents": None}) == {
        "mask": "4417", "daily_limit": "$500.00", "amount": None}
