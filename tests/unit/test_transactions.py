"""What the bank's transaction search gives to a model: the sums, and a refusal of unknown filters."""
import pytest

from mock_bank.transactions import build_search_result, refuse_unknown_filter


def test_search_result_sums_every_match() -> None:
    """The sums cover the matches that aren't shown; a declined payment and a salary are no spending."""
    payment = {"amount_cents": 150, "direction": "out", "status": "completed"}
    matches = [
        *[payment] * 21,
        {**payment, "status": "declined"},
        {"amount_cents": 720_000, "direction": "in", "status": "completed"},
    ]
    result = build_search_result(matches)
    assert result["spent"] == {"count": 21, "total": "$31.50"}
    assert result["received"] == {"count": 1, "total": "$7,200.00"}
    assert len(result["transactions"]) == 20


@pytest.mark.parametrize(("period", "category", "error"), [
    ("2026-09", "restaurants", None),
    ("2026", None, None),
    (None, None, None),
    ("September 2026", None, "unknown_period"),
    ("2026-09-15", None, "unknown_period"),
    (None, "Food", "unknown_category"),
])
def test_filter_that_fits_nothing_is_refused(period: str | None, category: str | None, error: str | None) -> None:
    """A search with it would find nothing and tell the model that $0.00 was spent."""
    refusal = refuse_unknown_filter(period=period, category=category)
    assert (refusal or {}).get("error") == error
