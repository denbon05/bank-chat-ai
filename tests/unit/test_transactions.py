"""The sums that the bank's transaction search gives to a model."""
from mock_bank.transactions import build_search_result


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
