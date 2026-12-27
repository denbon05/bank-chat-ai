"""The sums that the bank's transaction search gives to a model."""
from services.transactions import sum_completed


def test_sum_skips_declined_payments_and_the_other_direction() -> None:
    """A declined payment is no spending, and a salary is no spending either."""
    transactions = [
        {"amount_cents": 6235, "direction": "out", "status": "completed"},
        {"amount_cents": 8750, "direction": "out", "status": "completed"},
        {"amount_cents": 9900, "direction": "out", "status": "declined"},
        {"amount_cents": 720_000, "direction": "in", "status": "completed"},
    ]
    assert sum_completed(transactions, direction="out") == "$149.85"
    assert sum_completed(transactions, direction="in") == "$7,200.00"
