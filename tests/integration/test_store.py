"""The mock bank's changes on a real Postgres."""
from mock_bank import seed, store
from tests.integration.stubs import ANNA


def test_late_repeat_does_not_bring_the_old_limit_back() -> None:
    """The limit was changed again after the first attempt, and the repeat only reports what that did."""
    seed.seed()

    def set_limit(*, amount_cents: int, idempotency_key: str) -> str:
        """Set the monthly limit of card 4417 and return the outcome."""
        return store.set_card_limit(sub=ANNA.sub, card_id="crd_anna_debit", period="monthly",
                                    amount_cents=amount_cents, idempotency_key=idempotency_key)["outcome"]

    outcomes = [set_limit(amount_cents=300_000, idempotency_key="old"),
                set_limit(amount_cents=500_000, idempotency_key="new"),
                set_limit(amount_cents=300_000, idempotency_key="old")]

    assert outcomes == ["executed", "executed", "duplicate"]
    card = store.card_by_mask(ANNA.sub, "4417")
    assert card is not None
    assert card["monthly_limit_cents"] == 500_000
