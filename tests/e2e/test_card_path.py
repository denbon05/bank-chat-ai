"""The client's "yes" to a prepared card, through the chat and without a model."""
from api.repositories.cards import Card
from core import db
from tests.e2e.clients import press_yes, read_card_status, type_yes


def test_yes_executes_the_card_once(prepared_card: Card) -> None:
    """A typed "yes" blocks the bank card and is journalled; the card's button then does nothing."""
    events = type_yes(prepared_card)
    # A second typed "yes" would be an ordinary message and would need a model.
    repeat = press_yes(prepared_card)

    assert [event["type"] for event in events] == ["plan", "reply", "done"]
    (trace_id,) = {event["trace_id"] for event in events if event["type"] != "done"}
    assert trace_id
    assert repeat["outcome"] == "no_card"
    assert read_card_status("4417") == "blocked"
    audit_rows = db.fetchall(
        "select who, what, outcome, before, after, idempotency_key, trace_id"
        " from audit_log where session_id = %s", (prepared_card.session_id,),
    )
    assert audit_rows == [{
        "who": prepared_card.sub, "what": "block_card", "outcome": "executed",
        "before": "active", "after": "blocked",
        "idempotency_key": f"block_card:{prepared_card.pending_id}", "trace_id": trace_id}]
