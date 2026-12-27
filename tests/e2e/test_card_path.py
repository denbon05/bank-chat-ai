"""The client's "yes" to a prepared card, through the chat and without a model."""
from app import cards
from core import config, db
from tests.e2e.clients import HTTP_CLIENT, read_card_status, send_chat_message


def test_yes_executes_the_card_once(prepared_card: cards.Card) -> None:
    """A typed "yes" blocks the bank card and is journalled; the card's button then does nothing."""
    session_id, pending_id = prepared_card.session_id, prepared_card.pending_id
    # I18N: the api recognises a Russian "yes".
    events = send_chat_message(session_id=session_id, message="да")
    # A second typed "yes" would be an ordinary message and would need a model.
    repeat = HTTP_CLIENT.post(f"{config.BACKEND_URL}/api/cards/{pending_id}/decision",
                              json={"session_id": session_id, "answer": "yes"})

    assert [event["type"] for event in events] == ["plan", "reply", "done"]
    (trace_id,) = {event["trace_id"] for event in events if event["type"] != "done"}
    assert trace_id
    assert repeat.json()["outcome"] == "no_card"
    assert read_card_status("4417") == "blocked"
    audit_rows = db.fetchall(
        "select who, what, outcome, before, after, idempotency_key, trace_id"
        " from audit_log where session_id = %s", (session_id,),
    )
    assert audit_rows == [{
        "who": prepared_card.sub, "what": "block_card", "outcome": "executed",
        "before": "active", "after": "blocked",
        "idempotency_key": f"block_card:{pending_id}", "trace_id": trace_id}]
