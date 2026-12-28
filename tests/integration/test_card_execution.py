"""The client's "yes" to a card with a real database: the card's state, the key and the audit."""
import asyncio

import pytest

from app import cards, guardrail_client, main, orchestrator, sessions
from app.pep import Decision
from core import db
from tests.integration.stubs import TOOL_FAILED, StubMcpPool, StubPep, build_session


def read_card_state(pending_id: str) -> str:
    """Return the card's state in the database."""
    row = db.fetchone("select state from pending_cards where pending_id = %s", (pending_id,))
    assert row is not None
    return row["state"]


def test_card_executed_twice_reaches_the_action_server_once() -> None:
    """The card's key suppresses the second execution, and the audit has a row for both."""
    mcp_pool = StubMcpPool()
    session = build_session(mcp_pool=mcp_pool)
    card = cards.create(session, action="block_card", details={"mask": "4417"}, view={"card": "card •4417"})

    first_reply = asyncio.run(orchestrator.execute_pending(session, card))
    second_reply = asyncio.run(orchestrator.execute_pending(session, card))

    assert first_reply.startswith("Done")
    assert "already" in second_reply
    assert mcp_pool.called_tool_names == ["execute_action"]
    audit_rows = db.fetchall(
        "select outcome, idempotency_key from audit_log where session_id = %s order by id",
        (session.session_id,),
    )
    idempotency_key = f"block_card:{card.pending_id}"
    assert audit_rows == [
        {"outcome": "executed", "idempotency_key": idempotency_key},
        {"outcome": "duplicate_suppressed", "idempotency_key": idempotency_key},
    ]


def test_failed_action_and_ticket_are_not_reported_as_done(monkeypatch: pytest.MonkeyPatch) -> None:
    """When the bank is down behind the action server, the client and the audit learn about every failure."""
    session = build_session(mcp_pool=StubMcpPool(TOOL_FAILED))
    card = cards.create(session, action="block_card", details={"mask": "4417"}, view={"card": "card •4417"})
    monkeypatch.setattr(orchestrator, "PROVIDERS", [])
    outage_events = []

    async def fail_three_times() -> list[str]:
        async def collect(event: dict) -> None:
            outage_events.append(event)

        await orchestrator.run_turn(session, "What is my balance?", collect)
        return [await orchestrator.execute_pending(session, card), await orchestrator.escalate(session, card, "test")]

    action_reply, ticket_reply = asyncio.run(fail_three_times())
    assert "didn't go through" in action_reply
    assert "couldn't open a support ticket" in ticket_reply
    assert "couldn't open a support ticket" in outage_events[-1]["text"]
    audit_rows = db.fetchall(
        "select what, outcome from audit_log where session_id = %s order by id", (session.session_id,))
    assert [(row["what"], row["outcome"]) for row in audit_rows if row["outcome"] == "error"] == [
        ("degrade", "error"), ("block_card", "error"), ("escalation", "error")]


@pytest.mark.parametrize(("reason", "state"), [
    ("guard_not_ok", "pending"),
    # A restarted PDP has forgotten the card, so it would wait forever.
    ("pdp_unavailable", "denied"),
    ("confirmation_expired", "expired"),
])
def test_only_a_missing_text_check_leaves_the_card_open(reason: str, state: str) -> None:
    """A "yes" the policy refused closes the card, unless the guardrail was down."""
    session = build_session(pep=StubPep(Decision(allowed=False, reason=reason)))
    card = cards.create(session, action="block_card", details={"mask": "4417"}, view={"card": "card •4417"})
    asyncio.run(orchestrator.execute_pending(session, card))
    assert read_card_state(card.pending_id) == state


def test_press_does_not_execute_a_card_cancelled_meanwhile(monkeypatch: pytest.MonkeyPatch) -> None:
    """The card is read after the press is checked: the client may cancel it during the check."""
    mcp_pool = StubMcpPool()
    session = build_session(mcp_pool=mcp_pool)
    monkeypatch.setitem(sessions.SESSIONS, session.session_id, session)
    card = cards.create(session, action="block_card", details={"mask": "4417"}, view={"card": "card •4417"})

    async def cancel_during_the_check(text: str, mode: str) -> guardrail_client.Verdict:
        """Cancel the card, as a "no" typed in the meantime does, and call the press safe."""
        cards.settle(session, card, "rejected")
        return guardrail_client.Verdict(safe=True)

    monkeypatch.setattr(guardrail_client, "check", cancel_during_the_check)
    press = {"session_id": session.session_id, "answer": "yes"}
    answer = asyncio.run(main.decide_card(card.pending_id, press))

    assert answer["outcome"] == "no_card"
    assert mcp_pool.called_tool_names == []
