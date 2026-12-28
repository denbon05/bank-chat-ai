"""What the planner remembers of a turn, with a stub model and a real journal of its calls."""
import asyncio

import pytest

from api.inference import providers
from api.turn.run import plan_turn
from api.turn.state import Turn
from tests.integration.stubs import build_session, build_stub_provider


@pytest.mark.parametrize(("is_checked", "remembered_messages"), [
    (True, ["block card 4417"]),
    (False, []),
])
def test_planner_remembers_only_checked_messages(
    monkeypatch: pytest.MonkeyPatch, is_checked: bool, remembered_messages: list[str]
) -> None:
    """A message sent during a guardrail outage can't become an action on a later turn."""
    plan_without_steps = '{"steps": [], "question": "Which card?"}'
    monkeypatch.setattr(providers, "PROVIDERS", [build_stub_provider(plan_without_steps)])
    session = build_session()
    turn = Turn(session, guard_ok=is_checked)

    async def ignore_event(event: dict) -> None:
        """Send the turn's events nowhere."""

    asyncio.run(plan_turn(turn, "block card 4417", ignore_event))
    client_messages = [item["content"] for item in session.thread if item.get("role") == "user"]
    assert client_messages == remembered_messages
