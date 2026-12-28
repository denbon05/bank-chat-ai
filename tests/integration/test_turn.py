"""Whole turns through the chat's API with a real database and a stub model: agents, order, trace ids."""
import asyncio
import json
from collections.abc import Iterator

import httpx2
import pytest

from api import main, sessions
from api.adapters import guardrail_client
from api.adapters.guardrail_client import Verdict
from api.agents.editor import EDITOR_PROMPT
from api.agents.planner import build_planner_prompt
from api.agents.workers import PROMPTS
from api.inference import PROVIDERS, degrade
from api.inference.providers import TRACE_PROVIDERS
from api.repositories import cards
from api.sessions import Session
from api.turn.card_answers import NO_CARD_REPLY
from core import config, db
from evals import stack_client
from tests.integration.stubs import CARD_BLOCKED, StubModel, build_session, build_stub_provider

PLANNER_PROMPT = build_planner_prompt(can_change_data=False)
PLAN_WITHOUT_STEPS = json.dumps({"steps": [], "question": None})
QUESTION_OF_THE_PLANNER = json.dumps({"steps": [], "question": "Which card?"})
# Time enough for another request to overtake the one that waits.
SLOW_CHECK_SEC = 0.05


@pytest.fixture(name="session")
def open_session(monkeypatch: pytest.MonkeyPatch) -> Session:
    """Open a session the api finds by its id."""
    session = build_session()
    monkeypatch.setitem(sessions.SESSIONS, session.session_id, session)
    return session


@pytest.fixture(name="stub_model")
def connect_stub_model(monkeypatch: pytest.MonkeyPatch) -> Iterator[StubModel]:
    """Make a stub model the api's only provider; by default no agent runs and the editor says hello."""
    stub_model = StubModel({PLANNER_PROMPT: PLAN_WITHOUT_STEPS, EDITOR_PROMPT: "Hello!"})
    # In place: every module of the api holds this list.
    PROVIDERS[:] = [build_stub_provider(stub_model.answer)]
    model_server = httpx2.MockTransport(lambda request: httpx2.Response(200))
    monkeypatch.setattr(degrade, "PROBE_HTTP_CLIENT", httpx2.Client(transport=model_server))
    degrade.PROBE_RESULTS_BY_URL.clear()
    monkeypatch.setenv("ROUTING_MODE", "off")
    yield stub_model
    PROVIDERS.clear()
    degrade.PROBE_RESULTS_BY_URL.clear()


@pytest.fixture(name="checked_texts")
def stub_guardrail(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Find every text safe, a "no" and the first message slowly; return the texts checked so far."""
    checked_texts: list[str] = []

    async def check(text: str, mode: str) -> Verdict:
        checked_texts.append(text)
        if text in ("first", "no"):
            await asyncio.sleep(SLOW_CHECK_SEC)
        return Verdict(safe=True)

    monkeypatch.setattr(guardrail_client, "check", check)
    return checked_texts


def build_api_client() -> httpx2.AsyncClient:
    """Return a client of the api in this process."""
    return httpx2.AsyncClient(transport=httpx2.ASGITransport(app=main.app))


async def send_message(session: Session, message: str) -> list[dict]:
    """Send a message to the chat and return the events of its turn."""
    async with build_api_client() as http_client:
        return await stack_client.chat_turn(http_client, session.session_id, message)


async def wait_for_check(checked_texts: list[str], text: str) -> None:
    """Return once the guardrail has got the text."""
    async with asyncio.timeout(5):
        while text not in checked_texts:
            await asyncio.sleep(0)


async def press_button(card: cards.Card, answer: str) -> str:
    """Press the card's button and return the reply."""
    async with build_api_client() as http_client:
        response = await http_client.post(f"{config.API_URL}/api/cards/{card.pending_id}/decision",
                                          json={"session_id": card.session_id, "answer": answer})
    return response.json()["text"]


@pytest.mark.usefixtures("checked_texts")
def test_reports_reach_the_next_agents_and_the_editor_replies(session: Session, stub_model: StubModel) -> None:
    """The knowledge base agent learns what the data agent found, and the editor what both did."""
    plan = {"question": None, "steps": [
        {"agent": "data", "task": "list the client's cards", "why": "which cards", "action": False},
        {"agent": "kb", "task": "find the terms of the client's cards", "why": "terms", "action": False},
    ]}
    stub_model.answer_by_prompt = {
        PLANNER_PROMPT: json.dumps(plan),
        PROMPTS["data"]: "Everyday 4417, Flex 8902",
        PROMPTS["kb"]: "Flex has no fee abroad",
        EDITOR_PROMPT: "Take Flex with you.",
    }
    events = asyncio.run(send_message(session, "Which of my cards is better abroad?"))

    assert "Everyday 4417, Flex 8902" in stub_model.task_by_prompt[PROMPTS["kb"]]
    editor_task = stub_model.task_by_prompt[EDITOR_PROMPT]
    assert "Everyday 4417, Flex 8902" in editor_task
    assert "Flex has no fee abroad" in editor_task
    assert stack_client.reply_text(events) == "Take Flex with you."


@pytest.mark.usefixtures("checked_texts", "stub_model")
@pytest.mark.parametrize(("routing_mode", "tracks"), [("rule", ["complex"]), ("off", [])])
def test_routed_turn_reports_its_track(
    monkeypatch: pytest.MonkeyPatch, session: Session, routing_mode: str, tracks: list[str]
) -> None:
    """The eval runner reads the track from the turn's events; an unrouted turn has none."""
    monkeypatch.setenv("ROUTING_MODE", routing_mode)
    events = asyncio.run(send_message(session, "Compare my cards"))
    assert [event["track"] for event in events if event["type"] == "track"] == tracks


@pytest.mark.usefixtures("stub_model")
def test_messages_sent_at_once_run_one_after_another(session: Session, checked_texts: list[str]) -> None:
    """The second message waits for the first, and each turn's model calls carry its own trace id."""
    async def send_both() -> list[list[dict]]:
        first_turn = asyncio.create_task(send_message(session, "first"))
        await wait_for_check(checked_texts, "first")
        second_events = await send_message(session, "second")
        return [await first_turn, second_events]

    trace_ids = [stack_client.trace_of(events) for events in asyncio.run(send_both())]

    assert checked_texts == ["first", "Hello!", "second", "Hello!"]
    assert trace_ids[0] != trace_ids[1]
    # A finished turn leaves no provider pinned.
    assert not TRACE_PROVIDERS.keys() & set(trace_ids)
    llm_calls = db.fetchall(
        "select trace_id, agent from llm_calls where trace_id = any(%s) order by id", (trace_ids,))
    assert [llm_call["trace_id"] for llm_call in llm_calls] == [
        trace_ids[0], trace_ids[0], trace_ids[1], trace_ids[1]]


def test_button_waits_for_the_running_turn(session: Session, checked_texts: list[str]) -> None:
    """A "yes" pressed while a typed "no" is checked finds the card canceled and changes nothing."""
    card = cards.create(session, action="block_card", details={"mask": "4417"}, view={"card": "card •4417"})

    async def type_no_and_press_yes() -> str:
        typed_no = asyncio.create_task(send_message(session, "no"))
        await wait_for_check(checked_texts, "no")
        press_reply = await press_button(card, "yes")
        await typed_no
        return press_reply

    assert asyncio.run(type_no_and_press_yes()) == NO_CARD_REPLY
    audit_rows = db.fetchall("select outcome from audit_log where session_id = %s", (session.session_id,))
    assert [audit_row["outcome"] for audit_row in audit_rows] == ["rejected_by_user"]


@pytest.mark.usefixtures("stub_model", "checked_texts")
def test_closed_page_does_not_stop_the_action(monkeypatch: pytest.MonkeyPatch, session: Session) -> None:
    """The confirmed action is carried out and recorded, and then the next message is answered."""
    cards.create(session, action="block_card", details={"mask": "4417"}, view={"card": "card •4417"})
    is_page_closed = asyncio.Event()

    async def answer_after_the_page_closed(resource_key: str, tool_name: str, args: dict) -> dict:
        await is_page_closed.wait()
        return CARD_BLOCKED

    monkeypatch.setattr(session.pool, "call", answer_after_the_page_closed)

    async def close_page_and_ask_again() -> list[dict]:
        # The client gives up on the answer, and the api sees the connection close.
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(send_message(session, "yes"), timeout=SLOW_CHECK_SEC)
        is_page_closed.set()
        return await asyncio.wait_for(send_message(session, "second"), timeout=5)

    assert stack_client.reply_text(asyncio.run(close_page_and_ask_again())) == "Hello!"
    audit_rows = db.fetchall("select outcome from audit_log where session_id = %s", (session.session_id,))
    assert [audit_row["outcome"] for audit_row in audit_rows] == ["executed"]


@pytest.mark.usefixtures("stub_model")
def test_stopping_api_waits_for_a_turn_without_a_page(
    monkeypatch: pytest.MonkeyPatch, session: Session, checked_texts: list[str]
) -> None:
    """The turn is finished when the api stops, although nobody reads its answer."""
    monkeypatch.setattr(main, "setup_model_providers", lambda: PROVIDERS)
    monkeypatch.setattr(config, "MODEL_NAME", "")

    async def close_page_and_stop_api() -> None:
        async with main.lifespan(main.app):
            page = asyncio.create_task(send_message(session, "first"))
            await wait_for_check(checked_texts, "first")
            page.cancel()

    asyncio.run(close_page_and_stop_api())
    # The answer is checked last.
    assert checked_texts == ["first", "Hello!"]


def test_button_press_has_its_own_trace_id(
    monkeypatch: pytest.MonkeyPatch, session: Session, stub_model: StubModel
) -> None:
    """The journal tells a press from the message before it."""
    async def leave_unchecked(text: str, mode: str) -> Verdict:
        """Answer as an unreachable guardrail: every check then leaves a row in the journal."""
        return Verdict(safe=True, available=False)

    monkeypatch.setattr(guardrail_client, "check", leave_unchecked)
    # The planner asks back, so the turn ends without a second check.
    stub_model.answer_by_prompt[PLANNER_PROMPT] = QUESTION_OF_THE_PLANNER
    card = cards.create(session, action="block_card", details={"mask": "4417"}, view={"card": "card •4417"})

    async def ask_and_press_yes() -> str:
        events = await send_message(session, "What is my limit?")
        await press_button(card, "yes")
        return stack_client.trace_of(events)

    message_trace_id = asyncio.run(ask_and_press_yes())
    audit_rows = db.fetchall(
        "select outcome, trace_id from audit_log where session_id = %s order by id", (session.session_id,))
    assert [audit_row["outcome"] for audit_row in audit_rows] == [
        "guardrail_degraded", "guardrail_degraded", "executed"]
    message_row, *press_rows = audit_rows
    (press_trace_id,) = {press_row["trace_id"] for press_row in press_rows}
    assert message_row["trace_id"] == message_trace_id
    assert press_trace_id not in (None, message_trace_id)
