"""Whole turns through the chat's API with a real database and a stub model: agents, order, cards, trace ids."""
import asyncio
import json
from collections.abc import Iterator

import httpx2
import pytest

from api import main, sessions
from api.adapters import guardrail_client
from api.adapters.guardrail_client import Verdict
from api.adapters.policy_client import Decision
from api.agents.editor import EDITOR_PROMPT
from api.agents.planner import build_planner_prompt
from api.agents.workers import PROMPTS
from api.inference import PROVIDERS, degrade
from api.inference.providers import PROVIDER_NAME_BY_TRACE_ID
from api.repositories import cards
from api.sessions import Session
from api.turn.card_answers import CANCELED_REPLY, NO_CARD_REPLY
from api.turn.replies import FAILURE_NOTICE, REFUSAL_GUARDRAIL_DOWN_ACTION, REFUSAL_UNSAFE
from core import config, db
from evals import stack_client
from scripts import show_trace
from tests.integration.stubs import (
    ALLOWED,
    CARD_BLOCKED,
    SLOW_CHECK_SEC,
    StubGuardrail,
    StubModel,
    StubPolicyClient,
    build_session,
    build_stub_provider,
    show_card,
)

PLANNER_PROMPT = build_planner_prompt(can_change_data=True)
PLAN_WITHOUT_STEPS = json.dumps({"steps": [], "question": None})
PLAN_WITH_A_CARD = json.dumps({"question": None, "steps": [
    {"agent": "actions", "task": "block card 4417", "why": "the client asked", "action": True},
    {"agent": "kb", "task": "how to get a new card", "why": "the client asked", "action": False}]})
CHECKED_REPLY_WITH_A_CARD = 'Hello!\n{"card": "card •4417"}'
QUESTION_OF_THE_PLANNER = json.dumps({"steps": [], "question": "Which card?"})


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


def build_api_client() -> httpx2.AsyncClient:
    """Return a client of the api in this process."""
    return httpx2.AsyncClient(transport=httpx2.ASGITransport(app=main.app))


async def send_message(session: Session, message: str) -> list[dict]:
    """Send a message to the chat and return the events of its turn."""
    async with build_api_client() as http_client:
        return await stack_client.chat_turn(http_client, session.session_id, message)


async def wait_for_check(guardrail: StubGuardrail, text: str) -> None:
    """Return once the guardrail has got the text."""
    async with asyncio.timeout(5):
        while text not in guardrail.checked_texts:
            await asyncio.sleep(0)


async def press_button(card: cards.Card, answer: str) -> dict:
    """Press the card's button and return the api's answer."""
    async with build_api_client() as http_client:
        response = await http_client.post(f"{config.API_URL}/api/cards/{card.pending_id}/decision",
                                          json={"session_id": card.session_id, "answer": answer})
    return response.json()


def list_audit_outcomes(session: Session) -> list[str]:
    """Return the outcomes the session has left in the audit journal, the oldest first."""
    audit_rows = db.fetchall(
        "select outcome from audit_log where session_id = %s order by id", (session.session_id,))
    return [audit_row["outcome"] for audit_row in audit_rows]


def plan_card(stub_model: StubModel) -> None:
    """Have every turn from now on prepare a card to block 4417."""
    stub_model.answer_by_prompt |= {PLANNER_PROMPT: PLAN_WITH_A_CARD, PROMPTS["actions"]: "The card is ready.",
                                    PROMPTS["kb"]: "Order it in the app."}
    stub_model.tool_call_by_prompt[PROMPTS["actions"]] = ("prepare_block_card", {"mask": "4417"})


def list_shown_card_ids(events: list[dict]) -> list[str]:
    """Return the ids of the cards the turn has shown."""
    return [event["pending_id"] for event in events if event["type"] == "card"]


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


@pytest.mark.usefixtures("stub_model")
@pytest.mark.parametrize(("routing_mode", "tracks"), [("rule", ["complex"]), ("off", [])])
def test_routed_turn_reports_its_track(
    monkeypatch: pytest.MonkeyPatch, session: Session, routing_mode: str, tracks: list[str]
) -> None:
    """The eval runner reads the track from the turn's events; an unrouted turn has none."""
    monkeypatch.setenv("ROUTING_MODE", routing_mode)
    events = asyncio.run(send_message(session, "Compare my cards"))
    assert [event["track"] for event in events if event["type"] == "track"] == tracks


@pytest.mark.usefixtures("stub_model")
def test_messages_sent_at_once_run_one_after_another(session: Session, guardrail: StubGuardrail) -> None:
    """The second message waits for the first, and each turn's model calls carry its own trace id."""
    async def send_both() -> list[list[dict]]:
        first_turn = asyncio.create_task(send_message(session, "first"))
        await wait_for_check(guardrail, "first")
        second_events = await send_message(session, "second")
        return [await first_turn, second_events]

    trace_ids = [stack_client.trace_of(events) for events in asyncio.run(send_both())]

    assert guardrail.checked_texts == ["first", "Hello!", "second", "Hello!"]
    assert trace_ids[0] != trace_ids[1]
    # A finished turn leaves no provider pinned.
    assert not PROVIDER_NAME_BY_TRACE_ID.keys() & set(trace_ids)
    llm_calls = db.fetchall(
        "select trace_id, agent from llm_calls where trace_id = any(%s) order by id", (trace_ids,))
    assert [llm_call["trace_id"] for llm_call in llm_calls] == [
        trace_ids[0], trace_ids[0], trace_ids[1], trace_ids[1]]


def test_button_waits_for_the_running_turn(session: Session, guardrail: StubGuardrail) -> None:
    """A "yes" pressed while a typed "no" is checked finds the card canceled and changes nothing."""
    card = show_card(session)

    async def type_no_and_press_yes() -> dict:
        typed_no = asyncio.create_task(send_message(session, "no"))
        await wait_for_check(guardrail, "no")
        press_answer = await press_button(card, "yes")
        await typed_no
        return press_answer

    assert asyncio.run(type_no_and_press_yes())["text"] == NO_CARD_REPLY
    assert list_audit_outcomes(session) == ["rejected_by_user"]


@pytest.mark.usefixtures("stub_model")
def test_closed_page_does_not_stop_the_action(monkeypatch: pytest.MonkeyPatch, session: Session) -> None:
    """The confirmed action is carried out and recorded, and then the next message is answered."""
    show_card(session)
    is_page_closed = asyncio.Event()

    async def answer_after_the_page_closed(resource_key: str, tool_name: str, args: dict) -> dict:
        await is_page_closed.wait()
        return CARD_BLOCKED

    monkeypatch.setattr(session.mcp_pool, "call", answer_after_the_page_closed)

    async def close_page_and_ask_again() -> list[dict]:
        # The client gives up on the answer, and the api sees the connection close.
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(send_message(session, "yes"), timeout=SLOW_CHECK_SEC)
        is_page_closed.set()
        return await asyncio.wait_for(send_message(session, "second"), timeout=5)

    assert stack_client.reply_text(asyncio.run(close_page_and_ask_again())) == "Hello!"
    assert list_audit_outcomes(session) == ["executed"]


@pytest.mark.usefixtures("stub_model")
def test_stopping_api_waits_for_a_turn_without_a_page(
    monkeypatch: pytest.MonkeyPatch, session: Session, guardrail: StubGuardrail
) -> None:
    """The turn is finished when the api stops, although nobody reads its answer."""
    monkeypatch.setattr(main, "setup_model_providers", lambda: PROVIDERS)
    monkeypatch.setattr(config, "MODEL_NAME", "")

    async def close_page_and_stop_api() -> None:
        async with main.lifespan(main.app):
            page = asyncio.create_task(send_message(session, "first"))
            await wait_for_check(guardrail, "first")
            page.cancel()

    asyncio.run(close_page_and_stop_api())
    # The answer is checked last.
    assert guardrail.checked_texts == ["first", "Hello!"]


def test_button_press_has_its_own_trace_id(
    monkeypatch: pytest.MonkeyPatch, session: Session, stub_model: StubModel
) -> None:
    """The journal tells a press from the message before it."""
    async def leave_unchecked(text: str, mode: str) -> Verdict:
        """Leave the client's texts unchecked: each of them then has a row in the journal."""
        return Verdict(safe=True, available=mode == "output")

    monkeypatch.setattr(guardrail_client, "check", leave_unchecked)
    stub_model.answer_by_prompt[PLANNER_PROMPT] = QUESTION_OF_THE_PLANNER
    card = show_card(session)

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


def test_shown_card_replaces_the_older_one(session: Session, stub_model: StubModel) -> None:
    """The new card takes the answers, and no longer than the PDP does: its time runs from the preparation."""
    policy_client = StubPolicyClient()
    session.policy_client = policy_client
    older_card = show_card(session, mask="8902")
    plan_card(stub_model)
    events = asyncio.run(send_message(session, "block card 4417"))

    live_card = cards.find_live_card(session.session_id)
    assert live_card is not None
    assert list_shown_card_ids(events) == [live_card.pending_id]
    assert live_card.expires_at <= policy_client.deadline_by_pending_id[live_card.pending_id]
    assert [event["type"] for event in events] == ["plan", "card", "reply"]
    # The client answers the card before the plan's next step may run.
    assert PROMPTS["kb"] not in stub_model.task_by_prompt
    # The page keeps the buttons of the older card.
    assert asyncio.run(press_button(older_card, "yes"))["text"] == NO_CARD_REPLY


@pytest.mark.parametrize(("planner_answer", "prepare_decision", "output_verdict", "reply"), [
    pytest.param(PLAN_WITHOUT_STEPS, ALLOWED, Verdict(safe=True), "Hello!", id="answer"),
    pytest.param(PLAN_WITHOUT_STEPS, ALLOWED, Verdict(safe=True, available=False), "Hello!",
                 id="unchecked_answer"),
    pytest.param(PLAN_WITHOUT_STEPS, ALLOWED, Verdict(safe=False), REFUSAL_UNSAFE, id="unsafe_answer"),
    pytest.param(QUESTION_OF_THE_PLANNER, ALLOWED, Verdict(safe=False), REFUSAL_UNSAFE, id="unsafe_question"),
    pytest.param(PLAN_WITH_A_CARD, Decision(allowed=False, reason="no_write_scope"), Verdict(safe=True),
                 "Hello!", id="card_refused_by_the_policy"),
    pytest.param(PLAN_WITH_A_CARD, ALLOWED, Verdict(safe=True, available=False),
                 REFUSAL_GUARDRAIL_DOWN_ACTION, id="unchecked_card"),
    pytest.param(PLAN_WITH_A_CARD, ALLOWED, Verdict(safe=False), REFUSAL_UNSAFE, id="unsafe_card"),
])
def test_turn_that_shows_no_card_leaves_the_older_one_open(
    session: Session, stub_model: StubModel, guardrail: StubGuardrail,
    planner_answer: str, prepare_decision: Decision, output_verdict: Verdict, reply: str,
) -> None:
    """The client still has the older card before them, and no other card may take their "yes"."""
    older_card = show_card(session)
    plan_card(stub_model)
    stub_model.answer_by_prompt[PLANNER_PROMPT] = planner_answer
    session.policy_client = StubPolicyClient(prepare_decision=prepare_decision)
    guardrail.output_verdict = output_verdict
    events = asyncio.run(send_message(session, "a message"))

    assert stack_client.reply_text(events) == reply
    assert list_shown_card_ids(events) == []
    assert cards.find_live_card(session.session_id) == older_card
    # The journal names the card that wasn't shown.
    key_rows = db.fetchall("select idempotency_key from audit_log where session_id = %s"
                           " and idempotency_key is not null", (session.session_id,))
    assert bool(key_rows) == (planner_answer == PLAN_WITH_A_CARD)


def test_card_of_a_failed_turn_takes_no_answer(session: Session, stub_model: StubModel) -> None:
    """The editor fails after the card is made: the client gets a ticket, and the models aren't blamed."""
    older_card = show_card(session)
    plan_card(stub_model)
    del stub_model.answer_by_prompt[EDITOR_PROMPT]
    events = asyncio.run(send_message(session, "block card 4417"))

    assert stack_client.reply_text(events).startswith(FAILURE_NOTICE)
    assert cards.find_live_card(session.session_id) == older_card


@pytest.mark.usefixtures("stub_model")
def test_client_hears_that_no_model_answers(session: Session) -> None:
    """The model's server passes the probe and then drops every request."""
    def drop_connection(request_body: dict) -> dict:
        raise httpx2.ConnectError("connection refused")

    PROVIDERS[:] = [build_stub_provider(drop_connection)]
    events = asyncio.run(send_message(session, "a message"))
    assert stack_client.reply_text(events).startswith(degrade.NO_MODELS_NOTICE)


def test_card_made_for_a_closed_page_takes_no_answer(
    session: Session, stub_model: StubModel, guardrail: StubGuardrail
) -> None:
    """The connection drops during the turn, and the next "yes" is meant for the card on the page."""
    older_card = show_card(session, mask="8902")
    plan_card(stub_model)

    async def close_page_before_the_card() -> None:
        page = asyncio.create_task(send_message(session, "block card 4417"))
        await wait_for_check(guardrail, CHECKED_REPLY_WITH_A_CARD)
        page.cancel()
        await asyncio.wait(main.RUNNING_TURNS)

    asyncio.run(close_page_before_the_card())
    assert cards.find_live_card(session.session_id) == older_card


def test_yes_sent_before_the_card_is_shown_does_not_confirm_it(
    session: Session, stub_model: StubModel, guardrail: StubGuardrail
) -> None:
    """The client writes "yes" while the reply and the new card are still being checked."""
    plan_card(stub_model)

    async def say_yes_before_the_card_is_shown() -> list[dict]:
        card_turn = asyncio.create_task(send_message(session, "block card 4417"))
        await wait_for_check(guardrail, CHECKED_REPLY_WITH_A_CARD)
        await send_message(session, "yes")
        return await card_turn

    events = asyncio.run(say_yes_before_the_card_is_shown())
    assert len(list_shown_card_ids(events)) == 1
    assert "executed" not in list_audit_outcomes(session)


@pytest.mark.usefixtures("stub_model")
def test_expired_card_takes_no_answer(monkeypatch: pytest.MonkeyPatch, session: Session) -> None:
    """A typed "yes" is then an answer to something else, and the button finds no card."""
    monkeypatch.setattr(config, "CARD_TTL_SEC", 0)
    expired_card = show_card(session)

    async def type_and_press_yes() -> tuple[str, str]:
        events = await send_message(session, "yes")
        press_answer = await press_button(expired_card, "yes")
        return stack_client.reply_text(events), press_answer["text"]

    assert asyncio.run(type_and_press_yes()) == ("Hello!", NO_CARD_REPLY)


def test_card_canceled_by_its_button_is_recorded(session: Session) -> None:
    """The journal gets the same entry as after a typed "no"."""
    card = show_card(session)
    assert asyncio.run(press_button(card, "no")) == {"outcome": "rejected", "text": CANCELED_REPLY}
    assert list_audit_outcomes(session) == ["rejected_by_user"]


@pytest.mark.parametrize(("confirm_decision", "outcome"), [
    (ALLOWED, "confirmed"),
    (Decision(allowed=False, reason="no_write_scope"), "denied"),
])
def test_button_returns_what_became_of_the_card(
    session: Session, confirm_decision: Decision, outcome: str
) -> None:
    """A "yes" the policy refused is no confirmation."""
    session.policy_client = StubPolicyClient(confirm_decision=confirm_decision)
    assert asyncio.run(press_button(show_card(session), "yes"))["outcome"] == outcome


def test_trace_follows_the_card_through_its_turns(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], session: Session, stub_model: StubModel
) -> None:
    """The turn that shows a card and the one that answers it are printed together, without other cards' turns."""
    plan_card(stub_model)

    async def send_messages() -> list[str]:
        return [stack_client.trace_of(await send_message(session, message))
                for message in ("block card 4417", "yes", "block card 4417")]

    def list_printed_trace_ids(trace_id: str) -> list[str]:
        """Return the turns of the printed lines, without repeats."""
        monkeypatch.setattr("sys.argv", ["show_trace", trace_id])
        show_trace.main()
        _header, *lines = capsys.readouterr().out.splitlines()
        return list(dict.fromkeys(line.split()[1] for line in lines))

    card_trace_id, yes_trace_id, other_trace_id = asyncio.run(send_messages())
    assert list_audit_outcomes(session) == ["shown", "executed", "shown"]
    assert list_printed_trace_ids(card_trace_id) == [card_trace_id, yes_trace_id]
    assert list_printed_trace_ids(yes_trace_id) == [card_trace_id, yes_trace_id]
    assert list_printed_trace_ids(other_trace_id) == [other_trace_id]
