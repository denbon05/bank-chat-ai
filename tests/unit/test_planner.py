"""The planner's checks of a plan and its one repair, with a stub model server."""
import asyncio
import json
from typing import Any

import httpx2
import pytest
from openai import AsyncOpenAI

from api.agents import agent_runs, planner
from api.inference import providers

GOOD_STEP = {"agent": "transactions", "task": "find what the client spent on groceries in September 2026",
             "why": "a question about transactions", "action": False}


def plan_with_task(task: str) -> dict:
    """Return a plan of one good step with the given task."""
    return {"steps": [{**GOOD_STEP, "task": task}], "question": None}


@pytest.mark.parametrize(("plan", "is_valid"), [
    (plan_with_task(GOOD_STEP["task"]), True),
    # A question with no steps is a plan too: the client is asked first.
    ({"steps": [], "question": "Which card should I block?"}, True),
    # The local model's mistakes from the eval runs.
    (plan_with_task("search_kb"), False),
    (plan_with_task("action=true"), False),
    (plan_with_task('find_transactions(period="2026-09", category="Groceries")'), False),
    (plan_with_task('search_kb (query="the fee for a transfer")'), False),
    (plan_with_task("Taxis (October)"), True),
])
def test_plan_problems(plan: dict, is_valid: bool) -> None:
    """A plan passes the check unless a task is a tool name or a flag instead of what to do."""
    problems = planner.describe_plan_problems(planner.Plan.model_validate(plan))
    assert (problems == "") is is_valid


def test_question_drops_steps() -> None:
    """A plan with a question for the client loses its steps, and they are reported as dropped."""
    # The local model refuses another client's data and still plans to show it.
    plan = planner.Plan.model_validate(
        {**plan_with_task("show the balance of client u_9b1c"), "question": "I can only show your own data."})
    allowed_plan, drop_reasons = planner.keep_allowed_steps(plan)
    assert allowed_plan.steps == [] and allowed_plan.question == plan.question
    assert len(drop_reasons) == 1


def chat_answer(content: str) -> dict[str, Any]:
    """A chat completion with one text message, as an OpenAI-compatible server sends it."""
    return {
        "id": "1", "object": "chat.completion", "created": 0, "model": "stub",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": content}}],
    }


def test_invalid_plan_gets_one_repair(monkeypatch: pytest.MonkeyPatch) -> None:
    """A plan that fails the check goes back to the model once, with what is wrong in it."""
    # The model writes a tool name as the task first and a sentence after the repair.
    bad_plan = json.dumps(plan_with_task("find_transactions"))
    good_plan = json.dumps(plan_with_task(GOOD_STEP["task"]))
    # The body of every request the planner sends, in order.
    requests: list[dict[str, Any]] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        """Answer the first request with the bad plan and the later ones with the good plan."""
        requests.append(json.loads(request.content))
        return httpx2.Response(200, json=chat_answer(bad_plan if len(requests) == 1 else good_plan))

    client = AsyncOpenAI(base_url="http://stub/v1", api_key="none", max_retries=0,
                         http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)))
    monkeypatch.setattr(providers, "PROVIDERS", [providers.Provider(name="local", model="stub", client=client)])

    async def run_without_db(agent: Any, task: Any, *, trace_id: str = "") -> Any:
        """run_and_record without its llm_calls row: there is no database here."""
        result, _ = await providers.run(agent, task, trace_id=trace_id)
        return result

    monkeypatch.setattr(agent_runs, "run_and_record", run_without_db)

    plan, history = asyncio.run(planner.next_plan(
        planner.build_planner(can_change_data=True), [], "How much did I spend on groceries in September?"))

    assert plan.steps[0].task == GOOD_STEP["task"]
    # The second request shows the model its own plan and what is wrong with it.
    repair_messages = requests[1]["messages"]
    assert repair_messages[-2]["content"] == bad_plan
    assert "steps.0.task" in repair_messages[-1]["content"]
    # The next turn sees the client's message and the fixed plan, not the repair.
    assert [dict(item)["role"] for item in history] == ["user", "assistant"]
