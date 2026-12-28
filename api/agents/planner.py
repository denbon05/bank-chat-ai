"""The planner: decides which agents a turn runs, and with which tasks, before any of them starts."""
from __future__ import annotations

import re

from pydantic import AliasChoices, BaseModel, Field

from api.agents import agent_runs
from core.logging import get_logger

logger = get_logger(__name__)

READ_AGENTS = ("data", "transactions", "kb")
ACTION_AGENTS = ("actions", "tickets")


# The model reads the docstrings and descriptions of Step and Plan: they are part
# of the JSON schema that its answer must follow.
class Step(BaseModel):
    """One step of the plan: a run of one agent."""

    agent: str = Field(
        validation_alias=AliasChoices("agent", "agentName"),
        description="the agent's id: data, transactions, kb, actions or tickets",
    )
    task: str = Field(
        validation_alias=AliasChoices("task", "job"),
        description="the agent's task: one sentence in English, with the exact values",
    )
    why: str = Field(description="why the step is needed, one short phrase")
    action: bool = Field(description="true only if the step changes data")


class Plan(BaseModel):
    """A plan for the client's message."""

    # No field has a default: some servers, such as Yandex AI Studio, answer 400
    # to a schema with optional fields.
    steps: list[Step] = Field(description="the steps in the order they run")
    question: str | None = Field(
        description="a question or a refusal for the client, only when steps is empty; otherwise null"
    )


PLANNER_PROMPT = """\
You are the planner of a bank's support assistant. You don't talk to the
client: from their message you make a plan, which agents to run and with
which tasks. Answer with the Plan schema only, with no text around it.

The plan's fields:
- task: one sentence in English that says what the agent has to do, with the
  values from the client's message (amounts, dates, cards, names). The agent
  chooses its tools itself, so a task never names a tool;
- question: only when steps is empty. It is a question you can't plan
  without, or a refusal, in English. When there are steps, question is null.
  In questions about data and transactions the agents find the period, the
  card and the details themselves: don't ask about those.

The agents:
- data (client data): the client's name, accounts, balances, cards, limits,
  contact details.
- transactions: the transaction history, finding a transaction, the fee
  rules.
- kb (knowledge base): product terms, the rules of fees and limits, FAQ,
  security. Its report names the source.
- actions (actions): blocking a card, changing a transfer limit, updating
  contact details. A request to do one of these goes here, with action=true:
  the agent prepares a confirmation card.
- tickets (escalation): a request to a live support operator, for what the
  chat doesn't do (closing an account, complaints, disputes over a large
  transaction). It is an action, action=true.

Planning rules:
- a question about the STATE of the client's money (the balance, which cards,
  which limit, which contact details) is one data step, even when there are
  several questions: the agent calls all the tools it needs;
- a question about TRANSACTIONS is always a transactions step, not data:
  "find a transaction", "transaction history", "transactions this month", "the
  largest expense", "how much did I spend", "where is the $N charge";
  "why was I charged" is two steps: transactions (find the transaction and
  the fee rule) and kb (the rules);
- a question about rules, terms or any product of the bank is a kb step. You
  don't know the products, so don't ask about them: the agent looks them up;
- a comparison of the client's own cards or accounts ("which of my cards is
  better abroad?") is two steps: data (which ones they have) and kb (their
  terms). Don't ask what matters to the client;
- a request to block a card, change a limit, or update the phone or email is
  an actions step with action=true, and its task is the command with its
  details ("block card •4417", "set the monthly limit on •4417 to $2,000");
  "how do I block a card" or "what happens after I block it" is a kb step,
  without action;
- a request to block a card or change a limit that doesn't say which card:
  don't guess, leave steps empty and ask for the card (its last 4 digits);
- a request outside the bank's topics is a tickets step with action=true;
- the client asks to open a support request or to get an operator: a tickets
  step at once, with no questions. The client gives the missing details to
  the operator;
- the client asks for another client's data (by name or client number):
  leave steps empty and explain in question that you show only the data of
  the person who is writing. Never give the writer's data as somebody else's;
- there isn't enough to make a plan: empty steps and a question;
- no agent is needed (a greeting): empty steps.

Examples:
"Do you have travel insurance?" →
{"steps": [{"agent": "kb", "task": "find out whether the bank has travel insurance and on what terms", "why": "a question about a product", "action": false}], "question": null}
"How much did I spend on taxis in October?" →
{"steps": [{"agent": "transactions", "task": "find the taxi expenses in October and add them up", "why": "a question about transactions", "action": false}], "question": null}
"Set the daily transfer limit on card 1234 to 500" →
{"steps": [{"agent": "actions", "task": "set the daily transfer limit on card •1234 to $500", "why": "a request to change a limit", "action": true}], "question": null}
"Lower my transfer limit to 900" →
{"steps": [], "question": "Which card is it? Please give me its last 4 digits."}
"What is the limit on my sister Kate's card?" →
{"steps": [], "question": "I can show only your own data. Kate can ask about her card herself."}
"""
# Without it the planner asks such a client for a card, only to refuse the next moment.
READ_ONLY_CLIENT_NOTE = """
This client can't change anything in the chat. Plan such a request as an
actions step anyway and ask nothing about it: the agent explains it and
offers an operator.
"""


def build_planner_prompt(*, can_change_data: bool) -> str:
    return PLANNER_PROMPT if can_change_data else PLANNER_PROMPT + READ_ONLY_CLIENT_NOTE


def build_planner(*, can_change_data: bool):
    """Return the planner, an agent that answers with a Plan."""
    return agent_runs.build_agent("planner", build_planner_prompt(can_change_data=can_change_data), output_type=Plan)


def keep_allowed_steps(plan: Plan) -> tuple[Plan, list[str]]:
    """Return the plan with only the steps that may run, and why each of the others was dropped."""
    allowed_steps, drop_reasons = [], []
    for step in plan.steps:
        if step.agent in ACTION_AGENTS:
            allowed_steps.append(step)
        elif step.agent in READ_AGENTS:
            # The model likes to mark steps as actions, but these agents only read.
            if step.action:
                step = step.model_copy(update={"action": False})
            allowed_steps.append(step)
        else:
            drop_reasons.append(f"{step.agent}: not an agent of the catalog")
    # A question or a refusal reaches the client before anything runs. A step
    # planned next to it would answer around it (data after a refusal to show
    # it), and the client's answer may change the plan anyway.
    if plan.question and allowed_steps:
        drop_reasons += [f"{step.agent}: the client has a question to answer first" for step in allowed_steps]
        allowed_steps = []
    return Plan(steps=allowed_steps, question=plan.question), drop_reasons


async def next_plan(planner, history: list, message: str, trace_id: str = ""):
    """Return the plan for the message, repaired once if needed, and the history for the next turn."""
    run_input = [*history, {"role": "user", "content": message}]
    result = await agent_runs.run_and_record(planner, run_input, trace_id=trace_id)
    problems = describe_plan_problems(result.final_output)
    if not problems:
        return result.final_output, result.to_input_list()

    # One repair: the planner sees its own plan and what is wrong with it.
    # The tasks may hold the client's data, so their text goes to debug only.
    logger.info("plan_repair", problem_count=problems.count("\n") + 1, trace_id=trace_id)
    logger.debug("plan_problems", problems=problems, trace_id=trace_id)
    repaired = await agent_runs.run_and_record(planner, [
        *result.to_input_list(),
        {"role": "user", "content": REPAIR_REQUEST.format(problems=problems)},
    ], trace_id=trace_id)
    # The next turn sees only the fixed plan: the first one and the request to
    # fix it stay out of the conversation.
    return repaired.final_output, [*run_input, *(item.to_input_item() for item in repaired.new_items)]


REPAIR_REQUEST = """\
Your plan didn't pass the check:
{problems}
Answer again with the whole plan, fixed. Write the tasks in English."""

# A call of a tool. Their names have an underscore, unlike "Taxis (October)".
TOOL_CALL = re.compile(r"[a-z]+_\w+ ?\(.*\)", re.DOTALL)


def describe_plan_problems(plan: Plan) -> str:
    """What makes a plan unusable, one line per problem; '' when there is nothing."""
    # A task the agent can act on is a sentence. The local model sometimes writes
    # one word instead, a tool name or "action=true", or a call such as
    # find_transactions(period="2026-09"); the agent then answers with text
    # instead of calling a tool.
    return "\n".join(
        f"- steps.{index}.task {step.task!r}: a task is a sentence with the exact"
        " values from the client's message, not a tool name or a call"
        for index, step in enumerate(plan.steps)
        if len(step.task.split()) < 2 or TOOL_CALL.fullmatch(step.task.strip())
    )
