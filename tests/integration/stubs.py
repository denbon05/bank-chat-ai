"""Stand-ins for the servers the integration tests don't start: actions, the PDP, the guardrail, a model."""
import asyncio
import json
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import httpx2
from mcp.types import Tool
from openai import AsyncOpenAI

from api.adapters.access_tokens import AccessTokens
from api.adapters.guardrail_client import Verdict
from api.adapters.mcp_pool import McpPool
from api.adapters.policy_client import Decision, PolicyClient
from api.inference.providers import Provider
from api.repositories import cards
from api.repositories.cards import Card
from api.sessions import Session
from api.turn.permissions import allowlist_from_claims
from core import config

ANNA = config.USERS["anna-client"]
ALLOWED = Decision(allowed=True)
PREPARED_CHANGE = {"ok": True, "action": "block_card", "details": {"mask": "4417"},
                   "view": {"card": "card •4417"}}
CARD_BLOCKED = {"outcome": "executed", "before": "active", "after": "blocked"}
# What the pool makes of a tool that crashed on its server.
TOOL_FAILED = {"error": "tool_failed", "detail": "Error executing tool"}
FIND_TRANSACTIONS = Tool(name="find_transactions", input_schema={
    "type": "object", "properties": {"period": {"type": "string", "default": ""}}})
PREPARE_BLOCK_CARD = Tool(name="prepare_block_card", input_schema={
    "type": "object", "properties": {"mask": {"type": "string"}}, "required": ["mask"]})


class StubMcpPool(McpPool):
    """Servers that prepare a block of card 4417, give one answer to every other call and remember the calls."""

    def __init__(self, answer: dict | Exception = CARD_BLOCKED) -> None:
        super().__init__(AccessTokens(ANNA.login), resource_keys=())
        self._tools["find_transactions"] = ("transactions", FIND_TRANSACTIONS)
        self._tools["prepare_block_card"] = ("actions", PREPARE_BLOCK_CARD)
        self.answer = answer
        self.called_tool_names: list[str] = []

    async def call(self, resource_key: str, tool_name: str, args: dict | None = None) -> dict:
        """Return the prepared change or the answer; raise an answer that is an error."""
        self.called_tool_names.append(tool_name)
        if tool_name == "prepare_block_card":
            return PREPARED_CHANGE
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


class StubPolicyClient(PolicyClient):
    """Gives one decision about a checked turn's card, one about the "yes" and one about the execution."""

    def __init__(self, *, prepare_decision: Decision = ALLOWED, confirm_decision: Decision = ALLOWED,
                 execute_decision: Decision = ALLOWED) -> None:
        super().__init__(session_id="", claims={})
        self.prepare_decision = prepare_decision
        self.confirm_decision = confirm_decision
        self.execute_decision = execute_decision
        self.deadline_by_pending_id: dict[str, datetime] = {}

    async def prepare(self, card: Card, *, guard_ok: bool) -> Decision:
        """Refuse an unchecked turn and count the card's lifetime from now, as the PDP does."""
        self.deadline_by_pending_id[card.pending_id] = datetime.now(UTC) + timedelta(seconds=config.CARD_TTL_SEC)
        await asyncio.sleep(0)  # another call of the model may run while the PDP answers
        return self.prepare_decision if guard_ok else Decision(allowed=False, reason="guard_not_ok")

    async def confirm(self, card: Card, *, guard_ok: bool) -> Decision:
        """Return the given decision about the "yes"."""
        return self.confirm_decision

    async def execute(self, card: Card, *, guard_ok: bool) -> Decision:
        """Return the given decision about the execution."""
        return self.execute_decision


def build_session(*, mcp_pool: McpPool | None = None, policy_client: PolicyClient | None = None) -> Session:
    """Return Anna's chat session, with stubs for the servers it isn't given."""
    mcp_pool = mcp_pool or StubMcpPool()
    claims = {"sub": ANNA.sub, "role": ANNA.role, "scope": " ".join(ANNA.scopes)}
    return Session(session_id=f"sess_{uuid.uuid4().hex[:8]}", login=ANNA.login, user=ANNA,
                   access_tokens=mcp_pool.access_tokens, mcp_pool=mcp_pool,
                   allowlist=allowlist_from_claims(claims), policy_client=policy_client or StubPolicyClient())


def show_card(session: Session, *, mask: str = "4417") -> Card:
    """Leave the session with an open card to block the bank card, as a turn that showed one does."""
    card = cards.build_new_card(session_id=session.session_id, sub=session.user.sub, action="block_card",
                                details={"mask": mask}, view={"card": f"card •{mask}"})
    cards.save_shown_card(card)
    return card


# Time enough for another request to overtake the one that waits.
SLOW_CHECK_SEC = 0.05


class StubGuardrail:
    """Finds every message safe, gives one verdict on every reply and remembers the texts."""

    def __init__(self) -> None:
        self.output_verdict = Verdict(safe=True)
        self.checked_texts: list[str] = []

    async def check(self, text: str, mode: str) -> Verdict:
        """Return the verdict; for a reply, a "no" and the first message slowly."""
        self.checked_texts.append(text)
        if mode == "output" or text in ("first", "no"):
            await asyncio.sleep(SLOW_CHECK_SEC)
        return self.output_verdict if mode == "output" else Verdict(safe=True)


def build_stub_provider(
    answer: str | Callable[[dict], dict], *, input_tokens: int = 1, output_tokens: int = 1
) -> Provider:
    """Return a provider whose server gives every request the answer, or the message answer makes of its body."""
    def respond(request: httpx2.Request) -> httpx2.Response:
        message = {"content": answer} if isinstance(answer, str) else answer(json.loads(request.content))
        return httpx2.Response(200, json={
            "id": "1", "object": "chat.completion", "created": 0, "model": "stub",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", **message}}],
            "usage": {"prompt_tokens": input_tokens, "completion_tokens": output_tokens,
                      "total_tokens": input_tokens + output_tokens},
        })

    client = AsyncOpenAI(base_url="http://stub/v1", api_key="none", max_retries=0,
                         http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)))
    return Provider(name="local", model="stub-model", client=client)


class StubModel:
    """A model that knows an agent by its system prompt, gives it its answer and remembers its last task."""

    def __init__(self, answer_by_prompt: dict[str, str]) -> None:
        self.answer_by_prompt = answer_by_prompt
        # What an agent calls before it answers: a tool's name and arguments.
        self.tool_call_by_prompt: dict[str, tuple[str, dict]] = {}
        self.task_by_prompt: dict[str, str] = {}

    def answer(self, request_body: dict) -> dict:
        """Return the message for the agent that sent the request: its tool call, then its answer."""
        system_message, *_, last_message = request_body["messages"]
        prompt = system_message["content"]
        # After a call the last message is the tool's result.
        if last_message["role"] == "user":
            self.task_by_prompt[prompt] = last_message["content"]
            if prompt in self.tool_call_by_prompt:
                tool_name, args = self.tool_call_by_prompt[prompt]
                return {"tool_calls": [{"id": "call_1", "type": "function",
                                        "function": {"name": tool_name, "arguments": json.dumps(args)}}]}
        return {"content": self.answer_by_prompt[prompt]}
