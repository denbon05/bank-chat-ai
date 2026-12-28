"""Stand-ins for the servers the integration tests don't start: the action server, the PDP, a model."""
import json
import uuid
from collections.abc import Callable

import httpx2
from mcp.types import Tool
from openai import AsyncOpenAI

from api.adapters.mcpclient import McpPool
from api.adapters.pep import Decision, Pep
from api.adapters.tokens import Tokens
from api.inference.providers import Provider
from api.repositories.cards import Card
from api.sessions import Session
from api.turn.permissions import Allowlist
from core import config

ANNA = config.USERS["anna-client"]
ALLOWED = Decision(allowed=True)
CARD_BLOCKED = {"outcome": "executed", "before": "active", "after": "blocked"}
# What the pool makes of a tool that crashed on its server.
TOOL_FAILED = {"error": "tool_failed", "detail": "Error executing tool"}
FIND_TRANSACTIONS = Tool(name="find_transactions", input_schema={
    "type": "object", "properties": {"period": {"type": "string", "default": ""}}})
PREPARE_BLOCK_CARD = Tool(name="prepare_block_card", input_schema={
    "type": "object", "properties": {"mask": {"type": "string"}}, "required": ["mask"]})


class StubMcpPool(McpPool):
    """Servers that give one answer to every call, a blocked card by default, and remember the calls."""

    def __init__(self, answer: dict = CARD_BLOCKED) -> None:
        super().__init__(Tokens(ANNA.login), resource_keys=())
        self._tools["find_transactions"] = ("transactions", FIND_TRANSACTIONS)
        self._tools["prepare_block_card"] = ("actions", PREPARE_BLOCK_CARD)
        self.answer = answer
        self.called_tool_names: list[str] = []

    async def call(self, resource_key: str, tool_name: str, args: dict | None = None) -> dict:
        """Return the answer."""
        self.called_tool_names.append(tool_name)
        return self.answer


class StubPep(Pep):
    """Prepares a card on a checked turn only, gives one decision about the "yes" and allows the execution."""

    def __init__(self, confirm_decision: Decision = ALLOWED) -> None:
        super().__init__(session_id="", claims={})
        self.confirm_decision = confirm_decision

    async def prepare(self, card: Card, *, guard_ok: bool) -> Decision:
        """Refuse an unchecked turn, as the policy does."""
        return ALLOWED if guard_ok else Decision(allowed=False, reason="guard_not_ok")

    async def confirm(self, card: Card, *, guard_ok: bool) -> Decision:
        """Return the given decision about the "yes"."""
        return self.confirm_decision

    async def execute(self, card: Card, *, guard_ok: bool) -> Decision:
        """Allow the execution."""
        return ALLOWED


def build_session(*, mcp_pool: McpPool | None = None, pep: Pep | None = None) -> Session:
    """Return Anna's chat session, with stubs for the servers it isn't given."""
    mcp_pool = mcp_pool or StubMcpPool()
    return Session(session_id=f"sess_{uuid.uuid4().hex[:8]}", login=ANNA.login, user=ANNA,
                   tokens=mcp_pool.tokens, pool=mcp_pool,
                   allowlist=Allowlist(sub=ANNA.sub, role=ANNA.role), pep=pep or StubPep())


def build_stub_provider(
    answer: str | Callable[[dict], str], *, input_tokens: int = 1, output_tokens: int = 1
) -> Provider:
    """Return a provider whose server gives every request the answer, or what answer makes of its body."""
    def respond(request: httpx2.Request) -> httpx2.Response:
        content = answer if isinstance(answer, str) else answer(json.loads(request.content))
        return httpx2.Response(200, json={
            "id": "1", "object": "chat.completion", "created": 0, "model": "stub",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": input_tokens, "completion_tokens": output_tokens,
                      "total_tokens": input_tokens + output_tokens},
        })

    client = AsyncOpenAI(base_url="http://stub/v1", api_key="none",
                         http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)))
    return Provider(name="local", model="stub-model", client=client)


class StubModel:
    """A model that knows an agent by its system prompt, gives it its answer and remembers its last task."""

    def __init__(self, answer_by_prompt: dict[str, str]) -> None:
        self.answer_by_prompt = answer_by_prompt
        self.task_by_prompt: dict[str, str] = {}

    def answer(self, request_body: dict) -> str:
        """Return the answer for the agent that sent the request."""
        system_message, *_, task_message = request_body["messages"]
        self.task_by_prompt[system_message["content"]] = task_message["content"]
        return self.answer_by_prompt[system_message["content"]]
