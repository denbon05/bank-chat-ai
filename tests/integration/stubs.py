"""Stand-ins for the servers the integration tests don't start: the action server, the PDP, a model."""
import httpx2
from mcp.types import Tool
from openai import AsyncOpenAI

from api.adapters.mcpclient import McpPool
from api.adapters.pep import Decision, Pep
from api.adapters.tokens import Tokens
from api.inference.providers import Provider
from api.sessions import Session
from api.turn.cards import Card
from api.turn.permissions import Allowlist
from core import config

ANNA = config.USERS["anna-client"]
ALLOWED = Decision(allowed=True)
CARD_BLOCKED = {"outcome": "executed", "before": "active", "after": "blocked"}
# What the pool makes of a tool that crashed on its server.
TOOL_FAILED = {"error": "tool_failed", "detail": "Error executing tool"}
FIND_TRANSACTIONS = Tool(name="find_transactions", input_schema={
    "type": "object", "properties": {"period": {"type": "string", "default": ""}}})


class StubMcpPool(McpPool):
    """Servers that give one answer to every call, a blocked card by default, and remember the calls."""

    def __init__(self, answer: dict = CARD_BLOCKED) -> None:
        super().__init__(Tokens(ANNA.login), resource_keys=())
        self._tools["find_transactions"] = ("transactions", FIND_TRANSACTIONS)
        self.answer = answer
        self.called_tool_names: list[str] = []

    async def call(self, resource_key: str, tool_name: str, args: dict | None = None) -> dict:
        """Return the answer."""
        self.called_tool_names.append(tool_name)
        return self.answer


class StubPep(Pep):
    """Gives one decision about the client's "yes" and allows the execution, without the PDP."""

    def __init__(self, confirm_decision: Decision = ALLOWED) -> None:
        super().__init__(session_id="", claims={})
        self.confirm_decision = confirm_decision

    async def confirm(self, card: Card) -> Decision:
        """Return the given decision about the "yes"."""
        return self.confirm_decision

    async def execute(self, card: Card) -> Decision:
        """Allow the execution."""
        return ALLOWED


def build_session(*, mcp_pool: McpPool | None = None, pep: Pep | None = None) -> Session:
    """Return Anna's chat session, with stubs for the servers it isn't given."""
    mcp_pool = mcp_pool or StubMcpPool()
    return Session(login=ANNA.login, user=ANNA, tokens=mcp_pool.tokens, pool=mcp_pool,
                   allowlist=Allowlist(sub=ANNA.sub, role=ANNA.role), pep=pep or StubPep())


def build_stub_provider(content: str, *, input_tokens: int = 1, output_tokens: int = 1) -> Provider:
    """Return a provider whose server answers every request with the content and the token counts."""
    completion = {
        "id": "1", "object": "chat.completion", "created": 0, "model": "stub",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": input_tokens, "completion_tokens": output_tokens,
                  "total_tokens": input_tokens + output_tokens},
    }
    transport = httpx2.MockTransport(lambda request: httpx2.Response(200, json=completion))
    client = AsyncOpenAI(base_url="http://stub/v1", api_key="none",
                         http_client=httpx2.AsyncClient(transport=transport))
    return Provider(name="local", model="stub-model", client=client)
