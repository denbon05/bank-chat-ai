"""Stand-ins for the servers the integration tests don't start: the action server, the PDP, a model."""
import httpx2
from openai import AsyncOpenAI

from app.cards import Card
from app.pep import Decision, Pep
from app.permissions import Allowlist
from app.sessions import Session
from core import config
from core.mcpclient import McpPool
from core.tokens import Tokens
from inference.providers import Provider

ANNA = config.USERS["anna-client"]
ALLOWED = Decision(allowed=True)


class StubMcpPool(McpPool):
    """An action server that blocks a card on every call and remembers the calls."""

    def __init__(self) -> None:
        super().__init__(Tokens(ANNA.login), resource_keys=())
        self.called_tool_names: list[str] = []

    async def call(self, resource_key: str, tool_name: str, args: dict | None = None) -> dict:
        """Return what the action server answers after it blocked the card."""
        self.called_tool_names.append(tool_name)
        return {"outcome": "executed", "before": "active", "after": "blocked"}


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
