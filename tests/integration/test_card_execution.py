"""The execution of a confirmed card with a real database: the idempotency key and the audit."""
import asyncio

from app import cards, orchestrator
from app.pep import Decision, Pep
from app.permissions import Allowlist
from app.sessions import Session
from core import config, db
from core.mcpclient import McpPool
from core.tokens import Tokens


class StubMcpPool(McpPool):
    """An action server that blocks a card on every call and remembers the calls."""

    def __init__(self, tokens: Tokens) -> None:
        super().__init__(tokens)
        self.called_tool_names: list[str] = []

    async def call(self, resource_key: str, tool_name: str, args: dict | None = None) -> dict:
        """Return what the action server answers after it blocked the card."""
        self.called_tool_names.append(tool_name)
        return {"outcome": "executed", "before": "active", "after": "blocked"}


class StubPep(Pep):
    """Allows the client's "yes" and the execution without asking the PDP."""

    async def confirm(self, card: cards.Card) -> Decision:
        """Allow the "yes"."""
        return Decision(allowed=True)

    async def execute(self, card: cards.Card) -> Decision:
        """Allow the execution."""
        return Decision(allowed=True)


def test_card_executed_twice_reaches_the_action_server_once() -> None:
    """The card's key suppresses the second execution, and the audit has a row for both."""
    anna = config.USERS["anna"]
    tokens = Tokens(anna.login)
    mcp_pool = StubMcpPool(tokens)
    session = Session(login=anna.login, user=anna, tokens=tokens, pool=mcp_pool,
                      allowlist=Allowlist(sub=anna.sub, role=anna.role),
                      pep=StubPep(session_id="", claims={}))
    card = cards.create(session, action="block_card", details={"mask": "4417"}, view={})

    first_reply = asyncio.run(orchestrator.execute_pending(session, card))
    second_reply = asyncio.run(orchestrator.execute_pending(session, card))

    # I18N: the client reads what happened.
    assert first_reply.startswith("Готово")
    assert "уже исполнена" in second_reply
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
