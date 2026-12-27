"""The chat's HTTP API: sessions, turns and answers to confirmation cards."""
from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from app import orchestrator, permissions, sessions
from core import config
from core.logging import get_logger
from inference import describe_model_settings, forget_turn_provider, setup_model_providers

logger = get_logger(__name__)

# The guardrail's classifier reads up to 8,192 tokens, and in a rare script a character takes four.
MAX_MESSAGE_LENGTH = 2000


@asynccontextmanager
async def lifespan(app: FastAPI):
    providers = setup_model_providers()
    # Only a default the agents are built with: inference picks the provider, and
    # so the model, for every request.
    config.MODEL_NAME = providers[0].model
    yield


app = FastAPI(title="bank-chat-ai", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # a demo: the web chat is served from another port
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health() -> dict:
    return {"status": "ok", "service": "backend"}


@app.get("/api/settings")
async def get_model_settings() -> dict:
    """Return which models answer the turns and how a turn's model is chosen."""
    return describe_model_settings()


@app.post("/api/session")
async def create_session(body: dict) -> dict:
    login = body.get("user", "")
    user = config.USERS.get(login)
    if user is None:
        raise HTTPException(status_code=400, detail=f"unknown user: {login}")
    session = await sessions.open_session(login)
    visible = permissions.visible_tools(session.allowlist, session.pool.tool_names())
    return {
        "session_id": session.session_id,
        "name": user.name,
        "role": user.role,
        "visible_tools": sorted(visible),
    }


@app.post("/api/cards/{pending_id}/decision")
async def decide_card(pending_id: str, body: dict) -> dict:
    """Carry out the waiting card on "yes", cancel it on "no"."""
    from app import cards

    session = sessions.get(body.get("session_id", ""))
    if session is None:
        raise HTTPException(status_code=404, detail="session not found")
    answer = body.get("answer")
    if answer not in ("yes", "no"):
        raise HTTPException(status_code=400, detail="answer: yes|no")
    # Checked like a typed answer: the word is safe, but while the guardrail is down no action
    # passes. Before the card is read: the client may cancel it while the check runs.
    await orchestrator.check_input(session, answer)
    card = cards.active(session)
    if card is None or card.pending_id != pending_id:
        return {"outcome": "no_card", "text": "I can't find that confirmation, or it has expired. Please ask me again."}
    if answer == "yes":
        return {"outcome": "confirmed", "text": await orchestrator.execute_pending(session, card)}
    cards.settle(session, card, "rejected")
    return {"outcome": "rejected", "text": cards.CANCELED_REPLY}


@app.post("/api/chat")
async def chat(request: Request) -> StreamingResponse:
    """Run a turn and stream its events: plan, card, reply or error, then done."""
    body = await request.json()
    session = sessions.get(body.get("session_id", ""))
    if session is None:
        raise HTTPException(status_code=404, detail="session not found, open a new one")
    message = str(body.get("message", "")).strip()
    if not 0 < len(message) <= MAX_MESSAGE_LENGTH:
        raise HTTPException(status_code=400, detail=f"a message has 1 to {MAX_MESSAGE_LENGTH} characters")

    queue: asyncio.Queue = asyncio.Queue()

    async def emit(event: dict) -> None:
        # Every event names its turn, so that the turn's rows in tool_calls and
        # audit_log can be found.
        event["trace_id"] = session.trace_id
        logger.debug("event_sent", **event)
        await queue.put(event)

    async def run() -> None:
        try:
            await orchestrator.run_turn(session, message, emit)
        except Exception as e:  # the client gets an event, not a broken stream
            logger.exception("turn_failed")
            await emit({"type": "error", "detail": str(e)[:200]})
        finally:
            # The turn is over: its sticky provider would otherwise stay in memory.
            forget_turn_provider(session.trace_id)
            await queue.put(None)

    task = asyncio.create_task(run())

    async def stream():
        try:
            while True:
                event = await queue.get()
                if event is None:
                    break
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            yield "data: {\"type\": \"done\"}\n\n"
        finally:
            task.cancel()

    return StreamingResponse(stream(), media_type="text/event-stream")
