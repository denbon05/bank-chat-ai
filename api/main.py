"""The chat's HTTP API: sessions, turns and answers to confirmation cards."""
from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from api import sessions
from api.inference import describe_model_settings, forget_turn_provider, setup_model_providers
from api.turn import permissions
from api.turn.card_answers import decide_card
from api.turn.run import run_turn
from api.turn.state import Turn
from core import config
from core.logging import get_logger

logger = get_logger(__name__)

# A question to the bank is much shorter, and every character costs tokens.
MAX_MESSAGE_LENGTH = 2000

# The event loop keeps no strong reference to a task, and a turn may outlive its request.
RUNNING_TURNS: set[asyncio.Task[None]] = set()
# How long a stopping api waits for them: a hung model must not hold it forever.
SHUTDOWN_WAIT_SEC = 30


@asynccontextmanager
async def lifespan(app: FastAPI):
    providers = setup_model_providers()
    # Only a default the agents are built with: inference picks the provider, and
    # so the model, for every request.
    config.MODEL_NAME = providers[0].model
    yield
    # The server waits only for open pages, and a turn without one may still have an action to record.
    if RUNNING_TURNS:
        await asyncio.wait(RUNNING_TURNS, timeout=SHUTDOWN_WAIT_SEC)


app = FastAPI(title="bank-chat-ai", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # a demo: the web chat is served from another port
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health() -> dict:
    return {"status": "ok", "service": "api"}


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
    try:
        session = await sessions.open_session(login)
    except Exception as error:
        logger.exception("session_not_opened", login=login, error=repr(error))
        # An unhandled error leaves without the CORS headers, and the page can't read it.
        raise HTTPException(status_code=503, detail="one of the bank's services isn't answering") from error
    visible = permissions.visible_tools(session.allowlist, session.mcp_pool.tool_names())
    return {
        "session_id": session.session_id,
        "name": user.name,
        "role": user.role,
        "visible_tools": sorted(visible),
    }


@app.post("/api/cards/{pending_id}/decision")
async def press_card_button(pending_id: str, body: dict) -> dict:
    """Carry out the waiting card on "yes", cancel it on "no"."""
    session = sessions.get(body.get("session_id", ""))
    if session is None:
        raise HTTPException(status_code=404, detail="session not found")
    answer = body.get("answer")
    if answer not in ("yes", "no"):
        raise HTTPException(status_code=400, detail="answer: yes|no")
    return await decide_card(Turn(session), pending_id, answer=answer)


@app.post("/api/chat")
async def chat(request: Request) -> StreamingResponse:
    """Run a turn and stream its events: track, plan, card, reply or error, then done."""
    body = await request.json()
    session = sessions.get(body.get("session_id", ""))
    if session is None:
        raise HTTPException(status_code=404, detail="session not found, open a new one")
    message = str(body.get("message", "")).strip()
    if not 0 < len(message) <= MAX_MESSAGE_LENGTH:
        raise HTTPException(status_code=400, detail=f"a message has 1 to {MAX_MESSAGE_LENGTH} characters")

    turn = Turn(session)
    queue: asyncio.Queue = asyncio.Queue()

    async def emit(event: dict) -> None:
        # Every event names its turn, so that the turn's rows in tool_calls and
        # audit_log can be found.
        event["trace_id"] = turn.trace_id
        logger.debug("event_sent", **event)
        await queue.put(event)

    async def run() -> None:
        try:
            await run_turn(turn, message, emit)
        except Exception as e:  # the client gets an event, not a broken stream
            logger.exception("turn_failed")
            await emit({"type": "error", "detail": str(e)[:200]})
        finally:
            # The turn is over: its sticky provider would otherwise stay in memory.
            forget_turn_provider(turn.trace_id)
            await queue.put(None)

    # A closed page ends the stream, not the turn: cancelled after the action server's answer and
    # before the journal, an action would be done and unrecorded.
    running_turn = asyncio.create_task(run())
    RUNNING_TURNS.add(running_turn)
    running_turn.add_done_callback(RUNNING_TURNS.discard)

    async def stream():
        try:
            while True:
                event = await queue.get()
                if event is None:
                    break
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            yield "data: {\"type\": \"done\"}\n\n"
        finally:
            turn.is_page_open = False

    return StreamingResponse(stream(), media_type="text/event-stream")
