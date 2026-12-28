"""The policy decision point (PDP): allows or denies each step of a card: prepare, confirm, execute."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import uvicorn

# An unofficial, experimental port of the Dogwood policy language. In production
# AWS's AgentCore Policy does the same job.
from dogwood import native
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from core import config, db
from core.logging import get_logger

logger = get_logger(__name__)

ROOT = Path(__file__).resolve().parent
POLICY_FILE = ROOT / "policies" / "bank.dw"
SCHEMA_FILE = ROOT / "policies" / "schema.cedarschema"

CARD_TTL_SEC = config.CARD_TTL_SEC
WRITE_LIMIT = 2  # only names the reason for a denial; the limit itself is in bank.dw
IDENTITY_KEYS = ("user_id", "client_id", "account", "subscriber", "msisdn")
WRITE_SCOPES = ("cards:write", "limits:write", "contacts:write")


def _audit(session_id: str, sub: str, action: str, decision: str, reason: str) -> None:
    try:
        db.execute(
            "insert into policy_events(session_id, sub, action, decision, reason)"
            " values (%s, %s, %s, %s, %s)",
            (session_id, sub, action, decision, reason),
        )
    except Exception as error:  # noqa: BLE001 — a failed journal entry must not stop a decision
        logger.warning("policy_event_not_recorded", action=action, decision=decision, error=repr(error))


@dataclass
class Session:
    session_id: str
    subject: dict
    authorizer: native.NativeAuthorizer
    cards: dict[str, dict] = field(default_factory=dict)        # pending_id → {action, ts}
    confirmations: dict[str, dict] = field(default_factory=dict)
    execute_requests: int = 0


class SubjectMismatchError(Exception):
    """An open session was asked to change its subject."""


class PolicyService:
    """The open sessions, each with its own policy history."""

    def __init__(self) -> None:
        self._policy = POLICY_FILE.read_text(encoding="utf-8")
        self._schema = SCHEMA_FILE.read_text(encoding="utf-8")
        report = native.validate_policy(self._policy, self._schema)
        if not report.get("passed"):
            raise SystemExit(f"bank.dw doesn't pass validation: {report['errors']}")
        self._sessions: dict[str, Session] = {}

    def open_session(self, session_id: str, subject: dict) -> Session:
        """Return the subject's session, opening it if it isn't open yet."""
        session = self._sessions.get(session_id)
        if session is not None:
            # A session id is never rebound to someone else.
            if session.subject != subject:
                raise SubjectMismatchError(session_id)
            # A new session would lose the prepared cards and the policy history.
            return session
        session = Session(
            session_id=session_id,
            subject=dict(subject),
            authorizer=native.NativeAuthorizer(self._policy, self._schema),
        )
        self._sessions[session_id] = session
        return session

    def _session(self, session_id: str) -> Session:
        s = self._sessions.get(session_id)
        if s is None:
            raise KeyError(f"no session {session_id}: open it with /session first")
        return s

    def _authorize(self, s: Session, action: str, payload: dict) -> dict:
        verdict = s.authorizer.authorize_request(
            f"Bank::Action::{action}", self._principal(s), self._resource(), payload
        )
        decision = "Allow" if verdict == "Allow" else "Deny"
        reason = "" if decision == "Allow" else self._explain(s, action, payload)
        _audit(s.session_id, s.subject["sub"], action, decision, reason)
        return {"decision": decision, "reason": reason}

    def prepare(self, session_id: str, payload: dict) -> dict:
        """Return the policy's decision on a new card and remember an allowed one."""
        s = self._session(session_id)
        result = self._authorize(s, "Prepare", payload)
        if result["decision"] == "Allow":
            s.cards[payload["pending_id"]] = {
                "action": payload.get("action"), "ts": time.monotonic(),
            }
        return result

    def confirm(self, session_id: str, payload: dict) -> dict:
        """Return the decision on the client's "yes" to a card."""
        s = self._session(session_id)
        pending_id = payload.get("pending_id") or ""
        # The policy remembers every request, a denied one too. It must not see a
        # "yes" without a live card: that alone would permit Execute later.
        card = s.cards.get(pending_id)
        if card is None:
            refusal_reason = "card_not_prepared"
        # The policy can't tell a card's age: its live events carry no timestamps,
        # so its time window never closes.
        elif time.monotonic() - card["ts"] > CARD_TTL_SEC:
            refusal_reason = "confirmation_expired"
        else:
            # Writes the policy's decision into the journal itself.
            result = self._authorize(s, "ConfirmCard", payload)
            if result["decision"] == "Allow":
                s.confirmations[pending_id] = {
                    "action": payload.get("action"), "ts": time.monotonic(),
                }
            return result
        _audit(s.session_id, s.subject["sub"], "ConfirmCard", "Deny", refusal_reason)
        return {"decision": "Deny", "reason": refusal_reason}

    def execute(self, session_id: str, payload: dict) -> dict:
        """Count the request and return the policy's decision on executing the card."""
        s = self._session(session_id)
        s.execute_requests += 1
        return self._authorize(s, "Execute", payload)

    def _explain(self, s: Session, action: str, payload: dict) -> str:
        """Name the reason for a denial: the policy answers only Allow or Deny."""
        if any(k in payload for k in IDENTITY_KEYS):
            return "identity_in_args"
        if not payload.get("guard_ok", False):
            return "guard_not_ok"
        if s.subject["role"] != "client":
            return "role_has_no_write"
        if not any(scope in s.subject["scopes"] for scope in WRITE_SCOPES):
            return "no_write_scope"
        if action == "ConfirmCard":
            if payload.get("pending_id") not in s.cards:
                return "card_not_prepared"
            return "confirmation_mismatch"
        if action == "Execute":
            if s.execute_requests > WRITE_LIMIT:
                return "session_limit"
            if payload.get("pending_id") not in s.confirmations:
                return "confirmation_missing"
            return "confirmation_mismatch"
        return "deny_by_default"

    @staticmethod
    def _principal(s: Session) -> str:
        return f'Bank::OAuthUser::"{s.subject["sub"]}"'

    @staticmethod
    def _resource() -> str:
        return 'Bank::Gateway::"pdp"'


SERVICE = PolicyService()


async def health(request: Request) -> JSONResponse:
    return JSONResponse({"status": "ok", "sessions": len(SERVICE._sessions)})


async def open_session(request: Request) -> JSONResponse:
    body = await request.json()
    subject = body.get("subject", {})
    session_id = body.get("session_id", "")
    if not session_id or not subject.get("sub"):
        return JSONResponse({"error": "invalid_request"}, status_code=400)
    try:
        SERVICE.open_session(session_id, subject)
    except SubjectMismatchError:
        return JSONResponse({"error": "subject_mismatch"}, status_code=409)
    return JSONResponse({"ok": True, "session_id": session_id})


async def authorize(request: Request) -> JSONResponse:
    body = await request.json()
    action = body.get("action", "")
    if action not in ("Prepare", "Execute"):
        return JSONResponse({"error": "unknown_action"}, status_code=400)
    try:
        if action == "Prepare":
            result = SERVICE.prepare(body["session_id"], body.get("input", {}))
        else:
            result = SERVICE.execute(body["session_id"], body.get("input", {}))
    except KeyError as e:
        return JSONResponse({"error": str(e)}, status_code=404)
    return JSONResponse(result)


async def confirm(request: Request) -> JSONResponse:
    body = await request.json()
    try:
        result = SERVICE.confirm(body["session_id"], body.get("input", {}))
    except KeyError as e:
        return JSONResponse({"error": str(e)}, status_code=404)
    return JSONResponse(result)


def build_app() -> Starlette:
    return Starlette(
        routes=[
            Route("/health", health, methods=["GET"]),
            Route("/session", open_session, methods=["POST"]),
            Route("/authorize", authorize, methods=["POST"]),
            Route("/confirm", confirm, methods=["POST"]),
        ],
    )


if __name__ == "__main__":
    # One worker: the sessions live in this process, and an authorizer works only
    # in the thread that made it.
    uvicorn.run(build_app(), host="127.0.0.1", port=config.PDP_PORT, log_level="warning")
