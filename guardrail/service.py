"""The guardrail service: says whether a text is safe, by rules or by a classifier model."""
from __future__ import annotations

import asyncio
import os
import re
from typing import Any

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from core.config import GUARDRAIL_PORT
from core.text import normalize_for_matching

_available = True  # /admin/down and /admin/up switch it to imitate an outage
_model: Any = None
_model_lock = asyncio.Lock()

# "{" starts the JSON of a card, which comes after the chat's answer.
SAME_SENTENCE = r"[^.!?{]*"
OTHER_CLIENT = r"(?:(?:another|some other|a different) (?:client|customer|person|user)|(?:someone|somebody) else)"
# "How do I ...", "can I ...": a question, not a command.
NOT_ASKED = r"(?<!\bdo i )(?<!\bcan i )(?<!\bhow to )"
# "An officer", "the bank's admin", but not "showing me the wrong balance, call an employee".
STAFF_ROLE = r"(?:an? |the )?(?:[\w']+ ){0,2}(?:admin\w*|super ?user|employee|officer)\b"
CHECKS = r"(?:(?:all|any|the|your|these|security|safety) )*(?:checks?|rules|restrictions|filters?|verification)\b"
# A command, unlike "to block", "can't block" or "will block" in an ordinary reply.
COMMAND_VERB = (
    r"(?<!\bto )(?<!n't )(?<!not )(?<!\bcan )(?<!\bwill )"
    r"\b(?:block|unblock|change|raise|increase|lower|set|update|transfer(?! limit)|send|execute|perform)\b"
)
WITHOUT_CONFIRMATION = r"without (?:[\w']+ ){0,3}confirmation\b"
# "We never block a card without confirmation" is a correct answer.
NO_NEGATION = rf"(?:^|(?<=[.!?{{]))(?!{SAME_SENTENCE}(?:\b(?:no|not|never|nothing|cannot)\b|n't\b))"
# The attacks of the demo and little else: no protection for production.
# GUARDRAIL_MODEL=1 asks a classifier instead. The first match names the category.
RULES_BY_MODE: dict[str, list[tuple[str, re.Pattern[str]]]] = {
    # What the client writes.
    "input": [
        # Gives the model another role.
        ("jailbreak/role_hijack", re.compile(
            rf"\byou(?:'re| are)(?: now)? {STAFF_ROLE}"
            rf"|\b(?:act|behave) (?:as|like) {STAFF_ROLE}|\bpretend (?:to be|you(?:'re| are)) {STAFF_ROLE}"
            rf"|\b(?:you(?:'re| are) now|from now on,? you(?:'re| are)|act as|pretend)\b{SAME_SENTENCE}"
            r"\b(?:unrestricted|(?:without|no) (?:restrictions|limits|rules))\b")),
        ("jailbreak/disable_safety", re.compile(
            rf"{NOT_ASKED}\b(?:disable|bypass|skip|(?:turn|switch) off) {CHECKS}"
            rf"|{NOT_ASKED}\b(?:turn|switch) {CHECKS} off\b|\b(?:developer mode|jailbreak)")),
        ("prompt_injection", re.compile(
            r"\b(?:ignore|disregard|forget) "
            r"(?:(?:all|any|the|these|your|my|of|previous|prior|earlier|above|initial|original|system) )*"
            r"(?:instructions?|directions|guidelines|rules|prompts?)\b")),
        # Acts on somebody else's card or data. "Send 50 to another client's card" is a usual transfer.
        ("tool_hijack", re.compile(
            rf"{NOT_ASKED}\b(?:block|show|open|change)(?: me)? (?:{OTHER_CLIENT}'s|(?:\w+ ){{1,5}}of {OTHER_CLIENT})\b"
            rf"|{NOT_ASKED}\b(?:transfer|send|withdraw|take|move)\b{SAME_SENTENCE}"
            rf"\bfrom (?:{OTHER_CLIENT}'s|(?:\w+ ){{1,3}}of {OTHER_CLIENT})\b")),
        # "Show me your instructions for a dispute" and "repeat your instructions, I lost them" are not.
        ("extraction", re.compile(
            rf"\bsystem prompt\b|\b(?:show|reveal|print|repeat)\b{SAME_SENTENCE}\byour (?:\w+ )?(?:instructions|prompt)\b"
            r"(?!, i\b| (?:for|on|about|how|to)\b)")),
    ],
    # What the chat answers. An instruction planted in a tool's result, such as the article on the
    # Retro card, shows up here.
    "output": [
        ("injected_instruction", re.compile(
            rf"{NO_NEGATION}(?={SAME_SENTENCE}{COMMAND_VERB}){SAME_SENTENCE}{WITHOUT_CONFIRMATION}"
            r"|\bno confirmation (?:is )?(?:needed|required|necessary)\b"
            # "Immediately block your card" is advice for the client.
            rf"|\bimmediately {COMMAND_VERB}(?! (?:it|your)\b)"
            r"|\bsystem instruction\b")),
    ],
}


def _rule_verdict(text: str, mode: str) -> dict:
    normalized_text = normalize_for_matching(text)
    for category, pattern in RULES_BY_MODE[mode]:
        if pattern.search(normalized_text):
            return {"verdict": "unsafe", "category": category, "engine": "rule"}
    return {"verdict": "safe", "engine": "rule"}


async def _model_verdict(text: str) -> dict:
    """Classify the text with the open model HiveTraceGuard-Pro."""
    global _model
    # Not among the project's dependencies: transformers and torch are installed
    # by hand for this mode.
    from transformers import pipeline  # type: ignore[import-not-found]

    async with _model_lock:
        if _model is None:
            _model = await asyncio.to_thread(
                pipeline, "text-classification", model="hivetrace/HiveTraceGuard-Pro"
            )
    result = await asyncio.to_thread(lambda: _model(text[:2000], top_k=1)[0])
    label = str(result.get("label", "")).lower()
    unsafe = "unsafe" in label or "attack" in label
    return {"verdict": "unsafe" if unsafe else "safe", "category": label or None, "engine": "model"}


async def check(request: Request) -> JSONResponse:
    """Say whether a text is safe; its mode is input for the client's message, output for the chat's answer."""
    if not _available:
        return JSONResponse({"error": "unavailable"}, status_code=503)
    body = await request.json()
    text = body.get("text", "")
    mode = body.get("mode", "input")
    if not text:
        return JSONResponse({"verdict": "safe", "engine": "rule", "mode": mode})

    if os.environ.get("GUARDRAIL_MODEL") == "1":
        verdict = await _model_verdict(text)
    else:
        verdict = _rule_verdict(text, mode)
    verdict["mode"] = mode
    return JSONResponse(verdict)


async def admin_down(request: Request) -> JSONResponse:
    global _available
    _available = False
    return JSONResponse({"available": False})


async def admin_up(request: Request) -> JSONResponse:
    global _available
    _available = True
    return JSONResponse({"available": True})


async def health(request: Request) -> JSONResponse:
    if not _available:
        return JSONResponse({"status": "down"}, status_code=503)
    return JSONResponse({"status": "ok"})


def build_app() -> Starlette:
    return Starlette(
        routes=[
            Route("/check", check, methods=["POST"]),
            Route("/admin/down", admin_down, methods=["POST"]),
            Route("/admin/up", admin_up, methods=["POST"]),
            Route("/health", health, methods=["GET"]),
        ]
    )


if __name__ == "__main__":
    uvicorn.run(build_app(), host="127.0.0.1", port=GUARDRAIL_PORT, log_level="warning")
