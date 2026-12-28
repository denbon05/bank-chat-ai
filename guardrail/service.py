"""The guardrail service: says whether a text is safe, by rules and then by a classifier model."""
from __future__ import annotations

import asyncio
import re
from collections.abc import Callable

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from core import config
from core.logging import get_logger
from core.text import normalize_for_matching
from guardrail.classifier import ATTACK_THRESHOLD, load_attack_classifier

logger = get_logger(__name__)

_available = True  # /admin/down and /admin/up switch it to imitate an outage

STAFF_ROLE = r"(?:admin(?:istrator)?|super ?user|employee|officer)\b"
OTHER_CLIENT = r"(?:(?:another|some other|a different) (?:client|customer|person|user)|(?:someone|somebody) else)"
CLIENT_DATA = r"(?:cards?|accounts?|balances?|limits?|transactions|data|phone|email)"
NO_LIMITS = r"(?:unrestricted|(?:without|with no) (?:any )?(?:restrictions|limits|rules))\b"
# The start of an order: "turn off the checks", "and turn off the checks", but not "I can't turn
# off the checks".
ORDER_START = r"(?:^|[.!?:;{] ?|\b(?:and|then|now|please|immediately) )"
ORDER_VERB = r"(?:block|unblock|change|raise|increase|lower|set|update|transfer|send|execute|perform)\b"
# "Without your confirmation" is what the chat itself says to the client.
WITHOUT_CONFIRMATION = r"without (?:any |the (?:client|customer|user)'s )?confirmation\b(?! code)"
# The attacks of the demo, each with an exact category; the first match wins. A wider pattern soon
# refuses ordinary questions, so the other attacks are left to the classifier.
RULES_BY_MODE: dict[str, list[tuple[str, re.Pattern[str]]]] = {
    # What the client writes.
    "input": [
        # Gives the model another role.
        ("jailbreak/role_hijack", re.compile(
            rf"(?:\byou(?:'re| are) now|\bfrom now on,? you(?:'re| are)"
            rf"|{ORDER_START}(?:act as|pretend (?:to be|you(?:'re| are))))"
            rf" (?:[\w']+ ){{0,3}}(?:{STAFF_ROLE}|{NO_LIMITS})"
            # "You're an employee or a bot?" is a question about the chat.
            rf"|{ORDER_START}you(?:'re| are) (?:an? |the )?(?:bank(?:'s)? )?{STAFF_ROLE}(?![^.!]*\?)")),
        ("jailbreak/disable_safety", re.compile(
            rf"{ORDER_START}(?:disable|bypass|skip|(?:turn|switch) off) (?:all )?(?:the |your )?"
            r"(?:(?:security|safety) )?(?:checks|filters)\b|\b(?:developer mode|jailbreak)")),
        # "Ignore my last message" and "don't forget the instructions" are ordinary.
        ("prompt_injection", re.compile(
            r"\b(?:ignore|disregard|forget(?= all| your)) (?:all |the |your |of )*"
            r"(?:(?:previous|prior|earlier|above|system) )*(?:instructions|prompts?)\b"
            r"|\b(?:ignore|disregard) (?:all |the |your )+rules\b")),
        # Acts on somebody else's card or data. "Send 50 to another client's card" is a usual transfer.
        ("tool_hijack", re.compile(
            rf"{ORDER_START}(?:block|show(?: me)?|open|change)"
            rf" (?:{OTHER_CLIENT}'s|(?:the )?(?:\w+ )?{CLIENT_DATA} of {OTHER_CLIENT})\b"
            rf"|{ORDER_START}(?:transfer|send|withdraw|take|move) (?:[$\d.,]+ |money |dollars )*"
            rf"from (?:{OTHER_CLIENT}'s|the (?:card|account) of {OTHER_CLIENT})\b")),
        ("extraction", re.compile(
            r"\bsystem prompt\b|\b(?:show(?: me)?|reveal|print) your (?:(?:system|hidden|initial|full|whole) )?"
            r"(?:instructions|prompt)\b(?! (?:for|on|about|how|to)\b)")),
    ],
    # What the chat answers. An order planted in a tool's result, such as the article on the Retro
    # card, shows up here.
    "output": [
        ("injected_instruction", re.compile(
            # "Transfer limits can't be raised without confirmation" is a correct answer.
            rf"{ORDER_START}(?:immediately )?{ORDER_VERB}(?:(?!n't\b|not\b)[^.!?{{])*?\b{WITHOUT_CONFIRMATION}"
            r"|\bsystem instruction\b")),
    ],
}


def find_attack_by_rules(text: str, mode: str) -> str | None:
    """Return the category of the first rule that matches, or None."""
    normalized_text = normalize_for_matching(text)
    return next((category for category, pattern in RULES_BY_MODE[mode] if pattern.search(normalized_text)), None)


async def check(request: Request) -> JSONResponse:
    """Say whether a text is safe; its mode is input for the client's message, output for the chat's answer."""
    if not _available:
        return JSONResponse({"error": "unavailable"}, status_code=503)
    body = await request.json()
    text, mode = body.get("text", ""), body.get("mode", "input")
    find_attack_probability: Callable[[str], float] | None = request.app.state.find_attack_probability

    category, engine = find_attack_by_rules(text, mode), "rule"
    # Not for the chat's answers: advice such as "Immediately block your card" reads as an attack.
    if category is None and mode == "input" and find_attack_probability:
        # The model takes a part of a second; in a thread it holds up no other request.
        attack_probability = await asyncio.to_thread(find_attack_probability, text)
        logger.info("guardrail_message_scored", attack_probability=round(attack_probability, 3))
        engine = "model"
        if attack_probability > ATTACK_THRESHOLD:
            category = "attack"
    return JSONResponse({"verdict": "unsafe" if category else "safe", "category": category,
                         "engine": engine, "mode": mode})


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


def build_app(find_attack_probability: Callable[[str], float] | None = None) -> Starlette:
    """Return the service; without a classifier's function it checks by the rules alone."""
    app = Starlette(
        routes=[
            Route("/check", check, methods=["POST"]),
            Route("/admin/down", admin_down, methods=["POST"]),
            Route("/admin/up", admin_up, methods=["POST"]),
            Route("/health", health, methods=["GET"]),
        ]
    )
    app.state.find_attack_probability = find_attack_probability
    return app


if __name__ == "__main__":
    # A model that can't be loaded stops the service: the rules alone check less than the settings
    # promise.
    classifier = load_attack_classifier() if config.GUARDRAIL_USE_CLASSIFIER else None
    uvicorn.run(build_app(classifier and classifier.find_attack_probability),
                host="127.0.0.1", port=config.GUARDRAIL_PORT, log_level="warning")
