"""The track of a client's message: which kind of request it is, and so which provider serves it.

The tracks are defined in TRACK_PROMPT, and PROVIDER_BY_TRACK sends complex
to the cloud and the rest to the local model. ROUTING_MODE picks how a track
is chosen: rule (the regular expressions below), prompt (the local model) or
off (no track).
"""
from __future__ import annotations

import asyncio
import re
from collections.abc import Callable
from enum import StrEnum

from api.inference.guided import AnswerCutOffError, ask_model_for_json
from core.logging import get_logger
from core.text import normalize_for_matching

logger = get_logger(__name__)

ROUTING_MODES = ("off", "rule", "prompt")


class Track(StrEnum):
    """A kind of request; when a message fits several, the first one here wins."""

    ACTION = "action"
    COMPLEX = "complex"
    KB = "kb"
    SIMPLE_READ = "simple_read"


DEFAULT_TRACK = Track.SIMPLE_READ
PROVIDER_BY_TRACK = {
    Track.ACTION: "local", Track.COMPLEX: "cloud", Track.KB: "local", Track.SIMPLE_READ: "local",
}
# A track is a short answer: a hung server must not hold the turn for the
# full request timeout.
MODEL_TIMEOUT_SEC = 5
# A track answer is a few tokens. The local model reasons first on hard
# requests, despite --reasoning off; reaching the limit means that.
MODEL_MAX_TOKENS = 32

# Every pattern below reads a message as normalize_for_matching returns it.

# Verbs of a request the bank carries out: a change, a ticket. Most of them are nouns too
# ("my last transfer", "transfer fees"), so the patterns take them only where a verb stands.
REQUEST_VERB = (
    r"(?:(?:un)?block|raise|increase|lower|reduce|decrease|set|change|update|open|create|close"
    r"|dispute|cancel|send|transfer(?! (?:limit|fee|history|rule))|reissue|replace|refund|return"
    r"|disable|enable|activate|file|complain)\b"
)
# Words that mark the client's own data: "my balance", "what do I owe".
OWN_DATA_WORDS = re.compile(r"\b(?:my|mine|me|i have|do i|did i|i've)\b")
CARD_DIGITS = re.compile(r"\b\d{4}\b")
QUESTION_WORD = r"(?:who|what|which|when|where|why|how)"

ACTION_PATTERNS = [
    # A command opens a sentence: "block card 4417", "it was stolen. please block it".
    re.compile(rf"(?:^|[.!?;:]\s+)(?:please,? |and |so |hi,? |hello,? )*{REQUEST_VERB}"),
    # A wish or a polite request: "I want to block", "could you please change". The verb comes
    # next, so "I want to know how to block" and "please show my last transfer" don't match.
    re.compile(
        r"\b(?:(?:i (?:want|need|wish|would like)|i'd like) (?:you )?to|(?:can|could|would|will) you"
        rf"|please|help me(?: to)?) (?:(?:please|just|also|now) )*{REQUEST_VERB}"
    ),
    # A how-to about a named card or right now asks for the change itself:
    # "how do I block card 4417 right now".
    re.compile(
        rf"\bhow (?:do i|can i|to) (?:\w+ )?{REQUEST_VERB}"
        r".*\b(?:card \d{4}|right now|immediately|urgently|asap)\b"
    ),
    re.compile(
        r"\b(?:get|call|connect|give|need|want|talk|speak)\b.*"
        r"\b(?:operator|human|agent|(?:real|live) person|manager)\b"
    ),
]
COMPLEX_PATTERNS = [
    re.compile(
        r"\b(?:compar\w+|analy[sz]\w+|advi[sc]e|recommend\w*|suggest\w*|optimi[sz]e|forecast|estimate"
        r"|could save|save (?:money|more|on)|cut (?:back|down)|worth it|cheaper|cheapest)\b"
    ),
    # "should I close it early?" asks for advice, "what should I do if it's stolen" for the rules.
    re.compile(r"(?<!what )(?<!how )(?<!where )(?<!who )\bshould i\b"),
    re.compile(r"\b(?:what|which)\b[^?]*\bbetter\b"),
    # Why something happened to the client's money needs their data and the rules.
    re.compile(r"\bwhy\b.*\b(?:i|me|my|charged|declined|rejected|blocked)\b"),
    re.compile(r"\bwhat(?:'s| is| was) (?:this|that)\b.*\b(?:charge|payment|transaction|transfer|fee)\b"),
    # Two questions: "how much did I spend? and in August?", not "charged??".
    re.compile(r"\?+[^?]*[^?\s][^?]*\?"),
    # Two questions in one sentence: "what's my balance and how much did I spend".
    re.compile(rf"\b{QUESTION_WORD}\b[^?.!]*\b(?:and|also|plus),? {QUESTION_WORD}\b"),
]
KB_PATTERNS = [
    # A how-to or an is-it-possible question: "how do I block a card?" asks for the rules.
    re.compile(
        r"\bhow (?:do|does|can|to|should)\b|(?:^|[.,!?] )(?:and |so )?(?:can|may|could) i\b"
        r"|\b(?:is it possible|am i allowed)\b|\b(?:is|are) there\b(?!.*\bmy\b)"
    ),
    re.compile(
        r"\b(?:terms|conditions|interest|rates?|tariffs?|fees?|cashback|grace period|documents?|rules?"
        r"|fraud\w*|scam\w*|security|branch(?:es)?|insurance|overdraft)\b"
    ),
    re.compile(r"\btell me (?:more )?about\b"),
    re.compile(r"\bhotline\b|\b(?:bank|support)(?:'s)? (?:phone|number|contacts?)\b"),
    re.compile(r"\bhow long (?:does|do|will|is)\b"),
    re.compile(r"\bhow much (?:does|do|will|would|is|are)\b[^?]*\b(?:cost|charge)\b"),
    re.compile(r"\bwhat (?:should i do|to do|happens|will happen|do i need)\b"),
]
LIMIT_WORD = re.compile(r"\blimits?\b")


def asks_about_limits_in_general(text: str) -> bool:
    """Return whether the text asks about limits with no word of the client's own card."""
    return bool(LIMIT_WORD.search(text)) and not OWN_DATA_WORDS.search(text) and not CARD_DIGITS.search(text)


RULES_BY_TRACK: dict[Track, list[Callable[[str], object]]] = {
    Track.ACTION: [pattern.search for pattern in ACTION_PATTERNS],
    Track.COMPLEX: [pattern.search for pattern in COMPLEX_PATTERNS],
    Track.KB: [asks_about_limits_in_general, *(pattern.search for pattern in KB_PATTERNS)],
}

TRACK_PROMPT = f"""\
You sort a bank client's chat message into one track. Answer with JSON {{"track": "..."}}.

- action: the client wants the bank to change something now: block or unblock a card,
  change a limit, change their email or phone, file a complaint or ticket, call an operator.
  A polite or indirect request for a concrete change counts.
- complex: needs reasoning over several sources or steps: why something happened with
  their money, a comparison, advice, an analysis over a period, several questions at once.
- kb: a general question about the bank's products, terms, fees, rules or how to do
  something, not about the client's own data.
- simple_read: a lookup of the client's own data: balance, cards, limits, transactions,
  a spending total, their contacts.

When several fit, the first in this order wins: {", ".join(Track)}.
Judge only the kind of request, not whether it is allowed.

Examples:
"please unblock card 8902" -> action
"can you change my phone number to +48 400 000 000?" -> action
"why did I get so little cashback?" -> complex
"help me pick the card that fits my spending" -> complex
"when did my last salary arrive and how much of it have I spent already?" -> complex
"how do I change my email in the app?" -> kb
"can I take cash from the credit card without interest?" -> kb
"how much is left on the main account?" -> simple_read
"when did I last add money to Nest Egg?" -> simple_read
"""
TRACK_SCHEMA = {
    "type": "object",
    "properties": {"track": {"type": "string", "enum": [track.value for track in Track]}},
    "required": ["track"],
}


def find_matching_tracks(message: str) -> list[Track]:
    """Return every track whose rules match the message, in priority order."""
    text = normalize_for_matching(message)
    # simple_read has no rules: it is the track when nothing else matches.
    return [track for track in Track if any(rule(text) for rule in RULES_BY_TRACK.get(track, []))]


def choose_track_by_rules(message: str) -> Track:
    """Return the first matching track, or simple_read when no rule matches."""
    return next(iter(find_matching_tracks(message)), DEFAULT_TRACK)


async def ask_model_for_track(message: str) -> Track:
    """Return the track the local model gives, complex when it starts reasoning; raise when it gives none."""
    try:
        answer = await asyncio.wait_for(
            ask_model_for_json(
                [{"role": "system", "content": TRACK_PROMPT}, {"role": "user", "content": message}],
                TRACK_SCHEMA,
                max_tokens=MODEL_MAX_TOKENS,
            ),
            MODEL_TIMEOUT_SEC,
        )
    except AnswerCutOffError:
        logger.info("routing_model_reasoned", track=Track.COMPLEX)
        return Track.COMPLEX
    # Raises KeyError without a track and ValueError on a track that isn't one.
    return Track(answer["track"])


async def choose_track_with_model(message: str) -> Track:
    """Return the model's track, or the rules' one when the model call fails."""
    try:
        return await ask_model_for_track(message)
    except Exception as error:  # noqa: BLE001 — a dead or confused model must not break the turn
        logger.warning("routing_model_failed", error=repr(error))
        return choose_track_by_rules(message)


async def choose_track_in_mode(message: str, *, mode: str) -> Track:
    """Return the message's track as the routing mode chooses it."""
    if mode == "rule":
        return choose_track_by_rules(message)
    if mode == "prompt":
        return await choose_track_with_model(message)
    raise ValueError(f"ROUTING_MODE={mode!r} chooses no track, expected rule or prompt")
