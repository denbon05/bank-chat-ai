"""Reads a client's message as an answer to a confirmation card."""
from __future__ import annotations

import re

from core.text import normalize_for_matching

# Phrases count as one word.
WORD_PATTERN = re.compile(r"that's (?:right|correct|it)|right now|of course|go ahead|do it|[\w']+")
YES_WORDS = {
    "yes", "yeah", "yep", "yup", "sure", "confirm", "confirmed", "exactly", "absolutely", "definitely", "proceed",
    "that's right", "that's correct", "of course", "go ahead", "do it",
}
# Words that may come with a yes: "ok, I confirm it, please". "Ok" alone is no yes: it may answer
# the chat's last reply while the card still waits.
YES_FILLER_WORDS = {"i", "i'm", "it", "this", "that's it", "and", "now", "right now", "ok", "okay", "please"}
# So may the card's own command, but no word for a direction or a field: "ok, lower the limit" may
# answer a card that raises it.
COMMAND_WORDS_BY_ACTION = {
    "block_card": {"block", "my", "the", "card"},
    "set_transfer_limit": {"change", "set", "update", "my", "the", "limit"},
    "contacts_update": {"change", "update", "them", "my", "the", "contact", "contacts", "details"},
}
# These agree only as the whole message: "correct the limit" and "block the right card" ask for
# another card.
WHOLE_YES_ANSWERS = {"correct", "right", "yes correct", "yes right"}
# These refuse wherever they stand. Whole words: "know" has "no" in it.
NO_PATTERN = re.compile(
    r"\b(?:no|nope|nah|stop|cancel\w*|never ?mind|changed my mind"
    r"|(?:don't|do not) (?:want|need|confirm|proceed|do|block|change|raise|increase|lower|reduce|set|update))\b"
)
# These refuse when the message has nothing else: "absolutely not", "wrong card", but not
# "I never made that payment, block it".
NO_WORDS = {"not", "don't", "never", "refuse", "wrong"}
NO_FILLER_WORDS = {
    "absolutely", "definitely", "certainly", "of course", "please", "i", "i'd", "rather", "do", "now", "yet",
    "that's", "the", "this", "that", "card", "one",
}
# "My phone doesn't support the app" and "the person who stole it" ask for nobody.
OPERATOR_PATTERN = re.compile(
    r"\b(?:operator|human|representative|manager|specialist|customer support|support (?:agent|team)"
    r"|(?:real|live) (?:person|agent|support)"
    r"|(?:(?:talk|speak|chat) (?:to|with)|need|want|call|contact|(?:get|give) me"
    r"|(?:connect|transfer|put) me (?:through )?(?:to|with))"
    r" (?:(?:an? |the |your )?(?:agent|support)|(?:an? )?person))s?\b"
)


def classify_answer(message: str, *, action: str) -> str:
    """Return what a message says about the live card of an action: yes, no, operator or not_an_answer."""
    message = normalize_for_matching(message)
    # A question is never an answer, even with "yes" in it: the agents take it and the card waits.
    if "?" in message:
        return "not_an_answer"
    # An operator goes first: a request for one cancels the card too.
    if OPERATOR_PATTERN.search(message):
        return "operator"
    # A no goes before a yes: a wrong cancel is cheaper than a wrong execution.
    if NO_PATTERN.search(message):
        return "no"
    words = WORD_PATTERN.findall(message)
    word_set = set(words)
    if word_set & NO_WORDS and word_set <= NO_WORDS | NO_FILLER_WORDS:
        return "no"
    if " ".join(words) in WHOLE_YES_ANSWERS:
        return "yes"
    # Nothing but a yes: "yes, but the other card" asks for something else.
    command_words = COMMAND_WORDS_BY_ACTION.get(action, set())
    if word_set & YES_WORDS and word_set <= YES_WORDS | YES_FILLER_WORDS | command_words:
        return "yes"
    return "not_an_answer"
