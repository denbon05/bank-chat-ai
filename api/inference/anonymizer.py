"""Masks personal data in requests to the cloud and restores it in the answers.

A request to the cloud carries placeholders instead of the client's data, and
the answer gets the values back before a tool runs or the client reads it:

    client      "Change my email to anna.new@example.com"
    cloud sees  "Change my email to [EMAIL_1]"
    cloud calls prepare_contacts_update(email="[EMAIL_1]")
    tool gets   email="anna.new@example.com"

This is pseudonymization: the placeholder stands for a value that only this
process can look up, and only while the request runs. A full card number is cut
to its last four digits instead and stays so: the action tools need nothing else.
"""
from __future__ import annotations

import os
import re
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, cast

import httpx2
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletion

from core.logging import get_logger, shorten_for_log
from mock_bank import store

logger = get_logger(__name__)

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# One character between the groups of an account or a card. A number copied from a document may
# have non-breaking spaces.
GROUP_SEPARATOR = r"[ \u00a0.\-]"
# A word of four letters after an IBAN is not its last group.
IBAN_GROUP = rf"{GROUP_SEPARATOR}?(?![A-Z]{{4}}\b)[A-Z\d]{{4}}"
# A Polish account is 26 digits in one of two splits, with or without PL: an amount or a date
# before it is not its beginning. The IBAN of another country has 15 characters or more, with
# letters too: a booking number is shorter.
# Before CARD_NUMBER: 16 digits of an account would read as a card.
ACCOUNT_NUMBER = re.compile(
    rf"\b(?:(?:PL{GROUP_SEPARATOR}?)?(?:\d\d(?:{GROUP_SEPARATOR}?\d{{4}}){{6}}"
    rf"|\d{{4}}(?:{GROUP_SEPARATOR}?\d{{4}}){{5}}{GROUP_SEPARATOR}?\d\d)"
    rf"|[A-Z]{{2}}\d\d{GROUP_SEPARATOR}?[A-Z\d]{{4}}{IBAN_GROUP}"
    rf"(?:{GROUP_SEPARATOR}?\d[A-Z\d]{{2}}|(?:{IBAN_GROUP}){{1,5}}(?:{GROUP_SEPARATOR}?\d[A-Z\d]{{0,2}})?))\b",
    re.IGNORECASE,
)
# Four groups of four, with the same separator or none.
CARD_NUMBER = re.compile(rf"\b\d{{4}}({GROUP_SEPARATOR}?)\d{{4}}\1\d{{4}}\1\d{{4}}\b")
# Long dashes come from documents too. A dot counts only between two digits: elsewhere it ends a
# sentence.
PHONE_SEPARATOR = r"(?:[ \u00a0()/\-\u2010-\u2014]|(?<=\d)\.(?=\d))"
DATE = r"(?:\d{4}-\d\d-\d\d|[0-3]?\d[./][0-3]?\d[./](?:20)?\d\d)(?![./]?\d)"
# With a country code any split is a phone: +44 20 7946 0958, 0049 30 123456, +1 202.555.0143.
# A Polish number has nine digits after the code, another one ends before a date: a longer match
# would take the amount that follows, or "+7200.00 2026-09-01".
PHONE_WITH_COUNTRY_CODE = re.compile(
    rf"(?:\+|(?<![\w.,])00){PHONE_SEPARATOR}*(?:48(?:{PHONE_SEPARATOR}*\d){{9}}"
    rf"|(?!48)[1-9](?:(?:(?![ \u00a0]{PHONE_SEPARATOR}*{DATE}){PHONE_SEPARATOR})*\d){{7,14}})(?!\d)"
)
LANDLINE_SEPARATOR = r"[ \u00a0()\-\u2010-\u2014]"
# A Polish number without the plus, in the ways people split it. Two phones or an amount next to
# the phone make a longer row of threes, masked as one. The other splits are strict, because
# "200.00 10.10.2026", "25 000 1500" and "12 500 2026" are amounts and dates.
POLISH_PHONE = re.compile(
    rf"(?<!\d)(?:48{PHONE_SEPARATOR}*)?(?:"
    rf"\d{{3}}(?:{PHONE_SEPARATOR}*\d{{3}}){{2,}}"  # 400 111 222
    rf"|\d{{3}}({PHONE_SEPARATOR})\d\d\1\d\d\1\d\d"  # 400 11 12 22
    rf"|\d\d{PHONE_SEPARATOR}+(?!000)\d{{3}}(?:"  # 22 123 45 67, (22) 123-4567, 22 1234567, 22.123.45.67
    rf"(?!{LANDLINE_SEPARATOR}+20\d\d){LANDLINE_SEPARATOR}*\d\d{LANDLINE_SEPARATOR}*\d\d|\.\d\d\.\d\d)"
    r")(?!\d)"
)
# A name and an initial, as in the mock transactions: "transfer to John K.".
NAME_WITH_INITIAL = re.compile(r"\b[A-ZĆŁŚŹŻ][a-ząćęłńóśźż]+ [A-ZĆŁŚŹŻ]\.")


def is_masking_on() -> bool:
    """Return whether requests to the cloud are masked: always, unless ANONYMIZE_CLOUD=0."""
    return os.environ.get("ANONYMIZE_CLOUD", "1") != "0"


def build_client_name_pattern(client_names: list[str]) -> re.Pattern[str] | None:
    """Return a pattern that finds the names as whole words, or None without names."""
    if not client_names:
        # An empty alternation would match everywhere.
        return None
    return re.compile(rf"\b(?:{'|'.join(re.escape(name) for name in client_names)})\b", re.IGNORECASE)


class Pseudonymizer:
    """Swaps one request's personal data for placeholders and puts it back."""

    def __init__(self, client_names: list[str]) -> None:
        self.value_by_placeholder: dict[str, str] = {}
        self.client_name_pattern = build_client_name_pattern(client_names)

    def mask_text(self, text: str) -> str:
        """Return the text with placeholders for personal data and a full card number cut to •NNNN."""
        text = EMAIL.sub(self.build_placeholder_replacer("EMAIL"), text)
        text = ACCOUNT_NUMBER.sub(self.build_placeholder_replacer("ACCOUNT"), text)
        # PCI DSS requirement 3.4.1: a card number on display shows at most its
        # first and last digits. We keep the last four, which the tools take.
        text = CARD_NUMBER.sub(lambda match: "•" + match.group()[-4:], text)
        for phone_pattern in (PHONE_WITH_COUNTRY_CODE, POLISH_PHONE):
            text = phone_pattern.sub(self.build_placeholder_replacer("PHONE"), text)
        # POST-QA: other people's names without an initial ("Jan Kowalski", a bare "John")
        # leak; add a NER model (Presidio with spaCy en_core_web_sm).
        for name_pattern in (NAME_WITH_INITIAL, self.client_name_pattern):
            if name_pattern:
                text = name_pattern.sub(self.build_placeholder_replacer("NAME"), text)
        return text

    def build_placeholder_replacer(self, kind: str) -> Callable[[re.Match[str]], str]:
        """Return a re.sub replacer that gives each value of the kind its placeholder."""

        def replace_with_placeholder(match: re.Match[str]) -> str:
            value = match.group()
            for placeholder, known_value in self.value_by_placeholder.items():
                if known_value == value:
                    return placeholder
            count = sum(placeholder.startswith(f"[{kind}_") for placeholder in self.value_by_placeholder)
            placeholder = f"[{kind}_{count + 1}]"
            self.value_by_placeholder[placeholder] = value
            return placeholder

        return replace_with_placeholder

    def mask_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Return copies of chat messages with their text and tool-call arguments masked."""
        masked_messages = []
        for message in messages:
            masked_message = dict(message)
            content = message.get("content")
            if isinstance(content, str):
                masked_message["content"] = self.mask_text(content)
            elif isinstance(content, list):
                masked_message["content"] = [
                    {**part, "text": self.mask_text(part["text"])} if "text" in part else part
                    for part in content
                ]
            if message.get("tool_calls"):
                masked_message["tool_calls"] = [
                    {**call, "function": {**call["function"],
                                          "arguments": self.mask_text(call["function"]["arguments"])}}
                    for call in message["tool_calls"]
                ]
            masked_messages.append(masked_message)
        return masked_messages

    def restore(self, text: str) -> str:
        """Return the text with the request's placeholders replaced by their values."""
        # The brackets keep [NAME_1] from matching inside [NAME_11]. The values
        # have no quotes or backslashes, so tool-call JSON stays valid.
        for placeholder, value in self.value_by_placeholder.items():
            text = text.replace(placeholder, value)
        return text


class MaskedAsyncOpenAI:
    """An AsyncOpenAI client whose chat completions send placeholders and answer with values."""

    def __init__(
        self,
        client: AsyncOpenAI,
        *,
        # POST-QA: mask the session client's own values instead: the api shouldn't read the bank's tables.
        load_client_names: Callable[[], list[str]] = store.clients_all_names,
    ) -> None:
        self.wrapped_client = client
        self.load_client_names = load_client_names
        # The Agents SDK sends every request through client.chat.completions.create.
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create_masked_completion))

    # Only what the Agents SDK reads is passed on. Any other attribute fails: a
    # request past chat.completions, such as client.responses, would leave unmasked.
    @property
    def base_url(self) -> httpx2.URL:
        """The wrapped client's address: the SDK and the degrade checks read it."""
        return self.wrapped_client.base_url

    def with_options(self, **options: Any) -> MaskedAsyncOpenAI:
        """Return a masked client with other options; the SDK uses it to turn off retries."""
        return MaskedAsyncOpenAI(
            self.wrapped_client.with_options(**options), load_client_names=self.load_client_names
        )

    async def create_masked_completion(self, **request: Any) -> ChatCompletion:
        """Send the request with placeholders; return the answer with the values back."""
        # Names are read for every request, so a new client is masked at once.
        pseudonymizer = Pseudonymizer(self.load_client_names())
        request["messages"] = pseudonymizer.mask_messages(request["messages"])
        logger.info("cloud_request_masked", placeholders=list(pseudonymizer.value_by_placeholder))
        if os.environ.get("ANONYMIZE_LOG") == "1":
            for masked_message in request["messages"]:
                logger.info("cloud_message_masked", message=shorten_for_log(masked_message))
        # The app never streams (FailoverModel), so the answer is a whole completion.
        completion = cast(
            "ChatCompletion", await self.wrapped_client.chat.completions.create(**request)
        )
        for choice in completion.choices:
            if choice.message.content:
                choice.message.content = pseudonymizer.restore(choice.message.content)
            for tool_call in choice.message.tool_calls or []:
                if tool_call.type == "function":
                    tool_call.function.arguments = pseudonymizer.restore(tool_call.function.arguments)
        return completion
