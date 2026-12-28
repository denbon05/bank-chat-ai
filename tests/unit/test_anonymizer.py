"""What gets masked, and the masked cloud client in an agent run with a stub HTTP server."""
import asyncio
import json
from collections.abc import Iterator

import httpx2
import pytest
from agents import Agent, function_tool
from openai import AsyncOpenAI

from actions.contracts import normalize_phone
from api.inference import providers
from api.inference.anonymizer import MaskedAsyncOpenAI, Pseudonymizer

CLIENT_MESSAGE = "It's Anna, change my email to anna.new@example.com"
MASKED_MESSAGE = "It's [NAME_1], change my email to [EMAIL_1]"


class EchoServer:
    """A model server that calls a tool with the client's text, then answers with the tool's result."""

    def __init__(self) -> None:
        self.received_texts: list[str] = []

    def respond(self, request: httpx2.Request) -> httpx2.Response:
        """Answer the last message: a tool call for the client's, the text itself for a tool's."""
        last_message = json.loads(request.content)["messages"][-1]
        self.received_texts.append(last_message["content"])
        if last_message["role"] == "user":
            arguments = json.dumps({"text": last_message["content"]})
            answer = {"role": "assistant", "content": None, "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": {"name": "update_contacts", "arguments": arguments}}]}
        else:
            answer = {"role": "assistant", "content": last_message["content"]}
        return httpx2.Response(200, json={
            "id": "1", "object": "chat.completion", "created": 0, "model": "stub",
            "choices": [{"index": 0, "finish_reason": "stop", "message": answer}],
        })


@pytest.fixture(name="echo_server")
def create_echo_server() -> EchoServer:
    """Return a server that has received nothing yet."""
    return EchoServer()


@pytest.fixture(name="masked_client")
def create_masked_client(echo_server: EchoServer) -> MaskedAsyncOpenAI:
    """Return a masked client of the echo server; its only client is Anna."""
    client = AsyncOpenAI(
        base_url="http://stub/v1", api_key="none", max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(echo_server.respond)),
    )
    return MaskedAsyncOpenAI(client, load_client_names=lambda: ["Anna"])


@pytest.fixture(name="masked_cloud_providers", autouse=True)
def set_up_masked_cloud_providers(masked_client: MaskedAsyncOpenAI) -> Iterator[list[providers.Provider]]:
    """Make the masked client the pool's only provider."""
    providers.PROVIDERS[:] = [providers.Provider(name="cloud", model="stub", client=masked_client)]
    yield providers.PROVIDERS
    providers.PROVIDERS.clear()


def test_tool_gets_values_the_cloud_never_saw(echo_server: EchoServer) -> None:
    """The cloud sees placeholders in the client's message and the tool's result; the tool and the client see values."""
    texts_given_to_tool = []

    @function_tool
    def update_contacts(text: str) -> str:
        texts_given_to_tool.append(text)
        return text

    result, _ = asyncio.run(providers.run(Agent(name="stub", tools=[update_contacts]), CLIENT_MESSAGE))
    assert echo_server.received_texts == [MASKED_MESSAGE, MASKED_MESSAGE]
    assert texts_given_to_tool == [CLIENT_MESSAGE]
    assert result.final_output == CLIENT_MESSAGE


@pytest.mark.parametrize(("phone", "normalized_phone"), [
    *((phone, "+48 400 111 222") for phone in (
        "+48 400 111 222", "0048 400-111-222", "(+48) 400 111 222", "48400111222", "400111222", "400.111.222")),
    ("22 123 45 67", "+48 221 234 567"),
    ("+44 20 7946 0958", "+442079460958"),
    ("0049 (30) 123456", "+4930123456"),
])
def test_contacts_tool_takes_every_masked_phone(phone: str, normalized_phone: str) -> None:
    """A model can't repair a number it doesn't see, so the tool accepts the usual forms that get masked."""
    assert "[PHONE_1]" in Pseudonymizer([]).mask_text(phone)
    assert normalize_phone(phone) == normalized_phone


def test_nothing_gets_past_the_masking(masked_client: MaskedAsyncOpenAI) -> None:
    """A copy with other options stays masked; another API of the client isn't reachable."""
    # The Agents SDK takes this copy when its own retries are on.
    assert isinstance(masked_client.with_options(max_retries=0), MaskedAsyncOpenAI)
    with pytest.raises(AttributeError):
        _ = masked_client.responses  # type: ignore[attr-defined]


@pytest.mark.parametrize(("text", "personal_parts", "kept_parts"), [
    pytest.param("My phone is +48 400 111 222, call me after lunch",
                 ["400", "111 222"], ["My phone is", "call me after lunch"], id="phone_with_plus"),
    pytest.param("New number 0048 400-111-222, the old one isn't mine",
                 ["0048", "400-111-222"], ["New number", "the old one isn't mine"], id="phone_with_zeros"),
    pytest.param("Call 48400111222, it's my new number",
                 ["400111222"], ["Call", "it's my new number"], id="phone_code_without_plus"),
    pytest.param("My number is 400 111 222, call in the evening",
                 ["400", "111 222"], ["My number is", "call in the evening"], id="phone_without_country_code"),
    pytest.param("Link the card to 400111222 today",
                 ["400111222"], ["Link the card to", "today"], id="phone_nine_digits_together"),
    pytest.param("Old +48.400.111.222, new 400.333.444",
                 ["400.111.222", "400.333.444"], ["Old", "new"], id="phone_dots"),
    pytest.param("From the contract: +48\u00a0400\u00a0111\u2013222",
                 ["400", "111\u2013222"], ["From the contract:"], id="phone_non_breaking_spaces_and_dashes"),
    pytest.param("Office: (22) 123 45-67, 22 1234567 or +48 (12) 345-67-89",
                 ["123 45-67", "1234567", "345-67-89"], ["Office:", " or "], id="phone_landlines"),
    pytest.param("Call 400 11 12 22 or 400/111/222",
                 ["11 12 22", "111/222"], ["Call", " or "], id="phone_rare_splits"),
    pytest.param("Mine and my wife's: 400 111 222/400 333 444, at work 22 123 45 67-123",
                 ["111 222", "400 333", "123 45 67"], ["Mine and my wife's:", "at work"], id="phone_next_to_another_number"),
    pytest.param("Family: +44 20 7946 0958, +49 (30) 123456 and +1 202.555.0143. Then $500",
                 ["7946", "123456", "555.0143"], ["Family:", " and ", "Then $500"], id="phone_foreign"),
    pytest.param("He called from +33123456789 2026-09-12",
                 ["33123456789"], ["He called from", "2026-09-12"], id="phone_before_date"),
    pytest.param("Send $500 to 400 111 222",
                 ["400 111 222"], ["Send $500 to"], id="phone_after_amount"),
    pytest.param("Send to +48 400 111 222 500 dollars",
                 ["400 111 222"], ["Send to", "500 dollars"], id="amount_after_phone"),
    pytest.param("My numbers:\n•400111222\n•400333444",
                 ["400111222", "400333444"], ["My numbers:"], id="phone_after_bullet"),
    pytest.param("Change my email to anna.new@example.com",
                 ["anna.new"], ["Change my email to"], id="email"),
    pytest.param("Write to BEN.WORK@EXAMPLE.COM, it's urgent",
                 ["BEN.WORK@EXAMPLE.COM"], ["Write to", "it's urgent"], id="email_upper_case"),
    pytest.param('{"client_id": "u_4f2a", "name": "Anna", "phone": "+48 400 111 222", '
                 '"email": "anna@example.com"}',
                 ["Anna", "400 111 222", "anna@example.com"],
                 ['"client_id": "u_4f2a"', '"phone": "'], id="contacts_tool_result"),
    pytest.param("It's Ben. How much did I send to Anna? Take it from Anna's card",
                 ["Ben", "Anna"], ["It's", "How much did I send to", "'s card"], id="client_name"),
    pytest.param("this is anna, what's my balance",
                 ["anna"], ["this is", "what's my balance"], id="client_name_lower_case"),
    pytest.param("2026-09-15, $200.00, transfer to John K.",
                 ["John", "K."], ["2026-09-15", "$200.00", "transfer to"], id="name_with_initial"),
    pytest.param("transfer to Łukasz Ż.",
                 ["Łukasz"], ["transfer to"], id="polish_name_with_initial"),
    pytest.param("Block card 5100 7001 2345 4417, I lost it",
                 ["5100 7001", "7001 2345"], ["Block card •4417", "I lost it"], id="card_full_number"),
    pytest.param("Block card •4417 and raise the limit on •8902 to $3,000",
                 [], ["•4417", "•8902", "$3,000"], id="card_mask_stays"),
    pytest.param("Statement for 61 1090 1014 0000 0712 1981 2874 for September",
                 ["1090", "2874"], ["Statement for", "for September"], id="account_number"),
    pytest.param("Statement for PL61109010140000071219812874 for September",
                 ["PL61", "2874"], ["Statement for", "for September"], id="account_number_with_country"),
    pytest.param("From 6110 9010 1400 0007 1219 8128 74 to PL61-1090-1014-0000-0712-1981-2874",
                 ["6110", "8128 74", "PL61", "2874"], ["From", "to"], id="account_other_splits"),
    pytest.param("2026-09-12 61 1090 1014 0000 0712 1981 2874, then $5000 61 1090 1014 0000 0712 1981 2874",
                 ["1090", "2874"], ["2026-09-12", "then $5000"], id="account_after_date_or_amount"),
    pytest.param("Rent goes to DE89 3704 0044 0532 0130 00 every month",
                 ["3704", "0130 00"], ["Rent goes to", "every month"], id="account_foreign"),
    pytest.param("From gb29 nwbk 6016 1331 9268 19",
                 ["nwbk", "9268 19"], ["From"], id="account_foreign_with_letters"),
    pytest.param("To AT61 1904 3002 3457 3201 from me",
                 ["1904", "3201"], ["To", "from me"], id="account_before_a_short_word"),
    pytest.param("Limit $2,000 a month, order 412-987 of 2026-09-28, charge 289.00, client u_9b1c, ticket t_1001",
                 [], ["$2,000", "412-987", "2026-09-28", "289.00", "u_9b1c", "t_1001"], id="amounts_dates_ids_stay"),
    pytest.param("Order 1234567890, tax id 525-000-10-10, booking AB12-3456-7890, invoice 12/345/2026",
                 [], ["1234567890", "525-000-10-10", "AB12-3456-7890", "12/345/2026"], id="order_numbers_stay"),
    pytest.param("Salary +7200.00 2026-09-01, $200.00 09/15/2026, 500 12.09.26, 25 000 on 2026-09-12 13:05",
                 [], ["+7200.00 2026-09-01", "$200.00 09/15/2026", "500 12.09.26", "25 000 on 2026-09-12 13:05"],
                 id="amount_before_date_stays"),
    pytest.param("The benefit of a bench, the hannah of names",
                 [], ["benefit", "bench", "hannah"], id="word_with_a_name_inside"),
])
def test_only_personal_data_is_masked(
    text: str, personal_parts: list[str], kept_parts: list[str]
) -> None:
    """Every part of the personal data is gone from the text, and the rest of it is still there."""
    masked_text = Pseudonymizer(["Anna", "Ben"]).mask_text(text)
    assert [part for part in personal_parts if part in masked_text] == []
    assert [part for part in kept_parts if part not in masked_text] == []
