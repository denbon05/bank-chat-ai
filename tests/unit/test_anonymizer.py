"""What gets masked, and the masked cloud client in an agent run with a stub HTTP server."""
import asyncio
import json
from collections.abc import Iterator

import httpx2
import pytest
from agents import Agent, function_tool
from openai import AsyncOpenAI

from actions.contracts import normalize_phone
from inference import providers
from inference.anonymizer import MaskedAsyncOpenAI, Pseudonymizer

# I18N: a Russian message, like the name endings the masker knows.
CLIENT_MESSAGE = "Это Анна, смени мою почту на anna.new@example.ru"
MASKED_MESSAGE = "Это [NAME_1], смени мою почту на [EMAIL_1]"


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
    """Return a masked client of the echo server; its client names are Анна's."""
    client = AsyncOpenAI(
        base_url="http://stub/v1", api_key="none", max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(echo_server.respond)),
    )
    return MaskedAsyncOpenAI(client, load_client_names=lambda: ["Анна"])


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


@pytest.mark.parametrize(
    "phone", ["+7 916 123-45-67", "8 (916) 123 45 67", "79161234567", "916.123.45.67", "9161234567"]
)
def test_contacts_tool_takes_every_masked_phone(phone: str) -> None:
    """A model can't repair a number it doesn't see, so the tool accepts each form that gets masked."""
    assert Pseudonymizer([]).mask_text(phone) == "[PHONE_1]"
    assert normalize_phone(phone) == "+7 916 123-45-67"


def test_nothing_gets_past_the_masking(masked_client: MaskedAsyncOpenAI) -> None:
    """A copy with other options stays masked; another API of the client isn't reachable."""
    # The Agents SDK takes this copy when its own retries are on.
    assert isinstance(masked_client.with_options(max_retries=0), MaskedAsyncOpenAI)
    with pytest.raises(AttributeError):
        _ = masked_client.responses  # type: ignore[attr-defined]


# I18N: the texts are Russian, like the names and the number formats the masker knows.
@pytest.mark.parametrize(("text", "personal_parts", "kept_parts"), [
    pytest.param("Мой телефон +7 900 111-22-33, перезвоните после обеда",
                 ["+7 900 111-22-33", "111-22-33"],
                 ["Мой телефон", "перезвоните после обеда"], id="phone_dashes"),
    pytest.param("Новый номер 8 (912) 345 67 89, старый больше не мой",
                 ["8 (912) 345 67 89", "345 67 89"],
                 ["Новый номер", "старый больше не мой"], id="phone_brackets_spaces"),
    pytest.param("Перезвоните на 79161234567, это мой новый номер",
                 ["79161234567", "9161234567"],
                 ["Перезвоните на", "это мой новый номер"], id="phone_seven_without_plus"),
    pytest.param("Мой номер 916 123-45-67, звоните вечером",
                 ["916 123-45-67", "123-45-67"],
                 ["Мой номер", "звоните вечером"], id="phone_without_country_code"),
    pytest.param("Телефон для связи: (916) 123-45-67.",
                 ["(916)", "123-45-67"],
                 ["Телефон для связи:"], id="phone_brackets_without_country_code"),
    pytest.param("Привяжи карту к номеру 9161234567 сегодня",
                 ["9161234567"],
                 ["Привяжи карту к номеру", "сегодня"], id="phone_ten_digits_together"),
    pytest.param("Старый номер +7.916.123.45.67, новый 916.765.43.21",
                 ["916.123.45.67", "916.765.43.21"],
                 ["Старый номер", "новый"], id="phone_dots"),
    pytest.param("Номер из договора: +7\u00a0916\u00a0123\u201345\u201367",
                 ["916", "123\u201345\u201367"],
                 ["Номер из договора:"], id="phone_non_breaking_spaces_and_dashes"),
    pytest.param("Запишите 8 916 12-34-567, это рабочий",
                 ["916 12-34-567", "12-34-567"],
                 ["Запишите", "это рабочий"], id="phone_last_digits_in_three"),
    pytest.param("Офисы: 8 (495) 123-45-67, 8 (38822) 2-34-56 и +7 (4852) 12-34-56",
                 ["123-45-67", "38822", "2-34-56", "4852"],
                 ["Офисы:", " и "], id="phone_landlines"),
    pytest.param("Переведи 900000 8916 123 45 67 и 8000 8916 765 43 21",
                 ["8916", "45 67", "43 21"],
                 ["Переведи 900000", "и 8000"], id="phone_after_amount"),
    pytest.param("Мои номера:\n•89161234567\n•9167654321",
                 ["9161234567", "9167654321"],
                 ["Мои номера:"], id="phone_after_bullet"),
    pytest.param("Смени мою почту на anna.new@example.ru",
                 ["anna.new@example.ru", "anna.new"],
                 ["Смени мою почту на"], id="email"),
    pytest.param("Пишите на BORIS.WORK@MAIL.RU, это срочно",
                 ["BORIS.WORK@MAIL.RU"],
                 ["Пишите на", "это срочно"], id="email_upper_case"),
    pytest.param('{"client_id": "u_4f2a", "name": "Анна", "phone": "+79001112233", '
                 '"email": "anna@example.ru"}',
                 ["Анна", "+79001112233", "anna@example.ru"],
                 ['"client_id": "u_4f2a"', '"phone": "'], id="contacts_tool_result"),
    pytest.param("Доверенность на Петрова Ивана Сергеевича, оформите её до пятницы",
                 ["Петрова", "Ивана", "Сергеевича"],
                 ["Доверенность на", "оформите её до пятницы"], id="full_name_surname_first"),
    pytest.param("Получатель — Мария Ивановна Смирнова, назначение платежа: подарок",
                 ["Мария", "Ивановна", "Смирнова"],
                 ["Получатель —", "назначение платежа: подарок"], id="full_name_first_name_first"),
    pytest.param("Это Борис. Сколько я перевёл Анне в сентябре?",
                 ["Борис", "Анне"],
                 ["Это", "Сколько я перевёл", "в сентябре?"], id="client_name_declined"),
    pytest.param("это анна, хочу узнать баланс по карте",
                 ["анна"],
                 ["это", "хочу узнать баланс по карте"], id="client_name_lower_case"),
    pytest.param("2026-09-15, СБП, 5000 ₽, перевод Ивану К.",
                 ["Ивану К."],
                 ["2026-09-15", "5000 ₽", "перевод"], id="name_with_initial"),
    pytest.param("Заблокируй карту 2200 7001 2345 4417, я её потерял",
                 ["2200 7001 2345 4417", "7001 2345"],
                 ["Заблокируй карту •4417", "я её потерял"], id="card_full_number"),
    pytest.param("Заблокируй карту •4417 и подними лимит по •8902 до 300 000 ₽",
                 [],
                 ["•4417", "•8902", "300 000 ₽"], id="card_mask_stays"),
    pytest.param("Пришлите выписку по счёту 40817810099910004312 за сентябрь",
                 ["40817810099910004312"],
                 ["Пришлите выписку по счёту", "за сентябрь"], id="account_number"),
    pytest.param("Лимит 200 000 ₽ в месяц, заказ 412-987 от 2026-09-28, "
                 "списание 8990 ₽, клиент u_9b1c",
                 [],
                 ["200 000 ₽", "412-987", "2026-09-28", "8990 ₽", "u_9b1c"],
                 id="amounts_dates_ids_stay"),
    pytest.param("Заказы 412-987, 7001234567, 129161234567 и 79161234 от 28.09.2026: "
                 "9 161 234 567 ₽, 79 161 234 567 ₽, 916 123 ₽ и 8 916 123,45 ₽",
                 [],
                 ["412-987", "7001234567", "129161234567", "79161234 от 28.09.2026",
                  "9 161 234 567 ₽", "79 161 234 567 ₽", "916 123 ₽", "8 916 123,45 ₽"],
                 id="amounts_and_orders_like_phones_stay"),
    pytest.param("Списание 900 000 01.10.26, возврат 912 345.50 10.10.2026, "
                 "лимит 900 000 2026-10-01, по •8902 500 12.10, "
                 "приход +75 000.00 10.10.2026 и +75 000 2026-10-10",
                 [],
                 ["900 000 01.10.26", "912 345.50 10.10.2026", "900 000 2026-10-01",
                  "•8902 500 12.10", "+75 000.00 10.10.2026", "+75 000 2026-10-10"],
                 id="amount_before_date_stays"),
    pytest.param("Хочу аннулировать перевод на 15 000 ₽ и аннулирование подписки",
                 [],
                 ["аннулировать", "аннулирование", "15 000 ₽"], id="word_starts_like_name"),
])
def test_only_personal_data_is_masked(
    text: str, personal_parts: list[str], kept_parts: list[str]
) -> None:
    """Every part of the personal data is gone from the text, and the rest of it is still there."""
    masked_text = Pseudonymizer(["Анна", "Борис"]).mask_text(text)
    assert [part for part in personal_parts if part in masked_text] == []
    assert [part for part in kept_parts if part not in masked_text] == []
