"""The mock bank: its demo data, the token issuer and the MCP servers behind it."""
import json

import pytest

from core import config
from tests.e2e.clients import (
    ANNA,
    HTTP_CLIENT,
    call_tool,
    fetch_bank_data,
    list_tool_schemas,
)


def test_mocks_serve_the_demo_data() -> None:
    """Every REST mock answers with the data a reset restores."""
    assert fetch_bank_data("clients")["name"] == ANNA.name
    assert len(fetch_bank_data("accounts")["accounts"]) == 2
    assert {card["mask"] for card in fetch_bank_data("cards")["cards"]} == {"4417", "8902"}
    monthly_limit_by_mask = {
        limit["mask"]: limit["monthly_limit_cents"] for limit in fetch_bank_data("limits")["limits"]}
    assert monthly_limit_by_mask["4417"] == 200_000
    assert len(fetch_bank_data("transactions")["transactions"]) >= 10
    assert len(fetch_bank_data("commission-rules")["rules"]) >= 4
    ticket_ids = {ticket["id"] for ticket in fetch_bank_data("tickets")["tickets"]}
    assert ticket_ids == {"t_1001", "t_1002"}
    # The operator's page asks for the whole queue, without a client.
    queue = HTTP_CLIENT.get(f"{config.MOCK_BANK_URL}/mock/tickets").json()["tickets"]
    assert {ticket["id"] for ticket in queue} == ticket_ids


@pytest.mark.parametrize(("resource_key", "tool_names"), [
    ("accounts", {"get_my_overview", "get_my_cards", "get_card_limits", "get_my_contacts",
                  "get_client_overview"}),
    ("transactions", {"list_recent_transactions", "find_transactions", "get_transaction",
                      "list_commission_rules"}),
    ("kb", {"search_kb"}),
    ("actions", {"prepare_block_card", "prepare_set_transfer_limit", "prepare_contacts_update",
                 "execute_action", "create_ticket"}),
])
def test_token_opens_the_server_it_was_issued_for(resource_key: str, tool_names: set[str]) -> None:
    """The server checks the token with the issuer's published keys and lists its tools."""
    assert set(list_tool_schemas(login=ANNA.login, resource_key=resource_key)) == tool_names


def test_transactions_are_filtered_by_dollars() -> None:
    """A model gives both bounds of the amount in dollars, though the bank keeps cents."""
    # September has cheaper and dearer transactions than this one.
    found = call_tool(login=ANNA.login, resource_key="transactions", tool_name="find_transactions",
                      arguments={"period": "2026-09", "amount_min_usd": 5.9, "amount_max_usd": 5.9})
    assert [transaction["amount"] for transaction in found["transactions"]] == ["$5.90"]


def test_search_finds_a_transfer_by_its_recipient() -> None:
    """John's name stands in the transfer's description, and only there: "Al" is no "withdrawal"."""
    def find_amounts(merchant: str) -> list[str]:
        found = call_tool(login=ANNA.login, resource_key="transactions", tool_name="find_transactions",
                          arguments={"merchant": merchant})
        return [transaction["amount"] for transaction in found["transactions"]]

    assert find_amounts("John") == ["$200.00"]
    assert find_amounts("Al") == []


def test_search_sums_the_matches() -> None:
    """The model reads the total instead of adding the amounts up."""
    found = call_tool(login=ANNA.login, resource_key="transactions", tool_name="find_transactions",
                      arguments={"period": "2026-09", "category": "Groceries"})
    assert [transaction["amount"] for transaction in found["transactions"]] == ["$87.50", "$62.35"]
    assert found["spent"] == {"count": 2, "total": "$149.85"}


def test_call_with_wrong_arguments_is_an_error() -> None:
    """The model gets the reason and can correct its call."""
    result = call_tool(login=ANNA.login, resource_key="transactions", tool_name="find_transactions",
                       arguments={"period": 9})
    assert result["error"] == "tool_failed"
    assert "period" in result["detail"]


def test_overview_names_the_client() -> None:
    """The model learns from it who it talks to."""
    overview = call_tool(login=ANNA.login, resource_key="accounts", tool_name="get_my_overview", arguments={})
    assert overview["name"] == ANNA.name


@pytest.mark.parametrize(("login", "resource_key", "tool_name", "arguments"), [
    (ANNA.login, "accounts", "get_my_overview", {}),
    (ANNA.login, "accounts", "get_card_limits", {"mask": "4417"}),
    ("olivia-operator", "accounts", "get_client_overview", {"client_id": ANNA.sub}),
    (ANNA.login, "transactions", "list_recent_transactions", {}),
    (ANNA.login, "transactions", "get_transaction", {"txn_id": "t_a02"}),
    (ANNA.login, "transactions", "list_commission_rules", {}),
])
def test_model_reads_amounts_in_dollars(
    login: str, resource_key: str, tool_name: str, arguments: dict
) -> None:
    """No tool shows the bank's cents to a model."""
    result_json = json.dumps(call_tool(
        login=login, resource_key=resource_key, tool_name=tool_name, arguments=arguments))
    assert "$" in result_json
    assert "_cents" not in result_json


def test_kb_search_finds_the_article() -> None:
    """The search finds the credit card's terms, by vectors or, without their server, by words."""
    search = call_tool(login=ANNA.login, resource_key="kb", tool_name="search_kb",
                       arguments={"query": "credit card grace period", "limit": 2})
    assert "card_credit_terms" in {article["source"] for article in search["results"]}
