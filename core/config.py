"""The stack's settings: service addresses, lifetimes, prices and demo users."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent


def _load_env() -> None:
    for candidate in (ROOT / ".env",):
        if candidate.exists():
            load_dotenv(candidate)
            break


_load_env()

# Our HTTP clients are created with trust_env=False: a system proxy must not
# intercept calls to these addresses.
# POST-QA: LiteLLM's client, which asks the local model for JSON, still uses the proxy.
MOCK_BANK_PORT = int(os.environ.get("MOCK_BANK_PORT", "8100"))
MOCK_BANK_URL = f"http://127.0.0.1:{MOCK_BANK_PORT}"
ISSUER_URL = MOCK_BANK_URL  # the mock bank's process also issues the tokens

API_PORT = int(os.environ.get("API_PORT", "8000"))
API_URL = f"http://127.0.0.1:{API_PORT}"
ACTIONS_PORT = int(os.environ.get("ACTIONS_PORT", "8220"))
ACTIONS_URL = f"http://127.0.0.1:{ACTIONS_PORT}"
PDP_PORT = int(os.environ.get("PDP_PORT", "9100"))
PDP_URL = f"http://127.0.0.1:{PDP_PORT}"
GUARDRAIL_PORT = int(os.environ.get("GUARDRAIL_PORT", "8300"))
GUARDRAIL_URL = f"http://127.0.0.1:{GUARDRAIL_PORT}"
# Whether the guardrail also asks a classifier model about the messages its rules let through.
GUARDRAIL_MODEL = os.environ.get("GUARDRAIL_MODEL", "1") != "0"

# DEBUG also logs message texts and tool results, personal data included.
# The default is quiet: tests and scripts run the app's code in their own process.
LOG_LEVEL = os.environ.get("LOG_LEVEL", "WARNING")

PG_DSN = os.environ.get("PG_DSN", "postgresql://bank:bank@127.0.0.1:5434/bank")

TOKEN_TTL_SEC = int(os.environ.get("TOKEN_TTL_SEC", "3600"))
CARD_TTL_SEC = int(os.environ.get("CARD_TTL_SEC", "120"))
# POST-QA: the cost reports move to USD. Their prices are in RUB, per 1M tokens.
LLM_CLOUD_PRICE_IN_RUB_PER_1M = float(os.environ.get("LLM_CLOUD_PRICE_IN_RUB_PER_1M", "60"))
LLM_CLOUD_PRICE_OUT_RUB_PER_1M = float(os.environ.get("LLM_CLOUD_PRICE_OUT_RUB_PER_1M", "180"))
# POST-QA: drop the template's 2, which counts electricity and amortization a second time, for
# the measured per-token energy cost. Until then that goes in tco's --local-rub-per-1m.
LLM_LOCAL_RUB_PER_1M = float(os.environ.get("LLM_LOCAL_RUB_PER_1M", "2"))
# For every model call of the chat; a run's manifest records it.
LLM_TEMPERATURE = float(os.environ.get("LLM_TEMPERATURE", "0.1"))

# The MCP servers a token can be issued for. A token carries the address of the
# one server it is for, and the others refuse it (RFC 8707).
RESOURCES = {
    "accounts": f"{MOCK_BANK_URL}/accounts",
    "transactions": f"{MOCK_BANK_URL}/transactions",
    "kb": f"{MOCK_BANK_URL}/kb",
    "actions": f"{ACTIONS_URL}/actions",
}


@dataclass
class User:
    login: str
    sub: str
    name: str
    role: str
    scopes: list[str] = field(default_factory=list)


# The demo users have no passwords: the api trusts the login it gets.
USERS: dict[str, User] = {
    "anna-client": User("anna-client", "u_4f2a", "Anna", "client",
                        ["accounts:read", "cards:write", "limits:write", "contacts:write"]),
    "ben-readonly": User("ben-readonly", "u_9b1c", "Ben", "client", ["accounts:read"]),
    "olivia-operator": User("olivia-operator", "u_op7", "Olivia", "operator", ["accounts:read", "support:read"]),
}

MODEL_NAME = ""  # set when the api starts
