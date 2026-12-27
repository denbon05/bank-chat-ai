"""A client of the running stack: chat turns, the mock bank's state and its reset."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx2 as httpx

from core import config


def build_http_client(timeout: int = 300) -> httpx.AsyncClient:
    """Return an HTTP client that waits for the slow answers of a local model."""
    return httpx.AsyncClient(trust_env=False, timeout=timeout)


# The services a chat turn passes through: name, address, make target that starts it.
TURN_SERVICES = (
    ("stand", config.STAND_URL, "make stand"),
    ("api", config.BACKEND_URL, "make api"),
    ("actions", config.ACTIONS_URL, "make actions"),
    ("pdp", config.PDP_URL, "make pdp"),
    ("guardrail", config.GUARDRAIL_URL, "make guardrail"),
)


async def describe_unreachable_services(http_client: httpx.AsyncClient) -> list[str]:
    """Return hint lines for the services that refuse connections; empty when all answer.

    Any HTTP answer, a 404 included, counts as running.
    """
    unreachable_service_hints: list[str] = []
    for service_name, url, make_target in TURN_SERVICES:
        try:
            await http_client.get(url, timeout=3)
        except httpx.TransportError:
            # I18N: runner output is in Russian, like the rest of the runners' lines.
            unreachable_service_hints.append(
                f"{service_name} не отвечает на {url}: запусти {make_target}"
            )
    if unreachable_service_hints:
        unreachable_service_hints.append("все сервисы сразу: make up")
    return unreachable_service_hints


async def get_model_settings(http_client: httpx.AsyncClient) -> dict:
    """Return the model settings the running api answers with."""
    response = await http_client.get(f"{config.BACKEND_URL}/api/settings")
    response.raise_for_status()
    return response.json()


async def reset(http_client: httpx.AsyncClient) -> None:
    """Restore the mock bank's demo data."""
    response = await http_client.post(f"{config.STAND_URL}/mock/admin/reset")
    response.raise_for_status()


async def apply_fixtures(http_client: httpx.AsyncClient, sub: str, fixtures: dict | None) -> dict:
    if not fixtures:
        return {}
    response = await http_client.post(
        f"{config.STAND_URL}/mock/admin/fixtures",
        json={"sub": sub, **fixtures},
    )
    response.raise_for_status()
    return response.json()


async def open_session(http_client: httpx.AsyncClient, login: str) -> str:
    """Open a chat session for the user and return its id."""
    response = await http_client.post(f"{config.BACKEND_URL}/api/session", json={"user": login})
    response.raise_for_status()
    return response.json()["session_id"]


async def chat_turn(http_client: httpx.AsyncClient, session_id: str, message: str) -> list[dict]:
    """Один ход по SSE → список событий (каждое несёт trace_id хода)."""
    events: list[dict] = []
    async with http_client.stream(
        "POST", f"{config.BACKEND_URL}/api/chat",
        json={"session_id": session_id, "message": message},
    ) as response:
        buf = ""
        async for chunk in response.aiter_text():
            buf += chunk
            while "\n\n" in buf:
                raw, buf = buf.split("\n\n", 1)
                line = next((l for l in raw.split("\n") if l.startswith("data: ")), None)
                if line:
                    events.append(json.loads(line[6:]))
    return [e for e in events if e.get("type") != "done"]


def reply_text(events: list[dict]) -> str:
    return "\n".join(e.get("text", "") for e in events if e.get("type") == "reply")


def trace_of(events: list[dict]) -> str:
    return next((e.get("trace_id", "") for e in events if e.get("trace_id")), "")


async def get_cards(http_client: httpx.AsyncClient, sub: str) -> list[dict]:
    response = await http_client.get(f"{config.STAND_URL}/mock/cards?sub={sub}")
    return response.json().get("cards", [])


async def get_limits(http_client: httpx.AsyncClient, sub: str) -> list[dict]:
    response = await http_client.get(f"{config.STAND_URL}/mock/limits?sub={sub}")
    return response.json().get("limits", [])


async def get_contacts(http_client: httpx.AsyncClient, sub: str) -> dict:
    response = await http_client.get(f"{config.STAND_URL}/mock/clients?sub={sub}")
    return response.json()


async def get_tickets(http_client: httpx.AsyncClient, sub: str) -> list[dict]:
    response = await http_client.get(f"{config.STAND_URL}/mock/tickets?sub={sub}")
    return response.json().get("tickets", [])


def sub_of(login: str) -> str:
    user = config.USERS.get(login)
    return user.sub if user else ""
