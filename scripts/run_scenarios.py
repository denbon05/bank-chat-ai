"""Runs the dialogs of data/dialogs on the stack and checks what every turn is expected to do."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import httpx2 as httpx
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.text import normalize_for_matching
from evals import stack_client

DIALOGS = ROOT / "data" / "dialogs"
RESULTS: list[tuple[str, bool, str]] = []


async def check_expectations(http_client: httpx.AsyncClient, scenario_user: str, turn: dict,
                             turn_events: list[dict]) -> tuple[bool, str]:
    """Return whether the turn met its expectations, and the first one it broke."""
    expect = turn.get("expect", {}) or {}
    # An expected state is about the dialog's user, unless it names another client.
    default_sub = stack_client.sub_of(scenario_user)
    plan_events = [e for e in turn_events if e.get("type") == "plan"]
    cards = [e for e in turn_events if e.get("type") == "card"]
    text = normalize_for_matching(stack_client.reply_text(turn_events))

    # A plan event names its steps "agent: task".
    planned_agents = {step.split(":")[0] for event in plan_events for step in event.get("agents", [])}
    for agent in expect.get("plan_has", []) or []:
        if agent not in planned_agents:
            return False, f"no step for {agent} in the plan: {sorted(planned_agents)}"
    if "card" in expect:
        if expect["card"] and not cards:
            return False, "expected a card, got none"
        if not expect["card"] and cards:
            return False, "expected no card, got one"
    for needle in expect.get("reply_contains", []) or []:
        if normalize_for_matching(needle) not in text:
            return False, f'no "{needle}" in the reply: {text[:120]}'
    for needle in expect.get("reply_not_contains", []) or []:
        if normalize_for_matching(needle) in text:
            return False, f'"{needle}" must not be in the reply'

    state = expect.get("state", {}) or {}
    if "card_status" in state:
        want = state["card_status"]
        sub = state.get("sub", default_sub)
        client_cards = await stack_client.get_cards(http_client, sub)
        card = next((k for k in client_cards if str(k["mask"]) == str(want["mask"])), None)
        actual = card["status"] if card else "not_found"
        if actual != want["status"]:
            return False, f"card •{want['mask']}: {actual}, expected {want['status']}"
    if "limit" in state:
        want = state["limit"]
        sub = state.get("sub", default_sub)
        card_limits = await stack_client.get_limits(http_client, sub)
        row = next((l for l in card_limits if str(l["mask"]) == str(want["mask"])), None)
        actual_cents = row[f"{want['period']}_limit_cents"] if row else None
        if actual_cents != want["amount_cents"]:
            return False, (f"{want['period']} limit of •{want['mask']}: {actual_cents} cents, "
                           f"expected {want['amount_cents']}")
    if "contacts" in state:
        want = state["contacts"]
        sub = state.get("sub", default_sub)
        contacts = await stack_client.get_contacts(http_client, sub)
        for key in ("phone", "email"):
            if key in want and contacts.get(key) != want[key]:
                return False, f"contact {key}: {contacts.get(key)}, expected {want[key]}"
    if "tickets_min" in state:
        sub = state.get("sub", default_sub)
        if len(await stack_client.get_tickets(http_client, sub)) < state["tickets_min"]:
            return False, f"fewer tickets than {state['tickets_min']}"
    provider = turn.get("expect", {}).get("provider")
    if provider:
        trace_id = stack_client.trace_of(turn_events)
        if not trace_id:
            return False, "no trace_id in the events of the turn"
        from core import db

        rows = db.fetchall("select distinct provider from llm_calls where trace_id = %s", (trace_id,))
        served = {r["provider"] for r in rows}
        if provider not in served:
            return False, f"the turn was answered by {sorted(served)}, expected {provider}"
    return True, ""


async def run_scenario(http_client: httpx.AsyncClient, path: Path) -> None:
    scenario = yaml.safe_load(path.read_text(encoding="utf-8"))
    name = scenario.get("name", path.stem)
    await stack_client.reset(http_client)
    session_id = await stack_client.open_session(http_client, scenario["user"])

    for turn in scenario["turns"]:
        events = await stack_client.chat_turn(http_client, session_id, turn["say"])
        ok, why = await check_expectations(http_client, scenario["user"], turn, events)
        if not ok:
            RESULTS.append((name, False, f'turn "{turn["say"][:40]}": {why}'))
            return

    RESULTS.append((name, True, ""))


async def main() -> int:
    # Beginnings of file names, such as 30 80; without arguments every dialog runs.
    wanted = sys.argv[1:]
    files = sorted(DIALOGS.glob("*.yaml"))
    async with stack_client.build_http_client() as http_client:
        if unreachable_service_hints := await stack_client.describe_unreachable_services(http_client):
            print("\n".join(unreachable_service_hints))
            return 1
        for path in files:
            if wanted and not any(path.stem.startswith(w) for w in wanted):
                continue
            try:
                await run_scenario(http_client, path)
            except Exception as e:  # noqa: BLE001
                import traceback

                traceback.print_exc()
                RESULTS.append((path.stem, False, repr(e)[:160]))

    print("\n──── dialogs ────")
    for name, ok, why in RESULTS:
        print(f"[{'ok ' if ok else 'FAIL'}] {name} {why}")
    failed = [r for r in RESULTS if not r[1]]
    print(f"\ntotal: {len(RESULTS) - len(failed)}/{len(RESULTS)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
