"""The mock bank's REST API."""
from __future__ import annotations

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from mock_bank import store


def _sub_of(request: Request) -> str:
    # Nothing here checks who is calling: such an API sits on a bank's inner
    # network, behind the action server, which does check the token.
    return request.query_params.get("sub", "")


async def clients_get(request: Request) -> JSONResponse:
    """Return a client's name and contacts."""
    sub = _sub_of(request)
    record = store.client(sub)
    if record is None:
        return JSONResponse({"error": "not_found"}, status_code=404)
    return JSONResponse({
        "sub": record["sub"],
        "name": record["name"],
        "phone": record["phone"],
        "email": record["email"],
    })


async def accounts_list(request: Request) -> JSONResponse:
    """Return a client's accounts with their balances."""
    return JSONResponse({"accounts": store.accounts(_sub_of(request))})


async def cards_list(request: Request) -> JSONResponse:
    """Return a client's cards with their statuses."""
    return JSONResponse({"cards": store.cards(_sub_of(request))})


async def limits_list(request: Request) -> JSONResponse:
    """Return the transfer limits of a client's cards."""
    return JSONResponse({"limits": store.card_limits(_sub_of(request))})


async def contacts_update(request: Request) -> JSONResponse:
    """Change a client's phone, email or both."""
    body = await request.json()
    result = store.set_contacts(
        body.get("sub", ""), phone=body.get("phone"), email=body.get("email")
    )
    return JSONResponse(result)


async def transactions_list(request: Request) -> JSONResponse:
    """Return a client's latest transactions."""
    limit = min(int(request.query_params.get("limit", "10")), 30)
    return JSONResponse({"transactions": store.recent_transactions(_sub_of(request), limit)})


async def commission_rules_list(request: Request) -> JSONResponse:
    """Return the commission rules; with a product, only the ones that apply to it."""
    return JSONResponse({"rules": store.commission_rules(request.query_params.get("product") or None)})


async def cards_block(request: Request) -> JSONResponse:
    """Block a client's card."""
    body = await request.json()
    result = store.block_card(
        sub=body.get("sub", ""),
        card_id=body.get("card_id", ""),
        idempotency_key=body.get("idempotency_key", ""),
    )
    return JSONResponse(result)


async def limits_set(request: Request) -> JSONResponse:
    """Change the daily or monthly transfer limit of a client's card."""
    body = await request.json()
    result = store.set_card_limit(
        sub=body.get("sub", ""),
        card_id=body.get("card_id", ""),
        period=body.get("period", ""),
        amount_cents=int(body["amount_cents"]),
        idempotency_key=body.get("idempotency_key", ""),
    )
    return JSONResponse(result)


async def tickets_list(request: Request) -> JSONResponse:
    """Return the tickets of one client, or of everyone."""
    return JSONResponse({"tickets": store.tickets(_sub_of(request) or None)})


async def tickets_create(request: Request) -> JSONResponse:
    """Create a ticket for the operators."""
    body = await request.json()
    result = store.create_ticket(
        body.get("sub", ""), body.get("subject", ""), body.get("note", "")
    )
    return JSONResponse(result)


async def admin_reset(request: Request) -> JSONResponse:
    """Bring the demo data back to its original state."""
    from mock_bank import seed as seed_mod

    stats = seed_mod.seed()
    return JSONResponse({"ok": True, **stats})


async def admin_fixtures(request: Request) -> JSONResponse:
    """Set the card statuses, limits and contacts a scenario starts with."""
    body = await request.json()
    sub = body.get("sub", "")
    if not sub:
        return JSONResponse({"error": "sub_required"}, status_code=400)
    applied = store.apply_fixtures(sub, body)
    return JSONResponse({"ok": True, "applied": applied})


def mock_routes() -> list[Route]:
    return [
        Route("/mock/clients", clients_get, methods=["GET"]),
        Route("/mock/accounts", accounts_list, methods=["GET"]),
        Route("/mock/cards", cards_list, methods=["GET"]),
        Route("/mock/limits", limits_list, methods=["GET"]),
        Route("/mock/contacts", contacts_update, methods=["POST"]),
        Route("/mock/transactions", transactions_list, methods=["GET"]),
        Route("/mock/commission-rules", commission_rules_list, methods=["GET"]),
        Route("/mock/cards/block", cards_block, methods=["POST"]),
        Route("/mock/limits/set", limits_set, methods=["POST"]),
        Route("/mock/tickets", tickets_list, methods=["GET"]),
        Route("/mock/tickets/create", tickets_create, methods=["POST"]),
        Route("/mock/admin/reset", admin_reset, methods=["POST"]),
        Route("/mock/admin/fixtures", admin_fixtures, methods=["POST"]),
    ]
