"""The mock bank in one process: token issuer, read-only MCP servers, REST API and the web pages."""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from core import config
from mock_bank import accounts, kb, rest, transactions
from mock_bank.issuer import issuer_routes

WEB_DIR = Path(__file__).resolve().parent / "web"


async def health(request: Request) -> JSONResponse:
    return JSONResponse({"status": "ok", "service": "mock-bank"})


async def config_js(request: Request) -> Response:
    """Return a script that tells the web chat where the api is."""
    return Response(f"const API_URL = '{config.API_URL}';\n", media_type="text/javascript")


@asynccontextmanager
async def lifespan(app):
    """Run the MCP servers' session managers while the app runs."""
    # A mounted app's own lifespan is never called, so nothing else would start them.
    managers = [s.session_manager.run() for s in (accounts.accounts, transactions.transactions, kb.kb)]
    for m in managers:
        await m.__aenter__()
    try:
        yield
    finally:
        for m in managers:
            await m.__aexit__(None, None, None)


def build_app() -> Starlette:
    routes = [
        Route("/health", health, methods=["GET"]),
        Route("/config.js", config_js, methods=["GET"]),
        *issuer_routes(),
        *rest.mock_routes(),
        Mount("/accounts", app=accounts.accounts.streamable_http_app()),
        Mount("/transactions", app=transactions.transactions.streamable_http_app()),
        Mount("/kb", app=kb.kb.streamable_http_app()),
    ]
    app = Starlette(routes=routes, lifespan=lifespan)
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
    return app


if __name__ == "__main__":
    uvicorn.run(
        build_app(),
        host="127.0.0.1",
        port=config.MOCK_BANK_PORT,
        log_level="warning",
    )
