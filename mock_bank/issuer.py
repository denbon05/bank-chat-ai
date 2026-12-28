"""The demo token issuer: signs access tokens and publishes the key that verifies them."""
from __future__ import annotations

import time
import uuid

import jwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from core import db
from core.config import ISSUER_URL, TOKEN_TTL_SEC

# Every start makes a new key, and a server fetches the keys again only for an id it doesn't know.
KID = f"issuer-key-{uuid.uuid4().hex[:8]}"

_private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)

_PRIVATE_PEM = _private_key.private_bytes(
    encoding=serialization.Encoding.PEM,
    format=serialization.PrivateFormat.PKCS8,
    encryption_algorithm=serialization.NoEncryption(),
)

_PUBLIC_JWK: dict = RSAAlgorithm.to_jwk(_private_key.public_key(), as_dict=True)
_PUBLIC_JWK.update({"kid": KID, "alg": "RS256", "use": "sig"})


def issue_token(*, resource: str, sub: str, role: str, scopes: list[str], ttl_sec: int) -> tuple[str, int]:
    """Return a signed token for one MCP server and the time it expires."""
    now = int(time.time())
    claims = {
        "iss": ISSUER_URL,
        "sub": sub,
        "aud": resource,
        "role": role,
        "scope": " ".join(scopes),
        "iat": now,
        "exp": now + ttl_sec,
    }
    token = jwt.encode(claims, _PRIVATE_PEM, algorithm="RS256", headers={"kid": KID})
    return token, claims["exp"]


async def token_endpoint(request: Request) -> JSONResponse:
    """Issue a token for a demo user and one MCP server."""
    # A full OAuth 2.1 flow has a login and a consent page. Here the caller is
    # trusted to name the user.
    body = await request.json()
    user_name = body.get("user", "")
    resource = body.get("resource", "")
    ttl = int(body.get("ttl_sec", TOKEN_TTL_SEC))

    user = db.fetchone("SELECT sub, role, scopes FROM users WHERE login = %s", (user_name,))
    if user is None or not resource:
        return JSONResponse({"error": "invalid_request"}, status_code=400)

    token, exp = issue_token(
        resource=resource,
        sub=user["sub"],
        role=user["role"],
        scopes=list(user["scopes"]),
        ttl_sec=ttl,
    )
    return JSONResponse({"access_token": token, "token_type": "Bearer", "expires_at": exp})


async def jwks_endpoint(request: Request) -> JSONResponse:
    """Return the issuer's public keys as a JSON Web Key Set (JWKS)."""
    return JSONResponse({"keys": [_PUBLIC_JWK]})


def issuer_routes() -> list[Route]:
    return [
        Route("/token", token_endpoint, methods=["POST"]),
        Route("/jwks.json", jwks_endpoint, methods=["GET"]),
    ]
