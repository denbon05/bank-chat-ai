"""The token check that each MCP server makes itself, trusting no caller."""
from __future__ import annotations

import httpx2 as httpx
import jwt
from cryptography.hazmat.primitives.asymmetric.rsa import RSAPublicKey
from jwt.algorithms import RSAAlgorithm
from mcp.server import MCPServer
from mcp.server.auth.provider import AccessToken, TokenVerifier
from mcp.server.auth.settings import AuthSettings
from pydantic import AnyHttpUrl

from core.config import ISSUER_URL
from core.logging import get_logger

logger = get_logger(__name__)


class JwkCache:
    """The issuer's public keys, fetched again when a token names an unknown one."""

    def __init__(self, jwks_url: str) -> None:
        self.jwks_url = jwks_url
        self._keys: dict[str, dict] = {}

    async def _fetch(self) -> None:
        async with httpx.AsyncClient(trust_env=False, timeout=10) as client:
            r = await client.get(self.jwks_url)
            r.raise_for_status()
        self._keys = {k["kid"]: k for k in r.json()["keys"] if k.get("use", "sig") == "sig"}

    async def get(self, kid: str | None) -> dict:
        if not self._keys or (kid and kid not in self._keys):
            await self._fetch()
        if kid is None and len(self._keys) == 1:  # no key id, but only one key to try
            return next(iter(self._keys.values()))
        return self._keys.get(kid, {}) if kid else {}  # {} means no key to verify with: a 401


class JwtVerifier(TokenVerifier):
    """Accepts only the issuer's tokens that were made for this server."""

    def __init__(self, resource: str) -> None:
        self.resource = resource
        self.jwks = JwkCache(f"{ISSUER_URL}/jwks.json")

    async def verify_bearer(self, token: str) -> dict | None:
        """Return the token's claims, or None if its signature, issuer, audience or expiry is wrong."""
        try:
            header = jwt.get_unverified_header(token)
            key = await self.jwks.get(header.get("kid"))
            if not key:
                return None
            public_key = RSAAlgorithm.from_jwk(key)
            if not isinstance(public_key, RSAPublicKey):  # the issuer publishes only public keys
                return None
            claims = jwt.decode(
                token,
                key=public_key,
                algorithms=["RS256"],
                audience=self.resource,
                issuer=ISSUER_URL,
            )
        except (jwt.PyJWTError, httpx.HTTPError) as error:
            # A bad token and an issuer that doesn't answer both end in a 401.
            logger.info("token_refused", resource=self.resource, error=repr(error))
            return None
        return claims

    async def verify_token(self, token: str) -> AccessToken | None:
        claims = await self.verify_bearer(token)
        if claims is None:
            return None
        return AccessToken(
            token=token,
            client_id="api",
            scopes=claims.get("scope", "").split(),
            expires_at=claims.get("exp"),
            resource=claims.get("aud"),
            subject=claims.get("sub"),
            claims=claims,
        )


def make_mcp_server(name: str, *, resource: str, instructions: str = ""):
    """Return an MCP server that refuses every request without a valid token made for it."""
    # The SDK does the refusing: its 401 links to a document that names the token
    # issuer (RFC 9728).
    server = MCPServer(
        name=name,
        instructions=instructions or None,
        # The SDK sets the root logger to this level, its INFO by default: every HTTP request would be a line.
        log_level="WARNING",
        auth=AuthSettings(
            issuer_url=AnyHttpUrl(ISSUER_URL),
            resource_server_url=AnyHttpUrl(resource),
            validate_token_resource=True,
        ),
        token_verifier=JwtVerifier(resource),
    )
    return server
