"""A session's access tokens, one per MCP server."""
from __future__ import annotations

import httpx2 as httpx
import jwt as pyjwt

from core import config


class AccessTokens:
    """The access tokens of one user, by resource key."""

    def __init__(self, user_name: str) -> None:
        self.user_name = user_name
        # With one token for all, any server could call the others as the user.
        self._tokens: dict[str, str] = {}
        self._claims: dict[str, dict] = {}

    async def claims(self, resource_key: str) -> dict:
        """Return the claims of the token for this server."""
        if resource_key not in self._claims:
            await self.get(resource_key)
        return self._claims[resource_key]

    async def get(self, resource_key: str) -> str:
        """Return the token for this server, requesting it on the first call."""
        if resource_key not in self._tokens:
            await self._request(resource_key)
        return self._tokens[resource_key]

    async def refresh(self, resource_key: str) -> str:
        """Replace the token for this server and return the new one."""
        self._tokens.pop(resource_key, None)
        self._claims.pop(resource_key, None)
        token = await self.get(resource_key)
        return token

    async def _request(self, resource_key: str) -> None:
        resource = config.RESOURCES[resource_key]
        async with httpx.AsyncClient(trust_env=False, timeout=10) as client:
            r = await client.post(
                f"{config.ISSUER_URL}/token",
                json={"resource": resource, "user": self.user_name, "ttl_sec": config.TOKEN_TTL_SEC},
            )
            r.raise_for_status()
            token = r.json()["access_token"]
        self._tokens[resource_key] = token
        self._claims[resource_key] = pyjwt.decode(token, options={"verify_signature": False})
