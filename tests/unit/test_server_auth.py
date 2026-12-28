"""The token check of the MCP servers."""
import asyncio
import importlib

import pytest

from core.server_auth import JwtVerifier
from mock_bank import issuer


def test_tokens_of_a_restarted_issuer_are_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    """The issuer makes a new key at every start, and the running servers have to notice it."""
    verifier = JwtVerifier("http://bank/accounts")

    async def fetch_keys() -> None:
        verifier.jwks._keys = {issuer.KID: issuer._PUBLIC_JWK}

    monkeypatch.setattr(verifier.jwks, "_fetch", fetch_keys)

    def verify_new_token() -> dict | None:
        token, _expires_at = issuer.issue_token(
            resource=verifier.resource, sub="u_1", role="client", scopes=[], ttl_sec=60)
        return asyncio.run(verifier.verify_bearer(token))

    assert verify_new_token()
    importlib.reload(issuer)
    assert verify_new_token()
