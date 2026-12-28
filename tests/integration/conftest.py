"""A throwaway Postgres, which needs Docker, and a stub guardrail for the tests of this folder."""
from collections.abc import Iterator

import pytest
from testcontainers.community.postgres import PostgresContainer

from api.adapters import guardrail_client
from core import db
from tests.integration.stubs import StubGuardrail

# The image of docker-compose.yml: the tables need its pgvector extension.
POSTGRES_IMAGE = "pgvector/pgvector:pg16"


# Not for the whole run: the e2e tests read the running stack's database.
@pytest.fixture(name="postgres", scope="package", autouse=True)
def start_postgres() -> Iterator[None]:
    """Start Postgres, point core.db at it and create the tables."""
    # Without a driver the address is a plain postgresql://, which psycopg reads.
    with (
        PostgresContainer(POSTGRES_IMAGE, driver=None) as container,
        db.build_pool(container.get_connection_url()) as container_pool,
        pytest.MonkeyPatch.context() as package_monkeypatch,
    ):
        package_monkeypatch.setattr(db, "POOL", container_pool)
        db.migrate()
        yield


# For every test: a turn would otherwise ask the guardrail that may be running on this machine.
@pytest.fixture(name="guardrail", autouse=True)
def stub_guardrail(monkeypatch: pytest.MonkeyPatch) -> StubGuardrail:
    """Put a stub in place of the guardrail's client."""
    guardrail = StubGuardrail()
    monkeypatch.setattr(guardrail_client, "check", guardrail.check)
    return guardrail
