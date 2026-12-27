"""A throwaway Postgres for the tests of this folder; it needs Docker."""
from collections.abc import Iterator

import pytest
from testcontainers.community.postgres import PostgresContainer

from core import db

# The image of docker-compose.yml: the tables need its pgvector extension.
POSTGRES_IMAGE = "pgvector/pgvector:pg16"


# Not for the whole run: the e2e tests read the running stack's database.
@pytest.fixture(name="postgres", scope="package", autouse=True)
def start_postgres() -> Iterator[None]:
    """Start Postgres, point core.db at it and create the tables."""
    # Without a driver the address is a plain postgresql://, which psycopg reads.
    with (
        PostgresContainer(POSTGRES_IMAGE, driver=None) as container,
        pytest.MonkeyPatch.context() as package_monkeypatch,
    ):
        package_monkeypatch.setattr(db, "PG_DSN", container.get_connection_url())
        db.migrate()
        yield
