"""The connection pool of core.db on a real Postgres."""
from collections.abc import Iterator

import psycopg
import pytest
from psycopg_pool import ConnectionPool

from core import db


@pytest.fixture(name="pool")
def open_pool(monkeypatch: pytest.MonkeyPatch) -> Iterator[ConnectionPool]:
    """Give core.db a pool of its own for the test."""
    with db.build_pool(str(db.POOL.conninfo)) as pool:
        monkeypatch.setattr(db, "POOL", pool)
        yield pool


def fill_pool(pool: ConnectionPool) -> list[int]:
    """Open as many connections as the pool may have and return their ids on the server."""
    connections = [pool.getconn() for _ in range(db.POOL_MAX_SIZE)]
    for connection in connections:
        pool.putconn(connection)
    return [connection.info.backend_pid for connection in connections]


def read_backend_pid() -> int:
    """Return the id of the connection that serves a query."""
    backend_row = db.fetchone("select pg_backend_pid() as pid")
    assert backend_row is not None
    return backend_row["pid"]


def test_connections_are_reused_until_the_server_ends_them(pool: ConnectionPool) -> None:
    """After a restart of Postgres the next query gets a new connection, not an error."""
    pids = fill_pool(pool)
    assert read_backend_pid() in pids
    with psycopg.connect(str(pool.conninfo)) as other_connection:
        other_connection.execute("select pg_terminate_backend(pid) from unnest(%s::int[]) as pid", (pids,))
    assert read_backend_pid() not in pids


def test_query_survives_a_migration_of_its_table(pool: ConnectionPool) -> None:
    """The services keep their connections while make migrate changes the tables."""
    db.execute("create table migrated(id int)")
    # Often enough for psycopg to prepare the statement on every connection.
    for _ in range(10 * db.POOL_MAX_SIZE):
        db.fetchall("select * from migrated")
    db.execute("alter table migrated add column name text")
    for _ in range(db.POOL_MAX_SIZE):
        assert db.fetchall("select * from migrated") == []
    db.execute("drop table migrated")
