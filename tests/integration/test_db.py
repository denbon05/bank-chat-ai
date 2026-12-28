"""The connection pool of core.db on a real Postgres."""
import psycopg
import pytest

from core import db


def read_backend_pid() -> int:
    """Return the id of the Postgres process that serves the pool's connection."""
    backend_row = db.fetchone("select pg_backend_pid() as pid")
    assert backend_row is not None
    return backend_row["pid"]


def test_connection_is_reused_until_the_server_ends_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """After a restart of Postgres the next query gets a new connection, not an error."""
    dsn = str(db.POOL.conninfo)
    with db.build_pool(dsn) as pool:
        monkeypatch.setattr(db, "POOL", pool)
        # A query that comes before the first connection is ready makes the pool open a second one.
        pool.wait()
        first_pid = read_backend_pid()
        assert read_backend_pid() == first_pid
        with psycopg.connect(dsn) as other_connection:
            other_connection.execute("select pg_terminate_backend(%s)", (first_pid,))
        assert read_backend_pid() != first_pid
