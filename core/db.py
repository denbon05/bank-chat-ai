"""Postgres: the process's connection pool, queries and migrations."""
from __future__ import annotations

import sys
from contextlib import AbstractContextManager
from typing import LiteralString

import psycopg
from psycopg_pool import ConnectionPool

from core.config import PG_DSN, ROOT

DB_DIR = ROOT / "db"

# A process runs a few queries at a time: its event loop's and its worker threads'.
POOL_MAX_SIZE = 4
# How long a query waits for a connection. Less than the 5 s the services wait for each other: the PDP
# decides without the database, and its answer must still come in time.
POOL_TIMEOUT_SEC = 3


def build_pool(dsn: str) -> ConnectionPool:
    """Return a pool of connections to the database, not opened yet."""
    def check_or_replace_all(connection: psycopg.Connection) -> None:
        """Raise if the connection is dead, and have the pool replace the others too."""
        try:
            ConnectionPool.check_connection(connection)
        except psycopg.OperationalError:
            # A restart of Postgres ends them all, and the pool pauses longer after each dead one.
            pool.drain()
            raise

    pool: ConnectionPool = ConnectionPool(
        dsn, min_size=1, max_size=POOL_MAX_SIZE, timeout=POOL_TIMEOUT_SEC, open=False,
        # A statement prepared on a connection that stays open fails after a migration of its table.
        kwargs={"prepare_threshold": None},
        # The pauses between its attempts to reconnect double. Given up early, they start again with
        # the next query, so the pool is back soon after a long outage.
        reconnect_timeout=POOL_TIMEOUT_SEC,
        check=check_or_replace_all,
    )
    return pool


# One per process, opened by its first query.
POOL = build_pool(PG_DSN)


def borrow_connection() -> AbstractContextManager[psycopg.Connection]:
    """Return a connection of the pool for a with block, which commits at its end or rolls back on an error."""
    POOL.open()  # does nothing once the pool is open
    return POOL.connection()


def migrate() -> list[str]:
    """Apply db/*.sql in order and return the file names; safe to repeat."""
    applied = []
    with borrow_connection() as conn, conn.cursor() as cur:
        for sql_file in sorted(DB_DIR.glob("*.sql")):
            # Migrations are trusted SQL from this repository, not user input.
            cur.execute(sql_file.read_text(encoding="utf-8"))  # pyright: ignore[reportCallIssue, reportArgumentType]
            applied.append(sql_file.name)
        conn.commit()
    return applied


def fetchall(sql: LiteralString, params: tuple = ()) -> list[dict]:
    with borrow_connection() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        cols = [d.name for d in cur.description or []]
        return [dict(zip(cols, row)) for row in cur.fetchall()]


def fetchone(sql: LiteralString, params: tuple = ()) -> dict | None:
    rows = fetchall(sql, params)
    return rows[0] if rows else None


def execute(sql: LiteralString, params: tuple = ()) -> None:
    with borrow_connection() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        conn.commit()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "migrate":
        for name in migrate():
            print(f"ok: {name}")
    else:
        print("usage: python -m core.db migrate")
