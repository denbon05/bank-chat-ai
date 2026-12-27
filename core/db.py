"""Postgres: connections, queries and migrations."""
from __future__ import annotations

import sys
from typing import LiteralString

import psycopg

from core.config import PG_DSN, ROOT

DB_DIR = ROOT / "db"


def connect() -> psycopg.Connection:
    # Every query opens its own connection. That is enough for a demo; a busy
    # service would keep a pool of open connections.
    return psycopg.connect(PG_DSN)


def migrate() -> list[str]:
    """Apply db/*.sql in order and return the file names; safe to repeat."""
    applied = []
    with connect() as conn, conn.cursor() as cur:
        for sql_file in sorted(DB_DIR.glob("*.sql")):
            # Migrations are trusted SQL from this repository, not user input.
            cur.execute(sql_file.read_text(encoding="utf-8"))  # pyright: ignore[reportCallIssue, reportArgumentType]
            applied.append(sql_file.name)
        conn.commit()
    return applied


def _plain(row: tuple) -> tuple:
    """Return the row with every Decimal as a float: JSON has no Decimal."""
    from decimal import Decimal

    return tuple(float(x) if isinstance(x, Decimal) else x for x in row)


def fetchall(sql: LiteralString, params: tuple = ()) -> list[dict]:
    with connect() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        cols = [d.name for d in cur.description or []]
        return [dict(zip(cols, _plain(row))) for row in cur.fetchall()]


def fetchone(sql: LiteralString, params: tuple = ()) -> dict | None:
    rows = fetchall(sql, params)
    return rows[0] if rows else None


def execute(sql: LiteralString, params: tuple = ()) -> None:
    with connect() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        conn.commit()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "migrate":
        for name in migrate():
            print(f"ok: {name}")
    else:
        print("usage: python -m core.db migrate")
