"""PostgreSQL connection and small query helpers (psycopg2)."""

import os

import psycopg2
import psycopg2.extras

DEFAULT_URL = "postgresql://postgres@127.0.0.1:5432/pricing_audit"
SCHEMA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sql", "schema.sql")


def connect(url: str | None = None):
    conn = psycopg2.connect(url or os.environ.get("DATABASE_URL", DEFAULT_URL))
    conn.autocommit = False
    return conn


def execute_nonquery(conn, query: str, params=None) -> int:
    with conn.cursor() as cur:
        cur.execute(query, params)
        return cur.rowcount


def execute_query(conn, query: str, params=None) -> list[dict]:
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(query, params)
        return [dict(r) for r in cur.fetchall()]


def init_schema(conn, path: str = SCHEMA) -> None:
    """Create every table and view. Drops existing data."""
    with open(path, encoding="utf-8") as f, conn.cursor() as cur:
        cur.execute(f.read())
    conn.commit()
