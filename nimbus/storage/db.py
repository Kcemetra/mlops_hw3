from __future__ import annotations

from pathlib import Path

from pgvector.psycopg import register_vector, register_vector_async
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool, ConnectionPool

from nimbus.config import ROOT_DIR, get_settings

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


def _configure_sync_conn(conn) -> None:
    conn.row_factory = dict_row
    try:
        register_vector(conn)
    except Exception:
        pass


async def _configure_async_conn(conn) -> None:
    conn.row_factory = dict_row
    try:
        await register_vector_async(conn)
    except Exception:
        pass


def create_sync_pool(database_url: str | None = None, max_size: int = 8) -> ConnectionPool:
    dsn = database_url or get_settings().database_url
    return ConnectionPool(
        conninfo=dsn,
        min_size=1,
        max_size=max_size,
        open=True,
        configure=_configure_sync_conn,
        kwargs={"autocommit": False},
    )


def create_async_pool(database_url: str | None = None, max_size: int = 20) -> AsyncConnectionPool:
    dsn = database_url or get_settings().database_url
    return AsyncConnectionPool(
        conninfo=dsn,
        min_size=1,
        max_size=max_size,
        open=False,
        configure=_configure_async_conn,
        kwargs={"autocommit": False},
    )


def init_schema_sync(conn) -> None:
    sql = SCHEMA_PATH.read_text(encoding="utf-8")
    with conn.cursor() as cur:
        cur.execute(sql)
    conn.commit()
    register_vector(conn)


async def init_schema_async(conn) -> None:
    sql = SCHEMA_PATH.read_text(encoding="utf-8")
    async with conn.cursor() as cur:
        await cur.execute(sql)
    await conn.commit()
    await register_vector_async(conn)


def resolve_path(rel_or_abs: str | Path) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else ROOT_DIR / p
