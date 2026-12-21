"""Async SQLAlchemy engine and session management (PostgreSQL/Neon + SQLite)."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from sqlalchemy import event
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from app.core.config import get_settings


class Base(DeclarativeBase):
    """Base declarative class for all ORM tables."""


def _normalize_db_url_and_args(raw_url: str) -> tuple[str, dict]:
    """Normalize PostgreSQL/Neon URLs for asyncpg SSL and SQLite fallback."""
    url = raw_url.strip()
    if url.startswith("postgres://"):
        url = "postgresql+asyncpg://" + url[len("postgres://") :]
    elif url.startswith("postgresql://") and "+asyncpg" not in url:
        url = "postgresql+asyncpg://" + url[len("postgresql://") :]

    connect_args: dict = {}
    if url.startswith("postgresql+asyncpg://"):
        parsed = urlparse(url)
        query_params = dict(parse_qsl(parsed.query))
        ssl_mode = query_params.pop("sslmode", None)
        query_params.pop("channel_binding", None)
        if ssl_mode in {"require", "verify-ca", "verify-full"}:
            connect_args["ssl"] = "require"
        rebuilt_query = urlencode(query_params)
        url = urlunparse(parsed._replace(query=rebuilt_query))
    return url, connect_args


def create_engine_from_url(raw_url: str) -> AsyncEngine:
    """Build an AsyncEngine tuned for either SQLite or PostgreSQL/Neon."""
    db_url, connect_args = _normalize_db_url_and_args(raw_url)
    if db_url.startswith("sqlite"):
        sqlite_engine = create_async_engine(db_url, echo=False, future=True)

        @event.listens_for(sqlite_engine.sync_engine, "connect")
        def _set_sqlite_pragmas(dbapi_conn, _connection_record) -> None:
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA synchronous=NORMAL")
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        return sqlite_engine

    return create_async_engine(
        db_url,
        echo=False,
        future=True,
        pool_size=5,
        max_overflow=5,
        pool_pre_ping=True,
        pool_recycle=280,
        connect_args=connect_args,
    )


_settings = get_settings()
engine: AsyncEngine = create_engine_from_url(_settings.DATABASE_URL)
AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency yielding a scoped async database session."""
    async with AsyncSessionLocal() as session:
        yield session


async def init_db() -> None:
    """Create tables directly (useful for local SQLite dev & tests; prod uses Alembic)."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
