"""Shared fixtures. DB tests use a throwaway database (TEST_DATABASE_URL) whose schema is rebuilt
from the migration's own DDL for every test, so they exercise the real SQL."""

import importlib
import os

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

TEST_URL = os.getenv("TEST_DATABASE_URL", "postgresql+asyncpg://gfa:gfa@localhost:5433/gfa_test")

migration = importlib.import_module("app.db.migrations.versions.0001_initial")


@pytest.fixture
async def maker():
    engine = create_async_engine(TEST_URL)
    try:
        async with engine.begin() as conn:
            await conn.execute(text("DROP SCHEMA public CASCADE"))
            await conn.execute(text("CREATE SCHEMA public"))
            for stmt in (s.strip() for s in migration.UPGRADE.split(";")):
                if stmt:
                    await conn.execute(text(stmt))
    except (OSError, Exception) as exc:  # no server, no database, no pgvector
        await engine.dispose()
        # CI sets REQUIRE_TEST_DB so a broken database fails the run instead of skipping
        # every DB test and reporting green.
        if os.getenv("REQUIRE_TEST_DB"):
            pytest.fail(f"test database unavailable: {exc!r}")
        pytest.skip(f"test database unavailable: {exc.__class__.__name__}")
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()
