"""Integration tests against a real Postgres+pgvector (TEST_DATABASE_URL). Skipped when unavailable.

The schema is rebuilt from scratch with the migration's own DDL, so these tests check the
actual SQL (upsert, edit detection, patch assignment), not a mock of it.
"""

import importlib
import os
from datetime import UTC, datetime

import pytest
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.db.models import Review
from app.ingestion.clean import text_hash
from app.ingestion.patches import GameSpec, PatchSpec, assign_version
from app.ingestion.pipeline import (
    assign_patches,
    load_reviews,
    process_pending,
    sync_patches,
    upsert_games,
)

TEST_URL = os.getenv("TEST_DATABASE_URL", "postgresql+asyncpg://gfa:gfa@localhost:5433/gfa_test")
pytestmark = pytest.mark.db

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
        pytest.skip(f"test database unavailable: {exc.__class__.__name__}")
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


GAME = GameSpec(slug="g1", name="Game One", steam_appid=1, fetch_since="2025-01-01")


def rec(rid, txt, created, updated=None):
    return {
        "review_id": rid,
        "text": txt,
        "text_hash": text_hash(txt),
        "voted_up": True,
        "playtime_at_review_min": 60,
        "created_at": created,
        "updated_at": updated or created,
        "votes_helpful": 0,
    }


async def test_load_is_idempotent_and_detects_edits(maker):
    async with maker() as s:
        ids = await upsert_games(s, [GAME])
        gid = ids["g1"]
        batch = [
            rec(1, "The servers crash constantly", "2025-02-01T00:00:00+00:00"),
            rec(2, "Great new base building", "2025-02-02T00:00:00+00:00"),
        ]
        st1 = await load_reviews(s, gid, batch)
        await s.commit()
        assert (st1.new, st1.edited, st1.unchanged) == (2, 0, 0)

        st2 = await load_reviews(s, gid, batch)  # same input again
        await s.commit()
        assert (st2.new, st2.edited, st2.unchanged) == (0, 0, 2)

        # mark both processed, then edit review 1
        await s.execute(
            text("UPDATE reviews SET processed_at = now(), sentiment_label = 'negative'")
        )
        edited = [
            rec(
                1,
                "Servers fixed, now it is fine",
                "2025-02-01T00:00:00+00:00",
                "2025-03-01T00:00:00+00:00",
            )
        ]
        st3 = await load_reviews(s, gid, edited)
        await s.commit()
        assert st3.edited == 1
        r1 = await s.get(Review, 1)
        await s.refresh(r1)
        assert r1.processed_at is None and r1.sentiment_label is None
        assert r1.text.startswith("Servers fixed")


async def test_duplicate_text_under_new_id_is_skipped(maker):
    async with maker() as s:
        gid = (await upsert_games(s, [GAME]))["g1"]
        await load_reviews(
            s, gid, [rec(1, "Same copypasta text here", "2025-02-01T00:00:00+00:00")]
        )
        st = await load_reviews(
            s, gid, [rec(9, "same COPYPASTA text here!", "2025-02-05T00:00:00+00:00")]
        )
        await s.commit()
        assert st.duplicate_of_existing == 1
        assert (await s.execute(text("SELECT count(*) FROM reviews"))).scalar() == 1


async def test_sql_patch_assignment_matches_reference(maker):
    patches = [
        PatchSpec(game="g1", version="1.0", released_at="2025-01-15"),
        PatchSpec(game="g1", version="2.0", released_at="2025-03-01"),
    ]
    stamps = [
        "2025-01-01T00:00:00+00:00",
        "2025-01-15T00:00:00+00:00",
        "2025-02-20T10:00:00+00:00",
        "2025-03-01T00:00:01+00:00",
    ]
    async with maker() as s:
        gid = (await upsert_games(s, [GAME]))["g1"]
        await sync_patches(s, patches, {"g1": gid})
        await load_reviews(
            s, gid, [rec(i, f"review number {i} text body", ts) for i, ts in enumerate(stamps)]
        )
        await assign_patches(s, gid)
        await s.commit()
        rows = (
            await s.execute(
                text(
                    "SELECT r.review_id, r.updated_at, p.version FROM reviews r "
                    "LEFT JOIN patches p ON p.id = r.patch_id ORDER BY r.review_id"
                )
            )
        ).all()
        for _, ts, version in rows:
            assert version == assign_version(ts, patches)
        assert [v for *_, v in rows] == [None, "1.0", "1.0", "2.0"]

        # Correcting the patch file reassigns without refetching
        await sync_patches(
            s, [PatchSpec(game="g1", version="2.0", released_at="2025-02-01")], {"g1": gid}
        )
        await assign_patches(s, gid)
        await s.commit()
        versions = (
            (
                await s.execute(
                    text(
                        "SELECT p.version FROM reviews r LEFT JOIN patches p ON p.id = r.patch_id "
                        "ORDER BY r.review_id"
                    )
                )
            )
            .scalars()
            .all()
        )
        assert versions == [None, None, "2.0", "2.0"]


class FakeEmbedder:
    model_name = "fake-embed"

    def embed_passages(self, texts):
        import numpy as np

        return np.ones((len(texts), 384), dtype="float32") / (384**0.5)


class FakeClassifier:
    model_name = "fake-sent"

    def predict(self, texts):
        from app.models.sentiment import SentimentResult

        return [SentimentResult("negative", -0.8) for _ in texts]


async def test_process_pending_only_touches_unprocessed_and_resumes(maker):
    async with maker() as s:
        gid = (await upsert_games(s, [GAME]))["g1"]
        await load_reviews(
            s,
            gid,
            [
                rec(i, f"review {i} about crashes and bugs", "2025-02-01T00:00:00+00:00")
                for i in range(5)
            ],
        )
        await s.commit()
    n = await process_pending(maker, FakeEmbedder(), FakeClassifier(), batch_size=2)
    assert n == 5
    assert await process_pending(maker, FakeEmbedder(), FakeClassifier()) == 0  # nothing left
    async with maker() as s:
        row = (await s.execute(select(Review).limit(1))).scalar_one()
        assert row.sentiment_label == "negative" and len(row.embedding) == 384
        assert row.processed_at <= datetime.now(UTC)


async def test_lowering_sample_rate_prunes_to_exact_fresh_sample(maker):
    from app.ingestion.clean import in_sample
    from app.ingestion.pipeline import prune_to_sample

    recs = [
        rec(i, f"review {i} mentions lag and crashes", "2025-02-01T00:00:00+00:00")
        for i in range(200)
    ]
    async with maker() as s:
        gid = (await upsert_games(s, [GAME]))["g1"]
        await load_reviews(s, gid, recs)
        dropped = await prune_to_sample(s, gid, 0.5)
        await s.commit()
        left = set((await s.execute(text("SELECT review_id FROM reviews"))).scalars())
    assert left == {i for i in range(200) if in_sample(i, 0.5)}
    assert dropped == 200 - len(left)
