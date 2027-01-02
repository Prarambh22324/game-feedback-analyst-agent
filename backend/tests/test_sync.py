"""Review sync: only new or edited reviews, topics kept stable, one sync at a time, admin API."""

from __future__ import annotations

import asyncio
import json
from datetime import date

import numpy as np
import pytest
from sqlalchemy import text

from app.ingestion.clean import text_hash
from app.ingestion.patches import GameSpec
from app.ingestion.runner import SyncRunner
from app.ingestion.sync import LOCK_KEY, OVERLAP, SyncBusy, sync_all
from app.models.sentiment import SentimentResult
from tests.test_api import make_client  # noqa: F401  (client fixture)
from tests.test_tools_db import CRASH, POS, SERVER, ctx, fake_vec  # noqa: F401

SPEC = GameSpec(slug="g1", name="Game One", steam_appid=1, fetch_since=date(2025, 1, 1))


class FakeEmbedder:
    model_name = "fake-embed"

    def embed_passages(self, texts):
        return np.array([fake_vec(t, i) for i, t in enumerate(texts)])

    def embed_query(self, q):
        return fake_vec(q, 0)


class FakeClassifier:
    model_name = "fake-sentiment"

    def predict(self, texts):
        bad = ("crash", "server", "awful", "broken")
        return [
            SentimentResult("negative", -0.8)
            if any(w in t.lower() for w in bad)
            else SentimentResult("positive", 0.8)
            for t in texts
        ]


def english(t: str) -> bool:
    return not t.startswith("Das ")


def rec(rid, txt, up, when):
    return {
        "review_id": rid,
        "appid": 1,
        "text": txt,
        "voted_up": up,
        "playtime_at_review_min": 60,
        "created_at": "2025-01-05T00:00:00+00:00",
        "updated_at": when,
        "votes_helpful": 3,
    }


WHEN = "2025-04-20T12:00:00+00:00"  # after every seeded review, inside patch 1.1
BATCH = [
    rec(2001, "Server disconnect again and again, awful netcode", False, WHEN),  # new complaint
    rec(2002, "Beautiful planets and great exploration with friends", True, WHEN),  # new praise
    rec(1001, "Now the game will crash on startup every time, broken", False, WHEN),  # edited
    rec(1041, f"{POS} (review 1041)", False, WHEN),  # same text, thumb flipped to down
    rec(1042, f"{POS} (review 1042)", True, WHEN),  # unchanged
    rec(2003, "Das Spiel ist wirklich schlecht und stürzt ständig ab", False, WHEN),
    rec(2004, "ok", True, WHEN),
]


class FakeSteam:
    def __init__(self, records, fail=False, gate: asyncio.Event | None = None):
        self.records, self.fail, self.gate, self.calls = records, fail, gate, []

    async def iter_reviews(self, appid, *, since, filter, max_pages=None):
        self.calls.append({"appid": appid, "since": since, "filter": filter})
        if self.gate:
            await self.gate.wait()
        if self.fail:
            raise RuntimeError("steam is down")
        for r in self.records:
            yield r

    async def aclose(self):
        pass


@pytest.fixture
async def synced_db(ctx, maker):  # noqa: F811
    """The seeded DB with hashes as a real load computes them, plus two cached answers."""
    async with maker() as s, s.begin():
        rows = (await s.execute(text("SELECT review_id, text FROM reviews"))).all()
        await s.execute(
            text("UPDATE reviews SET text_hash = :h WHERE review_id = :i"),
            [{"h": text_hash(t), "i": i} for i, t in rows],
        )
        for key, example in (("a" * 64, True), ("b" * 64, False)):
            await s.execute(
                text("INSERT INTO answer_cache VALUES (:k, 'm', CAST(:r AS jsonb), now())"),
                {"k": key, "r": json.dumps({"example": example, "events": []})},
            )
    return ctx


async def run_sync(maker, client, **kw):
    return await sync_all(
        maker.kw["bind"],
        maker,
        client,
        [SPEC],
        [],
        embedder=FakeEmbedder(),
        classifier=FakeClassifier(),
        is_english=english,
        raw_dir=kw.pop("raw_dir"),
        **kw,
    )


async def membership(maker, rid):
    async with maker() as s:
        return (
            await s.execute(
                text("""SELECT c.label FROM cluster_members m JOIN clusters c ON c.id = m.cluster_id
                        WHERE m.review_id = :r"""),
                {"r": rid},
            )
        ).scalar()


async def test_sync_takes_only_new_and_changed_reviews(synced_db, maker, tmp_path):
    async with maker() as s:
        newest = (await s.execute(text("SELECT max(updated_at) FROM reviews"))).scalar()
        before_1041 = (
            await s.execute(
                text("SELECT processed_at, embedding::text FROM reviews WHERE review_id = 1041")
            )
        ).one()
        server_label = await membership(maker, 1056)
        crash_label = await membership(maker, 1077)
    client = FakeSteam(BATCH)
    [r] = await run_sync(maker, client, raw_dir=tmp_path)

    assert client.calls[0]["filter"] == "updated"
    assert client.calls[0]["since"] == newest - OVERLAP  # no sync yet: newest review we hold
    assert (r.fetched, r.kept) == (7, 5)
    assert r.dropped == {"not_english": 1, "near_empty": 1}
    assert (r.new, r.edited, r.verdict_changed, r.unchanged) == (2, 1, 1, 1)
    assert r.processed == 3  # 2 new + 1 edited; the flip is not re-embedded
    assert r.error is None and r.cache_cleared == 1
    assert list((tmp_path / "sync").glob("g1-*.jsonl.gz"))  # raw snapshot kept

    async with maker() as s:
        rows = {
            x.review_id: x
            for x in (
                await s.execute(
                    text("""
                SELECT r.review_id, r.voted_up, r.sentiment_label, r.processed_at, r.embedding::text AS e,
                       p.version FROM reviews r LEFT JOIN patches p ON p.id = r.patch_id
                WHERE r.review_id IN (1001, 1041, 2001, 2002)""")
                )
            ).all()
        }
        cached = (await s.execute(text("SELECT question_hash FROM answer_cache"))).scalars().all()
        state = (await s.execute(text("SELECT * FROM sync_state"))).one()
    # edited review: re-scored, and it now counts under the patch of its edit date
    assert rows[1001].sentiment_label == "negative" and rows[1001].version == "1.1 Big Update"
    # flipped thumb: new verdict, same embedding and processing time
    assert rows[1041].voted_up is False
    assert (rows[1041].processed_at, rows[1041].e) == tuple(before_1041)
    # topics: the new server complaint joins the server topic, the edit joins the crash topic,
    # the flipped review is now a complaint with a topic, the praise has none
    assert await membership(maker, 2001) == server_label
    assert await membership(maker, 1001) == crash_label
    assert await membership(maker, 1041) is not None
    assert await membership(maker, 2002) is None
    assert cached == ["a" * 64]  # preloaded example kept, the live answer dropped
    assert (state.last_new, state.last_edited) == (2, 2)

    # A second run over the same reviews changes nothing and starts from the recorded sync.
    client2 = FakeSteam(BATCH)
    [again] = await run_sync(maker, client2, raw_dir=tmp_path)
    assert client2.calls[0]["since"] == state.last_synced_at - OVERLAP
    assert again.changed == 0 and again.unchanged == 5 and again.processed == 0
    assert again.cache_cleared == 0


async def test_cluster_sizes_follow_assignments(synced_db, maker, tmp_path):
    await run_sync(maker, FakeSteam(BATCH), raw_dir=tmp_path)
    async with maker() as s:
        bad = (
            await s.execute(
                text("""
            SELECT count(*) FROM clusters c
            WHERE size <> (SELECT count(*) FROM cluster_members m WHERE m.cluster_id = c.id)
        """)
            )
        ).scalar()
    assert bad == 0


async def test_one_sync_at_a_time(synced_db, maker, tmp_path):
    engine = maker.kw["bind"]
    async with engine.connect() as other:
        await other.execute(text("SELECT pg_advisory_lock(:k)"), {"k": LOCK_KEY})
        with pytest.raises(SyncBusy):
            await run_sync(maker, FakeSteam(BATCH), raw_dir=tmp_path)
        await other.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": LOCK_KEY})
        await other.commit()
    [r] = await run_sync(maker, FakeSteam([]), raw_dir=tmp_path)
    assert r.error is None


async def test_a_failed_game_does_not_advance_its_window(synced_db, maker, tmp_path):
    [r] = await run_sync(maker, FakeSteam(BATCH, fail=True), raw_dir=tmp_path)
    assert "steam is down" in r.error
    async with maker() as s:
        assert (await s.execute(text("SELECT count(*) FROM sync_state"))).scalar() == 0


# ---------------------------------------------------------------- admin endpoint


def runner_for(svc, client):
    changed = []
    r = SyncRunner(
        svc.settings,
        svc.ctx,
        on_change=lambda: changed.append(True),
        client_factory=lambda: client,
        classifier_factory=FakeClassifier,
        english_factory=lambda: english,
    )
    svc.ctx.embedder = FakeEmbedder()
    return r, changed


async def test_admin_sync_needs_a_token_and_runs_once(
    make_client,  # noqa: F811
    synced_db,
    tmp_path,
    monkeypatch,
):
    client, svc = make_client()
    assert (await client.post("/api/admin/sync")).status_code == 404  # no token: endpoint off

    client, svc = make_client(admin_token="s3cret", data_dir=tmp_path)
    (tmp_path / "games.yaml").write_text(
        "games:\n  - {slug: g1, name: Game One, steam_appid: 1, fetch_since: '2025-01-01'}\n",
        "utf-8",
    )
    gate = asyncio.Event()
    svc.sync, changed = runner_for(svc, FakeSteam(BATCH, gate=gate))
    bad = await client.post("/api/admin/sync", headers={"Authorization": "Bearer nope"})
    assert bad.status_code == 401
    auth = {"Authorization": "Bearer s3cret"}
    assert (await client.post("/api/admin/sync", headers=auth)).status_code == 202
    assert (await client.post("/api/admin/sync", headers=auth)).status_code == 409  # running
    gate.set()
    await svc.sync.task
    status = (await client.get("/api/admin/sync", headers=auth)).json()
    assert status["running"] is False and status["last"]["trigger"] == "admin"
    [g] = status["last"]["results"]
    assert g["game"] == "g1" and g["new"] == 2 and g["changed"] == 4
    assert changed == [True]  # the agent's games/patches list is rebuilt


async def test_scheduler_waits_one_interval_then_syncs(
    synced_db,
    make_client,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    _, svc = make_client(data_dir=tmp_path)
    (tmp_path / "games.yaml").write_text(
        "games:\n  - {slug: g1, name: Game One, steam_appid: 1, fetch_since: '2025-01-01'}\n",
        "utf-8",
    )
    runner, _ = runner_for(svc, FakeSteam([]))
    slept = []

    async def fake_sleep(s):
        slept.append(s)
        if len(slept) > 1:
            raise asyncio.CancelledError

    monkeypatch.setattr("app.ingestion.runner.asyncio.sleep", fake_sleep)
    with pytest.raises(asyncio.CancelledError):
        await runner.schedule(6)
    assert slept == [6 * 3600, 6 * 3600]
    assert runner.last["trigger"] == "schedule" and runner.last["results"][0]["error"] is None
