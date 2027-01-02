"""Feature 4: scheduled sync of new or edited reviews only.

Per game:
1. Ask Steam for reviews sorted by last update (filter "updated"), newest first, and stop at
   the last successful sync minus an overlap. New and edited reviews both have a recent
   update time, so this one pass finds both without re-downloading the history.
2. Keep the pass as a raw snapshot (data/raw/sync/), so cleaning can be re-applied later.
3. Clean with the same rules and the same hash sample as the first load (same review, same
   decision), then upsert: new rows are inserted, edited text is re-embedded and re-scored,
   a flipped thumb updates counts without reprocessing, and unchanged rows are skipped.
4. Re-assign patches, embed and score only the rows marked for it, and place changed
   complaints in their nearest existing topic (no refit, so topics stay comparable).
5. Drop cached demo answers that are not preloaded examples (they may now be stale) and
   record the sync in sync_state.

A Postgres advisory lock means the in-app scheduler, the admin endpoint and the CLI never run
two syncs at once, even from different processes.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.ingestion.clean import clean_records
from app.ingestion.patches import GameSpec, PatchSpec
from app.ingestion.pipeline import (
    assign_patches,
    load_reviews,
    process_pending,
    sync_patches,
    upsert_games,
    write_raw,
)
from app.tools.clustering import assign_to_clusters

log = logging.getLogger(__name__)

OVERLAP = timedelta(hours=24)  # re-read a day before the last sync: cheap, and forgives skew
LOCK_KEY = 4_270_001  # pg advisory lock id for "review sync"


class SyncBusy(Exception):
    """Another sync holds the lock."""


@dataclass
class GameSync:
    game: str
    since: str
    fetched: int = 0
    kept: int = 0
    new: int = 0
    edited: int = 0
    verdict_changed: int = 0
    unchanged: int = 0
    duplicates: int = 0
    dropped: dict[str, int] = field(default_factory=dict)
    processed: int = 0
    topics_assigned: int = 0
    refit_suggested: bool = False
    cache_cleared: int = 0
    seconds: float = 0.0
    error: str | None = None

    @property
    def changed(self) -> int:
        return self.new + self.edited + self.verdict_changed


async def sync_since(session: AsyncSession, game_id: int, spec: GameSpec) -> datetime:
    """Last successful sync, else the newest review we hold, else fetch_since; minus overlap."""
    row = (
        await session.execute(
            text("""
              SELECT (SELECT last_synced_at FROM sync_state WHERE game_id = :g) AS synced,
                     (SELECT max(updated_at) FROM reviews WHERE game_id = :g) AS newest
            """),
            {"g": game_id},
        )
    ).one()
    start = row.synced or row.newest
    if start is None:
        d = spec.fetch_since
        return datetime(d.year, d.month, d.day, tzinfo=UTC)
    return start - OVERLAP


async def sync_game(
    sessionmaker: async_sessionmaker[AsyncSession],
    client,
    spec: GameSpec,
    game_id: int,
    *,
    embedder,
    classifier,
    is_english: Callable[[str], bool],
    raw_dir: Path,
    max_pages: int | None = None,
) -> GameSync:
    t0 = time.perf_counter()
    started = datetime.now(UTC)
    async with sessionmaker() as session:
        since = await sync_since(session, game_id, spec)
    res = GameSync(game=spec.slug, since=since.isoformat())
    records: list[dict[str, Any]] = [
        r
        async for r in client.iter_reviews(
            spec.steam_appid, since=since, filter="updated", max_pages=max_pages
        )
    ]
    res.fetched = len(records)
    if records:
        stamp = started.strftime("%Y%m%dT%H%M%SZ")
        write_raw(
            raw_dir / "sync" / f"{spec.slug}-{stamp}.jsonl.gz",
            records,
            {
                "slug": spec.slug,
                "filter": "updated",
                "since": since.isoformat(),
                "fetched_at": started.isoformat(),
                "count": len(records),
            },
        )
    cleaned = clean_records(records, is_english, sample_rate=spec.sample_rate)
    res.kept, res.dropped = len(cleaned.kept), dict(cleaned.dropped)
    async with sessionmaker() as session, session.begin():
        stats = await load_reviews(session, game_id, cleaned.kept)
        await assign_patches(session, game_id)
    res.new, res.edited = stats.new, stats.edited
    res.verdict_changed, res.unchanged = stats.verdict_changed, stats.unchanged
    res.duplicates = stats.duplicate_of_existing
    if stats.new or stats.edited:
        res.processed = await process_pending(sessionmaker, embedder, classifier, game_id=game_id)
    async with sessionmaker() as session, session.begin():
        assigned = await assign_to_clusters(session, game_id, stats.changed_ids)
        res.topics_assigned, res.refit_suggested = assigned.assigned, assigned.refit_suggested
        if res.changed:
            res.cache_cleared = (
                await session.execute(
                    text("DELETE FROM answer_cache WHERE NOT (response->>'example')::boolean")
                )
            ).rowcount
        await session.execute(
            text("""
              INSERT INTO sync_state (game_id, last_synced_at, last_new, last_edited)
              VALUES (:g, :t, :n, :e)
              ON CONFLICT (game_id) DO UPDATE SET last_synced_at = EXCLUDED.last_synced_at,
                last_new = EXCLUDED.last_new, last_edited = EXCLUDED.last_edited
            """),
            {"g": game_id, "t": started, "n": res.new, "e": res.edited + res.verdict_changed},
        )
    res.seconds = round(time.perf_counter() - t0, 1)
    return res


async def sync_all(
    engine: AsyncEngine,
    sessionmaker: async_sessionmaker[AsyncSession],
    client,
    games: list[GameSpec],
    patches: list[PatchSpec],
    *,
    embedder,
    classifier,
    is_english: Callable[[str], bool],
    raw_dir: Path,
    only: str | None = None,
    max_pages: int | None = None,
) -> list[GameSync]:
    """Sync every game (or `only` one) under the advisory lock. One game failing (Steam down,
    say) is recorded and the others still run; its sync_state is not advanced, so the next
    run retries the same window."""
    async with engine.connect() as lock_conn:
        got = (
            await lock_conn.execute(text("SELECT pg_try_advisory_lock(:k)"), {"k": LOCK_KEY})
        ).scalar()
        if not got:
            raise SyncBusy("another review sync is running")
        try:
            async with sessionmaker() as session, session.begin():
                ids = await upsert_games(session, games)
                if patches:  # an empty list would wipe the patches table
                    await sync_patches(session, patches, ids)  # pick up new patches.yaml entries
            out = []
            for spec in games:
                if only and spec.slug != only:
                    continue
                try:
                    out.append(
                        await sync_game(
                            sessionmaker,
                            client,
                            spec,
                            ids[spec.slug],
                            embedder=embedder,
                            classifier=classifier,
                            is_english=is_english,
                            raw_dir=raw_dir,
                            max_pages=max_pages,
                        )
                    )
                except Exception as exc:
                    log.exception("sync failed for %s", spec.slug)
                    out.append(
                        GameSync(
                            game=spec.slug, since="", error=f"{exc.__class__.__name__}: {exc}"[:300]
                        )
                    )
            return out
        finally:
            await lock_conn.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": LOCK_KEY})
            await lock_conn.commit()


def to_json(results: list[GameSync]) -> list[dict[str, Any]]:
    return [{**asdict(r), "changed": r.changed} for r in results]
