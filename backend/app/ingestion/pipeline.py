"""Ingestion pipeline: fetch -> clean -> load -> assign patches -> process.

Every step can be re-run safely:
- fetch writes a raw snapshot file atomically (temp file, then rename).
- load upserts on review_id. Unchanged reviews are skipped. Edited reviews (new text hash)
  are updated and marked for reprocessing.
- assign_patches is a single UPDATE that recomputes patch_id from patches.yaml.
- process handles only rows with processed_at IS NULL, committing each batch, so an
  interrupted run picks up where it stopped.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import delete, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import Game, Patch, Review
from app.ingestion.clean import in_sample
from app.ingestion.patches import ASSIGN_PATCHES_SQL, GameSpec, PatchSpec
from app.ingestion.steam_client import SteamReviewClient

log = logging.getLogger(__name__)


# ---------- raw snapshot files ----------


def raw_path(raw_dir: Path, slug: str) -> Path:
    return raw_dir / f"{slug}.jsonl.gz"


def write_raw(path: Path, records: list[dict[str, Any]], meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    path.with_name(path.name.replace(".jsonl.gz", ".meta.json")).write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )


def read_raw(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


async def fetch_game(
    client: SteamReviewClient, game: GameSpec, raw_dir: Path, max_pages: int | None = None
) -> int:
    since = datetime(
        game.fetch_since.year, game.fetch_since.month, game.fetch_since.day, tzinfo=UTC
    )
    records = []
    async for rec in client.iter_reviews(game.steam_appid, since=since, max_pages=max_pages):
        records.append(rec)
        if len(records) % 2000 == 0:
            log.info("%s: %d reviews fetched so far", game.slug, len(records))
    write_raw(
        raw_path(raw_dir, game.slug),
        records,
        {
            "slug": game.slug,
            "steam_appid": game.steam_appid,
            "fetched_at": datetime.now(UTC).isoformat(),
            "since": since.isoformat(),
            "count": len(records),
            "oldest": min((r["created_at"] for r in records), default=None),
            "newest": max((r["created_at"] for r in records), default=None),
        },
    )
    return len(records)


# ---------- games and patches ----------


async def upsert_games(session: AsyncSession, games: list[GameSpec]) -> dict[str, int]:
    for g in games:
        stmt = pg_insert(Game).values(steam_appid=g.steam_appid, name=g.name, slug=g.slug)
        stmt = stmt.on_conflict_do_update(
            index_elements=[Game.slug], set_={"name": g.name, "steam_appid": g.steam_appid}
        )
        await session.execute(stmt)
    rows = await session.execute(select(Game.slug, Game.id))
    return {slug: gid for slug, gid in rows.all()}


async def sync_patches(
    session: AsyncSession, patches: list[PatchSpec], game_ids: dict[str, int]
) -> int:
    """Make the patches table match patches.yaml exactly (the file is the source of truth)."""
    for p in patches:
        stmt = pg_insert(Patch).values(
            game_id=game_ids[p.game],
            version=p.version,
            released_at=p.released_at,
            source_url=p.source_url,
        )
        stmt = stmt.on_conflict_do_update(
            index_elements=[Patch.game_id, Patch.version],
            set_={"released_at": p.released_at, "source_url": p.source_url},
        )
        await session.execute(stmt)
    for slug, gid in game_ids.items():
        keep = [p.version for p in patches if p.game == slug]
        await session.execute(
            delete(Patch).where(Patch.game_id == gid, Patch.version.not_in(keep or [""]))
        )
    return len(patches)


async def assign_patches(session: AsyncSession, game_id: int) -> None:
    await session.execute(text(ASSIGN_PATCHES_SQL), {"game_id": game_id})


# ---------- reviews ----------


@dataclass
class LoadStats:
    new: int = 0
    edited: int = 0  # text changed: re-embedded and re-scored
    verdict_changed: int = 0  # same text, thumb flipped: counts and complaint status change
    unchanged: int = 0
    duplicate_of_existing: int = 0
    changed_ids: list[int] = field(default_factory=list, repr=False)  # new, edited, flipped


def _row(rec: dict[str, Any], game_id: int) -> dict[str, Any]:
    return {
        "review_id": rec["review_id"],
        "game_id": game_id,
        "text": rec["text"],
        "text_hash": rec["text_hash"],
        "voted_up": rec["voted_up"],
        "playtime_at_review_min": rec.get("playtime_at_review_min"),
        "created_at": datetime.fromisoformat(rec["created_at"]),
        "updated_at": datetime.fromisoformat(rec["updated_at"]),
        "votes_helpful": rec.get("votes_helpful"),
    }


async def load_reviews(
    session: AsyncSession, game_id: int, records: list[dict[str, Any]], chunk: int = 1000
) -> LoadStats:
    """Upsert cleaned records. Text is the only field whose change triggers reprocessing."""
    stats = LoadStats()
    existing = await session.execute(
        select(Review.review_id, Review.text_hash, Review.voted_up).where(Review.game_id == game_id)
    )
    id_to_hash: dict[int, str] = {}
    hash_to_id: dict[str, int] = {}
    id_to_vote: dict[int, bool] = {}
    for rid, h, up in existing.all():
        id_to_hash[rid] = h
        hash_to_id[h] = rid
        id_to_vote[rid] = up

    inserts: list[dict[str, Any]] = []
    vote_updates: list[dict[str, Any]] = []
    for rec in records:
        rid, h = rec["review_id"], rec["text_hash"]
        owner = hash_to_id.get(h)
        if rid in id_to_hash:
            if id_to_hash[rid] == h:
                # Same text: keep the embedding and sentiment, but take the current thumb,
                # vote count and last-edit time (patch assignment uses it).
                if bool(rec["voted_up"]) != id_to_vote[rid]:
                    stats.verdict_changed += 1
                    stats.changed_ids.append(rid)
                else:
                    stats.unchanged += 1
                vote_updates.append(
                    {
                        "review_id": rid,
                        "votes_helpful": rec.get("votes_helpful"),
                        "voted_up": bool(rec["voted_up"]),
                        "updated_at": datetime.fromisoformat(rec["updated_at"]),
                    }
                )
                continue
            if owner is not None and owner != rid:
                stats.duplicate_of_existing += 1
                continue
            row = _row(rec, game_id)
            await session.execute(
                update(Review)
                .where(Review.review_id == rid)
                .values(
                    text=row["text"],
                    text_hash=h,
                    updated_at=row["updated_at"],
                    voted_up=row["voted_up"],
                    votes_helpful=row["votes_helpful"],
                    sentiment_label=None,
                    sentiment_score=None,
                    sentiment_model=None,
                    embedding=None,
                    embedding_model=None,
                    processed_at=None,
                )
            )
            hash_to_id.pop(id_to_hash[rid], None)
            id_to_hash[rid], hash_to_id[h] = h, rid
            stats.edited += 1
            stats.changed_ids.append(rid)
            continue
        if owner is not None:
            stats.duplicate_of_existing += 1
            continue
        inserts.append(_row(rec, game_id))
        id_to_hash[rid], hash_to_id[h] = h, rid
        stats.new += 1
        stats.changed_ids.append(rid)

    for i in range(0, len(inserts), chunk):
        await session.execute(
            pg_insert(Review).values(inserts[i : i + chunk]).on_conflict_do_nothing()
        )
    if vote_updates:
        await session.execute(update(Review), vote_updates)  # bulk UPDATE by primary key
    return stats


async def prune_to_sample(session: AsyncSession, game_id: int, sample_rate: float) -> int:
    """Delete this game's reviews that fall outside the current sample.

    Sampling is a pure function of review_id, so lowering sample_rate and re-running load
    gives exactly the rows a fresh load at that rate would.
    """
    if sample_rate >= 1.0:
        return 0
    ids = (
        await session.execute(select(Review.review_id).where(Review.game_id == game_id))
    ).scalars()
    drop = [rid for rid in ids if not in_sample(rid, sample_rate)]
    for i in range(0, len(drop), 5000):
        await session.execute(delete(Review).where(Review.review_id.in_(drop[i : i + 5000])))
    return len(drop)


# ---------- sentiment + embeddings ----------


async def process_pending(
    sessionmaker: async_sessionmaker[AsyncSession],
    embedder,
    classifier,
    batch_size: int = 256,
    game_id: int | None = None,
) -> int:
    """Compute embeddings and sentiment for unprocessed rows, one committed batch at a time."""
    done = 0
    while True:
        async with sessionmaker() as session:
            q = select(Review.review_id, Review.text).where(Review.processed_at.is_(None))
            if game_id is not None:
                q = q.where(Review.game_id == game_id)
            rows = (await session.execute(q.order_by(Review.review_id).limit(batch_size))).all()
            if not rows:
                return done
            texts = [t for _, t in rows]
            vectors = embedder.embed_passages(texts)
            sentiments = classifier.predict(texts)
            now = datetime.now(UTC)
            await session.execute(
                update(Review),
                [
                    {
                        "review_id": rid,
                        "embedding": vec.tolist(),
                        "embedding_model": embedder.model_name,
                        "sentiment_label": s.label,
                        "sentiment_score": s.score,
                        "sentiment_model": classifier.model_name,
                        "processed_at": now,
                    }
                    for (rid, _), vec, s in zip(rows, vectors, sentiments, strict=True)
                ],
            )
            await session.commit()
            done += len(rows)
            log.info("processed %d reviews", done)


def stats_to_dict(stats: LoadStats) -> dict[str, int]:
    d = asdict(stats)
    d.pop("changed_ids")
    return d
