"""Ingestion CLI. Run from backend/:

    uv run python -m scripts.ingest fetch [--game SLUG] [--max-pages N]   # Steam -> data/raw
    uv run python -m scripts.ingest load                                  # raw -> clean -> DB
    uv run python -m scripts.ingest patches                               # re-sync patches.yaml
    uv run python -m scripts.ingest process                               # sentiment + embeddings
    uv run python -m scripts.ingest stats                                 # counts from the DB (SQL)
    uv run python -m scripts.ingest sync [--game SLUG] [--max-pages N]    # new/edited reviews only

Fetching is separate from loading, so the cleaning rules can be changed and re-applied to the
same raw snapshot without calling Steam again.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import time
from datetime import UTC, datetime

from sqlalchemy import text

from app.config import get_settings
from app.db.session import get_engine, get_sessionmaker, session_scope
from app.ingestion.clean import clean_records, make_english_detector
from app.ingestion.patches import load_games, load_patches
from app.ingestion.pipeline import (
    assign_patches,
    fetch_game,
    load_reviews,
    process_pending,
    prune_to_sample,
    raw_path,
    read_raw,
    stats_to_dict,
    sync_patches,
    upsert_games,
)
from app.ingestion.steam_client import SteamReviewClient

log = logging.getLogger("ingest")

# Model-loading chatter (Windows symlink notice, per-layer load reports) hides real progress.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")


def _games(slug: str | None):
    games = load_games(get_settings().data_dir / "games.yaml")
    if slug:
        games = [g for g in games if g.slug == slug]
        if not games:
            raise SystemExit(f"unknown game slug: {slug}")
    return games


def _patches(known: set[str]):
    path = get_settings().data_dir / "patches.yaml"
    if not path.exists():
        log.warning("data/patches.yaml not found: reviews will have no patch assigned")
        return []
    return load_patches(path, known)


async def cmd_fetch(args) -> None:
    s = get_settings()
    async with SteamReviewClient(delay_s=s.steam_request_delay_s, timeout_s=s.steam_timeout_s) as c:
        for g in _games(args.game):
            t0 = time.perf_counter()
            n = await fetch_game(c, g, s.raw_dir, max_pages=args.max_pages)
            log.info("%s: %d raw reviews in %.0fs", g.slug, n, time.perf_counter() - t0)


async def cmd_load(args) -> None:
    s = get_settings()
    games = _games(args.game)
    all_games = load_games(s.data_dir / "games.yaml")
    patches = _patches({g.slug for g in all_games})
    is_english = make_english_detector()
    report: dict = {"generated_at": datetime.now(UTC).isoformat(), "games": {}}

    async with session_scope() as session:
        game_ids = await upsert_games(session, all_games)
        await sync_patches(session, patches, game_ids)

    for g in games:
        path = raw_path(s.raw_dir, g.slug)
        if not path.exists():
            log.warning("%s: no raw file at %s, run fetch first", g.slug, path)
            continue
        records = read_raw(path)
        res = clean_records(records, is_english, sample_rate=g.sample_rate)
        async with session_scope() as session:
            stats = await load_reviews(session, game_ids[g.slug], res.kept)
            pruned = await prune_to_sample(session, game_ids[g.slug], g.sample_rate)
            await assign_patches(session, game_ids[g.slug])
        report["games"][g.slug] = {
            "raw": res.total_in,
            "dropped": dict(res.dropped),
            "kept": len(res.kept),
            "sample_rate": g.sample_rate,
            "load": {**stats_to_dict(stats), "pruned_out_of_sample": pruned},
        }
        log.info("%s: %s", g.slug, json.dumps(report["games"][g.slug]))

    out = s.data_dir / "ingest_report.json"
    if out.exists() and args.game:  # partial run: merge into the existing report
        old = json.loads(out.read_text(encoding="utf-8"))
        old["games"].update(report["games"])
        report["games"] = old["games"]
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("wrote %s", out)


async def cmd_patches(args) -> None:
    s = get_settings()
    all_games = load_games(s.data_dir / "games.yaml")
    patches = _patches({g.slug for g in all_games})
    async with session_scope() as session:
        game_ids = await upsert_games(session, all_games)
        await sync_patches(session, patches, game_ids)
        for gid in game_ids.values():
            await assign_patches(session, gid)
    log.info("synced %d patches and reassigned reviews", len(patches))


async def cmd_process(args) -> None:
    from app.models.embeddings import Embedder
    from app.models.sentiment import SentimentClassifier

    s = get_settings()
    embedder = Embedder(s.embed_model, device=s.ml_device, batch_size=s.ml_batch_size)
    classifier = SentimentClassifier(
        s.sentiment_model, device=s.ml_device, batch_size=s.ml_batch_size
    )
    t0 = time.perf_counter()
    n = await process_pending(get_sessionmaker(), embedder, classifier, batch_size=args.batch)
    dt = time.perf_counter() - t0
    log.info("processed %d reviews in %.0fs (%.1f/s)", n, dt, n / dt if dt else 0)


async def cmd_sync(args) -> None:
    from app.ingestion.sync import sync_all, to_json
    from app.models.embeddings import Embedder
    from app.models.sentiment import SentimentClassifier

    s = get_settings()
    games = load_games(s.data_dir / "games.yaml")
    patches = _patches({g.slug for g in games})
    embedder = Embedder(s.embed_model, device=s.ml_device, batch_size=s.ml_batch_size)
    classifier = SentimentClassifier(
        s.sentiment_model, device=s.ml_device, batch_size=s.ml_batch_size
    )
    async with SteamReviewClient(delay_s=s.steam_request_delay_s, timeout_s=s.steam_timeout_s) as c:
        results = await sync_all(
            get_engine(),
            get_sessionmaker(),
            c,
            games,
            patches,
            embedder=embedder,
            classifier=classifier,
            is_english=make_english_detector(),
            raw_dir=s.raw_dir,
            only=args.game,
            max_pages=args.max_pages or s.sync_max_pages,
        )
    for r in to_json(results):
        log.info("sync %s", json.dumps(r))


STATS_SQL = """
SELECT g.slug,
       COALESCE(p.version, '(before first patch)') AS version,
       MIN(p.released_at)::date AS released,
       COUNT(*) AS reviews,
       ROUND(AVG(r.voted_up::int)::numeric, 3) AS pct_recommended,
       ROUND(AVG(r.sentiment_score)::numeric, 3) AS avg_sentiment,
       SUM((r.processed_at IS NULL)::int) AS unprocessed
FROM reviews r
JOIN games g ON g.id = r.game_id
LEFT JOIN patches p ON p.id = r.patch_id
GROUP BY g.slug, p.version
ORDER BY g.slug, MIN(p.released_at) NULLS FIRST
"""


async def cmd_stats(args) -> None:
    async with session_scope() as session:
        rows = (await session.execute(text(STATS_SQL))).mappings().all()
    print(
        f"{'game':<15}{'version':<28}{'released':<12}{'reviews':>8}{'%rec':>7}{'sent':>8}{'todo':>6}"
    )
    for r in rows:
        print(
            f"{r['slug']:<15}{r['version'][:27]:<28}{str(r['released'] or ''):<12}"
            f"{r['reviews']:>8}{float(r['pct_recommended']):>7.2f}"
            f"{float(r['avg_sentiment'] if r['avg_sentiment'] is not None else 'nan'):>8.3f}"
            f"{r['unprocessed']:>6}"
        )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    for noisy in ("httpx", "httpx2", "huggingface_hub"):  # one line per request is noise
        logging.getLogger(noisy).setLevel(logging.WARNING)
    ap = argparse.ArgumentParser(prog="ingest")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--game")
    f.add_argument("--max-pages", type=int)
    ld = sub.add_parser("load")
    ld.add_argument("--game")
    sub.add_parser("patches")
    p = sub.add_parser("process")
    p.add_argument("--batch", type=int, default=1024)
    sub.add_parser("stats")
    sy = sub.add_parser("sync")
    sy.add_argument("--game")
    sy.add_argument("--max-pages", type=int)
    args = ap.parse_args()

    handler = {
        "fetch": cmd_fetch,
        "load": cmd_load,
        "patches": cmd_patches,
        "process": cmd_process,
        "stats": cmd_stats,
        "sync": cmd_sync,
    }[args.cmd]

    async def run() -> None:
        try:
            await handler(args)
        finally:
            await get_engine().dispose()

    asyncio.run(run())


if __name__ == "__main__":
    main()
