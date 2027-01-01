"""Fit complaint clusters per game (replaces that game's previous run).

    uv run python -m scripts.cluster [--game fallout76]

Re-run after a large ingestion or sync; the tools always read the latest run.
"""

from __future__ import annotations

import argparse
import asyncio
import time

from sqlalchemy import text

from app.db.session import get_engine, session_scope
from app.tools.clustering import fit_game_clusters


async def main(game: str | None) -> None:
    async with session_scope() as s:
        rows = (await s.execute(text("SELECT id, slug FROM games ORDER BY slug"))).all()
    for gid, slug in rows:
        if game and slug != game:
            continue
        t0 = time.perf_counter()
        async with session_scope() as s:
            fit = await fit_game_clusters(s, gid)
        secs = time.perf_counter() - t0
        print(
            f"\n{slug}: {fit.n} complaints, k={fit.k}, "
            f"silhouette {fit.silhouette:.3f} ({secs:.0f}s)"
        )
        async with session_scope() as s:
            cl = await s.execute(
                text(
                    "SELECT c.size, c.top_terms, round(100 * avg(r.voted_up::int)) FROM clusters c "
                    "JOIN cluster_members m ON m.cluster_id = c.id "
                    "JOIN reviews r ON r.review_id = m.review_id "
                    "WHERE c.run_id = :r GROUP BY c.id ORDER BY c.size DESC"
                ),
                {"r": fit.run_id},
            )
            for size, terms, rec in cl:
                print(f"  {size:5d}  rec {rec:3.0f}%  {', '.join(terms)}")
    await get_engine().dispose()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--game")
    asyncio.run(main(p.parse_args().game))
