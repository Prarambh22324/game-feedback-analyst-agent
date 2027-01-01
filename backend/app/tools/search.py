"""Tool 1: review search with game / patch / date / sentiment filters.

Three modes, compared later on 20 labelled queries (precision@5); the winner becomes the
default via SEARCH_MODE:
- semantic: pgvector cosine distance on BGE embeddings (HNSW index). Filters are applied with
  pgvector's iterative index scan, so a selective filter still returns k rows instead of the
  few that survive from the first ef_search candidates.
- keyword: Postgres full-text search. Query lexemes are OR-ed (natural-language questions
  rarely have every word in one review) and ranked with ts_rank_cd.
- hybrid: Reciprocal Rank Fusion of the two top-50 lists, score = sum 1/(60 + rank). RRF
  uses ranks only, so the two incomparable score scales never have to be calibrated.
"""

from __future__ import annotations

import asyncio
from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.tools.base import (
    SentimentLabel,
    SliceFilter,
    ToolContext,
    ToolError,
    ToolResult,
    fetch_reviews,
    read_only,
    resolve_game,
    slice_where,
)

SearchMode = Literal["semantic", "keyword", "hybrid"]
RRF_K = 60
CANDIDATES = 50


class SearchInput(SliceFilter):
    query: str = Field(..., min_length=2, max_length=300, description="What to look for.")
    game: str | None = Field(None, description="Game slug or name. Omit to search all games.")
    sentiment: SentimentLabel | None = Field(None, description="Only reviews with this sentiment.")
    recommended: bool | None = Field(None, description="true = thumbs up, false = thumbs down.")
    k: int = Field(8, ge=1, le=15, description="Number of reviews to return (max 15).")


class SearchResult(ToolResult):
    query: str
    mode: SearchMode
    filters: dict
    returned: int


class _Built(BaseModel):
    where: list[str]
    params: dict


async def _build(session: AsyncSession, args: SearchInput) -> tuple[_Built, dict]:
    params: dict = {}
    game = await resolve_game(session, args.game) if args.game else None
    where, patch = await slice_where(session, game, args, params)
    if args.sentiment:
        where.append("r.sentiment_label = :sentiment")
        params["sentiment"] = args.sentiment
    if args.recommended is not None:
        where.append("r.voted_up = :recommended")
        params["recommended"] = args.recommended
    shown = {
        "game": game.slug if game else "all",
        "patch": patch.version if patch else None,
        "date_from": args.date_from.isoformat() if args.date_from else None,
        "date_to": args.date_to.isoformat() if args.date_to else None,
        "sentiment": args.sentiment,
        "recommended": args.recommended,
    }
    return _Built(where=where, params=params), {k: v for k, v in shown.items() if v is not None}


def _vec_literal(v) -> str:
    return "[" + ",".join(f"{float(x):.6f}" for x in v) + "]"


async def semantic_ids(
    session: AsyncSession, b: _Built, qvec, limit: int
) -> list[tuple[int, float]]:
    await session.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))
    await session.execute(text("SET LOCAL hnsw.ef_search = 100"))
    # relaxed_order can return rows slightly out of order; the outer query re-sorts.
    sql = f"""
      WITH hits AS MATERIALIZED (
        SELECT r.review_id, r.embedding <=> CAST(:qvec AS vector) AS dist
        FROM reviews r
        WHERE {" AND ".join(b.where)} AND r.embedding IS NOT NULL
        ORDER BY r.embedding <=> CAST(:qvec AS vector)
        LIMIT :limit
      )
      SELECT review_id, 1 - dist AS sim FROM hits ORDER BY dist
    """
    rows = await session.execute(
        text(sql), {**b.params, "qvec": _vec_literal(qvec), "limit": limit}
    )
    return [(r[0], float(r[1])) for r in rows]


async def keyword_ids(
    session: AsyncSession, b: _Built, query: str, limit: int
) -> list[tuple[int, float]]:
    # plainto_tsquery drops stop words and stems; swapping & for | makes it an OR query.
    sql = f"""
      WITH q AS (
        SELECT NULLIF(replace(plainto_tsquery('english', :q)::text, '&', '|'), '')::tsquery AS tq
      )
      SELECT r.review_id, ts_rank_cd(r.tsv, q.tq, 32) AS rank
      FROM reviews r, q
      WHERE {" AND ".join(b.where)} AND q.tq IS NOT NULL AND r.tsv @@ q.tq
      ORDER BY rank DESC, r.review_id
      LIMIT :limit
    """
    rows = await session.execute(text(sql), {**b.params, "q": query, "limit": limit})
    return [(r[0], float(r[1])) for r in rows]


def rrf(*ranked: list[tuple[int, float]], k: int = RRF_K) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for lst in ranked:
        for rank, (rid, _) in enumerate(lst, start=1):
            scores[rid] = scores.get(rid, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


async def search_reviews(
    ctx: ToolContext, args: SearchInput, mode: SearchMode | None = None
) -> SearchResult:
    mode = mode or ctx.settings.search_mode
    cap = min(args.k, ctx.settings.max_reviews_per_llm_call)
    qvec = None
    if mode in ("semantic", "hybrid"):
        if ctx.embedder is None:
            raise ToolError("Semantic search is unavailable (no embedding model loaded).")
        # Model inference is CPU-bound: keep it off the event loop.
        qvec = await asyncio.to_thread(ctx.embedder.embed_query, args.query)

    async with ctx.session() as session, session.begin():
        await read_only(session)
        built, shown = await _build(session, args)
        if mode == "semantic":
            ranked = await semantic_ids(session, built, qvec, cap)
        elif mode == "keyword":
            ranked = await keyword_ids(session, built, args.query, cap)
        else:
            sem = await semantic_ids(session, built, qvec, CANDIDATES)
            kw = await keyword_ids(session, built, args.query, CANDIDATES)
            ranked = rrf(sem, kw)[:cap]
        reviews = await fetch_reviews(session, [i for i, _ in ranked], dict(ranked))

    result = SearchResult(
        query=args.query, mode=mode, filters=shown, returned=len(reviews), reviews=reviews
    )
    if not reviews:
        result.notes.append("No reviews matched. Try a broader query or fewer filters.")
    return result
