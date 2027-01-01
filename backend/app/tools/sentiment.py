"""Tool 2: sentiment analysis over precomputed per-review sentiment.

The classifier already ran at ingestion, so this tool is pure SQL aggregation: counts, rates
and averages are never computed by the LLM. Groups below MIN_SAMPLE reviews are flagged.
It also returns a few of the most-helpful negative and positive reviews in the slice, so a
claim built on these numbers still has reviews to cite.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy import text

from app.tools.base import (
    MIN_SAMPLE,
    REVIEW_COLUMNS,
    REVIEW_JOINS,
    SliceFilter,
    ToolContext,
    ToolResult,
    read_only,
    resolve_game,
    review_from_row,
    slice_where,
)

GroupBy = Literal["patch", "month", "game", "overall"]
BEFORE_FIRST = "(before first listed patch)"


class SentimentInput(SliceFilter):
    game: str | None = Field(None, description="Game slug or name. Omit to cover all games.")
    group_by: GroupBy = Field(
        "patch", description="patch = per version, month = per calendar month, game, or overall."
    )
    examples: int = Field(3, ge=0, le=5, description="Example reviews per side (neg/pos).")


class SentimentGroup(BaseModel):
    group: str
    reviews: int
    pct_recommended: float
    avg_sentiment: float
    pct_negative: float
    pct_neutral: float
    pct_positive: float
    low_sample: bool


class SentimentResult(ToolResult):
    game: str
    group_by: GroupBy
    filters: dict
    groups: list[SentimentGroup]


_GROUP_SQL = {
    # (select expression, order expression)
    "patch": (
        f"COALESCE(p.version, '{BEFORE_FIRST}')",
        "min(COALESCE(p.released_at, '-infinity'))",
    ),
    "month": ("to_char(date_trunc('month', r.updated_at AT TIME ZONE 'UTC'), 'YYYY-MM')", "1"),
    "game": ("g.slug", "1"),
    "overall": ("'all'", "1"),
}


async def analyze_sentiment(ctx: ToolContext, args: SentimentInput) -> SentimentResult:
    async with ctx.session() as session, session.begin():
        await read_only(session)
        params: dict = {}
        game = await resolve_game(session, args.game) if args.game else None
        where, patch = await slice_where(session, game, args, params)
        group_by = args.group_by
        if group_by == "patch" and game is None:
            group_by = "game"  # patch versions are per game; fall back to one row per game
        sel, order = _GROUP_SQL[group_by]
        w = " AND ".join(where)
        rows = await session.execute(
            text(f"""
              SELECT {sel} AS grp,
                     count(*) AS n,
                     avg(r.voted_up::int) AS rec,
                     avg(r.sentiment_score) AS sent,
                     avg((r.sentiment_label = 'negative')::int) AS neg,
                     avg((r.sentiment_label = 'neutral')::int) AS neu,
                     avg((r.sentiment_label = 'positive')::int) AS pos
              {REVIEW_JOINS}
              WHERE {w}
              GROUP BY 1
              ORDER BY {order}, 1
            """),
            params,
        )
        groups = [
            SentimentGroup(
                group=r.grp,
                reviews=r.n,
                pct_recommended=round(float(r.rec) * 100, 1),
                avg_sentiment=round(float(r.sent), 3),
                pct_negative=round(float(r.neg) * 100, 1),
                pct_neutral=round(float(r.neu) * 100, 1),
                pct_positive=round(float(r.pos) * 100, 1),
                low_sample=r.n < MIN_SAMPLE,
            )
            for r in rows
        ]

        examples = []
        if args.examples:
            ex = await session.execute(
                text(f"""
                  (SELECT {REVIEW_COLUMNS} {REVIEW_JOINS}
                   WHERE {w} AND r.sentiment_label = 'negative'
                   ORDER BY r.votes_helpful DESC NULLS LAST, r.review_id LIMIT :n)
                  UNION ALL
                  (SELECT {REVIEW_COLUMNS} {REVIEW_JOINS}
                   WHERE {w} AND r.sentiment_label = 'positive'
                   ORDER BY r.votes_helpful DESC NULLS LAST, r.review_id LIMIT :n)
                """),
                {**params, "n": args.examples},
            )
            examples = [review_from_row(r) for r in ex]

    shown = {
        "patch": patch.version if patch else None,
        "date_from": args.date_from.isoformat() if args.date_from else None,
        "date_to": args.date_to.isoformat() if args.date_to else None,
    }
    result = SentimentResult(
        game=game.slug if game else "all",
        group_by=group_by,
        filters={k: v for k, v in shown.items() if v},
        groups=groups,
        reviews=examples,
    )
    result.notes.append(
        "avg_sentiment is P(positive) - P(negative) from a local classifier, range -1..1. "
        "Examples are the most-helpful-voted negative and positive reviews in the slice."
    )
    if not groups:
        result.notes.append("No reviews in this slice.")
    if any(g.low_sample for g in groups):
        result.notes.append(f"Groups with fewer than {MIN_SAMPLE} reviews are low_sample.")
    return result
