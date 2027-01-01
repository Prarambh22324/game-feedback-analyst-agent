"""Read endpoints for the dashboard: games, one review (citation click), chart data, run trace.

Chart numbers come from the same analyze_sentiment tool the agent uses, so the chart and the
agent's answers can never disagree.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from sqlalchemy import text

from app.api.deps import SvcDep
from app.tools.base import ToolError
from app.tools.sentiment import SentimentGroup, SentimentInput, analyze_sentiment

router = APIRouter(prefix="/api", tags=["data"])


class PatchOut(BaseModel):
    version: str
    released_at: datetime
    reviews: int


class GameOut(BaseModel):
    slug: str
    name: str
    steam_appid: int
    reviews: int
    patches: list[PatchOut]


class ReviewDetail(BaseModel):
    review_id: int
    game: str
    game_name: str
    patch: str | None
    text: str
    recommended: bool
    playtime_h: float | None
    votes_helpful: int | None
    created_at: datetime
    updated_at: datetime
    sentiment_label: str | None
    sentiment_score: float | None
    steam_url: str


class SentimentByPatch(BaseModel):
    game: str
    groups: list[SentimentGroup]


@router.get("/games", response_model=list[GameOut])
async def games(svc: SvcDep) -> list[GameOut]:
    async with svc.ctx.session() as s:
        rows = (
            await s.execute(
                text("""
                  SELECT g.id, g.slug, g.name, g.steam_appid,
                         (SELECT count(*) FROM reviews r WHERE r.game_id = g.id) AS n
                  FROM games g ORDER BY g.name
                """)
            )
        ).all()
        patches = (
            await s.execute(
                text("""
                  SELECT p.game_id, p.version, p.released_at, count(r.review_id) AS n
                  FROM patches p LEFT JOIN reviews r ON r.patch_id = p.id
                  GROUP BY p.id ORDER BY p.released_at
                """)
            )
        ).all()
    by_game: dict[int, list[PatchOut]] = {}
    for p in patches:
        by_game.setdefault(p.game_id, []).append(
            PatchOut(version=p.version, released_at=p.released_at, reviews=p.n)
        )
    return [
        GameOut(
            slug=g.slug,
            name=g.name,
            steam_appid=g.steam_appid,
            reviews=g.n,
            patches=by_game.get(g.id, []),
        )
        for g in rows
    ]


@router.get("/reviews/{review_id}", response_model=ReviewDetail)
async def review(review_id: int, svc: SvcDep) -> ReviewDetail:
    async with svc.ctx.session() as s:
        r = (
            await s.execute(
                text("""
                  SELECT r.*, g.slug, g.name AS game_name, g.steam_appid, p.version
                  FROM reviews r JOIN games g ON g.id = r.game_id
                  LEFT JOIN patches p ON p.id = r.patch_id
                  WHERE r.review_id = :id
                """),
                {"id": review_id},
            )
        ).one_or_none()
    if r is None:
        raise HTTPException(status_code=404, detail="Review not found")
    # The author's SteamID is never stored, so this links to the game's review page, not
    # to a profile.
    return ReviewDetail(
        review_id=r.review_id,
        game=r.slug,
        game_name=r.game_name,
        patch=r.version,
        text=r.text,
        recommended=r.voted_up,
        playtime_h=None
        if r.playtime_at_review_min is None
        else round(r.playtime_at_review_min / 60, 1),
        votes_helpful=r.votes_helpful,
        created_at=r.created_at,
        updated_at=r.updated_at,
        sentiment_label=r.sentiment_label,
        sentiment_score=r.sentiment_score,
        steam_url=f"https://steamcommunity.com/app/{r.steam_appid}/reviews/",
    )


@router.get("/stats/sentiment-by-patch", response_model=SentimentByPatch)
async def sentiment_by_patch(game: str, svc: SvcDep):
    try:
        res = await analyze_sentiment(
            svc.ctx, SentimentInput(game=game, group_by="patch", examples=0)
        )
    except ToolError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    return SentimentByPatch(game=res.game, groups=res.groups)


@router.get("/runs/{run_id}")
async def run_trace(run_id: uuid.UUID, svc: SvcDep) -> dict:
    async with svc.ctx.session() as s:
        run = (
            await s.execute(text("SELECT * FROM agent_runs WHERE id = :id"), {"id": run_id})
        ).one_or_none()
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")
        calls = (
            await s.execute(
                text("""
                  SELECT step, tool, args, result_summary, latency_ms, error
                  FROM tool_calls WHERE run_id = :id ORDER BY id
                """),
                {"id": run_id},
            )
        ).all()
    return {**dict(run._mapping), "tool_calls": [dict(c._mapping) for c in calls]}
