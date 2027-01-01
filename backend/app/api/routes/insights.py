"""Insight endpoints for the dashboard. Fix-first uses the same scoring as the agent's
cluster_complaints tool (app.insights.fix_first), so the panel and the agent agree."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.api.deps import SvcDep
from app.insights.fix_first import FixFirstResult, fix_first
from app.tools.base import ToolError, read_only, resolve_game, resolve_patch

router = APIRouter(prefix="/api/insights", tags=["insights"])


@router.get("/fix-first", response_model=FixFirstResult)
async def fix_first_ranking(game: str, svc: SvcDep, patch: str = "latest"):
    try:
        async with svc.ctx.session() as session, session.begin():
            await read_only(session)
            g = await resolve_game(session, game)
            p = await resolve_patch(session, g, patch)
            return await fix_first(session, g, p)
    except ToolError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
