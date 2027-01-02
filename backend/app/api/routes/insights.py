"""Insight endpoints for the dashboard. Fix-first uses the same scoring as the agent's
cluster_complaints tool (app.insights.fix_first), so the panel and the agent agree. Spike
alerts use the same significance test as compare_patches."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from app.api.deps import SvcDep
from app.insights.fix_first import FixFirstResult, fix_first
from app.insights.spikes import SpikeHistoryRow, SpikeReport, spike_history, spike_report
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


@router.get("/spikes", response_model=SpikeReport)
async def spikes(
    game: str, svc: SvcDep, patch: str = "latest", days: int | None = Query(None, ge=0, le=365)
):
    """Spike alerts for one patch against the one before it. `days` replays what the
    detector would have said that many days after the patch's release."""
    try:
        async with svc.ctx.session() as session, session.begin():
            await read_only(session)
            g = await resolve_game(session, game)
            p = await resolve_patch(session, g, patch)
            return await spike_report(session, g, p, days)
    except ToolError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None


@router.get("/spikes/history", response_model=list[SpikeHistoryRow])
async def spikes_history(game: str, svc: SvcDep):
    try:
        async with svc.ctx.session() as session, session.begin():
            await read_only(session)
            return await spike_history(session, await resolve_game(session, game))
    except ToolError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
