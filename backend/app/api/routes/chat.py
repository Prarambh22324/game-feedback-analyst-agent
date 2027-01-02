"""POST /api/chat -> SSE stream of agent events (run_started, tool_call_start, tool_call_end,
token, verify_start, final, error, done). EventSource only supports GET, so the frontend reads
this POST stream with fetch() and a ReadableStream.

In demo mode (DEMO_MODE=true) a question that has a cached answer is replayed at no model
cost. A live question must pass, in order: the per-client hourly limit, the global hourly
limit and the daily spending cap. A refusal further down gives back the quota already taken.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.api.deps import Services, SvcDep
from app.api.sse import sse_stream
from app.demo import budget
from app.demo.cache import cacheable, get_cached, put_cached, question_key, replay
from app.demo.ratelimit import client_id

router = APIRouter(prefix="/api", tags=["chat"])
SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    game: str | None = Field(
        None,
        pattern=r"^[a-z0-9_-]{1,40}$",
        description="Slug of the game the user is looking at; a hint, not a filter.",
    )


def build_question(req: ChatRequest) -> str:
    q = req.question.strip()
    if req.game:
        # The hint is restricted to a slug pattern, so it cannot carry instructions; an unknown
        # slug just produces a tool error the model can read.
        return f"{q}\n\n(The user is currently viewing game: {req.game.strip()})"
    return q


def too_many(detail: str, retry_after: int) -> HTTPException:
    return HTTPException(
        status_code=429, detail=detail, headers={"Retry-After": str(max(1, retry_after))}
    )


async def _events(items: list[dict]) -> AsyncIterator[dict]:
    for e in items:
        yield e


async def demo_gate(req: ChatRequest, request: Request, svc: Services) -> list[dict] | None:
    """Returns cached events to replay, or None to run live; raises when refused."""
    s, lim = svc.settings, svc.limits
    cid = client_id(request, s.trusted_proxy_hops)
    async with svc.ctx.session() as session:
        cached = await get_cached(
            session, question_key(req.question, req.game), s.answer_cache_ttl_hours
        )
    if cached is not None:
        if not lim.cheap.hit(cid):
            raise too_many("Too many requests. Try again later.", lim.cheap.retry_after(cid))
        return replay(cached)
    if not lim.live.hit(cid):
        raise too_many(
            f"You have used your {s.demo_live_per_hour} live "
            f"question{'' if s.demo_live_per_hour == 1 else 's'} for this hour. "
            "The example questions still answer instantly.",
            lim.live.retry_after(cid),
        )
    if not lim.global_live.hit("all"):
        lim.live.undo(cid)
        raise too_many(
            "The demo is busy. The example questions still answer instantly.",
            lim.global_live.retry_after("all"),
        )
    async with svc.ctx.session() as session:
        state = await budget.today(session, s)
    if not state.ok:
        lim.live.undo(cid)
        lim.global_live.undo("all")
        now = datetime.now(UTC)
        midnight = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        raise HTTPException(
            status_code=503,
            detail="Today's model budget for the demo is used up. The example questions still "
            "work, and live questions reopen at 00:00 UTC.",
            headers={"Retry-After": str(int((midnight - now).total_seconds()))},
        )
    return None


@router.post("/chat")
async def chat(req: ChatRequest, request: Request, svc: SvcDep) -> StreamingResponse:
    demo = svc.settings.demo_mode
    if demo:
        cached = await demo_gate(req, request, svc)
        if cached is not None:
            return StreamingResponse(
                sse_stream(_events(cached)), media_type="text/event-stream", headers=SSE_HEADERS
            )
    try:
        await asyncio.wait_for(svc.chat_slots.acquire(), svc.settings.chat_queue_timeout_s)
    except TimeoutError:
        busy = "The analyst is busy with another question. Try again shortly."
        raise too_many(busy, 10) from None

    async def recorded() -> AsyncIterator[dict]:
        seen: list[dict] = []
        async for ev in svc.agent.run(build_question(req), source="demo" if demo else "api"):
            if ev.get("type") != "token":
                seen.append(ev)
            yield ev
        if demo and cacheable(seen):
            async with svc.ctx.session() as session, session.begin():
                await put_cached(
                    session,
                    question_key(req.question, req.game),
                    svc.agent.model,
                    req.question,
                    req.game,
                    seen,
                )

    async def body():
        try:
            async for chunk in sse_stream(recorded()):
                yield chunk
        finally:
            svc.chat_slots.release()

    return StreamingResponse(body(), media_type="text/event-stream", headers=SSE_HEADERS)
