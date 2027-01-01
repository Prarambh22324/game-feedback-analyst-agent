"""POST /api/chat -> SSE stream of agent events (run_started, tool_call_start, tool_call_end,
token, final, error, done). EventSource only supports GET, so the frontend reads this POST
stream with fetch() and a ReadableStream."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.api.deps import SvcDep
from app.api.sse import sse_stream

router = APIRouter(prefix="/api", tags=["chat"])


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


@router.post("/chat")
async def chat(req: ChatRequest, svc: SvcDep) -> StreamingResponse:
    try:
        await asyncio.wait_for(svc.chat_slots.acquire(), svc.settings.chat_queue_timeout_s)
    except TimeoutError:
        raise HTTPException(
            status_code=429,
            detail="The analyst is busy with another question. Try again shortly.",
            headers={"Retry-After": "10"},
        ) from None

    async def body():
        try:
            async for chunk in sse_stream(svc.agent.run(build_question(req), source="api")):
                yield chunk
        finally:
            svc.chat_slots.release()

    return StreamingResponse(
        body(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
