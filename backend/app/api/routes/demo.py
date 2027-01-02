"""GET /api/demo/examples: the preloaded example questions (one list for the whole app),
whether each has a cached answer, and this client's remaining live questions. It exposes no
settings beyond the public limits, and never any key."""

from __future__ import annotations

from fastapi import APIRouter, Request
from pydantic import BaseModel

from app.api.deps import SvcDep
from app.demo import budget
from app.demo.cache import get_cached, load_examples, question_key
from app.demo.ratelimit import client_id

router = APIRouter(prefix="/api/demo", tags=["demo"])


class Example(BaseModel):
    id: str
    game: str
    question: str
    cached: bool


class DemoInfo(BaseModel):
    demo_mode: bool
    examples: list[Example]
    live_questions_left: int | None
    live_per_hour: int | None
    budget_ok: bool | None


@router.get("/examples", response_model=DemoInfo)
async def examples(request: Request, svc: SvcDep) -> DemoInfo:
    s = svc.settings
    raw = load_examples(s.demo_examples_path) if s.demo_examples_path.exists() else []
    out, ok = [], None
    async with svc.ctx.session() as session:
        for e in raw:
            cached = False
            if s.demo_mode:
                key = question_key(e["question"], e["game"])
                cached = await get_cached(session, key, s.answer_cache_ttl_hours) is not None
            out.append(Example(cached=cached, **e))
        if s.demo_mode:
            ok = (await budget.today(session, s)).ok
    left = None
    if s.demo_mode:
        left = svc.limits.live.remaining(client_id(request, s.trusted_proxy_hops))
    return DemoInfo(
        demo_mode=s.demo_mode,
        examples=out,
        live_questions_left=left,
        live_per_hour=s.demo_live_per_hour if s.demo_mode else None,
        budget_ok=ok,
    )
