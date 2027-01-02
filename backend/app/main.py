"""FastAPI app. Models load once at startup (the embedder takes ~10 s cold), then every
request reuses them.

    uv run uvicorn app.main:app --port 8000
"""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

from app.agent.loop import Agent
from app.api.deps import Services, SvcDep
from app.api.routes import admin, chat, data, demo, insights, reports
from app.config import Settings, get_settings
from app.db.session import get_engine, get_sessionmaker
from app.models.embeddings import Embedder
from app.models.providers import make_chat_model
from app.tools.base import ToolContext

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
log = logging.getLogger("app")


async def build_services(settings: Settings) -> Services:
    embedder = Embedder(settings.embed_model, settings.ml_device, settings.ml_batch_size)
    await asyncio.to_thread(embedder.embed_query, "warm up")
    ctx = ToolContext(sessionmaker=get_sessionmaker(), settings=settings, embedder=embedder)
    agent = Agent(
        ctx, make_chat_model(settings), provider=settings.llm_provider, model=settings.llm_model
    )
    return Services(settings=settings, ctx=ctx, agent=agent)


def create_app(services: Services | None = None) -> FastAPI:
    """With `services`, the app uses them as given (tests). Without, it builds the real ones
    at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if services is None:
            app.state.services = await build_services(get_settings())
            log.info("services ready")
        else:
            app.state.services = services
        svc: Services = app.state.services
        interval = svc.settings.sync_interval_hours
        scheduler = asyncio.create_task(svc.sync.schedule(interval)) if interval > 0 else None
        yield
        if scheduler:
            scheduler.cancel()
        if services is None:
            await get_engine().dispose()

    settings = services.settings if services else get_settings()
    app = FastAPI(title="Game Feedback Analyst", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )
    app.include_router(chat.router)
    app.include_router(data.router)
    app.include_router(reports.router)
    app.include_router(insights.router)
    app.include_router(demo.router)
    app.include_router(admin.router)

    @app.get("/health", tags=["health"])
    async def health(svc: SvcDep) -> dict:
        out = {
            "db": "down",
            "llm": "unknown",
            "provider": svc.settings.llm_provider,
            "model": svc.settings.llm_model,
        }
        try:
            async with svc.ctx.session() as s:
                await s.execute(text("SELECT 1"))
            out["db"] = "ok"
        except Exception as exc:
            out["db"] = f"down ({exc.__class__.__name__})"
        if svc.settings.llm_provider == "ollama":
            try:
                async with httpx.AsyncClient(timeout=3) as client:
                    r = await client.get(f"{svc.settings.ollama_base_url}/api/tags")
                names = {m["name"] for m in r.json().get("models", [])}
                out["llm"] = "ok" if svc.settings.llm_model in names else "model not pulled"
            except Exception as exc:
                out["llm"] = f"down ({exc.__class__.__name__})"
        else:
            out["llm"] = "configured" if svc.settings.gemini_api_key else "missing key"
        out["status"] = (
            "ok" if out["db"] == "ok" and out["llm"] in ("ok", "configured") else "degraded"
        )
        return out

    return app


app = create_app()
