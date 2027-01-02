"""Long-lived services, built once at startup and shared by all requests.

Tests build a Services object with fakes (scripted LLM, test database) and pass it to
create_app, so the routes run unchanged without a model or the real data.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Annotated

from fastapi import Depends, Request

from app.agent.loop import Agent
from app.config import Settings
from app.demo.ratelimit import DemoLimits
from app.ingestion.runner import SyncRunner
from app.tools.base import ToolContext


@dataclass
class Services:
    settings: Settings
    ctx: ToolContext
    agent: Agent
    chat_slots: asyncio.Semaphore = field(init=False)
    limits: DemoLimits = field(init=False)
    sync: SyncRunner = field(init=False)

    def __post_init__(self) -> None:
        s = self.settings
        self.chat_slots = asyncio.Semaphore(s.max_concurrent_chats)
        self.limits = DemoLimits(
            s.demo_live_per_hour, s.demo_global_live_per_hour, s.demo_cheap_per_hour
        )
        self.sync = SyncRunner(s, self.ctx, on_change=self.agent.reset_catalog)


def get_services(request: Request) -> Services:
    return request.app.state.services


SvcDep = Annotated[Services, Depends(get_services)]
