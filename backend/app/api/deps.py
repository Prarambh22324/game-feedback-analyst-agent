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
from app.tools.base import ToolContext


@dataclass
class Services:
    settings: Settings
    ctx: ToolContext
    agent: Agent
    chat_slots: asyncio.Semaphore = field(init=False)

    def __post_init__(self) -> None:
        self.chat_slots = asyncio.Semaphore(self.settings.max_concurrent_chats)


def get_services(request: Request) -> Services:
    return request.app.state.services


SvcDep = Annotated[Services, Depends(get_services)]
