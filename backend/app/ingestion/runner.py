"""Runs review syncs for the API process: on a schedule (SYNC_INTERVAL_HOURS > 0) and on
demand (POST /api/admin/sync). The heavy pieces (sentiment model, language detector) load on
the first sync, so an API that never syncs never loads them.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from app.config import Settings
from app.ingestion.patches import load_games, load_patches
from app.ingestion.steam_client import SteamReviewClient
from app.ingestion.sync import SyncBusy, sync_all, to_json
from app.tools.base import ToolContext

log = logging.getLogger(__name__)


class SyncRunner:
    def __init__(
        self,
        settings: Settings,
        ctx: ToolContext,
        on_change: Callable[[], None] | None = None,
        client_factory: Callable[[], Any] | None = None,
        classifier_factory: Callable[[], Any] | None = None,
        english_factory: Callable[[], Callable[[str], bool]] | None = None,
    ):
        self.settings, self.ctx, self.on_change = settings, ctx, on_change
        self._client_factory = client_factory or (
            lambda: SteamReviewClient(
                delay_s=settings.steam_request_delay_s, timeout_s=settings.steam_timeout_s
            )
        )
        self._classifier_factory = classifier_factory
        self._english_factory = english_factory
        self._classifier = None
        self._english = None
        self.task: asyncio.Task | None = None
        self.last: dict[str, Any] | None = None

    @property
    def running(self) -> bool:
        return self.task is not None and not self.task.done()

    async def _models(self):
        if self._classifier is None:
            if self._classifier_factory:
                self._classifier = self._classifier_factory()
            else:
                from app.models.sentiment import SentimentClassifier

                s = self.settings
                self._classifier = await asyncio.to_thread(
                    SentimentClassifier,
                    s.sentiment_model,
                    device=s.ml_device,
                    batch_size=s.ml_batch_size,
                )
        if self._english is None:
            if self._english_factory:
                self._english = self._english_factory()
            else:
                from app.ingestion.clean import make_english_detector

                self._english = await asyncio.to_thread(make_english_detector)
        return self._classifier, self._english

    async def run(self, only: str | None = None, trigger: str = "manual") -> dict[str, Any]:
        s = self.settings
        record: dict[str, Any] = {
            "trigger": trigger,
            "game": only,
            "started_at": datetime.now(UTC).isoformat(),
        }
        try:
            classifier, english = await self._models()
            games = load_games(s.data_dir / "games.yaml")
            ppath = s.data_dir / "patches.yaml"
            patches = load_patches(ppath, {g.slug for g in games}) if ppath.exists() else []
            maker = self.ctx.sessionmaker
            client = self._client_factory()
            try:
                results = await sync_all(
                    maker.kw["bind"],
                    maker,
                    client,
                    games,
                    patches,
                    embedder=self.ctx.embedder,
                    classifier=classifier,
                    is_english=english,
                    raw_dir=s.raw_dir,
                    only=only,
                    max_pages=s.sync_max_pages,
                )
            finally:
                if hasattr(client, "aclose"):
                    await client.aclose()
            record["results"] = to_json(results)
            if any(r.changed for r in results) and self.on_change:
                self.on_change()
        except SyncBusy as exc:
            record["error"] = str(exc)
        except Exception as exc:
            log.exception("review sync failed")
            record["error"] = f"{exc.__class__.__name__}: {exc}"[:300]
        record["finished_at"] = datetime.now(UTC).isoformat()
        self.last = record
        log.info("review sync: %s", record)
        return record

    def start(self, only: str | None = None, trigger: str = "manual") -> bool:
        """Start a sync in the background; False if one is already running here."""
        if self.running:
            return False
        self.task = asyncio.create_task(self.run(only, trigger))
        return True

    async def schedule(self, interval_h: float) -> None:
        """Sync every interval_h hours. The first run waits one interval, so restarting the
        API does not hit Steam."""
        while True:
            await asyncio.sleep(interval_h * 3600)
            if self.start(trigger="schedule"):
                await self.task
