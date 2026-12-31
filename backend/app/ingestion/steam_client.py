"""Client for Steam's public review API.

Endpoint: GET https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/?input_json=...
Valve retired the old store.steampowered.com/appreviews/<appid> endpoint in late October 2026;
it now 302-redirects to the store home page. The review objects are the same, but the payload
is wrapped in {"response": {...}} and the options are numeric enums. No API key is needed;
anonymous calls share a lower rate limit and get 429 when throttled, which we retry.

- filter "recent"  (1) -> sorted by creation time, newest first (initial backfill)
- filter "updated" (2) -> sorted by last-update time, newest first (incremental sync, later)
- Pagination is cursor-based. Steam sometimes returns the same cursor again, so a repeated
  cursor ends the loop.

Data minimization: author SteamIDs are dropped at the boundary and never written to disk.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import httpx
from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

log = logging.getLogger(__name__)

STEAM_REVIEWS_URL = "https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/"
PAGE_SIZE = 100
FILTERS = {"helpful": 0, "recent": 1, "updated": 2}
REVIEW_TYPE_ALL = 0
PURCHASE_TYPE_ALL = 1


class SteamAPIError(Exception):
    """Steam answered 200 but without the expected {"response": {...}} payload."""


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.TransportError | SteamAPIError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    return False


def to_record(raw: dict[str, Any], appid: int) -> dict[str, Any]:
    """Map one Steam review object to our minimized raw record."""
    author = raw.get("author") or {}
    pt = author.get("playtime_at_review")
    return {
        "review_id": int(raw["recommendationid"]),
        "appid": appid,
        "text": raw.get("review") or "",
        "voted_up": bool(raw.get("voted_up")),
        "playtime_at_review_min": int(pt) if pt is not None else None,
        "created_at": datetime.fromtimestamp(int(raw["timestamp_created"]), UTC).isoformat(),
        "updated_at": datetime.fromtimestamp(
            int(raw.get("timestamp_updated") or raw["timestamp_created"]), UTC
        ).isoformat(),
        "votes_helpful": int(raw.get("votes_up") or 0),
        "steam_language": raw.get("language"),
        "received_for_free": bool(raw.get("received_for_free")),
        "written_during_early_access": bool(raw.get("written_during_early_access")),
    }


class SteamReviewClient:
    def __init__(
        self,
        http: httpx.AsyncClient | None = None,
        *,
        delay_s: float = 1.5,
        timeout_s: float = 30.0,
        max_attempts: int = 5,
        retry_wait=None,
    ) -> None:
        self._own_http = http is None
        self._http = http or httpx.AsyncClient(
            timeout=timeout_s, headers={"User-Agent": "game-feedback-analyst/0.1"}
        )
        self._delay_s = delay_s
        self._max_attempts = max_attempts
        self._retry_wait = retry_wait or wait_exponential_jitter(multiplier=2, max=60)

    async def aclose(self) -> None:
        if self._own_http:
            await self._http.aclose()

    async def __aenter__(self) -> SteamReviewClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def fetch_page(
        self, appid: int, cursor: str, *, filter: str = "recent", language: str = "english"
    ) -> dict[str, Any]:
        payload = {
            "appid": appid,
            "filter": FILTERS[filter],
            "languages": [language],
            "review_type": REVIEW_TYPE_ALL,
            "purchase_type": PURCHASE_TYPE_ALL,
            "num_per_page": PAGE_SIZE,
            "cursor": cursor,
        }
        params = {"input_json": json.dumps(payload)}  # httpx URL-encodes it
        async for attempt in AsyncRetrying(
            retry=retry_if_exception(_is_retryable),
            wait=self._retry_wait,
            stop=stop_after_attempt(self._max_attempts),
            reraise=True,
        ):
            with attempt:
                resp = await self._http.get(STEAM_REVIEWS_URL, params=params)
                resp.raise_for_status()
                data = resp.json().get("response")
                if not isinstance(data, dict):
                    raise SteamAPIError(f"no 'response' object for appid {appid}")
                return data
        raise AssertionError("unreachable")

    async def iter_reviews(
        self,
        appid: int,
        *,
        since: datetime,
        filter: str = "recent",
        language: str = "english",
        max_pages: int | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield minimized records newest-first until reviews are older than `since`.

        For filter=recent the order key is creation time; for filter=updated it is update time.
        """
        order_key = "timestamp_updated" if filter == "updated" else "timestamp_created"
        since_ts = since.timestamp()
        cursor, seen_cursors, seen_ids, pages = "*", set(), set(), 0

        while True:
            data = await self.fetch_page(appid, cursor, filter=filter, language=language)
            pages += 1
            reviews = data.get("reviews") or []
            if not reviews:
                log.info("appid %s: no more reviews after %d pages", appid, pages)
                return

            reached_cutoff = False
            for raw in reviews:
                ts = int(raw.get(order_key) or raw["timestamp_created"])
                if ts < since_ts:
                    reached_cutoff = True
                    continue
                rid = raw["recommendationid"]
                if rid in seen_ids:
                    continue
                seen_ids.add(rid)
                yield to_record(raw, appid)

            if reached_cutoff:
                log.info("appid %s: reached cutoff %s after %d pages", appid, since, pages)
                return
            next_cursor = data.get("cursor")
            if not next_cursor or next_cursor in seen_cursors:
                log.info("appid %s: cursor exhausted after %d pages", appid, pages)
                return
            if max_pages is not None and pages >= max_pages:
                log.info("appid %s: page cap %d reached", appid, max_pages)
                return
            seen_cursors.add(next_cursor)
            cursor = next_cursor
            await asyncio.sleep(self._delay_s)
