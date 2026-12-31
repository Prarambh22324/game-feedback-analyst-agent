from datetime import UTC, datetime

import httpx
import pytest
from tenacity import wait_none

from app.ingestion.steam_client import SteamReviewClient, to_record


def steam_review(rid, created, text="text", updated=None):
    return {
        "recommendationid": str(rid),
        "author": {"steamid": "7656119SECRET", "playtime_at_review": 120},
        "language": "english",
        "review": text,
        "timestamp_created": created,
        "timestamp_updated": updated or created,
        "voted_up": True,
        "votes_up": 3,
    }


def make_client(pages: dict[str, dict], calls: list):
    def handler(request: httpx.Request) -> httpx.Response:
        import json

        cursor = json.loads(request.url.params["input_json"])["cursor"]
        calls.append(cursor)
        return httpx.Response(200, json={"response": pages[cursor]})

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return SteamReviewClient(http, delay_s=0)


def test_to_record_drops_author_identity():
    r = to_record(steam_review(42, 1_750_000_000), appid=1)
    assert "steamid" not in str(r) and "author" not in r
    assert r["review_id"] == 42 and r["playtime_at_review_min"] == 120


async def test_pagination_stops_at_cutoff():
    since = datetime(2025, 1, 1, tzinfo=UTC)
    new, old = (
        int(datetime(2025, 6, 1, tzinfo=UTC).timestamp()),
        int(datetime(2024, 6, 1, tzinfo=UTC).timestamp()),
    )
    pages = {
        "*": {
            "success": 1,
            "cursor": "c2",
            "reviews": [steam_review(1, new), steam_review(2, new)],
        },
        "c2": {
            "success": 1,
            "cursor": "c3",
            "reviews": [steam_review(3, new), steam_review(4, old)],
        },
        "c3": {"success": 1, "cursor": "c4", "reviews": [steam_review(5, new)]},  # never requested
    }
    calls: list = []
    client = make_client(pages, calls)
    got = [r["review_id"] async for r in client.iter_reviews(1, since=since)]
    assert got == [1, 2, 3]
    assert calls == ["*", "c2"]


async def test_repeated_cursor_and_duplicate_ids_end_cleanly():
    ts = int(datetime(2025, 6, 1, tzinfo=UTC).timestamp())
    pages = {
        "*": {"success": 1, "cursor": "c2", "reviews": [steam_review(1, ts)]},
        "c2": {"success": 1, "cursor": "c2", "reviews": [steam_review(1, ts), steam_review(2, ts)]},
    }
    calls: list = []
    client = make_client(pages, calls)
    got = [
        r["review_id"] async for r in client.iter_reviews(1, since=datetime(2025, 1, 1, tzinfo=UTC))
    ]
    assert got == [1, 2]
    assert calls == ["*", "c2"]


async def test_retries_rate_limit_and_bad_payload_then_succeeds():
    responses = [
        httpx.Response(429),
        httpx.Response(200, json={}),  # 200 without the "response" wrapper
        httpx.Response(200, json={"response": {"cursor": "x", "reviews": []}}),
    ]
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        return responses[attempts["n"] - 1]

    client = SteamReviewClient(
        httpx.AsyncClient(transport=httpx.MockTransport(handler)), delay_s=0, retry_wait=wait_none()
    )
    data = await client.fetch_page(1, "*")
    assert data["reviews"] == [] and attempts["n"] == 3


async def test_gives_up_immediately_on_client_errors():
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        return httpx.Response(404)

    client = SteamReviewClient(
        httpx.AsyncClient(transport=httpx.MockTransport(handler)), delay_s=0, retry_wait=wait_none()
    )
    with pytest.raises(httpx.HTTPStatusError):
        await client.fetch_page(1, "*")
    assert attempts["n"] == 1
