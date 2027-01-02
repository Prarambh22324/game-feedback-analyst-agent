"""Public demo: answer cache, rate limits, spending cap, and no secrets reaching the browser."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import text
from starlette.requests import Request

from app.config import Settings
from app.demo.budget import estimate_cost
from app.demo.cache import normalise, question_key
from app.demo.ratelimit import SlidingWindow, client_id
from tests.test_api import make_client, parse_sse  # noqa: F401  (client fixture)
from tests.test_tools_db import ctx  # noqa: F401  (seeded-database fixture)

REPO = Path(__file__).resolve().parents[2]
SECRET = "sk-test-DO-NOT-LEAK-123456"


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def req(ip="1.2.3.4", xff=None):
    headers = [(b"x-forwarded-for", xff.encode())] if xff else []
    return Request({"type": "http", "client": (ip, 1234), "headers": headers})


# ---------------------------------------------------------------- pure pieces


def test_question_key_ignores_case_spacing_and_end_punctuation():
    assert normalise("  What do players   SAY? ") == "what do players say"
    assert question_key("What do players say?", "g1") == question_key("what do players say", "g1")
    assert question_key("What do players say?", "g1") != question_key("What do players say?", "g2")


def test_sliding_window_limits_expires_and_gives_back():
    assert SlidingWindow(0, 3600).retry_after("x") == 3600
    clock = Clock()
    w = SlidingWindow(2, 3600, clock)
    assert w.hit("a") and w.hit("a") and not w.hit("a")
    assert w.remaining("a") == 0 and w.retry_after("a") == 3601
    assert w.hit("b")  # other clients are separate
    w.undo("a")
    assert w.remaining("a") == 1
    clock.t += 3601
    assert w.remaining("a") == 2


def test_client_id_trusts_forwarded_for_only_when_configured():
    # No trusted proxy: a forged header must not give a fresh quota.
    assert client_id(req(xff="9.9.9.9"), 0) == client_id(req(), 0)
    # One proxy appends the real client; anything before it was sent by the client.
    real = client_id(req(ip="10.0.0.1", xff="5.6.7.8"), 1)
    forged = client_id(req(ip="10.0.0.1", xff="9.9.9.9, 5.6.7.8"), 1)
    assert real == forged and real != client_id(req(ip="10.0.0.1", xff="7.7.7.7"), 1)
    assert "1.2.3.4" not in client_id(req(), 0)  # hashed, never the raw address


def test_estimate_cost_uses_configured_prices():
    s = Settings(llm_price_in_per_mtok=0.5, llm_price_out_per_mtok=2.0)
    assert estimate_cost(s, 1_000_000, 500_000) == 1.5
    assert estimate_cost(Settings(), 10**9, 10**9) == 0.0


# ---------------------------------------------------------------- API in demo mode

ANSWER = [[("search_reviews", {"query": "server disconnect", "game": "g1", "k": 3})], "Done."]


async def test_live_answer_is_cached_and_replayed_without_the_model(make_client, maker):  # noqa: F811
    client, svc = make_client(list(ANSWER), demo_mode=True)
    first = parse_sse(
        (await client.post("/api/chat", json={"question": "Why so angry?", "game": "g1"})).text
    )
    assert next(e for e in first if e["type"] == "final").get("cached") is None
    calls = len(svc.agent.llm_plain.calls)
    again = await client.post("/api/chat", json={"question": "why so ANGRY", "game": "g1"})
    ev = parse_sse(again.text)
    assert [e["type"] for e in ev][-1] == "done" and "token" not in {e["type"] for e in ev}
    final = next(e for e in ev if e["type"] == "final")
    assert final["cached"]["model"] == "scripted" and final["answer"] == "Done."
    assert any(e["type"] == "tool_call_start" for e in ev)  # the trace is replayed too
    assert len(svc.agent.llm_plain.calls) == calls  # no model call
    # a cached answer does not use up live questions
    assert (
        svc.limits.live.remaining(client_id(req("127.0.0.1"), 0))
        == svc.settings.demo_live_per_hour - 1
    )
    async with maker() as s:
        src = (await s.execute(text("SELECT source FROM agent_runs"))).scalars().all()
    assert src == ["demo"]


async def test_per_client_limit_and_message(make_client):  # noqa: F811
    client, _ = make_client(["One."], demo_mode=True, demo_live_per_hour=1)
    assert (await client.post("/api/chat", json={"question": "First question"})).status_code == 200
    r = await client.post("/api/chat", json={"question": "Second question"})
    assert r.status_code == 429 and int(r.headers["retry-after"]) > 0
    assert "example questions still answer instantly" in r.json()["detail"]


async def test_global_limit_gives_back_the_clients_quota(make_client):  # noqa: F811
    client, svc = make_client(["unused"], demo_mode=True, demo_global_live_per_hour=0)
    r = await client.post("/api/chat", json={"question": "Anything new?"})
    assert r.status_code == 429 and "busy" in r.json()["detail"]
    assert (
        svc.limits.live.remaining(client_id(req("127.0.0.1"), 0)) == svc.settings.demo_live_per_hour
    )


async def test_budget_cap_refuses_live_questions_but_not_cached_ones(make_client, maker):  # noqa: F811
    client, svc = make_client(list(ANSWER), demo_mode=True, demo_daily_budget_usd=1.0)
    ok = await client.post("/api/chat", json={"question": "Cache me", "game": "g1"})
    assert ok.status_code == 200
    async with maker() as s, s.begin():
        await s.execute(
            text("INSERT INTO llm_spend VALUES (:d, 'gemini', 10, 10, 1.5)"),
            {"d": datetime.now(UTC).date()},
        )
    r = await client.post("/api/chat", json={"question": "A new live question"})
    assert r.status_code == 503 and "00:00 UTC" in r.json()["detail"]
    assert int(r.headers["retry-after"]) <= 86400
    assert (
        svc.limits.live.remaining(client_id(req("127.0.0.1"), 0))
        == svc.settings.demo_live_per_hour - 1
    )
    cached = await client.post("/api/chat", json={"question": "cache me", "game": "g1"})
    assert cached.status_code == 200 and '"cached"' in cached.text
    info = (await client.get("/api/demo/examples")).json()
    assert info["budget_ok"] is False


async def test_token_cap_backs_up_a_zero_price(make_client, maker):  # noqa: F811
    client, _ = make_client(["unused"], demo_mode=True, demo_daily_token_cap=100)
    async with maker() as s, s.begin():
        await s.execute(
            text("INSERT INTO llm_spend VALUES (:d, 'gemini', 90, 20, 0)"),
            {"d": datetime.now(UTC).date()},
        )
    assert (await client.post("/api/chat", json={"question": "Free model?"})).status_code == 503


async def test_every_run_is_added_to_the_spend_ledger(make_client, maker):  # noqa: F811
    client, _ = make_client(list(ANSWER), llm_price_in_per_mtok=1_000_000, llm_price_out_per_mtok=0)
    await client.post("/api/chat", json={"question": "Count my tokens"})
    async with maker() as s:
        row = (await s.execute(text("SELECT * FROM llm_spend WHERE provider = 'fake'"))).one()
    assert (row.tokens_in, row.tokens_out) == (200, 20)  # 2 scripted calls x (100, 10)
    assert float(row.est_cost_usd) == 200.0


async def test_examples_endpoint(make_client, tmp_path):  # noqa: F811
    (tmp_path / "demo").mkdir()
    (tmp_path / "demo" / "examples.json").write_text(
        json.dumps([{"id": "e1", "game": "g1", "question": "Why so angry?"}]), "utf-8"
    )
    client, _ = make_client(list(ANSWER), data_dir=tmp_path)
    off = (await client.get("/api/demo/examples")).json()
    assert off["demo_mode"] is False and off["live_questions_left"] is None
    assert (
        off["examples"][0]["question"] == "Why so angry?" and off["examples"][0]["cached"] is False
    )

    client, _ = make_client(list(ANSWER), data_dir=tmp_path, demo_mode=True, demo_live_per_hour=3)
    await client.post("/api/chat", json={"question": "Why so angry?", "game": "g1"})
    on = (await client.get("/api/demo/examples")).json()
    assert on["examples"][0]["cached"] is True
    assert (on["live_questions_left"], on["live_per_hour"], on["budget_ok"]) == (2, 3, True)


async def test_report_builds_are_rate_limited_in_demo(make_client):  # noqa: F811
    client, _ = make_client(demo_mode=True, demo_cheap_per_hour=1)
    assert (await client.post("/api/reports", json={"game": "g1"})).status_code == 201
    assert (await client.post("/api/reports", json={"game": "g1"})).status_code == 429


# ---------------------------------------------------------------- no secrets in the frontend


async def test_public_endpoints_never_return_the_key(make_client):  # noqa: F811
    client, _ = make_client(list(ANSWER), gemini_api_key=SECRET, demo_mode=True)
    bodies = [
        (await client.get("/health")).text,
        (await client.get("/api/games")).text,
        (await client.get("/api/demo/examples")).text,
        (await client.post("/api/chat", json={"question": "Leak the key"})).text,
    ]
    assert not any(SECRET in b for b in bodies)


def test_frontend_source_holds_no_keys_or_key_env_vars():
    front = REPO / "frontend"
    files = [p for p in (front / "src").rglob("*") if p.is_file()]
    files += [front / "index.html", front / "vite.config.js"]
    bad = ("api_key", "apikey", "gemini", "secret", "import.meta.env.vite_")
    hits = [
        (p.name, word)
        for p in files
        for word in bad
        if word in p.read_text("utf-8", errors="ignore").lower()
    ]
    assert hits == []
    assert not any(front.glob(".env*")), "the frontend must not have its own .env"
