"""Spike alerts: the pure rule, the DB path (with date replay) and the API."""

from __future__ import annotations

from app.insights.spikes import MIN_COUNT, TopicCounts, detect, rate_ratio
from tests.test_api import make_client  # noqa: F401  (client fixture)
from tests.test_tools_db import ctx  # noqa: F401  (seeded-database fixture)


def tc(cid, before, after, rec=10.0):
    return TopicCounts(cid, f"topic {cid}", before, after, rec)


def only(alerts, cid):
    return next(a for a in alerts if a.cluster_id == cid)


def test_spike_needs_size_count_and_significance():
    alerts = detect([tc(1, 10, 60), tc(2, 50, 50), tc(3, 40, 42)], 1000, 1000)
    a = only(alerts, 1)
    assert a.level == "spike" and a.missing == []
    assert a.change_pp == 5.0 and a.rate_ratio >= 2
    assert [x.cluster_id for x in alerts] == [1]  # flat topics are not listed at all


def test_small_count_is_only_a_watch():
    alerts = detect([tc(1, 0, MIN_COUNT - 3), tc(2, 100, 100)], 500, 500)
    a = only(alerts, 1)
    assert a.level == "watch"
    assert any(m.startswith("count") for m in a.missing)


def test_big_relative_rise_below_one_point_is_ignored():
    # 0.2% -> 0.8% of reviews: 4x, but only 0.6 pp
    assert detect([tc(1, 2, 8)], 1000, 1000) == []


def test_below_minimum_sample_never_alerts():
    alerts = detect([tc(1, 1, 15)], 25, 29)
    assert alerts and all(a.level == "watch" for a in alerts)
    assert any(m.startswith("sample") for m in alerts[0].missing)


def test_not_significant_is_a_watch():
    # 2 -> 6 of 100: triples, +4 pp, but could be chance
    a = only(detect([tc(1, 2, 6), tc(2, 30, 30)], 100, 100), 1)
    assert a.level == "watch" and any(m.startswith("significance") for m in a.missing)


def test_rate_ratio_is_finite_for_new_topics_and_uses_shares():
    assert rate_ratio(0, 100, 10, 100) == (10.5 / 101) / (0.5 / 101)
    # same share with 5x the reviews is not a rise
    assert detect([tc(1, 20, 100)], 200, 1000) == []


async def test_report_flags_the_seeded_server_spike(ctx, maker):  # noqa: F811
    from app.insights.spikes import spike_history, spike_report
    from app.tools.base import resolve_game, resolve_patch

    async with maker() as s:
        g = await resolve_game(s, "g1")
        r = await spike_report(s, g, await resolve_patch(s, g, "latest"))
        assert r.status == "ok" and r.previous_patch == "1.0"
        assert (r.reviews_before, r.reviews_after, r.spikes) == (40, 40, 1)
        spike = r.alerts[0]
        assert spike.level == "spike" and (spike.before_count, spike.after_count) == (5, 21)
        assert len(spike.example_ids) == 3
        assert r.reception.alert and r.reception.change_pp == -37.5
        # replay 3 days after release: no reviews yet, so nothing can alert
        early = await spike_report(s, g, await resolve_patch(s, g, "latest"), days=3)
        assert early.status == "collecting" and early.reviews_after == 0 and early.spikes == 0
        assert early.counted_until == "2025-03-04" and "Collecting data" in early.notes[0]
        first = await spike_report(s, g, await resolve_patch(s, g, "1.0"))
        assert first.status == "first_patch" and first.alerts == []
        hist = await spike_history(s, g)
        assert [h.patch for h in hist] == ["1.1 Big Update", "1.0"]
        assert hist[0].spikes == 1 and hist[0].top_spike == spike.label


async def test_api_spikes(make_client):  # noqa: F811
    client, _ = make_client()
    r = await client.get("/api/insights/spikes", params={"game": "g1"})
    assert r.status_code == 200 and r.json()["spikes"] == 1
    assert r.json()["thresholds"]["min_sample"] == 30
    replay = await client.get("/api/insights/spikes", params={"game": "g1", "days": 3})
    assert replay.json()["status"] == "collecting"
    assert (
        await client.get("/api/insights/spikes", params={"game": "g1", "days": -1})
    ).status_code == 422
    assert (await client.get("/api/insights/spikes", params={"game": "nope"})).status_code == 404
    hist = await client.get("/api/insights/spikes/history", params={"game": "g1"})
    assert [h["status"] for h in hist.json()] == ["ok", "first_patch"]
