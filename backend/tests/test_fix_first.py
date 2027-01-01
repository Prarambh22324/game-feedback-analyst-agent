"""Fix-first ranking: pure scoring rules, the DB path, the agent tool's order option, the API."""

from __future__ import annotations

from app.insights.fix_first import MIN_TOPIC, PRIOR, WEIGHTS, TopicStats, score_topics
from app.tools.clustering import ClusterInput, cluster_complaints
from tests.test_api import make_client  # noqa: F401  (client fixture)
from tests.test_tools_db import ctx  # noqa: F401  (seeded-database fixture)


def t(cid, n, down, all_n=None, all_down=None, change=None, sig=None):
    return TopicStats(
        cluster_id=cid,
        label=f"topic {cid}",
        top_terms=[],
        n=n,
        down=down,
        all_n=all_n if all_n is not None else n,
        all_down=all_down if all_down is not None else down,
        change_pp=change,
        significant=sig,
    )


def by_id(ranked):
    return {p.cluster_id: p for p in ranked}


def test_breakdown_sums_to_score_and_weights_cap_each_part():
    ranked = score_topics([t(1, 40, 40, change=5.0, sig=True), t(2, 20, 5)], 200)
    top = ranked[0]
    assert top.cluster_id == 1 and top.rank == 1
    c = top.components
    assert c.reach == 50.0 and c.severity == 30.0 and c.trend == 20.0 and top.score == 100.0
    for p in ranked:
        parts = p.components
        assert abs(p.score - (parts.reach + parts.severity + parts.trend)) < 0.11
    assert WEIGHTS == {"reach": 0.5, "severity": 0.3, "trend": 0.2}


def test_severity_shrinks_small_topics_toward_all_time_rate():
    # 3 of 3 thumbs down this patch, but 20% all-time: the prior pulls it well below 100%.
    p = score_topics([t(1, 5, 5, all_n=100, all_down=20)], 100)[0]
    expected = (5 + PRIOR * 0.2) / (5 + PRIOR)
    assert p.thumbs_down_pct == round(100 * expected, 1)
    assert p.thumbs_down_pct < 50


def test_trend_counts_only_significant_rises():
    ranked = by_id(
        score_topics(
            [
                t(1, 20, 10, change=9.0, sig=False),  # big but not significant
                t(2, 20, 10, change=-4.0, sig=True),  # significant fall
                t(3, 20, 10, change=3.0, sig=True),  # the only real rise
            ],
            100,
        )
    )
    assert ranked[1].components.trend == 0 and ranked[2].components.trend == 0
    assert ranked[3].components.trend == 20.0
    assert ranked[3].rank == 1


def test_small_topics_are_listed_but_not_ranked():
    ranked = score_topics([t(1, MIN_TOPIC - 1, 4), t(2, 30, 10)], 100)
    assert [p.cluster_id for p in ranked] == [2, 1]
    assert ranked[1].rank is None and ranked[1].score is None
    assert "need 5" in ranked[1].excluded_reason
    # the small topic does not set the reach scale
    assert ranked[0].components.reach == 50.0


def test_praise_topic_is_demoted_below_a_smaller_severe_one():
    # A large "emotional praise" topic (negative words, thumbs up) vs a smaller bug topic.
    praise, bug = t(1, 30, 1), t(2, 20, 19)
    ranked = by_id(score_topics([praise, bug], 300))
    assert ranked[2].rank == 1 and ranked[1].rank == 2
    # ...while ranking by volume alone would have put the praise topic first
    assert praise.n > bug.n


def test_top3_probability_is_seeded_and_tracks_margin():
    topics = [t(i, n, n // 2) for i, n in enumerate([60, 30, 29, 28, 27, 5], 1)]
    a = by_id(score_topics(topics, 400))
    b = by_id(score_topics(topics, 400))
    assert a[1].top3_probability == b[1].top3_probability  # deterministic
    assert a[1].top3_probability > 0.95  # clear leader
    assert a[6].top3_probability < 0.05  # far behind
    assert 0.2 < a[3].top3_probability < 0.9  # inside the pack: a coin flip, and says so


def test_no_eligible_topics():
    ranked = score_topics([t(1, 2, 2)], 10)
    assert ranked[0].rank is None and ranked[0].top3_probability is None
    assert score_topics([], 0) == []


# ---------------------------------------------------------------- database, tool, API


async def test_tool_fix_priority_uses_trend_for_one_patch(ctx):  # noqa: F811
    res = await cluster_complaints(ctx, ClusterInput(game="g1", patch="1.1", order="fix_priority"))
    top = res.clusters[0]
    fp = top.fix_priority
    assert top.complaints == 21 and fp.rank == 1
    assert fp.rise_significant is True and fp.change_pp_vs_previous_patch == 40.0
    assert (fp.reach, fp.severity, fp.trend, fp.score) == (50.0, 30.0, 20.0, 100.0)
    small = res.clusters[1].fix_priority  # 4 crash reviews: below the floor
    assert small.rank is None and small.score is None
    assert any("Trend compares with 1.0" in n for n in res.notes)


async def test_tool_trend_is_zero_without_a_single_patch(ctx):  # noqa: F811
    res = await cluster_complaints(ctx, ClusterInput(game="g1", order="fix_priority"))
    assert all(c.fix_priority.trend in (0, None) for c in res.clusters)
    assert any("Trend is 0 here" in n for n in res.notes)


async def test_volume_order_is_unchanged_by_default(ctx):  # noqa: F811
    res = await cluster_complaints(ctx, ClusterInput(game="g1"))
    assert [c.complaints for c in res.clusters] == sorted(
        (c.complaints for c in res.clusters), reverse=True
    )


async def test_api_fix_first(make_client):  # noqa: F811
    client, _ = make_client()
    r = await client.get("/api/insights/fix-first", params={"game": "g1"})
    assert r.status_code == 200
    body = r.json()
    assert body["patch"] == "1.1 Big Update" and body["previous_patch"] == "1.0"
    assert body["topics"][0]["rank"] == 1 and body["topics"][0]["score"] == 100.0
    assert len(body["topics"][0]["example_ids"]) == 3
    first = await client.get("/api/insights/fix-first", params={"game": "g1", "patch": "1.0"})
    fb = first.json()
    assert fb["previous_patch"] is None and "First patch" in fb["notes"][0]
    assert all(p["components"]["trend"] == 0 for p in fb["topics"] if p["components"])
    assert (await client.get("/api/insights/fix-first", params={"game": "nope"})).status_code == 404
