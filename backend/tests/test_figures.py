"""Figures check: order, superlative and figure claims against the run's tool output.

The fixtures copy the shape of real tool results. The first case is the failure that motivated
the check: a fix-priority ranking of A, B, C presented as B, C, A with valid citations.
"""

from typing import Literal

from pydantic import BaseModel

from app.agent.figures import Call, check, patches_from_catalog
from app.tools import registry
from app.tools.base import ToolResult

from .test_agent import ScriptedLLM, collect, final, make_agent


def cluster(label, complaints, score=None, rank=None, examples=(), share=None):
    c = {
        "label": label,
        "complaints": complaints,
        "example_ids": list(examples),
        "share_of_all_reviews_pct": round(complaints / 4, 1),
        "share_of_complaints_pct": share if share is not None else round(complaints / 2.57, 1),
        "pct_recommended": 10.0,
        "avg_sentiment": -0.7,
    }
    if score is not None:
        c["fix_priority"] = {"rank": rank, "score": score, "thumbs_down_pct": 90.0}
    return c


FIX = Call(
    "cluster_complaints",
    {"game": "fallout76", "order": "fix_priority", "patch": "World Pets (S27)"},
    {
        "game": "fallout76",
        "total_reviews": 399,
        "clusters": [
            cluster("bethesda / new / buy", 22, 79.8, 1, [11, 12]),
            cluster("fps / settings / runs", 20, 72.9, 2, [21, 22]),
            cluster("feels / fun / story", 20, 71.9, 3, [31, 32]),
        ],
    },
)
VOLUME = Call(
    "cluster_complaints",
    {"game": "cyberpunk2077", "order": "volume", "patch": "2.21"},
    {
        "clusters": [
            cluster("story / great / world", 33, 56.1, 3, share=11.1),
            cluster("story / boring / feels", 32, 74.4, 1, share=10.8),
            cluster("update / years / bugs", 31, 61.9, 2, share=10.4),
        ]
    },
)
SENTIMENT = Call(
    "analyze_sentiment",
    {"group_by": "game"},
    {
        "group_by": "game",
        "groups": [
            {
                "group": "cyberpunk2077",
                "reviews": 8411,
                "pct_recommended": 92.7,
                "pct_positive": 74.5,
            },
            {"group": "fallout76", "reviews": 8395, "pct_recommended": 61.6, "pct_positive": 48.8},
            {"group": "nomanssky", "reviews": 8255, "pct_recommended": 89.5, "pct_positive": 76.0},
        ],
    },
)
COMPARE = Call(
    "compare_patches",
    {"game": "cyberpunk2077", "patch_after": "2.5", "patch_before": "2.31"},
    {
        "before": {"patch": "2.31", "reviews": 4101, "pct_recommended": 92.8},
        "after": {"patch": "2.5", "reviews": 1083, "pct_recommended": 91.8},
        "rising_complaints": [
            {
                "label": "crashes / crashing / update",
                "change_pp": 1.81,
                "p_value": 0.00011,
                "before_rate_pct": 1.05,
                "after_rate_pct": 2.86,
                "before_count": 43,
                "after_count": 31,
                "example_ids": [41],
            },
            {
                "label": "head / johnny / fucked",
                "change_pp": 0.83,
                "p_value": 0.17,
                "before_rate_pct": 1.39,
                "after_rate_pct": 2.22,
                "before_count": 57,
                "after_count": 24,
                "example_ids": [42],
            },
        ],
    },
)


def kinds(fc):
    return sorted({i.kind for i in fc.issues})


# ---------------------------------------------------------------- order and rank


def test_reordered_fix_priority_is_flagged():
    answer = (
        'The team should prioritize fixing the **"fps / settings / runs"** issue, as it is the '
        'top complaint [#21]. The second priority is the **"feels / fun / story"** issue [#31]. '
        'Lastly, the **"bethesda / new / buy"** issue is also significant.'
    )
    fc = check(answer, [FIX])
    assert "rank" in kinds(fc) and "order" in kinds(fc)
    assert any('"fps / settings / runs" is presented as #1' in i.detail for i in fc.issues)
    assert any('#1 is "bethesda / new / buy" (score 79.8)' in i.detail for i in fc.issues)


def test_faithful_ranking_passes():
    answer = (
        "1. **Bethesda / New / Buy** (Fix Priority Rank 1): monetization [#11].\n"
        "2. **FPS / Settings / Runs** (Fix Priority Rank 2): performance [#21].\n"
        "3. **Feels / Fun / Story** (Fix Priority Rank 3): story [#31].\n"
    )
    fc = check(answer, [FIX])
    assert fc.issues == []
    assert fc.checked["order"] >= 3


def test_tied_topics_may_come_in_either_order():
    # fps and feels both have 20 complaints in a volume ranking: either order is faithful
    tied = Call("cluster_complaints", {"order": "volume"}, FIX.data)
    answer = "1. bethesda / new / buy [#11]\n2. feels / fun / story [#31]\n3. fps / settings / runs [#21]"
    assert check(answer, [tied]).issues == []


def test_most_common_list_must_follow_volume_not_fix_rank():
    answer = (
        "The most common complaints are:\n\n"
        "1. **Story / Boring / Feels** (10.8% of complaints)\n\n"
        "2. **Update / Years / Bugs** (10.4% of complaints)\n\n"
        "3. **Story / Great / World** (11.1% of complaints)\n"
    )
    fc = check(answer, [VOLUME])
    assert kinds(fc) == ["order"]
    assert any("33 complaints vs 32 complaints" in i.detail for i in fc.issues)


def test_paraphrased_list_items_are_matched_by_their_cited_examples():
    answer = (
        "The biggest problems are:\n1. Performance problems [#21][#22].\n2. Monetization [#11].\n"
    )
    fc = check(answer, [FIX])
    assert kinds(fc) == ["order"]


def test_item_citing_two_topics_is_not_guessed():
    answer = "1. Mixed bag [#11][#21].\n2. Story [#31]."
    assert check(answer, [FIX]).issues == []


def test_largest_rise_claim_uses_the_rising_list():
    ok = check('The complaint that rose the most is "crashes / crashing / update".', [COMPARE])
    bad = check('The complaint that rose the most is "head / johnny / fucked".', [COMPARE])
    assert ok.issues == [] and kinds(bad) == ["rank"]


# ---------------------------------------------------------------- superlatives


def test_wrong_superlative_is_flagged_and_right_one_passes():
    bad = check(
        "Cyberpunk 2077 has the most positive reviews overall, with 74.5% positive.", [SENTIMENT]
    )
    assert kinds(bad) == ["superlative"]
    assert "nomanssky has 76" in bad.issues[0].detail
    ok = check(
        "Cyberpunk 2077 has the highest percentage of recommended reviews (92.7%), and "
        "Fallout 76 has the lowest percentage of recommended reviews (61.6%).",
        [SENTIMENT],
    )
    assert ok.issues == [] and ok.checked["superlative"] == 2


def test_change_superlatives_are_not_read_as_levels():
    fc = check("The most significant drop in sentiment was for Fallout 76.", [SENTIMENT])
    assert fc.checked["superlative"] == 0


# ---------------------------------------------------------------- figures


def test_number_not_in_tool_output_is_flagged():
    fc = check("Bugs are mentioned in 10.9% of reviews.", [COMPARE])
    assert kinds(fc) == ["figure"]
    assert fc.issues[0].detail.startswith("10.9 does not match")


def test_rounding_differences_and_versions_are_accepted():
    answer = (
        "Crash complaints rose from 1.05% to 2.9% in patch 2.5, a change of 1.81 percentage "
        "points (p=0.00011), while % recommended fell by 1.0 pp (92.8% to 91.8%) across "
        "1,083 reviews."
    )
    fc = check(answer, [COMPARE], known_patches={"2.5", "2.31"})
    assert fc.issues == [], fc.issues
    assert fc.checked["figure"] >= 7


def test_quoted_review_text_question_numbers_and_patch_names_are_skipped():
    answer = (
        'One player wrote "I got 50% of the way through Act 2" [#41]. The 6.10 Breach update '
        "and patch 2.31 are covered; you asked about 40% of players."
    )
    fc = check(
        answer,
        [COMPARE],
        question="Do 40% of players complain?",
        known_patches={"6.10 Breach", "2.31"},
    )
    assert fc.issues == []


def test_figure_from_a_cited_review_is_accepted():
    fc = check("Some players report 35% frame drops.", [COMPARE], review_texts=["35% frame drops"])
    assert fc.issues == []


def test_no_tool_data_means_nothing_to_check():
    fc = check("About 80% of players love it.", [])
    assert fc.issues == [] and fc.total_checked == 0


def test_patches_from_catalog():
    cat = "- cyberpunk2077 (Cyberpunk 2077): 2.2 | 2.21 | 2.5\n- x (X): no patches"
    assert patches_from_catalog(cat) == {"2.2", "2.21", "2.5"}


# ---------------------------------------------------------------- through the agent loop


class ClusterIn(BaseModel):
    game: str
    order: Literal["volume", "fix_priority"] = "volume"


class ClusterOut(ToolResult):
    game: str
    clusters: list[dict]


async def test_agent_reports_figure_mismatches_without_editing_the_answer(monkeypatch):
    async def fake_cluster(ctx, args):
        return ClusterOut(game=args.game, clusters=FIX.data["clusters"])

    tools = {
        "cluster_complaints": registry.ToolSpec(
            "cluster_complaints", "topics", ClusterIn, fake_cluster
        )
    }
    monkeypatch.setattr(registry, "TOOLS", tools)
    monkeypatch.setattr("app.agent.loop.TOOLS", tools)
    answer = 'Fix "fps / settings / runs" first: it is the top complaint.'
    llm = ScriptedLLM(
        [[("cluster_complaints", {"game": "fallout76", "order": "fix_priority"})], answer]
    )
    f = final(await collect(make_agent(llm)))
    assert f["answer"] == answer  # reported, never rewritten
    issues = f["citations"]["figures"]["issues"]
    assert [i["kind"] for i in issues] == ["rank"]
