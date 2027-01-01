"""Feature 1: "fix first" ranking of complaint topics, with a score breakdown.

One score per complaint topic (k-means cluster) in a patch, built from three parts that a game
team can check by hand:

  reach     share of ALL reviews in the patch that fall in the topic, relative to the largest
            topic. How many players run into it. (Relative, because shares are small numbers
            whose scale changes from patch to patch.)
  severity  thumbs-down rate among the topic's reviews in this patch, shrunk toward the topic's
            all-time rate with a prior worth PRIOR reviews, so 3 reviews cannot claim 100%.
            Absolute 0-1: a 90% thumbs-down topic is severe whatever else is going on. This is
            what pushes "emotional praise" topics (a sad ending players loved) down the list.
  trend     rise in the topic's share versus the previous patch, relative to the largest rise,
            counted ONLY if the Benjamini-Hochberg adjusted test is significant. Noise cannot
            add urgency.

score = 100 * (0.5 reach + 0.3 severity + 0.2 trend); each part is reported in points, so the
breakdown always sums to the score. Thumbs are used for severity rather than the sentiment
model because the evaluation found them the more reliable signal of a negative review.

The weights are a product judgement, not a fitted model: there is no ground truth for "what
should be fixed first". The evaluation reports how stable the top of the list is when each
weight moves by +-50%, and how it differs from ranking by volume alone.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.tools.base import MIN_SAMPLE, GameRow, PatchRow, list_patches
from app.tools.clustering import COMPLAINT_SQL, latest_run_id
from app.tools.patch_compare import cluster_shifts

WEIGHTS = {"reach": 0.5, "severity": 0.3, "trend": 0.2}
PRIOR = 10  # reviews' worth of pull toward the topic's all-time thumbs-down rate
MIN_TOPIC = 5  # reviews in the patch needed to be ranked at all
N_BOOT = 1000  # resamples for the top-3 probability
TOP = 3
EXAMPLES = 3  # closest-to-centre reviews per topic, for the dashboard


@dataclass
class TopicStats:
    cluster_id: int
    label: str
    top_terms: list[str]
    n: int  # topic reviews in the slice
    down: int  # of those, thumbs down
    all_n: int  # topic reviews, all patches
    all_down: int
    change_pp: float | None = None  # vs previous patch, percentage points of all reviews
    p_value: float | None = None  # BH adjusted
    significant: bool | None = None
    avg_sentiment: float | None = None  # model score in the slice, for display only


class Components(BaseModel):
    reach: float = Field(description="points from reach")
    severity: float = Field(description="points from severity")
    trend: float = Field(description="points from a significant rise vs the previous patch")


class Priority(BaseModel):
    rank: int | None
    cluster_id: int
    label: str
    top_terms: list[str]
    score: float | None
    components: Components | None
    reviews_in_slice: int
    share_of_all_reviews_pct: float
    thumbs_down_pct: float = Field(description="after shrinkage toward the topic's all-time rate")
    change_pp: float | None
    p_value: float | None
    significant: bool | None
    top3_probability: float | None = Field(
        None,
        description="share of bootstrap resamples of this patch's reviews in which the "
        "topic ranks in the top 3; low values mean the rank is within noise",
    )
    excluded_reason: str | None = None
    example_ids: list[int] = Field(default_factory=list)


def score_topics(
    topics: list[TopicStats], total_reviews: int, weights: dict[str, float] | None = None
) -> list[Priority]:
    """Pure scoring: rank eligible topics, list the rest with the reason."""
    w = weights or WEIGHTS
    wsum = sum(w.values())
    eligible = [t for t in topics if t.n >= MIN_TOPIC]
    max_share = max((t.n for t in eligible), default=0) / max(total_reviews, 1)
    rises = [t.change_pp for t in eligible if t.significant and (t.change_pp or 0) > 0]
    max_rise = max(rises, default=0.0)

    out: list[Priority] = []
    for t in topics:
        share = t.n / max(total_reviews, 1)
        base_rate = t.all_down / t.all_n if t.all_n else 0.5
        sev = (t.down + PRIOR * base_rate) / (t.n + PRIOR)
        common = {
            "cluster_id": t.cluster_id,
            "label": t.label,
            "top_terms": t.top_terms,
            "reviews_in_slice": t.n,
            "share_of_all_reviews_pct": round(100 * share, 2),
            "thumbs_down_pct": round(100 * sev, 1),
            "change_pp": t.change_pp,
            "p_value": t.p_value,
            "significant": t.significant,
        }
        if t.n < MIN_TOPIC:
            out.append(
                Priority(
                    rank=None,
                    score=None,
                    components=None,
                    excluded_reason=f"only {t.n} reviews in this slice (need {MIN_TOPIC})",
                    **common,
                )
            )
            continue
        reach = share / max_share if max_share else 0.0
        rising = t.significant and (t.change_pp or 0) > 0 and max_rise > 0
        trend = (t.change_pp / max_rise) if rising else 0.0
        parts = {
            "reach": 100 * w["reach"] * reach / wsum,
            "severity": 100 * w["severity"] * sev / wsum,
            "trend": 100 * w["trend"] * trend / wsum,
        }
        rounded = {k: round(v, 1) for k, v in parts.items()}
        out.append(
            Priority(
                rank=None,
                score=round(sum(rounded.values()), 1),
                components=Components(**rounded),
                **common,
            )
        )
    ranked = sorted(
        (p for p in out if p.score is not None),
        key=lambda p: (-p.score, -p.reviews_in_slice, p.cluster_id),
    )
    for i, p in enumerate(ranked, 1):
        p.rank = i
    probs = top_k_probability(topics, total_reviews, w)
    for p in out:
        if p.score is not None:
            p.top3_probability = probs.get(p.cluster_id)
    return ranked + [p for p in out if p.score is None]


def top_k_probability(
    topics: list[TopicStats],
    total_reviews: int,
    weights: dict[str, float],
    k: int = TOP,
    n_boot: int = N_BOOT,
    seed: int = 0,
) -> dict[int, float]:
    """Parametric bootstrap over the patch's reviews: topic counts ~ multinomial over all
    reviews, thumbs-down ~ binomial within each topic; re-score and count top-k finishes.
    Trend (a significance-gated rise) is held fixed; reach and severity carry the noise."""
    el = [t for t in topics if t.n >= MIN_TOPIC]
    if not el or total_reviews <= 0:
        return {}
    rng = np.random.default_rng(seed)
    n = np.array([t.n for t in el], dtype=float)
    down_rate = np.array([t.down / t.n for t in el])
    base = np.array([t.all_down / t.all_n if t.all_n else 0.5 for t in el])
    rises = [t.change_pp for t in el if t.significant and (t.change_pp or 0) > 0]
    max_rise = max(rises, default=0.0)
    trend = np.array(
        [
            (t.change_pp / max_rise)
            if (t.significant and (t.change_pp or 0) > 0 and max_rise)
            else 0.0
            for t in el
        ]
    )
    wsum = sum(weights.values())
    shares = n / total_reviews
    rest = max(0.0, 1.0 - shares.sum())
    counts = rng.multinomial(total_reviews, np.append(shares, rest), size=n_boot)[:, :-1]
    downs = rng.binomial(counts.astype(int), down_rate)
    reach = counts / np.maximum(counts.max(axis=1, keepdims=True), 1)
    sev = (downs + PRIOR * base) / (counts + PRIOR)
    score = (weights["reach"] * reach + weights["severity"] * sev + weights["trend"] * trend) / wsum
    score = np.where(counts >= MIN_TOPIC, score, -1.0)  # fell below the floor in this resample
    order = np.argsort(-score, axis=1, kind="stable")[:, :k]
    hits = np.zeros(len(el))
    for row in order:
        hits[row] += 1
    return {t.cluster_id: round(float(h / n_boot), 3) for t, h in zip(el, hits, strict=True)}


# ---------------------------------------------------------------- data


async def topic_stats(
    session: AsyncSession, game: GameRow, where: str, params: dict
) -> tuple[list[TopicStats], int, int]:
    """Counts per complaint topic for a slice (`where` over alias r), plus all-time counts.
    Returns (topics, total reviews in slice, total complaints in slice)."""
    run = await latest_run_id(session, game.id)
    totals = (
        await session.execute(
            text(f"""
              SELECT count(*) AS n, count(*) FILTER (WHERE {COMPLAINT_SQL}) AS c
              FROM reviews r WHERE {where}
            """),
            params,
        )
    ).one()
    rows = (
        await session.execute(
            text(f"""
              SELECT c.id, c.label, c.top_terms,
                     count(*) FILTER (WHERE {where}) AS n,
                     count(*) FILTER (WHERE {where} AND NOT r.voted_up) AS down,
                     avg(r.sentiment_score) FILTER (WHERE {where}) AS s,
                     count(*) AS all_n,
                     count(*) FILTER (WHERE NOT r.voted_up) AS all_down
              FROM clusters c
              JOIN cluster_members m ON m.cluster_id = c.id
              JOIN reviews r ON r.review_id = m.review_id
              WHERE c.run_id = :run
              GROUP BY c.id
            """),
            {**params, "run": run},
        )
    ).all()
    topics = [
        TopicStats(
            cluster_id=r.id,
            label=r.label,
            top_terms=list(r.top_terms or []),
            n=r.n,
            down=r.down,
            all_n=r.all_n,
            all_down=r.all_down,
            avg_sentiment=None if r.s is None else round(float(r.s), 3),
        )
        for r in rows
    ]
    return topics, totals.n, totals.c


async def add_trend(
    session: AsyncSession, game: GameRow, patch: PatchRow, topics: list[TopicStats]
) -> PatchRow | None:
    """Fill change_pp / significance versus the patch before `patch`. Returns that patch, or
    None if `patch` is the first one (then trend stays empty and scores 0)."""
    patches = await list_patches(session, game.id)
    i = next(k for k, p in enumerate(patches) if p.id == patch.id)
    if i == 0:
        return None
    before = patches[i - 1]
    counts = (
        await session.execute(
            text("""
              SELECT count(*) FILTER (WHERE patch_id = :pb) AS nb,
                     count(*) FILTER (WHERE patch_id = :pa) AS na
              FROM reviews WHERE game_id = :g AND processed_at IS NOT NULL
            """),
            {"g": game.id, "pb": before.id, "pa": patch.id},
        )
    ).one()
    shifts = {
        s.cluster_id: s
        for s in await cluster_shifts(session, game, before, patch, counts.nb, counts.na)
    }
    for t in topics:
        s = shifts.get(t.cluster_id)
        if s is not None:
            t.change_pp, t.p_value, t.significant = s.change_pp, s.p_value, s.significant
    return before


class FixFirstResult(BaseModel):
    game: str
    patch: str
    previous_patch: str | None
    total_reviews: int
    total_complaints: int
    weights: dict[str, float]
    low_sample: bool
    topics: list[Priority]
    notes: list[str] = Field(default_factory=list)


async def fix_first(session: AsyncSession, game: GameRow, patch: PatchRow) -> FixFirstResult:
    params = {"g": game.id, "p": patch.id}
    where = "r.game_id = :g AND r.patch_id = :p AND r.processed_at IS NOT NULL"
    topics, total, complaints = await topic_stats(session, game, where, params)
    topics = [t for t in topics if t.n > 0]  # topics absent from this patch
    before = await add_trend(session, game, patch, topics)
    ranked = score_topics(topics, total)
    ex = (
        await session.execute(
            text(f"""
              SELECT cluster_id, review_id FROM (
                SELECT m.cluster_id, m.review_id,
                       row_number() OVER (PARTITION BY m.cluster_id ORDER BY m.distance) AS rn
                FROM cluster_members m JOIN reviews r ON r.review_id = m.review_id
                WHERE m.cluster_id = ANY(:cids) AND {where}
              ) t WHERE rn <= :per ORDER BY cluster_id, rn
            """),
            {**params, "cids": [p.cluster_id for p in ranked], "per": EXAMPLES},
        )
    ).all()
    for p in ranked:
        p.example_ids = [r.review_id for r in ex if r.cluster_id == p.cluster_id]
    notes = []
    if before is None:
        notes.append("First patch on record: no previous patch, so trend scores 0.")
    if total < MIN_SAMPLE:
        notes.append(f"Only {total} reviews in this patch: treat the ranking as a rough guide.")
    return FixFirstResult(
        game=game.slug,
        patch=patch.version,
        previous_patch=before.version if before else None,
        total_reviews=total,
        total_complaints=complaints,
        weights=WEIGHTS,
        low_sample=total < MIN_SAMPLE,
        topics=ranked,
        notes=notes,
    )
