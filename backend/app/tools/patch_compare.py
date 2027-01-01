"""Tool 4: patch comparison (reviews under one version vs another).

Everything is computed in SQL and plain arithmetic:
- headline metrics per side: reviews, % recommended, average sentiment, % negative;
- a two-proportion z-test on % recommended and % negative, with a MIN_SAMPLE floor per side;
- complaint-cluster shifts: each cluster's count as a share of *all* reviews in that patch,
  so a busy patch with more reviews of every kind does not look like a spike.

Comparing rates rather than raw counts is the key choice: review volume swings 5x between
patches (e.g. a sale or a big update), which would swamp any real change in counts.
"""

from __future__ import annotations

import math

from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.tools.base import (
    MIN_SAMPLE,
    PREVIOUS_WORDS,
    REVIEW_COLUMNS,
    GameRow,
    PatchRow,
    ToolContext,
    ToolError,
    ToolResult,
    _norm,
    list_patches,
    match_patch,
    read_only,
    resolve_game,
    review_from_row,
)
from app.tools.clustering import COMPLAINT_SQL, latest_run_id

ALPHA = 0.05


def sig2(p: float | None) -> float | None:
    """Two significant figures: 3.2e-07 stays readable instead of rounding to 0.0."""
    return None if p is None else float(f"{p:.2g}")


def two_proportion_p(x1: int, n1: int, x2: int, n2: int) -> float | None:
    """Two-sided p-value of a pooled two-proportion z-test; None if undefined."""
    if n1 == 0 or n2 == 0:
        return None
    pooled = (x1 + x2) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    if se == 0:
        return None
    z = (x2 / n2 - x1 / n1) / se
    return math.erfc(abs(z) / math.sqrt(2))


def bh_adjust(pvals: list[float | None]) -> list[float | None]:
    """Benjamini-Hochberg adjusted p-values (false discovery rate). Testing ~15-20 clusters
    at 0.05 each would flag about one cluster per comparison by chance alone."""
    idx = sorted((i for i, p in enumerate(pvals) if p is not None), key=lambda i: pvals[i])
    m = len(idx)
    out: list[float | None] = [None] * len(pvals)
    running = 1.0
    for rank in range(m, 0, -1):
        i = idx[rank - 1]
        running = min(running, pvals[i] * m / rank)
        out[i] = running
    return out


class CompareInput(BaseModel):
    game: str = Field(..., description="Game slug or name.")
    patch_after: str = Field("latest", description="Newer patch (version, name or 'latest').")
    patch_before: str | None = Field(
        None,
        description="Usually omit: defaults to the patch released just before patch_after. "
        "Set it only if the user names a specific older patch.",
    )


class Side(BaseModel):
    patch: str
    released: str
    reviews: int
    pct_recommended: float
    avg_sentiment: float
    pct_negative: float


class MetricDelta(BaseModel):
    metric: str
    before: float
    after: float
    change: float
    p_value: float | None
    significant: bool | None = Field(
        description="p < 0.05 with both sides >= MIN_SAMPLE; null when not testable."
    )


class ClusterShift(BaseModel):
    cluster_id: int
    label: str
    before_count: int
    after_count: int
    before_rate_pct: float = Field(description="cluster reviews / all reviews in the patch")
    after_rate_pct: float
    change_pp: float = Field(description="after_rate_pct - before_rate_pct, percentage points")
    p_value: float | None = Field(description="Benjamini-Hochberg adjusted across clusters")
    significant: bool | None
    pct_recommended: float = Field(
        description="Of all reviews in this topic (any patch). High = mostly praise in "
        "negative words, not a real complaint."
    )
    example_ids: list[int] = Field(default_factory=list)


class CompareResult(ToolResult):
    game: str
    before: Side
    after: Side
    metrics: list[MetricDelta]
    rising_complaints: list[ClusterShift]
    falling_complaints: list[ClusterShift]


def _pick(patches: list[PatchRow], after_q: str, before_q: str | None) -> tuple[PatchRow, PatchRow]:
    after = match_patch(patches, after_q)
    # "previous" here means the patch before patch_after, not the second-newest overall.
    if before_q and _norm(before_q) not in PREVIOUS_WORDS:
        before = match_patch(patches, before_q)
    else:
        i = patches.index(after)
        if i == 0:
            raise ToolError(f"{after.version!r} is the first patch on record; nothing before it.")
        before = patches[i - 1]
    if before.id == after.id:
        raise ToolError("patch_before and patch_after are the same patch.")
    if before.released_at > after.released_at:
        # Not swapped silently: a swap once hid a model's mix-up and it then read the result
        # backwards. An error makes the model fix its arguments.
        raise ToolError(
            f"patch_before {before.version!r} ({before.released_at.date()}) is newer than "
            f"patch_after {after.version!r} ({after.released_at.date()}). Omit patch_before to "
            "compare with the patch just before patch_after."
        )
    return before, after


async def _side(session: AsyncSession, gid: int, p: PatchRow) -> tuple[Side, dict]:
    r = (
        await session.execute(
            text(f"""
              SELECT count(*) AS n,
                     count(*) FILTER (WHERE r.voted_up) AS rec,
                     coalesce(avg(r.sentiment_score), 0) AS sent,
                     count(*) FILTER (WHERE r.sentiment_label = 'negative') AS neg,
                     count(*) FILTER (WHERE {COMPLAINT_SQL}) AS complaints
              FROM reviews r
              WHERE r.game_id = :g AND r.patch_id = :p AND r.processed_at IS NOT NULL
            """),
            {"g": gid, "p": p.id},
        )
    ).one()
    n = r.n
    side = Side(
        patch=p.version,
        released=p.released_at.date().isoformat(),
        reviews=n,
        pct_recommended=round(100 * r.rec / n, 1) if n else 0.0,
        avg_sentiment=round(float(r.sent), 3),
        pct_negative=round(100 * r.neg / n, 1) if n else 0.0,
    )
    return side, {"n": n, "rec": r.rec, "neg": r.neg}


def _delta(metric: str, b: float, a: float, p: float | None, testable: bool) -> MetricDelta:
    return MetricDelta(
        metric=metric,
        before=b,
        after=a,
        change=round(a - b, 3),
        p_value=sig2(p),
        significant=(p < ALPHA) if (p is not None and testable) else None,
    )


async def cluster_shifts(
    session: AsyncSession, game: GameRow, before: PatchRow, after: PatchRow, nb: int, na: int
) -> list[ClusterShift]:
    run = await latest_run_id(session, game.id)
    rows = await session.execute(
        text("""
          SELECT c.id, c.label,
                 count(*) FILTER (WHERE r.patch_id = :pb) AS b,
                 count(*) FILTER (WHERE r.patch_id = :pa) AS a,
                 avg(r.voted_up::int) AS rec
          FROM clusters c
          JOIN cluster_members m ON m.cluster_id = c.id
          JOIN reviews r ON r.review_id = m.review_id
          WHERE c.run_id = :run
          GROUP BY c.id
        """),
        {"run": run, "pb": before.id, "pa": after.id},
    )
    testable = nb >= MIN_SAMPLE and na >= MIN_SAMPLE
    rows = rows.all()
    adjusted = bh_adjust([two_proportion_p(r.b, nb, r.a, na) for r in rows])
    out = []
    for r, p in zip(rows, adjusted, strict=True):
        rb = 100 * r.b / nb if nb else 0.0
        ra = 100 * r.a / na if na else 0.0
        out.append(
            ClusterShift(
                cluster_id=r.id,
                label=r.label,
                before_count=r.b,
                after_count=r.a,
                before_rate_pct=round(rb, 2),
                after_rate_pct=round(ra, 2),
                change_pp=round(ra - rb, 2),
                p_value=sig2(p),
                significant=(p < ALPHA) if (p is not None and testable) else None,
                pct_recommended=round(100 * float(r.rec), 1),
            )
        )
    return out


async def compare_patches(ctx: ToolContext, args: CompareInput) -> CompareResult:
    cap = ctx.settings.max_reviews_per_llm_call
    async with ctx.session() as session, session.begin():
        await read_only(session)
        game = await resolve_game(session, args.game)
        before, after = _pick(
            await list_patches(session, game.id), args.patch_after, args.patch_before
        )
        sb, cb = await _side(session, game.id, before)
        sa, ca = await _side(session, game.id, after)
        testable = cb["n"] >= MIN_SAMPLE and ca["n"] >= MIN_SAMPLE
        metrics = [
            _delta(
                "pct_recommended",
                sb.pct_recommended,
                sa.pct_recommended,
                two_proportion_p(cb["rec"], cb["n"], ca["rec"], ca["n"]),
                testable,
            ),
            _delta(
                "pct_negative",
                sb.pct_negative,
                sa.pct_negative,
                two_proportion_p(cb["neg"], cb["n"], ca["neg"], ca["n"]),
                testable,
            ),
            _delta("avg_sentiment", sb.avg_sentiment, sa.avg_sentiment, None, False),
        ]
        shifts = await cluster_shifts(session, game, before, after, cb["n"], ca["n"])
        shifts.sort(key=lambda s: (-s.change_pp, s.cluster_id))
        rising = [s for s in shifts if s.change_pp > 0][:5]
        falling = [s for s in reversed(shifts) if s.change_pp < 0][:3]

        # Evidence: reviews from the newer patch in the top rising clusters, closest to centre.
        top = rising[:3]
        per = max(1, cap // max(len(top), 1)) if top else 0
        reviews = []
        if top:
            ex = await session.execute(
                text(f"""
                  SELECT * FROM (
                    SELECT m.cluster_id, {REVIEW_COLUMNS},
                           row_number() OVER (PARTITION BY m.cluster_id ORDER BY m.distance) AS rn
                    FROM cluster_members m
                    JOIN reviews r ON r.review_id = m.review_id
                    JOIN games g ON g.id = r.game_id
                    LEFT JOIN patches p ON p.id = r.patch_id
                    WHERE m.cluster_id = ANY(:cids) AND r.patch_id = :pa
                  ) t WHERE rn <= :per ORDER BY cluster_id, rn
                """),
                {"cids": [s.cluster_id for s in top], "pa": after.id, "per": per},
            )
            by_cluster: dict[int, list] = {}
            for r in ex:
                by_cluster.setdefault(r.cluster_id, []).append(review_from_row(r))
            for s in top:
                s.example_ids = [e.review_id for e in by_cluster.get(s.cluster_id, [])]
                reviews.extend(by_cluster.get(s.cluster_id, []))

    result = CompareResult(
        game=game.slug,
        before=sb,
        after=sa,
        metrics=metrics,
        rising_complaints=rising,
        falling_complaints=falling,
        reviews=reviews[:cap],
    )
    result.notes.append(
        "Reviews are assigned to the latest patch released on or before their last-edit date. "
        "Cluster rates are shares of all reviews in each patch, so volume changes cancel out. "
        "Topics with high pct_recommended are mostly praise in negative words (e.g. a sad "
        "story), not problems to fix."
    )
    if not testable:
        result.notes.append(
            f"At least one side has fewer than {MIN_SAMPLE} reviews: no significance claims."
        )
    return result
