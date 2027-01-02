"""Feature 2: spike alerts. After a new patch, flag complaint topics that rose sharply against
the previous patch, with a minimum sample size.

A topic is a SPIKE only if all four hold (thresholds fixed before any backtest was run):
  sample        both patches have >= MIN_SAMPLE reviews (the project-wide floor, 30)
  count         the topic has >= MIN_COUNT reviews in the new patch, so 1 -> 4 cannot fire
  size          its share of all reviews at least doubled (smoothed rate ratio >= MIN_RATIO)
                and rose by >= MIN_PP percentage points: big enough to matter
  significance  Benjamini-Hochberg adjusted two-proportion p < ALPHA across all topics
                (the same test compare_patches reports, so the two never disagree)

A topic that passes "size" on at least WATCH_COUNT reviews but misses another gate is a
WATCH: "this could become a spike, the evidence is not there yet". It is never shown as an
alert. Shares, not counts: review volume swings up to 6x between patches.

`until` cuts the new patch's reviews at a date, which replays what the detector would have
said N days after release (used by the evaluation's time-to-alert measure).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.tools.base import MIN_SAMPLE, GameRow, PatchRow, list_patches
from app.tools.clustering import latest_run_id
from app.tools.patch_compare import bh_adjust, sig2, two_proportion_p

MIN_COUNT = 10
MIN_RATIO = 2.0
MIN_PP = 1.0
ALPHA = 0.05
WATCH_COUNT = 5
RECEPTION_DROP_PP = 5.0  # overall % recommended drop that is worth an alert, if significant
EXAMPLES = 3
THRESHOLDS = {
    "min_sample": MIN_SAMPLE,
    "min_count": MIN_COUNT,
    "min_ratio": MIN_RATIO,
    "min_pp": MIN_PP,
    "alpha": ALPHA,
    "watch_count": WATCH_COUNT,
    "reception_drop_pp": RECEPTION_DROP_PP,
}
FAR_FUTURE = datetime(9999, 1, 1, tzinfo=UTC)


@dataclass
class TopicCounts:
    cluster_id: int
    label: str
    before: int
    after: int
    pct_recommended: float = 0.0  # all patches, for telling praise apart from complaints


class TopicAlert(BaseModel):
    cluster_id: int
    label: str
    level: str = Field(description="spike | watch")
    before_count: int
    after_count: int
    before_rate_pct: float
    after_rate_pct: float
    change_pp: float
    rate_ratio: float = Field(description="after share / before share, +0.5 smoothed")
    p_value: float | None = Field(description="Benjamini-Hochberg adjusted across topics")
    missing: list[str] = Field(default_factory=list, description="gates a watch has not passed yet")
    pct_recommended: float
    example_ids: list[int] = Field(default_factory=list)


def rate_ratio(b: int, nb: int, a: int, na: int) -> float:
    """Share ratio with +0.5 smoothing, so a topic absent before gives a finite ratio."""
    return ((a + 0.5) / (na + 1)) / ((b + 0.5) / (nb + 1))


def detect(topics: list[TopicCounts], nb: int, na: int) -> list[TopicAlert]:
    """Pure rule over counts: spikes first (largest rise first), then watches."""
    adjusted = bh_adjust([two_proportion_p(t.before, nb, t.after, na) for t in topics])
    sample_ok = nb >= MIN_SAMPLE and na >= MIN_SAMPLE
    out = []
    for t, p in zip(topics, adjusted, strict=True):
        rb = 100 * t.before / nb if nb else 0.0
        ra = 100 * t.after / na if na else 0.0
        ratio = rate_ratio(t.before, nb, t.after, na)
        size_ok = ratio >= MIN_RATIO and (ra - rb) >= MIN_PP
        if not size_ok or t.after < WATCH_COUNT:
            continue
        missing = []
        if not sample_ok:
            missing.append(f"sample: need {MIN_SAMPLE} reviews in each patch")
        if t.after < MIN_COUNT:
            missing.append(f"count: {t.after} of {MIN_COUNT} topic reviews")
        if p is None or p >= ALPHA:
            missing.append("significance: rise could be chance")
        out.append(
            TopicAlert(
                cluster_id=t.cluster_id,
                label=t.label,
                level="watch" if missing else "spike",
                before_count=t.before,
                after_count=t.after,
                before_rate_pct=round(rb, 2),
                after_rate_pct=round(ra, 2),
                change_pp=round(ra - rb, 2),
                rate_ratio=round(ratio, 2),
                p_value=sig2(p),
                missing=missing,
                pct_recommended=t.pct_recommended,
            )
        )
    out.sort(key=lambda x: (x.level != "spike", -x.change_pp, x.cluster_id))
    return out


class Reception(BaseModel):
    before_pct_recommended: float
    after_pct_recommended: float
    change_pp: float
    p_value: float | None
    alert: bool = Field(
        description=f"drop >= {RECEPTION_DROP_PP} pp, p < {ALPHA}, both sides >= MIN_SAMPLE"
    )


class SpikeReport(BaseModel):
    game: str
    patch: str
    released: str
    previous_patch: str | None
    status: str = Field(description="ok | collecting (below the minimum sample) | first_patch")
    reviews_before: int
    reviews_after: int
    counted_until: str | None = Field(description="set when replaying an earlier date")
    topics_checked: int
    spikes: int
    alerts: list[TopicAlert]
    reception: Reception | None
    thresholds: dict[str, float] = Field(default_factory=lambda: dict(THRESHOLDS))
    notes: list[str] = Field(default_factory=list)


async def pair_counts(
    session: AsyncSession,
    game: GameRow,
    before: PatchRow,
    after: PatchRow,
    until: datetime | None = None,
) -> tuple[list[TopicCounts], dict]:
    """Per-topic counts for two patches (the newer one optionally cut at `until`), plus
    totals and thumbs-up counts for each side."""
    params = {"g": game.id, "pb": before.id, "pa": after.id, "until": until or FAR_FUTURE}
    after_sql = "r.patch_id = :pa AND r.updated_at < :until"
    totals = (
        await session.execute(
            text(f"""
              SELECT count(*) FILTER (WHERE r.patch_id = :pb) AS nb,
                     count(*) FILTER (WHERE {after_sql}) AS na,
                     count(*) FILTER (WHERE r.patch_id = :pb AND r.voted_up) AS rb,
                     count(*) FILTER (WHERE {after_sql} AND r.voted_up) AS ra
              FROM reviews r
              WHERE r.game_id = :g AND r.processed_at IS NOT NULL
            """),
            params,
        )
    ).one()
    run = await latest_run_id(session, game.id)
    rows = (
        await session.execute(
            text(f"""
              SELECT c.id, c.label,
                     count(*) FILTER (WHERE r.patch_id = :pb) AS b,
                     count(*) FILTER (WHERE {after_sql}) AS a,
                     avg(r.voted_up::int) AS rec
              FROM clusters c
              JOIN cluster_members m ON m.cluster_id = c.id
              JOIN reviews r ON r.review_id = m.review_id
              WHERE c.run_id = :run AND r.processed_at IS NOT NULL
              GROUP BY c.id ORDER BY c.id
            """),
            {**params, "run": run},
        )
    ).all()
    topics = [TopicCounts(r.id, r.label, r.b, r.a, round(100 * float(r.rec or 0), 1)) for r in rows]
    return topics, totals._asdict()


async def spike_report(
    session: AsyncSession, game: GameRow, patch: PatchRow, days: int | None = None
) -> SpikeReport:
    patches = await list_patches(session, game.id)
    i = next(k for k, p in enumerate(patches) if p.id == patch.id)
    until = patch.released_at + timedelta(days=days) if days is not None else None
    base = {
        "game": game.slug,
        "patch": patch.version,
        "released": patch.released_at.date().isoformat(),
        "counted_until": until.date().isoformat() if until else None,
    }
    if i == 0:
        return SpikeReport(
            **base,
            previous_patch=None,
            status="first_patch",
            reviews_before=0,
            reviews_after=0,
            topics_checked=0,
            spikes=0,
            alerts=[],
            reception=None,
            notes=["First patch on record: nothing to compare against."],
        )
    before = patches[i - 1]
    topics, t = await pair_counts(session, game, before, patch, until)
    nb, na = t["nb"], t["na"]
    alerts = detect(topics, nb, na)
    sample_ok = nb >= MIN_SAMPLE and na >= MIN_SAMPLE
    reception = None
    if nb and na:
        pb, pa = 100 * t["rb"] / nb, 100 * t["ra"] / na
        p = two_proportion_p(t["rb"], nb, t["ra"], na)
        reception = Reception(
            before_pct_recommended=round(pb, 1),
            after_pct_recommended=round(pa, 1),
            change_pp=round(pa - pb, 1),
            p_value=sig2(p),
            alert=bool(sample_ok and p is not None and p < ALPHA and pb - pa >= RECEPTION_DROP_PP),
        )
    if alerts:
        cids = [a.cluster_id for a in alerts]
        ex = (
            await session.execute(
                text("""
                  SELECT cluster_id, review_id FROM (
                    SELECT m.cluster_id, m.review_id,
                           row_number() OVER (PARTITION BY m.cluster_id ORDER BY m.distance) AS rn
                    FROM cluster_members m JOIN reviews r ON r.review_id = m.review_id
                    WHERE m.cluster_id = ANY(:cids) AND r.patch_id = :pa
                      AND r.updated_at < :until AND r.processed_at IS NOT NULL
                  ) x WHERE rn <= :per ORDER BY cluster_id, rn
                """),
                {"cids": cids, "pa": patch.id, "until": until or FAR_FUTURE, "per": EXAMPLES},
            )
        ).all()
        for a in alerts:
            a.example_ids = [r.review_id for r in ex if r.cluster_id == a.cluster_id]
    notes = []
    if not sample_ok:
        notes.append(
            f"Collecting data: {na} reviews under {patch.version} and {nb} under "
            f"{before.version}; alerts need {MIN_SAMPLE} in each. Watches are shown, not alerts."
        )
    praise = [a.label for a in alerts if a.pct_recommended >= 50]
    if praise:
        notes.append(
            "Mostly thumbs-up topics (negative words, positive verdict) also rose: "
            + "; ".join(praise)
            + ". Read their reviews before treating them as problems."
        )
    return SpikeReport(
        **base,
        previous_patch=before.version,
        status="ok" if sample_ok else "collecting",
        reviews_before=nb,
        reviews_after=na,
        topics_checked=len(topics),
        spikes=sum(a.level == "spike" for a in alerts),
        alerts=alerts,
        reception=reception,
        notes=notes,
    )


class SpikeHistoryRow(BaseModel):
    patch: str
    released: str
    previous_patch: str | None
    status: str
    reviews: int
    spikes: int
    watches: int
    top_spike: str | None
    reception_alert: bool


async def spike_history(session: AsyncSession, game: GameRow) -> list[SpikeHistoryRow]:
    """The detector run on every patch, newest first: what it would have flagged each time."""
    out = []
    for p in reversed(await list_patches(session, game.id)):
        r = await spike_report(session, game, p)
        out.append(
            SpikeHistoryRow(
                patch=r.patch,
                released=r.released,
                previous_patch=r.previous_patch,
                status=r.status,
                reviews=r.reviews_after,
                spikes=r.spikes,
                watches=sum(a.level == "watch" for a in r.alerts),
                top_spike=next((a.label for a in r.alerts if a.level == "spike"), None),
                reception_alert=bool(r.reception and r.reception.alert),
            )
        )
    return out
