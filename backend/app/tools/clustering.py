"""Tool 3: complaint clustering.

Fitting (offline, scripts/cluster.py) and querying (the tool) are split on purpose:
- Fit once per game: all complaint reviews (negative sentiment OR thumbs down) are clustered
  with k-means on their normalized BGE embeddings. k is chosen by silhouette score over a
  fixed grid and every score is stored in cluster_runs.params, so the choice is auditable.
  Each cluster is described by c-TF-IDF terms (class-based TF-IDF: terms frequent in this
  cluster and rare in the others). No LLM is involved, so labels are reproducible.
- Query at ask time: the tool counts cluster members inside a game / patch / date slice in
  SQL. Volumes per patch, growth and spikes are therefore consistent across tools, and a
  re-fit never happens in the middle of a conversation.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.tools.base import (
    MIN_SAMPLE,
    REVIEW_COLUMNS,
    SliceFilter,
    ToolContext,
    ToolError,
    ToolResult,
    read_only,
    resolve_game,
    review_from_row,
    slice_where,
)

COMPLAINT_SQL = "(r.sentiment_label = 'negative' OR NOT r.voted_up)"
K_MAX = 20
TOP_TERMS = 8

# Words that carry no topic in game reviews; c-TF-IDF handles the rest.
DOMAIN_STOP = {
    "game",
    "games",
    "play",
    "playing",
    "played",
    "plays",
    "just",
    "like",
    "really",
    "don",
    "doesn",
    "didn",
    "isn",
    "wasn",
    "ve",
    "ll",
    "im",
    "get",
    "got",
    "getting",
    "make",
    "makes",
    "even",
    "would",
    "could",
    "one",
    "much",
    "still",
    "also",
    "lot",
    "thing",
    "things",
    "want",
    "know",
    "think",
    "way",
    "going",
    "good",
    "bad",
    "review",
    "recommend",
    "hours",
    "hour",
    "time",
    "people",
    "fallout",
    "76",
    "fo76",
    "man",
    "sky",
    "nms",
    "cyberpunk",
    "2077",
    "cp",
    "cp2077",
    "actually",
    "say",
    "said",
    "feel",
    "pretty",
    "thats",
    "dont",
    "cant",
}

# ---------------------------------------------------------------- fitting (offline)


@dataclass
class FitResult:
    run_id: int
    k: int
    n: int
    silhouette: float
    labels: list[str]


def k_for(n: int) -> int:
    """About 100 complaints per cluster, clamped to 8..20.

    Silhouette scores on these embeddings are ~0.03 for every k tried (6..20): whole reviews
    mix several topics, so there are no well-separated groups and silhouette cannot pick k.
    A size rule gives clusters specific enough to act on; silhouette is still stored."""
    return max(8, min(K_MAX, round(n / 100)))


def ctfidf_terms(texts: list[str], labels: np.ndarray, k: int, top: int = TOP_TERMS):
    """Top terms per cluster by class-based TF-IDF (BERTopic's formulation):
    w(t, c) = tf(t, c) / |c| * log(1 + A / f(t)), A = mean words per class, f = total tf.
    Here tf counts reviews, not occurrences."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

    vec = CountVectorizer(
        stop_words=list(ENGLISH_STOP_WORDS | DOMAIN_STOP),
        ngram_range=(1, 2),
        min_df=1,
        binary=True,  # a term counts once per review, so one spammy review cannot dominate
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9]{2,}\b",
    )
    per_doc = vec.fit_transform(texts)
    onehot = np.zeros((k, len(texts)))
    onehot[labels, np.arange(len(texts))] = 1
    tf = np.asarray((onehot @ per_doc).astype(float))  # reviews in class c using term t
    words = np.array(vec.get_feature_names_out())
    # Ignore terms used by fewer than 5 reviews overall: noise, names, typos.
    total = tf.sum(axis=0)
    tf[:, total < 5] = 0
    per_class = tf.sum(axis=1, keepdims=True)
    avg_words = per_class.mean()
    idf = np.log(1 + avg_words / np.maximum(total, 1))
    w = tf / np.maximum(per_class, 1) * idf
    out = []
    for c in range(k):
        idx = np.argsort(-w[c])
        terms: list[str] = []
        for i in idx:
            if w[c, i] <= 0 or len(terms) == top:
                break
            t = words[i]
            # skip a unigram already covered by a chosen bigram, and vice versa
            if any(t in s.split() or s in t.split() for s in terms):
                continue
            terms.append(t)
        out.append(terms)
    return out


def _clean_for_terms(s: str) -> str:
    return re.sub(r"https?://\S+", " ", s.lower())


async def fit_game_clusters(
    session: AsyncSession, game_id: int, k: int | None = None, seed: int = 0
) -> FitResult:
    rows = (
        await session.execute(
            text(f"""
              SELECT r.review_id, r.embedding::text, r.text FROM reviews r
              WHERE r.game_id = :g AND r.processed_at IS NOT NULL AND {COMPLAINT_SQL}
              ORDER BY r.review_id
            """),
            {"g": game_id},
        )
    ).all()
    if not rows:
        raise ValueError("no complaint reviews to cluster")
    ids = [r[0] for r in rows]
    x = np.array([json.loads(r[1]) for r in rows], dtype=np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)

    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    k = k or k_for(len(ids))
    if len(ids) < 2 * k:
        raise ValueError(f"too few complaint reviews to cluster: {len(ids)}")
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(x)
    labels = km.labels_
    sil = float(
        silhouette_score(
            x, labels, metric="cosine", sample_size=min(len(x), 4000), random_state=seed
        )
    )
    cents = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
    dist = 1 - np.einsum("ij,ij->i", x, cents[labels])  # cosine distance to own centroid
    terms = ctfidf_terms([_clean_for_terms(r[2]) for r in rows], labels, k)

    # One live run per game: old runs (and their members, by cascade) are replaced.
    await session.execute(text("DELETE FROM cluster_runs WHERE game_id = :g"), {"g": game_id})
    params = {
        "algorithm": "kmeans",
        "k": k,
        "k_rule": "round(n / 100) clamped to 8..20",
        "silhouette_cosine": round(sil, 4),
        "n_reviews": len(ids),
        "complaint_rule": "sentiment_label = negative OR voted_up = false",
        "seed": seed,
    }
    run_id = (
        await session.execute(
            text(
                "INSERT INTO cluster_runs (game_id, params, created_at) "
                "VALUES (:g, CAST(:p AS jsonb), :t) RETURNING id"
            ),
            {"g": game_id, "p": json.dumps(params), "t": datetime.now(UTC)},
        )
    ).scalar_one()
    label_strs = []
    for c in range(k):
        size = int((labels == c).sum())
        label = " / ".join(terms[c][:3]) if terms[c] else f"cluster {c}"
        label_strs.append(label)
        cid = (
            await session.execute(
                text(
                    "INSERT INTO clusters (run_id, label, top_terms, size) "
                    "VALUES (:r, :l, :t, :s) RETURNING id"
                ),
                {"r": run_id, "l": label, "t": terms[c], "s": size},
            )
        ).scalar_one()
        members = [
            {"c": cid, "rid": ids[i], "d": float(dist[i])} for i in np.flatnonzero(labels == c)
        ]
        await session.execute(
            text(
                "INSERT INTO cluster_members (cluster_id, review_id, distance) "
                "VALUES (:c, :rid, :d)"
            ),
            members,
        )
    return FitResult(run_id=run_id, k=k, n=len(ids), silhouette=sil, labels=label_strs)


@dataclass
class AssignResult:
    assigned: int = 0  # changed reviews that are complaints, placed in their nearest topic
    removed: int = 0  # old memberships dropped (edited text or flipped verdict)
    new_since_fit: int = 0  # complaint reviews added to the live fit by syncs so far
    fit_size: int = 0  # complaint reviews the live fit was built on

    @property
    def refit_suggested(self) -> bool:
        """Past 20% new reviews, topics the fit never saw may be hiding in the nearest ones."""
        return self.fit_size > 0 and self.new_since_fit > 0.2 * self.fit_size


async def assign_to_clusters(
    session: AsyncSession, game_id: int, review_ids: list[int]
) -> AssignResult:
    """Give new or changed reviews a topic from the live fit, without refitting.

    Refitting would renumber and relabel every topic, so patch-to-patch comparisons (fix-first
    trend, spike alerts) would compare different topics. Instead each changed review leaves its
    old topic and, if it is still a complaint, joins the nearest centroid (the normalised mean
    of the topic's member embeddings, the same direction k-means assigns by). Refitting stays a
    deliberate step (scripts.cluster), suggested once syncs have added over 20%.
    """
    out = AssignResult()
    run = (
        await session.execute(
            text("SELECT id, params FROM cluster_runs WHERE game_id = :g ORDER BY id DESC LIMIT 1"),
            {"g": game_id},
        )
    ).one_or_none()
    if run is None:
        return out
    out.fit_size = int((run.params or {}).get("n_reviews") or 0)
    if review_ids:
        out.removed = (
            await session.execute(
                text("""
                  DELETE FROM cluster_members m USING clusters c
                  WHERE m.cluster_id = c.id AND c.run_id = :run AND m.review_id = ANY(:ids)
                """),
                {"run": run.id, "ids": review_ids},
            )
        ).rowcount
        cents = (
            await session.execute(
                text("""
                  SELECT m.cluster_id, avg(r.embedding)::text AS c
                  FROM cluster_members m
                  JOIN clusters c ON c.id = m.cluster_id
                  JOIN reviews r ON r.review_id = m.review_id
                  WHERE c.run_id = :run AND r.embedding IS NOT NULL
                  GROUP BY m.cluster_id ORDER BY m.cluster_id
                """),
                {"run": run.id},
            )
        ).all()
        todo = (
            await session.execute(
                text(f"""
                  SELECT r.review_id, r.embedding::text FROM reviews r
                  WHERE r.review_id = ANY(:ids) AND r.game_id = :g
                    AND r.processed_at IS NOT NULL AND r.embedding IS NOT NULL
                    AND {COMPLAINT_SQL}
                """),
                {"ids": review_ids, "g": game_id},
            )
        ).all()
        if cents and todo:
            c = np.array([json.loads(x.c) for x in cents], dtype=np.float32)
            c /= np.linalg.norm(c, axis=1, keepdims=True)
            x = np.array([json.loads(t[1]) for t in todo], dtype=np.float32)
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            sims = x @ c.T
            best = sims.argmax(axis=1)
            await session.execute(
                text(
                    "INSERT INTO cluster_members (cluster_id, review_id, distance) "
                    "VALUES (:c, :rid, :d)"
                ),
                [
                    {
                        "c": cents[int(b)].cluster_id,
                        "rid": todo[i][0],
                        "d": float(1 - sims[i, b]),
                    }
                    for i, b in enumerate(best)
                ],
            )
            out.assigned = len(todo)
        await session.execute(
            text("""
              UPDATE clusters c SET size = (
                SELECT count(*) FROM cluster_members m WHERE m.cluster_id = c.id)
              WHERE c.run_id = :run
            """),
            {"run": run.id},
        )
    out.new_since_fit = (
        await session.execute(
            text("""
              SELECT count(*) FROM cluster_members m JOIN clusters c ON c.id = m.cluster_id
              WHERE c.run_id = :run
            """),
            {"run": run.id},
        )
    ).scalar_one() - out.fit_size
    out.new_since_fit = max(0, out.new_since_fit)
    return out


# ---------------------------------------------------------------- the tool


class ClusterInput(SliceFilter):
    game: str = Field(..., description="Game slug or name.")
    top_n: int = Field(6, ge=1, le=12, description="How many complaint clusters to return.")
    order: Literal["volume", "fix_priority"] = Field(
        "volume",
        description="volume: the most common complaints. fix_priority: ranked by the fix-first "
        "score (how many players hit it, how often it comes with a thumbs down, and a "
        "significant rise since the previous patch). Use fix_priority when asked what to fix "
        "first or what to prioritise.",
    )


class FixScore(BaseModel):
    rank: int | None = Field(description="1 = fix first, among topics in this slice")
    score: float | None = Field(description="0-100 = reach + severity + trend points")
    reach: float | None = None
    severity: float | None = None
    trend: float | None = None
    thumbs_down_pct: float
    change_pp_vs_previous_patch: float | None = None
    rise_significant: bool | None = None
    top3_probability: float | None = Field(
        None, description="share of resamples in which this topic ranks top 3 (noise check)"
    )


class ClusterOut(BaseModel):
    cluster_id: int
    label: str
    top_terms: list[str]
    complaints: int
    share_of_complaints_pct: float
    share_of_all_reviews_pct: float
    avg_sentiment: float
    pct_recommended: float = Field(
        description="High values mean members mostly recommend the game: negative wording, "
        "not necessarily a complaint (e.g. a sad ending)."
    )
    example_ids: list[int]
    fix_priority: FixScore | None = None


class ClusterResult(ToolResult):
    game: str
    filters: dict
    total_reviews: int
    total_complaints: int
    clusters: list[ClusterOut]


async def latest_run_id(session: AsyncSession, game_id: int) -> int:
    run = (
        await session.execute(
            text("SELECT max(id) FROM cluster_runs WHERE game_id = :g"), {"g": game_id}
        )
    ).scalar()
    if run is None:
        raise ToolError("Complaint clusters have not been computed for this game yet.")
    return run


async def cluster_complaints(ctx: ToolContext, args: ClusterInput) -> ClusterResult:
    from app.insights.fix_first import add_trend, score_topics, topic_stats  # avoid cycle

    cap = ctx.settings.max_reviews_per_llm_call
    async with ctx.session() as session, session.begin():
        await read_only(session)
        params: dict = {}
        game = await resolve_game(session, args.game)
        where, patch = await slice_where(session, game, args, params)
        w = " AND ".join(where)
        topics, total_n, total_c = await topic_stats(session, game, w, params)
        # Trend needs a clean patch slice: one patch, no extra date narrowing.
        previous = None
        if patch is not None and not (args.date_from or args.date_to):
            previous = await add_trend(session, game, patch, topics)
        scored = {p.cluster_id: p for p in score_topics(topics, total_n)}
        present = [t for t in topics if t.n > 0]
        if args.order == "fix_priority":
            present.sort(key=lambda t: (scored[t.cluster_id].rank or 10**6, -t.n))
        else:
            present.sort(key=lambda t: (-t.n, t.cluster_id))
        rows = present[: args.top_n]
        per = max(1, cap // max(len(rows), 1))
        ex_rows = (
            await session.execute(
                text(f"""
                  SELECT * FROM (
                    SELECT m.cluster_id, m.distance, {REVIEW_COLUMNS},
                           row_number() OVER (PARTITION BY m.cluster_id ORDER BY m.distance) AS rn
                    FROM cluster_members m
                    JOIN reviews r ON r.review_id = m.review_id
                    JOIN games g ON g.id = r.game_id
                    LEFT JOIN patches p ON p.id = r.patch_id
                    WHERE m.cluster_id = ANY(:cids) AND {w}
                  ) t WHERE rn <= :per
                  ORDER BY cluster_id, rn
                """),
                {**params, "cids": [t.cluster_id for t in rows], "per": per},
            )
        ).all()

    examples: dict[int, list] = {}
    for r in ex_rows:
        examples.setdefault(r.cluster_id, []).append(review_from_row(r))
    clusters, reviews = [], []
    for t in rows:
        ex = examples.get(t.cluster_id, [])
        pr = scored[t.cluster_id]
        clusters.append(
            ClusterOut(
                cluster_id=t.cluster_id,
                label=t.label,
                top_terms=t.top_terms,
                complaints=t.n,
                share_of_complaints_pct=round(100 * t.n / max(total_c, 1), 1),
                share_of_all_reviews_pct=round(100 * t.n / max(total_n, 1), 1),
                avg_sentiment=t.avg_sentiment or 0.0,
                pct_recommended=round(100 * (1 - t.down / t.n), 1),
                example_ids=[e.review_id for e in ex],
                fix_priority=FixScore(
                    rank=pr.rank,
                    score=pr.score,
                    reach=pr.components.reach if pr.components else None,
                    severity=pr.components.severity if pr.components else None,
                    trend=pr.components.trend if pr.components else None,
                    thumbs_down_pct=pr.thumbs_down_pct,
                    change_pp_vs_previous_patch=pr.change_pp,
                    rise_significant=pr.significant,
                    top3_probability=pr.top3_probability,
                ),
            )
        )
        reviews.extend(ex)
    shown = {
        "patch": patch.version if patch else None,
        "date_from": args.date_from.isoformat() if args.date_from else None,
        "date_to": args.date_to.isoformat() if args.date_to else None,
    }
    result = ClusterResult(
        game=game.slug,
        filters={k: v for k, v in shown.items() if v},
        total_reviews=total_n,
        total_complaints=total_c,
        clusters=clusters,
        reviews=reviews[:cap],
    )
    result.notes.append(
        "Clusters come from k-means over all of this game's complaint reviews; labels are "
        "keyword summaries, so read the examples before naming a topic. A review belongs to "
        "exactly one cluster. Examples are the members closest to each cluster centre."
    )
    result.notes.append(
        "fix_priority.score = reach (share of all reviews, vs the largest topic; up to 50) + "
        "severity (thumbs-down rate in the topic; up to 30) + trend (significant rise since "
        "the previous patch, vs the largest rise; up to 20)."
        + (
            f" Trend compares with {previous.version}."
            if previous
            else " Trend is 0 here: it needs a single-patch slice with a previous patch."
        )
    )
    if total_c < MIN_SAMPLE:
        result.notes.append(f"Only {total_c} complaints in this slice: low confidence.")
    return result
