"""Prepare and export the hand-labelling files for evaluation (see data/eval/README.md).

    uv run python -m scripts.eval_prep sentiment-sample  # -> data/eval/sheets/sentiment_sheet.csv
    uv run python -m scripts.eval_prep search-pool       # reads data/eval/search_queries.jsonl
                                                         # -> data/eval/sheets/search_sheet.csv
    uv run python -m scripts.eval_prep export-labels     # sheets -> data/eval/*_labels.csv

Sheets hold review text, so they stay local (data/eval/sheets/ is gitignored). export-labels
writes ID + label files, which are committed and read by the evaluation; review text is looked
up from the database. Sheets are never overwritten. Labels are collected blind: the sentiment
sheet hides the model's prediction and the thumbs up/down, and the search sheet hides which
search mode found each review.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

from sqlalchemy import text  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.db.session import get_engine, get_sessionmaker  # noqa: E402
from app.tools.base import ToolContext  # noqa: E402
from app.tools.search import SearchInput, search_reviews  # noqa: E402

EVAL_DIR = get_settings().data_dir / "eval"
SHEETS = EVAL_DIR / "sheets"
SENTIMENT_LABELS = {"negative", "neutral", "positive"}
POOL_DEPTH = 10  # top-10 from each mode: covers every review any mode can put in its top 5
SEED = 20270101


def refuse_overwrite(path: Path) -> None:
    if path.exists():
        sys.exit(f"{path} already exists; it may hold your labels. Use --out for a new file.")


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig so Excel opens emoji and accents correctly
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


async def sentiment_sample(out: Path, n: int) -> None:
    refuse_overwrite(out)
    async with get_sessionmaker()() as s:
        games = (await s.execute(text("SELECT id, slug FROM games ORDER BY slug"))).all()
        rows = []
        for i, (gid, slug) in enumerate(games):
            k = n // len(games) + (1 if i < n % len(games) else 0)
            # deterministic random order: md5 of (seed, review_id)
            picked = await s.execute(
                text("""
                  SELECT review_id, text FROM reviews
                  WHERE game_id = :g AND processed_at IS NOT NULL
                  ORDER BY md5(:seed || ':' || review_id::text) LIMIT :k
                """),
                {"g": gid, "seed": str(SEED), "k": k},
            )
            rows += [[rid, slug, txt, ""] for rid, txt in picked]
    random.Random(SEED).shuffle(rows)  # mix games so labels are not made in game blocks
    write_csv(out, ["review_id", "game", "text", "label"], rows)
    print(f"wrote {len(rows)} reviews to {out}. Fill 'label' with negative, neutral or positive.")


async def search_pool(queries_path: Path, out: Path) -> None:
    refuse_overwrite(out)
    if not queries_path.exists():
        sys.exit(f"{queries_path} not found. Write your 20 queries there first.")
    queries = [
        json.loads(line) for line in queries_path.read_text("utf-8").splitlines() if line.strip()
    ]
    s = get_settings()
    from app.models.embeddings import Embedder

    ctx = ToolContext(
        sessionmaker=get_sessionmaker(),
        settings=s,
        embedder=Embedder(s.embed_model, s.ml_device, s.ml_batch_size),
    )
    rows = []
    rng = random.Random(SEED)
    for q in queries:
        pooled: dict[int, object] = {}
        for mode in ("semantic", "keyword", "hybrid"):
            args = SearchInput(
                query=q["query"], game=q.get("game"), k=POOL_DEPTH, **q.get("filters", {})
            )
            res = await search_reviews(ctx, args, mode=mode)
            for r in res.reviews:
                pooled.setdefault(r.review_id, r)
        block = list(pooled.values())
        rng.shuffle(block)  # blind: no rank or mode order survives
        rows += [
            [q["id"], q["query"], r.review_id, r.game, r.patch or "", r.text, ""] for r in block
        ]
        print(f"{q['id']}: {len(block)} reviews to judge")
    write_csv(out, ["query_id", "query", "review_id", "game", "patch", "text", "relevant"], rows)
    print(f"wrote {len(rows)} rows to {out}. Fill 'relevant' with 1 or 0.")


def read_sheet(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def export_labels() -> None:
    """Sheets -> ID + label files. Every filled label is validated first, and nothing is
    written if any is invalid. Unlabelled rows are counted and left out, so a half-finished
    sheet can be exported and checked early."""
    problems: list[str] = []
    writes: list[tuple[Path, list[str], list[list[str]], str]] = []

    sheet = SHEETS / "sentiment_sheet.csv"
    if sheet.exists():
        rows, out = read_sheet(sheet), []
        for n, r in enumerate(rows, start=2):  # row 1 is the header
            lab = r["label"].strip().lower()
            if not lab:
                continue
            if lab not in SENTIMENT_LABELS:
                problems.append(
                    f"{sheet.name} row {n}: label {r['label']!r} is not one of "
                    f"{sorted(SENTIMENT_LABELS)}"
                )
            out.append([r["review_id"], lab])
        writes.append(
            (
                EVAL_DIR / "sentiment_labels.csv",
                ["review_id", "label"],
                out,
                f"sentiment: {len(out)} of {len(rows)} rows labelled",
            )
        )

    sheet = SHEETS / "search_sheet.csv"
    if sheet.exists():
        rows, out = read_sheet(sheet), []
        for n, r in enumerate(rows, start=2):
            rel = r["relevant"].strip()
            if not rel:
                continue
            if rel not in ("0", "1"):
                problems.append(f"{sheet.name} row {n}: relevant {rel!r} must be 1 or 0")
            out.append([r["query_id"], r["review_id"], rel])
        writes.append(
            (
                EVAL_DIR / "search_labels.csv",
                ["query_id", "review_id", "relevant"],
                out,
                f"search: {len(out)} of {len(rows)} rows judged",
            )
        )

    if problems:
        sys.exit(
            "Nothing exported. Fix these labels, then export again:\n  " + "\n  ".join(problems)
        )
    if not writes:
        sys.exit(f"No sheets found in {SHEETS}.")
    for path, header, out, msg in writes:
        write_csv(path, header, out)
        print(msg)


async def main(a: argparse.Namespace) -> None:
    try:
        if a.cmd == "sentiment-sample":
            await sentiment_sample(Path(a.out or SHEETS / "sentiment_sheet.csv"), a.n)
        elif a.cmd == "search-pool":
            await search_pool(
                Path(a.queries or EVAL_DIR / "search_queries.jsonl"),
                Path(a.out or SHEETS / "search_sheet.csv"),
            )
        else:
            export_labels()
    finally:
        await get_engine().dispose()


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("sentiment-sample")
    sp.add_argument("--n", type=int, default=200)
    sp.add_argument("--out")
    pp = sub.add_parser("search-pool")
    pp.add_argument("--queries")
    pp.add_argument("--out")
    sub.add_parser("export-labels")
    asyncio.run(main(p.parse_args()))
