"""Run the evaluation and write results (see data/eval/README.md for the input files).

    uv run python -m scripts.evaluate search      # precision@5 for semantic, keyword, hybrid
    uv run python -m scripts.evaluate sentiment   # classifier vs labels, thumbs as baseline
    uv run python -m scripts.evaluate agent       # 50 questions through the real agent
    uv run python -m scripts.evaluate citations   # score the labelled citation sheet

Every subcommand prints a summary and writes a JSON file to backend/eval/results/. Nothing
here changes the test files, and no threshold is tuned against them: the numbers are reported
as they come out.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

from pydantic import ValidationError  # noqa: E402
from sqlalchemy import text  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.db.session import get_engine, get_sessionmaker  # noqa: E402
from app.tools.base import ToolContext, ToolError, resolve_game, resolve_patch  # noqa: E402
from app.tools.registry import TOOLS  # noqa: E402

EVAL_DIR = get_settings().data_dir / "eval"
SHEETS = EVAL_DIR / "sheets"
OUT_DIR = Path(__file__).resolve().parents[1] / "eval" / "results"
MODES = ("semantic", "keyword", "hybrid")
CLASSES = ("negative", "neutral", "positive")
PATCH_KEYS = {"patch", "patch_after", "patch_before"}
BOOT = 10_000
SEED = 20270101


def stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def write_result(name: str, payload: dict) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{name}_{stamp()}.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), "utf-8")
    return path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()]


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- statistics


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion (behaves well near 0 and 1)."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 4), round(c + h, 4))


def bootstrap_ci(items: list, stat, n: int = BOOT, seed: int = SEED) -> tuple[float, float]:
    """Percentile bootstrap: resample items with replacement, recompute stat."""
    rng = random.Random(seed)
    vals = sorted(stat([rng.choice(items) for _ in items]) for _ in range(n))
    return (round(vals[int(0.025 * n)], 4), round(vals[int(0.975 * n) - 1], 4))


def classification(pairs: list[tuple[str, str]]) -> dict:
    """pairs = (gold, predicted). Accuracy, per-class P/R/F1, macro-F1, confusion matrix."""
    n = len(pairs)
    correct = sum(g == p for g, p in pairs)
    per = {}
    for c in CLASSES:
        tp = sum(g == c and p == c for g, p in pairs)
        fp = sum(g != c and p == c for g, p in pairs)
        fn = sum(g == c and p != c for g, p in pairs)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[c] = {
            "support": tp + fn,
            "predicted": tp + fp,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "recall_ci95": wilson(tp, tp + fn),
            "f1": round(f1, 4),
        }
    confusion = {g: {p: sum(a == g and b == p for a, b in pairs) for p in CLASSES} for g in CLASSES}
    return {
        "n": n,
        "accuracy": round(correct / n, 4),
        "accuracy_ci95": wilson(correct, n),
        "macro_f1": round(macro_f1(pairs), 4),
        "macro_f1_ci95": bootstrap_ci(pairs, macro_f1),
        "per_class": per,
        "confusion_gold_by_predicted": confusion,
    }


def macro_f1(pairs: list[tuple[str, str]]) -> float:
    total = 0.0
    for c in CLASSES:
        tp = sum(g == c and p == c for g, p in pairs)
        fp = sum(g != c and p == c for g, p in pairs)
        fn = sum(g == c and p != c for g, p in pairs)
        total += 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    return total / len(CLASSES)


# ---------------------------------------------------------------- search


async def eval_search() -> None:
    from app.models.embeddings import Embedder
    from app.tools.search import SearchInput, search_reviews

    queries = read_jsonl(EVAL_DIR / "search_queries.jsonl")
    labels: dict[tuple[str, int], int] = {
        (r["query_id"], int(r["review_id"])): int(r["relevant"])
        for r in read_csv(EVAL_DIR / "search_labels.csv")
    }
    s = get_settings()
    ctx = ToolContext(
        sessionmaker=get_sessionmaker(),
        settings=s,
        embedder=Embedder(s.embed_model, s.ml_device, s.ml_batch_size),
    )
    per_query = []
    for q in queries:
        row = {"id": q["id"], "query": q["query"], "game": q.get("game")}
        for mode in MODES:
            # k=10, exactly as the judging pool was built; P@5 reads the first five.
            args = SearchInput(query=q["query"], game=q.get("game"), k=10, **q.get("filters", {}))
            ids = [r.review_id for r in (await search_reviews(ctx, args, mode=mode)).reviews]
            judged = [labels.get((q["id"], i)) for i in ids]
            unjudged = sum(j is None for j in judged[:10])
            rel = [j or 0 for j in judged]  # unjudged counts as not relevant
            row[mode] = {
                "p@5": sum(rel[:5]) / 5,
                "p@10": sum(rel[:10]) / 10,
                "unjudged_in_top10": unjudged,
                "top5": ids[:5],
            }
        per_query.append(row)

    summary = {}
    for mode in MODES:
        p5 = [r[mode]["p@5"] for r in per_query]
        p10 = [r[mode]["p@10"] for r in per_query]
        summary[mode] = {
            "mean_p@5": round(sum(p5) / len(p5), 4),
            "p@5_ci95": bootstrap_ci(p5, lambda xs: sum(xs) / len(xs)),
            "mean_p@10": round(sum(p10) / len(p10), 4),
            "unjudged_in_top10": sum(r[mode]["unjudged_in_top10"] for r in per_query),
        }
    paired = {}
    for a, b in (("hybrid", "semantic"), ("hybrid", "keyword"), ("semantic", "keyword")):
        diffs = [r[a]["p@5"] - r[b]["p@5"] for r in per_query]
        paired[f"{a}_vs_{b}"] = {
            "wins": sum(d > 0 for d in diffs),
            "ties": sum(d == 0 for d in diffs),
            "losses": sum(d < 0 for d in diffs),
            "mean_diff": round(sum(diffs) / len(diffs), 4),
            "mean_diff_ci95": bootstrap_ci(diffs, lambda xs: sum(xs) / len(xs)),
        }
    best = max(MODES, key=lambda m: summary[m]["mean_p@5"])
    payload = {
        "kind": "search",
        "created_at": datetime.now(UTC).isoformat(),
        "n_queries": len(per_query),
        "summary": summary,
        "paired": paired,
        "best_mode_by_mean_p@5": best,
        "per_query": per_query,
    }
    path = write_result("search", payload)

    print(f"{'mode':<10}{'P@5':>7}  {'95% CI':<16}{'P@10':>7}  unjudged")
    for m in MODES:
        x = summary[m]
        ci = f"[{x['p@5_ci95'][0]:.2f}, {x['p@5_ci95'][1]:.2f}]"
        print(
            f"{m:<10}{x['mean_p@5']:>7.3f}  {ci:<16}{x['mean_p@10']:>7.3f}  "
            f"{x['unjudged_in_top10']}"
        )
    for k, v in paired.items():
        ci = f"[{v['mean_diff_ci95'][0]:+.2f}, {v['mean_diff_ci95'][1]:+.2f}]"
        print(
            f"{k:<22} W/T/L {v['wins']}/{v['ties']}/{v['losses']}  "
            f"mean diff {v['mean_diff']:+.3f} {ci}"
        )
    print(f"\nbest by mean P@5: {best}\nwrote {path}")


# ---------------------------------------------------------------- sentiment


async def eval_sentiment() -> None:
    gold = {int(r["review_id"]): r["label"] for r in read_csv(EVAL_DIR / "sentiment_labels.csv")}
    async with get_sessionmaker()() as session:
        rows = (
            await session.execute(
                text(
                    "SELECT r.review_id, g.slug, r.sentiment_label, r.voted_up FROM reviews r "
                    "JOIN games g ON g.id = r.game_id WHERE r.review_id = ANY(:ids)"
                ),
                {"ids": list(gold)},
            )
        ).all()
    found = {r.review_id: r for r in rows}
    missing = sorted(set(gold) - set(found))
    if missing:
        sys.exit(f"{len(missing)} labelled reviews are not in the database: {missing[:5]}")
    model = [(gold[i], found[i].sentiment_label) for i in gold]
    thumbs = [(gold[i], "positive" if found[i].voted_up else "negative") for i in gold]
    # Secondary view: only the reviews labelled negative or positive, where thumbs can be right.
    polar = [i for i in gold if gold[i] != "neutral"]
    binary = {
        "n": len(polar),
        "model_accuracy": round(
            sum(found[i].sentiment_label == gold[i] for i in polar) / len(polar), 4
        ),
        "thumbs_accuracy": round(
            sum(("positive" if found[i].voted_up else "negative") == gold[i] for i in polar)
            / len(polar),
            4,
        ),
    }
    per_game = {}
    for g in sorted({r.slug for r in rows}):
        sub = [(gold[i], found[i].sentiment_label) for i in gold if found[i].slug == g]
        per_game[g] = {"n": len(sub), "accuracy": round(sum(a == b for a, b in sub) / len(sub), 4)}
    payload = {
        "kind": "sentiment",
        "created_at": datetime.now(UTC).isoformat(),
        "model": get_settings().sentiment_model,
        "gold_distribution": dict(Counter(gold.values())),
        "classifier": classification(model),
        "thumbs_baseline": classification(thumbs),
        "polar_only": binary,
        "classifier_per_game": per_game,
        "note": "Thumbs baseline maps up->positive, down->negative, so it never predicts neutral.",
    }
    path = write_result("sentiment", payload)
    for name in ("classifier", "thumbs_baseline"):
        x = payload[name]
        print(
            f"\n{name}: accuracy {x['accuracy']:.3f} {x['accuracy_ci95']}  "
            f"macro-F1 {x['macro_f1']:.3f} {x['macro_f1_ci95']}"
        )
        for c in CLASSES:
            p = x["per_class"][c]
            print(
                f"  {c:<9} n={p['support']:<4} P={p['precision']:.2f} R={p['recall']:.2f} "
                f"F1={p['f1']:.2f}"
            )
        print("  confusion (rows gold, cols predicted):", x["confusion_gold_by_predicted"])
    print(f"\npolar only: {binary}\nper game: {per_game}\nwrote {path}")


# ---------------------------------------------------------------- agent


async def args_match(session, tool: str, expected: dict, actual: dict) -> bool:
    """True if every expected key matches the call, comparing games and patches after
    resolution (so "S23" and "Burning Springs (S23)" are the same patch)."""
    try:
        parsed = TOOLS[tool].input_model.model_validate(actual).model_dump()
    except ValidationError:
        return False
    game = None
    if parsed.get("game"):
        try:
            game = await resolve_game(session, parsed["game"])
        except ToolError:
            return False
    for key, want in expected.items():
        got = parsed.get(key)
        if key == "game":
            try:
                if game is None or (await resolve_game(session, want)).id != game.id:
                    return False
            except ToolError:
                return False
        elif key in PATCH_KEYS:
            if game is None or got is None:
                return False
            try:
                a = await resolve_patch(session, game, got)
                b = await resolve_patch(session, game, want)
            except ToolError:
                return False
            if a.id != b.id:
                return False
        elif isinstance(want, str):
            if not isinstance(got, str) or got.strip().lower() != want.strip().lower():
                return False
        elif got != want:
            return False
    return True


def args_valid(tool: str, args: dict) -> bool:
    spec = TOOLS.get(tool)
    if spec is None:
        return False
    try:
        spec.input_model.model_validate(args)
        return True
    except ValidationError:
        return False


async def eval_agent(
    limit: int | None, only: set[str] | None, queries_file: Path, tag: str, verify: bool
) -> None:
    from app.agent.loop import Agent
    from app.models.embeddings import Embedder
    from app.models.providers import make_chat_model

    s = get_settings()
    queries = read_jsonl(queries_file)
    if only:
        queries = [q for q in queries if q["id"] in only]
    if limit:
        queries = queries[:limit]
    embedder = Embedder(s.embed_model, s.ml_device, s.ml_batch_size)
    await asyncio.to_thread(embedder.embed_query, "warm up")
    ctx = ToolContext(sessionmaker=get_sessionmaker(), settings=s, embedder=embedder)
    from app.agent.loop import AgentConfig

    cfg = AgentConfig(num_ctx=s.llm_num_ctx, verify=verify)
    agent = Agent(ctx, make_chat_model(s), provider=s.llm_provider, model=s.llm_model, config=cfg)

    results = []
    for q in queries:
        calls: list[dict] = []
        final, error, run_id = None, None, None
        t0 = time.perf_counter()
        async for ev in agent.run(q["question"], source="eval"):
            t = ev["type"]
            if t == "run_started":
                run_id = ev["run_id"]
            elif t == "tool_call_start":
                calls.append({"step": ev["step"], "tool": ev["tool"], "args": ev["args"]})
            elif t == "tool_call_end":
                calls[-1]["error"] = ev["error"]
                calls[-1]["review_ids"] = (ev["summary"] or {}).get("review_ids", [])
            elif t == "final":
                final = ev
            elif t == "error":
                error = ev["message"]
        wall_ms = round((time.perf_counter() - t0) * 1000)

        expected = set(q["expected_tools"])
        allowed = expected | set(q.get("acceptable_tools", []))
        called = [c["tool"] for c in calls]
        distinct = set(called)
        exp_args = q.get("expected_args", {})
        arg_hits = {}
        async with get_sessionmaker()() as session:
            for tool, want in exp_args.items():
                hits = [
                    await args_match(session, tool, want, c["args"])
                    for c in calls
                    if c["tool"] == tool
                ]
                arg_hits[tool] = any(hits)
        score = {
            "exact": distinct - set(q.get("acceptable_tools", [])) == expected
            and distinct <= allowed,
            "covered": expected <= distinct,
            "first": (called[0] in expected) if called else not expected,
            "no_unexpected": distinct <= allowed,
            "args_valid": all(args_valid(c["tool"], c["args"]) for c in calls),
            "expected_args": all(arg_hits.values()) if exp_args else None,
            "tool_errors": sum(bool(c.get("error")) for c in calls),
        }
        usage = (final or {}).get("usage", {})
        results.append(
            {
                "id": q["id"],
                "type": q["type"],
                "question": q["question"],
                "expected_tools": sorted(expected),
                "acceptable_tools": sorted(q.get("acceptable_tools", [])),
                "calls": calls,
                "score": score,
                "expected_args_detail": arg_hits,
                "answer": (final or {}).get("answer"),
                "citations": (final or {}).get("citations"),
                "error": error,
                "run_id": run_id,
                "latency_ms": usage.get("latency_ms", wall_ms),
                "steps": usage.get("steps"),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
            }
        )
        flag = "ok " if score["exact"] else ("cov" if score["covered"] else "MISS")
        print(
            f"{q['id']} [{q['type']:<6}] {flag} {wall_ms / 1000:6.1f}s  "
            f"called={called} expected={sorted(expected)}" + (f"  ERROR {error}" if error else ""),
            flush=True,
        )

    summary = summarise_agent(results)
    payload = {
        "kind": "agent",
        "created_at": datetime.now(UTC).isoformat(),
        "provider": s.llm_provider,
        "model": s.llm_model,
        "num_ctx": s.llm_num_ctx,
        "search_mode": s.search_mode,
        "queries_file": queries_file.name,
        "queries_file_sha256": sha256(queries_file),
        "verifier": verify,
        "summary": summary,
        "results": results,
    }
    path = write_result(tag, payload)
    print_agent_summary(summary)
    print(f"wrote {path}")
    n = await write_citation_sheet(results, path.stem)
    if n:
        print(f"wrote {n} citation rows to {SHEETS / (path.stem + '_citations.csv')}")


def sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarise_agent(results: list[dict]) -> dict:
    def rate(rows, key):
        vals = [r["score"][key] for r in rows if r["score"][key] is not None]
        k = sum(bool(v) for v in vals)
        return {
            "k": k,
            "n": len(vals),
            "rate": round(k / len(vals), 4) if vals else None,
            "ci95": wilson(k, len(vals)),
        }

    by_type = {}
    for t in ("single", "multi", "none"):
        rows = [r for r in results if r["type"] == t]
        if rows:
            by_type[t] = {k: rate(rows, k) for k in ("exact", "covered", "first")}
    lat = sorted(r["latency_ms"] for r in results)
    done = [r for r in results if not r["error"]]
    kept = sum(len((r["citations"] or {}).get("kept", [])) for r in results)
    removed = sum(len((r["citations"] or {}).get("removed", [])) for r in results)
    uncited = sum(len((r["citations"] or {}).get("uncited_sentences", [])) for r in results)
    return {
        "n": len(results),
        **{
            k: rate(results, k)
            for k in ("exact", "covered", "first", "no_unexpected", "args_valid", "expected_args")
        },
        "by_type": by_type,
        "runs_with_error": len(results) - len(done),
        "tool_errors": sum(r["score"]["tool_errors"] for r in results),
        "latency_ms": {
            "median": lat[len(lat) // 2] if lat else None,
            "p90": lat[min(len(lat) - 1, int(0.9 * len(lat)))] if lat else None,
            "max": lat[-1] if lat else None,
        },
        "tokens": {
            "prompt_total": sum(r["prompt_tokens"] or 0 for r in results),
            "completion_total": sum(r["completion_tokens"] or 0 for r in results),
        },
        "citations": {"kept": kept, "removed_invalid": removed, "uncited_sentences": uncited},
    }


def print_agent_summary(s: dict) -> None:
    print(f"\nn={s['n']}")
    for k in ("exact", "covered", "first", "no_unexpected", "args_valid", "expected_args"):
        x = s[k]
        if x["n"]:
            print(f"  {k:<14} {x['k']}/{x['n']} = {x['rate']:.2f}  95% CI {x['ci95']}")
    for t, v in s["by_type"].items():
        print(
            f"  {t:<7} exact {v['exact']['k']}/{v['exact']['n']}  "
            f"covered {v['covered']['k']}/{v['covered']['n']}  "
            f"first {v['first']['k']}/{v['first']['n']}"
        )
    print(f"  runs with error {s['runs_with_error']}, tool errors {s['tool_errors']}")
    print(f"  latency {s['latency_ms']}  tokens {s['tokens']}  citations {s['citations']}")


SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
CITE = re.compile(r"\[#(\d+)\]")


async def write_citation_sheet(results: list[dict], stem: str) -> int:
    """One row per (sentence, cited review) for hand checking. Holds review text, so it goes
    to the gitignored sheets folder; `citations` scores it once `supports` is filled in."""
    pairs = []
    for r in results:
        for sent in SENT_SPLIT.split(r["answer"] or ""):
            for rid in dict.fromkeys(int(x) for x in CITE.findall(sent)):
                pairs.append((r["id"], r["run_id"], sent.strip(), rid))
    if not pairs:
        return 0
    async with get_sessionmaker()() as session:
        rows = await session.execute(
            text("SELECT review_id, text FROM reviews WHERE review_id = ANY(:ids)"),
            {"ids": sorted({p[3] for p in pairs})},
        )
        texts = {r.review_id: re.sub(r"\s+", " ", r.text)[:1200] for r in rows}
    SHEETS.mkdir(parents=True, exist_ok=True)
    with (SHEETS / f"{stem}_citations.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "run_id", "sentence", "review_id", "review_text", "supports"])
        for qid, run_id, sent, rid in pairs:
            w.writerow([qid, run_id, sent, rid, texts.get(rid, ""), ""])
    return len(pairs)


# ---------------------------------------------------------------- citations


def eval_citations(sheet: Path) -> None:
    rows = read_csv(sheet)
    bad = [r for r in rows if r["supports"].strip() not in ("0", "1", "")]
    if bad:
        sys.exit(f"'supports' must be 1, 0 or blank; bad rows: {[r['review_id'] for r in bad]}")
    done = [r for r in rows if r["supports"].strip()]
    k = sum(r["supports"].strip() == "1" for r in done)
    by_q: dict[str, list[int]] = {}
    for r in done:
        by_q.setdefault(r["query_id"], []).append(int(r["supports"]))
    payload = {
        "kind": "citations",
        "created_at": datetime.now(UTC).isoformat(),
        "sheet": sheet.name,
        "n_rows": len(rows),
        "n_judged": len(done),
        "supported": k,
        "accuracy": round(k / len(done), 4) if done else None,
        "accuracy_ci95": wilson(k, len(done)),
        "per_query": {q: {"n": len(v), "supported": sum(v)} for q, v in sorted(by_q.items())},
        "unsupported": [
            {"query_id": r["query_id"], "review_id": int(r["review_id"]), "sentence": r["sentence"]}
            for r in done
            if r["supports"].strip() == "0"
        ],
    }
    path = write_result("citations", payload)
    print(
        f"citation accuracy {k}/{len(done)} = {payload['accuracy']}  "
        f"95% CI {payload['accuracy_ci95']}\nwrote {path}"
    )


# ---------------------------------------------------------------- verifier


async def eval_verifier(results_path: Path, sheet: Path, negatives: bool) -> None:
    """Run the citation verifier's judge over answers whose citations are already labelled,
    and compare its verdicts with the labels. Same answers, so on vs off differs only by the
    verifier. `negatives` (dev only) adds each claim paired with a review cited for a
    different question: known mismatches, to check the judge can say no."""
    from app.agent.verifier import extract_claims, judge
    from app.models.providers import make_chat_model
    from app.tools.base import fetch_reviews

    s = get_settings()
    results = json.loads(results_path.read_text("utf-8"))["results"]
    labels: dict[str, list[dict]] = {}
    for r in read_csv(sheet):
        labels.setdefault(r["query_id"], []).append(r)
    llm = make_chat_model(s)
    rng = random.Random(SEED)
    all_cited = [(r["id"], int(x["review_id"])) for r in results for x in labels.get(r["id"], [])]

    rows, lat, tok_in, tok_out, mismatched = [], [], 0, 0, []
    for r in results:
        claims = extract_claims(r["answer"] or "")
        pairs = [(c.text, rid) for c in claims for rid in c.ids]
        gold = labels.get(r["id"], [])
        if not pairs:
            continue
        if [p[1] for p in pairs] != [int(g["review_id"]) for g in gold]:
            mismatched.append(r["id"])
            continue
        items = [
            (text_, rid, int(g["supports"]), "real")
            for (text_, rid), g in zip(pairs, gold, strict=True)
        ]
        if negatives:
            for c in claims:
                other = [rid for q, rid in all_cited if q != r["id"] and rid not in c.ids]
                items.append((c.text, rng.choice(other), 0, "swapped"))
        async with get_sessionmaker()() as session:
            revs = {x.review_id: x for x in await fetch_reviews(session, [i[1] for i in items])}
        t0 = time.perf_counter()
        got, usage, err = await judge(
            [(i[0], revs[i[1]]) for i in items], llm, question=r["question"]
        )
        real = [g for g, i in zip(got, items, strict=True) if i[3] == "real"]
        lat.append(round((time.perf_counter() - t0) * 1000 * len(real) / len(items)))
        tok_in += usage["input_tokens"]
        tok_out += usage["output_tokens"]
        for i, g in zip(items, got, strict=True):
            rows.append(
                {
                    "query_id": r["id"],
                    "review_id": i[1],
                    "claim": i[0],
                    "gold": i[2],
                    "kind": i[3],
                    "verdict": g,
                    "error": err,
                }
            )
        print(
            f"{r['id']}: {sum(g is False for g in real)}/{len(real)} removed"
            + (f"  ERROR {err}" if err else ""),
            flush=True,
        )

    def stats(sub: list[dict]) -> dict:
        n = len(sub)
        good = [x for x in sub if x["gold"] == 1]
        bad = [x for x in sub if x["gold"] == 0]
        kept = [x for x in sub if x["verdict"] is not False]
        removed = [x for x in sub if x["verdict"] is False]
        k_good = sum(x["gold"] for x in kept)
        return {
            "n": n,
            "unsupported_in_labels": len(bad),
            "judge_accuracy": round(
                sum((x["verdict"] is True) == (x["gold"] == 1) for x in sub) / n, 4
            )
            if n
            else None,
            "bad_caught": f"{sum(x['verdict'] is False for x in bad)}/{len(bad)}",
            "bad_caught_rate_ci95": wilson(sum(x["verdict"] is False for x in bad), len(bad)),
            "good_removed": f"{sum(x['verdict'] is False for x in good)}/{len(good)}",
            "removals_that_were_right": f"{sum(x['gold'] == 0 for x in removed)}/{len(removed)}",
            "unjudged": sum(x["verdict"] is None for x in sub),
            "citation_accuracy_off": round(len(good) / n, 4) if n else None,
            "citation_accuracy_off_ci95": wilson(len(good), n),
            "citation_accuracy_on": round(k_good / len(kept), 4) if kept else None,
            "citation_accuracy_on_ci95": wilson(k_good, len(kept)),
            "citations_kept_on": len(kept),
        }

    real_rows = [x for x in rows if x["kind"] == "real"]
    lat_sorted = sorted(lat)
    payload = {
        "kind": "verifier",
        "created_at": datetime.now(UTC).isoformat(),
        "model": s.llm_model,
        "results_file": results_path.name,
        "labels_file": sheet.name,
        "real": stats(real_rows),
        "swapped_negatives": stats([x for x in rows if x["kind"] == "swapped"])
        if negatives
        else None,
        "latency_ms_per_answer": {
            "median": lat_sorted[len(lat_sorted) // 2] if lat_sorted else None,
            "max": lat_sorted[-1] if lat_sorted else None,
        },
        "tokens": {"prompt": tok_in, "completion": tok_out},
        "misaligned_answers": mismatched,
        "pairs": [{k: v for k, v in x.items() if k != "claim"} for x in rows],
    }
    path = write_result("verifier" if not negatives else "dev_verifier", payload)
    print(
        json.dumps(
            {
                k: payload[k]
                for k in (
                    "real",
                    "swapped_negatives",
                    "latency_ms_per_answer",
                    "tokens",
                    "misaligned_answers",
                )
            },
            indent=1,
        )
    )
    print(f"wrote {path}")


# ---------------------------------------------------------------- fix-first ranking


async def eval_fixfirst() -> None:
    """No ground truth exists for 'what to fix first', so this measures what can be measured:
    how much the top of the list moves when each weight changes by +-50%, how it differs from
    ranking by volume alone, and how often the bootstrap says the top 3 is within noise."""
    from scipy.stats import kendalltau

    from app.insights.fix_first import WEIGHTS, add_trend, score_topics, topic_stats
    from app.tools.base import MIN_SAMPLE, list_patches

    perturb = {}
    for k in WEIGHTS:
        for f in (0.5, 1.5):
            perturb[f"{k} x{f}"] = {**WEIGHTS, k: WEIGHTS[k] * f}

    def ranked_ids(ps):
        return [p.cluster_id for p in ps if p.rank is not None]

    slices = []
    async with get_sessionmaker()() as session:
        games = (await session.execute(text("SELECT slug FROM games ORDER BY slug"))).all()
        for (slug,) in games:
            game = await resolve_game(session, slug)
            for patch in await list_patches(session, game.id):
                params = {"g": game.id, "p": patch.id}
                where = "r.game_id = :g AND r.patch_id = :p AND r.processed_at IS NOT NULL"
                topics, total, _ = await topic_stats(session, game, where, params)
                topics = [t for t in topics if t.n > 0]
                if total < MIN_SAMPLE:
                    continue
                before = await add_trend(session, game, patch, topics)
                base = score_topics(topics, total)
                ids = ranked_ids(base)
                if len(ids) < 3:
                    continue
                score = {p.cluster_id: p.score for p in base if p.rank}
                elig = {t.cluster_id: t for t in topics if t.cluster_id in score}
                volume = sorted(elig, key=lambda c: (-elig[c].n, c))
                row = {
                    "game": slug,
                    "patch": patch.version,
                    "reviews": total,
                    "topics_ranked": len(ids),
                    "has_previous": before is not None,
                    "trend_used": any(p.components and p.components.trend > 0 for p in base),
                    "top3": ids[:3],
                    "top3_labels": [p.label for p in base[:3]],
                    "top3_probability": [p.top3_probability for p in base[:3]],
                    "volume_top3": volume[:3],
                    "volume_top1_thumbs_down_pct": next(
                        p.thumbs_down_pct for p in base if p.cluster_id == volume[0]
                    ),
                    "perturb": {},
                }
                for name, w in perturb.items():
                    alt = score_topics(topics, total, w)
                    alt_score = {p.cluster_id: p.score for p in alt if p.rank}
                    keys = sorted(score)
                    tau = kendalltau([score[k] for k in keys], [alt_score[k] for k in keys])[0]
                    row["perturb"][name] = {
                        "top1_same": ranked_ids(alt)[0] == ids[0],
                        "top3_overlap": len(set(ranked_ids(alt)[:3]) & set(ids[:3])),
                        "kendall_tau": None if math.isnan(tau) else round(float(tau), 3),
                    }
                slices.append(row)

    n = len(slices)
    sens = {}
    for name in perturb:
        rows = [s["perturb"][name] for s in slices]
        taus = [r["kendall_tau"] for r in rows if r["kendall_tau"] is not None]
        sens[name] = {
            "top1_same": sum(r["top1_same"] for r in rows),
            "top3_identical": sum(r["top3_overlap"] == 3 for r in rows),
            "mean_top3_overlap": round(sum(r["top3_overlap"] for r in rows) / n, 2),
            "median_kendall_tau": round(sorted(taus)[len(taus) // 2], 3) if taus else None,
        }
    vol = {
        "top1_same": sum(s["top3"][0] == s["volume_top3"][0] for s in slices),
        "top3_identical_set": sum(set(s["top3"]) == set(s["volume_top3"]) for s in slices),
        "mean_top3_overlap": round(
            sum(len(set(s["top3"]) & set(s["volume_top3"])) for s in slices) / n, 2
        ),
        "volume_top1_mostly_thumbs_up": sum(s["volume_top1_thumbs_down_pct"] < 50 for s in slices),
        "of_which_demoted_from_top1": sum(
            s["volume_top1_thumbs_down_pct"] < 50 and s["top3"][0] != s["volume_top3"][0]
            for s in slices
        ),
    }
    p1 = sorted(s["top3_probability"][0] for s in slices)
    noise = {
        "median_p_top3_of_rank1": p1[len(p1) // 2],
        "rank1_p_at_least_0.8": sum(x >= 0.8 for x in p1),
        "all_top3_p_at_least_0.5": sum(
            all(x >= 0.5 for x in s["top3_probability"]) for s in slices
        ),
    }
    payload = {
        "slices": n,
        "slices_with_previous_patch": sum(s["has_previous"] for s in slices),
        "slices_where_trend_scored": sum(s["trend_used"] for s in slices),
        "weights": WEIGHTS,
        "sensitivity": sens,
        "vs_volume": vol,
        "noise": noise,
        "per_slice": slices,
    }
    path = write_result("fixfirst", payload)
    print(f"{n} game x patch slices (>= {MIN_SAMPLE} reviews, >= 3 ranked topics)")
    print(
        f"trend scored in {payload['slices_where_trend_scored']} of "
        f"{payload['slices_with_previous_patch']} slices with a previous patch"
    )
    print("sensitivity:")
    for k, v in sens.items():
        print(
            f"  {k:<14} top1 same {v['top1_same']}/{n}  top3 identical "
            f"{v['top3_identical']}/{n}  mean overlap {v['mean_top3_overlap']}/3  "
            f"median tau {v['median_kendall_tau']}"
        )
    print("vs volume:", vol)
    print("noise:", noise)
    print("wrote", path)


# ---------------------------------------------------------------- spike alerts


async def eval_spikes(n_perm: int = 200, n_sim: int = 100) -> None:
    """Spike detector, four measures (thresholds were fixed before this was first run):
    1. backtest: what fired on every consecutive patch pair;
    2. false alarms: spikes per comparison when patch labels are shuffled (no real change);
    3. power (SIMULATED): detection rate when one topic's share is multiplied by m;
    4. time to alert: days after release until each real spike first fires."""
    import numpy as np

    from app.insights.spikes import TopicCounts, detect, pair_counts, spike_report
    from app.tools.base import list_patches
    from app.tools.clustering import latest_run_id

    rng = np.random.default_rng(SEED)
    backtest, perm_rows, power, ttl = [], [], [], []
    async with get_sessionmaker()() as session:
        games = (await session.execute(text("SELECT slug FROM games ORDER BY slug"))).all()
        for (slug,) in games:
            game = await resolve_game(session, slug)
            patches = await list_patches(session, game.id)
            run = await latest_run_id(session, game.id)
            for before, after in zip(patches, patches[1:], strict=False):
                rep = await spike_report(session, game, after)
                backtest.append(
                    {
                        "game": slug,
                        "patch": after.version,
                        "previous": before.version,
                        "reviews_before": rep.reviews_before,
                        "reviews_after": rep.reviews_after,
                        "status": rep.status,
                        "spikes": [
                            {
                                k: getattr(a, k)
                                for k in (
                                    "label",
                                    "before_count",
                                    "after_count",
                                    "change_pp",
                                    "rate_ratio",
                                    "p_value",
                                    "pct_recommended",
                                    "example_ids",
                                )
                            }
                            for a in rep.alerts
                            if a.level == "spike"
                        ],
                        "watches": [
                            {
                                "label": a.label,
                                "after_count": a.after_count,
                                "change_pp": a.change_pp,
                                "missing": a.missing,
                            }
                            for a in rep.alerts
                            if a.level == "watch"
                        ],
                        "reception_alert": bool(rep.reception and rep.reception.alert),
                        "reception_change_pp": rep.reception.change_pp if rep.reception else None,
                    }
                )
                # review-level topic ids for both patches (-1 = not a complaint topic)
                rows = (
                    await session.execute(
                        text("""
                          SELECT r.patch_id, coalesce(c.id, -1) AS cid
                          FROM reviews r
                          LEFT JOIN cluster_members m ON m.review_id = r.review_id
                          LEFT JOIN clusters c ON c.id = m.cluster_id AND c.run_id = :run
                          WHERE r.game_id = :g AND r.patch_id IN (:pb, :pa)
                            AND r.processed_at IS NOT NULL
                            AND (m.cluster_id IS NULL OR c.id IS NOT NULL)
                        """),
                        {"run": run, "g": game.id, "pb": before.id, "pa": after.id},
                    )
                ).all()
                topics, _ = await pair_counts(session, game, before, after)
                ids = [t.cluster_id for t in topics]
                pos = {c: i for i, c in enumerate(ids)}
                cid = np.array([pos.get(r.cid, -1) for r in rows])
                is_after = np.array([r.patch_id == after.id for r in rows])
                nb, na = int((~is_after).sum()), int(is_after.sum())

                k_topics = len(ids)

                def counts(mask, _cid=cid, _k=k_topics):
                    v = _cid[mask]
                    return np.bincount(v[v >= 0], minlength=_k)

                # 2. permutation null
                fired = 0
                for _ in range(n_perm):
                    perm = rng.permutation(is_after)
                    cb, ca = counts(~perm), counts(perm)
                    fake = [
                        TopicCounts(c, "", int(b), int(a))
                        for c, b, a in zip(ids, cb, ca, strict=True)
                    ]
                    fired += sum(x.level == "spike" for x in detect(fake, nb, na))
                perm_rows.append(
                    {
                        "game": slug,
                        "patch": after.version,
                        "nb": nb,
                        "na": na,
                        "topics": len(ids),
                        "spikes_per_comparison": fired / n_perm,
                    }
                )

                # 3. simulated power: topic j's share x m, the rest unchanged (from before rates)
                cb = counts(~is_after)
                rates = cb / max(nb, 1)
                for j in range(len(ids)):
                    if cb[j] < 5:
                        continue
                    for m in (1.5, 2.0, 3.0, 4.0):
                        hit = 0
                        for _ in range(n_sim):
                            r = rates.copy()
                            r[j] = min(1.0, r[j] * m)
                            sim = rng.binomial(na, r)
                            fake = [
                                TopicCounts(c, "", int(b), int(a))
                                for c, b, a in zip(ids, cb, sim, strict=True)
                            ]
                            hit += any(
                                x.cluster_id == ids[j] and x.level == "spike"
                                for x in detect(fake, nb, na)
                            )
                        power.append(
                            {
                                "game": slug,
                                "patch": after.version,
                                "na": na,
                                "base_rate_pct": round(100 * rates[j], 2),
                                "m": m,
                                "detected": hit / n_sim,
                            }
                        )

                # 4. time to alert for real spikes
                for sp in [a for a in rep.alerts if a.level == "spike"]:
                    first_watch = first_spike = None
                    for d in range(1, 121):
                        r = await spike_report(session, game, after, days=d)
                        a = next((x for x in r.alerts if x.cluster_id == sp.cluster_id), None)
                        if a and first_watch is None:
                            first_watch = d
                        if a and a.level == "spike":
                            first_spike = d
                            break
                    ttl.append(
                        {
                            "game": slug,
                            "patch": after.version,
                            "topic": sp.label,
                            "first_watch_day": first_watch,
                            "first_spike_day": first_spike,
                        }
                    )

    comps = [b for b in backtest if b["status"] == "ok"]
    fa = [p["spikes_per_comparison"] for p in perm_rows]
    pw = {}
    for m in (1.5, 2.0, 3.0, 4.0):
        rows_m = [p for p in power if p["m"] == m]
        bands = {"<1%": lambda r: r < 1, "1-3%": lambda r: 1 <= r < 3, ">=3%": lambda r: r >= 3}
        pw[str(m)] = {
            "all": round(sum(p["detected"] for p in rows_m) / len(rows_m), 3),
            "n_topics": len(rows_m),
            **{
                b: round(
                    sum(p["detected"] for p in rows_m if f(p["base_rate_pct"]))
                    / max(1, sum(1 for p in rows_m if f(p["base_rate_pct"]))),
                    3,
                )
                for b, f in bands.items()
            },
        }
    payload = {
        "comparisons": len(comps),
        "spikes": sum(len(b["spikes"]) for b in comps),
        "comparisons_with_spike": sum(bool(b["spikes"]) for b in comps),
        "watches": sum(len(b["watches"]) for b in comps),
        "reception_alerts": sum(b["reception_alert"] for b in comps),
        "false_alarms_per_comparison_mean": round(float(np.mean(fa)), 4),
        "false_alarms_per_comparison_max": round(float(np.max(fa)), 4),
        "n_perm": n_perm,
        "power_simulated": pw,
        "n_sim": n_sim,
        "time_to_alert": ttl,
        "backtest": backtest,
        "permutation": perm_rows,
    }
    path = write_result("spikes", payload)
    print(
        f"{payload['comparisons']} comparisons: {payload['spikes']} spikes in "
        f"{payload['comparisons_with_spike']}, {payload['watches']} watches, "
        f"{payload['reception_alerts']} reception alerts"
    )
    for b in comps:
        for sp in b["spikes"]:
            print(
                f"  SPIKE {b['game']} {b['patch']}: {sp['label']} {sp['before_count']}->"
                f"{sp['after_count']} +{sp['change_pp']}pp x{sp['rate_ratio']} p={sp['p_value']}"
                f" rec={sp['pct_recommended']}%"
            )
    print(
        f"false alarms per comparison (shuffled labels, {n_perm} perms): mean "
        f"{payload['false_alarms_per_comparison_mean']}, worst pair "
        f"{payload['false_alarms_per_comparison_max']}"
    )
    print("power (simulated):", json.dumps(pw))
    print("time to alert:", json.dumps(ttl))
    print("wrote", path)


# ---------------------------------------------------------------- main


# ---------------------------------------------------------------- figures check


async def load_logged_run(session, run_id: str) -> dict | None:
    """A logged run with what the figures check needs: answer, question, the structured data of
    each successful tool call, and the (truncated) text of every review the tools returned."""
    from app.agent.figures import Call
    from app.tools.base import truncate

    row = (
        await session.execute(
            text("SELECT question, answer FROM agent_runs WHERE id = :id"), {"id": run_id}
        )
    ).first()
    if row is None:
        return None
    calls, ids = [], set()
    for tool, args, summary, error in await session.execute(
        text(
            "SELECT tool, args, result_summary, error FROM tool_calls "
            "WHERE run_id = :id ORDER BY id"
        ),
        {"id": run_id},
    ):
        if error or not summary:
            continue
        summary = dict(summary)
        ids.update(summary.pop("review_ids", []) or [])
        calls.append(Call(tool, args or {}, summary))
    texts = []
    if ids:
        texts = [
            truncate(t)
            for (t,) in await session.execute(
                text("SELECT text FROM reviews WHERE review_id = ANY(:ids)"), {"ids": list(ids)}
            )
        ]
    return {"question": row[0], "answer": row[1] or "", "calls": calls, "texts": texts}


CHECKER = Path(__file__).resolve().parents[1] / "app" / "agent" / "figures.py"


async def eval_figures(labels_path: Path, tag: str) -> None:
    from app.agent.figures import check, patches_from_catalog
    from app.agent.prompts import build_catalog

    rows = [r for r in read_csv(labels_path) if not r.get("duplicate_of")]
    results, pairs = [], []
    async with get_sessionmaker()() as session:
        patches = patches_from_catalog(await build_catalog(session))
        for r in rows:
            run = await load_logged_run(session, r["run_id"])
            if run is None:
                print(f"  missing run {r['run_id']}")
                continue
            fc = check(
                run["answer"],
                run["calls"],
                question=run["question"],
                review_texts=run["texts"],
                known_patches=patches,
            )
            # "meaning" = a real tool number given the wrong meaning: outside this check's scope,
            # reported separately and not counted as a miss.
            all_labels = {k for k in r["errors"].split(";") if k}
            labelled = all_labels & {"order", "superlative", "figure"}
            flagged = {i.kind if i.kind != "rank" else "order" for i in fc.issues}
            pairs.append((bool(labelled), bool(flagged)))
            results.append(
                {
                    "run_id": r["run_id"],
                    "question": r["question"],
                    "labelled": sorted(labelled),
                    "out_of_scope": sorted(all_labels - labelled),
                    "label_note": r.get("note", ""),
                    "flagged": sorted(flagged),
                    "checked": fc.checked,
                    "issues": [i.to_json() for i in fc.issues],
                }
            )

    tp = sum(1 for lab, fl in pairs if lab and fl)
    fp = sum(1 for lab, fl in pairs if not lab and fl)
    fn = sum(1 for lab, fl in pairs if lab and not fl)
    tn = sum(1 for lab, fl in pairs if not lab and not fl)
    by_kind = {}
    for kind in ("order", "superlative", "figure"):
        k_tp = sum(1 for x in results if kind in x["labelled"] and kind in x["flagged"])
        k_fp = sum(1 for x in results if kind not in x["labelled"] and kind in x["flagged"])
        k_fn = sum(1 for x in results if kind in x["labelled"] and kind not in x["flagged"])
        by_kind[kind] = {"tp": k_tp, "fp": k_fp, "fn": k_fn}
    summary = {
        "answers": len(pairs),
        "labelled_with_error": tp + fn,
        "flagged": tp + fp,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(tp / (tp + fp), 3) if tp + fp else None,
        "precision_ci": wilson(tp, tp + fp) if tp + fp else None,
        "recall": round(tp / (tp + fn), 3) if tp + fn else None,
        "recall_ci": wilson(tp, tp + fn) if tp + fn else None,
        "false_flag_rate": round(fp / (fp + tn), 3) if fp + tn else None,
        "out_of_scope_errors": sum(1 for x in results if x["out_of_scope"]),
        "by_kind": by_kind,
        "claims_checked": {
            k: sum(x["checked"][k] for x in results) for k in ("order", "superlative", "figure")
        },
    }
    payload = {
        "kind": "figures",
        "created_at": stamp(),
        "labels_file": labels_path.name,
        "labels_sha256": sha256(labels_path),
        "checker_sha256": sha256(CHECKER),
        "summary": summary,
        "results": results,
    }
    path = write_result(tag, payload)
    for x in results:
        if x["labelled"] or x["flagged"]:
            mark = "TP" if x["labelled"] and x["flagged"] else ("FP" if x["flagged"] else "FN")
            print(f"[{mark}] {x['question'][:90]}")
            if x["label_note"]:
                print(f"       label: {x['labelled']} {x['label_note']}")
            for i in x["issues"]:
                print(f"       flag:  {i['kind']}: {i['detail']}")
    print(json.dumps(summary, indent=2))
    print(f"wrote {path}")


async def main(a: argparse.Namespace) -> None:
    try:
        if a.cmd == "search":
            await eval_search()
        elif a.cmd == "sentiment":
            await eval_sentiment()
        elif a.cmd == "agent":
            await eval_agent(
                a.limit,
                set(a.only.split(",")) if a.only else None,
                Path(a.queries) if a.queries else EVAL_DIR / "test_queries.jsonl",
                a.tag,
                a.verify,
            )
        elif a.cmd == "citations":
            eval_citations(Path(a.sheet))
        elif a.cmd == "verifier":
            await eval_verifier(Path(a.results), Path(a.sheet), a.negatives)
        elif a.cmd == "fixfirst":
            await eval_fixfirst()
        elif a.cmd == "spikes":
            await eval_spikes()
        elif a.cmd == "figures":
            await eval_figures(Path(a.labels), a.tag)
    finally:
        await get_engine().dispose()


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("search")
    sub.add_parser("sentiment")
    ag = sub.add_parser("agent")
    ag.add_argument("--limit", type=int)
    ag.add_argument("--only", help="comma-separated query ids, e.g. q01,q07")
    ag.add_argument("--queries", help="JSONL file (default data/eval/test_queries.jsonl)")
    ag.add_argument("--tag", default="agent", help="results file prefix")
    ag.add_argument("--verify", action="store_true", help="turn the citation verifier on")
    ci = sub.add_parser("citations")
    ci.add_argument("sheet")
    ve = sub.add_parser("verifier")
    ve.add_argument("results", help="agent results JSON whose citations are labelled")
    ve.add_argument("sheet", help="citation sheet with 'supports' filled in")
    ve.add_argument("--negatives", action="store_true", help="dev only: add swapped pairs")
    sub.add_parser("fixfirst")
    sub.add_parser("spikes")
    fi = sub.add_parser("figures")
    fi.add_argument("labels", help="CSV: run_id, duplicate_of, errors (order;superlative;figure)")
    fi.add_argument("--tag", default="figures", help="results file prefix")
    asyncio.run(main(p.parse_args()))
