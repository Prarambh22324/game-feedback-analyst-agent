"""Pre-agent check: does the local LLM pick the right tools?

The model gets the real tool names, descriptions and argument schemas (from the registry),
but each tool body is a dummy that returns a canned result. Each question runs a small
loop (max 4 steps) so multi-step questions can call a second tool after seeing the first
result. Nothing touches the database.

Scored per question:
- exact: the set of distinct tools called equals the expected set
- covered: every expected tool was called (extra calls allowed)
- first: the first tool called is one of the expected tools (or no call when none expected)
- args_valid: every call's arguments pass the tool's Pydantic schema

    uv run python -m scripts.probe_tool_selection [--reasoning] [--model qwen3:8b]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from datetime import UTC, datetime
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_ollama import ChatOllama
from pydantic import ValidationError

from app.config import get_settings
from app.tools.registry import TOOLS

MAX_STEPS = 4
OUT_DIR = Path(__file__).resolve().parents[1] / "eval" / "results"

SYSTEM = """You are a game feedback analyst. You answer questions about Steam player reviews \
using the tools provided. Today is 2027-01-01.
Games available (slug: name): fallout76: Fallout 76; nomanssky: No Man's Sky; \
cyberpunk2077: Cyberpunk 2077.
Call tools to get data; never invent numbers. If a question needs no data, answer directly."""

QUESTIONS = [
    ("What are players saying about server disconnects in Fallout 76?", {"search_reviews"}),
    ("Find No Man's Sky reviews that mention the corvette ship bug.", {"search_reviews"}),
    ("How has sentiment for Cyberpunk 2077 changed across patches?", {"analyze_sentiment"}),
    ("What are the biggest complaints about Fallout 76 right now?", {"cluster_complaints"}),
    (
        "Did No Man's Sky's Forsaken update improve reception compared to the update before it?",
        {"compare_patches"},
    ),
    ("Generate a PDF report on the impact of Cyberpunk 2077 patch 2.5.", {"generate_report"}),
    ("Which of the three games has the most positive reviews overall?", {"analyze_sentiment"}),
    (
        "Which complaints grew in Fallout 76 after Burning Springs? Then show me some reviews "
        "about the top one.",
        {"compare_patches", "search_reviews"},
    ),
    (
        "What are the main complaint topics in Cyberpunk 2077 during patch 2.31, and what do "
        "reviews say about the biggest one?",
        {"cluster_complaints", "search_reviews"},
    ),
    ("Hi! What kinds of questions can you answer?", set()),
]

DUMMY = {
    "search_reviews": {
        "returned": 2,
        "reviews": [
            {"id": 111, "text": "Constant disconnects, lost my loot twice."},
            {"id": 112, "text": "Crashes every hour since the update."},
        ],
    },
    "analyze_sentiment": {
        "groups": [
            {"group": "A", "reviews": 900, "pct_recommended": 71.0, "avg_sentiment": 0.21},
            {"group": "B", "reviews": 650, "pct_recommended": 64.0, "avg_sentiment": 0.12},
        ]
    },
    "cluster_complaints": {
        "clusters": [
            {"cluster_id": 1, "label": "server / disconnect / lag", "complaints": 140},
            {"cluster_id": 2, "label": "storage / stash / limit", "complaints": 95},
        ]
    },
    "compare_patches": {
        "metrics": [{"metric": "pct_recommended", "before": 65.0, "after": 56.6}],
        "rising_complaints": [{"label": "pay / subscription / items", "change_pp": 1.7}],
    },
    "generate_report": {"report_id": "demo", "download_url": "/api/reports/demo/download"},
}


def tool_schemas() -> list[dict]:
    out = []
    for spec in TOOLS.values():
        t = convert_to_openai_tool(spec.input_model)
        t["function"]["name"] = spec.name
        t["function"]["description"] = spec.description
        out.append(t)
    return out


def valid_args(name: str, args: dict) -> str | None:
    spec = TOOLS.get(name)
    if spec is None:
        return "unknown tool"
    try:
        spec.input_model.model_validate(args)
    except ValidationError as e:
        return "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())
    return None


async def run_question(llm, question: str) -> dict:
    msgs = [SystemMessage(SYSTEM), HumanMessage(question)]
    calls, steps, tokens_in, tokens_out = [], 0, 0, 0
    t0 = time.perf_counter()
    error = None
    answer = ""
    try:
        for steps in range(1, MAX_STEPS + 1):
            ai = await llm.ainvoke(msgs)
            usage = ai.usage_metadata or {}
            tokens_in += usage.get("input_tokens", 0)
            tokens_out += usage.get("output_tokens", 0)
            msgs.append(ai)
            if not ai.tool_calls:
                answer = ai.content if isinstance(ai.content, str) else str(ai.content)
                break
            for tc in ai.tool_calls:
                problem = valid_args(tc["name"], tc["args"])
                calls.append(
                    {"step": steps, "tool": tc["name"], "args": tc["args"], "arg_error": problem}
                )
                body = DUMMY.get(tc["name"], {"error": "unknown tool"})
                if problem:
                    body = {"error": f"Invalid arguments. {problem}"}
                msgs.append(ToolMessage(json.dumps(body), tool_call_id=tc["id"]))
    except Exception as exc:  # parse failures, timeouts, server errors
        error = f"{exc.__class__.__name__}: {exc}"
    return {
        "calls": calls,
        "steps": steps,
        "answer": answer[:400],
        "latency_s": round(time.perf_counter() - t0, 1),
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "error": error,
    }


def score(expected: set[str], r: dict) -> dict:
    called = [c["tool"] for c in r["calls"]]
    distinct = set(called)
    first_ok = (called[0] in expected) if called else not expected
    return {
        "exact": distinct == expected,
        "covered": expected <= distinct,
        "first": first_ok,
        "args_valid": all(c["arg_error"] is None for c in r["calls"]),
    }


async def main(model: str, reasoning: bool) -> None:
    s = get_settings()
    llm = ChatOllama(
        model=model,
        base_url=s.ollama_base_url,
        num_ctx=s.llm_num_ctx,
        temperature=s.llm_temperature,
        reasoning=reasoning,
        client_kwargs={"timeout": 180},
    ).bind_tools(tool_schemas())

    await llm.ainvoke([HumanMessage("Reply with OK.")])  # load the model before timing

    rows = []
    for i, (q, expected) in enumerate(QUESTIONS, 1):
        r = await run_question(llm, q)
        sc = score(expected, r)
        rows.append({"n": i, "question": q, "expected": sorted(expected), **r, **sc})
        tools = " -> ".join(c["tool"] for c in r["calls"]) or "(no tool)"
        flags = " ".join(k for k in ("exact", "covered", "first", "args_valid") if sc[k])
        print(
            f"{i:2d}. {'PASS' if sc['exact'] else 'FAIL'}  {r['latency_s']:5.1f}s  "
            f"{tools}  [{flags}]{'  ERROR ' + r['error'] if r['error'] else ''}"
        )

    n = len(rows)
    summary = {k: sum(r[k] for r in rows) for k in ("exact", "covered", "first", "args_valid")}
    summary["errors"] = sum(1 for r in rows if r["error"])
    lat = sorted(r["latency_s"] for r in rows)
    summary["latency_median_s"] = (
        lat[n // 2] if n % 2 else round((lat[n // 2 - 1] + lat[n // 2]) / 2, 1)
    )
    summary["latency_max_s"] = lat[-1]
    summary["tokens_in"] = sum(r["tokens_in"] for r in rows)
    summary["tokens_out"] = sum(r["tokens_out"] for r in rows)
    print(
        f"\n{model} reasoning={reasoning}: "
        + ", ".join(
            f"{k} {v}/{n}" if k in ("exact", "covered", "first", "args_valid") else f"{k} {v}"
            for k, v in summary.items()
        )
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    tag = f"{model.replace(':', '-')}_{'think' if reasoning else 'nothink'}"
    path = OUT_DIR / f"probe_tool_selection_{tag}_{stamp}.json"
    path.write_text(
        json.dumps(
            {
                "model": model,
                "reasoning": reasoning,
                "num_ctx": s.llm_num_ctx,
                "temperature": s.llm_temperature,
                "max_steps": MAX_STEPS,
                "run_at": stamp,
                "summary": summary,
                "results": rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"saved {path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=get_settings().llm_model)
    p.add_argument("--reasoning", action="store_true", help="turn qwen3 thinking on")
    a = p.parse_args()
    asyncio.run(main(a.model, a.reasoning))
