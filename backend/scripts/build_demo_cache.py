"""Run the agent on every preloaded demo example and cache its answer.

    uv run python -m scripts.build_demo_cache            # all examples
    uv run python -m scripts.build_demo_cache --only cp-crashes,fo76-latest

Uses the model configured in .env (qwen3:8b locally, or the hosted demo model), the same
question wording and game hint the chat endpoint builds, and the citation verifier if it is on.
Only complete, error-free answers are stored; cached examples never expire. Each answer is a
real run, recorded in agent_runs with source "demo_build".
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time

from app.api.routes.chat import ChatRequest, build_question
from app.config import get_settings
from app.db.session import get_engine, get_sessionmaker
from app.demo.cache import cacheable, load_examples, put_cached, question_key
from app.main import build_services


async def main(only: set[str] | None) -> int:
    s = get_settings()
    examples = load_examples(s.demo_examples_path)
    if only:
        examples = [e for e in examples if e["id"] in only]
    svc = await build_services(s)
    failed = 0
    try:
        for e in examples:
            req = ChatRequest(question=e["question"], game=e["game"])
            t0 = time.perf_counter()
            events = [
                ev
                async for ev in svc.agent.run(build_question(req), source="demo_build")
                if ev.get("type") != "token"
            ]
            secs = time.perf_counter() - t0
            if not cacheable(events):
                failed += 1
                err = next((ev.get("message") for ev in events if ev["type"] == "error"), "?")
                print(f"FAIL {e['id']} ({secs:.1f}s): {err}")
                continue
            final = next(ev for ev in events if ev["type"] == "final")
            async with get_sessionmaker()() as session, session.begin():
                await put_cached(
                    session,
                    question_key(e["question"], e["game"]),
                    svc.agent.model,
                    e["question"],
                    e["game"],
                    events,
                    example=True,
                )
            tools = [ev["tool"] for ev in events if ev["type"] == "tool_call_start"]
            kept = len(final["citations"].get("kept", []))
            print(f"ok   {e['id']} ({secs:.1f}s) tools={tools} citations={kept}")
    finally:
        await get_engine().dispose()
    print(f"{len(examples) - failed}/{len(examples)} cached with model {s.llm_model}")
    return 1 if failed else 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--only", help="comma-separated example ids")
    a = p.parse_args()
    sys.exit(asyncio.run(main(set(a.only.split(",")) if a.only else None)))
