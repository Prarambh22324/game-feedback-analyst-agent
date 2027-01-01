"""Ask the agent a question from the terminal and watch the event stream.

uv run python -m scripts.ask "What are the biggest complaints about Fallout 76?"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

from app.agent.loop import Agent  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.db.session import get_engine, get_sessionmaker  # noqa: E402
from app.models.embeddings import Embedder  # noqa: E402
from app.models.providers import make_chat_model  # noqa: E402
from app.tools.base import ToolContext  # noqa: E402


async def main(question: str, source: str) -> None:
    s = get_settings()
    embedder = Embedder(s.embed_model, s.ml_device, s.ml_batch_size)
    await asyncio.to_thread(embedder.embed_query, "warm up")  # load before timing
    ctx = ToolContext(sessionmaker=get_sessionmaker(), settings=s, embedder=embedder)
    agent = Agent(ctx, make_chat_model(s), provider=s.llm_provider, model=s.llm_model)
    async for ev in agent.run(question, source=source):
        t = ev["type"]
        if t == "token":
            print(ev["text"], end="", flush=True)
        elif t == "tool_call_start":
            print(f"\n-> [{ev['step']}] {ev['tool']} {json.dumps(ev['args'])}", flush=True)
        elif t == "tool_call_end":
            ids = (ev["summary"] or {}).get("review_ids", [])
            status = f"ERROR {ev['error']}" if ev["error"] else f"{len(ids)} reviews"
            print(f"<- {ev['tool']} {ev['latency_ms']} ms, {status}", flush=True)
        elif t == "final":
            print("\n\n=== FINAL (citations checked) ===\n" + ev["answer"])
            print("\ncitations:", ev["citations"], "\nusage:", ev["usage"])
        elif t == "error":
            print("\nERROR:", ev["message"])
    await get_engine().dispose()


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("question")
    p.add_argument("--source", default="cli")
    a = p.parse_args()
    asyncio.run(main(a.question, a.source))
