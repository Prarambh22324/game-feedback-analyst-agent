"""Run one agent tool by hand and print what the model would see.

uv run python -m scripts.tool search_reviews '{"query": "servers disconnect", "game": "fallout76"}'
uv run python -m scripts.tool compare_patches '{"game": "fallout76"}' --json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

from app.config import get_settings  # noqa: E402
from app.db.session import get_engine, get_sessionmaker  # noqa: E402
from app.models.embeddings import Embedder  # noqa: E402
from app.tools.base import ToolContext  # noqa: E402
from app.tools.registry import TOOLS, run_tool  # noqa: E402


async def main(name: str, args: dict, as_json: bool) -> int:
    s = get_settings()
    ctx = ToolContext(
        sessionmaker=get_sessionmaker(),
        settings=s,
        embedder=Embedder(s.embed_model, s.ml_device, s.ml_batch_size),
    )
    out = await run_tool(ctx, name, args)
    await get_engine().dispose()
    print(f"[{out.tool}] {out.latency_ms} ms, reviews: {out.review_ids}", file=sys.stderr)
    if out.error:
        print("ERROR:", out.error)
        return 1
    if as_json:
        print(json.dumps(out.result.summary(), indent=2, ensure_ascii=False))
    else:
        print(out.to_llm(s.max_reviews_per_llm_call))
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("tool", choices=list(TOOLS))
    p.add_argument("args", nargs="?", default="{}")
    p.add_argument("--json", action="store_true", help="structured data instead of LLM text")
    a = p.parse_args()
    sys.exit(asyncio.run(main(a.tool, json.loads(a.args), a.json)))
