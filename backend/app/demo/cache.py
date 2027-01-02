"""Answer cache for the public demo.

A question is keyed by its normalised text plus the game the user was viewing. The stored value
is the run's event stream (tool calls, verification, final answer), without the token-by-token
events, so a replay shows the same trace and citations as the live run at no model cost.

Preloaded examples never expire (they are rebuilt with scripts/build_demo_cache.py); other
answers expire after ANSWER_CACHE_TTL_HOURS so they do not go stale when new reviews arrive.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

KEEP = {"run_started", "tool_call_start", "tool_call_end", "verify_start", "final"}


def normalise(question: str) -> str:
    q = re.sub(r"\s+", " ", question.strip().lower())
    return q.rstrip(" ?.!")


def question_key(question: str, game: str | None) -> str:
    return hashlib.sha256(f"{normalise(question)}|{game or ''}".encode()).hexdigest()


def load_examples(path: Path) -> list[dict[str, str]]:
    return json.loads(path.read_text("utf-8"))


async def get_cached(session: AsyncSession, key: str, ttl_hours: float) -> dict[str, Any] | None:
    row = (
        await session.execute(
            text("""
              SELECT model, response, created_at FROM answer_cache
              WHERE question_hash = :k ORDER BY created_at DESC LIMIT 1
            """),
            {"k": key},
        )
    ).one_or_none()
    if row is None:
        return None
    resp = row.response
    fresh = datetime.now(UTC) - row.created_at < timedelta(hours=ttl_hours)
    if not resp.get("example") and not fresh:
        return None
    return {**resp, "model": row.model, "created_at": row.created_at.isoformat()}


async def put_cached(
    session: AsyncSession,
    key: str,
    model: str,
    question: str,
    game: str | None,
    events: list[dict[str, Any]],
    example: bool = False,
) -> None:
    kept = [e for e in events if e.get("type") in KEEP]
    await session.execute(
        text("""
          INSERT INTO answer_cache (question_hash, model, response, created_at)
          VALUES (:k, :m, CAST(:r AS jsonb), :t)
          ON CONFLICT (question_hash, model)
          DO UPDATE SET response = EXCLUDED.response, created_at = EXCLUDED.created_at
        """),
        {
            "k": key,
            "m": model,
            "r": json.dumps(
                {"question": question, "game": game, "example": example, "events": kept},
                default=str,
            ),
            "t": datetime.now(UTC),
        },
    )


def replay(cached: dict[str, Any]) -> list[dict[str, Any]]:
    """The stored events, marked as cached, ending with done."""
    out = []
    for e in cached["events"]:
        e = dict(e)
        if e["type"] in ("run_started", "final"):
            e["cached"] = {"model": cached["model"], "created_at": cached["created_at"]}
        out.append(e)
    out.append({"type": "done"})
    return out


def cacheable(events: list[dict[str, Any]]) -> bool:
    """Only complete, error-free answers are cached."""
    return any(e.get("type") == "final" for e in events) and not any(
        e.get("type") == "error" for e in events
    )
