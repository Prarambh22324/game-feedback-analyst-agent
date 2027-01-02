"""Every agent run is recorded: model, latency, tokens, steps, tool calls, citations, errors.

The evaluation reads these rows, and GET /api/runs/{id} serves them for the trace view.
Logging must never break an answer, so write failures are logged and swallowed.
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

log = logging.getLogger(__name__)


@dataclass
class ToolCallRecord:
    step: int
    tool: str
    args: dict[str, Any]
    result_summary: dict[str, Any] | None
    latency_ms: int
    error: str | None


@dataclass
class RunRecord:
    id: uuid.UUID
    question: str
    source: str
    provider: str
    model: str
    verifier_on: bool = False
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    steps: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: int = 0
    answer: str | None = None
    citations: dict[str, Any] | None = None
    error: str | None = None
    tool_calls: list[ToolCallRecord] = field(default_factory=list)


async def save_run(
    maker: async_sessionmaker[AsyncSession], run: RunRecord, cost_usd: float = 0.0
) -> bool:
    """Record the run, its tool calls and its spend in one transaction. The spend ledger
    (llm_spend, per UTC day and provider) is what the demo's daily cap reads, so every run
    counts, including errored and cancelled ones."""
    try:
        async with maker() as s, s.begin():
            await s.execute(
                text("""
                  INSERT INTO agent_runs (id, created_at, source, question, provider, model,
                    verifier_on, steps, prompt_tokens, completion_tokens, latency_ms, answer,
                    citations, error)
                  VALUES (:id, :created_at, :source, :question, :provider, :model, :verifier_on,
                    :steps, :pt, :ct, :latency_ms, :answer, CAST(:citations AS jsonb), :error)
                """),
                {
                    "id": run.id,
                    "created_at": run.created_at,
                    "source": run.source,
                    "question": run.question,
                    "provider": run.provider,
                    "model": run.model,
                    "verifier_on": run.verifier_on,
                    "steps": run.steps,
                    "pt": run.prompt_tokens,
                    "ct": run.completion_tokens,
                    "latency_ms": run.latency_ms,
                    "answer": run.answer,
                    "error": run.error,
                    "citations": json.dumps(run.citations) if run.citations is not None else None,
                },
            )
            if run.tool_calls:
                await s.execute(
                    text("""
                      INSERT INTO tool_calls (run_id, step, tool, args, result_summary,
                        latency_ms, error)
                      VALUES (:run_id, :step, :tool, CAST(:args AS jsonb), CAST(:rs AS jsonb),
                        :latency_ms, :error)
                    """),
                    [
                        {
                            "run_id": run.id,
                            "step": c.step,
                            "tool": c.tool,
                            "args": json.dumps(c.args, default=str),
                            "rs": json.dumps(c.result_summary, default=str)
                            if c.result_summary is not None
                            else None,
                            "latency_ms": c.latency_ms,
                            "error": c.error,
                        }
                        for c in run.tool_calls
                    ],
                )
            await s.execute(
                text("""
                  INSERT INTO llm_spend (day, provider, tokens_in, tokens_out, est_cost_usd)
                  VALUES (:day, :provider, :ti, :to, :usd)
                  ON CONFLICT (day, provider) DO UPDATE SET
                    tokens_in = llm_spend.tokens_in + EXCLUDED.tokens_in,
                    tokens_out = llm_spend.tokens_out + EXCLUDED.tokens_out,
                    est_cost_usd = llm_spend.est_cost_usd + EXCLUDED.est_cost_usd
                """),
                {
                    "day": run.created_at.astimezone(UTC).date(),
                    "provider": run.provider,
                    "ti": run.prompt_tokens,
                    "to": run.completion_tokens,
                    "usd": round(cost_usd, 6),
                },
            )
        return True
    except Exception:
        log.exception("could not save agent run %s", run.id)
        return False
