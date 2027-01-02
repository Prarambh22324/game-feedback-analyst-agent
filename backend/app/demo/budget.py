"""Daily spending cap for hosted models.

Every agent run adds its tokens and estimated cost to llm_spend (per UTC day and provider) in
the same transaction that records the run, so errored and cancelled runs count too. Prices come
from .env (LLM_PRICE_IN_PER_MTOK / LLM_PRICE_OUT_PER_MTOK, USD per million tokens): they change
and differ by model, so none are hard-coded. A token cap backs up the dollar cap in case the
prices are left at 0.

The check runs before a live question starts. With MAX_CONCURRENT_CHATS runs in flight, the
cap can be overshot by at most that many runs (each is bounded by the step cap and context).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings


def estimate_cost(settings: Settings, tokens_in: int, tokens_out: int) -> float:
    return (
        tokens_in * settings.llm_price_in_per_mtok + tokens_out * settings.llm_price_out_per_mtok
    ) / 1_000_000


@dataclass
class BudgetState:
    spent_usd: float
    tokens: int
    cap_usd: float
    cap_tokens: int

    @property
    def ok(self) -> bool:
        return self.spent_usd < self.cap_usd and self.tokens < self.cap_tokens


async def today(session: AsyncSession, settings: Settings) -> BudgetState:
    row = (
        await session.execute(
            text("""
              SELECT coalesce(sum(est_cost_usd), 0) AS usd,
                     coalesce(sum(tokens_in + tokens_out), 0) AS tok
              FROM llm_spend WHERE day = :d AND provider = :p
            """),
            {"d": datetime.now(UTC).date(), "p": settings.llm_provider},
        )
    ).one()
    return BudgetState(
        float(row.usd), int(row.tok), settings.demo_daily_budget_usd, settings.demo_daily_token_cap
    )
