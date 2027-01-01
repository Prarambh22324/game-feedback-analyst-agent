"""The five agent tools: name, description (what the model reads), input schema, function.

`run_tool` is the single entry point the agent loop and the API use. It validates arguments
with the Pydantic schema, runs the tool under a timeout, and turns every failure into a
ToolOutcome with an error message the model can act on, so one bad call never ends a run.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ValidationError

from app.tools.base import ToolContext, ToolError, ToolResult, cap_reviews
from app.tools.clustering import ClusterInput, cluster_complaints
from app.tools.patch_compare import CompareInput, compare_patches
from app.tools.report import ReportInput, generate_report
from app.tools.search import SearchInput, search_reviews
from app.tools.sentiment import SentimentInput, analyze_sentiment

TOOL_TIMEOUT_S = 60
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_model: type[BaseModel]
    fn: Callable[[ToolContext, Any], Awaitable[ToolResult]]


TOOLS: dict[str, ToolSpec] = {
    t.name: t
    for t in [
        ToolSpec(
            "search_reviews",
            "Find individual player reviews about a topic (semantic + keyword search). Use it "
            "to see what players actually say, find quotes or evidence, or check whether an "
            "issue is mentioned. Filters: game, patch, date range, sentiment, recommended. "
            "Returns up to 15 reviews with IDs to cite.",
            SearchInput,
            search_reviews,
        ),
        ToolSpec(
            "analyze_sentiment",
            "Sentiment and recommendation statistics computed in the database: review count, "
            "% recommended, average sentiment and negative/neutral/positive shares. Use it for "
            "'how do players feel', for trends across ALL patches or months (group_by=patch or "
            "month), and to compare games (omit game, group_by=game: one call covers all "
            "games). Includes a few example reviews.",
            SentimentInput,
            analyze_sentiment,
        ),
        ToolSpec(
            "cluster_complaints",
            "The main complaint topics for one game, optionally within a patch or date range, "
            "ranked by how many reviews fall in each, with share of complaints, % recommended "
            "and example reviews. Use it for 'what are players complaining about', top issues "
            "or what to fix.",
            ClusterInput,
            cluster_complaints,
        ),
        ToolSpec(
            "compare_patches",
            "Compares exactly TWO patches of one game, before vs after: change in % "
            "recommended, sentiment and % negative with significance tests, and which complaint "
            "topics grew or shrank. Defaults to the latest patch vs the one before it. Use it "
            "for 'did patch X help or hurt' or 'what changed after the update'. For a trend "
            "across many patches use analyze_sentiment instead.",
            CompareInput,
            compare_patches,
        ),
        ToolSpec(
            "generate_report",
            "Create a downloadable PDF patch-impact report for one game (metrics, sentiment by "
            "patch, complaint topics that grew or shrank, quoted evidence). Use only when the "
            "user asks for a report, PDF or document. The report gathers its own data. Pass "
            "summary only if you already have tool results in this conversation to base it "
            "on; otherwise leave it out.",
            ReportInput,
            generate_report,
        ),
    ]
}


@dataclass
class ToolOutcome:
    tool: str
    args: dict[str, Any]
    result: ToolResult | None = None
    error: str | None = None
    latency_ms: int = 0
    review_ids: list[int] = field(default_factory=list)

    def to_llm(self, cap: int) -> str:
        if self.error:
            return f"ERROR from {self.tool}: {self.error}"
        return self.result.to_llm(cap)


def _validation_message(exc: ValidationError) -> str:
    parts = []
    for e in exc.errors():
        loc = ".".join(str(x) for x in e["loc"]) or "arguments"
        parts.append(f"{loc}: {e['msg']}")
    return "Invalid arguments. " + "; ".join(parts)


async def run_tool(
    ctx: ToolContext, name: str, args: dict[str, Any] | None, timeout_s: float = TOOL_TIMEOUT_S
) -> ToolOutcome:
    args = args or {}
    out = ToolOutcome(tool=name, args=args)
    t0 = time.perf_counter()
    try:
        spec = TOOLS.get(name)
        if spec is None:
            raise ToolError(f"Unknown tool {name!r}. Available: {', '.join(TOOLS)}.")
        parsed = spec.input_model.model_validate(args)
        result = await asyncio.wait_for(spec.fn(ctx, parsed), timeout=timeout_s)
        out.result = cap_reviews(result, ctx.settings.max_reviews_per_llm_call)
        out.review_ids = out.result.review_ids()
    except ValidationError as exc:
        out.error = _validation_message(exc)
    except ToolError as exc:
        out.error = str(exc)
    except TimeoutError:
        out.error = f"Timed out after {timeout_s:.0f}s. Try a narrower request."
    except Exception as exc:  # never leak internals (SQL, paths) to the model
        log.exception("tool %s failed", name)
        out.error = f"Internal error ({exc.__class__.__name__}). Try different arguments."
    out.latency_ms = round((time.perf_counter() - t0) * 1000)
    return out
