"""The agent loop: a small custom loop on bind_tools instead of a framework executor.

Why custom: the step cap, timeouts, retries, context budget and the SSE event stream all need
direct control, and the whole loop fits on one screen.

Per step:
  1. Compact old tool results if the conversation would overflow the context window.
  2. Call the LLM (streamed; 120 s timeout; transient failures retried with backoff, but only
     before the first token was streamed, so the user never sees text twice).
  3. No tool calls -> that is the answer. Otherwise run each tool through registry.run_tool
     (validation, 60 s timeout, 15-review cap, errors returned to the model as text).
The last step is called without tools and told to answer from what it has, so a run always
ends with an answer within MAX_STEPS LLM calls.

Finally every [#id] citation is checked against the review IDs the tools actually returned,
and the run is written to agent_runs / tool_calls.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import httpx
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from app.agent import figures
from app.agent.citations import check_citations
from app.agent.prompts import build_catalog, system_prompt
from app.agent.verifier import verify
from app.demo.budget import estimate_cost
from app.observability.runlog import RunRecord, ToolCallRecord, save_run
from app.tools.base import ReviewOut, ToolContext
from app.tools.registry import TOOLS, ToolOutcome, run_tool

FORCE_ANSWER = (
    "[system note] The step limit is reached, no more tools can be called. Answer the original "
    "question now using only the tool results above, with [#id] citations, and say clearly "
    "what could not be checked."
)
log = logging.getLogger(__name__)
_background: set[asyncio.Task] = set()  # strong refs so shielded saves are not collected
CHARS_PER_TOKEN = 3.5  # rough, conservative for English; only used for the context budget


@dataclass
class AgentConfig:
    max_steps: int = 6
    llm_timeout_s: float = 120
    llm_attempts: int = 3
    retry_wait: Any = None  # tenacity wait; default exponential backoff with jitter
    num_ctx: int = 16000
    reserve_output_tokens: int = 2000
    verify: bool = False  # citation verifier; the app turns it on from settings
    verify_batch: int = 8
    verify_timeout_s: float = 60


class LLMError(Exception):
    """The model could not be reached or kept failing. Message is safe to show."""


class _AlreadyStreamed(Exception):
    def __init__(self, exc: BaseException):
        super().__init__(str(exc))
        self.exc = exc


def is_transient(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError | ConnectionError | httpx.TransportError):
        return True
    status = getattr(exc, "status_code", None)
    return status in (429, 500, 502, 503, 504)


def tool_schemas() -> list[dict]:
    out = []
    for spec in TOOLS.values():
        t = convert_to_openai_tool(spec.input_model)
        t["function"]["name"] = spec.name
        t["function"]["description"] = spec.description
        out.append(t)
    return out


def _tokens(s: str) -> int:
    return int(len(s) / CHARS_PER_TOKEN) + 4


def _content(m: BaseMessage) -> str:
    return m.content if isinstance(m.content, str) else json.dumps(m.content)


def _compact_text(outcome: ToolOutcome) -> str:
    if outcome.error or outcome.result is None:
        return outcome.to_llm(0)
    data = json.dumps(outcome.result.data(), ensure_ascii=False, separators=(",", ":"))
    return (
        f"{data}\n[Review text omitted to fit the context window. These review IDs were "
        f"returned and may still be cited: {outcome.review_ids}]"
    )


class Agent:
    def __init__(
        self,
        ctx: ToolContext,
        llm: Any,
        *,
        provider: str,
        model: str,
        config: AgentConfig | None = None,
        save: bool = True,
    ) -> None:
        self.ctx = ctx
        self.config = config or AgentConfig(
            num_ctx=ctx.settings.llm_num_ctx, verify=ctx.settings.verify_citations
        )
        self.schemas = tool_schemas()
        self.llm_tools = llm.bind_tools(self.schemas)
        self.llm_plain = llm
        self.provider = provider
        self.model = model
        self.save = save
        self._catalog: str | None = None

    # ------------------------------------------------------------ context budget

    def _budget(self) -> int:
        schema_tokens = _tokens(json.dumps(self.schemas))
        return self.config.num_ctx - self.config.reserve_output_tokens - schema_tokens

    def _compact(self, msgs: list[BaseMessage], outcomes: dict[str, ToolOutcome]) -> int:
        """Shrink the oldest tool results (drop review text, keep data and IDs) until the
        conversation fits. Returns how many messages were compacted."""
        total = sum(_tokens(_content(m)) for m in msgs)
        done = 0
        for i, m in enumerate(msgs):
            if total <= self._budget():
                break
            if isinstance(m, ToolMessage) and m.tool_call_id in outcomes:
                short = _compact_text(outcomes.pop(m.tool_call_id))
                total -= _tokens(_content(m)) - _tokens(short)
                msgs[i] = ToolMessage(short, tool_call_id=m.tool_call_id, name=m.name)
                done += 1
        return done

    # ------------------------------------------------------------ LLM call

    async def _stream_once(self, model: Any, msgs: list[BaseMessage], queue: asyncio.Queue):
        try:
            agg = None
            async for chunk in model.astream(msgs):
                agg = chunk if agg is None else agg + chunk
                text = chunk.content if isinstance(chunk.content, str) else ""
                if text:
                    await queue.put(("token", text))
            await queue.put(("done", agg))
        except Exception as exc:
            await queue.put(("error", exc))

    async def _call_llm(
        self, model: Any, msgs: list[BaseMessage], step: int
    ) -> AsyncIterator[dict | AIMessage]:
        """Yields token events, then the complete AIMessage. The timeout runs in its own task
        so it can never fire inside the consumer (e.g. while the API writes to a socket)."""
        cfg = self.config
        retrying = AsyncRetrying(
            stop=stop_after_attempt(cfg.llm_attempts),
            wait=cfg.retry_wait or wait_exponential_jitter(initial=1, max=8),
            # our own 120 s timeout is not retried: an overloaded local model will not recover
            # in seconds, and 3 attempts would mean a 6-minute wait
            retry=retry_if_exception(lambda e: is_transient(e) and not isinstance(e, TimeoutError)),
            reraise=True,
        )
        try:
            async for attempt in retrying:
                with attempt:
                    queue: asyncio.Queue = asyncio.Queue()
                    task = asyncio.create_task(self._stream_once(model, msgs, queue))
                    deadline = asyncio.get_running_loop().time() + cfg.llm_timeout_s
                    streamed = False
                    try:
                        while True:
                            left = deadline - asyncio.get_running_loop().time()
                            kind, val = await asyncio.wait_for(queue.get(), max(left, 0.001))
                            if kind == "token":
                                streamed = True
                                yield {"type": "token", "step": step, "text": val}
                            elif kind == "error":
                                raise val
                            else:
                                msg = val if val is not None else AIMessage(content="")
                                yield AIMessage(
                                    content=msg.content,
                                    tool_calls=getattr(msg, "tool_calls", []) or [],
                                    usage_metadata=getattr(msg, "usage_metadata", None),
                                )
                                return
                    except (GeneratorExit, asyncio.CancelledError):
                        task.cancel()  # client went away: stop generating, no retry
                        raise
                    except BaseException as exc:
                        task.cancel()
                        if streamed:  # never retry after the user has seen tokens
                            raise _AlreadyStreamed(exc) from exc
                        raise
        except _AlreadyStreamed as exc:
            raise LLMError(f"The model stopped mid-answer ({exc.exc.__class__.__name__}).") from exc
        except TimeoutError as exc:
            raise LLMError(f"The model did not respond within {cfg.llm_timeout_s:.0f}s.") from exc
        except Exception as exc:
            what = "is unreachable" if is_transient(exc) else "call failed"
            raise LLMError(f"The model {what} ({exc.__class__.__name__}).") from exc

    # ------------------------------------------------------------ the run

    def reset_catalog(self) -> None:
        """Rebuild the games/patches list on the next run (a sync may have added a patch)."""
        self._catalog = None

    async def catalog(self) -> str:
        if self._catalog is None:
            async with self.ctx.session() as s:
                self._catalog = await build_catalog(s)
        return self._catalog

    async def run(
        self, question: str, *, source: str = "api", run_id: uuid.UUID | None = None
    ) -> AsyncIterator[dict]:
        cfg = self.config
        cap = self.ctx.settings.max_reviews_per_llm_call
        run = RunRecord(
            id=run_id or uuid.uuid4(),
            question=question,
            source=source,
            provider=self.provider,
            model=self.model,
        )
        t0 = time.perf_counter()
        yield {"type": "run_started", "run_id": str(run.id), "model": self.model}

        allowed: set[int] = set()
        outcomes: dict[str, ToolOutcome] = {}  # uncompacted tool results, by call id
        seen_calls: dict[str, ToolOutcome] = {}  # (tool, args) -> outcome, to stop repeats
        seen_reviews: dict[int, ReviewOut] = {}  # exact text the model saw, for the verifier
        answer = ""
        try:
            msgs: list[BaseMessage] = [
                SystemMessage(system_prompt(await self.catalog())),
                HumanMessage(question),
            ]
            for step in range(1, cfg.max_steps + 1):
                last = step == cfg.max_steps
                if last:
                    msgs.append(HumanMessage(FORCE_ANSWER))
                self._compact(msgs, outcomes)
                ai: AIMessage | None = None
                async for ev in self._call_llm(
                    self.llm_plain if last else self.llm_tools, msgs, step
                ):
                    if isinstance(ev, AIMessage):
                        ai = ev
                    else:
                        yield ev
                run.steps = step
                usage = ai.usage_metadata or {}
                run.prompt_tokens += usage.get("input_tokens", 0)
                run.completion_tokens += usage.get("output_tokens", 0)
                msgs.append(ai)
                if not ai.tool_calls:
                    answer = _content(ai).strip()
                    break

                for tc in ai.tool_calls:
                    call_id = tc.get("id") or f"call_{step}_{uuid.uuid4().hex[:8]}"
                    name, args = tc["name"], tc.get("args") or {}
                    yield {
                        "type": "tool_call_start",
                        "step": step,
                        "call_id": call_id,
                        "tool": name,
                        "args": args,
                    }
                    key = json.dumps([name, args], sort_keys=True, default=str)
                    if key in seen_calls:
                        prev = seen_calls[key]
                        outcome = ToolOutcome(
                            tool=name,
                            args=args,
                            result=prev.result,
                            error=prev.error,
                            review_ids=prev.review_ids,
                        )
                        note = "(Same call as before; reuse the earlier result.)\n"
                    else:
                        outcome = await run_tool(self.ctx, name, args)
                        seen_calls[key] = outcome
                        note = ""
                    allowed.update(outcome.review_ids)
                    if outcome.result is not None:
                        seen_reviews.update({r.review_id: r for r in outcome.result.reviews})
                    outcomes[call_id] = outcome
                    summary = outcome.result.summary() if outcome.result else None
                    run.tool_calls.append(
                        ToolCallRecord(step, name, args, summary, outcome.latency_ms, outcome.error)
                    )
                    yield {
                        "type": "tool_call_end",
                        "step": step,
                        "call_id": call_id,
                        "tool": name,
                        "latency_ms": outcome.latency_ms,
                        "error": outcome.error,
                        "summary": summary,
                    }
                    msgs.append(
                        ToolMessage(note + outcome.to_llm(cap), tool_call_id=call_id, name=name)
                    )

            if not answer:
                answer = "I could not produce an answer from the available data."
            checked = check_citations(answer, allowed)
            answer, citations = checked.answer, checked.to_json()
            if cfg.verify and checked.kept:
                yield {"type": "verify_start", "citations": len(checked.kept)}
                answer, ver = await verify(
                    answer,
                    seen_reviews,
                    self.llm_plain,
                    batch=cfg.verify_batch,
                    timeout_s=cfg.verify_timeout_s,
                    question=question,
                )
                run.prompt_tokens += ver.prompt_tokens
                run.completion_tokens += ver.completion_tokens
                citations["kept"] = [i for i in checked.kept if f"[#{i}]" in answer]
                citations["verification"] = ver.to_json()
            # Deterministic: does the answer repeat the tools' rankings and numbers? Reports
            # mismatches; never edits the answer, and never fails the run.
            try:
                fig = figures.check(
                    answer,
                    [
                        figures.Call(o.tool, o.args, o.result.data())
                        for o in outcomes.values()
                        if o.result is not None and not o.error
                    ],
                    question=question,
                    review_texts=[r.text for r in seen_reviews.values()],
                    known_patches=figures.patches_from_catalog(await self.catalog()),
                )
                citations["figures"] = fig.to_json()
            except Exception:
                log.exception("figures check failed for run %s", run.id)
            run.answer = answer
            run.citations = citations
            run.latency_ms = round((time.perf_counter() - t0) * 1000)
            yield {
                "type": "final",
                "run_id": str(run.id),
                "answer": answer,
                "citations": citations,
                "usage": {
                    "steps": run.steps,
                    "prompt_tokens": run.prompt_tokens,
                    "completion_tokens": run.completion_tokens,
                    "latency_ms": run.latency_ms,
                },
            }
        except LLMError as exc:
            run.error = str(exc)
            yield {"type": "error", "message": str(exc)}
        except Exception as exc:  # unexpected: log it, show a safe message
            log.exception("agent run %s failed", run.id)
            run.error = f"internal error: {exc.__class__.__name__}"
            yield {"type": "error", "message": "Internal error while answering."}
        except (asyncio.CancelledError, GeneratorExit):
            run.error = "cancelled (client disconnected)"
            raise
        finally:
            run.latency_ms = run.latency_ms or round((time.perf_counter() - t0) * 1000)
            if self.save:
                # Own task + shield: when the client disconnects, cleanup can deliver a second
                # cancellation; without the shield it interrupted this write (found in a live
                # disconnect test) and the run was never recorded.
                cost = estimate_cost(self.ctx.settings, run.prompt_tokens, run.completion_tokens)
                save = asyncio.ensure_future(save_run(self.ctx.sessionmaker, run, cost))
                _background.add(save)
                save.add_done_callback(_background.discard)
                await asyncio.shield(save)
        yield {"type": "done", "run_id": str(run.id)}
