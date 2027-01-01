"""Server-Sent Events framing for the agent's event stream.

The agent runs in its own task and pushes events into a queue. The response reads the queue
and, when nothing arrives for PING_S seconds, sends an SSE comment so proxies and browsers
keep the connection open during slow tool or model calls. If the client disconnects, the
response generator is closed and the agent task is cancelled, which stops generation; the
agent's own finally-block still records the run.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

PING_S = 15.0
_END = object()


def format_event(event: dict[str, Any]) -> str:
    data = json.dumps(event, ensure_ascii=False, default=str)
    return f"event: {event['type']}\ndata: {data}\n\n"


async def sse_stream(
    events: AsyncIterator[dict[str, Any]], ping_s: float = PING_S
) -> AsyncIterator[str]:
    queue: asyncio.Queue = asyncio.Queue()

    async def pump() -> None:
        try:
            async for ev in events:
                await queue.put(ev)
        except Exception as exc:  # the agent already reports its own errors; this is a backstop
            await queue.put(
                {"type": "error", "message": f"stream failed ({exc.__class__.__name__})"}
            )
            await queue.put({"type": "done"})
        finally:
            await queue.put(_END)

    task = asyncio.create_task(pump())
    try:
        while True:
            try:
                ev = await asyncio.wait_for(queue.get(), timeout=ping_s)
            except TimeoutError:
                yield ": ping\n\n"
                continue
            if ev is _END:
                break
            yield format_event(ev)
    finally:
        if not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
