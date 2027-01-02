"""In-memory sliding-window rate limits for the public demo (one backend process).

Clients are identified by a salted hash of their IP, kept only in memory. The X-Forwarded-For
header is trusted only when TRUSTED_PROXY_HOPS says a proxy in front of us adds it; otherwise
anyone could send a fake header and get a fresh quota on every request.
"""

from __future__ import annotations

import hashlib
import os
import time
from collections import defaultdict, deque
from collections.abc import Callable

from fastapi import Request

_SALT = os.urandom(16)


def client_id(request: Request, trusted_hops: int) -> str:
    ip = request.client.host if request.client else "unknown"
    if trusted_hops > 0:
        hops = [h.strip() for h in request.headers.get("x-forwarded-for", "").split(",")]
        hops = [h for h in hops if h]
        # Each trusted proxy appends the address it saw; the client is trusted_hops from the end.
        if len(hops) >= trusted_hops:
            ip = hops[-trusted_hops]
    return hashlib.sha256(_SALT + ip.encode()).hexdigest()[:16]


class SlidingWindow:
    def __init__(self, limit: int, window_s: float, clock: Callable[[], float] = time.monotonic):
        self.limit, self.window_s, self.clock = limit, window_s, clock
        self.hits: dict[str, deque[float]] = defaultdict(deque)

    def _trim(self, key: str) -> deque[float]:
        q = self.hits[key]
        cutoff = self.clock() - self.window_s
        while q and q[0] <= cutoff:
            q.popleft()
        return q

    def remaining(self, key: str) -> int:
        return max(0, self.limit - len(self._trim(key)))

    def retry_after(self, key: str) -> int:
        q = self._trim(key)
        if len(q) < self.limit:
            return 0
        if not q:  # a limit of 0: closed for the whole window
            return int(self.window_s)
        return max(1, int(q[0] + self.window_s - self.clock()) + 1)

    def hit(self, key: str) -> bool:
        """Record a request if allowed; False (and nothing recorded) if over the limit."""
        q = self._trim(key)
        if len(q) >= self.limit:
            return False
        q.append(self.clock())
        return True

    def undo(self, key: str) -> None:
        """Give a slot back (the request was refused later, e.g. by the budget)."""
        if self.hits[key]:
            self.hits[key].pop()


class DemoLimits:
    """Per-client live questions, a global cap on live questions, and a looser limit on cached
    replays and report builds, which cost no model tokens."""

    def __init__(self, per_client: int, global_live: int, cheap: int, clock=time.monotonic):
        self.live = SlidingWindow(per_client, 3600, clock)
        self.global_live = SlidingWindow(global_live, 3600, clock)
        self.cheap = SlidingWindow(cheap, 3600, clock)
