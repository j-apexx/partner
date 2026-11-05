"""The Interview Coach's model requests, one at a time and a few seconds apart.

Every request a coach run sends -- the coach's own model (grading, rewriting, judging) and both
stages of a replay -- takes a turn here, server-wide, across every run. A turn starts once the
one before it has ended and `coach_call_gap_s` has passed since. The providers' free tiers
limit requests per minute, and the coach shares its keys with live interviews.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncIterator, Callable


class Pacer:
    def __init__(self, gap_s: Callable[[], float]) -> None:
        #: Read at each turn, so a changed setting applies from the next request.
        self._gap_s = gap_s
        self._lock = asyncio.Lock()
        self._ended: float | None = None

    @contextlib.asynccontextmanager
    async def turn(self) -> AsyncIterator[None]:
        """Hold the only turn for one request (or one replay, whose two stages call `pause`
        between them)."""
        async with self._lock:
            await self._wait()
            try:
                yield
            finally:
                self._ended = time.monotonic()

    async def pause(self) -> None:
        """The gap between two requests inside one turn: a request just ended."""
        self._ended = time.monotonic()
        await self._wait()

    async def _wait(self) -> None:
        if self._ended is None:
            return
        wait = self._ended + self._gap_s() - time.monotonic()
        if wait > 0:
            await asyncio.sleep(wait)
