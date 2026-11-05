"""The coach's model requests go one at a time, a gap apart."""

from __future__ import annotations

import asyncio
import time

from coach.pacer import Pacer

#: The event loop may wake a sleeper up to its clock resolution early.
SLACK = 0.005


async def test_turns_never_overlap_and_are_a_gap_apart():
    pacer = Pacer(lambda: 0.05)
    spans: list[tuple[float, float]] = []

    async def request() -> None:
        async with pacer.turn():
            began = time.monotonic()
            await asyncio.sleep(0.01)
            spans.append((began, time.monotonic()))

    await asyncio.gather(*(request() for _ in range(3)))

    spans.sort()
    for (_, ended), (began, _) in zip(spans, spans[1:], strict=False):
        assert began - ended >= 0.05 - SLACK


async def test_the_first_turn_does_not_wait():
    pacer = Pacer(lambda: 10.0)
    began = time.monotonic()
    async with pacer.turn():
        pass
    assert time.monotonic() - began < 1.0


async def test_a_pause_inside_a_turn_is_the_gap():
    pacer = Pacer(lambda: 0.05)
    async with pacer.turn():
        began = time.monotonic()
        await pacer.pause()
        assert time.monotonic() - began >= 0.05 - SLACK


async def test_a_failed_request_still_ends_its_turn():
    pacer = Pacer(lambda: 0.0)
    try:
        async with pacer.turn():
            raise RuntimeError("provider down")
    except RuntimeError:
        pass
    async with asyncio.timeout(1.0):
        async with pacer.turn():
            pass
