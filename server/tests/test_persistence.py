"""The write queue's policy, and the null backend's promises.

No store anywhere in this file. What is being tested is the policy that makes persistence safe
to put next to a real-time audio path: it drops rather than blocks, it survives its own
failures, and when it is turned off it is inert.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime

from store.persistence import (
    NULL_RECORDER,
    NullPersistence,
    NullRecorder,
    WriteQueue,
)
from store.records import AskRecord, DiscardRecord, ResolvedTranscript


def _now() -> datetime:
    return datetime.now(UTC)


# ------------------------------------------------------------------ the write queue


async def test_submitted_writes_are_handled_in_order():
    seen: list[int] = []

    async def handler(item: int) -> None:
        seen.append(item)

    queue = WriteQueue(handler, maxsize=10)
    queue.start()
    for i in range(5):
        assert queue.submit(i) is True
    await queue.drain(timeout=1.0)

    # Order matters: one writer task rather than a task per write, so a slow database cannot
    # reorder the record of a conversation.
    assert seen == [0, 1, 2, 3, 4]
    await queue.stop()


async def test_submit_is_synchronous_and_never_waits():
    """The callers that need this cannot await: the receive loop, the caption feed, and
    `_run_ask`'s CancelledError handler."""

    async def handler(item: object) -> None:
        return None

    queue = WriteQueue(handler, maxsize=1)
    queue.start()
    # No `await` on this line, and it must not raise even though nothing has drained yet.
    assert queue.submit("x") is True
    await queue.stop()


async def test_a_full_queue_drops_rather_than_blocking(caplog):
    """Dropping a durability record beats stalling the receive loop. Same policy as
    `Session._send`, and the gap is logged rather than silent."""
    started = asyncio.Event()
    release = asyncio.Event()

    async def handler(item: object) -> None:
        started.set()
        await release.wait()

    queue = WriteQueue(handler, maxsize=2)
    queue.start()
    queue.submit("in-flight")
    await started.wait()  # the writer is now parked inside the handler

    assert queue.submit("a") is True
    assert queue.submit("b") is True
    with caplog.at_level(logging.WARNING):
        assert queue.submit("c") is False
        assert queue.submit("d") is False

    assert queue.dropped == 2
    assert "queue full" in caplog.text
    # Rate-limited: two drops in the same window, one warning.
    assert caplog.text.count("queue full") == 1

    release.set()
    await queue.stop(drain_timeout=1.0)


async def test_one_failing_write_does_not_stop_the_writer():
    """A dead writer would silently stop recording for the rest of the process."""
    seen: list[str] = []

    async def handler(item: str) -> None:
        if item == "boom":
            raise RuntimeError("no")
        seen.append(item)

    queue = WriteQueue(handler, maxsize=10)
    queue.start()
    queue.submit("before")
    queue.submit("boom")
    queue.submit("after")
    await queue.drain(timeout=1.0)

    assert seen == ["before", "after"]
    await queue.stop()


async def test_drain_gives_up_rather_than_hanging(caplog):
    """It runs inside connection teardown, which is itself bounded by uvicorn's graceful
    shutdown. Losing the tail beats holding the socket open past it."""

    async def handler(item: object) -> None:
        await asyncio.sleep(3600)

    queue = WriteQueue(handler, maxsize=10)
    queue.start()
    queue.submit("stuck")
    with caplog.at_level(logging.WARNING):
        await queue.drain(timeout=0.05)
    assert "did not drain" in caplog.text
    await queue.stop()


async def test_stop_is_safe_before_start_and_twice():
    async def handler(item: object) -> None:
        return None

    queue = WriteQueue(handler, maxsize=4)
    await queue.stop()
    queue.start()
    await queue.stop()
    await queue.stop()


async def test_a_cancelled_write_still_releases_the_queue():
    """`drain` waits on `queue.join()`, which hangs forever on an item that was abandoned
    without `task_done`."""
    started = asyncio.Event()

    async def handler(item: object) -> None:
        started.set()
        await asyncio.sleep(3600)

    queue = WriteQueue(handler, maxsize=4)
    queue.start()
    queue.submit("x")
    await started.wait()
    await queue.stop()

    # A fresh writer over the same queue object drains cleanly, which it could not do if the
    # cancelled item were still outstanding.
    queue.start()
    await queue.drain(timeout=0.5)
    await queue.stop()


# ------------------------------------------------------------------ the null backend


async def test_the_null_recorder_reports_that_it_records_nothing():
    assert NULL_RECORDER.enabled is False
    assert NULL_RECORDER.owns_transcript is False


async def test_the_null_recorder_falls_back_to_the_clients_transcript():
    """With no store, the client's transcript is the only transcript -- which is exactly how
    the server behaved before any of this existed."""
    resolved = await NULL_RECORDER.resolve_transcript("They: hello")
    assert resolved.text == "They: hello"
    assert resolved.source == "client"
    assert resolved.usable is True


async def test_the_null_recorder_reports_empty_rather_than_client_when_there_is_nothing():
    """A rejected ask should be visibly a rejected ask, not an empty client transcript."""
    for nothing in (None, "", "   "):
        resolved = await NULL_RECORDER.resolve_transcript(nothing)
        assert resolved.source == "empty"
        assert resolved.usable is False


async def test_every_null_recorder_method_is_a_no_op():
    """The whole existing test suite runs through this path, so it must accept everything the
    session hands it without complaint."""
    rec = NullRecorder()
    await rec.prime()
    await rec.append_final(source=0, text="x", start=0.0, end=1.0, seq=0, reason="silence")
    rec.note_partial(0, "half a sentence")
    rec.discard(DiscardRecord(kind="echo", source=0, at=_now()))
    rec.record_ask(
        AskRecord(
            ask_id="a",
            role_prompt="p",
            started_at=_now(),
            end_reason="stop",
            transcript=ResolvedTranscript(text="t", source="client"),
        )
    )
    await rec.close("bye")


async def test_null_persistence_hands_out_a_null_recorder():
    p = NullPersistence()
    await p.start()
    recorder = await p.open_session(session_id="s", sources=[0, 1])
    assert recorder.owns_transcript is False
    assert recorder.enabled is False
    await p.shutdown()


async def test_null_persistence_reports_null_to_healthz():
    """`null` rather than "off": the same convention as `captions` and `answers`, where null
    means "not available on this server" rather than "available and unwell"."""
    assert NullPersistence().status() == {
        "database": None,
        "transcript_store": None,
        "recording": None,
    }


# ------------------------------------------------------------------ live captions at ask time


class _QuietPersistence:
    def note_failure(self, kind, exc) -> None: ...

    def note_success(self, kind) -> None: ...

    def submit(self, item) -> None: ...


def _caption_recorder():
    import uuid

    from config import Settings
    from store.backend import StoreRecorder

    recorder = StoreRecorder(
        persistence=_QuietPersistence(),
        settings=Settings(_env_file=None),
        store=None,
        meeting_id=uuid.uuid4(),
        connection_id=None,
        turn_count=0,
    )
    recorder._primed.set()
    return recorder


async def test_a_finished_sentence_stays_in_the_ask_until_its_final_arrives():
    """The interviewer pauses mid-question: that segment is cut and goes to whisper, and the
    next one begins. The cut sentence must not vanish from an ask made in between -- that is
    when the key is pressed, and it is usually the question."""
    rec = _caption_recorder()
    rec.note_partial(1, "Do you have any", 10.0)
    rec.note_partial(1, "workings and dealings", 12.0)
    resolved = await rec.resolve_transcript(None)
    assert resolved.text == "They (still speaking): Do you have any workings and dealings"

    # The first segment's final lands (it ended at 11.4, before the next segment began).
    await rec.append_final(
        source=1, text="Do you have any?", start=10.0, end=11.4, seq=0, reason="silence"
    )
    resolved = await rec.resolve_transcript(None)
    assert resolved.text == "They (still speaking): workings and dealings"


async def test_captions_whose_final_never_comes_are_settled():
    rec = _caption_recorder()
    rec.note_partial(0, "um", 3.0)
    rec.note_partial(1, "a question", 4.0)
    rec.settle_partials(0, 3.8)  # filtered out as a hallucination
    resolved = await rec.resolve_transcript(None)
    assert resolved.text == "They (still speaking): a question"
    rec.note_partial(1, "", 4.0)  # cleared off the screen
    assert (await rec.resolve_transcript("They: fallback")).source == "client"


# ---------------------------------------------------------------- screen readings


class _ListStore:
    """Just enough of `TranscriptStore` to hand out turn numbers."""

    def __init__(self) -> None:
        self.rows: list = []

    async def append(
        self, meeting_id, *, connection_id, source, text, start, end, seq, reason, at=None
    ):
        from store.records import TurnRecord

        record = TurnRecord(
            turn_no=len(self.rows) + 1,
            source=source,
            text=text,
            start=start,
            end=end,
            seq=seq,
            reason=reason,
            at=at or datetime.now(UTC),
        )
        self.rows.append(record)
        return record


def _screen_recorder():
    rec = _caption_recorder()
    rec._store = _ListStore()
    return rec


async def test_a_screen_reading_lands_in_the_transcript_where_it_was_taken():
    from transcript import SCREEN_TURN_END, SCREEN_TURN_START, SOURCE_SCREEN

    rec = _screen_recorder()
    await rec.append_final(
        source=1, text="Have a look.", start=0.0, end=1.0, seq=0, reason="silence"
    )
    taken = datetime(2026, 10, 20, 9, 0, tzinfo=UTC)
    assert await rec.append_screen("def bfs(graph):\n    pass", at=taken)
    await rec.append_final(source=0, text="Sure.", start=0.0, end=1.0, seq=0, reason="silence")

    row = rec._store.rows[1]
    assert (row.source, row.reason, row.at, row.turn_no) == (SOURCE_SCREEN, "screen", taken, 2)
    resolved = await rec.resolve_transcript(None)
    assert resolved.text.split("\n") == [
        "They: Have a look.",
        SCREEN_TURN_START,
        "def bfs(graph):",
        "    pass",
        SCREEN_TURN_END,
        "You: Sure.",
    ]


async def test_the_same_screen_read_again_is_kept_once():
    rec = _screen_recorder()
    now = datetime.now(UTC)
    problem = "Two sum. Given nums and target, return the indices of the two numbers. " * 3
    assert await rec.append_screen(problem, at=now)
    # A vision model reads one screen slightly differently each time.
    assert not await rec.append_screen(problem.replace("indices", "indexes", 1), at=now)
    assert await rec.append_screen("def two_sum(nums, target):\n    seen = {}", at=now)
    assert len(rec._store.rows) == 2


async def test_a_screen_reading_needs_a_live_transcript_store():
    rec = _caption_recorder()  # Postgres alone: the client owns the transcript
    assert not await rec.append_screen("code", at=datetime.now(UTC))
    assert not await NULL_RECORDER.append_screen("code", at=datetime.now(UTC))
