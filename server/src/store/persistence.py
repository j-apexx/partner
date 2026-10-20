"""The persistence boundary: what the session talks to, and the policy behind it.

Two protocols and their no-op implementations. :class:`Persistence` is app-scoped, built once
in ``create_app`` and torn down in the lifespan; :class:`SessionRecorder` is per-meeting, handed
out by ``open_session`` and closed by the route that opened it.

Three rules shape every signature in here, and all three come from the fact that this sits
beside a real-time audio path on a single event loop.

**Nothing may raise.** A store is an enhancement, exactly like captions and answers. Every
method swallows and logs its own failures, because the alternative is a transcription that dies
because Redis did. In particular ``resolve_transcript`` cannot raise: it is called from
``_run_ask``, which owns the exactly-one-``answer_end`` invariant, and an exception escaping it
would leave a client's "thinking" indicator spinning forever.

**Nothing may block.** ``note_partial``, ``discard`` and ``record_ask`` are **synchronous** and
enqueue without waiting. That is forced by their call sites rather than chosen for convenience:
``_enqueue`` runs on the WebSocket receive loop, the caption feed must be drained promptly, and
``_run_ask``'s ``except CancelledError`` handler cannot ``await`` anything at all. A full queue
drops the write with a rate-limited log -- the same policy as ``Session._send`` and the caption
frame queue, for the same reason.

**``append_final`` is the exception, and the only one.** It has to allocate the meeting-wide
``turn_no`` and preserve order, so it awaits. It is called from a per-source worker task that
has just spent seconds inside whisper, never from the receive loop, and it is called *after*
the final has already been handed to the outbound queue -- so a slow store delays the record,
never the line reaching the candidate's screen.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from datetime import datetime
from typing import Protocol

from store.control import NULL_CONTROL, ControlStore, ProfileSnapshot
from store.records import AskRecord, DiscardRecord, ResolvedTranscript

logger = logging.getLogger(__name__)

#: Seconds between "the write queue is full" warnings. One per dropped write would itself
#: become the load, and the interesting fact is that it is happening, not how often.
_DROP_LOG_INTERVAL_S = 10.0


class SessionRecorder(Protocol):
    """Per-meeting persistence, as the session sees it."""

    #: Whether anything is recorded at all. Call sites use it to skip building records that
    #: would be thrown away -- accumulating an answer's text, for instance.
    enabled: bool
    #: Whether the *server* is the authority on the transcript for this meeting, which is to
    #: say whether a live store is configured and reachable. Reported to the client in `ready`
    #: as `transcript_owner`, because it cannot be inferred from the outside.
    owns_transcript: bool

    async def prime(self) -> None:
        """Load any existing turns for this meeting, off the critical path."""

    async def resolve_transcript(self, fallback: str | None) -> ResolvedTranscript:
        """The transcript to answer from. Never raises, never blocks for long."""

    async def append_final(
        self, *, source: int, text: str, start: float, end: float, seq: int, reason: str
    ) -> None:
        """Record one final utterance and give it its ``turn_no``."""

    async def append_screen(self, text: str, *, at: datetime) -> bool:
        """Record what was read off the screen as a transcript turn, taken at ``at``.

        Returns whether it was stored: not when there is no live transcript store, and not
        when it says nearly the same as the last screen turn."""

    def note_partial(self, source: int, text: str, start: float | None = None) -> None:
        """Remember the in-flight caption for one segment of a source. Synchronous.

        ``start`` is the segment's start on the source's timeline; an empty ``text`` forgets
        that segment. Kept until a final covers it (see ``settle_partials``).
        """

    def settle_partials(self, source: int, end: float) -> None:
        """Forget this source's captions that began before ``end``: the utterance they were
        transcribed from is done, whether or not it produced a final. Synchronous."""

    def discard(self, record: DiscardRecord) -> None:
        """Record something the pipeline deleted on purpose. Synchronous."""

    def record_ask(self, record: AskRecord) -> None:
        """Record a finished ask and its stages. Synchronous."""

    async def close(self, reason: str, *, audio: dict | None = None) -> None:
        """Final snapshot and end-of-connection bookkeeping. ``audio`` is
        ``Session.audio_summary()``, kept on the connection."""


class Persistence(Protocol):
    """App-scoped persistence: connection pools, background tasks, health."""

    #: The control plane -- accounts, tokens, the stored answer configuration. It lives here
    #: only because it shares this object's connection pool and its revision check; nothing
    #: about it is to do with meetings, and it is the one thing in this file whose methods may
    #: raise. See ``store/control.py``.
    control: ControlStore

    async def start(self) -> None:
        """Open pools and probe. Degrades rather than failing; never raises."""

    async def shutdown(self) -> None: ...

    async def open_session(
        self,
        *,
        session_id: str,
        sources: list[int],
        client: str | None = None,
        language: str | None = None,
        t0_epoch_ms: int | None = None,
        user_id: uuid.UUID | None = None,
        profile: ProfileSnapshot | None = None,
        whisper_model: str | None = None,
        whisper_device: str | None = None,
        whisper_compute_type: str | None = None,
    ) -> SessionRecorder:
        """A recorder for one connection of one meeting. Never raises.

        ``user_id`` is whose meeting this is, from the hello's optional token, and ``None`` for
        an unauthenticated stream. It is recorded on the meeting rather than the connection:
        a reconnect is the same meeting and cannot change hands.

        ``profile`` is the profile the session was started with, already checked to belong to
        ``user_id``. The meeting keeps a copy of it, set when the meeting is first opened.

        ``whisper_*`` is the model transcribing this connection, recorded on its row. The caller
        passes the running one: the dashboard can change it, so the environment's
        ``MS_WHISPER_*`` may be stale. Left out, the environment's values are recorded.
        """

    async def purge_meeting(self, meeting_id) -> None:
        """Drop the live (Redis) copy of a meeting the admin API has just deleted.

        Best effort, and never raises: the durable record is already gone by the time this is
        called, so a dead Redis must not turn a completed delete into a 500. What is left behind
        if it fails is a stream that expires on its own TTL.
        """

    def status(self) -> dict[str, str | None]:
        """What ``/healthz`` reports. Cached: never does I/O.

        ``/healthz`` is polled, and a blackholed Redis must not hang it -- so the values here
        are refreshed by a background probe rather than measured on request.

        ``recording`` is whether writes are landing: "ok", or "failing: ..." naming each kind
        of write whose last attempt failed. A store can be reachable and still refuse every
        write, which ``database`` and ``transcript_store`` alone would report as "ok".
        """


class NullRecorder:
    """Records nothing, and says so.

    Every method is a no-op rather than guarded by an ``if`` at each of the six call sites in
    ``session.py``. That keeps the audio path free of branches that only exist for a feature
    that is turned off, and means the no-persistence path is exercised by the entire existing
    test suite without any of those tests knowing this class exists.
    """

    enabled = False
    owns_transcript = False

    async def prime(self) -> None:
        return None

    async def resolve_transcript(self, fallback: str | None) -> ResolvedTranscript:
        # No store, so the client's transcript is the only transcript. `empty` rather than
        # `client` when there is nothing: a rejected ask should be visibly a rejected ask.
        if fallback and fallback.strip():
            return ResolvedTranscript(text=fallback, source="client")
        return ResolvedTranscript(text="", source="empty")

    async def append_final(
        self, *, source: int, text: str, start: float, end: float, seq: int, reason: str
    ) -> None:
        return None

    async def append_screen(self, text: str, *, at: datetime) -> bool:
        return False

    def note_partial(self, source: int, text: str, start: float | None = None) -> None:
        return None

    def settle_partials(self, source: int, end: float) -> None:
        return None

    def discard(self, record: DiscardRecord) -> None:
        return None

    def record_ask(self, record: AskRecord) -> None:
        return None

    async def close(self, reason: str, *, audio: dict | None = None) -> None:
        return None


#: One shared instance. It holds no state, so a session can default to it without allocating.
NULL_RECORDER = NullRecorder()


class NullPersistence:
    """What ``create_app`` installs when neither store is configured.

    Also what it falls back to when building the real thing fails, which is why this exists as
    a class rather than ``None``: the call sites stay unconditional, and "persistence is off"
    and "persistence broke at startup" are the same shape to everything downstream.
    """

    #: No database means no admin API and no login -- which is the same statement twice, since
    #: the one is reachable only through the other.
    control = NULL_CONTROL

    async def start(self) -> None:
        return None

    async def shutdown(self) -> None:
        return None

    async def open_session(
        self,
        *,
        session_id: str,
        sources: list[int],
        client: str | None = None,
        language: str | None = None,
        t0_epoch_ms: int | None = None,
        user_id: uuid.UUID | None = None,
        profile: ProfileSnapshot | None = None,
        whisper_model: str | None = None,
        whisper_device: str | None = None,
        whisper_compute_type: str | None = None,
    ) -> SessionRecorder:
        return NULL_RECORDER

    async def purge_meeting(self, meeting_id) -> None:
        return None

    def status(self) -> dict[str, str | None]:
        # `None`, not "off": the same convention as `captions` and `answers` in /healthz, where
        # null means "not available on this server" rather than "available and unwell".
        return {"database": None, "transcript_store": None, "recording": None}


class WriteQueue:
    """A bounded queue drained by one background task, for writes that must not block.

    The policy is drop-the-newest-on-full with a rate-limited warning, matching
    ``Session._send``. Dropping a durability record is the right trade when the alternative is
    stalling the receive loop: the transcript on screen and the answer in flight are both
    unaffected, and the gap is logged.

    One task rather than one per write, so writes land in the order they were made and a slow
    database cannot fan out into thousands of pending coroutines.
    """

    def __init__(self, handler, *, maxsize: int, name: str = "persist-writer") -> None:
        self._handler = handler
        self._queue: asyncio.Queue = asyncio.Queue(maxsize=maxsize)
        self._name = name
        self._task: asyncio.Task | None = None
        self._dropped = 0
        self._last_drop_log = 0.0

    @property
    def dropped(self) -> int:
        return self._dropped

    @property
    def depth(self) -> int:
        return self._queue.qsize()

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run(), name=self._name)

    def submit(self, item) -> bool:
        """Enqueue without waiting. ``False`` means it was dropped.

        Synchronous on purpose: the callers that need this cannot await. See the module
        docstring.
        """
        try:
            self._queue.put_nowait(item)
            return True
        except asyncio.QueueFull:
            self._dropped += 1
            now = time.monotonic()
            if now - self._last_drop_log >= _DROP_LOG_INTERVAL_S:
                self._last_drop_log = now
                logger.warning(
                    "persistence queue full: %d write(s) dropped so far. The database or Redis "
                    "is not keeping up; transcripts and answers are unaffected.",
                    self._dropped,
                )
            return False

    async def _run(self) -> None:
        while True:
            item = await self._queue.get()
            try:
                await self._handler(item)
            except Exception:
                # One failing write must not stop the writer: the next may well succeed, and a
                # dead writer would silently stop recording for the rest of the process.
                # CancelledError is a BaseException, so it is not caught here -- it unwinds
                # through the `finally` and out, which is what shutdown wants.
                logger.exception("persistence write failed; continuing")
            finally:
                # Exactly once, on every path including cancellation: `drain` waits on
                # `queue.join()`, which would otherwise hang on an item already abandoned.
                self._queue.task_done()

    async def drain(self, timeout: float) -> None:
        """Wait for queued writes to land, up to ``timeout``.

        Bounded because this runs inside connection teardown, which is itself bounded by
        uvicorn's graceful shutdown. Losing the tail of the queue is better than holding the
        socket open past it.
        """
        if self._task is None:
            return
        try:
            await asyncio.wait_for(self._queue.join(), timeout=timeout)
        except TimeoutError:
            logger.warning(
                "persistence queue did not drain within %.1fs; %d write(s) still pending",
                timeout,
                self.depth,
            )

    async def stop(self, *, drain_timeout: float = 0.0) -> None:
        if drain_timeout > 0:
            await self.drain(drain_timeout)
        task, self._task = self._task, None
        if task is None:
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.exception("persistence writer failed on shutdown")
