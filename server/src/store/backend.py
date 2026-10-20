"""The working persistence backend: Redis for the live transcript, Postgres for the record.

The design decision worth understanding before editing this file is **the mirror**.

Redis is the only store and the only authority across a reconnect, but every ask resolves its
transcript from an in-process copy of the turns, not from Redis. That is not a cache for
performance's sake alone -- though it does mean the common-case ask does no I/O at all, and the
resolve sits immediately before the line in ``_run_ask`` that the README defends as the one that
must not be delayed. It is also what makes the feature *safe*: once the client has been told the
server owns the transcript, it stops sending one, so a Redis that dies mid-interview would
otherwise leave an ask with nothing at all to answer from. With the mirror, a store that fails
after the handshake costs durability and the pre-reconnect history, never the interview in
progress.

So Redis is read exactly twice per connection: once at ``prime`` to recover what earlier
connections said, and repeatedly by the background flusher, which nobody is waiting for.
"""

from __future__ import annotations

import asyncio
import contextlib
import difflib
import logging
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

import redis.asyncio as aioredis
from sqlalchemy.ext.asyncio import AsyncEngine

from config import Settings
from store.control import (
    NEEDS_MIGRATION,
    NULL_CONTROL,
    STORE_UNAVAILABLE,
    ControlStore,
    NullControlStore,
    ProfileSnapshot,
)
from store.control_db import PostgresControlStore
from store.db import Database, create_engine
from store.persistence import NULL_RECORDER, SessionRecorder, WriteQueue
from store.records import AskRecord, DiscardRecord, ResolvedTranscript, TurnRecord
from store.redis_store import TranscriptStore
from transcript import SOURCE_SCREEN, Turn, render_transcript

logger = logging.getLogger(__name__)

#: Caption and utterance times come from different clocks of the same stream; allow some slack.
#: Mirrors SLACK_S in the client's `shared/captions.ts`.
_PARTIAL_SLACK_S = 0.05


def build_persistence(settings: Settings) -> StorePersistence:
    """Construct the backend. Opens no sockets -- that is ``start``'s job."""
    return StorePersistence(settings)


class _Flush:
    """Queue marker: snapshot this meeting's pending turns."""

    __slots__ = ("recorder",)

    def __init__(self, recorder: StoreRecorder) -> None:
        self.recorder = recorder


class _Write:
    """Queue marker: one durable write, as a coroutine factory, and which kind it is."""

    __slots__ = ("kind", "run")

    def __init__(self, kind: str, run) -> None:
        self.kind = kind
        self.run = run


@dataclass(slots=True)
class _Failing:
    """One kind of write that has failed on every attempt since ``since``."""

    error: str
    since: datetime
    count: int = 1


class StorePersistence:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._db: Database | None = None
        self._store: TranscriptStore | None = None
        #: The admin API's half, sharing the engine below. `NULL_CONTROL` until a database is
        #: open *and* on the right revision -- a config row read against a schema this build
        #: does not match is as wrong as a write to it, and on a fresh database the table is
        #: not there at all.
        self._control: ControlStore = NULL_CONTROL
        self._queue = WriteQueue(self._handle, maxsize=settings.persist_queue_size)
        self._status: dict[str, str | None] = {"database": None, "transcript_store": None}
        #: The kinds of write whose last attempt failed: "transcript" (to Redis), "snapshot"
        #: (Redis to Postgres), "meeting", "ask", "discard". A success clears its kind. Kept
        #: because every one of these failures is caught and logged, and nothing else -- a
        #: snapshot that failed for a whole meeting once showed only in the server's terminal.
        self._failing: dict[str, _Failing] = {}
        self._recorders: set[StoreRecorder] = set()
        self._tasks: list[asyncio.Task] = []

    # ------------------------------------------------------------------ lifecycle

    async def start(self) -> None:
        """Open pools and probe. Logs and degrades; never raises.

        Each half is brought up independently, because they fail independently and either is
        useful alone: Redis without Postgres gives a transcript that survives a reconnect but
        not a restart, and Postgres without Redis records asks, answers and connections.
        """
        if self._settings.transcript_store_enabled():
            try:
                client = aioredis.from_url(
                    self._settings.redis_url,
                    decode_responses=True,
                    socket_timeout=self._settings.redis_socket_timeout_s,
                    socket_connect_timeout=self._settings.redis_connect_timeout_s,
                )
                store = TranscriptStore(client, self._settings)
                await store.ping()
                await store.warn_about_eviction()
                self._store = store
                self._status["transcript_store"] = "ok"
                logger.info("live transcript store ready")
            except Exception:
                logger.exception(
                    "could not reach Redis; the client keeps ownership of the transcript"
                )
                self._status["transcript_store"] = "unavailable"

        if self._settings.persistence_enabled():
            try:
                engine = create_engine(self._settings)
                db = Database(engine)
                await db.ping()
                await self._check_revision(db, engine)
                logger.info("database ready: %s", self._settings.database_url_safe())
            except Exception:
                logger.exception("could not reach the database; nothing will be recorded")
                self._status["database"] = "unavailable"
                self._control = NullControlStore(STORE_UNAVAILABLE)

        await self._close_stale()
        self._queue.start()
        self._tasks.append(asyncio.create_task(self._probe_loop(), name="persist-probe"))
        self._tasks.append(asyncio.create_task(self._flush_loop(), name="persist-flush"))

    async def _close_stale(self) -> None:
        """Close what a previous process left open. See `close_stale_on_startup`.

        Before this process accepts a connection, so nothing it closes can be one of its own.
        Each meeting's transcript lines still in Redis go to Postgres first: a server stopped
        mid-close never took its final snapshot. Bounded, and never raises -- this is tidying,
        and must not keep a server from starting.
        """
        db = self._db
        if db is None or not self._settings.close_stale_on_startup:
            return
        try:
            async with asyncio.timeout(STALE_CLOSE_TIMEOUT_S):
                open_now = await db.open_connections()
                if not open_now:
                    return
                if self._store is not None:
                    # The newest connection of each meeting owns its unflushed turns.
                    newest: dict[uuid.UUID, uuid.UUID] = {}
                    for meeting_id, connection_id in open_now:
                        newest.setdefault(meeting_id, connection_id)
                    for meeting_id, connection_id in newest.items():
                        cursor = await self._store.flushed_through(meeting_id)
                        pending = await self._store.read_after(meeting_id, after_turn_no=cursor)
                        if pending:
                            highest = await db.flush_turns(
                                meeting_id=meeting_id, connection_id=connection_id, turns=pending
                            )
                            if highest:
                                await self._store.mark_flushed(meeting_id, highest)
                closed = await db.close_stale_connections(reason="server_restart")
            logger.info("closed %d connection(s) a previous server process left open", closed)
        except Exception:
            logger.exception("could not close the connections a previous process left open")

    async def _check_revision(self, db: Database, engine: AsyncEngine) -> None:
        """Refuse to write against a schema the models do not match.

        Nobody remembers to run ``alembic upgrade head``, and the failure mode if we just carry
        on is an exception per write -- or worse, a successful write to a column that means
        something else now. Deliberately *not* an auto-upgrade: migrating a database as a side
        effect of starting a server is how two processes end up migrating it at once.
        """
        applied = await db.applied_revision()
        head = _alembic_head()
        if head is not None and applied != head:
            logger.error(
                "database schema is at %s but this server expects %s, so nothing will be "
                "recorded. Run: uv run alembic -c server/alembic.ini upgrade head",
                applied or "no revision",
                head,
            )
            self._status["database"] = "needs_migration"
            self._control = NullControlStore(NEEDS_MIGRATION)
            return
        self._db = db
        self._status["database"] = "ok"
        # Same engine, same pool, same statement timeout, same revision gate. See
        # control_db.py for why there is not a second one.
        self._control = PostgresControlStore(engine)

    async def shutdown(self) -> None:
        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._tasks.clear()
        await self._queue.stop(drain_timeout=self._settings.persist_close_timeout_s)
        if self._db is not None:
            with contextlib.suppress(Exception):
                await self._db.close()
        if self._store is not None:
            with contextlib.suppress(Exception):
                await self._store.close()

    def status(self) -> dict[str, str | None]:
        status = dict(self._status)
        if status["database"] is None and status["transcript_store"] is None:
            status["recording"] = None
        elif not self._failing:
            status["recording"] = "ok"
        else:
            # The exception's type only, never its message: /healthz needs no token, and a
            # database error message can quote the row it was writing -- transcript text.
            status["recording"] = "failing: " + "; ".join(
                f"{kind} ({failing.error}, {failing.count}x since "
                f"{failing.since.strftime('%H:%M:%S')} UTC)"
                for kind, failing in sorted(self._failing.items())
            )
        return status

    def note_failure(self, kind: str, exc: BaseException) -> None:
        """Record that a write of ``kind`` failed. See ``_failing``."""
        failing = self._failing.get(kind)
        if failing is None:
            self._failing[kind] = _Failing(error=type(exc).__name__, since=datetime.now(UTC))
        else:
            failing.error = type(exc).__name__
            failing.count += 1

    def note_success(self, kind: str) -> None:
        self._failing.pop(kind, None)

    @property
    def control(self) -> ControlStore:
        """The control plane. Happens to share this object's connection pool; nothing about it
        is to do with meetings -- see the `Persistence` protocol."""
        return self._control

    # ------------------------------------------------------------------ sessions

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
        """A recorder for one connection. Never raises; degrades to the null recorder.

        Bounded by ``MS_DB_CONNECT_TIMEOUT_S``: this is the one persistence call a client is
        actually waiting on, since it sits between the hello and the ready frame.
        """
        if self._store is None and self._db is None:
            return NULL_RECORDER

        meeting_id = None
        connection_id = None
        turn_count = 0
        if self._db is not None:
            try:
                async with asyncio.timeout(self._settings.db_connect_timeout_s):
                    meeting_id, turn_count, connection_id = await self._db.open_meeting(
                        session_id=session_id,
                        sources=sources,
                        client=client,
                        language=language,
                        t0_epoch_ms=t0_epoch_ms,
                        user_id=user_id,
                        profile=profile,
                        whisper_model=whisper_model or self._settings.whisper_model,
                        whisper_device=whisper_device or self._settings.whisper_device,
                        whisper_compute_type=(
                            whisper_compute_type or self._settings.whisper_compute_type
                        ),
                    )
                self.note_success("meeting")
            except Exception as exc:
                logger.exception("could not open a meeting row for session %s", session_id)
                self.note_failure("meeting", exc)

        if meeting_id is None:
            # Redis-only, or Postgres unavailable. The meeting id is derived, so it needs
            # neither -- which is exactly why it is a uuid5 rather than a sequence.
            from store.models import meeting_id_for

            meeting_id = meeting_id_for(session_id)

        recorder = StoreRecorder(
            persistence=self,
            settings=self._settings,
            store=self._store,
            meeting_id=meeting_id,
            connection_id=connection_id,
            turn_count=turn_count,
        )
        self._recorders.add(recorder)
        return recorder

    def _release(self, recorder: StoreRecorder) -> None:
        self._recorders.discard(recorder)

    async def purge_meeting(self, meeting_id) -> None:
        """Drop the live keys of a deleted meeting. Best effort; see the protocol."""
        if self._store is None:
            return
        try:
            await self._store.delete_meeting(meeting_id)
        except Exception:
            logger.warning(
                "could not purge the live transcript of meeting %s; it will expire on its own "
                "TTL instead",
                meeting_id,
                exc_info=True,
            )

    @property
    def db(self) -> Database | None:
        return self._db

    def submit(self, item) -> bool:
        return self._queue.submit(item)

    async def drain(self, timeout: float) -> None:
        await self._queue.drain(timeout)

    # ------------------------------------------------------------------ the writer

    async def _handle(self, item) -> None:
        if isinstance(item, _Flush):
            await item.recorder.flush_now()
        elif isinstance(item, _Write):
            try:
                await item.run()
            except Exception as exc:
                self.note_failure(item.kind, exc)
                raise  # the queue logs it
            self.note_success(item.kind)

    async def _flush_loop(self) -> None:
        """Snapshot every open meeting on a timer.

        The other trigger is a turn count, in ``StoreRecorder.append_final``. Between them a
        SIGKILL costs seconds of transcript instead of the whole meeting, which is the entire
        reason the snapshot is not a close-time-only write.
        """
        interval = self._settings.transcript_flush_interval_s
        while True:
            await asyncio.sleep(interval)
            for recorder in list(self._recorders):
                self._queue.submit(_Flush(recorder))

    async def _probe_loop(self) -> None:
        """Keep ``/healthz``'s view of the stores fresh without ``/healthz`` doing any I/O."""
        while True:
            await asyncio.sleep(self._settings.health_probe_interval_s)
            if self._store is not None:
                try:
                    await self._store.ping()
                    self._status["transcript_store"] = "ok"
                except Exception:
                    self._status["transcript_store"] = "unavailable"
            if self._db is not None:
                try:
                    await self._db.ping()
                    self._status["database"] = "ok"
                except Exception:
                    self._status["database"] = "unavailable"


#: How alike two screen readings must be to count as the same screen. Below 1 because a
#: vision model reads one screen a little differently each time -- a space, a stray character.
SAME_SCREEN_RATIO = 0.9


def _same_screen(a: str, b: str) -> bool:
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    # The cheap upper bounds first: most different screens fail these without the full diff.
    return (
        matcher.real_quick_ratio() >= SAME_SCREEN_RATIO
        and matcher.quick_ratio() >= SAME_SCREEN_RATIO
        and matcher.ratio() >= SAME_SCREEN_RATIO
    )


#: The startup tidy-up's whole budget. A handful of queries, normally milliseconds.
STALE_CLOSE_TIMEOUT_S = 10.0


class StoreRecorder:
    """One connection's view of persistence.

    Holds the mirror -- see the module docstring -- and is the only thing ``session.py`` ever
    talks to. Every method swallows its own failures: the policy that a store must not break a
    live interview is implemented here, once, rather than at each of the six call sites.
    """

    def __init__(
        self,
        *,
        persistence: StorePersistence,
        settings: Settings,
        store: TranscriptStore | None,
        meeting_id: uuid.UUID,
        connection_id: uuid.UUID | None,
        turn_count: int,
    ) -> None:
        self._persistence = persistence
        self._settings = settings
        self._store = store
        self._meeting_id = meeting_id
        self._connection_id = connection_id
        self._turn_count = turn_count
        #: The mirror: this meeting's turns as far as we know them, in append order.
        self._turns: list[TurnRecord] = []
        #: Older turns exist that the mirror does not hold, so the prompt says so.
        self._omitted = False
        #: Live captions, per source and caption segment (keyed by the segment's start on the
        #: source's timeline), with the monotonic time each last changed. In process rather
        #: than in Redis: a partial is inherently connection-scoped, nothing older than the TTL
        #: is worth having, and this keeps the caption feed free of I/O.
        #:
        #: Per segment, not per source, and kept until a final covers it. When a speaker pauses
        #: the segment is cut and the next one starts, but its final is still seconds away in
        #: whisper; keeping only the newest caption per source dropped that sentence from every
        #: ask in between -- and the ask key is pressed exactly then, as the question ends.
        self._partials: dict[tuple[int, float | None], tuple[str, float]] = {}
        self._primed = asyncio.Event()
        #: The `seq` of the screen turns this connection stored, counted like a source's.
        self._screen_seq = 0
        self._since_flush = 0
        self._closed = False

    enabled = True

    @property
    def owns_transcript(self) -> bool:
        # Only Redis makes the server the authority across a reconnect. With Postgres alone
        # there is no live transcript, so the client must keep sending one.
        return self._store is not None

    @property
    def meeting_id(self) -> uuid.UUID:
        return self._meeting_id

    # ------------------------------------------------------------------ priming

    async def prime(self) -> None:
        """Recover what earlier connections of this meeting said.

        Always sets the primed event, including on failure: ``resolve_transcript`` waits on it
        with a timeout, and a store that is never coming back must not turn every ask into a
        half-second pause.
        """
        try:
            if self._store is None:
                return
            await self._store.seed_counter(self._meeting_id, turn_count=self._turn_count)
            turns, omitted = await self._store.read_tail(
                self._meeting_id, count=self._settings.transcript_max_turns
            )
            # In front of anything this connection has already appended while we were loading,
            # which is the whole point of keeping the mirror in append order.
            known = {t.turn_no for t in self._turns}
            self._turns = [t for t in turns if t.turn_no not in known] + self._turns
            self._omitted = self._omitted or omitted
            if turns:
                logger.info(
                    "meeting %s resumed with %d earlier turn(s)", self._meeting_id, len(turns)
                )
        except Exception:
            logger.exception("could not load the transcript for meeting %s", self._meeting_id)
        finally:
            self._primed.set()

    # ------------------------------------------------------------------ the ask path

    async def resolve_transcript(self, fallback: str | None) -> ResolvedTranscript:
        """The transcript to answer from. Cannot raise, and cannot block for long.

        Both properties are load-bearing. ``_run_ask`` owns the exactly-one-``answer_end``
        invariant, so an exception escaping here would hang a client's thinking indicator
        forever; and every millisecond spent here is one the candidate spends in silence.
        """
        try:
            # The only wait on this path, and only for a prime still in flight -- the ask
            # immediately after a reconnect. Bounded, then we answer from whatever we have.
            if not self._primed.is_set():
                with contextlib.suppress(TimeoutError):
                    async with asyncio.timeout(self._settings.transcript_read_timeout_s):
                        await self._primed.wait()

            turns = list(self._turns)
            partials = self._live_partials()
            if not turns and not partials:
                return await self._from_fallback(fallback)

            text = render_transcript(
                [Turn(source=t.source, text=t.text, turn_no=t.turn_no) for t in turns],
                partials,
                omitted=self._omitted,
            )
            if not text.strip():
                return await self._from_fallback(fallback)
            return ResolvedTranscript(
                text=text,
                source="server",
                turns=len(turns),
                first_turn_no=turns[0].turn_no if turns else None,
                last_turn_no=turns[-1].turn_no if turns else None,
                omitted=self._omitted,
                partials=tuple(partials),
            )
        except Exception:
            logger.exception("could not resolve the transcript; falling back to the client's")
            return await self._from_fallback(fallback)

    async def _from_fallback(self, fallback: str | None) -> ResolvedTranscript:
        if fallback and fallback.strip():
            return ResolvedTranscript(text=fallback, source="client")
        return ResolvedTranscript(text="", source="empty")

    def _live_partials(self) -> list[Turn]:
        """In-flight captions that have not gone stale: one line per source, its segments in
        the order they were spoken, sources by their latest arrival (oldest first).

        Ordered by arrival to match the client's renderer, which sorts its own by the same
        thing -- the two must agree, because the prompts were tuned against that text.
        """
        now = time.monotonic()
        ttl = self._settings.transcript_partial_ttl_s
        segments: dict[int, list[tuple[float, str]]] = {}
        latest: dict[int, float] = {}
        for (source, start), (text, at) in self._partials.items():
            if now - at > ttl:
                continue
            segments.setdefault(source, []).append((start if start is not None else 0.0, text))
            latest[source] = max(latest.get(source, at), at)
        order = sorted(segments, key=lambda source: latest[source])
        return [
            Turn(source=source, text=" ".join(text for _, text in sorted(segments[source])))
            for source in order
        ]

    # ------------------------------------------------------------------ recording

    async def append_final(
        self, *, source: int, text: str, start: float, end: float, seq: int, reason: str
    ) -> None:
        """Record one final and give it its ``turn_no``.

        Called from a per-source worker that has just spent seconds inside whisper, and *after*
        the final has been handed to the outbound queue -- so a slow store delays the record,
        never the text reaching the screen.
        """
        # A final supersedes the captions it was transcribed from, exactly as the client drops
        # them. Without this the same sentence appears twice in a prompt.
        self.settle_partials(source, end)
        await self._append(source=source, text=text, start=start, end=end, seq=seq, reason=reason)

    async def append_screen(self, text: str, *, at: datetime) -> bool:
        """Put what was read off the screen into the transcript, as a ``SOURCE_SCREEN`` turn.

        ``at`` is when the screenshot was taken, which is what the row records. Its place in
        the transcript is where it lands in append order, a second or two after the capture
        while it was being read -- about the same lag as a spoken final behind its speech, so
        the two interleave the way they happened.

        Skipped, returning False, when it says nearly the same as the last screen turn: the
        same problem asked about three times is one reading, not three copies in every prompt.
        """
        text = text.strip()
        if not text or self._store is None:
            return False
        last = next((t for t in reversed(self._turns) if t.source == SOURCE_SCREEN), None)
        if last is not None and _same_screen(last.text, text):
            return False
        self._screen_seq += 1
        await self._append(
            source=SOURCE_SCREEN,
            text=text,
            start=0.0,
            end=0.0,
            seq=self._screen_seq,
            reason="screen",
            at=at,
        )
        return True

    async def _append(
        self,
        *,
        source: int,
        text: str,
        start: float,
        end: float,
        seq: int,
        reason: str,
        at: datetime | None = None,
    ) -> None:
        if self._store is None:
            return
        try:
            record = await self._store.append(
                self._meeting_id,
                connection_id=self._connection_id,
                source=source,
                text=text,
                start=start,
                end=end,
                seq=seq,
                reason=reason,
                at=at,
            )
        except Exception as exc:
            logger.exception("could not record a transcript turn; it stays in memory only")
            self._persistence.note_failure("transcript", exc)
            # Still mirrored, so this connection's own ask is unaffected. `turn_no` 0 marks it
            # as never having been given one.
            self._turns.append(
                TurnRecord(
                    turn_no=0,
                    source=source,
                    text=text,
                    start=start,
                    end=end,
                    seq=seq,
                    reason=reason,
                    at=at or datetime.now(UTC),
                )
            )
            return

        self._persistence.note_success("transcript")
        self._turns.append(record)
        self._since_flush += 1
        if self._since_flush >= self._settings.transcript_flush_turns:
            self._since_flush = 0
            self._persistence.submit(_Flush(self))

    def note_partial(self, source: int, text: str, start: float | None = None) -> None:
        text = text.strip()
        if not text:
            self._partials.pop((source, start), None)
            return
        self._partials[(source, start)] = (text, time.monotonic())

    def settle_partials(self, source: int, end: float) -> None:
        # Same rule and slack as the client's caption window (`applyCaption`): a final settles
        # every caption of its speaker that began before it ended. The next segment starts at
        # or after the cut, so it survives. A caption with no start predates segments and is
        # settled by any final.
        for key in [
            k
            for k in self._partials
            if k[0] == source and (k[1] is None or k[1] < end - _PARTIAL_SLACK_S)
        ]:
            del self._partials[key]

    def discard(self, record: DiscardRecord) -> None:
        if self._persistence.db is None or not self._settings.persist_discarded:
            return
        db, meeting_id, connection_id = self._persistence.db, self._meeting_id, self._connection_id

        async def write() -> None:
            await db.record_discard(
                meeting_id=meeting_id, connection_id=connection_id, record=record
            )

        self._persistence.submit(_Write("discard", write))

    def record_ask(self, record: AskRecord) -> None:
        if self._persistence.db is None:
            return
        db, meeting_id, connection_id = self._persistence.db, self._meeting_id, self._connection_id

        async def write() -> None:
            await db.record_ask(meeting_id=meeting_id, connection_id=connection_id, record=record)

        self._persistence.submit(_Write("ask", write))

    # ------------------------------------------------------------------ the snapshot

    async def flush_now(self) -> None:
        """Copy everything Redis holds past the cursor into Postgres.

        The cursor is advanced only after the commit, so a crash in between re-copies a few
        turns into an idempotent upsert rather than losing them.
        """
        store, db = self._store, self._persistence.db
        if store is None or db is None:
            return
        try:
            cursor = await store.flushed_through(self._meeting_id)
            pending = await store.read_after(self._meeting_id, after_turn_no=cursor)
            if pending:
                highest = await db.flush_turns(
                    meeting_id=self._meeting_id,
                    connection_id=self._connection_id,
                    turns=pending,
                )
                if highest:
                    await store.mark_flushed(self._meeting_id, highest)
        except Exception as exc:
            logger.exception("could not snapshot meeting %s", self._meeting_id)
            self._persistence.note_failure("snapshot", exc)
        else:
            self._persistence.note_success("snapshot")

    async def close(self, reason: str, *, audio: dict | None = None) -> None:
        """Final snapshot, then end-of-connection bookkeeping.

        Called by the route *after* ``Session.close()``, so the meeting's last finals exist by
        the time we get here. Bounded by ``MS_PERSIST_CLOSE_TIMEOUT_S``, which has to stay well
        inside uvicorn's graceful shutdown -- the drain loop has already spent some of it.
        """
        if self._closed:
            return
        self._closed = True
        self._persistence._release(self)
        try:
            async with asyncio.timeout(self._settings.persist_close_timeout_s):
                await self.flush_now()
                if self._persistence.db is not None and self._connection_id is not None:
                    await self._persistence.db.close_connection(
                        meeting_id=self._meeting_id,
                        connection_id=self._connection_id,
                        reason=reason,
                        audio=audio,
                    )
                    self._persistence.note_success("meeting")
        except Exception as exc:
            logger.exception("could not close out meeting %s", self._meeting_id)
            self._persistence.note_failure("meeting", exc)


def _alembic_head() -> str | None:
    """The revision the migration scripts on disk end at, or ``None`` if unreadable.

    Read through Alembic's own API rather than by globbing ``versions/``, so a branch or a
    merge revision is resolved the way ``alembic upgrade head`` would resolve it.
    """
    try:
        from pathlib import Path

        from alembic.config import Config
        from alembic.script import ScriptDirectory

        ini = Path(__file__).resolve().parents[2] / "alembic.ini"
        if not ini.exists():
            return None
        return ScriptDirectory.from_config(Config(str(ini))).get_current_head()
    except Exception:
        logger.debug("could not determine the expected schema revision", exc_info=True)
        return None
