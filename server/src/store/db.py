"""The durable half: the async engine, and every write that touches Postgres.

All of these are called from the background writer task, never from the audio or answer paths,
so they are allowed to take milliseconds and to raise -- the queue logs a failure and moves on.
The one exception is :meth:`Database.open_meeting`, which runs while a client is waiting for
its ``ready`` frame and is therefore bounded by ``MS_DB_CONNECT_TIMEOUT_S`` by its caller.

Writes are deliberately idempotent wherever a retry is possible. The snapshot is the important
one: it upserts on ``(meeting_id, turn_no)`` and advances the Redis cursor only after the
commit, so a crash in between re-copies a few turns rather than losing them.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime

from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine

from config import Settings
from store.control import ProfileSnapshot
from store.models import (
    AnswerStage,
    Ask,
    Connection,
    DiscardedTurn,
    Meeting,
    TranscriptTurn,
    meeting_id_for,
)
from store.records import AskRecord, DiscardRecord, TurnRecord

logger = logging.getLogger(__name__)


def create_engine(settings: Settings) -> AsyncEngine:
    """The engine, configured for a long-lived server that is idle between interviews."""
    return create_async_engine(
        settings.database_url,
        pool_size=settings.db_pool_size,
        max_overflow=0,
        # A server idle between interviews will have had every connection reaped by the
        # database or a firewall. Without pre_ping the first write of the next meeting is the
        # one that discovers it, and that write is the one we least want to lose.
        pool_pre_ping=True,
        pool_recycle=1800,
        connect_args={
            "timeout": settings.db_connect_timeout_s,
            # Per-connection, so no single statement can pin a connection the writer needs.
            "server_settings": {
                "statement_timeout": str(settings.db_statement_timeout_ms),
                "application_name": "meeting-support",
            },
        },
    )


class Database:
    """Every Postgres write the server makes, as one object."""

    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine
        self._session = async_sessionmaker(engine, expire_on_commit=False)

    async def ping(self) -> bool:
        async with self._engine.connect() as conn:
            await conn.exec_driver_sql("SELECT 1")
        return True

    async def applied_revision(self) -> str | None:
        """The Alembic revision this database is on, or ``None`` if it has never been migrated.

        Read rather than enforced here; the comparison against head lives in ``backend.py``,
        which can act on it.
        """
        async with self._engine.connect() as conn:
            result = await conn.exec_driver_sql("SELECT version_num FROM alembic_version LIMIT 1")
            row = result.first()
        return row[0] if row else None

    # ------------------------------------------------------------------ opening a meeting

    async def open_meeting(
        self,
        *,
        session_id: str,
        sources: Sequence[int],
        client: str | None,
        language: str | None,
        t0_epoch_ms: int | None,
        whisper_model: str | None = None,
        whisper_device: str | None = None,
        whisper_compute_type: str | None = None,
        user_id: uuid.UUID | None = None,
        profile: ProfileSnapshot | None = None,
        now: datetime | None = None,
    ) -> tuple[uuid.UUID, int, uuid.UUID]:
        """Get-or-create the meeting, then open a connection on it.

        Returns ``(meeting_id, turn_count, connection_id)``. ``turn_count`` is what seeds the
        Redis counter, and is the whole reason this returns it.

        The meeting insert conflicts on a *derived* primary key, so a reconnect needs no SELECT
        and cannot race: ``meeting_id_for`` is a uuid5 of the client's session_id.

        ``user_id`` is adopted but never reassigned: a meeting that already has an owner keeps
        it. The ``WHERE user_id IS NULL`` below is what makes that true even though the insert
        above does nothing on a reconnect -- so a session that started before the user signed
        in can still become theirs, while a token swapped mid-meeting cannot take an interview
        off the account that recorded it.

        ``profile`` is copied onto the meeting the same way: set when the meeting is created, or
        adopted by a meeting that has none, and never replaced by a reconnect.
        """
        now = now or datetime.now(UTC)
        meeting_id = meeting_id_for(session_id)

        async with self._session() as session, session.begin():
            await session.execute(
                insert(Meeting)
                .values(
                    id=meeting_id,
                    client_session_id=session_id,
                    user_id=user_id,
                    started_at=now,
                    turn_count=0,
                    **_profile_columns(profile),
                )
                # A reconnect: the meeting already exists and keeps its original started_at.
                .on_conflict_do_nothing(index_elements=["id"])
            )
            if user_id is not None:
                await session.execute(
                    update(Meeting)
                    .where(Meeting.id == meeting_id, Meeting.user_id.is_(None))
                    .values(user_id=user_id)
                )
            if profile is not None:
                await session.execute(
                    update(Meeting)
                    .where(Meeting.id == meeting_id, Meeting.profile_title.is_(None))
                    .values(**_profile_columns(profile))
                )
            turn_count = await session.scalar(
                select(Meeting.turn_count).where(Meeting.id == meeting_id)
            )
            # Which reconnect this is. Derived in SQL so it is correct even if two connections
            # open at once; the unique index on (meeting_id, seq) is the backstop.
            next_seq = await session.scalar(
                select(func.coalesce(func.max(Connection.seq), 0) + 1).where(
                    Connection.meeting_id == meeting_id
                )
            )
            connection = Connection(
                meeting_id=meeting_id,
                seq=next_seq or 1,
                started_at=now,
                t0_epoch_ms=t0_epoch_ms,
                client=client,
                language=language,
                sources=list(sources),
                whisper_model=whisper_model,
                whisper_device=whisper_device,
                whisper_compute_type=whisper_compute_type,
            )
            session.add(connection)
            await session.flush()
            connection_id = connection.id

        return meeting_id, int(turn_count or 0), connection_id

    async def close_connection(
        self,
        *,
        meeting_id: uuid.UUID,
        connection_id: uuid.UUID,
        reason: str,
        audio: dict | None = None,
        now: datetime | None = None,
    ) -> None:
        now = now or datetime.now(UTC)
        async with self._session() as session, session.begin():
            await session.execute(
                update(Connection)
                .where(Connection.id == connection_id)
                .values(ended_at=now, close_reason=reason, audio=audio)
            )
            # Moves forward on every close, so a resumed meeting is not left looking ended.
            await session.execute(
                update(Meeting).where(Meeting.id == meeting_id).values(ended_at=now)
            )

    # ------------------------------------------------------------------ stale connections

    async def open_connections(self) -> list[tuple[uuid.UUID, uuid.UUID]]:
        """``(meeting_id, connection_id)`` of every connection with no end recorded, newest
        connection of each meeting first."""
        async with self._session() as session:
            rows = await session.execute(
                select(Connection.meeting_id, Connection.id)
                .where(Connection.ended_at.is_(None))
                .order_by(Connection.meeting_id, Connection.seq.desc())
            )
            return [(row[0], row[1]) for row in rows]

    async def close_stale_connections(self, *, reason: str) -> int:
        """End every connection with no end recorded, and its meeting. Returns how many.

        Only for connections no process is serving -- at startup, before this one accepts any.
        Each ends at its last sign of life rather than now: the latest of its start, its last
        transcript turn and its last answer. A meeting's end moves forward to its latest
        connection's, the same way `close_connection` moves it.
        """
        last_turn = (
            select(func.max(TranscriptTurn.at))
            .where(TranscriptTurn.connection_id == Connection.id)
            .scalar_subquery()
        )
        last_ask = (
            select(func.max(Ask.ended_at))
            .where(Ask.connection_id == Connection.id)
            .scalar_subquery()
        )
        async with self._session() as session, session.begin():
            closed = (
                await session.execute(
                    update(Connection)
                    .where(Connection.ended_at.is_(None))
                    .values(
                        ended_at=func.greatest(
                            Connection.started_at,
                            func.coalesce(last_turn, Connection.started_at),
                            func.coalesce(last_ask, Connection.started_at),
                        ),
                        close_reason=reason,
                    )
                    .returning(Connection.meeting_id, Connection.ended_at)
                )
            ).all()
            ends: dict[uuid.UUID, datetime] = {}
            for meeting_id, ended_at in closed:
                ends[meeting_id] = max(ended_at, ends.get(meeting_id, ended_at))
            for meeting_id, ended_at in ends.items():
                await session.execute(
                    update(Meeting)
                    .where(
                        Meeting.id == meeting_id,
                        (Meeting.ended_at.is_(None)) | (Meeting.ended_at < ended_at),
                    )
                    .values(ended_at=ended_at)
                )
        return len(closed)

    # ------------------------------------------------------------------ the snapshot

    async def flush_turns(
        self,
        *,
        meeting_id: uuid.UUID,
        connection_id: uuid.UUID | None,
        turns: Sequence[TurnRecord],
    ) -> int:
        """Copy turns from Redis into Postgres. Idempotent; returns the highest ``turn_no``.

        ``ON CONFLICT DO NOTHING`` on the composite primary key is what makes a re-flush after
        a crash harmless. ``turn_count`` is raised with a ``GREATEST`` so an out-of-order or
        replayed batch can never walk it backwards -- it is the high-water mark that reseeds
        the Redis counter, and lowering it would reintroduce exactly the collision it prevents.
        """
        if not turns:
            return 0
        rows = [
            {
                "meeting_id": meeting_id,
                "turn_no": turn.turn_no,
                "connection_id": connection_id,
                "source": turn.source,
                "text": turn.text,
                "start_s": turn.start,
                "end_s": turn.end,
                "seq": turn.seq,
                "reason": turn.reason or None,
                "at": turn.at,
            }
            for turn in turns
            if turn.text.strip()
        ]
        if not rows:
            return max(turn.turn_no for turn in turns)

        highest = max(row["turn_no"] for row in rows)
        async with self._session() as session, session.begin():
            await session.execute(
                insert(TranscriptTurn)
                .values(rows)
                .on_conflict_do_nothing(index_elements=["meeting_id", "turn_no"])
            )
            await session.execute(
                update(Meeting)
                .where(Meeting.id == meeting_id)
                .values(turn_count=func.greatest(Meeting.turn_count, highest))
            )
        return highest

    async def record_discard(
        self,
        *,
        meeting_id: uuid.UUID,
        connection_id: uuid.UUID | None,
        record: DiscardRecord,
    ) -> None:
        async with self._session() as session, session.begin():
            session.add(
                DiscardedTurn(
                    meeting_id=meeting_id,
                    connection_id=connection_id,
                    kind=record.kind,
                    source=record.source,
                    text_=record.text,
                    start_s=record.start,
                    end_s=record.end,
                    detail=record.detail or {},
                    at=record.at,
                )
            )

    # ------------------------------------------------------------------ asks and answers

    async def record_ask(
        self,
        *,
        meeting_id: uuid.UUID,
        connection_id: uuid.UUID | None,
        record: AskRecord,
    ) -> None:
        """One ask and its stages, in one transaction.

        Together rather than separately because a stage without its ask is unreadable, and the
        two arrive at the same moment anyway -- an ask is recorded once, when it has finished.
        """
        resolved = record.transcript
        async with self._session() as session, session.begin():
            ask = Ask(
                meeting_id=meeting_id,
                connection_id=connection_id,
                client_ask_id=record.ask_id,
                role_prompt=record.role_prompt,
                question=record.question,
                transcript=resolved.text,
                transcript_source=resolved.source,
                transcript_turns=resolved.turns,
                transcript_first_turn_no=resolved.first_turn_no,
                transcript_last_turn_no=resolved.last_turn_no,
                transcript_omitted=resolved.omitted,
                partials=[{"source": turn.source, "text": turn.text} for turn in resolved.partials],
                started_at=record.started_at,
                ended_at=record.ended_at,
                end_reason=record.end_reason,
                quick_only=record.quick_only,
            )
            session.add(ask)
            await session.flush()
            for stage in record.stages:
                session.add(
                    AnswerStage(
                        ask_id=ask.id,
                        stage=stage.stage,
                        provider=stage.provider,
                        model=stage.model,
                        key_fingerprint=stage.key_fingerprint,
                        system_prompt=stage.system_prompt,
                        context_chars=stage.context_chars,
                        text_=stage.text,
                        produced_chars=stage.produced_chars,
                        received_chars=stage.received_chars,
                        finish_reason=stage.finish_reason,
                        reason=stage.reason,
                        verdict=stage.verdict,
                        clean=stage.clean,
                        shown=stage.shown,
                        started_at=stage.started_at,
                        first_token_at=stage.first_token_at,
                        ended_at=stage.ended_at,
                        error_code=stage.error_code,
                        error_message=stage.error_message,
                        fallback_why=stage.fallback_why,
                    )
                )

    async def close(self) -> None:
        await self._engine.dispose()


def _profile_columns(profile: ProfileSnapshot | None) -> dict:
    """The meeting's copy of the profile it was started with; nothing when there is none."""
    if profile is None:
        return {}
    return {
        "profile_id": profile.id,
        "profile_title": profile.title,
        "profile_content": profile.content,
    }
