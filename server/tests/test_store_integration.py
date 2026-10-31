"""Integration tests against a real PostgreSQL and a real Redis.

Skipped unless ``MS_TEST_DATABASE_URL`` and ``MS_TEST_REDIS_URL`` are set:

    export MS_TEST_DATABASE_URL=postgresql://meeting:meeting@127.0.0.1:5432/meeting_support_test
    export MS_TEST_REDIS_URL=redis://127.0.0.1:6379/15
    uv run --directory server pytest tests/test_store_integration.py

Real servers rather than fakes, deliberately. What is subtle in this design is precisely what a
fake models approximately: explicit stream ids and their strictly-increasing rule, the
interaction between the counter's TTL and the stream's, ``ON CONFLICT DO NOTHING`` on a
composite key, and whether the migration on disk matches the models. A fake that is *nearly*
right about those is worse than no test, because it would pass.

The schema is created once by Alembic -- the same command an operator runs -- so the migration
is on the tested path rather than bypassed by ``create_all``.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import redis.asyncio as aioredis
from sqlalchemy import text as sql
from sqlalchemy.ext.asyncio import async_sessionmaker

from config import Settings
from passwords import hash_password
from store.backend import StorePersistence, build_persistence
from store.control import CoachEventRow, ControlUnavailable, LastAdmin, ProfileSnapshot
from store.control_db import PostgresControlStore
from store.db import Database, create_engine
from store.models import User, meeting_id_for
from store.records import (
    AskRecord,
    DiscardRecord,
    ResolvedTranscript,
    StageRecord,
    TurnRecord,
)
from store.redis_store import TranscriptStore

DATABASE_URL = os.getenv("MS_TEST_DATABASE_URL")
REDIS_URL = os.getenv("MS_TEST_REDIS_URL")

pytestmark = pytest.mark.skipif(
    not (DATABASE_URL and REDIS_URL),
    reason="set MS_TEST_DATABASE_URL and MS_TEST_REDIS_URL to run the store integration tests",
)

REPO_ROOT = Path(__file__).resolve().parents[2]
ALEMBIC_INI = REPO_ROOT / "server" / "alembic.ini"

TABLES = (
    "answer_stages",
    "coach_events",
    "coach_runs",
    "prompt_set_versions",
    "asks",
    "auth_tokens",
    "llm_config",
    "discarded_turns",
    "transcript_turns",
    "connections",
    "meetings",
    "profiles",
    "users",
)


def _alembic(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "alembic", "-c", str(ALEMBIC_INI), *args],
        cwd=REPO_ROOT,
        env={**os.environ, "MS_DATABASE_URL": DATABASE_URL},
        capture_output=True,
        text=True,
    )


def settings(**overrides) -> Settings:
    values = {
        "redis_prefix": f"mstest{uuid.uuid4().hex[:8]}",
        # Off unless a test is about it: every test shares this database, and a startup sweep
        # would close another test's connection while it is still being used.
        "close_stale_on_startup": False,
        **overrides,
    }
    return Settings(
        _env_file=None,
        database_url=DATABASE_URL,
        redis_url=REDIS_URL,
        caption_engine="off",
        answer_provider="off",
        answer_quick_provider="off",
        **values,
    )


@pytest.fixture(scope="module", autouse=True)
def schema():
    """Create the schema with Alembic, exactly as an operator would."""
    result = _alembic("upgrade", "head")
    assert result.returncode == 0, result.stderr
    yield


@pytest.fixture(autouse=True)
async def clean():
    """Truncate between tests.

    Each test also mints a unique ``session_id``: `meetings.client_session_id` is unique, and
    the rest of this suite sends the literal `"test"`, which against a real database would be
    one meeting shared by everything.
    """
    engine = create_engine(settings())
    async with engine.begin() as conn:
        await conn.execute(sql(f"TRUNCATE {', '.join(TABLES)} CASCADE"))
    await engine.dispose()
    yield


def session_id() -> str:
    return f"it-{uuid.uuid4()}"


async def _redis(config: Settings):
    client = aioredis.from_url(config.redis_url, decode_responses=True)
    return client, TranscriptStore(client, config)


# ------------------------------------------------------------------ migrations


def test_the_migration_matches_the_models():
    """The cheapest high-value test here. A model edited without a migration -- or a migration
    that does not say what the model says -- is caught by Alembic itself."""
    result = _alembic("check")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "No new upgrade operations detected" in result.stdout + result.stderr


def test_the_migration_is_reversible():
    """A migration you cannot roll back is one you cannot deploy carefully."""
    assert _alembic("downgrade", "base").returncode == 0
    assert _alembic("upgrade", "head").returncode == 0
    assert _alembic("check").returncode == 0


# ------------------------------------------------------------------ identity and ordering


async def test_turn_no_continues_across_a_reconnect_while_the_wire_seq_restarts():
    """The whole identity argument, as one test.

    The client re-sends the same session_id on every reconnect but each connection builds a
    fresh Session whose per-source `seq` starts again at 0. So `seq` cannot order a meeting and
    `turn_no` must -- and it has to keep counting across the reconnect, which is what the
    counter reseed from `meetings.turn_count` guarantees.
    """
    config = settings()
    sid = session_id()
    db = Database(create_engine(config))
    client, store = await _redis(config)
    try:
        # --- first connection: two turns, wire seq 0 and 1
        meeting_id, turn_count, conn1 = await db.open_meeting(
            session_id=sid, sources=[0, 1], client="cli", language="en", t0_epoch_ms=1
        )
        assert meeting_id == meeting_id_for(sid)
        assert turn_count == 0
        await store.seed_counter(meeting_id, turn_count=turn_count)
        first = await store.append(
            meeting_id,
            connection_id=conn1,
            source=1,
            text="question one",
            start=0.0,
            end=1.0,
            seq=0,
            reason="silence",
        )
        second = await store.append(
            meeting_id,
            connection_id=conn1,
            source=0,
            text="answer one",
            start=1.2,
            end=2.0,
            seq=1,
            reason="silence",
        )
        assert (first.turn_no, second.turn_no) == (1, 2)

        # Snapshot and close, as the route does.
        pending = await store.read_after(meeting_id, after_turn_no=0)
        highest = await db.flush_turns(meeting_id=meeting_id, connection_id=conn1, turns=pending)
        await store.mark_flushed(meeting_id, highest)
        await db.close_connection(meeting_id=meeting_id, connection_id=conn1, reason="bye")

        # --- the counter is lost (TTL, eviction, a restarted Redis)
        await client.delete(f"{config.redis_prefix}:m:{meeting_id}:turnseq")

        # --- second connection: same session_id, so the same meeting
        meeting_again, turn_count, conn2 = await db.open_meeting(
            session_id=sid, sources=[0, 1], client="cli", language="en", t0_epoch_ms=2
        )
        assert meeting_again == meeting_id
        assert turn_count == 2, "turn_count must carry the high-water mark across connections"
        await store.seed_counter(meeting_id, turn_count=turn_count)
        third = await store.append(
            meeting_id,
            connection_id=conn2,
            source=1,
            text="question two",
            # The wire seq restarted at 0, and so did this source's audio timeline.
            start=0.0,
            end=1.0,
            seq=0,
            reason="silence",
        )
        assert third.turn_no == 3, "a reseeded counter must not renumber over persisted turns"

        pending = await store.read_after(meeting_id, after_turn_no=highest)
        highest = await db.flush_turns(meeting_id=meeting_id, connection_id=conn2, turns=pending)
        await store.mark_flushed(meeting_id, highest)

        # --- what landed
        engine = create_engine(config)
        async with engine.connect() as conn:
            rows = (
                await conn.execute(
                    sql(
                        "SELECT turn_no, source, seq, text, start_s FROM transcript_turns "
                        "WHERE meeting_id = :m ORDER BY turn_no"
                    ),
                    {"m": meeting_id},
                )
            ).all()
            connections = (
                await conn.execute(
                    sql(
                        "SELECT seq, close_reason FROM connections WHERE meeting_id = :m "
                        "ORDER BY seq"
                    ),
                    {"m": meeting_id},
                )
            ).all()
        await engine.dispose()

        assert [r.turn_no for r in rows] == [1, 2, 3]
        assert [r.text for r in rows] == ["question one", "answer one", "question two"]
        # Two distinct turns share `(source, seq) == (1, 0)` and `start_s == 0.0`. Ordering by
        # either would interleave the second interview turn into the first -- which is exactly
        # why neither is an ordering key.
        assert [(r.source, r.seq) for r in rows] == [(1, 0), (0, 1), (1, 0)]
        assert rows[0].start_s == rows[2].start_s == 0.0
        assert [(c.seq, c.close_reason) for c in connections] == [(1, "bye"), (2, None)]
    finally:
        await client.aclose()
        await db.close()


async def test_the_snapshot_is_idempotent():
    """A crash between the commit and the cursor advance re-copies turns. That has to be free,
    because it is the direction this design deliberately errs in."""
    config = settings()
    sid = session_id()
    db = Database(create_engine(config))
    client, store = await _redis(config)
    try:
        meeting_id, _, conn = await db.open_meeting(
            session_id=sid, sources=[0], client=None, language="en", t0_epoch_ms=None
        )
        for i in range(3):
            await store.append(
                meeting_id,
                connection_id=conn,
                source=0,
                text=f"line {i}",
                start=float(i),
                end=i + 0.5,
                seq=i,
                reason="silence",
            )
        pending = await store.read_after(meeting_id, after_turn_no=0)

        first = await db.flush_turns(meeting_id=meeting_id, connection_id=conn, turns=pending)
        # The cursor was never advanced, so the same range is flushed again.
        second = await db.flush_turns(meeting_id=meeting_id, connection_id=conn, turns=pending)
        assert first == second == 3

        engine = create_engine(config)
        async with engine.connect() as conn_:
            count = await conn_.scalar(
                sql("SELECT count(*) FROM transcript_turns WHERE meeting_id = :m"),
                {"m": meeting_id},
            )
            turn_count = await conn_.scalar(
                sql("SELECT turn_count FROM meetings WHERE id = :m"), {"m": meeting_id}
            )
        await engine.dispose()
        assert count == 3, "a re-flush must not duplicate turns"
        assert turn_count == 3
    finally:
        await client.aclose()
        await db.close()


async def test_turn_count_never_walks_backwards():
    """It reseeds the Redis counter, so lowering it would reintroduce the collision it
    prevents. A replayed or out-of-order batch must not be able to do that."""
    config = settings()
    db = Database(create_engine(config))
    try:
        meeting_id, _, conn = await db.open_meeting(
            session_id=session_id(), sources=[0], client=None, language=None, t0_epoch_ms=None
        )
        late = [_turn(10), _turn(11)]
        early = [_turn(1)]
        await db.flush_turns(meeting_id=meeting_id, connection_id=conn, turns=late)
        await db.flush_turns(meeting_id=meeting_id, connection_id=conn, turns=early)

        engine = create_engine(config)
        async with engine.connect() as c:
            turn_count = await c.scalar(
                sql("SELECT turn_count FROM meetings WHERE id = :m"), {"m": meeting_id}
            )
        await engine.dispose()
        assert turn_count == 11
    finally:
        await db.close()


def _turn(turn_no: int) -> TurnRecord:
    return TurnRecord(
        turn_no=turn_no,
        source=0,
        text=f"turn {turn_no}",
        start=float(turn_no),
        end=turn_no + 1.0,
        seq=turn_no,
        reason="silence",
        at=datetime.now(UTC),
    )


# ------------------------------------------------------------------ asks and answers


async def test_an_ask_round_trips_with_both_stages():
    """Including the quick stage's hidden fields and an abandoned primary -- none of which has
    ever been observable from outside a log line."""
    config = settings()
    db = Database(create_engine(config))
    try:
        meeting_id, _, conn = await db.open_meeting(
            session_id=session_id(), sources=[0, 1], client=None, language="en", t0_epoch_ms=None
        )
        started = datetime.now(UTC)
        await db.record_ask(
            meeting_id=meeting_id,
            connection_id=conn,
            record=AskRecord(
                ask_id="abc123def456",
                role_prompt="you are a candidate",
                started_at=started,
                ended_at=datetime.now(UTC),
                end_reason="stop",
                quick_only=True,
                transcript=ResolvedTranscript(
                    text="They: where are you based?",
                    source="server",
                    turns=4,
                    first_turn_no=1,
                    last_turn_no=4,
                    omitted=True,
                ),
                stages=(
                    StageRecord(
                        stage="quick",
                        system_prompt="role + quick contract",
                        started_at=started,
                        shown=True,
                        model="openai/gpt-oss-20b",
                        provider="groq",
                        text="Berlin, and happy to travel.",
                        produced_chars=28,
                        received_chars=40,
                        context_chars=2000,
                        finish_reason="stop",
                        verdict=True,
                        clean=True,
                        first_token_at=started,
                    ),
                    StageRecord(
                        stage="primary",
                        system_prompt="role + output contract",
                        started_at=started,
                        # The point of the column: generated, billed for, never seen.
                        shown=False,
                        model="openai/gpt-oss-120b",
                        provider="groq",
                        text="A much longer answer nobody read.",
                        produced_chars=33,
                        reason="stop",
                    ),
                ),
            ),
        )

        engine = create_engine(config)
        async with engine.connect() as c:
            ask = (
                await c.execute(
                    sql(
                        "SELECT client_ask_id, transcript_source, transcript_turns, "
                        "transcript_omitted, quick_only, end_reason "
                        "FROM asks WHERE meeting_id = :m"
                    ),
                    {"m": meeting_id},
                )
            ).one()
            stages = (
                await c.execute(
                    sql(
                        "SELECT s.stage, s.shown, s.verdict, s.clean, s.received_chars, "
                        "s.model, s.text FROM answer_stages s JOIN asks a ON a.id = s.ask_id "
                        "WHERE a.meeting_id = :m ORDER BY s.stage"
                    ),
                    {"m": meeting_id},
                )
            ).all()
        await engine.dispose()

        assert ask.client_ask_id == "abc123def456"
        assert ask.transcript_source == "server"
        assert (ask.transcript_turns, ask.transcript_omitted, ask.quick_only) == (4, True, True)

        by_stage = {s.stage: s for s in stages}
        assert by_stage["quick"].verdict is True
        assert by_stage["quick"].clean is True
        assert by_stage["quick"].received_chars == 40
        assert by_stage["primary"].shown is False
        assert by_stage["primary"].verdict is None
        assert "nobody read" in by_stage["primary"].text
    finally:
        await db.close()


async def test_discarded_turns_are_recorded_with_their_diagnostics():
    config = settings()
    db = Database(create_engine(config))
    try:
        meeting_id, _, conn = await db.open_meeting(
            session_id=session_id(), sources=[0], client=None, language=None, t0_epoch_ms=None
        )
        await db.record_discard(
            meeting_id=meeting_id,
            connection_id=conn,
            record=DiscardRecord(
                kind="echo",
                source=0,
                at=datetime.now(UTC),
                text="the same sentence",
                start=1.0,
                end=2.0,
                detail={"jaccard": 0.91},
            ),
        )
        # An overload drop has no text: the audio was never transcribed.
        await db.record_discard(
            meeting_id=meeting_id,
            connection_id=conn,
            record=DiscardRecord(kind="overload", source=1, at=datetime.now(UTC)),
        )

        engine = create_engine(config)
        async with engine.connect() as c:
            rows = (
                await c.execute(
                    sql(
                        "SELECT kind, text, detail FROM discarded_turns WHERE meeting_id = :m "
                        "ORDER BY kind"
                    ),
                    {"m": meeting_id},
                )
            ).all()
        await engine.dispose()
        assert [r.kind for r in rows] == ["echo", "overload"]
        assert rows[0].detail == {"jaccard": 0.91}
        assert rows[1].text is None
    finally:
        await db.close()


# ------------------------------------------------------------------ the whole backend


async def test_the_backend_resumes_a_meeting_across_connections():
    """End to end through `StorePersistence`, which is the thing the route actually uses.

    This is the behaviour the entire change exists for: kill the client, reconnect with the
    same session_id, and the next ask still knows what was said.
    """
    config = settings(transcript_flush_turns=1)
    persistence = StorePersistence(config)
    await persistence.start()
    sid = session_id()
    try:
        assert persistence.status() == {
            "database": "ok",
            "transcript_store": "ok",
            "recording": "ok",
        }

        first = await persistence.open_session(session_id=sid, sources=[0, 1], client="cli")
        assert first.owns_transcript is True
        await first.prime()
        await first.append_final(
            source=1,
            text="Tell me about a system you designed.",
            start=0.0,
            end=2.0,
            seq=0,
            reason="silence",
        )
        await first.append_final(
            source=0,
            text="I built the ingest pipeline.",
            start=2.5,
            end=4.0,
            seq=0,
            reason="silence",
        )
        resolved = await first.resolve_transcript(None)
        assert resolved.source == "server"
        assert resolved.text == (
            "They: Tell me about a system you designed.\nYou: I built the ingest pipeline."
        )
        await first.close("bye")

        # A brand-new connection for the same meeting -- a reconnect, or a restarted client.
        second = await persistence.open_session(session_id=sid, sources=[0, 1], client="cli")
        await second.prime()
        # The in-flight caption, which never becomes a stored turn but is usually the question.
        second.note_partial(1, "And how did you test it")
        resumed = await second.resolve_transcript(None)
        assert resumed.source == "server"
        assert resumed.turns == 2
        assert resumed.text == (
            "They: Tell me about a system you designed.\n"
            "You: I built the ingest pipeline.\n"
            "They (still speaking): And how did you test it"
        )
        await second.close("disconnected")
    finally:
        await persistence.shutdown()


async def test_the_backend_prefers_its_own_transcript_over_the_clients():
    config = settings()
    persistence = StorePersistence(config)
    await persistence.start()
    try:
        recorder = await persistence.open_session(session_id=session_id(), sources=[0, 1])
        await recorder.prime()
        await recorder.append_final(
            source=1, text="what the server heard", start=0.0, end=1.0, seq=0, reason="silence"
        )
        resolved = await recorder.resolve_transcript("They: what the client sent")
        assert resolved.source == "server"
        assert "what the server heard" in resolved.text
        assert "client sent" not in resolved.text
        await recorder.close("bye")
    finally:
        await persistence.shutdown()


async def test_an_empty_meeting_falls_back_to_the_client():
    """A session the server has never seen, which is every session the first time."""
    config = settings()
    persistence = StorePersistence(config)
    await persistence.start()
    try:
        recorder = await persistence.open_session(session_id=session_id(), sources=[0, 1])
        await recorder.prime()
        resolved = await recorder.resolve_transcript("They: only the client has this")
        assert resolved.source == "client"
        assert resolved.text == "They: only the client has this"

        nothing = await recorder.resolve_transcript(None)
        assert nothing.source == "empty"
        assert nothing.usable is False
        await recorder.close("bye")
    finally:
        await persistence.shutdown()


async def test_a_final_supersedes_the_caption_it_came_from():
    """Otherwise the same sentence appears twice in the prompt -- once as a settled turn and
    once as something still being said."""
    config = settings()
    persistence = StorePersistence(config)
    await persistence.start()
    try:
        recorder = await persistence.open_session(session_id=session_id(), sources=[0, 1])
        await recorder.prime()
        recorder.note_partial(1, "tell me about")
        await recorder.append_final(
            source=1, text="Tell me about VPCs.", start=0.0, end=2.0, seq=0, reason="silence"
        )
        resolved = await recorder.resolve_transcript(None)
        assert resolved.text == "They: Tell me about VPCs."
        assert "still speaking" not in resolved.text
        await recorder.close("bye")
    finally:
        await persistence.shutdown()


async def test_the_close_snapshot_lands_in_postgres():
    config = settings()
    persistence = StorePersistence(config)
    await persistence.start()
    sid = session_id()
    try:
        recorder = await persistence.open_session(session_id=sid, sources=[0])
        await recorder.prime()
        for i in range(4):
            await recorder.append_final(
                source=0,
                text=f"sentence {i}",
                start=float(i),
                end=i + 0.9,
                seq=i,
                reason="silence",
            )
        await recorder.close("bye")

        engine = create_engine(config)
        async with engine.connect() as c:
            rows = (
                await c.execute(
                    sql(
                        "SELECT turn_no, text FROM transcript_turns WHERE meeting_id = :m "
                        "ORDER BY turn_no"
                    ),
                    {"m": meeting_id_for(sid)},
                )
            ).all()
            ended = await c.scalar(
                sql("SELECT ended_at FROM meetings WHERE id = :m"), {"m": meeting_id_for(sid)}
            )
        await engine.dispose()
        assert [r.text for r in rows] == [f"sentence {i}" for i in range(4)]
        assert ended is not None
    finally:
        await persistence.shutdown()


async def test_a_screen_reading_is_stored_in_order_and_survives_a_reconnect():
    from transcript import SCREEN_TURN_START, SOURCE_SCREEN

    config = settings()
    persistence = StorePersistence(config)
    await persistence.start()
    sid = session_id()
    taken = datetime(2026, 10, 20, 9, 0, 0, tzinfo=UTC)
    try:
        recorder = await persistence.open_session(session_id=sid, sources=[0, 1])
        await recorder.prime()
        await recorder.append_final(
            source=1, text="Have a look.", start=0.0, end=1.0, seq=0, reason="silence"
        )
        assert await recorder.append_screen("def bfs(graph):\n    pass", at=taken)
        await recorder.append_final(
            source=0, text="Sure.", start=0.0, end=1.0, seq=0, reason="silence"
        )
        await recorder.close("bye")

        # A new connection of the same meeting reads it back from Redis, in its place.
        again = await persistence.open_session(session_id=sid, sources=[0, 1])
        await again.prime()
        text = (await again.resolve_transcript(None)).text
        assert text.index("Have a look.") < text.index(SCREEN_TURN_START) < text.index("Sure.")
        await again.close("bye")

        engine = create_engine(config)
        async with engine.connect() as c:
            rows = (
                await c.execute(
                    sql(
                        "SELECT turn_no, source, text, reason, at FROM transcript_turns "
                        "WHERE meeting_id = :m ORDER BY turn_no"
                    ),
                    {"m": meeting_id_for(sid)},
                )
            ).all()
        await engine.dispose()
        assert [(r.source, r.text) for r in rows] == [
            (1, "Have a look."),
            (SOURCE_SCREEN, "def bfs(graph):\n    pass"),
            (0, "Sure."),
        ]
        assert rows[1].reason == "screen"
        assert rows[1].at == taken
        # Kept for the models, not shown: the session pages read the spoken turns only.
        shown = await persistence.control.list_turns(meeting_id_for(sid), limit=10)
        assert [turn.text for turn in shown] == ["Have a look.", "Sure."]
    finally:
        await persistence.shutdown()


async def _connection_row(engine, sid):
    async with engine.connect() as c:
        return (
            await c.execute(
                sql(
                    "SELECT c.ended_at, c.close_reason, m.ended_at AS meeting_ended "
                    "FROM connections c JOIN meetings m ON m.id = c.meeting_id "
                    "WHERE m.id = :m"
                ),
                {"m": meeting_id_for(sid)},
            )
        ).one()


async def test_a_restart_closes_what_the_last_process_left_open():
    """A server stopped while it was still finishing a session never recorded its end, so the
    session showed as live for good. The next start closes it, as of its last activity, after
    copying over the transcript lines that were still only in Redis."""
    first = settings()
    dead = StorePersistence(first)
    await dead.start()
    sid = session_id()
    # After the connection opens, which is now: a fixed date would fall before it, and the
    # cleanup rightly never ends a connection before it started.
    spoke = (datetime.now(UTC) + timedelta(minutes=5)).replace(microsecond=0)
    try:
        recorder = await dead.open_session(session_id=sid, sources=[0, 1])
        await recorder.prime()
        await recorder.append_screen("def bfs(graph):\n    pass", at=spoke)
        # No close: the process died here, with that line only in Redis.
    finally:
        await dead.shutdown()

    restarted = StorePersistence(
        settings(redis_prefix=first.redis_prefix, close_stale_on_startup=True)
    )
    await restarted.start()
    engine = create_engine(first)
    try:
        row = await _connection_row(engine, sid)
        assert row.close_reason == "server_restart"
        assert row.ended_at == spoke  # its last sign of life, not the restart
        assert row.meeting_ended == spoke
        async with engine.connect() as c:
            texts = (
                (
                    await c.execute(
                        sql("SELECT text FROM transcript_turns WHERE meeting_id = :m"),
                        {"m": meeting_id_for(sid)},
                    )
                )
                .scalars()
                .all()
            )
        assert texts == ["def bfs(graph):\n    pass"]
    finally:
        await engine.dispose()
        await restarted.shutdown()


async def test_the_restart_sweep_can_be_turned_off():
    config = settings()
    persistence = StorePersistence(config)
    await persistence.start()
    sid = session_id()
    try:
        recorder = await persistence.open_session(session_id=sid, sources=[0])
        await recorder.prime()
    finally:
        await persistence.shutdown()
    again = StorePersistence(settings(redis_prefix=config.redis_prefix))
    await again.start()
    engine = create_engine(config)
    try:
        row = await _connection_row(engine, sid)
        assert row.ended_at is None and row.meeting_ended is None
    finally:
        await engine.dispose()
        await again.shutdown()


async def test_a_failing_snapshot_is_reported_until_one_succeeds():
    """A store can be reachable and still refuse every write; /healthz has to say so.

    The case that motivated it: Redis 6.0 rejected the snapshot's exclusive range, so every
    snapshot after the first failed for a whole meeting while `transcript_store` said "ok".
    """
    config = settings()
    persistence = StorePersistence(config)
    await persistence.start()
    db = persistence.db
    real = db.flush_turns
    try:
        recorder = await persistence.open_session(session_id=session_id(), sources=[0])
        await recorder.prime()
        await recorder.append_final(
            source=0, text="sentence", start=0.0, end=1.0, seq=0, reason="silence"
        )

        async def refuse(**_):
            raise RuntimeError("INSERT ... parameters: ('what the candidate said',)")

        db.flush_turns = refuse
        await recorder.flush_now()
        await recorder.flush_now()
        recording = persistence.status()["recording"]
        assert recording.startswith("failing: snapshot (RuntimeError, 2x since ")
        # The type, never the message: /healthz needs no token.
        assert "candidate" not in recording

        db.flush_turns = real
        await recorder.flush_now()
        assert persistence.status()["recording"] == "ok"
        await recorder.close("bye")
    finally:
        db.flush_turns = real
        await persistence.shutdown()


async def test_a_failing_queued_write_is_reported_by_its_kind():
    config = settings()
    persistence = StorePersistence(config)
    await persistence.start()
    db = persistence.db
    real = db.record_discard
    try:
        recorder = await persistence.open_session(session_id=session_id(), sources=[0])

        async def refuse(**_):
            raise ConnectionError("gone")

        db.record_discard = refuse
        recorder.discard(
            DiscardRecord(kind="echo", source=0, at=datetime.now(UTC), text="x", start=0, end=1)
        )
        await persistence.drain(timeout=2.0)
        assert persistence.status()["recording"].startswith("failing: discard (ConnectionError")

        db.record_discard = real
        recorder.discard(
            DiscardRecord(kind="echo", source=0, at=datetime.now(UTC), text="x", start=0, end=1)
        )
        await persistence.drain(timeout=2.0)
        assert persistence.status()["recording"] == "ok"
        await recorder.close("bye")
    finally:
        db.record_discard = real
        await persistence.shutdown()


# ------------------------------------------------------------------ the control plane


async def _control(config: Settings):
    """The control store on its own engine, for the tests below.

    The server shares one engine between this and the durable half (see ``backend.py``); here
    a private one keeps each test's cleanup simple.
    """
    engine = create_engine(config)
    return engine, PostgresControlStore(engine)


async def _an_admin(engine) -> uuid.UUID:
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    async with sessions() as session, session.begin():
        user = User(
            email=f"admin-{uuid.uuid4().hex[:8]}@example.com",
            name="Admin",
            password_hash=hash_password("correct-horse-battery-staple"),
            role="admin",
            approved_at=datetime.now(UTC),
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
        )
        session.add(user)
        await session.flush()
        return user.id


async def test_the_config_row_round_trips():
    config = settings()
    engine, control = await _control(config)
    try:
        admin = await _an_admin(engine)
        assert await control.load_llm_config() is None

        await control.patch_llm_config({"answer_model": "x/y"}, by=admin)
        await control.set_provider_keys("groq_api_keys", ["k1", "k2"], by=admin)
        stored = await control.load_llm_config()
        assert stored.overrides == {"answer_model": "x/y"}
        assert stored.api_keys == {"groq_api_keys": ["k1", "k2"]}
        assert stored.updated_at is not None
        assert stored.updated_by.startswith("admin-")
        # The keys stay in their own column all the way out, which is what makes "never log
        # this one" a rule with exactly one subject.
        assert "groq_api_keys" not in stored.overrides
    finally:
        await engine.dispose()


async def test_two_admins_writing_different_settings_do_not_lose_each_others():
    """The reason every write here is one statement rather than read-modify-write."""
    config = settings()
    engine, control = await _control(config)
    try:
        admin = await _an_admin(engine)
        await control.patch_llm_config({"answer_model": "x/y"}, by=admin)
        await asyncio.gather(
            control.patch_llm_config({"answer_temperature": 0.1}, by=admin),
            control.patch_llm_config({"answer_retries": 3}, by=admin),
        )
        stored = await control.load_llm_config()
        assert stored.overrides == {
            "answer_model": "x/y",
            "answer_temperature": 0.1,
            "answer_retries": 3,
        }
    finally:
        await engine.dispose()


async def test_overrides_can_be_dropped_one_at_a_time_or_all_at_once():
    config = settings()
    engine, control = await _control(config)
    try:
        admin = await _an_admin(engine)
        await control.patch_llm_config({"answer_model": "x/y", "answer_retries": 2}, by=admin)
        await control.set_provider_keys("groq_api_keys", ["k1"], by=admin)

        # Dropping one that is not there is a no-op, which is what makes DELETE idempotent.
        stored = await control.clear_llm_overrides(["answer_model", "never_set"], by=admin)
        assert stored.overrides == {"answer_retries": 2}
        assert stored.api_keys == {"groq_api_keys": ["k1"]}

        stored = await control.clear_llm_overrides(["groq_api_keys"], by=admin)
        assert stored.api_keys == {}

        stored = await control.clear_llm_overrides(by=admin)
        assert stored.overrides == {} and stored.api_keys == {}
    finally:
        await engine.dispose()


async def test_a_second_config_row_is_impossible():
    """Two rows would be two configurations, one of them silently ignored."""
    config = settings()
    engine, control = await _control(config)
    try:
        admin = await _an_admin(engine)
        await control.patch_llm_config({"answer_model": "x/y"}, by=admin)
        async with engine.begin() as conn:
            with pytest.raises(Exception, match="singleton"):
                await conn.execute(
                    sql(
                        "INSERT INTO llm_config (id, overrides, api_keys, updated_at) "
                        "VALUES (2, '{}'::jsonb, '{}'::jsonb, now())"
                    )
                )
    finally:
        await engine.dispose()


async def test_deleting_the_admin_keeps_the_configuration():
    config = settings()
    engine, control = await _control(config)
    try:
        admin = await _an_admin(engine)
        await control.patch_llm_config({"answer_model": "x/y"}, by=admin)
        async with engine.begin() as conn:
            await conn.execute(sql("DELETE FROM users WHERE id = :id"), {"id": admin})
        stored = await control.load_llm_config()
        assert stored.overrides == {"answer_model": "x/y"}
        assert stored.updated_by is None
    finally:
        await engine.dispose()


async def test_the_token_lifecycle():
    config = settings()
    engine, control = await _control(config)
    try:
        admin = await _an_admin(engine)
        now = datetime.now(UTC)
        await control.issue_token(
            admin, token_hash="live", expires_at=now + timedelta(hours=1), now=now
        )
        await control.issue_token(
            admin,
            token_hash="stale",
            expires_at=now - timedelta(seconds=1),
            now=now - timedelta(hours=2),
        )

        account = await control.account_for_token("live")
        assert account is not None and account.is_admin
        assert await control.account_for_token("stale") is None
        assert await control.account_for_token("never-existed") is None

        assert await control.prune_expired_tokens() == 1
        await control.revoke_token("live")
        assert await control.account_for_token("live") is None
        # Idempotent.
        await control.revoke_token("live")

        # And deleting the account takes its tokens with it: a token with no user
        # authenticates nobody.
        await control.issue_token(
            admin, token_hash="again", expires_at=now + timedelta(hours=1), now=now
        )
        async with engine.begin() as conn:
            await conn.execute(sql("DELETE FROM users WHERE id = :id"), {"id": admin})
        assert await control.account_for_token("again") is None
    finally:
        await engine.dispose()


async def test_a_login_lookup_is_case_insensitive_and_carries_no_password():
    config = settings()
    engine, control = await _control(config)
    try:
        admin = await _an_admin(engine)
        sessions = async_sessionmaker(engine, expire_on_commit=False)
        async with sessions() as session:
            email = await session.scalar(
                sql("SELECT email FROM users WHERE id = :id"), {"id": admin}
            )

        credentials = await control.credentials_for(f"  {email.upper()} ")
        assert credentials is not None
        assert credentials.account.email == email
        assert credentials.password_hash.startswith("$argon2")
        # The account that crosses the boundary has no hash on it at all.
        assert "argon2" not in str(credentials.account)
    finally:
        await engine.dispose()


async def test_the_control_plane_is_disabled_until_the_schema_matches():
    """A config row read against a schema this build does not match is as wrong as a write to
    it -- and on a database that has never been migrated the table is not there at all."""
    persistence = build_persistence(settings())
    try:
        await persistence.start()
        assert persistence.control.available is True
    finally:
        await persistence.shutdown()

    assert _alembic("downgrade", "base").returncode == 0
    persistence = build_persistence(settings())
    try:
        await persistence.start()
        assert persistence.control.available is False
        assert persistence.control.unavailable_reason == "needs_migration"
        with pytest.raises(ControlUnavailable):
            await persistence.control.patch_llm_config({"answer_model": "x"}, by=None)
    finally:
        await persistence.shutdown()
        assert _alembic("upgrade", "head").returncode == 0


async def test_a_recorded_stage_keeps_the_key_fingerprint():
    """The column added for rotation: which key answered, queryable afterwards."""
    config = settings()
    sid = session_id()
    persistence = StorePersistence(config)
    await persistence.start()
    try:
        recorder = await persistence.open_session(session_id=sid, sources=[0, 1])
        now = datetime.now(UTC)
        recorder.record_ask(
            AskRecord(
                ask_id="ask-1",
                role_prompt="be brief",
                started_at=now,
                ended_at=now,
                end_reason="stop",
                quick_only=False,
                transcript=ResolvedTranscript(text="They: hello", source="server"),
                stages=(
                    StageRecord(
                        stage="primary",
                        system_prompt="be brief",
                        started_at=now,
                        shown=True,
                        provider="groq",
                        model="m",
                        key_fingerprint="ab12cd34",
                        text="ok",
                        produced_chars=2,
                    ),
                ),
            )
        )
        await recorder.close("bye")

        engine = create_engine(config)
        async with engine.connect() as conn:
            row = (
                await conn.execute(
                    sql("SELECT provider, key_fingerprint FROM answer_stages WHERE stage='primary'")
                )
            ).one()
        await engine.dispose()
        assert row.provider == "groq"
        assert row.key_fingerprint == "ab12cd34"
    finally:
        await persistence.shutdown()


# ------------------------------------------------------------------ the users API's SQL


async def _a_user(control, *, role: str = "user", email: str | None = None):
    created = await control.create_user(
        email=email or f"{role}-{uuid.uuid4().hex[:8]}@example.com",
        name="Somebody",
        role=role,
        password_hash=hash_password("correct-horse-battery-staple"),
    )
    assert created is not None
    return created


async def test_an_account_round_trips_and_a_duplicate_email_is_refused():
    config = settings()
    engine, control = await _control(config)
    try:
        created = await _a_user(control, role="admin", email="dup@example.com")
        assert created.role == "admin"
        assert created.active_tokens == 0 and created.last_login_at is None

        # The unique index decides, not a prior SELECT.
        assert (
            await control.create_user(
                email="dup@example.com",
                name="Impostor",
                role="user",
                password_hash=hash_password("correct-horse-battery-staple"),
            )
            is None
        )
        listed = await control.list_users()
        assert [user.email for user in listed] == ["dup@example.com"]
    finally:
        await engine.dispose()


async def test_the_users_list_reports_live_tokens_only():
    config = settings()
    engine, control = await _control(config)
    try:
        user = await _a_user(control)
        now = datetime.now(UTC)
        await control.issue_token(
            user.id,
            token_hash=f"live-{uuid.uuid4().hex}",
            expires_at=now + timedelta(hours=1),
            now=now,
        )
        await control.issue_token(
            user.id,
            token_hash=f"stale-{uuid.uuid4().hex}",
            expires_at=now - timedelta(seconds=1),
            now=now - timedelta(hours=5),
        )
        [row] = await control.list_users()
        # An expired token is not somebody signed in, and its age must not be reported as a
        # login either.
        assert row.active_tokens == 1
        assert row.last_login_at is not None
        assert (now - row.last_login_at) < timedelta(minutes=1)
    finally:
        await engine.dispose()


async def test_a_pending_account_is_approved_once_and_its_tokens_stop_when_withdrawn():
    config = settings()
    engine, control = await _control(config)
    try:
        pending = await control.create_user(
            email=f"pending-{uuid.uuid4().hex[:8]}@example.com",
            name="Pending",
            role="user",
            password_hash=hash_password("correct-horse-battery-staple"),
            approved=False,
        )
        assert pending is not None and pending.approved_at is None
        credentials = await control.credentials_for(pending.email)
        assert credentials is not None and credentials.account.approved is False

        approved = await control.update_user(pending.id, approved=True)
        assert approved is not None and approved.approved_at is not None
        # Approving again keeps the first approval's time.
        again = await control.update_user(pending.id, approved=True)
        assert again is not None and again.approved_at == approved.approved_at

        now = datetime.now(UTC)
        token = f"tok-{uuid.uuid4().hex}"
        await control.issue_token(
            pending.id, token_hash=token, expires_at=now + timedelta(hours=1), now=now
        )
        assert await control.account_for_token(token) is not None
        withdrawn = await control.update_user(pending.id, approved=False)
        assert withdrawn is not None and withdrawn.approved_at is None
        assert await control.account_for_token(token) is None
        # Made the ordinary way, an account is approved as it is created.
        assert (await _a_user(control)).approved_at is not None
    finally:
        await engine.dispose()


async def test_a_plan_starts_free_and_an_admin_changes_it():
    config = settings()
    engine, control = await _control(config)
    try:
        user = await _a_user(control)
        assert user.plan == "free"
        changed = await control.update_user(user.id, plan="max")
        assert changed is not None and changed.plan == "max"
        credentials = await control.credentials_for(user.email)
        assert credentials is not None and credentials.account.plan == "max"
    finally:
        await engine.dispose()


async def test_a_patch_changes_one_column_and_leaves_the_hash_alone():
    config = settings()
    engine, control = await _control(config)
    try:
        user = await _a_user(control)
        before = await control.credentials_for(user.email)

        renamed = await control.update_user(user.id, name="Renamed")
        assert renamed.name == "Renamed" and renamed.role == "user"
        assert renamed.updated_at > user.updated_at
        after = await control.credentials_for(user.email)
        assert after.password_hash == before.password_hash

        rehashed = hash_password("a-completely-different-password")
        await control.update_user(user.id, password_hash=rehashed)
        assert (await control.credentials_for(user.email)).password_hash == rehashed

        assert await control.update_user(uuid.uuid4(), name="Nobody") is None
    finally:
        await engine.dispose()


async def test_the_last_admin_can_be_neither_demoted_nor_deleted():
    """The rule that keeps an operator from locking themselves out of their own server."""
    config = settings()
    engine, control = await _control(config)
    try:
        first = await _a_user(control, role="admin")
        with pytest.raises(LastAdmin):
            await control.update_user(first.id, role="user")
        with pytest.raises(LastAdmin):
            await control.delete_user(first.id)
        assert (await control.list_users())[0].role == "admin"

        # With a second admin, either may go.
        second = await _a_user(control, role="admin")
        assert await control.delete_user(second.id) is True
        assert await control.delete_user(second.id) is False
        # And the survivor is protected again.
        with pytest.raises(LastAdmin):
            await control.delete_user(first.id)
    finally:
        await engine.dispose()


async def test_deleting_an_account_takes_its_tokens_and_keeps_its_meetings():
    config = settings()
    sid = session_id()
    engine, control = await _control(config)
    db = Database(create_engine(config))
    try:
        user = await _a_user(control, role="admin")
        await _a_user(control, role="admin")  # so the delete below is allowed
        now = datetime.now(UTC)
        await control.issue_token(
            user.id, token_hash="doomed", expires_at=now + timedelta(hours=1), now=now
        )
        meeting_id, _, _ = await db.open_meeting(
            session_id=sid, sources=[0, 1], client="cli", language="en", t0_epoch_ms=None
        )
        async with engine.begin() as conn:
            await conn.execute(
                sql("UPDATE meetings SET user_id = :user WHERE id = :id"),
                {"user": user.id, "id": meeting_id},
            )

        assert await control.delete_user(user.id) is True
        assert await control.account_for_token("doomed") is None
        # SET NULL, not CASCADE: removing an operator must not destroy transcripts.
        detail = await control.get_meeting(meeting_id)
        assert detail is not None and detail.meeting.user_id is None
    finally:
        await db.close()
        await engine.dispose()


async def test_revoking_for_a_user_logs_out_every_window():
    config = settings()
    engine, control = await _control(config)
    try:
        user = await _a_user(control)
        now = datetime.now(UTC)
        for name in ("one", "two"):
            await control.issue_token(
                user.id, token_hash=name, expires_at=now + timedelta(hours=1), now=now
            )
        assert await control.revoke_tokens_for(user.id) == 2
        assert await control.account_for_token("one") is None
        assert await control.revoke_tokens_for(user.id) == 0
    finally:
        await engine.dispose()


# ------------------------------------------------------------------ the sessions API's SQL


async def test_meetings_are_listed_newest_first_with_their_counts():
    config = settings()
    engine, control = await _control(config)
    db = Database(create_engine(config))
    try:
        ids = []
        for _ in range(3):
            meeting_id, _, _ = await db.open_meeting(
                session_id=session_id(),
                sources=[0, 1],
                client="cli",
                language="en",
                t0_epoch_ms=None,
            )
            ids.append(meeting_id)
            # A second connection on the last one, so the count is not trivially 1 everywhere.
            if len(ids) == 3:
                await db.open_meeting(
                    session_id=session_id(),
                    sources=[0],
                    client="cli",
                    language="en",
                    t0_epoch_ms=None,
                )

        rows = await control.list_meetings(limit=10)
        by_id = {row.id: row for row in rows}
        assert set(ids) <= set(by_id)
        assert by_id[ids[0]].connections == 1
        assert by_id[ids[0]].asks == 0
        assert by_id[ids[0]].live is True
        # Newest first, by started_at descending.
        assert [row.started_at for row in rows] == sorted(
            (row.started_at for row in rows), reverse=True
        )
    finally:
        await db.close()
        await engine.dispose()


async def test_a_meeting_is_attributed_to_the_account_that_streamed_it():
    """And keeps that owner across a reconnect, whoever reconnects.

    The insert does nothing on a reconnect (the primary key is derived), so adoption is a
    separate UPDATE -- which is also what must *not* fire for a second account. An interview
    cannot change hands halfway through.
    """
    config = settings()
    sid = session_id()
    engine, control = await _control(config)
    db = Database(create_engine(config))
    try:
        owner = await _a_user(control)
        other = await _a_user(control)
        meeting_id, _, _ = await db.open_meeting(
            session_id=sid,
            sources=[0, 1],
            client="desktop",
            language="en",
            t0_epoch_ms=None,
            user_id=owner.id,
        )
        # A reconnect under a different token: a new connection on the same meeting, which
        # keeps the owner it started with.
        await db.open_meeting(
            session_id=sid,
            sources=[0, 1],
            client="desktop",
            language="en",
            t0_epoch_ms=None,
            user_id=other.id,
        )
        detail = await control.get_meeting(meeting_id)
        assert detail is not None
        assert detail.meeting.user_id == owner.id
        assert detail.meeting.user_email == owner.email
        assert len(detail.connections) == 2

        # An unauthenticated meeting, which an owner can later adopt -- the client signed in
        # between two connections of the same session.
        adopted = session_id()
        later_id, _, _ = await db.open_meeting(
            session_id=adopted, sources=[0], client="cli", language="en", t0_epoch_ms=None
        )
        assert (await control.get_meeting(later_id)).meeting.user_id is None
        await db.open_meeting(
            session_id=adopted,
            sources=[0],
            client="desktop",
            language="en",
            t0_epoch_ms=None,
            user_id=other.id,
        )
        assert (await control.get_meeting(later_id)).meeting.user_id == other.id

        # And the list scopes to the owner, which is what the client's session list is.
        mine = await control.list_meetings(limit=10, user_id=owner.id)
        assert [row.id for row in mine] == [meeting_id]
    finally:
        await db.close()
        await engine.dispose()


async def test_a_transcript_and_a_delete_are_scoped_to_the_owner_in_sql():
    config = settings()
    engine, control = await _control(config)
    persistence = StorePersistence(config)
    await persistence.start()
    try:
        owner = await _a_user(control)
        stranger = await _a_user(control)
        sid = session_id()
        recorder = await persistence.open_session(
            session_id=sid, sources=[0, 1], client="desktop", language="en", user_id=owner.id
        )
        await recorder.append_final(
            source=1, text="how would you lay out VPCs?", start=0.0, end=1.0, seq=0, reason="s"
        )
        await recorder.close("bye")
        meeting_id = meeting_id_for(sid)

        assert await control.list_turns(meeting_id, limit=10, owner_id=owner.id)
        # Somebody else's transcript is an empty page, and their delete does nothing.
        assert await control.list_turns(meeting_id, limit=10, owner_id=stranger.id) == []
        assert await control.delete_meeting(meeting_id, owner_id=stranger.id) is False
        assert await control.get_meeting(meeting_id) is not None
        assert await control.delete_meeting(meeting_id, owner_id=owner.id) is True
        assert await control.get_meeting(meeting_id) is None
    finally:
        await persistence.shutdown()
        await engine.dispose()


async def test_a_meeting_overview_is_written_over_and_goes_with_the_meeting():
    config = settings()
    engine, control = await _control(config)
    persistence = StorePersistence(config)
    await persistence.start()
    try:
        owner = await _a_user(control)
        sid = session_id()
        recorder = await persistence.open_session(
            session_id=sid, sources=[0, 1], client="desktop", language="en", user_id=owner.id
        )
        await recorder.close("bye")
        meeting_id = meeting_id_for(sid)

        assert await control.get_meeting_overview(meeting_id) is None
        await control.put_meeting_overview(meeting_id, status="running")
        first = await control.get_meeting_overview(meeting_id)
        assert first is not None and (first.status, first.overview) == ("running", None)
        await control.put_meeting_overview(meeting_id, status="done", overview={"overall": 7})
        done = await control.get_meeting_overview(meeting_id)
        assert done is not None
        assert (done.status, done.overview, done.error) == ("done", {"overall": 7}, None)
        assert done.created_at == first.created_at

        assert await control.delete_meeting(meeting_id) is True
        assert await control.get_meeting_overview(meeting_id) is None
        # Written after the meeting is gone: dropped, not an error.
        await control.put_meeting_overview(meeting_id, status="failed", error="late")
        assert await control.get_meeting_overview(meeting_id) is None
    finally:
        await persistence.shutdown()
        await engine.dispose()


async def test_hiding_a_meeting_keeps_it_for_an_admin_and_removes_it_for_the_owner():
    config = settings()
    engine, control = await _control(config)
    persistence = StorePersistence(config)
    await persistence.start()
    try:
        owner = await _a_user(control)
        stranger = await _a_user(control)
        sid = session_id()
        recorder = await persistence.open_session(
            session_id=sid, sources=[0, 1], client="desktop", language="en", user_id=owner.id
        )
        await recorder.append_final(
            source=1, text="how would you lay out VPCs?", start=0.0, end=1.0, seq=0, reason="s"
        )
        await recorder.close("bye")
        meeting_id = meeting_id_for(sid)

        assert await control.hide_meeting(meeting_id, owner_id=stranger.id) is False
        assert await control.hide_meeting(meeting_id, owner_id=owner.id) is True
        # Once only: a second hide finds nothing of theirs to hide.
        assert await control.hide_meeting(meeting_id, owner_id=owner.id) is False

        # Gone for the owner...
        assert await control.list_turns(meeting_id, limit=10, owner_id=owner.id) == []
        mine = await control.list_meetings(limit=50, user_id=owner.id, include_hidden=False)
        assert meeting_id not in [row.id for row in mine]
        # ...and all there for an admin.
        detail = await control.get_meeting(meeting_id)
        assert detail is not None and detail.meeting.hidden_at is not None
        assert await control.list_turns(meeting_id, limit=10)
        everything = await control.list_meetings(limit=50, user_id=owner.id)
        assert meeting_id in [row.id for row in everything]
    finally:
        await persistence.shutdown()
        await engine.dispose()


async def test_the_keyset_cursor_walks_the_whole_list_once():
    config = settings()
    engine, control = await _control(config)
    db = Database(create_engine(config))
    try:
        for _ in range(5):
            await db.open_meeting(
                session_id=session_id(),
                sources=[0, 1],
                client="cli",
                language="en",
                t0_epoch_ms=None,
            )

        seen = []
        cursor = None
        while True:
            page = await control.list_meetings(limit=2, before=cursor)
            seen.extend(row.id for row in page)
            if len(page) < 2:
                break
            cursor = (page[-1].started_at, page[-1].id)
        assert len(seen) == len(set(seen)) == 5
    finally:
        await db.close()
        await engine.dispose()


async def test_a_meeting_reads_back_with_its_connections_asks_and_turns():
    config = settings()
    sid = session_id()
    persistence = StorePersistence(config)
    await persistence.start()
    engine, control = await _control(config)
    try:
        recorder = await persistence.open_session(
            session_id=sid, sources=[0, 1], client="cli", language="en"
        )
        await recorder.append_final(
            source=1,
            text="how would you lay out VPCs?",
            start=0.0,
            end=1.0,
            seq=0,
            reason="silence",
        )
        await recorder.append_final(
            source=0, text="hub and spoke", start=0.0, end=1.0, seq=0, reason="silence"
        )
        now = datetime.now(UTC)
        recorder.record_ask(
            AskRecord(
                ask_id="ask-1",
                role_prompt="be brief",
                started_at=now,
                ended_at=now,
                end_reason="stop",
                quick_only=False,
                transcript=ResolvedTranscript(text="They: hello", source="server"),
                stages=(
                    StageRecord(
                        stage="quick",
                        system_prompt="be brief",
                        started_at=now,
                        shown=True,
                        provider="groq",
                        model="fast",
                        text="bridge",
                        produced_chars=6,
                        verdict=False,
                        clean=True,
                    ),
                    StageRecord(
                        stage="primary",
                        system_prompt="be brief",
                        started_at=now,
                        shown=True,
                        provider="groq",
                        model="strong",
                        text="answer",
                        produced_chars=6,
                    ),
                    # Recorded last, read back between the two: the answer proper waited for it.
                    StageRecord(
                        stage="screen",
                        system_prompt="copy the screen",
                        started_at=now,
                        shown=True,
                        provider="gemini",
                        model="vision",
                        text="def f(): pass",
                        produced_chars=13,
                        reason="stop",
                    ),
                ),
            )
        )
        await recorder.close("bye")

        meeting_id = meeting_id_for(sid)
        detail = await control.get_meeting(meeting_id)
        assert detail is not None
        assert detail.meeting.turn_count == 2
        assert detail.meeting.connections == 1 and detail.meeting.asks == 1
        assert detail.connections[0].seq == 1
        assert detail.connections[0].close_reason == "bye"
        # Quick first: the order they appeared on screen, not the order they finished.
        assert [stage.stage for stage in detail.asks[0].stages] == ["quick", "screen", "primary"]
        screen = detail.asks[0].stages[1]
        assert (screen.text, screen.reason, screen.provider) == ("def f(): pass", "stop", "gemini")

        turns = await control.list_turns(meeting_id, limit=10)
        assert [turn.turn_no for turn in turns] == [1, 2]
        assert [turn.source for turn in turns] == [1, 0]
        assert await control.list_turns(meeting_id, limit=10, after_turn_no=1) == turns[1:]
    finally:
        await persistence.shutdown()
        await engine.dispose()


async def test_a_fallback_answer_its_errors_and_the_audio_health_read_back():
    config = settings()
    sid = session_id()
    persistence = StorePersistence(config)
    await persistence.start()
    engine, control = await _control(config)
    try:
        recorder = await persistence.open_session(
            session_id=sid, sources=[0], client="cli", language="en"
        )
        now = datetime.now(UTC)
        recorder.record_ask(
            AskRecord(
                ask_id="ask-1",
                role_prompt="be brief",
                started_at=now,
                ended_at=now,
                end_reason="stop",
                transcript=ResolvedTranscript(text="They: hello", source="client"),
                stages=(
                    StageRecord(
                        stage="primary",
                        system_prompt="be brief",
                        started_at=now,
                        shown=False,
                        provider="gemini",
                        model="slow",
                        reason="error",
                        error_code="answer_upstream",
                        error_message="gemini returned 503 (overloaded)",
                    ),
                    StageRecord(
                        stage="fallback",
                        system_prompt="be brief",
                        started_at=now,
                        shown=True,
                        provider="groq",
                        model="fast",
                        text="answer",
                        produced_chars=6,
                        reason="stop",
                        fallback_why="error",
                    ),
                ),
            )
        )
        audio = {"mic": {"frames": 10, "received_ratio": 0.61, "windows": [[0.0, 0.6, 0.6]]}}
        await recorder.close("bye", audio=audio)

        detail = await control.get_meeting(meeting_id_for(sid))
        assert detail is not None
        assert detail.connections[0].audio == audio
        primary, fallback = detail.asks[0].stages
        assert (primary.stage, primary.error_message) == (
            "primary",
            "gemini returned 503 (overloaded)",
        )
        assert (fallback.stage, fallback.shown, fallback.fallback_why) == (
            "fallback",
            True,
            "error",
        )
    finally:
        await persistence.shutdown()
        await engine.dispose()


async def test_deleting_a_meeting_cascades_and_purges_redis():
    """One delete has to account for five tables and three Redis keys, or the next client on
    that session id resumes numbering above a transcript that no longer exists."""
    config = settings()
    sid = session_id()
    persistence = StorePersistence(config)
    await persistence.start()
    engine, control = await _control(config)
    client, store = await _redis(config)
    try:
        recorder = await persistence.open_session(session_id=sid, sources=[0, 1])
        await recorder.append_final(
            source=1, text="hello", start=0.0, end=1.0, seq=0, reason="silence"
        )
        await recorder.close("bye")
        meeting_id = meeting_id_for(sid)
        assert await client.exists(store.turns_key(meeting_id)) == 1

        assert await control.delete_meeting(meeting_id) is True
        await persistence.purge_meeting(meeting_id)

        assert await control.get_meeting(meeting_id) is None
        assert await control.list_turns(meeting_id, limit=10) == []
        assert await client.exists(store.turns_key(meeting_id)) == 0
        async with engine.connect() as conn:
            for table in ("transcript_turns", "connections", "asks"):
                left = await conn.scalar(
                    sql(f"SELECT count(*) FROM {table} WHERE meeting_id = :id"), {"id": meeting_id}
                )
                assert left == 0, table
        # Idempotent, and a second delete is not an error to the caller.
        assert await control.delete_meeting(meeting_id) is False
    finally:
        await client.aclose()
        await persistence.shutdown()
        await engine.dispose()


# ------------------------------------------------------------------ profiles


async def test_profiles_are_scoped_to_their_owner():
    config = settings()
    engine, control = await _control(config)
    try:
        mine, theirs = await _an_admin(engine), await _an_admin(engine)
        first = await control.create_profile(mine, title="Backend", content="I build APIs.")
        second = await control.create_profile(mine, title="Data", content="I build pipelines.")
        await control.create_profile(theirs, title="Theirs", content="private")

        # Most recently edited first.
        await control.update_profile(first.id, owner_id=mine, title="Backend (senior)")
        rows = await control.list_profiles(mine)
        assert [row.title for row in rows] == ["Backend (senior)", "Data"]
        # Only the named field changed.
        assert rows[0].content == "I build APIs."

        # Somebody else's profile is invisible and untouchable.
        assert await control.get_profile(first.id, owner_id=theirs) is None
        assert await control.update_profile(first.id, owner_id=theirs, title="x") is None
        assert await control.delete_profile(first.id, owner_id=theirs) is False

        assert await control.delete_profile(second.id, owner_id=mine) is True
        assert [row.id for row in await control.list_profiles(mine)] == [first.id]
    finally:
        await engine.dispose()


async def test_prompt_sets_are_scoped_to_their_owner_and_go_with_the_account():
    config = settings()
    engine, control = await _control(config)
    try:
        mine, theirs = await _an_admin(engine), await _an_admin(engine)
        first = await control.create_prompt_set(
            mine, tag="Terse", answer_contract="One line.", quick_contract="Three words."
        )
        second = await control.create_prompt_set(
            mine, tag="Long", answer_contract="Go deep.", quick_contract="One sentence."
        )
        await control.create_prompt_set(
            theirs, tag="Theirs", answer_contract="private", quick_contract="private"
        )

        await control.update_prompt_set(first.id, owner_id=mine, quick_contract="Two words.")
        rows = await control.list_prompt_sets(mine)
        assert [row.tag for row in rows] == ["Terse", "Long"]
        assert (rows[0].answer_contract, rows[0].quick_contract) == ("One line.", "Two words.")

        assert await control.get_prompt_set(first.id, owner_id=theirs) is None
        assert await control.update_prompt_set(first.id, owner_id=theirs, tag="x") is None
        assert await control.delete_prompt_set(first.id, owner_id=theirs) is False

        assert await control.delete_prompt_set(second.id, owner_id=mine) is True
        assert [row.id for row in await control.list_prompt_sets(mine)] == [first.id]

        # CASCADE: deleting the account deletes its sets.
        assert await control.delete_user(theirs) is True
        async with async_sessionmaker(engine)() as session:
            left = await session.scalar(
                sql("SELECT count(*) FROM prompt_sets WHERE user_id = :id"), {"id": theirs}
            )
        assert left == 0
    finally:
        await engine.dispose()


async def test_a_meeting_keeps_its_profile_copy_through_edits_deletes_and_reconnects():
    config = settings()
    engine, control = await _control(config)
    db = Database(create_engine(config))
    sid = session_id()
    try:
        owner = await _an_admin(engine)
        profile = await control.create_profile(owner, title="Backend", content="I build APIs.")
        snapshot = ProfileSnapshot(id=profile.id, title=profile.title, content=profile.content)
        meeting_id, _, _ = await db.open_meeting(
            session_id=sid,
            sources=[0, 1],
            client="desktop",
            language="en",
            t0_epoch_ms=1,
            user_id=owner,
            profile=snapshot,
        )
        # A reconnect naming a different profile does not replace the one it started with.
        other = ProfileSnapshot(id=profile.id, title="Other", content="other")
        await db.open_meeting(
            session_id=sid,
            sources=[0, 1],
            client="desktop",
            language="en",
            t0_epoch_ms=2,
            user_id=owner,
            profile=other,
        )
        await control.update_profile(profile.id, owner_id=owner, content="Edited later.")
        await control.delete_profile(profile.id, owner_id=owner)

        detail = await control.get_meeting(meeting_id)
        assert detail.meeting.profile_id is None  # SET NULL
        assert detail.meeting.profile_title == "Backend"
        assert detail.meeting.profile_content == "I build APIs."
        listed = await control.list_meetings(limit=10, user_id=owner)
        assert listed[0].profile_title == "Backend"
    finally:
        await db.close()
        await engine.dispose()


# ------------------------------------------------------------ prompt set history and the coach


async def test_prompt_set_changes_are_versioned_in_order():
    config = settings()
    engine, control = await _control(config)
    try:
        user = await _a_user(control)
        row = await control.create_prompt_set(
            user.id, tag="Terse", answer_contract="One line.", quick_contract="Hi."
        )
        assert await control.list_prompt_set_versions(row.id, owner_id=user.id) == []
        first = await control.update_prompt_set(row.id, owner_id=user.id, answer_contract="Two.")
        second = await control.update_prompt_set(
            row.id, owner_id=user.id, quick_contract="Yo.", source="coach"
        )
        assert first is not None and second is not None and second.version_id is not None
        versions = await control.list_prompt_set_versions(row.id, owner_id=user.id)
        assert [
            (v.version_no, v.source, v.answer_contract, v.quick_contract) for v in versions
        ] == [
            (3, "coach", "Two.", "Yo."),
            (2, "manual", "Two.", "Hi."),
            (1, "initial", "One line.", "Hi."),
        ]
        assert versions[0].id == second.version_id
        other = await _a_user(control)
        assert await control.list_prompt_set_versions(row.id, owner_id=other.id) is None
        assert await control.get_prompt_set_version(versions[0].id, owner_id=other.id) is None
    finally:
        await engine.dispose()


async def test_a_coach_run_round_trips_with_its_events():
    config = settings()
    engine, control = await _control(config)
    try:
        user = await _a_user(control)
        prompt_set = await control.create_prompt_set(
            user.id, tag="Terse", answer_contract="One line.", quick_contract="Hi."
        )
        run = await control.create_coach_run(
            user.id,
            prompt_set_id=prompt_set.id,
            prompt_set_tag=prompt_set.tag,
            profile_title="Senior SWE",
            profile_content="Ten years of Go.",
            transcript="They: Hi\nYou: Hello",
            baseline_answer_contract=prompt_set.answer_contract,
            baseline_quick_contract=prompt_set.quick_contract,
            options={"auto_run": True},
        )
        assert run.status == "queued"
        await control.update_coach_run(
            run.id, status="completed", state={"summary": {"delta": 1.2}}, finished=True
        )
        stored = await control.get_coach_run(run.id, owner_id=user.id)
        assert stored is not None and stored.status == "completed" and stored.finished_at
        [summary] = await control.list_coach_runs(user.id)
        assert summary.summary == {"delta": 1.2}
        assert await control.count_coach_runs_since(user.id, run.created_at) == 1
        finished = await control.list_finished_coach_runs_for_set(
            prompt_set.id, owner_id=user.id, limit=5
        )
        assert [r.id for r in finished] == [run.id]

        now = datetime.now(UTC)
        await control.append_coach_events(
            run.id,
            [CoachEventRow(seq=n, type="log", payload={"n": n}, at=now) for n in (1, 2, 3)],
        )
        # A replayed seq is ignored, not an error.
        await control.append_coach_events(
            run.id, [CoachEventRow(seq=2, type="log", payload={"n": 99}, at=now)]
        )
        events = await control.list_coach_events(run.id, after_seq=1)
        assert [(e.seq, e.payload["n"]) for e in events] == [(2, 2), (3, 3)]

        other = await _a_user(control)
        assert await control.get_coach_run(run.id, owner_id=other.id) is None
        assert not await control.delete_coach_run(run.id, owner_id=other.id)
        assert await control.delete_coach_run(run.id, owner_id=user.id)
        assert await control.list_coach_events(run.id) == []
    finally:
        await engine.dispose()


async def test_a_restart_interrupts_active_coach_runs_only():
    config = settings()
    engine, control = await _control(config)
    try:
        user = await _a_user(control)
        prompt_set = await control.create_prompt_set(
            user.id, tag="T", answer_contract="A.", quick_contract="Q."
        )
        fields = dict(
            prompt_set_id=prompt_set.id,
            prompt_set_tag="T",
            profile_title="P",
            profile_content="C",
            transcript="They: Hi",
            baseline_answer_contract="A.",
            baseline_quick_contract="Q.",
            options={},
        )
        running = await control.create_coach_run(user.id, **fields)
        done = await control.create_coach_run(user.id, **fields)
        await control.update_coach_run(running.id, status="waiting")
        await control.update_coach_run(done.id, status="completed")
        assert await control.interrupt_coach_runs() == 1
        assert (await control.get_coach_run(running.id)).status == "interrupted"
        assert (await control.get_coach_run(done.id)).status == "completed"
    finally:
        await engine.dispose()
