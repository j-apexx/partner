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

import os
import subprocess
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pytest
import redis.asyncio as aioredis
from sqlalchemy import text as sql

from config import Settings
from store.backend import StorePersistence
from store.db import Database, create_engine
from store.models import meeting_id_for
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
    "asks",
    "discarded_turns",
    "transcript_turns",
    "connections",
    "meetings",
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
    return Settings(
        _env_file=None,
        database_url=DATABASE_URL,
        redis_url=REDIS_URL,
        redis_prefix=f"mstest{uuid.uuid4().hex[:8]}",
        caption_engine="off",
        answer_provider="off",
        answer_quick_provider="off",
        **overrides,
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
        assert persistence.status() == {"database": "ok", "transcript_store": "ok"}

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
