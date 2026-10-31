"""The durable schema. One definition, which Alembic's ``--autogenerate`` reads.

No I/O in this module and no engine: it is imported by ``migrations/env.py`` as well as by the
server, so it must be importable without a database being reachable or configured.

Three things here are load-bearing rather than stylistic, and all three come out of how
identity works on the wire:

**A meeting and a connection are different things.** ``session_id`` is a uuid4 the *client*
mints once per process and re-sends on every reconnect, but each reconnect builds a brand-new
``Session`` with its per-source ``seq`` restarting at 0. So the thing the client calls a session
spans many WebSockets: :class:`Meeting` is that span, :class:`Connection` is one socket, and the
wire's per-source ``seq`` is recorded against the connection it counted in.

**Ordering is ``turn_no`` and nothing else.** There is no ``ORDER BY start_s`` anywhere in this
design and there must never be. The two sources have independent sample timelines, both restart
at 0 when a capture device is reopened, and ``source_restart`` resets them again -- so
``(source, start)`` collides and cross-source timestamps are not comparable at all. ``turn_no``
is a monotonic per-meeting append counter, allocated by Redis, and it *is* arrival order, which
is the order the candidate saw. The client reached the same conclusion for the same reason
(see ``client_cli/src/transcript.py``).

**``Meeting.id`` is derived, not random.** It is ``uuid5(MEETING_NAMESPACE,
client_session_id)``, so the meeting id can be computed without touching Postgres -- which is
what lets Redis work when ``MS_DATABASE_URL`` is unset -- Redis keys never contain
client-supplied text, and get-or-create across a reconnect is one ``INSERT ... ON CONFLICT DO
NOTHING`` with no SELECT and no race.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Double,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

#: Namespace for the uuid5 above. A fixed, arbitrary uuid -- it only has to never change, since
#: changing it would orphan every meeting already stored and every key already in Redis.
MEETING_NAMESPACE = uuid.UUID("6f2a1e3c-9b5d-4f7a-8c21-0d4e6a8b3f15")


def meeting_id_for(client_session_id: str) -> uuid.UUID:
    """The meeting uuid for a client-supplied ``session_id``.

    Pure and total, which is the point: it needs no database, so a Redis-only deployment can
    build its keys, and an arbitrary string from a hello can never end up *in* a key.
    """
    return uuid.uuid5(MEETING_NAMESPACE, client_session_id)


#: Stable constraint and index names.
#:
#: Mandatory, not cosmetic. Without a convention SQLAlchemy leaves most constraints unnamed,
#: Postgres invents a name, and `--autogenerate` then emits `op.drop_constraint(None, ...)`
#: which fails at runtime -- so every migration after the first would need hand-editing.
NAMING_CONVENTION = {
    "ix": "%(table_name)s_%(column_0_N_name)s_idx",
    "uq": "%(table_name)s_%(column_0_N_name)s_key",
    "ck": "%(table_name)s_%(constraint_name)s_check",
    "fk": "%(table_name)s_%(column_0_name)s_fkey",
    "pk": "%(table_name)s_pkey",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


#: Every timestamp in this schema is timezone-aware and supplied by Python at the moment of the
#: event, *not* by `now()`. The background writer lags the event it describes by seconds, so a
#: server-side default would record when the row was written rather than when the thing
#: happened. The defaults below are a backstop for hand-written SQL only.
_TS = DateTime(timezone=True)


class User(Base):
    """An account. Nothing authenticates yet; the table exists so the schema is right from the
    first migration rather than bolted on later.

    There is no ``password`` column and there never will be -- see ``passwords.py``.
    """

    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=text("gen_random_uuid()"),
    )
    #: Stored lowercased, enforced by the CHECK below, and indexed with a *plain* unique index
    #: rather than `UNIQUE (lower(email))`: functional indexes round-trip badly through
    #: autogenerate and would show up as a spurious diff on every `alembic check`.
    email: Mapped[str] = mapped_column(Text, nullable=False)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    password_hash: Mapped[str] = mapped_column(Text, nullable=False)
    #: Text plus a CHECK rather than a native enum: widening this later is a one-line
    #: migration, whereas `ALTER TYPE ... ADD VALUE` cannot run inside Alembic's transaction.
    role: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("'user'"))
    #: When an admin approved the account, or NULL while it waits: a pending account cannot log
    #: in. A self-service sign-up starts pending; an account an admin or `adduser.py` creates
    #: is approved as it is made. No server default, on purpose: whatever forgets to set it
    #: makes an account that cannot log in, which is the safe way round.
    approved_at: Mapped[datetime | None] = mapped_column(_TS, nullable=True)
    #: What the account is subscribed to: free, pro or max. Every account starts on free, and
    #: only an admin changes it, on the dashboard's Users page.
    plan: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("'free'"))
    created_at: Mapped[datetime] = mapped_column(_TS, nullable=False, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        _TS, nullable=False, server_default=func.now(), onupdate=func.now()
    )

    __table_args__ = (
        # No explicit `name=` on a UniqueConstraint: that would override NAMING_CONVENTION's
        # `uq` pattern and lose the stable, derivable name autogenerate needs.
        UniqueConstraint("email"),
        CheckConstraint("role IN ('admin', 'user')", name="role"),
        CheckConstraint("plan IN ('free', 'pro', 'max')", name="plan"),
        CheckConstraint("email = lower(email)", name="email_lower"),
    )


class AuthToken(Base):
    """One bearer token, as issued by a successful login.

    Only the SHA-256 of the token is stored. That is not a weaker choice than argon2 here, it is
    the right one: unlike a password, the token is 256 bits straight out of ``secrets``, so
    there is no low-entropy guess to slow down -- and argon2 on every admin request would put
    50-100ms of deliberate CPU burn on the event loop that also runs the audio path.

    Opaque and stored rather than a signed token, because the three things an operator will
    actually want are revocation on logout, immediate loss of access when an account is deleted
    or demoted, and no new signing secret to keep (one that lives in the environment is another
    thing to lose; one generated per process invalidates every token on restart).

    CASCADE, unlike ``meetings.user_id``: a token whose user is gone authenticates nobody, so
    there is nothing worth keeping.
    """

    __tablename__ = "auth_tokens"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=text("gen_random_uuid()"),
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    #: Hex SHA-256 of the token. Unique, so a lookup is one indexed equality.
    token_hash: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(_TS, nullable=False)
    expires_at: Mapped[datetime] = mapped_column(_TS, nullable=False)
    #: Updated on each use, so an operator can tell a live session from an abandoned one.
    last_used_at: Mapped[datetime | None] = mapped_column(_TS, nullable=True)

    __table_args__ = (
        UniqueConstraint("token_hash"),
        CheckConstraint("expires_at > created_at", name="expiry_after_creation"),
        Index("auth_tokens_user_id_idx", "user_id"),
    )


#: Limits on a profile, enforced by CHECKs below and by the route's validation.
PROFILE_TITLE_MAX = 120
PROFILE_CONTENT_MAX = 20000


class Profile(Base):
    """A saved role prompt: who the user is and what they are interviewing for.

    The desktop client starts a session *with* a profile, and its ``content`` is the prompt
    every ask of that session carries. Per account, and private to it: CASCADE on the user,
    because a profile is the user's own notes and means nothing without them.

    A meeting keeps a copy of the profile it was started with (``Meeting.profile_title`` and
    ``profile_content``) rather than only a reference, so editing or deleting a profile later
    does not rewrite what a past session was run with.
    """

    __tablename__ = "profiles"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=text("gen_random_uuid()"),
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    title: Mapped[str] = mapped_column(Text, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(_TS, nullable=False, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(_TS, nullable=False, server_default=func.now())

    __table_args__ = (
        CheckConstraint(f"char_length(title) BETWEEN 1 AND {PROFILE_TITLE_MAX}", name="title_len"),
        CheckConstraint(
            f"char_length(content) BETWEEN 1 AND {PROFILE_CONTENT_MAX}", name="content_len"
        ),
        Index("profiles_user_id_updated_at_idx", "user_id", updated_at.desc()),
    )


PROMPT_SET_TAG_MAX = 80
#: The same ceiling as a profile's content: the server's own contracts are under 8000.
PROMPT_SET_CONTRACT_MAX = 20000


class PromptSet(Base):
    """A user's own pair of output contracts, named by a tag, for Pro and Max accounts.

    A session started with one is answered under ``answer_contract`` and ``quick_contract`` in
    place of the server's ``answer_output_contract`` and ``answer_quick_output_contract``. A
    Free account always gets the server's. Per account and private to it, like a profile:
    CASCADE on the user.
    """

    __tablename__ = "prompt_sets"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=text("gen_random_uuid()"),
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    tag: Mapped[str] = mapped_column(Text, nullable=False)
    answer_contract: Mapped[str] = mapped_column(Text, nullable=False)
    quick_contract: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(_TS, nullable=False, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(_TS, nullable=False, server_default=func.now())

    __table_args__ = (
        CheckConstraint(f"char_length(tag) BETWEEN 1 AND {PROMPT_SET_TAG_MAX}", name="tag_len"),
        CheckConstraint(
            f"char_length(answer_contract) BETWEEN 1 AND {PROMPT_SET_CONTRACT_MAX}",
            name="answer_contract_len",
        ),
        CheckConstraint(
            f"char_length(quick_contract) BETWEEN 1 AND {PROMPT_SET_CONTRACT_MAX}",
            name="quick_contract_len",
        ),
        Index("prompt_sets_user_id_updated_at_idx", "user_id", updated_at.desc()),
    )


class PromptSetVersion(Base):
    """One saved state of a prompt set: what it said before a change, or after one.

    Written on every change to a set, by hand or by the Interview Coach, so a set's history is
    complete and any version can be restored. The first change to a set that has no versions yet
    also snapshots what it said *before* that change (``source = 'initial'``), so a set created
    before this table existed still gets its original text back on a rollback.
    """

    __tablename__ = "prompt_set_versions"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=text("gen_random_uuid()"),
    )
    prompt_set_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("prompt_sets.id", ondelete="CASCADE"), nullable=False
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    #: 1, 2, 3... per set, in the order the versions were written.
    version_no: Mapped[int] = mapped_column(Integer, nullable=False)
    tag: Mapped[str] = mapped_column(Text, nullable=False)
    answer_contract: Mapped[str] = mapped_column(Text, nullable=False)
    quick_contract: Mapped[str] = mapped_column(Text, nullable=False)
    #: What wrote it: the set as it was before its first recorded change, a hand edit, the
    #: Interview Coach, or a restore of an earlier version.
    source: Mapped[str] = mapped_column(Text, nullable=False)
    #: The coach run that wrote it, for ``source = 'coach'``. SET NULL: deleting a run's
    #: history must not delete the prompt history it produced.
    coach_run_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("coach_runs.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(_TS, nullable=False, server_default=func.now())

    __table_args__ = (
        UniqueConstraint("prompt_set_id", "version_no"),
        CheckConstraint("source IN ('initial', 'manual', 'coach', 'restore')", name="source"),
    )


#: What a coach run can be doing. `waiting` is a checkpoint: the run is parked until the user
#: answers. `interrupted` is a run the server stopped under (a restart); it can be resumed.
COACH_STATUSES = (
    "queued",
    "running",
    "waiting",
    "paused",
    "completed",
    "failed",
    "cancelled",
    "interrupted",
)


class CoachRun(Base):
    """One run of the Interview Coach: an interview, graded, replayed, and a prompt set tuned.

    Everything the run was given is copied in (the profile, the transcript, the prompt set's
    text at the start), so the record says what it was run on even after the profile or set is
    edited or deleted. Everything the run produced -- the exchanges with their grades and
    replays, every candidate prompt with its verification -- is one JSONB document, ``state``,
    rewritten as the run goes: it is read and written whole, never queried into, and keeping it
    one document is what makes "resume from where it stopped" a single read.
    """

    __tablename__ = "coach_runs"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=text("gen_random_uuid()"),
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    #: The set being tuned. SET NULL: the run's record outlives the set.
    prompt_set_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("prompt_sets.id", ondelete="SET NULL"), nullable=True
    )
    #: The set's tag when the run started, for the history list after the set is gone.
    prompt_set_tag: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("'queued'"))
    phase: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("'intake'"))
    profile_title: Mapped[str] = mapped_column(Text, nullable=False)
    profile_content: Mapped[str] = mapped_column(Text, nullable=False)
    transcript: Mapped[str] = mapped_column(Text, nullable=False)
    #: The set's two contracts as they were when the run started: the baseline.
    baseline_answer_contract: Mapped[str] = mapped_column(Text, nullable=False)
    baseline_quick_contract: Mapped[str] = mapped_column(Text, nullable=False)
    options: Mapped[dict] = mapped_column(JSONB, nullable=False, server_default=text("'{}'"))
    state: Mapped[dict] = mapped_column(JSONB, nullable=False, server_default=text("'{}'"))
    #: Tokens spent on the coach's own model, `{"prompt": n, "completion": n, "calls": n}`.
    usage: Mapped[dict] = mapped_column(JSONB, nullable=False, server_default=text("'{}'"))
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    #: The version this run wrote when the user applied its prompts, if they did.
    applied_version_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(_TS, nullable=False, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(_TS, nullable=False, server_default=func.now())
    finished_at: Mapped[datetime | None] = mapped_column(_TS, nullable=True)

    __table_args__ = (
        CheckConstraint(
            "status IN (" + ", ".join(f"'{s}'" for s in COACH_STATUSES) + ")", name="status"
        ),
        Index("coach_runs_user_id_created_at_idx", "user_id", created_at.desc()),
    )


class CoachEvent(Base):
    """One entry of a coach run's activity log, in order.

    The live view is these, streamed; a client that reconnects asks for everything after the
    last ``seq`` it saw. Only events worth keeping are stored -- the token-by-token text of a
    replayed answer is streamed but not written, its finished text is.
    """

    __tablename__ = "coach_events"

    run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("coach_runs.id", ondelete="CASCADE"), primary_key=True
    )
    seq: Mapped[int] = mapped_column(Integer, primary_key=True)
    type: Mapped[str] = mapped_column(Text, nullable=False)
    payload: Mapped[dict] = mapped_column(JSONB, nullable=False, server_default=text("'{}'"))
    at: Mapped[datetime] = mapped_column(_TS, nullable=False, server_default=func.now())


class LlmConfig(Base):
    """The one row of answer configuration this server reads at startup, if it has a database.

    An *override map*, not a configuration: a field that is absent here inherits whatever the
    environment or the code default said, so changing one setting changes one setting and
    deleting the entry restores exactly the previous behaviour. ``None`` could not carry that
    meaning -- it is a legitimate value for ``answer_max_tokens`` -- so absence is the absence
    of a key. See ``llm_config.py``, which owns the merge and both validations.

    JSONB rather than a column per setting because NULL is already taken (above), because a key
    list is variable-length, and because every new overridable setting would otherwise be a
    migration. The type cannot be enforced in the schema either way: no CHECK expresses
    ``Literal["groq", "openrouter", "gemini", "off"]`` *or absent*.

    **The keys are plaintext, and they are in their own column on purpose.** It means exactly
    one column in this schema is a credential: one to leave out of a log line, one to deny a
    reporting role, one to think about before a dump leaves the building. Note what that costs:
    the database, its backups, `pg_dump` output and any logical replication stream now carry
    live provider keys.

    No history table. An append-only revision log would be a better audit trail and would also
    multiply those plaintext copies; ``updated_at``, ``updated_by`` and a log line per change
    are the trade.
    """

    __tablename__ = "llm_config"

    #: Pinned to 1 by the CHECK. A singleton table rather than a key-value one: the merge
    #: operates on the map as a whole, and one row is one atomic `jsonb ||` away from correct
    #: even with two admins writing at once.
    id: Mapped[int] = mapped_column(SmallInteger, primary_key=True, server_default=text("1"))
    #: Non-secret overrides, keyed by `Settings` field name. Safe to log and to return whole.
    overrides: Mapped[dict] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    #: `{"groq_api_keys": ["...", "..."]}` -- the same field names as `Settings`, so the merge
    #: is uniform with `overrides` and there is one naming scheme rather than two.
    api_keys: Mapped[dict] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    updated_at: Mapped[datetime] = mapped_column(_TS, nullable=False)
    #: SET NULL, not CASCADE: deleting an admin must not delete the configuration.
    updated_by: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )

    __table_args__ = (
        CheckConstraint("id = 1", name="singleton"),
        # A scalar or an array in either column would survive the JSONB type and then fail on
        # read, one restart later, in a place with no clue where it came from.
        CheckConstraint("jsonb_typeof(overrides) = 'object'", name="overrides_object"),
        CheckConstraint("jsonb_typeof(api_keys) = 'object'", name="api_keys_object"),
    )


class Meeting(Base):
    """One interview, spanning however many WebSocket connections it took.

    Keyed by the client's ``session_id``, which is what makes a reconnect resume rather than
    start over -- the whole reason the transcript can live on the server at all.
    """

    __tablename__ = "meetings"

    #: uuid5 of `client_session_id`; see `meeting_id_for`.
    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    client_session_id: Mapped[str] = mapped_column(String(200), nullable=False)
    #: Nullable because nothing authenticates yet. SET NULL rather than CASCADE: deleting a
    #: user must not destroy transcripts.
    #:
    #: When auth arrives the meeting key becomes `(user_id, client_session_id)` -- which needs
    #: this column to be NOT NULL by then, since Postgres treats NULLs as distinct in a unique
    #: index. There is a migration attached to that decision.
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    #: The profile this meeting was started with. SET NULL: deleting a profile must not
    #: destroy transcripts, and the copy below still says what it was.
    profile_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("profiles.id", ondelete="SET NULL"), nullable=True
    )
    #: The profile as it was when the meeting started -- see `Profile`.
    profile_title: Mapped[str | None] = mapped_column(Text, nullable=True)
    profile_content: Mapped[str | None] = mapped_column(Text, nullable=True)
    #: High-water `turn_no`. Not decoration: it reseeds the Redis counter at connect time, so a
    #: counter that expired or was evicted resumes *above* everything already persisted.
    #: Without it a restarted counter would renumber from 1 and the flusher's ON CONFLICT DO
    #: NOTHING would silently drop new turns as duplicates.
    turn_count: Mapped[int] = mapped_column(BigInteger, nullable=False, server_default=text("0"))
    started_at: Mapped[datetime] = mapped_column(_TS, nullable=False)
    #: When the most recent connection closed. Moves forward on each reconnect, so a meeting
    #: that resumes is not "ended" -- an honest column with a slightly surprising name.
    ended_at: Mapped[datetime | None] = mapped_column(_TS, nullable=True)
    #: When the owner deleted this meeting from the desktop client. A user's delete hides the
    #: meeting from them rather than destroying it, so an admin can still read it; only an
    #: admin's delete removes the row.
    hidden_at: Mapped[datetime | None] = mapped_column(_TS, nullable=True)

    connections: Mapped[list[Connection]] = relationship(
        back_populates="meeting", cascade="all, delete-orphan", passive_deletes=True
    )

    __table_args__ = (
        UniqueConstraint("client_session_id"),
        CheckConstraint(
            "char_length(client_session_id) BETWEEN 1 AND 200", name="client_session_id_len"
        ),
        Index("meetings_user_id_started_at_idx", "user_id", started_at.desc()),
        # The dashboard's sessions list is every meeting, newest first, one page at a time, and
        # the index above cannot serve it: a composite leading with `user_id` is no use to a
        # query that does not filter on one. Without this, paging a long-lived deployment sorts
        # the whole table per page.
        Index("meetings_started_at_idx", started_at.desc()),
    )


#: A meeting overview's status: being written, written, or the model could not write it.
OVERVIEW_STATUSES = ("running", "done", "failed")


class MeetingOverview(Base):
    """A read of one whole meeting, written when it ends: the coach's overview call, on the
    meeting's transcript and profile (see ``overviews.py``).

    One per meeting, and a table of its own rather than columns on ``meetings``: it is written
    once, after the meeting, by a model call that can fail, and the meeting row is the one the
    audio path keeps updating. CASCADE: it is about the meeting and goes with it.
    """

    __tablename__ = "meeting_overviews"

    meeting_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("meetings.id", ondelete="CASCADE"), primary_key=True
    )
    status: Mapped[str] = mapped_column(Text, nullable=False)
    #: The coach's ``Overview`` reply, once there is one.
    overview: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(_TS, nullable=False, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(_TS, nullable=False, server_default=func.now())

    __table_args__ = (
        CheckConstraint(
            "status IN (" + ", ".join(f"'{s}'" for s in OVERVIEW_STATUSES) + ")", name="status"
        ),
    )


class Connection(Base):
    """One WebSocket -- what the protocol calls a session.

    Exists so the reconnect story is legible: the wire's per-source ``seq`` restarts here, and
    model/engine metadata belongs to the connection that used it rather than to the meeting.
    """

    __tablename__ = "connections"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=text("gen_random_uuid()"),
    )
    meeting_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("meetings.id", ondelete="CASCADE"), nullable=False
    )
    #: 1-based, per meeting. Which reconnect this was.
    seq: Mapped[int] = mapped_column(Integer, nullable=False)
    started_at: Mapped[datetime] = mapped_column(_TS, nullable=False)
    ended_at: Mapped[datetime | None] = mapped_column(_TS, nullable=True)
    #: The only wall-clock value the protocol carries (`Hello.t0_epoch_ms`), and it belongs at
    #: connection scope: each reconnect brings a new one, and `source_restart` resets each
    #: source's offsets again. So `t0_epoch_ms + start_s` is an approximation at best, and
    #: `TranscriptTurn.at` is the comparable time.
    t0_epoch_ms: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    client: Mapped[str | None] = mapped_column(Text, nullable=True)
    language: Mapped[str | None] = mapped_column(Text, nullable=True)
    sources: Mapped[list[int]] = mapped_column(
        ARRAY(SmallInteger), nullable=False, server_default=text("'{}'")
    )
    whisper_model: Mapped[str | None] = mapped_column(Text, nullable=True)
    whisper_device: Mapped[str | None] = mapped_column(Text, nullable=True)
    whisper_compute_type: Mapped[str | None] = mapped_column(Text, nullable=True)
    #: bye | disconnected | error | shutdown
    close_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    #: Per source ("mic", "speaker"), how much audio arrived against wall time, written at
    #: close: see `audio_health.py`. A `received_ratio` well under 1 means the client lost
    #: audio, and the transcript lost the words in it. Null for a connection that was never
    #: closed by its own server.
    audio: Mapped[dict | None] = mapped_column(JSONB, nullable=True)

    meeting: Mapped[Meeting] = relationship(back_populates="connections")

    __table_args__ = (
        UniqueConstraint("meeting_id", "seq"),
        CheckConstraint("seq >= 1", name="seq_positive"),
        Index("connections_meeting_id_started_at_idx", "meeting_id", "started_at"),
    )


class TranscriptTurn(Base):
    """One final utterance, in meeting-wide arrival order.

    The composite primary key is the design, not a shortcut: ``turn_no`` *is* the ordering, it
    is the idempotency key the incremental flusher needs for ``ON CONFLICT DO NOTHING``, and
    nothing references an individual turn (an ask references a range). So the PK index alone
    serves the only query there is -- ``WHERE meeting_id = $1 ORDER BY turn_no``.

    ``turn_no`` may have **gaps**: a successful Redis ``INCR`` followed by a failed ``XADD``
    burns a number, and an eviction burns a run of them. Nothing depends on density, only on
    monotonicity, and a gap is the honest record of something having been lost.

    Only finals land here. Partials are superseded and disposable -- but the partial that
    mattered at ask time is captured verbatim in ``Ask.transcript``.
    """

    __tablename__ = "transcript_turns"

    meeting_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("meetings.id", ondelete="CASCADE"), primary_key=True
    )
    turn_no: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    connection_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("connections.id", ondelete="SET NULL"), nullable=True
    )
    source: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    text_: Mapped[str] = mapped_column("text", Text, nullable=False)
    #: Offsets into *this source's own* audio timeline, in seconds. Diagnostic only -- never an
    #: ordering key. See the module docstring.
    start_s: Mapped[float | None] = mapped_column(Double, nullable=True)
    end_s: Mapped[float | None] = mapped_column(Double, nullable=True)
    #: The wire's per-source counter, which restarts at 0 on every reconnect. Meaningful only
    #: together with `connection_id`.
    seq: Mapped[int | None] = mapped_column(Integer, nullable=True)
    #: Why the segmenter cut here: silence | soft | max | flush | gap | idle.
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    at: Mapped[datetime] = mapped_column(_TS, nullable=False)

    __table_args__ = (
        CheckConstraint("char_length(text) > 0", name="text_not_empty"),
        # Postgres does not index a foreign key for you, and ON DELETE SET NULL would
        # otherwise sequentially scan this table on every connection delete.
        Index("transcript_turns_connection_id_idx", "connection_id"),
    )


class DiscardedTurn(Base):
    """Something the pipeline deleted on purpose, kept so the heuristic can be tuned.

    Four paths currently destroy speech with no trace: echo suppression, the hallucination
    filter, the whisper prompt-echo guard, and the overload drop. Each is a threshold that,
    when wrong, removes something a human actually said -- and none of them is tunable without
    the text it removed.

    Deliberately *not* a ``kind`` column on :class:`TranscriptTurn`: burning a ``turn_no`` on a
    line the model never saw would make that dense sequence lie about the transcript. A
    surrogate key here instead, for the same reason.

    ``text`` is nullable because one of the four has none: an overload drop happens before
    transcription, so only the event and its timing exist.
    """

    __tablename__ = "discarded_turns"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    meeting_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("meetings.id", ondelete="CASCADE"), nullable=False
    )
    connection_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("connections.id", ondelete="SET NULL"), nullable=True
    )
    #: echo | hallucination | prompt_echo | overload
    kind: Mapped[str] = mapped_column(Text, nullable=False)
    source: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    text_: Mapped[str | None] = mapped_column("text", Text, nullable=True)
    start_s: Mapped[float | None] = mapped_column(Double, nullable=True)
    end_s: Mapped[float | None] = mapped_column(Double, nullable=True)
    #: Whatever the rule that fired knows: echo scores and the line it matched, or whisper's
    #: no_speech_prob / avg_logprob / compression_ratio. Schemaless on purpose -- these are
    #: diagnostics for tuning thresholds, and they will change as the thresholds do.
    detail: Mapped[dict] = mapped_column(JSONB, nullable=False, server_default=text("'{}'::jsonb"))
    at: Mapped[datetime] = mapped_column(_TS, nullable=False)

    __table_args__ = (
        CheckConstraint(
            "kind IN ('echo', 'hallucination', 'prompt_echo', 'overload')", name="kind"
        ),
        Index("discarded_turns_meeting_id_at_idx", "meeting_id", "at"),
    )


class Ask(Base):
    """One press of the ask key, and what it was answered from."""

    __tablename__ = "asks"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=text("gen_random_uuid()"),
    )
    meeting_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("meetings.id", ondelete="CASCADE"), nullable=False
    )
    connection_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("connections.id", ondelete="SET NULL"), nullable=True
    )
    #: `uuid4().hex[:12]`, minted per keypress by the client. **Not** unique: it is 12 hex
    #: characters from a different process on every run, so it is a lookup key, not an identity.
    client_ask_id: Mapped[str] = mapped_column(Text, nullable=False)
    #: The client's prompt -- who the candidate is. The *composed* system prompt lives on the
    #: stage, because the two stages compose different ones from this same text.
    role_prompt: Mapped[str] = mapped_column(Text, nullable=False)
    #: What the candidate typed in place of "What should I say?". Null for the ask key.
    question: Mapped[str | None] = mapped_column(Text, nullable=True)
    #: The rendered, trimmed transcript exactly as sent to the answer proper.
    #:
    #: Not redundant with the turn range, and not optional. The README justifies the old
    #: client-owned design partly because its transcript "is exactly what the candidate can see
    #: on screen -- which makes a bad answer debuggable", and server ownership destroys that
    #: property unless the prompt is recorded verbatim. The range cannot reconstruct it either:
    #: folded-in live partials never become turns.
    transcript: Mapped[str] = mapped_column(Text, nullable=False)
    #: server | client | empty -- which transcript actually answered. Keeps the fallback
    #: honest, and makes "how often is the store missing?" a query.
    transcript_source: Mapped[str] = mapped_column(Text, nullable=False)
    transcript_turns: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    transcript_first_turn_no: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    transcript_last_turn_no: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    transcript_omitted: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("false")
    )
    #: Which live captions were folded in, and from which source. A few hundred bytes, and the
    #: only record that they existed -- they are never turns.
    partials: Mapped[list] = mapped_column(
        JSONB, nullable=False, server_default=text("'[]'::jsonb")
    )
    started_at: Mapped[datetime] = mapped_column(_TS, nullable=False)
    ended_at: Mapped[datetime | None] = mapped_column(_TS, nullable=True)
    #: The `answer_end` reason: stop | length | empty | superseded | timeout | stalled | error |
    #: unavailable, plus `bad_ask` for one rejected before any request went out.
    end_reason: Mapped[str] = mapped_column(Text, nullable=False)
    #: True when the pre-answer turned out to be the whole answer and the answer proper was
    #: deliberately abandoned.
    quick_only: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("false"))

    stages: Mapped[list[AnswerStage]] = relationship(
        back_populates="ask", cascade="all, delete-orphan", passive_deletes=True
    )

    __table_args__ = (
        CheckConstraint(
            "transcript_source IN ('server', 'client', 'empty')", name="transcript_source"
        ),
        CheckConstraint(
            "transcript_first_turn_no IS NULL "
            "OR transcript_last_turn_no >= transcript_first_turn_no",
            name="turn_range",
        ),
        Index("asks_meeting_id_started_at_idx", "meeting_id", started_at.desc()),
        Index("asks_client_ask_id_idx", "client_ask_id"),
    )


class AnswerStage(Base):
    """One of an ask's two stages: the pre-answer bridge, or the answer proper.

    Most of these columns exist nowhere else in the system. ``verdict``, ``clean``,
    ``received_chars`` and the quick stage's ``finish_reason`` are computed, acted on, and then
    dropped -- they reach no client and, until now, no store, surviving only in a log line. Same
    for the answer proper's text when ``_abandon_primary`` discards it.

    ``shown`` is the point of that. An abandoned primary was already partly generated and
    already billed for, and recording it with ``shown = false`` is the only way to find out
    whether ``answer_quick_can_finish`` makes good calls: you can read the bridge that claimed
    ``COMPLETE`` next to the answer that was thrown away, on real interviews. The failure it
    guards against is asymmetric and currently invisible.

    ``first_token_at`` is the other one. Every latency claim in ``config.py`` and the README is
    a one-off hand measurement; one assignment per stream loop turns the parameter the whole
    two-stage design is built on into something queryable.
    """

    __tablename__ = "answer_stages"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=text("gen_random_uuid()"),
    )
    ask_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("asks.id", ondelete="CASCADE"), nullable=False
    )
    #: quick | primary | screen | fallback
    stage: Mapped[str] = mapped_column(Text, nullable=False)
    provider: Mapped[str | None] = mapped_column(Text, nullable=True)
    model: Mapped[str | None] = mapped_column(Text, nullable=True)
    #: Which API key answered, as its fingerprint (see `keypool.py`) -- never the key. With
    #: several keys per provider in rotation, "this ask was slow" and "this ask 429'd" are
    #: questions about one key rather than about the account, and without this the answer only
    #: ever exists in a log line.
    key_fingerprint: Mapped[str | None] = mapped_column(Text, nullable=True)
    #: The composed prompt: the client's role text plus this stage's own output contract.
    system_prompt: Mapped[str] = mapped_column(Text, nullable=False)
    #: How much transcript this stage was sent, when it was less than all of it. Quick only --
    #: the answer proper gets `Ask.transcript` entire, so storing it twice would be waste.
    context_chars: Mapped[int | None] = mapped_column(Integer, nullable=True)
    text_: Mapped[str] = mapped_column("text", Text, nullable=False, server_default=text("''"))
    produced_chars: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    #: Quick only, and deliberately different from `produced_chars`: it counts what arrived
    #: including what the verdict parser held back and stripped.
    received_chars: Mapped[int | None] = mapped_column(Integer, nullable=True)
    #: The provider's own finish reason for this stage's stream.
    finish_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    #: Primary only: the `answer_end` reason this stage produced.
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    #: Quick only. True for COMPLETE, False for MORE, NULL when the bridge never said -- which
    #: is not an error: an older prompt, a model that ignored the instruction, and a stream
    #: that died inside its first line all land here.
    verdict: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    #: Quick only: whether the bridge finished cleanly, which is what makes its verdict
    #: believable (see Session._bridge_was_enough).
    clean: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    #: Whether any of this stage's text reached the client. False for an abandoned primary.
    shown: Mapped[bool] = mapped_column(Boolean, nullable=False)
    started_at: Mapped[datetime] = mapped_column(_TS, nullable=False)
    first_token_at: Mapped[datetime | None] = mapped_column(_TS, nullable=True)
    ended_at: Mapped[datetime | None] = mapped_column(_TS, nullable=True)
    error_code: Mapped[str | None] = mapped_column(Text, nullable=True)
    #: The failure in the provider's own words, e.g. "gemini returned 503 (overloaded)". The
    #: code says what kind of failure; this says which one.
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    #: Fallback only: why it was started -- `slow`, `error` or `empty`.
    fallback_why: Mapped[str | None] = mapped_column(Text, nullable=True)

    ask: Mapped[Ask] = relationship(back_populates="stages")

    __table_args__ = (
        # The real invariant: at most one of each stage per ask.
        UniqueConstraint("ask_id", "stage"),
        # `screen` is the screen analysis the answer proper waited for (see
        # Session._analyse_screen). It shares `context_chars` with the pre-answer: both may be
        # sent less transcript than the answer proper. `fallback` is the fallback answer's
        # request (see Session._stream_answer).
        CheckConstraint("stage IN ('quick', 'primary', 'screen', 'fallback')", name="stage"),
        CheckConstraint(
            "stage = 'quick' OR (verdict IS NULL AND clean IS NULL "
            "AND received_chars IS NULL AND (context_chars IS NULL OR stage = 'screen'))",
            name="quick_only_columns",
        ),
    )
