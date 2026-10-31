"""The control plane's boundary: accounts, tokens, the stored answer configuration, and the
meeting record as the dashboard reads it.

``persistence.py`` is to this what the audio path is to the admin API, and the split between
them is the same one the package docstring describes: this module is dependency-free and safe
to import anywhere, while ``control_db.py`` holds the SQLAlchemy. The routes import only this.

The meeting reads live here rather than on ``Database`` for one reason: every method in that
class is called from the background writer, where a failure is logged and dropped, while these
are called from an HTTP request that can answer 503 and must never silently do nothing. That is
the same axis the docstring below draws, and it is what decides which half a query belongs to --
not whether its table is about meetings.

**Unlike ``SessionRecorder``, the methods here may raise.** That is the important difference
between the two halves. A recorder is called from the audio path, where a database failure must
never be allowed to matter, so every method swallows. These are called from an HTTP request,
which can answer 503 -- and a config write that silently did nothing would be far worse than an
error, because the operator would walk away believing the model had changed.

Everything is keyed off ``available``: no database configured, a schema this build does not
match, or a store that failed to open all produce :data:`NULL_CONTROL`, whose every method
raises :class:`ControlUnavailable` with a reason the routes turn into a 503. So a server with no
``MS_DATABASE_URL`` has no admin API at all -- not a broken one -- and no login, which is the
same statement from the other end.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol


class ControlUnavailable(RuntimeError):
    """No usable control store. ``reason`` is one of the strings below."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class LastAdmin(RuntimeError):
    """The write would have left this server with no admin account.

    Raised rather than returned because it is not an outcome the caller can proceed from, and
    because the check has to happen in the same transaction as the change, over locked rows:
    two admins deleting each other at the same moment would otherwise both see a second admin
    and both succeed, leaving a server whose provider keys and answer settings nobody can change
    again. See ``control_db._refuse_to_strand_the_server``.
    """


#: Why the control plane is unavailable, in the order an operator meets them.
NO_DATABASE = "no_database"
NEEDS_MIGRATION = "needs_migration"
STORE_UNAVAILABLE = "store_unavailable"

#: The plans an account can be on, cheapest first. Every account starts on the first. The
#: ``users`` table's CHECK constraints list the same three.
PLANS: tuple[str, ...] = ("free", "pro", "max")
#: The plans that may keep their own prompt sets (``/v1/prompt-sets``) and start a session
#: with one. Every other plan is answered under the server's output contracts.
PROMPT_SET_PLANS: frozenset[str] = frozenset({"pro", "max"})
#: The plans that may run the Interview Coach (``/v1/coach``), which grades an interview and
#: tunes a prompt set on it. Max only: it is the one feature that costs real model time per use.
COACH_PLANS: frozenset[str] = frozenset({"max"})


@dataclass(frozen=True, slots=True)
class StoredLlmConfig:
    """The ``llm_config`` row, as the rest of the server sees it.

    ``overrides`` and ``api_keys`` are separate all the way out to the API, so that the rule
    "never log the keys" has exactly one subject. Neither is validated here -- that is
    ``llm_config.validate_stored``, which runs on the way out of this boundary.
    """

    overrides: dict[str, Any] = field(default_factory=dict)
    api_keys: dict[str, list[str]] = field(default_factory=dict)
    updated_at: datetime | None = None
    #: The admin who last wrote it, by email, or ``None`` when the account has since been
    #: deleted (the column is ``ON DELETE SET NULL``) or the row was written by hand.
    updated_by: str | None = None

    def merged(self) -> dict[str, Any]:
        """One map, for the merge into ``Settings``. Never logged; it contains the keys."""
        return {**self.overrides, **self.api_keys}


@dataclass(frozen=True, slots=True)
class Account:
    """A logged-in user. Carries no password material, by construction."""

    id: uuid.UUID
    email: str
    name: str
    role: str
    #: An admin has approved the account. A pending one is refused at login.
    approved: bool = True
    #: The account's plan, one of :data:`PLANS`.
    plan: str = "free"

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"

    @property
    def has_prompt_sets(self) -> bool:
        """Whether this account's plan lets it keep and use its own prompt sets."""
        return self.plan in PROMPT_SET_PLANS

    @property
    def has_coach(self) -> bool:
        """Whether this account's plan lets it run the Interview Coach."""
        return self.plan in COACH_PLANS

    @property
    def display_name(self) -> str:
        """The name others in a shared session see. An account made without one has its email
        stored as its name (see ``adduser``); it is shown the part before the @ instead, so a
        session never shows anyone's email address."""
        name = self.name.strip()
        if name and name.casefold() != self.email.casefold():
            return name
        return self.email.split("@", 1)[0] or self.email


@dataclass(frozen=True, slots=True)
class Credentials:
    """An account plus the stored hash, for the login path and nowhere else."""

    account: Account
    password_hash: str


@dataclass(frozen=True, slots=True)
class IssuedToken:
    """A freshly minted bearer token. The only time the token itself exists outside a client."""

    token: str
    expires_at: datetime


@dataclass(frozen=True, slots=True)
class UserRow:
    """An account as the users API lists it: the row, plus whether anyone is using it.

    ``last_login_at`` and ``active_tokens`` come from ``auth_tokens`` and are the only reason
    this is not just :class:`Account`. They are what makes the list actionable -- an account
    nobody has ever logged into and an account with a live session are very different things to
    delete -- and both are free, since the aggregate joins an index the token lookup needs
    anyway.
    """

    id: uuid.UUID
    email: str
    name: str
    role: str
    created_at: datetime
    updated_at: datetime
    #: When this account last logged in, or ``None`` if it never has. Tokens are pruned at
    #: startup and on expiry, so this reaches back only as far as the oldest live token.
    last_login_at: datetime | None = None
    #: Unexpired tokens. Non-zero means somebody is signed in right now.
    active_tokens: int = 0
    #: When an admin approved the account; ``None`` while it waits (see ``User.approved_at``).
    approved_at: datetime | None = None
    #: See ``User.plan``.
    plan: str = "free"


@dataclass(frozen=True, slots=True)
class MeetingRow:
    """One meeting, as the sessions list shows it.

    ``turn_count`` is the meeting's own high-water column rather than a count of
    ``transcript_turns``: it includes turns that Redis numbered but never flushed, which is the
    honest answer to "how long was this meeting".
    """

    id: uuid.UUID
    client_session_id: str
    user_id: uuid.UUID | None
    #: The owning account's email, or ``None`` -- either because nothing authenticates a stream
    #: yet, or because the account has since been deleted (``meetings.user_id`` is SET NULL).
    user_email: str | None
    started_at: datetime
    ended_at: datetime | None
    turn_count: int
    connections: int
    asks: int
    #: The profile the meeting was started with, as it was then (a copy, not a live reference),
    #: or ``None`` for a meeting started without one. ``profile_id`` is ``None`` too once that
    #: profile has been deleted; the title and content survive it.
    profile_id: uuid.UUID | None = None
    profile_title: str | None = None
    profile_content: str | None = None
    #: When the owner deleted it from the desktop client, or ``None``. A hidden meeting is gone
    #: for its owner and still there for an admin.
    hidden_at: datetime | None = None

    @property
    def live(self) -> bool:
        """No connection has closed yet, so this meeting may still be running.

        "May": ``ended_at`` moves forward on every reconnect and a server killed mid-meeting
        never writes it, so this is the honest reading of the column rather than a liveness
        check. See ``Meeting.ended_at``.
        """
        return self.ended_at is None


@dataclass(frozen=True, slots=True)
class ProfileRow:
    """A saved role prompt. ``content`` is what every ask of a session started with it carries."""

    id: uuid.UUID
    title: str
    content: str
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True, slots=True)
class PromptSetRow:
    """A user's own output contracts, under a tag name. See ``store.models.PromptSet``."""

    id: uuid.UUID
    tag: str
    answer_contract: str
    quick_contract: str
    created_at: datetime
    updated_at: datetime
    #: The version row an update wrote, on the row ``update_prompt_set`` returns; ``None``
    #: everywhere else. Not part of the API shape.
    version_id: uuid.UUID | None = None


#: What can write a prompt set version. See ``store.models.PromptSetVersion``.
VERSION_SOURCES: tuple[str, ...] = ("initial", "manual", "coach", "restore")


@dataclass(frozen=True, slots=True)
class PromptSetVersionRow:
    """One saved state of a prompt set. See ``store.models.PromptSetVersion``."""

    id: uuid.UUID
    prompt_set_id: uuid.UUID
    version_no: int
    tag: str
    answer_contract: str
    quick_contract: str
    source: str
    coach_run_id: uuid.UUID | None
    created_at: datetime


#: A coach run that is still going, in any of the ways it can be. On a restart every one of
#: these becomes ``interrupted``: the task that was running it is gone.
COACH_ACTIVE_STATUSES: frozenset[str] = frozenset({"queued", "running", "waiting", "paused"})


@dataclass(frozen=True, slots=True)
class CoachRunRow:
    """One Interview Coach run, whole. See ``store.models.CoachRun``."""

    id: uuid.UUID
    user_id: uuid.UUID
    prompt_set_id: uuid.UUID | None
    prompt_set_tag: str
    status: str
    phase: str
    profile_title: str
    profile_content: str
    transcript: str
    baseline_answer_contract: str
    baseline_quick_contract: str
    options: dict
    state: dict
    usage: dict
    error: str | None
    applied_version_id: uuid.UUID | None
    created_at: datetime
    updated_at: datetime
    finished_at: datetime | None


@dataclass(frozen=True, slots=True)
class CoachRunSummary:
    """A coach run as the history list shows it: without the transcript or the work."""

    id: uuid.UUID
    prompt_set_id: uuid.UUID | None
    prompt_set_tag: str
    status: str
    phase: str
    profile_title: str
    #: ``state["summary"]``: the headline numbers, written when the run finishes.
    summary: dict
    error: str | None
    applied_version_id: uuid.UUID | None
    created_at: datetime
    updated_at: datetime
    finished_at: datetime | None
    #: ``options["session_id"]``: the recorded session the run was started from, if any.
    session_id: uuid.UUID | None = None


@dataclass(frozen=True, slots=True)
class CoachEventRow:
    """One entry of a coach run's activity log."""

    seq: int
    type: str
    payload: dict
    at: datetime


@dataclass(frozen=True, slots=True)
class ProfileSnapshot:
    """The profile a meeting is opened with, resolved and owner-checked by the stream route."""

    id: uuid.UUID
    title: str
    content: str


@dataclass(frozen=True, slots=True)
class ConnectionRow:
    """One WebSocket of a meeting -- which reconnect it was, and what transcribed it."""

    id: uuid.UUID
    seq: int
    started_at: datetime
    ended_at: datetime | None
    client: str | None
    language: str | None
    sources: tuple[int, ...]
    whisper_model: str | None
    whisper_device: str | None
    whisper_compute_type: str | None
    close_reason: str | None
    #: Per source, audio delivered against wall time (see `audio_health.py`).
    audio: dict | None = None


@dataclass(frozen=True, slots=True)
class StageRow:
    """One stage of one ask: the pre-answer bridge, or the answer proper."""

    stage: str
    provider: str | None
    model: str | None
    key_fingerprint: str | None
    text: str
    produced_chars: int
    received_chars: int | None
    finish_reason: str | None
    reason: str | None
    verdict: bool | None
    clean: bool | None
    #: False for a primary that was abandoned because the bridge turned out to be enough. The
    #: only way to tell a good `answer_quick_can_finish` call from a bad one after the fact.
    shown: bool
    started_at: datetime
    first_token_at: datetime | None
    ended_at: datetime | None
    error_code: str | None
    error_message: str | None = None
    #: Fallback only: why it was started.
    fallback_why: str | None = None


@dataclass(frozen=True, slots=True)
class AskRow:
    """One press of the ask key, with both stages and the transcript it answered from.

    ``role_prompt`` and ``system_prompt`` are deliberately absent: the client's role text is the
    same on every ask of a meeting and each stage's composed prompt is that text plus a contract
    from ``answers.py``, so carrying them here would multiply kilobytes of identical prose
    through a list view that exists to show what was *said*.
    """

    id: uuid.UUID
    client_ask_id: str
    transcript: str
    transcript_source: str
    transcript_turns: int
    transcript_omitted: bool
    partials: tuple[dict, ...]
    started_at: datetime
    ended_at: datetime | None
    end_reason: str
    quick_only: bool
    stages: tuple[StageRow, ...]
    #: What the candidate typed in place of "What should I say?"; None for the ask key.
    question: str | None = None


@dataclass(frozen=True, slots=True)
class MeetingDetail:
    """A meeting with its connections and asks, but *not* its transcript.

    The transcript is a separate, paged read: a long meeting is thousands of turns, and the
    detail view wants to render the header before any of them arrive.
    """

    meeting: MeetingRow
    connections: tuple[ConnectionRow, ...]
    asks: tuple[AskRow, ...]


@dataclass(frozen=True, slots=True)
class MeetingOverviewRow:
    """The coach's overview of one meeting. See ``store.models.MeetingOverview``."""

    meeting_id: uuid.UUID
    #: ``running``, ``done`` or ``failed``.
    status: str
    overview: dict | None
    error: str | None
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True, slots=True)
class TurnRow:
    """One final utterance of a stored transcript, in meeting-wide arrival order."""

    turn_no: int
    source: int
    text: str
    start_s: float | None
    end_s: float | None
    reason: str | None
    at: datetime


class ControlStore(Protocol):
    """Reads and writes for the admin API. May raise; see the module docstring."""

    #: Whether anything here will work. False for every reason in one flag, with
    #: `unavailable_reason` saying which.
    available: bool
    unavailable_reason: str | None

    # ------------------------------------------------------------------ configuration

    async def load_llm_config(self) -> StoredLlmConfig | None:
        """The stored configuration, or ``None`` when no row has ever been written."""

    async def patch_llm_config(
        self,
        overrides: dict[str, Any],
        *,
        by: uuid.UUID | None,
        now: datetime | None = None,
    ) -> StoredLlmConfig:
        """Merge ``overrides`` into the stored map and return the whole row as it now is.

        Merge, not replace, and in one statement: two admins writing different fields at the
        same time must not lose each other's, and the caller applies what came *back* rather
        than what it sent.
        """

    async def clear_llm_overrides(
        self, fields: list[str] | None = None, *, by: uuid.UUID | None, now: datetime | None = None
    ) -> StoredLlmConfig:
        """Drop the named overrides, or every one of them when ``fields`` is ``None``."""

    async def set_provider_keys(
        self,
        field_name: str,
        keys: list[str],
        *,
        by: uuid.UUID | None,
        now: datetime | None = None,
    ) -> StoredLlmConfig:
        """Replace one provider's key list. ``field_name`` is a ``Settings`` field name."""

    # ------------------------------------------------------------------ accounts and tokens

    async def credentials_for(self, email: str) -> Credentials | None:
        """The account and stored hash for ``email``, or ``None``.

        The caller must spend the same time on ``None`` as on a wrong password; see
        ``auth.py``.
        """

    async def store_password_hash(self, user_id: uuid.UUID, password_hash: str) -> None:
        """Upgrade a stored hash whose argon2 parameters have fallen behind."""

    async def issue_token(
        self, user_id: uuid.UUID, *, token_hash: str, expires_at: datetime, now: datetime | None
    ) -> None:
        """Record a token. The token itself never reaches this layer -- only its hash."""

    async def account_for_token(
        self, token_hash: str, *, now: datetime | None = None
    ) -> Account | None:
        """Whose token this is, if it exists and has not expired."""

    async def revoke_token(self, token_hash: str) -> None:
        """Log out. Idempotent: an unknown or already-revoked token is not an error."""

    async def revoke_tokens_for(self, user_id: uuid.UUID) -> int:
        """Log an account out everywhere, returning how many tokens went.

        Called when a password changes or an admin is demoted. A demotion that waited out the
        token TTL would leave somebody admin for up to twelve hours after the row said
        otherwise, which is not what anybody clicking "make this a user" means.
        """

    async def prune_expired_tokens(self, *, now: datetime | None = None) -> int:
        """Delete expired tokens, returning how many. Called once at startup.

        Housekeeping rather than security -- an expired token already authenticates nobody.
        But a table that only grows is a table somebody eventually has to explain.
        """

    # ------------------------------------------------------------------ users

    async def list_users(self) -> list[UserRow]:
        """Every account, oldest first, with its token activity."""

    async def create_user(
        self,
        *,
        email: str,
        name: str,
        role: str,
        password_hash: str,
        approved: bool = True,
        now: datetime | None = None,
    ) -> UserRow | None:
        """Create an account, or ``None`` when that email already has one. ``approved=False``
        makes one that waits for an admin before it can log in.

        ``None`` rather than an exception because "already exists" is a 409 the caller writes,
        not a failure of this layer -- and the check has to be the unique index rather than a
        prior SELECT, which two simultaneous creates would both pass.
        """

    async def update_user(
        self,
        user_id: uuid.UUID,
        *,
        name: str | None = None,
        role: str | None = None,
        password_hash: str | None = None,
        approved: bool | None = None,
        plan: str | None = None,
        now: datetime | None = None,
    ) -> UserRow | None:
        """Change what was named and nothing else. ``None`` when there is no such account.

        ``approved=True`` approves a pending account (an approved one keeps its first
        approval time); ``False`` puts it back to waiting.

        Raises :class:`LastAdmin` when demoting this account would leave none.
        """

    async def delete_user(self, user_id: uuid.UUID) -> bool:
        """Delete an account and its tokens. ``False`` when there was no such account.

        Raises :class:`LastAdmin` when it is the last one. Their meetings survive:
        ``meetings.user_id`` is ON DELETE SET NULL, because deleting an operator must not
        destroy transcripts.
        """

    # ------------------------------------------------------------------ profiles
    #
    # Every method takes the owner and filters on it in SQL, like the meeting reads: somebody
    # else's profile is indistinguishable from a missing one.

    async def list_profiles(self, owner_id: uuid.UUID) -> list[ProfileRow]:
        """The account's profiles, most recently edited first."""

    async def get_profile(self, profile_id: uuid.UUID, *, owner_id: uuid.UUID) -> ProfileRow | None:
        """One of the account's profiles, or ``None``."""

    async def create_profile(
        self, owner_id: uuid.UUID, *, title: str, content: str, now: datetime | None = None
    ) -> ProfileRow:
        """Save a new profile for the account."""

    async def update_profile(
        self,
        profile_id: uuid.UUID,
        *,
        owner_id: uuid.UUID,
        title: str | None = None,
        content: str | None = None,
        now: datetime | None = None,
    ) -> ProfileRow | None:
        """Change what was named and nothing else. ``None`` when the account has no such profile.

        Past meetings keep the copy they were started with; this changes only future sessions.
        """

    async def delete_profile(self, profile_id: uuid.UUID, *, owner_id: uuid.UUID) -> bool:
        """Delete a profile. ``False`` when the account has no such profile.

        Meetings started with it keep their copy (``meetings.profile_id`` is SET NULL).
        """

    # ------------------------------------------------------------------ prompt sets
    #
    # Owner-filtered in SQL, exactly like profiles. Whether the owner's plan allows them is the
    # route's question, not this layer's.

    async def list_prompt_sets(self, owner_id: uuid.UUID) -> list[PromptSetRow]:
        """The account's prompt sets, most recently edited first."""

    async def get_prompt_set(
        self, prompt_set_id: uuid.UUID, *, owner_id: uuid.UUID
    ) -> PromptSetRow | None:
        """One of the account's prompt sets, or ``None``."""

    async def create_prompt_set(
        self,
        owner_id: uuid.UUID,
        *,
        tag: str,
        answer_contract: str,
        quick_contract: str,
        now: datetime | None = None,
    ) -> PromptSetRow:
        """Save a new prompt set for the account."""

    async def update_prompt_set(
        self,
        prompt_set_id: uuid.UUID,
        *,
        owner_id: uuid.UUID,
        tag: str | None = None,
        answer_contract: str | None = None,
        quick_contract: str | None = None,
        source: str = "manual",
        coach_run_id: uuid.UUID | None = None,
        now: datetime | None = None,
    ) -> PromptSetRow | None:
        """Change what was named and nothing else. ``None`` when the account has no such set.

        Writes a version row for the result in the same transaction, after first snapshotting
        the set as it was (``source = 'initial'``) when it has no versions yet. The returned
        row's ``version_id`` is the version written for the result.
        """

    async def delete_prompt_set(self, prompt_set_id: uuid.UUID, *, owner_id: uuid.UUID) -> bool:
        """Delete a prompt set. ``False`` when the account has no such set."""

    async def list_prompt_set_versions(
        self, prompt_set_id: uuid.UUID, *, owner_id: uuid.UUID
    ) -> list[PromptSetVersionRow] | None:
        """A set's versions, newest first, or ``None`` when the account has no such set."""

    async def get_prompt_set_version(
        self, version_id: uuid.UUID, *, owner_id: uuid.UUID
    ) -> PromptSetVersionRow | None:
        """One version of one of the account's sets, or ``None``."""

    # ------------------------------------------------------------------ the interview coach
    #
    # Owner-filtered in SQL like everything a user owns, except where ``owner_id`` is optional:
    # those are the runner's own reads and writes, for a run it already holds.

    async def create_coach_run(
        self,
        owner_id: uuid.UUID,
        *,
        prompt_set_id: uuid.UUID,
        prompt_set_tag: str,
        profile_title: str,
        profile_content: str,
        transcript: str,
        baseline_answer_contract: str,
        baseline_quick_contract: str,
        options: dict,
        now: datetime | None = None,
    ) -> CoachRunRow:
        """Record a new run, ``queued``."""

    async def get_coach_run(
        self, run_id: uuid.UUID, *, owner_id: uuid.UUID | None = None
    ) -> CoachRunRow | None:
        """One run, whole. ``owner_id`` ``None`` is the runner's read and skips the owner check."""

    async def list_coach_runs(
        self, owner_id: uuid.UUID, *, limit: int = 100
    ) -> list[CoachRunSummary]:
        """The account's runs, newest first."""

    async def list_finished_coach_runs_for_set(
        self, prompt_set_id: uuid.UUID, *, owner_id: uuid.UUID, limit: int
    ) -> list[CoachRunRow]:
        """The set's completed runs, newest first: where the regression suite comes from."""

    async def update_coach_run(
        self,
        run_id: uuid.UUID,
        *,
        status: str | None = None,
        phase: str | None = None,
        state: dict | None = None,
        usage: dict | None = None,
        error: str | None = None,
        applied_version_id: uuid.UUID | None = None,
        finished: bool = False,
        now: datetime | None = None,
    ) -> None:
        """Write what was named. ``finished`` stamps ``finished_at``."""

    async def delete_coach_run(self, run_id: uuid.UUID, *, owner_id: uuid.UUID) -> bool:
        """Delete a run and its events. ``False`` when the account has no such run."""

    async def count_coach_runs_since(self, owner_id: uuid.UUID, since: datetime) -> int:
        """How many runs the account has started since ``since``, for the daily limit."""

    async def interrupt_coach_runs(self, *, now: datetime | None = None) -> int:
        """Mark every still-active run ``interrupted``. Called at startup; returns how many."""

    async def append_coach_events(self, run_id: uuid.UUID, events: list[CoachEventRow]) -> None:
        """Store events. Their ``seq`` is the caller's; a duplicate is ignored."""

    async def list_coach_events(
        self, run_id: uuid.UUID, *, after_seq: int = 0, limit: int = 10000
    ) -> list[CoachEventRow]:
        """A run's events with ``seq`` above ``after_seq``, in order."""

    # ------------------------------------------------------------------ the meeting record

    async def list_meetings(
        self,
        *,
        limit: int,
        before: tuple[datetime, uuid.UUID] | None = None,
        user_id: uuid.UUID | None = None,
        include_hidden: bool = True,
    ) -> list[MeetingRow]:
        """Meetings newest first, one page at a time.

        ``before`` is the ``(started_at, id)`` of the last row of the previous page -- keyset
        rather than OFFSET, so a meeting that starts while somebody is paging cannot shift the
        page under them and hide a row.

        ``include_hidden=False`` leaves out meetings their owner has deleted (``hidden_at``).
        """

    async def get_meeting(self, meeting_id: uuid.UUID) -> MeetingDetail | None:
        """One meeting with its connections and asks, or ``None``."""

    async def list_turns(
        self,
        meeting_id: uuid.UUID,
        *,
        limit: int,
        after_turn_no: int | None = None,
        owner_id: uuid.UUID | None = None,
    ) -> list[TurnRow]:
        """Stored finals in ``turn_no`` order -- the only ordering there is; see ``models.py``.

        Spoken turns only: the screen readings stored alongside them (``SOURCE_SCREEN``) are
        for the answer models and are left out.

        Only finals are stored, so a transcript read back here is missing whatever was still
        being spoken. The caption that mattered at ask time is in ``Ask.transcript`` instead.

        ``owner_id`` restricts the read to a meeting that account owns and has not hidden, and
        an empty page is the answer when it does not. A filter rather than a check the route
        makes after a second read: one predicate cannot be forgotten at a call site, and there
        is no window between "whose is it" and "give me it".
        """

    async def delete_meeting(
        self, meeting_id: uuid.UUID, *, owner_id: uuid.UUID | None = None
    ) -> bool:
        """Delete a meeting and everything under it. ``False`` when there was no such meeting.

        Connections, turns, discards, asks and stages go with it by CASCADE. The live Redis
        copy is a separate, best-effort purge -- see ``Persistence.purge_meeting``.

        ``owner_id`` scopes it like ``list_turns``: somebody else's meeting is ``False``, which
        the route turns into the same 404 a missing one gets.
        """

    async def hide_meeting(
        self, meeting_id: uuid.UUID, *, owner_id: uuid.UUID, now: datetime | None = None
    ) -> bool:
        """Hide a meeting from its owner without deleting it. ``False`` when the account owns
        no such meeting, or has already hidden it.

        What a user's delete does: the meeting leaves their list, but the transcript stays for
        an admin to read.
        """

    async def get_meeting_overview(self, meeting_id: uuid.UUID) -> MeetingOverviewRow | None:
        """The meeting's overview, or ``None`` when none was ever asked for. Unscoped: the
        route has already read the meeting and checked whose it is."""

    async def put_meeting_overview(
        self,
        meeting_id: uuid.UUID,
        *,
        status: str,
        overview: dict | None = None,
        error: str | None = None,
        now: datetime | None = None,
    ) -> None:
        """Write the meeting's overview whole, creating it the first time. A meeting deleted
        meanwhile is not an error: there is nothing left to write it to."""


class NullControlStore:
    """What the server installs when there is no usable control plane.

    A class rather than ``None`` for the same reason as ``NullPersistence``: the call sites stay
    unconditional, and "not configured" and "configured but unusable" are the same shape to
    everything downstream -- distinguishable only by ``unavailable_reason``, which is exactly
    what the route needs to write a useful 503.
    """

    def __init__(self, reason: str = NO_DATABASE) -> None:
        self.available = False
        self.unavailable_reason = reason

    def _fail(self):
        raise ControlUnavailable(self.unavailable_reason or NO_DATABASE)

    async def load_llm_config(self) -> StoredLlmConfig | None:
        # The one method that answers instead of raising: "no database" and "no row yet" mean
        # the same thing to the startup path -- the environment applies -- and making startup
        # catch an exception for the normal case would invite catching too much.
        return None

    async def patch_llm_config(self, overrides, *, by, now=None):
        self._fail()

    async def clear_llm_overrides(self, fields=None, *, by, now=None):
        self._fail()

    async def set_provider_keys(self, field_name, keys, *, by, now=None):
        self._fail()

    async def credentials_for(self, email):
        self._fail()

    async def store_password_hash(self, user_id, password_hash):
        self._fail()

    async def issue_token(self, user_id, *, token_hash, expires_at, now):
        self._fail()

    async def account_for_token(self, token_hash, *, now=None):
        self._fail()

    async def revoke_token(self, token_hash):
        self._fail()

    async def revoke_tokens_for(self, user_id):
        self._fail()

    async def prune_expired_tokens(self, *, now=None) -> int:
        return 0

    async def list_users(self):
        self._fail()

    async def create_user(self, *, email, name, role, password_hash, approved=True, now=None):
        self._fail()

    async def update_user(
        self,
        user_id,
        *,
        name=None,
        role=None,
        password_hash=None,
        approved=None,
        plan=None,
        now=None,
    ):
        self._fail()

    async def delete_user(self, user_id):
        self._fail()

    async def list_meetings(self, *, limit, before=None, user_id=None, include_hidden=True):
        self._fail()

    async def get_meeting(self, meeting_id):
        self._fail()

    async def list_turns(self, meeting_id, *, limit, after_turn_no=None, owner_id=None):
        self._fail()

    async def delete_meeting(self, meeting_id, *, owner_id=None):
        self._fail()

    async def hide_meeting(self, meeting_id, *, owner_id, now=None):
        self._fail()

    async def get_meeting_overview(self, meeting_id):
        self._fail()

    async def put_meeting_overview(
        self, meeting_id, *, status, overview=None, error=None, now=None
    ):
        self._fail()

    async def list_profiles(self, owner_id):
        self._fail()

    async def get_profile(self, profile_id, *, owner_id):
        self._fail()

    async def create_profile(self, owner_id, *, title, content, now=None):
        self._fail()

    async def update_profile(self, profile_id, *, owner_id, title=None, content=None, now=None):
        self._fail()

    async def delete_profile(self, profile_id, *, owner_id):
        self._fail()

    async def list_prompt_sets(self, owner_id):
        self._fail()

    async def get_prompt_set(self, prompt_set_id, *, owner_id):
        self._fail()

    async def create_prompt_set(self, owner_id, *, tag, answer_contract, quick_contract, now=None):
        self._fail()

    async def update_prompt_set(
        self,
        prompt_set_id,
        *,
        owner_id,
        tag=None,
        answer_contract=None,
        quick_contract=None,
        source="manual",
        coach_run_id=None,
        now=None,
    ):
        self._fail()

    async def delete_prompt_set(self, prompt_set_id, *, owner_id):
        self._fail()

    async def list_prompt_set_versions(self, prompt_set_id, *, owner_id):
        self._fail()

    async def get_prompt_set_version(self, version_id, *, owner_id):
        self._fail()

    async def create_coach_run(self, owner_id, **fields):
        self._fail()

    async def get_coach_run(self, run_id, *, owner_id=None):
        self._fail()

    async def list_coach_runs(self, owner_id, *, limit=100):
        self._fail()

    async def list_finished_coach_runs_for_set(self, prompt_set_id, *, owner_id, limit):
        self._fail()

    async def update_coach_run(self, run_id, **fields):
        self._fail()

    async def delete_coach_run(self, run_id, *, owner_id):
        self._fail()

    async def count_coach_runs_since(self, owner_id, since):
        self._fail()

    async def interrupt_coach_runs(self, *, now=None) -> int:
        # Startup calls this unconditionally; with no database there is nothing to interrupt.
        return 0

    async def append_coach_events(self, run_id, events):
        self._fail()

    async def list_coach_events(self, run_id, *, after_seq=0, limit=10000):
        self._fail()


#: One shared instance for the common case. Holds no state.
NULL_CONTROL = NullControlStore()
