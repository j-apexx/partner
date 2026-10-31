from __future__ import annotations

import asyncio
import functools
import itertools
import uuid
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from meeting_protocol import SAMPLE_RATE
from passwords import hash_password
from store.control import (
    COACH_ACTIVE_STATUSES,
    NULL_CONTROL,
    Account,
    AskRow,
    CoachEventRow,
    CoachRunRow,
    CoachRunSummary,
    ConnectionRow,
    Credentials,
    LastAdmin,
    MeetingDetail,
    MeetingOverviewRow,
    MeetingRow,
    ProfileRow,
    PromptSetRow,
    PromptSetVersionRow,
    StageRow,
    StoredLlmConfig,
    TurnRow,
    UserRow,
)
from store.records import AskRecord, DiscardRecord, ResolvedTranscript
from transcriber import TranscriptResult, TranscriptSegment
from transcript import SOURCE_SCREEN, Turn, render_transcript


def speech(ms: float, f0: float = 140.0, amplitude: int = 12000, seed: int = 0) -> bytes:
    """Synthetic voiced audio that webrtcvad reliably classifies as speech.

    A pure tone is not usable here: webrtcvad adapts its noise model to a stationary sine and
    starts calling it silence after ~100 ms. This is a harmonic stack with an amplitude
    envelope and a noise floor, which looks enough like a vowel to stay voiced indefinitely.
    """
    n = int(SAMPLE_RATE * ms / 1000)
    t = np.arange(n) / SAMPLE_RATE
    rng = np.random.default_rng(seed)
    x = sum(np.sin(2 * np.pi * f0 * k * t + k) / k for k in range(1, 30))
    x = x / np.max(np.abs(x)) * (0.6 + 0.4 * np.sin(2 * np.pi * 5 * t))
    x = x * amplitude + rng.standard_normal(n) * 400
    return np.clip(x, -32768, 32767).astype(np.int16).tobytes()


def silence(ms: float) -> bytes:
    return b"\x00" * (int(SAMPLE_RATE * ms / 1000) * 2)


def clicks(ms: float, per_second: float = 4, amplitude: int = 600, seed: int = 0) -> bytes:
    """Keyboard-like noise: sharp decaying clicks over a faint hiss.

    webrtcvad calls about a third of these frames speech, which on its own is enough to hold an
    utterance open indefinitely.
    """
    n = int(SAMPLE_RATE * ms / 1000)
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n) * 30
    for start in rng.integers(0, max(1, n - 400), size=max(1, int(ms / 1000 * per_second))):
        x[start : start + 400] += (
            rng.standard_normal(400) * np.exp(-np.arange(400) / 60) * amplitude
        )
    return np.clip(x, -32768, 32767).astype(np.int16).tobytes()


def rustle(ms: float, amplitude: int = 300, seed: int = 0) -> bytes:
    """Bursts of broadband noise, 100-400 ms each: clothing, a chair, breath. Loud and long
    enough to pass any level test, with no pitch in it."""
    n = int(SAMPLE_RATE * ms / 1000)
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n) * 20
    for start in rng.integers(0, max(1, n - 6400), size=max(1, int(ms / 1000 * 1.5))):
        length = int(rng.integers(1600, 6400))
        x[start : start + length] += rng.standard_normal(length) * np.hanning(length) * amplitude
    return np.clip(x, -32768, 32767).astype(np.int16).tobytes()


class FakeTranscriber:
    """Returns a unique, plausible transcript per call, without loading a model."""

    description = "fake"

    def __init__(self, texts: list[str] | None = None, delay: float = 0.0) -> None:
        self.texts = texts
        self.delay = delay
        self.calls: list[int] = []
        self.prompts: list[str | None] = []
        self._counter = itertools.count(1)

    async def load_async(self) -> None:
        return None

    def load(self) -> None:
        return None

    def shutdown(self) -> None:
        return None

    async def transcribe(self, audio, *, language=None, prompt=None) -> TranscriptResult:
        import asyncio

        if self.delay:
            await asyncio.sleep(self.delay)
        self.calls.append(int(audio.size))
        self.prompts.append(prompt)
        n = next(self._counter)
        text = self.texts[(n - 1) % len(self.texts)] if self.texts else f"utterance number {n}"
        return TranscriptResult(
            text=text,
            segments=[
                TranscriptSegment(
                    text=text,
                    start=0.0,
                    end=audio.size / SAMPLE_RATE,
                    no_speech_prob=0.01,
                    avg_logprob=-0.2,
                    compression_ratio=1.4,
                )
            ],
            language=language or "en",
        )


@pytest.fixture
def fake_transcriber() -> FakeTranscriber:
    return FakeTranscriber()


class FakeCaptionStream:
    """Replays a scripted sequence of hypotheses, one per fed frame of speech."""

    def __init__(self, texts: list[str]) -> None:
        self._texts = texts
        self._index = 0
        self.resets = 0
        self.flushed = False
        self.closed = False
        self.fed_dtypes: list[str] = []

    async def feed(self, audio, *, speaking: bool = True):
        from captions import split_trailing_word

        self.fed_dtypes.append(str(audio.dtype))
        if not speaking or self._index >= len(self._texts):
            return None
        text = self._texts[self._index]
        self._index += 1
        return split_trailing_word(text)

    def reset(self) -> None:
        self.resets += 1
        self._index = 0

    async def flush(self):
        self.flushed = True
        return None

    def close(self) -> None:
        self.closed = True


class FakeAnswerEngine:
    """Replays scripted answer pieces. Records what prompt and transcript it was handed."""

    description = "fake answers"

    def __init__(
        self,
        pieces=None,
        *,
        error=None,
        error_after=0,
        delay=0.0,
        first_delay=0.0,
        stall=False,
        finish_reason=None,
        description: str | None = None,
    ) -> None:
        # `is None`, not `or`: an explicit [] means "emit nothing", which is a case worth
        # being able to test and which `or` would silently replace with the default.
        if pieces is None:
            pieces = ["Sure. ", "I would start with ", "a hub-and-spoke VPC."]
        # Shadows the class attribute, so a test running two engines at once can tell which
        # of them `ready` and `/healthz` are talking about.
        if description is not None:
            self.description = description
        self.pieces = pieces
        self.error = error
        #: How many pieces to yield before raising `error`. 0 raises before any of them, which
        #: is what a connect or auth failure looks like; a later number is a stream that dies
        #: mid-sentence -- the case where a pre-answer's verdict has already been read and must
        #: then be disbelieved.
        self.error_after = error_after
        self.delay = delay
        #: Time to first token, which `delay` cannot express: it is what a provider spends
        #: before saying anything, and the whole reason the pre-answer stage exists. Without
        #: it a fake answer completes without ever yielding to the loop, which no real one
        #: does and which leaves a parallel stage no chance to run.
        self.first_delay = first_delay
        self.stall = stall
        self.finish_reason = finish_reason
        self.calls: list[tuple[str, str]] = []
        #: The typed question each call carried, in step with `calls`; None for the ask key.
        self.questions: list[str | None] = []
        #: The screen analysis each call carried, in step with `calls`; None when there was none.
        self.screens: list[str | None] = []
        #: The note after the question each call carried (the pre-answer's screen reminder).
        self.notes: list[str | None] = []
        #: True once a stream was entered and torn down without reaching its end, which is
        #: exactly what cancelling an abandoned stage does. The only way a test can tell that
        #: the provider's response was actually closed rather than quietly read to completion.
        self.aborted = False

    def stream(
        self,
        *,
        system_prompt: str,
        transcript: str,
        question=None,
        screen=None,
        note=None,
        outcome=None,
    ):
        # A plain def returning an async generator, matching the Protocol. Recording here
        # rather than inside the generator means a test can assert on the prompt without
        # having to consume the stream first.
        self.calls.append((system_prompt, transcript))
        self.questions.append(question)
        self.screens.append(screen)
        self.notes.append(note)

        async def gen():
            finished = False
            try:
                if self.first_delay:
                    await asyncio.sleep(self.first_delay)
                for index, piece in enumerate(self.pieces):
                    if self.error is not None and index >= self.error_after:
                        raise self.error
                    if self.delay:
                        await asyncio.sleep(self.delay)
                    yield piece
                if self.error is not None and len(self.pieces) >= self.error_after:
                    raise self.error
                if self.stall:
                    await asyncio.sleep(3600)
                if outcome is not None and self.finish_reason:
                    outcome["finish_reason"] = self.finish_reason
                finished = True
            finally:
                # Cancelling a task suspended at the `yield` throws CancelledError in here, so
                # this is where an abandoned stream becomes observable.
                self.aborted = not finished

        return gen()

    async def shutdown(self) -> None:
        return None


class FakeScreenEngine:
    """Reads a screenshot into scripted text. Records the image and context it was handed."""

    description = "fake screen"

    def __init__(self, pieces=None, *, error=None, delay=0.0, stall=False) -> None:
        if pieces is None:
            pieces = ["Problem: reverse a linked list.\n", "def reverse(head): ..."]
        self.pieces = pieces
        self.error = error
        #: Before the first piece: how long the vision model takes to start.
        self.delay = delay
        self.stall = stall
        #: (system_prompt, images, context) per call.
        self.calls: list[tuple[str, list[str], str | None]] = []
        #: The typed question each read carried, in step with `calls`.
        self.questions: list[str | None] = []
        #: The token cap each read asked for (None: the engine's own), in step with `calls`.
        self.max_tokens: list[int | None] = []

    def read_image(
        self,
        *,
        system_prompt: str,
        images,
        context=None,
        question=None,
        max_tokens=None,
        outcome=None,
    ):
        self.calls.append((system_prompt, list(images), context))
        self.questions.append(question)
        self.max_tokens.append(max_tokens)

        async def gen():
            if self.delay:
                await asyncio.sleep(self.delay)
            if self.error is not None:
                raise self.error
            for piece in self.pieces:
                yield piece
            if self.stall:
                await asyncio.sleep(3600)
            if outcome is not None:
                outcome["finish_reason"] = "stop"

        return gen()

    async def shutdown(self) -> None:
        return None


class FakeCaptionEngine:
    """A caption engine that needs no model."""

    description = "fake captions"

    def __init__(self, texts: list[str] | None = None, loaded: bool = True) -> None:
        self._texts = texts or ["one", "one two", "one two three"]
        self.loaded = loaded
        self.streams: list[FakeCaptionStream] = []

    def create_stream(self) -> FakeCaptionStream:
        stream = FakeCaptionStream(list(self._texts))
        self.streams.append(stream)
        return stream

    async def load_async(self) -> None:
        self.loaded = True

    def shutdown(self) -> None:
        return None


# ---------------------------------------------------------------- persistence


class FakeRecorder:
    """A recorder that keeps everything in a list, for the stream tests.

    Deliberately not a mock: the interesting assertions are about what the *server* does with a
    transcript it owns, and those read much better against a store you can pre-load with turns.
    """

    enabled = True

    def __init__(self, turns=(), *, owns_transcript=True, omitted=False) -> None:
        self.owns_transcript = owns_transcript
        self._turns = [Turn(source=s, text=t, turn_no=i + 1) for i, (s, t) in enumerate(turns)]
        self._omitted = omitted
        self._partials: dict[int, str] = {}
        self.primed = False
        self.appended: list[tuple[int, str]] = []
        #: Screen readings stored into the transcript, with when they were taken.
        self.screens: list[tuple[str, object]] = []
        self.discarded: list[DiscardRecord] = []
        self.asks: list[AskRecord] = []
        self.closed: str | None = None
        self.audio: dict | None = None

    async def prime(self) -> None:
        self.primed = True

    async def resolve_transcript(self, fallback):
        partials = [Turn(source=s, text=t) for s, t in self._partials.items()]
        if not self._turns and not partials:
            if fallback and fallback.strip():
                return ResolvedTranscript(text=fallback, source="client")
            return ResolvedTranscript(text="", source="empty")
        return ResolvedTranscript(
            text=render_transcript(self._turns, partials, omitted=self._omitted),
            source="server",
            turns=len(self._turns),
            first_turn_no=self._turns[0].turn_no if self._turns else None,
            last_turn_no=self._turns[-1].turn_no if self._turns else None,
            omitted=self._omitted,
            partials=tuple(partials),
        )

    async def append_final(self, *, source, text, start, end, seq, reason) -> None:
        self._partials.pop(source, None)
        self._turns.append(Turn(source=source, text=text, turn_no=len(self._turns) + 1))
        self.appended.append((source, text))

    async def append_screen(self, text, *, at) -> bool:
        self._turns.append(Turn(source=SOURCE_SCREEN, text=text, turn_no=len(self._turns) + 1))
        self.screens.append((text, at))
        return True

    def note_partial(self, source: int, text: str, start: float | None = None) -> None:
        if text.strip():
            self._partials[source] = text.strip()
        else:
            self._partials.pop(source, None)

    def settle_partials(self, source: int, end: float) -> None:
        self._partials.pop(source, None)

    def discard(self, record) -> None:
        self.discarded.append(record)

    def record_ask(self, record) -> None:
        self.asks.append(record)

    async def close(self, reason: str, *, audio: dict | None = None) -> None:
        self.closed = reason
        self.audio = audio


class FakePersistence:
    """Hands out one `FakeRecorder`, so a test can inspect it afterwards."""

    def __init__(self, recorder=None, control=None, **recorder_kwargs) -> None:
        self.recorder = recorder if recorder is not None else FakeRecorder(**recorder_kwargs)
        # No control plane unless a test asks for one: a store configured for transcripts says
        # nothing about whether the admin API is usable, and `NULL_CONTROL` is what a server
        # with no database carries.
        self.control = control if control is not None else NULL_CONTROL
        self.started = False
        self.purged: list[uuid.UUID] = []
        #: The kwargs of the last `open_session`, or None if no meeting was ever opened --
        #: which is itself an assertion a refused hello needs to be able to make.
        self.opened: dict | None = None

    async def start(self) -> None:
        self.started = True

    async def shutdown(self) -> None:
        return None

    async def open_session(self, **kwargs):
        self.opened = kwargs
        return self.recorder

    async def purge_meeting(self, meeting_id) -> None:
        # Recorded rather than performed: the assertion that matters is that the route purges
        # the live copy *after* the durable delete, and against what id.
        self.purged.append(meeting_id)

    def status(self) -> dict:
        return {"database": "ok", "transcript_store": "ok", "recording": "ok"}


#: One password for every fake account. Hashed once and cached, because argon2 at its default
#: parameters is 50-100ms of deliberate CPU and these tests would otherwise pay it per case.
FAKE_PASSWORD = "correct-horse-battery-staple"


@functools.cache
def fake_password_hash() -> str:
    return hash_password(FAKE_PASSWORD)


def fake_accounts() -> dict[str, Credentials]:
    """One admin and one ordinary user, which is what the authorisation tests need."""
    return {
        account.email: Credentials(account=account, password_hash=fake_password_hash())
        for account in (
            Account(id=uuid.uuid4(), email="admin@example.com", name="Admin", role="admin"),
            Account(id=uuid.uuid4(), email="viewer@example.com", name="Viewer", role="user"),
        )
    }


#: The epoch the meeting fixtures below are built around, so a test can assert on an exact
#: ordering without pinning a clock.
FAKE_EPOCH = datetime(2026, 10, 12, 9, 0, tzinfo=UTC)


def _row_for(account: Account, *, created_at=None, updated_at=None) -> UserRow:
    """The admin API's view of an account the login path already knows about."""
    moment = created_at or FAKE_EPOCH
    return UserRow(
        id=account.id,
        email=account.email,
        name=account.name,
        role=account.role,
        created_at=moment,
        updated_at=updated_at or moment,
        approved_at=moment if account.approved else None,
        plan=account.plan,
    )


def fake_meeting(
    *,
    minutes: int = 0,
    meeting_id: uuid.UUID | None = None,
    turn_count: int = 2,
    ended: bool = True,
    asks: int = 1,
    owner: Account | uuid.UUID | None = None,
) -> MeetingDetail:
    """One meeting with a connection and, by default, one two-stage ask.

    ``minutes`` offsets ``started_at`` from :data:`FAKE_EPOCH`, which is how the ordering and
    pagination tests build a sequence without touching the clock.

    ``owner`` is the account the stream was signed in as -- an ``Account`` or a bare id -- and
    ``None`` means a meeting nobody owns, which is what an unauthenticated client (every
    ``client_cli`` session) records and what only an admin can see.
    """
    meeting_id = meeting_id or uuid.uuid4()
    started = FAKE_EPOCH + timedelta(minutes=minutes)
    connection = ConnectionRow(
        id=uuid.uuid4(),
        seq=1,
        started_at=started,
        ended_at=started + timedelta(minutes=5) if ended else None,
        client="cli/0.1",
        language="en",
        sources=(0, 1),
        whisper_model="small",
        whisper_device="cpu",
        whisper_compute_type="int8",
        close_reason="bye" if ended else None,
    )
    return MeetingDetail(
        meeting=MeetingRow(
            id=meeting_id,
            client_session_id=f"session-{minutes}",
            user_id=owner.id if isinstance(owner, Account) else owner,
            user_email=owner.email if isinstance(owner, Account) else None,
            started_at=started,
            ended_at=connection.ended_at,
            turn_count=turn_count,
            connections=1,
            asks=asks,
        ),
        connections=(connection,),
        asks=tuple(fake_ask(started, index) for index in range(asks)),
    )


def fake_ask(started: datetime, index: int = 0) -> AskRow:
    """One ask with both stages: a bridge that said MORE, and the answer proper."""
    at = started + timedelta(minutes=index + 1)
    return AskRow(
        id=uuid.uuid4(),
        client_ask_id=f"ask{index}",
        transcript="They: how would you lay out VPCs?",
        transcript_source="server",
        transcript_turns=2,
        transcript_omitted=False,
        partials=({"source": 1, "text": "how would you lay out VPCs?"},),
        started_at=at,
        ended_at=at + timedelta(seconds=6),
        end_reason="stop",
        quick_only=False,
        stages=(
            StageRow(
                stage="quick",
                provider="groq",
                model="fast/model",
                key_fingerprint="ab12cd34",
                text="Hub-and-spoke, with a transit gateway per region.",
                produced_chars=48,
                received_chars=60,
                finish_reason="stop",
                reason=None,
                verdict=False,
                clean=True,
                shown=True,
                started_at=at,
                first_token_at=at + timedelta(milliseconds=900),
                ended_at=at + timedelta(seconds=2),
                error_code=None,
            ),
            StageRow(
                stage="primary",
                provider="groq",
                model="strong/model",
                key_fingerprint="ab12cd34",
                text="I'd go hub-and-spoke, with a transit gateway in each region.",
                produced_chars=59,
                received_chars=None,
                finish_reason="stop",
                reason="stop",
                verdict=None,
                clean=None,
                shown=True,
                started_at=at,
                first_token_at=at + timedelta(seconds=3),
                ended_at=at + timedelta(seconds=6),
                error_code=None,
            ),
        ),
    )


def fake_turns(count: int = 4) -> list[TurnRow]:
    """``count`` finals, alternating speaker, numbered from 1 in arrival order."""
    return [
        TurnRow(
            turn_no=number,
            source=number % 2,
            text=f"line {number}",
            start_s=float(number),
            end_s=float(number) + 0.8,
            reason="silence",
            at=FAKE_EPOCH + timedelta(seconds=number),
        )
        for number in range(1, count + 1)
    ]


class FakeControlStore:
    """An in-memory `ControlStore`, so the admin API can be tested without Postgres.

    Deliberately not a mock: the merge semantics (patch merges, delete drops, keys replace
    wholesale) are the contract `control_db.py` implements in SQL, and reimplementing them here
    in four lines is what lets the route tests assert on behaviour rather than on calls.
    """

    available = True
    unavailable_reason = None

    def __init__(self, overrides=None, api_keys=None, accounts=None, meetings=None) -> None:
        self.overrides = dict(overrides or {})
        self.api_keys = dict(api_keys or {})
        self.accounts = accounts if accounts is not None else fake_accounts()
        self.written = overrides is not None or api_keys is not None
        self.updated_at: datetime | None = None
        self.updated_by: str | None = None
        self.tokens: dict[str, tuple[uuid.UUID, datetime]] = {}
        #: When each token was issued, for the `last_login_at` the users list reports. Separate
        #: from `tokens` so that dict keeps the two-tuple shape the auth tests write to by hand.
        self.issued_at: dict[str, datetime] = {}
        self.rehashed: dict[uuid.UUID, str] = {}
        #: The users table, as the admin API sees it. `accounts` above is the same people seen
        #: from the login path (keyed by email, carrying a hash); both are kept in step, because
        #: an account created through the API has to be one that can then log in.
        self.users: dict[uuid.UUID, UserRow] = {
            credentials.account.id: _row_for(credentials.account)
            for credentials in self.accounts.values()
        }
        #: Meetings, newest first once sorted. A `MeetingDetail` per meeting plus its turns, so
        #: the three read routes and the delete all work off one fixture.
        self.meetings: dict[uuid.UUID, MeetingDetail] = {
            detail.meeting.id: detail for detail in (meetings or ())
        }
        self.turns: dict[uuid.UUID, list[TurnRow]] = {}
        #: Each meeting's overview, CASCADE-deleted with it.
        self.overviews: dict[uuid.UUID, MeetingOverviewRow] = {}
        #: Profiles, each with the account that owns it.
        self.profiles: dict[uuid.UUID, tuple[uuid.UUID, ProfileRow]] = {}
        #: Prompt sets, each with the account that owns it.
        self.prompt_sets: dict[uuid.UUID, tuple[uuid.UUID, PromptSetRow]] = {}
        #: Every prompt set version, each with its owner, oldest first.
        self.versions: list[tuple[uuid.UUID, PromptSetVersionRow]] = []
        #: Coach runs and their events.
        self.coach_runs: dict[uuid.UUID, CoachRunRow] = {}
        self.coach_events: dict[uuid.UUID, dict[int, CoachEventRow]] = {}

    def _touch(self, by) -> None:
        self.written = True
        self.updated_at = datetime.now(UTC)
        found = [c.account.email for c in self.accounts.values() if c.account.id == by]
        self.updated_by = found[0] if found else None

    def _stored(self) -> StoredLlmConfig:
        return StoredLlmConfig(
            overrides=dict(self.overrides),
            api_keys=dict(self.api_keys),
            updated_at=self.updated_at,
            updated_by=self.updated_by,
        )

    async def load_llm_config(self):
        return self._stored() if self.written else None

    async def patch_llm_config(self, overrides, *, by, now=None):
        self.overrides.update(overrides)
        self._touch(by)
        return self._stored()

    async def clear_llm_overrides(self, fields=None, *, by, now=None):
        if fields is None:
            self.overrides.clear()
            self.api_keys.clear()
        else:
            for field in fields:
                self.overrides.pop(field, None)
                self.api_keys.pop(field, None)
        self._touch(by)
        return self._stored()

    async def set_provider_keys(self, field_name, keys, *, by, now=None):
        self.api_keys[field_name] = list(keys)
        self._touch(by)
        return self._stored()

    async def credentials_for(self, email):
        return self.accounts.get(email.strip().lower())

    async def store_password_hash(self, user_id, password_hash) -> None:
        self.rehashed[user_id] = password_hash

    async def issue_token(self, user_id, *, token_hash, expires_at, now=None) -> None:
        self.tokens[token_hash] = (user_id, expires_at)
        self.issued_at[token_hash] = now or datetime.now(UTC)

    async def account_for_token(self, token_hash, *, now=None):
        entry = self.tokens.get(token_hash)
        if entry is None:
            return None
        user_id, expires_at = entry
        if expires_at <= (now or datetime.now(UTC)):
            return None
        for credentials in self.accounts.values():
            if credentials.account.id == user_id:
                return credentials.account if credentials.account.approved else None
        return None

    async def revoke_token(self, token_hash) -> None:
        self.tokens.pop(token_hash, None)

    async def revoke_tokens_for(self, user_id) -> int:
        doomed = [h for h, (owner, _) in self.tokens.items() if owner == user_id]
        for token_hash in doomed:
            del self.tokens[token_hash]
        return len(doomed)

    async def prune_expired_tokens(self, *, now=None) -> int:
        now = now or datetime.now(UTC)
        stale = [h for h, (_, expires_at) in self.tokens.items() if expires_at <= now]
        for token_hash in stale:
            del self.tokens[token_hash]
        return len(stale)

    # ------------------------------------------------------------------ users

    def _with_tokens(self, user: UserRow, *, now=None) -> UserRow:
        """``user`` with the token aggregate the real query computes in SQL."""
        now = now or datetime.now(UTC)
        live = [
            hash_
            for hash_, (owner, expires_at) in self.tokens.items()
            if owner == user.id and expires_at > now
        ]
        issued = [self.issued_at[h] for h in live if h in self.issued_at]
        return replace(user, active_tokens=len(live), last_login_at=max(issued) if issued else None)

    async def list_users(self):
        return [
            self._with_tokens(user)
            for user in sorted(self.users.values(), key=lambda u: (u.created_at, u.email))
        ]

    async def create_user(self, *, email, name, role, password_hash, approved=True, now=None):
        if email in self.accounts:
            return None
        now = now or datetime.now(UTC)
        account = Account(id=uuid.uuid4(), email=email, name=name, role=role, approved=approved)
        self.accounts[email] = Credentials(account=account, password_hash=password_hash)
        self.users[account.id] = _row_for(account, created_at=now, updated_at=now)
        return self.users[account.id]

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
        user = self.users.get(user_id)
        if user is None:
            return None
        if role == "user":
            self._refuse_to_strand_the_server(user_id)
        now = now or datetime.now(UTC)
        changes = {"updated_at": now}
        if name is not None:
            changes["name"] = name
        if role is not None:
            changes["role"] = role
        if approved is True:
            changes["approved_at"] = user.approved_at or now
        elif approved is False:
            changes["approved_at"] = None
        if plan is not None:
            changes["plan"] = plan
        self.users[user_id] = replace(user, **changes)
        self._sync_account(user_id, password_hash)
        return self._with_tokens(self.users[user_id])

    def _sync_account(self, user_id, password_hash=None) -> None:
        """Bring the login path's copy of an account in step with its users row."""
        row = self.users[user_id]
        credentials = self.accounts[row.email]
        self.accounts[row.email] = Credentials(
            account=Account(
                id=user_id,
                email=row.email,
                name=row.name,
                role=row.role,
                approved=row.approved_at is not None,
                plan=row.plan,
            ),
            password_hash=password_hash or credentials.password_hash,
        )

    async def delete_user(self, user_id):
        user = self.users.get(user_id)
        if user is None:
            return False
        self._refuse_to_strand_the_server(user_id)
        del self.users[user_id]
        self.accounts.pop(user.email, None)
        await self.revoke_tokens_for(user_id)
        return True

    def _refuse_to_strand_the_server(self, user_id) -> None:
        admins = {user.id for user in self.users.values() if user.role == "admin"}
        if user_id in admins and len(admins) == 1:
            raise LastAdmin("this is the last admin account")

    # ------------------------------------------------------------------ the meeting record

    async def list_meetings(self, *, limit, before=None, user_id=None, include_hidden=True):
        rows = [detail.meeting for detail in self.meetings.values()]
        rows.sort(key=lambda row: (row.started_at, row.id), reverse=True)
        if user_id is not None:
            rows = [row for row in rows if row.user_id == user_id]
        if not include_hidden:
            rows = [row for row in rows if row.hidden_at is None]
        if before is not None:
            rows = [row for row in rows if (row.started_at, row.id) < before]
        return rows[:limit]

    async def get_meeting(self, meeting_id):
        return self.meetings.get(meeting_id)

    async def list_turns(self, meeting_id, *, limit, after_turn_no=None, owner_id=None):
        if owner_id is not None and not self._owns(meeting_id, owner_id):
            return []
        turns = sorted(
            (turn for turn in self.turns.get(meeting_id, ()) if turn.source != SOURCE_SCREEN),
            key=lambda turn: turn.turn_no,
        )
        if after_turn_no is not None:
            turns = [turn for turn in turns if turn.turn_no > after_turn_no]
        return turns[:limit]

    async def delete_meeting(self, meeting_id, *, owner_id=None):
        if owner_id is not None and not self._owns(meeting_id, owner_id):
            return False
        self.turns.pop(meeting_id, None)
        self.overviews.pop(meeting_id, None)
        return self.meetings.pop(meeting_id, None) is not None

    async def hide_meeting(self, meeting_id, *, owner_id, now=None):
        if not self._owns(meeting_id, owner_id):
            return False
        detail = self.meetings[meeting_id]
        self.meetings[meeting_id] = replace(
            detail, meeting=replace(detail.meeting, hidden_at=now or datetime.now(UTC))
        )
        return True

    async def get_meeting_overview(self, meeting_id):
        return self.overviews.get(meeting_id)

    async def put_meeting_overview(
        self, meeting_id, *, status, overview=None, error=None, now=None
    ):
        if meeting_id not in self.meetings:
            return
        now = now or datetime.now(UTC)
        previous = self.overviews.get(meeting_id)
        self.overviews[meeting_id] = MeetingOverviewRow(
            meeting_id=meeting_id,
            status=status,
            overview=overview,
            error=error,
            created_at=previous.created_at if previous else now,
            updated_at=now,
        )

    def _owns(self, meeting_id, owner_id) -> bool:
        """Owned by this account and not hidden by it -- what every owner-scoped call means."""
        detail = self.meetings.get(meeting_id)
        return (
            detail is not None
            and detail.meeting.user_id == owner_id
            and detail.meeting.hidden_at is None
        )

    # ------------------------------------------------------------------ profiles

    def _profile(self, profile_id, owner_id) -> ProfileRow | None:
        entry = self.profiles.get(profile_id)
        return entry[1] if entry is not None and entry[0] == owner_id else None

    async def list_profiles(self, owner_id):
        rows = [row for owner, row in self.profiles.values() if owner == owner_id]
        return sorted(rows, key=lambda row: row.updated_at, reverse=True)

    async def get_profile(self, profile_id, *, owner_id):
        return self._profile(profile_id, owner_id)

    async def create_profile(self, owner_id, *, title, content, now=None):
        now = now or datetime.now(UTC)
        row = ProfileRow(
            id=uuid.uuid4(), title=title, content=content, created_at=now, updated_at=now
        )
        self.profiles[row.id] = (owner_id, row)
        return row

    async def update_profile(self, profile_id, *, owner_id, title=None, content=None, now=None):
        row = self._profile(profile_id, owner_id)
        if row is None:
            return None
        changes = {"updated_at": now or datetime.now(UTC)}
        if title is not None:
            changes["title"] = title
        if content is not None:
            changes["content"] = content
        self.profiles[profile_id] = (owner_id, replace(row, **changes))
        return self.profiles[profile_id][1]

    async def delete_profile(self, profile_id, *, owner_id):
        if self._profile(profile_id, owner_id) is None:
            return False
        del self.profiles[profile_id]
        return True

    def _prompt_set(self, prompt_set_id, owner_id):
        entry = self.prompt_sets.get(prompt_set_id)
        return entry[1] if entry is not None and entry[0] == owner_id else None

    async def list_prompt_sets(self, owner_id):
        rows = [row for owner, row in self.prompt_sets.values() if owner == owner_id]
        return sorted(rows, key=lambda row: row.updated_at, reverse=True)

    async def get_prompt_set(self, prompt_set_id, *, owner_id):
        return self._prompt_set(prompt_set_id, owner_id)

    async def create_prompt_set(self, owner_id, *, tag, answer_contract, quick_contract, now=None):
        now = now or datetime.now(UTC)
        row = PromptSetRow(
            id=uuid.uuid4(),
            tag=tag,
            answer_contract=answer_contract,
            quick_contract=quick_contract,
            created_at=now,
            updated_at=now,
        )
        self.prompt_sets[row.id] = (owner_id, row)
        return row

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
        row = self._prompt_set(prompt_set_id, owner_id)
        if row is None:
            return None
        now = now or datetime.now(UTC)
        changes = {"updated_at": now}
        if tag is not None:
            changes["tag"] = tag
        if answer_contract is not None:
            changes["answer_contract"] = answer_contract
        if quick_contract is not None:
            changes["quick_contract"] = quick_contract
        mine = [v for _, v in self.versions if v.prompt_set_id == prompt_set_id]
        if not mine:
            self._add_version(owner_id, row, 1, "initial", None, row.updated_at)
        after = replace(row, **changes)
        self.prompt_sets[prompt_set_id] = (owner_id, after)
        version = self._add_version(
            owner_id, after, len(mine) + (1 if mine else 2), source, coach_run_id, now
        )
        return replace(after, version_id=version.id)

    def _add_version(self, owner_id, row, version_no, source, coach_run_id, at):
        version = PromptSetVersionRow(
            id=uuid.uuid4(),
            prompt_set_id=row.id,
            version_no=version_no,
            tag=row.tag,
            answer_contract=row.answer_contract,
            quick_contract=row.quick_contract,
            source=source,
            coach_run_id=coach_run_id,
            created_at=at,
        )
        self.versions.append((owner_id, version))
        return version

    async def delete_prompt_set(self, prompt_set_id, *, owner_id):
        if self._prompt_set(prompt_set_id, owner_id) is None:
            return False
        del self.prompt_sets[prompt_set_id]
        self.versions = [(o, v) for o, v in self.versions if v.prompt_set_id != prompt_set_id]
        return True

    async def list_prompt_set_versions(self, prompt_set_id, *, owner_id):
        if self._prompt_set(prompt_set_id, owner_id) is None:
            return None
        mine = [v for _, v in self.versions if v.prompt_set_id == prompt_set_id]
        return sorted(mine, key=lambda v: v.version_no, reverse=True)

    async def get_prompt_set_version(self, version_id, *, owner_id):
        for owner, version in self.versions:
            if version.id == version_id and owner == owner_id:
                return version
        return None

    # ------------------------------------------------------------------ the interview coach

    async def create_coach_run(self, owner_id, *, now=None, **fields):
        now = now or datetime.now(UTC)
        row = CoachRunRow(
            id=uuid.uuid4(),
            user_id=owner_id,
            status="queued",
            phase="intake",
            state={},
            usage={},
            error=None,
            applied_version_id=None,
            created_at=now,
            updated_at=now,
            finished_at=None,
            **fields,
        )
        self.coach_runs[row.id] = row
        return row

    async def get_coach_run(self, run_id, *, owner_id=None):
        row = self.coach_runs.get(run_id)
        if row is None or (owner_id is not None and row.user_id != owner_id):
            return None
        return row

    async def list_coach_runs(self, owner_id, *, limit=100):
        rows = sorted(
            (r for r in self.coach_runs.values() if r.user_id == owner_id),
            key=lambda r: r.created_at,
            reverse=True,
        )[:limit]
        return [
            CoachRunSummary(
                id=r.id,
                prompt_set_id=r.prompt_set_id,
                prompt_set_tag=r.prompt_set_tag,
                status=r.status,
                phase=r.phase,
                profile_title=r.profile_title,
                summary=r.state.get("summary") or {},
                error=r.error,
                applied_version_id=r.applied_version_id,
                created_at=r.created_at,
                updated_at=r.updated_at,
                finished_at=r.finished_at,
                session_id=uuid.UUID(r.options["session_id"])
                if r.options.get("session_id")
                else None,
            )
            for r in rows
        ]

    async def list_finished_coach_runs_for_set(self, prompt_set_id, *, owner_id, limit):
        rows = [
            r
            for r in self.coach_runs.values()
            if r.prompt_set_id == prompt_set_id
            and r.user_id == owner_id
            and r.status == "completed"
        ]
        return sorted(rows, key=lambda r: r.created_at, reverse=True)[:limit]

    async def update_coach_run(self, run_id, *, finished=False, now=None, **fields):
        row = self.coach_runs.get(run_id)
        if row is None:
            return
        now = now or datetime.now(UTC)
        changes = {name: value for name, value in fields.items() if value is not None}
        changes["updated_at"] = now
        if finished:
            changes["finished_at"] = now
        self.coach_runs[run_id] = replace(row, **changes)

    async def delete_coach_run(self, run_id, *, owner_id):
        if await self.get_coach_run(run_id, owner_id=owner_id) is None:
            return False
        del self.coach_runs[run_id]
        self.coach_events.pop(run_id, None)
        return True

    async def count_coach_runs_since(self, owner_id, since):
        return sum(
            1 for r in self.coach_runs.values() if r.user_id == owner_id and r.created_at >= since
        )

    async def interrupt_coach_runs(self, *, now=None):
        count = 0
        for run_id, row in list(self.coach_runs.items()):
            if row.status in COACH_ACTIVE_STATUSES:
                self.coach_runs[run_id] = replace(row, status="interrupted")
                count += 1
        return count

    async def append_coach_events(self, run_id, events):
        stored = self.coach_events.setdefault(run_id, {})
        for event in events:
            stored.setdefault(event.seq, event)

    async def list_coach_events(self, run_id, *, after_seq=0, limit=10000):
        stored = self.coach_events.get(run_id, {})
        return [stored[seq] for seq in sorted(stored) if seq > after_seq][:limit]


class BoomRecorder(FakeRecorder):
    """Every method raises. A store this broken must cost durability and nothing else."""

    async def prime(self) -> None:
        raise RuntimeError("boom")

    async def resolve_transcript(self, fallback):
        raise RuntimeError("boom")

    async def append_final(self, **kwargs) -> None:
        raise RuntimeError("boom")

    async def append_screen(self, text, *, at) -> bool:
        raise RuntimeError("boom")

    def note_partial(self, source: int, text: str, start: float | None = None) -> None:
        raise RuntimeError("boom")

    def settle_partials(self, source: int, end: float) -> None:
        raise RuntimeError("boom")

    def discard(self, record) -> None:
        raise RuntimeError("boom")

    def record_ask(self, record) -> None:
        raise RuntimeError("boom")

    async def close(self, reason: str, *, audio: dict | None = None) -> None:
        raise RuntimeError("boom")


class HangingRecorder(FakeRecorder):
    """`resolve_transcript` never returns. The ask must not wait for it."""

    async def resolve_transcript(self, fallback):
        await asyncio.sleep(3600)
